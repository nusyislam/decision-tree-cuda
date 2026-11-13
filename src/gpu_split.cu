// GPU class histograms for level-wise split finding (kernel 1) and the device memory budget.
//
// Data resident on the device for the whole run:
//   codes  attributes x rows, column-major: the HistLayout bin of every (row, attribute)
//          (value rank / missing bin / category id); uint16 when every attribute has
//          < 65536 bins, else int32
//   labels rows, uint16
//   idx    the tree's row index array, re-uploaded once per level (a node = a range of it)
// Per batch of nodes: a histogram buffer of batch_nodes x layout.per_node int32 counters.
//
// Counts are integers, so the result is exact regardless of the order of the atomic
// additions; the split is then scored on the CPU by the same code as the CPU build.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu.h"
#include "gpu_common.cuh"

namespace {

constexpr int kThreads = 256;
constexpr int kChunkRows = 2048;        // rows of one node handled by one block (per attribute)
constexpr int kSharedCounters = 4096;   // 16 KB: attributes with bins*k <= this use a shared-memory histogram

struct Chunk {
    int32_t slot;   // node position in the batch
    int32_t begin;  // range in idx
    int32_t end;
};

// One block = one chunk of one node's rows, for one attribute (blockIdx.y indexes `attrs`).
// Shared variant: private histogram in shared memory, flushed with one atomic per
// non-zero counter. Global variant: atomics straight into the node's histogram.
template <typename CodeT, bool kShared>
__global__ void hist_kernel(const CodeT* __restrict__ codes, const uint16_t* __restrict__ labels,
                            const int32_t* __restrict__ idx, const Chunk* __restrict__ chunks,
                            const int32_t* __restrict__ attrs, const int32_t* __restrict__ bins,
                            const long long* __restrict__ offset, long long n_rows, int k, long long per_node,
                            int32_t* __restrict__ hist) {
    extern __shared__ int32_t sh[];
    const Chunk ch = chunks[blockIdx.x];
    const int a = attrs[blockIdx.y];
    const CodeT* col = codes + static_cast<long long>(a) * n_rows;
    int32_t* gh = hist + static_cast<long long>(ch.slot) * per_node + offset[a];
    if (kShared) {
        const int counters = bins[a] * k;
        for (int i = threadIdx.x; i < counters; i += blockDim.x) sh[i] = 0;
        __syncthreads();
        for (int i = ch.begin + threadIdx.x; i < ch.end; i += blockDim.x) {
            const int32_t r = idx[i];
            atomicAdd(&sh[static_cast<int>(col[r]) * k + labels[r]], 1);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < counters; i += blockDim.x) {
            const int32_t v = sh[i];
            if (v) atomicAdd(&gh[i], v);
        }
    } else {
        for (int i = ch.begin + threadIdx.x; i < ch.end; i += blockDim.x) {
            const int32_t r = idx[i];
            atomicAdd(&gh[static_cast<long long>(col[r]) * k + labels[r]], 1);
        }
    }
}

template <typename CodeT>
class GpuHistogrammer : public NodeHistogrammer {
public:
    GpuHistogrammer(GpuContext& ctx, const Dataset& d, const SplitFinder& finder, int32_t min_rows,
                    GpuHistStats* stats)
        : ctx_(ctx), lay_(finder.layout()), n_(d.n_rows), stats_(stats) {
        auto t0 = std::chrono::steady_clock::now();
        const size_t na = lay_.bins.size();
        if (lay_.k > 65535) throw std::runtime_error("dtree_cuda: more than 65535 classes is not supported");
        // Host staging of the codes (freed after the upload).
        {
            std::vector<CodeT> codes(n_ * na);
            for (size_t a = 0; a < na; ++a)
                for (size_t r = 0; r < n_; ++r)
                    codes[a * n_ + r] = static_cast<CodeT>(finder.bin_code(static_cast<int32_t>(a), r));
            std::vector<uint16_t> labels(n_);
            for (size_t r = 0; r < n_; ++r) labels[r] = static_cast<uint16_t>(d.labels[r]);

            // Fixed allocations.
            const size_t max_chunks_rows = n_ / kChunkRows + 1;
            const size_t hist_node_bytes = static_cast<size_t>(lay_.per_node) * sizeof(int32_t);
            // Upper bound on the large nodes one level can have.
            const size_t nodes_cap = n_ / static_cast<size_t>(std::max<int32_t>(1, min_rows)) + 1;
            const size_t fixed = codes.size() * sizeof(CodeT) + n_ * sizeof(uint16_t) + n_ * sizeof(int32_t) +
                                 na * (sizeof(int32_t) * 2 + sizeof(long long)) +
                                 (max_chunks_rows + nodes_cap) * sizeof(Chunk);
            if (ctx_.min_mode()) ctx_.set_budget_bytes(ctx_.used_bytes() + fixed + hist_node_bytes);
            const size_t budget = ctx_.budget_bytes();
            const size_t avail = budget > ctx_.used_bytes() + fixed ? budget - ctx_.used_bytes() - fixed : 0;
            if (avail < hist_node_bytes) {
                const double need = (ctx_.used_bytes() + fixed + hist_node_bytes) / 1048576.0;
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "--gpu-mem-mb %.1f is too small: training data needs %.1f MB on the GPU plus %.1f KB "
                              "per node histogram (minimum %.1f MB; `--gpu-mem-mb min` uses exactly that)",
                              budget / 1048576.0, fixed / 1048576.0, hist_node_bytes / 1024.0, need);
                throw std::runtime_error(msg);
            }
            max_batch_ = static_cast<int32_t>(std::min<size_t>(avail / hist_node_bytes, nodes_cap));
            max_chunks_ = max_chunks_rows + static_cast<size_t>(max_batch_);

            d_codes_ = alloc<CodeT>(codes.size(), "codes");
            d_labels_ = alloc<uint16_t>(n_, "labels");
            d_idx_ = alloc<int32_t>(n_, "row index");
            d_bins_ = alloc<int32_t>(na, "layout");
            d_attrs_ = alloc<int32_t>(na, "layout");
            d_offset_ = alloc<long long>(na, "layout");
            d_chunks_ = alloc<Chunk>(max_chunks_, "chunk table");
            d_hist_ = alloc<int32_t>(static_cast<size_t>(max_batch_) * lay_.per_node, "histograms");
            CUDA_CHECK(cudaMemcpy(d_codes_, codes.data(), codes.size() * sizeof(CodeT), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_labels_, labels.data(), n_ * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        std::vector<long long> off(lay_.offset.begin(), lay_.offset.end());
        CUDA_CHECK(cudaMemcpy(d_bins_, lay_.bins.data(), na * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offset_, off.data(), na * sizeof(long long), cudaMemcpyHostToDevice));
        // Attribute lists for the two kernel variants.
        for (size_t a = 0; a < na; ++a)
            (static_cast<long long>(lay_.bins[a]) * lay_.k <= kSharedCounters ? shared_attrs_ : global_attrs_)
                .push_back(static_cast<int32_t>(a));
        std::vector<int32_t> order(shared_attrs_);
        order.insert(order.end(), global_attrs_.begin(), global_attrs_.end());
        CUDA_CHECK(cudaMemcpy(d_attrs_, order.data(), na * sizeof(int32_t), cudaMemcpyHostToDevice));
        // Pinned host buffer for histogram downloads (not device memory).
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_hist_),
                                  static_cast<size_t>(max_batch_) * lay_.per_node * sizeof(int32_t)));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (stats_) {
            stats_->transfer_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            stats_->code_bytes = sizeof(CodeT);
        }
    }

    ~GpuHistogrammer() override {
        if (h_hist_) cudaFreeHost(h_hist_);
        for (auto& p : allocs_) ctx_.release(p.first, p.second);
    }

    int32_t max_batch_nodes() const override { return max_batch_; }

    void begin_level(const int32_t* idx, size_t n) override {
        auto t0 = std::chrono::steady_clock::now();
        timer_.start();
        CUDA_CHECK(cudaMemcpy(d_idx_, idx, n * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (stats_) stats_->idx_h2d_ms += timer_.stop();
        if (stats_) stats_->wall_ms += since(t0);
    }

    const int32_t* build(const std::vector<NodeRange>& nodes) override {
        auto t0 = std::chrono::steady_clock::now();
        chunks_.clear();
        for (size_t j = 0; j < nodes.size(); ++j)
            for (int32_t b = nodes[j].begin; b < nodes[j].end; b += kChunkRows)
                chunks_.push_back(Chunk{static_cast<int32_t>(j), b, std::min(nodes[j].end, b + kChunkRows)});
        if (chunks_.size() > max_chunks_) throw std::runtime_error("internal: chunk table overflow");
        const size_t bytes = nodes.size() * static_cast<size_t>(lay_.per_node) * sizeof(int32_t);
        CUDA_CHECK(cudaMemcpy(d_chunks_, chunks_.data(), chunks_.size() * sizeof(Chunk), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_hist_, 0, bytes));

        timer_.start();
        const unsigned nch = static_cast<unsigned>(chunks_.size());
        if (!shared_attrs_.empty()) {
            dim3 grid(nch, static_cast<unsigned>(shared_attrs_.size()));
            hist_kernel<CodeT, true><<<grid, kThreads, kSharedCounters * sizeof(int32_t)>>>(
                d_codes_, d_labels_, d_idx_, d_chunks_, d_attrs_, d_bins_, d_offset_, static_cast<long long>(n_),
                lay_.k, lay_.per_node, d_hist_);
            CUDA_CHECK(cudaGetLastError());
        }
        if (!global_attrs_.empty()) {
            dim3 grid(nch, static_cast<unsigned>(global_attrs_.size()));
            hist_kernel<CodeT, false><<<grid, kThreads>>>(d_codes_, d_labels_, d_idx_, d_chunks_,
                                                          d_attrs_ + shared_attrs_.size(), d_bins_, d_offset_,
                                                          static_cast<long long>(n_), lay_.k, lay_.per_node, d_hist_);
            CUDA_CHECK(cudaGetLastError());
        }
        const float kms = timer_.stop();
        timer_.start();
        CUDA_CHECK(cudaMemcpy(h_hist_, d_hist_, bytes, cudaMemcpyDeviceToHost));
        const float dms = timer_.stop();
        if (stats_) {
            stats_->kernel_ms += kms;
            stats_->d2h_ms += dms;
            stats_->wall_ms += since(t0);
        }
        return h_hist_;
    }

private:
    template <typename T>
    T* alloc(size_t count, const char* what) {
        const size_t bytes = std::max<size_t>(count, 1) * sizeof(T);
        void* p = ctx_.alloc(bytes, what);
        allocs_.push_back({p, bytes});
        return static_cast<T*>(p);
    }
    static double since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    GpuContext& ctx_;
    HistLayout lay_;
    size_t n_;
    GpuHistStats* stats_;
    int32_t max_batch_ = 1;
    size_t max_chunks_ = 0;
    std::vector<std::pair<void*, size_t>> allocs_;
    CodeT* d_codes_ = nullptr;
    uint16_t* d_labels_ = nullptr;
    int32_t *d_idx_ = nullptr, *d_bins_ = nullptr, *d_attrs_ = nullptr, *d_hist_ = nullptr;
    long long* d_offset_ = nullptr;
    Chunk* d_chunks_ = nullptr;
    int32_t* h_hist_ = nullptr;
    std::vector<int32_t> shared_attrs_, global_attrs_;
    std::vector<Chunk> chunks_;
    EventTimer timer_;
};

}  // namespace

// ------------------------------------------------------------------------- GpuContext

GpuContext::GpuContext(int64_t budget_mb) {
    auto t0 = std::chrono::steady_clock::now();
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) throw std::runtime_error("no CUDA device found");
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));  // forces context creation
    init_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    info_.name = prop.name;
    info_.cc_major = prop.major;
    info_.cc_minor = prop.minor;
    CUDA_CHECK(cudaMemGetInfo(&info_.free_bytes, &info_.total_bytes));
    if (budget_mb > 0) budget_ = static_cast<size_t>(budget_mb) * 1048576;
    else if (budget_mb == -1) { min_mode_ = true; budget_ = 0; }  // set once the data size is known
    else budget_ = info_.free_bytes / 2;
}

GpuContext::~GpuContext() = default;

void* GpuContext::alloc(size_t bytes, const char* what) {
    if (used_ + bytes > budget_) {
        char msg[200];
        std::snprintf(msg, sizeof msg, "GPU memory budget exceeded allocating %s (%.1f MB; budget %.1f MB, in use %.1f MB)",
                      what, bytes / 1048576.0, budget_ / 1048576.0, used_ / 1048576.0);
        throw std::runtime_error(msg);
    }
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    used_ += bytes;
    peak_ = std::max(peak_, used_);
    return p;
}

void GpuContext::release(void* p, size_t bytes) {
    cudaFree(p);
    used_ -= bytes;
}

std::unique_ptr<NodeHistogrammer> make_gpu_histogrammer(GpuContext& ctx, const Dataset& d, const SplitFinder& finder,
                                                        int32_t min_rows, GpuHistStats* stats) {
    int32_t max_bins = 0;
    for (int32_t b : finder.layout().bins) max_bins = std::max(max_bins, b);
    if (max_bins <= 65536)
        return std::unique_ptr<NodeHistogrammer>(new GpuHistogrammer<uint16_t>(ctx, d, finder, min_rows, stats));
    return std::unique_ptr<NodeHistogrammer>(new GpuHistogrammer<int32_t>(ctx, d, finder, min_rows, stats));
}
