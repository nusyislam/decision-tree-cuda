// Batch prediction on the GPU (kernel 2): the tree is flattened into arrays and every
// row walks it in its own thread. The walk mirrors DecisionTree::predict_row exactly
// (the same double comparison v <= t, NaN -> default branch, unseen category ->
// default branch / node majority), so the predictions are identical.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "gpu.h"
#include "gpu_common.cuh"

namespace {

enum : int8_t { kLeaf = 0, kThreshold = 1, kMultiway = 2, kSubset = 3 };

struct FlatNode {
    double threshold;
    int32_t col;       // storage column in Dataset::cont / Dataset::cat
    int32_t left;      // Threshold / Subset
    int32_t right;
    int32_t majority;
    int32_t aux;       // Multiway: offset into child_of_value; Subset: offset into in_left
    int32_t nv;        // number of category ids covered by aux
    int8_t kind;
    int8_t default_left;
};

__global__ void predict_kernel(const FlatNode* __restrict__ nodes, const int32_t* __restrict__ child_of_value,
                               const uint8_t* __restrict__ in_left, const double* __restrict__ cont,
                               const int32_t* __restrict__ cat, long long rows, int32_t* __restrict__ out) {
    const long long r = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int32_t node = 0;
    while (true) {
        const FlatNode nd = nodes[node];
        if (nd.kind == kLeaf) { out[r] = nd.majority; return; }
        if (nd.kind == kThreshold) {
            const double v = cont[static_cast<long long>(nd.col) * rows + r];
            const bool left = isnan(v) ? (nd.default_left != 0) : (v <= nd.threshold);
            node = left ? nd.left : nd.right;
        } else if (nd.kind == kSubset) {
            const int32_t v = cat[static_cast<long long>(nd.col) * rows + r];
            const bool left = (v < 0) ? (nd.default_left != 0) : (in_left[nd.aux + v] != 0);
            node = left ? nd.left : nd.right;
        } else {  // Multiway
            const int32_t v = cat[static_cast<long long>(nd.col) * rows + r];
            const int32_t child = (v < 0) ? -1 : child_of_value[nd.aux + v];
            if (child < 0) { out[r] = nd.majority; return; }  // value never seen at this node in training
            node = child;
        }
    }
}

}  // namespace

std::vector<int32_t> gpu_predict(GpuContext& ctx, const DecisionTree& tree, const Dataset& d, double* ms_out) {
    auto t0 = std::chrono::steady_clock::now();
    // ---- flatten the tree ----
    const std::vector<Node>& nodes = tree.nodes();
    std::vector<FlatNode> flat(nodes.size());
    std::vector<int32_t> cov;
    std::vector<uint8_t> inl;
    size_t ncont = 0, ncat = 0;  // columns the dataset has
    ncont = d.n_rows ? d.cont.size() / d.n_rows : 0;
    ncat = d.n_rows ? d.cat.size() / d.n_rows : 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Node& n = nodes[i];
        FlatNode& f = flat[i];
        f.threshold = n.threshold;
        f.col = n.col;
        f.left = n.left;
        f.right = n.right;
        f.majority = n.majority;
        f.default_left = n.default_left ? 1 : 0;
        f.aux = 0;
        f.nv = 0;
        switch (n.kind) {
            case SplitKind::None: f.kind = kLeaf; break;
            case SplitKind::Threshold: f.kind = kThreshold; break;
            case SplitKind::Multiway:
                f.kind = kMultiway;
                f.aux = static_cast<int32_t>(cov.size());
                f.nv = static_cast<int32_t>(n.child_of_value.size());
                cov.insert(cov.end(), n.child_of_value.begin(), n.child_of_value.end());
                break;
            case SplitKind::Subset:
                f.kind = kSubset;
                f.aux = static_cast<int32_t>(inl.size());
                f.nv = static_cast<int32_t>(n.in_left.size());
                inl.insert(inl.end(), n.in_left.begin(), n.in_left.end());
                break;
        }
    }
    std::vector<int32_t> out(d.n_rows);
    if (d.n_rows == 0) { if (ms_out) *ms_out = 0; return out; }

    // ---- device buffers: tree + one chunk of rows, sized to the remaining budget ----
    struct Buf { void* p; size_t b; };
    std::vector<Buf> bufs;
    auto alloc = [&](size_t bytes, const char* what) {
        bytes = std::max<size_t>(bytes, 1);
        void* p = ctx.alloc(bytes, what);
        bufs.push_back({p, bytes});
        return p;
    };
    try {
        const size_t per_row = ncont * sizeof(double) + ncat * sizeof(int32_t) + sizeof(int32_t);
        const size_t tree_bytes = std::max<size_t>(flat.size() * sizeof(FlatNode), 1) +
                                  std::max<size_t>(cov.size() * sizeof(int32_t), 1) + std::max<size_t>(inl.size(), 1);
        // "--gpu-mem-mb min": the smallest budget that predicts at all (tree + 1024-row chunks).
        if (ctx.min_mode())
            ctx.set_budget_bytes(ctx.used_bytes() + tree_bytes + std::max<size_t>(std::min<size_t>(d.n_rows, 1024), 1) * per_row + 3);
        auto* d_nodes = static_cast<FlatNode*>(alloc(flat.size() * sizeof(FlatNode), "tree"));
        auto* d_cov = static_cast<int32_t*>(alloc(cov.size() * sizeof(int32_t), "tree"));
        auto* d_inl = static_cast<uint8_t*>(alloc(inl.size(), "tree"));
        CUDA_CHECK(cudaMemcpy(d_nodes, flat.data(), flat.size() * sizeof(FlatNode), cudaMemcpyHostToDevice));
        if (!cov.empty()) CUDA_CHECK(cudaMemcpy(d_cov, cov.data(), cov.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!inl.empty()) CUDA_CHECK(cudaMemcpy(d_inl, inl.data(), inl.size(), cudaMemcpyHostToDevice));

        // Rows per chunk: whatever fits the remaining budget (3 buffers, each >= 1 byte).
        const size_t left = ctx.budget_bytes() > ctx.used_bytes() + 3 ? ctx.budget_bytes() - ctx.used_bytes() - 3 : 0;
        const size_t chunk = std::min<size_t>(d.n_rows, left / per_row);
        if (chunk == 0) throw std::runtime_error("GPU memory budget too small for prediction (needs the tree plus "
                                                 + std::to_string(per_row) + " bytes per row)");
        auto* d_cont = static_cast<double*>(alloc(chunk * ncont * sizeof(double), "predict rows"));
        auto* d_cat = static_cast<int32_t*>(alloc(chunk * ncat * sizeof(int32_t), "predict rows"));
        auto* d_out = static_cast<int32_t*>(alloc(chunk * sizeof(int32_t), "predict rows"));
        for (size_t r0 = 0; r0 < d.n_rows; r0 += chunk) {
            const size_t m = std::min(chunk, d.n_rows - r0);
            // Column-major source: copy rows [r0, r0+m) of every column into a dense block.
            if (ncont)
                CUDA_CHECK(cudaMemcpy2D(d_cont, m * sizeof(double), d.cont.data() + r0, d.n_rows * sizeof(double),
                                        m * sizeof(double), ncont, cudaMemcpyHostToDevice));
            if (ncat)
                CUDA_CHECK(cudaMemcpy2D(d_cat, m * sizeof(int32_t), d.cat.data() + r0, d.n_rows * sizeof(int32_t),
                                        m * sizeof(int32_t), ncat, cudaMemcpyHostToDevice));
            const unsigned blocks = static_cast<unsigned>((m + 255) / 256);
            predict_kernel<<<blocks, 256>>>(d_nodes, d_cov, d_inl, d_cont, d_cat, static_cast<long long>(m), d_out);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(out.data() + r0, d_out, m * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
    } catch (...) {
        for (auto& b : bufs) ctx.release(b.p, b.b);
        throw;
    }
    for (auto& b : bufs) ctx.release(b.p, b.b);
    if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}
