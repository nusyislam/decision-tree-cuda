// GPU interface for dtree_cuda. Plain C++ (no CUDA types), so main.cpp and tree.cpp
// are compiled by the same host compiler in both builds; only gpu_*.cu go through nvcc.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dataset.h"
#include "tree.h"

struct GpuInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0;
    size_t total_bytes = 0, free_bytes = 0;  // at initialization
};

// Device memory accounting shared by training and prediction. Every device
// allocation dtree_cuda makes goes through this object and is checked against the
// budget (--gpu-mem-mb); peak_bytes is the high-water mark of those allocations
// (it excludes the CUDA context itself).
class GpuContext {
public:
    // budget_mb > 0: explicit budget; 0: default (half of the free device memory at
    // init); -1: "min" (the smallest budget that works: one node per batch).
    explicit GpuContext(int64_t budget_mb);
    ~GpuContext();
    const GpuInfo& info() const { return info_; }
    double init_ms() const { return init_ms_; }
    bool min_mode() const { return min_mode_; }
    size_t budget_bytes() const { return budget_; }
    void set_budget_bytes(size_t b) { budget_ = b; }
    size_t used_bytes() const { return used_; }
    size_t peak_bytes() const { return peak_; }
    void* alloc(size_t bytes, const char* what);  // throws std::runtime_error if over budget
    void release(void* p, size_t bytes);

private:
    GpuInfo info_;
    double init_ms_ = 0;
    bool min_mode_ = false;
    size_t budget_ = 0, used_ = 0, peak_ = 0;
};

struct GpuHistStats {
    double transfer_ms = 0;  // building + copying the training codes and labels to the device (once)
    double kernel_ms = 0;    // histogram kernels (CUDA events)
    double d2h_ms = 0;       // histogram downloads (CUDA events)
    double idx_h2d_ms = 0;   // per-level row index uploads (CUDA events)
    double wall_ms = 0;      // all wall time inside begin_level/build (includes the three above)
    size_t code_bytes = 0;   // bytes per code (2 = uint16, 4 = int32)
};

// Histograms on the GPU. Construction uploads the training data's bin codes and labels,
// which stay resident until destruction.
std::unique_ptr<NodeHistogrammer> make_gpu_histogrammer(GpuContext& ctx, const Dataset& d, const SplitFinder& finder,
                                                        int32_t min_rows, GpuHistStats* stats);

// Batch prediction on the GPU, one thread per row. Identical to DecisionTree::predict.
// Rows are processed in chunks that fit the remaining budget. ms_out: wall time incl. transfers.
std::vector<int32_t> gpu_predict(GpuContext& ctx, const DecisionTree& tree, const Dataset& d, double* ms_out);
