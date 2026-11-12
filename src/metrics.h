// Impurity measures and evaluation metrics.
#pragma once

#include <cstdint>
#include <vector>

enum class Metric { Gain, GainRatio, Gini };

const char* metric_name(Metric m);
bool parse_metric(const char* s, Metric& m);

// Info(D) = -sum p_i log2 p_i over k class counts summing to n. 0 if n == 0.
double entropy(const int32_t* counts, int k, int32_t n);

// Gini(D) = 1 - sum p_i^2. 0 if n == 0.
double gini(const int32_t* counts, int k, int32_t n);

// Node impurity under the given metric: entropy for gain/gainratio, Gini for gini.
double impurity(Metric m, const int32_t* counts, int k, int32_t n);

// Score of partitioning a node into `nb` branches.
//   counts: nb * k class counts, branch-major; sizes: nb branch sizes; n = sum(sizes).
// Empty branches are ignored.
struct PartitionScore {
    bool valid = false;       // false if the partition is degenerate (e.g. SplitInfo == 0)
    double child_impurity = 0; // Info_A(D) or Gini_A(D): weighted impurity of the branches
    double gain = 0;           // parent impurity - child_impurity
    double split_info = 0;     // SplitInfo_A(D) = -sum |D_j|/|D| log2 |D_j|/|D|
    double score = 0;          // value being maximized: gain, gain ratio, or gini reduction
};
PartitionScore score_partition(Metric m, double parent_impurity, const int32_t* counts,
                               const int32_t* sizes, int nb, int k, int32_t n);

// Fraction of rows where pred == truth. Rows with truth == -1 (unseen label) count as wrong.
double accuracy(const std::vector<int32_t>& pred, const std::vector<int32_t>& truth);
