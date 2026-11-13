// Decision tree induction (ID3 / C4.5 gain ratio / CART Gini).
#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include "dataset.h"
#include "metrics.h"

enum class SplitKind {
    None,      // leaf
    Threshold, // continuous: A <= t goes left, A > t goes right
    Multiway,  // categorical: one branch per value present at the node
    Subset     // categorical binary: A in left_vals goes left, otherwise right
};

// Best split found for one attribute at one node (also used for --show-root-scores).
struct SplitCandidate {
    bool valid = false;
    bool eligible = false;     // set by select_best(): valid and (gainratio) gain >= average gain
    SplitKind kind = SplitKind::None;
    int32_t attr = -1;
    double score = 0;          // value maximized: gain | gain ratio | gini reduction
    double gain = 0;           // impurity reduction (information gain or Gini reduction)
    double child_impurity = 0; // Info_A(D) or Gini_A(D)
    double split_info = 0;     // SplitInfo_A(D)
    double threshold = 0;      // Threshold
    bool default_left = true;  // Threshold: where missing values go; Subset: where unseen values go
    std::vector<int32_t> left_vals, right_vals; // Subset: category ids present at the node
    std::vector<int32_t> branch_vals;           // Multiway: category ids present at the node
};

// Nodes are stored in one flat array; children are referenced by index.
struct Node {
    int32_t depth = 0;
    int32_t n = 0;
    int32_t majority = 0;
    std::vector<int32_t> counts; // per class

    SplitKind kind = SplitKind::None;
    int32_t attr = -1;
    int32_t col = -1;             // storage column of `attr` in Dataset::cont or Dataset::cat
    double score = 0;
    double threshold = 0;
    bool default_left = true;
    int32_t left = -1, right = -1;        // Threshold / Subset
    std::vector<uint8_t> in_left;         // Subset: per category id
    std::vector<int32_t> left_vals, right_vals; // Subset: for printing
    std::vector<int32_t> child_of_value;  // Multiway: per category id, -1 = no branch
    std::vector<int32_t> branch_vals;     // Multiway: values with a branch, ascending id
    std::vector<int32_t> branch_child;    // Multiway: child index for each branch_vals entry
};

struct TreeParams {
    Metric metric = Metric::Gain;
    int max_depth = -1;          // -1 = unlimited; root has depth 0
    int min_samples_split = 2;   // nodes with fewer rows become leaves
    int max_subset_values = 12;  // Gini categorical: exhaustive subsets up to this many values
};

// Evaluate the best split on one attribute over `rows`.
SplitCandidate evaluate_attribute(const Dataset& d, const Schema& s, const std::vector<int32_t>& rows,
                                  int32_t attr, const TreeParams& p, const std::vector<int32_t>& counts);

// Choose the best candidate (attribute order = vector order). Sets `eligible` on each
// candidate. Returns the index of the winner or -1. Under gainratio applies the C4.5
// average-gain constraint; `avg_gain_out` (optional) receives the average gain.
int select_best(std::vector<SplitCandidate>& cands, Metric m, double* avg_gain_out);

class DecisionTree {
public:
    void fit(const Dataset& d, const Schema& s, const TreeParams& p);
    int32_t predict_row(const Dataset& d, size_t r) const;
    std::vector<int32_t> predict(const Dataset& d) const;
    void print(std::ostream& os, const Schema& s) const;

    size_t num_nodes() const { return nodes_.size(); }
    size_t num_leaves() const;
    int depth() const;
    const std::vector<Node>& nodes() const { return nodes_; }

private:
    void print_node(std::ostream& os, const Schema& s, int32_t idx, const std::string& prefix) const;
    std::vector<Node> nodes_;
};

// Human-readable description of a candidate split, e.g. "income in {low,medium} | {high}".
std::string describe_split(const Schema& s, const SplitCandidate& c);
