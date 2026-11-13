#include "tree.h"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <sstream>
#include <utility>

namespace {

constexpr double kEps = 1e-12;  // "improvement" and tie-breaking tolerance

int32_t majority_class(const std::vector<int32_t>& counts) {
    int32_t best = 0;  // ties -> lowest class id
    for (size_t c = 1; c < counts.size(); ++c)
        if (counts[c] > counts[best]) best = static_cast<int32_t>(c);
    return best;
}

std::vector<int32_t> class_counts(const Dataset& d, const std::vector<int32_t>& rows, int k) {
    std::vector<int32_t> counts(k, 0);
    for (int32_t r : rows) ++counts[d.labels[r]];
    return counts;
}

// ---- continuous: binary split A <= t, thresholds at midpoints of adjacent distinct values ----
SplitCandidate eval_continuous(const Dataset& d, const AttrInfo& a, int32_t attr,
                               const std::vector<int32_t>& rows, Metric m, int k, double parent_imp) {
    SplitCandidate best;
    best.attr = attr;
    best.kind = SplitKind::Threshold;
    const double* col = d.cont_col(a.col);

    std::vector<std::pair<double, int32_t>> vals;
    vals.reserve(rows.size());
    std::vector<int32_t> miss(k, 0);
    int32_t n_miss = 0;
    for (int32_t r : rows) {
        double v = col[r];
        if (std::isnan(v)) { ++miss[d.labels[r]]; ++n_miss; }
        else vals.emplace_back(v, d.labels[r]);
    }
    if (vals.size() < 2) return best;
    std::sort(vals.begin(), vals.end());

    const int32_t n_known = static_cast<int32_t>(vals.size());
    const int32_t n = n_known + n_miss;
    std::vector<int32_t> total(k, 0), left(k, 0);
    for (const auto& p : vals) ++total[p.second];
    std::vector<int32_t> buf(2 * static_cast<size_t>(k));
    int32_t sizes[2];

    for (int32_t i = 0; i + 1 < n_known; ++i) {
        ++left[vals[i].second];
        if (vals[i].first == vals[i + 1].first) continue;
        const int32_t nl = i + 1, nr = n_known - nl;
        // Rows with a missing value are sent to the larger branch (ties -> left).
        const bool miss_left = nl >= nr;
        for (int c = 0; c < k; ++c) {
            buf[c] = left[c] + (miss_left ? miss[c] : 0);
            buf[k + c] = total[c] - left[c] + (miss_left ? 0 : miss[c]);
        }
        sizes[0] = nl + (miss_left ? n_miss : 0);
        sizes[1] = nr + (miss_left ? 0 : n_miss);
        // Under gainratio the threshold is chosen by information gain (C4.5); the
        // ratio is computed afterwards, at the chosen threshold only.
        PartitionScore ps = score_partition(m == Metric::GainRatio ? Metric::Gain : m, parent_imp,
                                            buf.data(), sizes, 2, k, n);
        if (!ps.valid) continue;
        if (!best.valid || ps.score > best.score + kEps) {
            double lo = vals[i].first, hi = vals[i + 1].first;
            double t = lo + (hi - lo) / 2.0;
            if (!(t < hi)) t = lo;  // guard against rounding up to hi for adjacent doubles
            best.valid = true;
            best.score = ps.score;
            best.gain = ps.gain;
            best.child_impurity = ps.child_impurity;
            best.split_info = ps.split_info;
            best.threshold = t;
            best.default_left = miss_left;
        }
    }
    if (best.valid && m == Metric::GainRatio) {
        if (best.split_info < 1e-12) best.valid = false;  // cannot happen for a 2-way split; guard anyway
        else best.score = best.gain / best.split_info;
    }
    return best;
}

// Per-category class counts for a categorical attribute over `rows`.
// Returns ids of categories present (count > 0), ascending.
std::vector<int32_t> category_counts(const Dataset& d, const AttrInfo& a, const std::vector<int32_t>& rows,
                                     int k, std::vector<int32_t>& counts, std::vector<int32_t>& sizes) {
    const int32_t nv = static_cast<int32_t>(a.categories.size());
    counts.assign(static_cast<size_t>(nv) * k, 0);
    sizes.assign(nv, 0);
    const int32_t* col = d.cat_col(a.col);
    for (int32_t r : rows) {
        int32_t v = col[r];  // training rows are always encoded (>= 0)
        ++counts[static_cast<size_t>(v) * k + d.labels[r]];
        ++sizes[v];
    }
    std::vector<int32_t> present;
    for (int32_t v = 0; v < nv; ++v)
        if (sizes[v] > 0) present.push_back(v);
    return present;
}

// ---- categorical multiway split (gain, gainratio) ----
SplitCandidate eval_multiway(const Dataset& d, const AttrInfo& a, int32_t attr,
                             const std::vector<int32_t>& rows, Metric m, int k, double parent_imp) {
    SplitCandidate best;
    best.attr = attr;
    best.kind = SplitKind::Multiway;
    std::vector<int32_t> counts, sizes;
    std::vector<int32_t> present = category_counts(d, a, rows, k, counts, sizes);
    best.branch_vals = present;
    if (present.size() < 2) return best;  // one value only: no split possible
    PartitionScore ps = score_partition(m, parent_imp, counts.data(), sizes.data(),
                                        static_cast<int>(sizes.size()), k,
                                        static_cast<int32_t>(rows.size()));
    best.valid = ps.valid;
    best.score = ps.score;
    best.gain = ps.gain;
    best.child_impurity = ps.child_impurity;
    best.split_info = ps.split_info;
    return best;
}

// ---- categorical binary subset split (gini) ----
SplitCandidate eval_subset(const Dataset& d, const AttrInfo& a, int32_t attr,
                           const std::vector<int32_t>& rows, Metric m, int k, double parent_imp,
                           int max_subset_values) {
    SplitCandidate best;
    best.attr = attr;
    best.kind = SplitKind::Subset;
    std::vector<int32_t> counts, sizes;
    std::vector<int32_t> present = category_counts(d, a, rows, k, counts, sizes);
    const int pv = static_cast<int>(present.size());
    if (pv < 2) return best;
    const int32_t n = static_cast<int32_t>(rows.size());

    std::vector<int32_t> buf(2 * static_cast<size_t>(k));
    int32_t bsizes[2];
    std::vector<uint8_t> is_left(pv);

    auto try_partition = [&]() {
        std::fill(buf.begin(), buf.end(), 0);
        bsizes[0] = bsizes[1] = 0;
        for (int i = 0; i < pv; ++i) {
            int side = is_left[i] ? 0 : 1;
            const int32_t v = present[i];
            for (int c = 0; c < k; ++c) buf[side * k + c] += counts[static_cast<size_t>(v) * k + c];
            bsizes[side] += sizes[v];
        }
        PartitionScore ps = score_partition(m, parent_imp, buf.data(), bsizes, 2, k, n);
        if (!ps.valid) return;
        if (!best.valid || ps.score > best.score + kEps) {
            best.valid = true;
            best.score = ps.score;
            best.gain = ps.gain;
            best.child_impurity = ps.child_impurity;
            best.split_info = ps.split_info;
            best.left_vals.clear();
            best.right_vals.clear();
            for (int i = 0; i < pv; ++i) (is_left[i] ? best.left_vals : best.right_vals).push_back(present[i]);
            // Values not present at this node (and unseen test values) go to the larger branch.
            best.default_left = bsizes[0] >= bsizes[1];
        }
    };

    if (pv <= max_subset_values) {
        // present[0] is fixed on the left; enumerate the other pv-1 values' sides.
        // That gives every unordered 2-partition exactly once: 2^(pv-1) - 1 of them.
        const uint32_t full = (1u << (pv - 1)) - 1u;
        for (uint32_t mask = 0; mask < full; ++mask) {
            is_left[0] = 1;
            for (int i = 1; i < pv; ++i) is_left[i] = (mask >> (i - 1)) & 1u;
            try_partition();
        }
    } else {
        // One-vs-rest fallback.
        for (int j = 0; j < pv; ++j) {
            for (int i = 0; i < pv; ++i) is_left[i] = (i == j);
            try_partition();
        }
    }
    return best;
}

std::string join_values(const AttrInfo& a, const std::vector<int32_t>& ids) {
    std::string s = "{";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ",";
        s += a.categories[ids[i]];
    }
    return s + "}";
}

std::string fmt_num(double v) {
    std::ostringstream os;
    os.precision(10);
    os << v;
    return os.str();
}

std::string counts_str(const Schema& s, const std::vector<int32_t>& counts, int32_t n) {
    std::ostringstream os;
    os << "[n=" << n << ":";
    for (size_t c = 0; c < counts.size(); ++c) os << " " << s.classes[c] << "=" << counts[c];
    os << "]";
    return os.str();
}

}  // namespace

int select_best(std::vector<SplitCandidate>& cands, Metric m, double* avg_gain_out) {
    // Gain ratio (C4.5, Han/Kamber/Pei 8.2.2): only attributes whose information gain is at
    // least the average gain of the candidate attributes are eligible. "Candidates" are the
    // attributes that admit a valid split at this node. If every gain is 0 the average is 0,
    // all are eligible, every ratio is 0, and the caller's no-improvement rule makes a leaf.
    double avg = 0.0;
    int nvalid = 0;
    for (const auto& c : cands)
        if (c.valid) { avg += c.gain; ++nvalid; }
    if (nvalid > 0) avg /= nvalid;
    if (avg_gain_out) *avg_gain_out = avg;

    int best = -1;
    for (size_t i = 0; i < cands.size(); ++i) {
        SplitCandidate& c = cands[i];
        c.eligible = c.valid && (m != Metric::GainRatio || c.gain >= avg - kEps);
        if (!c.eligible) continue;
        if (best < 0 || c.score > cands[best].score + kEps) best = static_cast<int>(i);  // ties -> lowest attr
    }
    return best;
}

SplitCandidate evaluate_attribute(const Dataset& d, const Schema& s, const std::vector<int32_t>& rows,
                                  int32_t attr, const TreeParams& p, const std::vector<int32_t>& counts) {
    const int k = s.num_classes();
    const double parent_imp = impurity(p.metric, counts.data(), k, static_cast<int32_t>(rows.size()));
    const AttrInfo& a = s.attrs[attr];
    if (a.type == AttrType::Continuous) return eval_continuous(d, a, attr, rows, p.metric, k, parent_imp);
    if (p.metric == Metric::Gini) return eval_subset(d, a, attr, rows, p.metric, k, parent_imp, p.max_subset_values);
    return eval_multiway(d, a, attr, rows, p.metric, k, parent_imp);
}

std::string describe_split(const Schema& s, const SplitCandidate& c) {
    if (c.attr < 0) return "-";
    const AttrInfo& a = s.attrs[c.attr];
    switch (c.kind) {
        case SplitKind::Threshold:
            return c.valid ? a.name + " <= " + fmt_num(c.threshold) : "(no threshold)";
        case SplitKind::Multiway:
            return "multiway " + join_values(a, c.branch_vals);
        case SplitKind::Subset:
            return c.valid ? join_values(a, c.left_vals) + " | " + join_values(a, c.right_vals) : "(one value)";
        default:
            return "-";
    }
}

void DecisionTree::fit(const Dataset& d, const Schema& s, const TreeParams& p) {
    nodes_.clear();
    const int k = s.num_classes();
    const int32_t n_attrs = static_cast<int32_t>(s.attrs.size());

    struct Work {
        int32_t node;
        std::vector<int32_t> rows;
        std::vector<uint8_t> used;  // categorical attributes already used by a multiway split on this path
    };
    std::vector<Work> stack;
    {
        Work root;
        root.node = 0;
        root.rows.resize(d.n_rows);
        for (size_t r = 0; r < d.n_rows; ++r) root.rows[r] = static_cast<int32_t>(r);
        root.used.assign(n_attrs, 0);
        nodes_.emplace_back();
        nodes_[0].depth = 0;
        stack.push_back(std::move(root));
    }

    while (!stack.empty()) {
        Work w = std::move(stack.back());
        stack.pop_back();
        const int32_t idx = w.node;
        {
            Node& nd = nodes_[idx];
            nd.n = static_cast<int32_t>(w.rows.size());
            nd.counts = class_counts(d, w.rows, k);
            nd.majority = majority_class(nd.counts);
        }
        const Node& nd = nodes_[idx];

        // Stopping rules.
        bool pure = false;
        for (int c = 0; c < k; ++c) if (nd.counts[c] == nd.n) pure = true;
        if (pure || nd.n == 0) continue;
        if (p.max_depth >= 0 && nd.depth >= p.max_depth) continue;
        if (nd.n < p.min_samples_split) continue;

        std::vector<SplitCandidate> cands;
        for (int32_t a = 0; a < n_attrs; ++a) {
            if (w.used[a]) continue;
            cands.push_back(evaluate_attribute(d, s, w.rows, a, p, nd.counts));
        }
        const int bi = select_best(cands, p.metric, nullptr);
        if (bi < 0) continue;                         // no attributes left / no valid split
        SplitCandidate best = std::move(cands[bi]);
        if (best.score <= kEps) continue;             // no improvement

        // Turn the node into an internal node and partition its rows.
        const AttrInfo& a = s.attrs[best.attr];
        const int32_t child_depth = nd.depth + 1;
        std::vector<uint8_t> child_used = w.used;
        std::vector<std::vector<int32_t>> parts;
        std::vector<int32_t> child_idx;

        if (best.kind == SplitKind::Threshold || best.kind == SplitKind::Subset) {
            parts.resize(2);
            std::vector<uint8_t> in_left;
            if (best.kind == SplitKind::Threshold) {
                const double* col = d.cont_col(a.col);
                for (int32_t r : w.rows) {
                    double v = col[r];
                    bool left = std::isnan(v) ? best.default_left : (v <= best.threshold);
                    parts[left ? 0 : 1].push_back(r);
                }
            } else {
                in_left.assign(a.categories.size(), best.default_left ? 1 : 0);
                for (int32_t v : best.left_vals) in_left[v] = 1;
                for (int32_t v : best.right_vals) in_left[v] = 0;
                const int32_t* col = d.cat_col(a.col);
                for (int32_t r : w.rows) parts[in_left[col[r]] ? 0 : 1].push_back(r);
            }
            const int32_t l = static_cast<int32_t>(nodes_.size());
            nodes_.emplace_back();
            nodes_.emplace_back();
            Node& me = nodes_[idx];  // re-fetch after growth
            me.left = l;
            me.right = l + 1;
            me.in_left = std::move(in_left);
            me.left_vals = best.left_vals;
            me.right_vals = best.right_vals;
            child_idx = {l, l + 1};
        } else {  // Multiway
            child_used[best.attr] = 1;
            const int32_t nv = static_cast<int32_t>(a.categories.size());
            std::vector<int32_t> child_of_value(nv, -1);
            std::vector<int32_t> branch_child;
            for (int32_t v : best.branch_vals) {
                child_of_value[v] = static_cast<int32_t>(nodes_.size());
                branch_child.push_back(child_of_value[v]);
                child_idx.push_back(child_of_value[v]);
                nodes_.emplace_back();
            }
            parts.resize(best.branch_vals.size());
            const int32_t* col = d.cat_col(a.col);
            const int32_t first = child_idx.front();
            for (int32_t r : w.rows) parts[child_of_value[col[r]] - first].push_back(r);
            Node& me = nodes_[idx];
            me.child_of_value = std::move(child_of_value);
            me.branch_vals = best.branch_vals;
            me.branch_child = std::move(branch_child);
        }
        Node& me = nodes_[idx];
        me.kind = best.kind;
        me.attr = best.attr;
        me.col = a.col;
        me.score = best.score;
        me.threshold = best.threshold;
        me.default_left = best.default_left;

        // Push children in reverse so they are processed in order (deterministic DFS).
        for (size_t i = child_idx.size(); i-- > 0;) {
            nodes_[child_idx[i]].depth = child_depth;
            Work cw;
            cw.node = child_idx[i];
            cw.rows = std::move(parts[i]);
            cw.used = child_used;
            stack.push_back(std::move(cw));
        }
    }
}

int32_t DecisionTree::predict_row(const Dataset& d, size_t r) const {
    // NOTE: assumes `d` was encoded with the same schema the tree was trained on.
    int32_t idx = 0;
    while (true) {
        const Node& nd = nodes_[idx];
        switch (nd.kind) {
            case SplitKind::None:
                return nd.majority;
            case SplitKind::Threshold: {
                double v = d.cont_col(nd.col)[r];
                bool left = std::isnan(v) ? nd.default_left : (v <= nd.threshold);
                idx = left ? nd.left : nd.right;
                break;
            }
            case SplitKind::Subset: {
                int32_t v = d.cat_col(nd.col)[r];
                bool left = (v < 0) ? nd.default_left : (nd.in_left[v] != 0);
                idx = left ? nd.left : nd.right;
                break;
            }
            case SplitKind::Multiway: {
                int32_t v = d.cat_col(nd.col)[r];
                int32_t child = (v < 0) ? -1 : nd.child_of_value[v];
                if (child < 0) return nd.majority;  // value never seen at this node in training
                idx = child;
                break;
            }
        }
    }
}

std::vector<int32_t> DecisionTree::predict(const Dataset& d) const {
    std::vector<int32_t> out(d.n_rows);
    for (size_t r = 0; r < d.n_rows; ++r) out[r] = predict_row(d, r);
    return out;
}

size_t DecisionTree::num_leaves() const {
    size_t n = 0;
    for (const auto& nd : nodes_) if (nd.kind == SplitKind::None) ++n;
    return n;
}

int DecisionTree::depth() const {
    int dmax = 0;
    for (const auto& nd : nodes_) dmax = std::max(dmax, static_cast<int>(nd.depth));
    return dmax;
}

void DecisionTree::print(std::ostream& os, const Schema& s) const {
    if (nodes_.empty()) return;
    const Node& root = nodes_[0];
    os << "root " << counts_str(s, root.counts, root.n);
    if (root.kind == SplitKind::None) os << " => " << s.classes[root.majority];
    os << "\n";
    print_node(os, s, 0, "");
}

void DecisionTree::print_node(std::ostream& os, const Schema& s, int32_t idx, const std::string& prefix) const {
    const Node& nd = nodes_[idx];
    if (nd.kind == SplitKind::None) return;
    const AttrInfo& a = s.attrs[nd.attr];

    std::vector<std::pair<std::string, int32_t>> branches;
    switch (nd.kind) {
        case SplitKind::Threshold:
            branches.emplace_back(a.name + " <= " + fmt_num(nd.threshold), nd.left);
            branches.emplace_back(a.name + " > " + fmt_num(nd.threshold), nd.right);
            break;
        case SplitKind::Subset:
            branches.emplace_back(a.name + " in " + join_values(a, nd.left_vals), nd.left);
            branches.emplace_back(a.name + " in " + join_values(a, nd.right_vals), nd.right);
            break;
        case SplitKind::Multiway:
            for (size_t i = 0; i < nd.branch_vals.size(); ++i)
                branches.emplace_back(a.name + " = " + a.categories[nd.branch_vals[i]], nd.branch_child[i]);
            break;
        default:
            break;
    }
    for (size_t i = 0; i < branches.size(); ++i) {
        const bool last = (i + 1 == branches.size());
        const Node& ch = nodes_[branches[i].second];
        os << prefix << (last ? "`-- " : "|-- ") << branches[i].first << " " << counts_str(s, ch.counts, ch.n);
        if (ch.kind == SplitKind::None) os << " => " << s.classes[ch.majority];
        os << "\n";
        print_node(os, s, branches[i].second, prefix + (last ? "    " : "|   "));
    }
}
