#include "tree.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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

// ============================================================================ SplitFinder
//
// Continuous attributes: each row's value is replaced once, up front, by its dense
// rank among the attribute's distinct values (-1 = missing). At a node, rows are
// counted into per-rank class histograms, and the distinct ranks present are
// visited in ascending order: either by sorting the (few) ranks touched, or by
// scanning all rank bins, whichever is cheaper. Both give exactly the candidate
// sequence of sorting (value, label) pairs: the same cumulative class counts at
// every boundary between adjacent distinct values, in the same order. Scores and
// tie-breaking are therefore unchanged. No doubles are sorted during growth, and
// 0/1 columns cost one counting pass per node.

SplitFinder::SplitFinder(const Dataset& d, const Schema& s, const TreeParams& p)
    : d_(d), s_(s), p_(p), k_(s.num_classes()) {
    const size_t n = d.n_rows;
    rank_.assign(static_cast<size_t>(s.num_cont) * n, -1);
    distinct_.resize(s.num_cont);
    size_t max_bins = 1, max_cats = 1;
    // Distinct values via an open-addressing hash table on the value's bit pattern
    // (-0.0 is normalized to +0.0 so they share a rank, matching `==`). Each row first
    // gets a provisional id; then only the D distinct values are sorted and the ids
    // remapped to ascending ranks. O(n + D log D) per column instead of O(n log n).
    std::vector<uint64_t> hkeys;
    std::vector<int32_t> hvals;
    std::vector<double> prov_value;
    std::vector<std::pair<double, int32_t>> order;
    std::vector<int32_t> remap;
    for (const AttrInfo& a : s.attrs) {
        if (a.type == AttrType::Categorical) { max_cats = std::max(max_cats, a.categories.size()); continue; }
        const double* col = d.cont_col(a.col);
        int32_t* rk = rank_.data() + static_cast<size_t>(a.col) * n;
        size_t cap = 64;
        hkeys.assign(cap, 0);
        hvals.assign(cap, -1);
        prov_value.clear();
        auto bits_of = [](double v) { uint64_t b; std::memcpy(&b, &v, sizeof b); return b; };
        // splitmix64 finalizer: integer-valued doubles have dozens of trailing zero bits,
        // so the hash must mix high bits down before masking.
        auto slot_of = [](uint64_t b, size_t mask) {
            b ^= b >> 30; b *= 0xBF58476D1CE4E5B9ull;
            b ^= b >> 27; b *= 0x94D049BB133111EBull;
            b ^= b >> 31;
            return static_cast<size_t>(b) & mask;
        };
        for (size_t r = 0; r < n; ++r) {
            double v = col[r];
            if (std::isnan(v)) continue;  // rank stays -1
            if (v == 0.0) v = 0.0;
            const uint64_t b = bits_of(v);
            size_t i = slot_of(b, cap - 1);
            while (hvals[i] >= 0 && hkeys[i] != b) i = (i + 1) & (cap - 1);
            if (hvals[i] < 0) {
                hkeys[i] = b;
                hvals[i] = static_cast<int32_t>(prov_value.size());
                prov_value.push_back(v);
                if (2 * prov_value.size() > cap) {  // grow and rehash at load factor 1/2
                    size_t ncap = cap * 2;
                    std::vector<uint64_t> nk(ncap, 0);
                    std::vector<int32_t> nv(ncap, -1);
                    for (size_t j = 0; j < cap; ++j) {
                        if (hvals[j] < 0) continue;
                        size_t t = slot_of(hkeys[j], ncap - 1);
                        while (nv[t] >= 0) t = (t + 1) & (ncap - 1);
                        nk[t] = hkeys[j];
                        nv[t] = hvals[j];
                    }
                    hkeys.swap(nk);
                    hvals.swap(nv);
                    cap = ncap;
                    rk[r] = static_cast<int32_t>(prov_value.size() - 1);
                    continue;
                }
            }
            rk[r] = hvals[i];
        }
        order.resize(prov_value.size());
        for (size_t i = 0; i < prov_value.size(); ++i) order[i] = {prov_value[i], static_cast<int32_t>(i)};
        std::sort(order.begin(), order.end());
        remap.assign(prov_value.size(), 0);
        std::vector<double>& dv = distinct_[a.col];
        dv.resize(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            dv[i] = order[i].first;
            remap[order[i].second] = static_cast<int32_t>(i);
        }
        for (size_t r = 0; r < n; ++r)
            if (rk[r] >= 0) rk[r] = remap[rk[r]];
        max_bins = std::max(max_bins, dv.size());
    }
    bin_size_.assign(max_bins, 0);
    bin_counts_.assign(max_bins * k_, 0);
    hsize_.assign(std::max(max_bins + 1, max_cats), 0);  // evaluate_hist: per-bin sizes (continuous + missing, or categories)
    touched_.reserve(max_bins);
    cat_counts_.assign(max_cats * k_, 0);
    cat_sizes_.assign(max_cats, 0);
    miss_.assign(k_, 0);
    left_.assign(k_, 0);
    total_.assign(k_, 0);
    buf_.assign(2 * static_cast<size_t>(k_), 0);

    // Histogram layout for the level-wise / GPU path.
    layout_.k = k_;
    layout_.per_node = 0;
    for (const AttrInfo& a : s.attrs) {
        const int32_t bins = a.type == AttrType::Continuous
                                 ? static_cast<int32_t>(distinct_[a.col].size()) + 1  // + missing bin
                                 : static_cast<int32_t>(std::max<size_t>(a.categories.size(), 1));
        layout_.bins.push_back(bins);
        layout_.offset.push_back(layout_.per_node);
        layout_.per_node += static_cast<int64_t>(bins) * k_;
    }
}

int32_t SplitFinder::bin_code(int32_t attr, size_t row) const {
    const AttrInfo& a = s_.attrs[attr];
    if (a.type == AttrType::Continuous) {
        const int32_t q = rank_[static_cast<size_t>(a.col) * d_.n_rows + row];
        return q < 0 ? static_cast<int32_t>(distinct_[a.col].size()) : q;
    }
    return d_.cat[static_cast<size_t>(a.col) * d_.n_rows + row];
}

SplitCandidate SplitFinder::evaluate(const int32_t* rows, int32_t n, int32_t attr, const std::vector<int32_t>& counts) {
    const double parent_imp = impurity(p_.metric, counts.data(), k_, n);
    const AttrInfo& a = s_.attrs[attr];
    if (a.type == AttrType::Continuous) return eval_continuous(rows, n, attr, parent_imp);
    category_counts(rows, n, a);
    if (p_.metric == Metric::Gini) return score_subset(attr, cat_counts_.data(), cat_sizes_.data(), n, parent_imp);
    return score_multiway(attr, cat_counts_.data(), cat_sizes_.data(), n, parent_imp);
}

SplitCandidate SplitFinder::evaluate_hist(int32_t attr, const int32_t* h, int32_t n, const std::vector<int32_t>& counts) {
    const int k = k_;
    const double parent_imp = impurity(p_.metric, counts.data(), k, n);
    const AttrInfo& a = s_.attrs[attr];
    const int32_t bins = layout_.bins[attr];
    if (a.type == AttrType::Continuous) {
        const int32_t D = bins - 1;  // last bin = missing
        touched_.clear();
        for (int32_t q = 0; q < D; ++q) {
            int32_t sz = 0;
            for (int c = 0; c < k; ++c) sz += h[static_cast<size_t>(q) * k + c];
            hsize_[q] = sz;
            if (sz) touched_.push_back(q);  // ascending by construction
        }
        const int32_t* miss = h + static_cast<size_t>(D) * k;
        int32_t n_miss = 0;
        for (int c = 0; c < k; ++c) n_miss += miss[c];
        return scan_continuous(attr, n, n_miss, miss, h, hsize_.data(), parent_imp);
    }
    for (int32_t v = 0; v < bins; ++v) {
        int32_t sz = 0;
        for (int c = 0; c < k; ++c) sz += h[static_cast<size_t>(v) * k + c];
        hsize_[v] = sz;
    }
    if (p_.metric == Metric::Gini) return score_subset(attr, h, hsize_.data(), n, parent_imp);
    return score_multiway(attr, h, hsize_.data(), n, parent_imp);
}

// ---- continuous: binary split A <= t, thresholds at midpoints of adjacent distinct values ----
SplitCandidate SplitFinder::eval_continuous(const int32_t* rows, int32_t n, int32_t attr, double parent_imp) {
    const int k = k_;
    const AttrInfo& a = s_.attrs[attr];
    const int32_t* rk = rank_.data() + static_cast<size_t>(a.col) * d_.n_rows;
    const std::vector<double>& dv = distinct_[a.col];
    const int32_t* lab = d_.labels.data();

    std::fill(miss_.begin(), miss_.end(), 0);
    int32_t n_miss = 0;
    touched_.clear();
    for (int32_t i = 0; i < n; ++i) {
        const int32_t r = rows[i], q = rk[r], y = lab[r];
        if (q < 0) { ++miss_[y]; ++n_miss; continue; }
        if (bin_size_[q]++ == 0) touched_.push_back(q);
        ++bin_counts_[static_cast<size_t>(q) * k + y];
    }
    // Ascending distinct ranks present at this node.
    const size_t mt = touched_.size();
    if (mt > 1) {
        double sort_cost = static_cast<double>(mt) * (std::log2(static_cast<double>(mt)) + 1.0);
        if (sort_cost < static_cast<double>(dv.size())) {
            std::sort(touched_.begin(), touched_.end());
        } else {
            touched_.clear();
            for (int32_t q = 0; q < static_cast<int32_t>(dv.size()); ++q)
                if (bin_size_[q]) touched_.push_back(q);
        }
    }
    SplitCandidate best = scan_continuous(attr, n, n_miss, miss_.data(), bin_counts_.data(), bin_size_.data(), parent_imp);
    // Reset only the bins this node touched.
    for (int32_t q : touched_) {
        bin_size_[q] = 0;
        std::fill_n(bin_counts_.begin() + static_cast<size_t>(q) * k, k, 0);
    }
    return best;
}

// Shared by the CPU (sparse) and histogram (dense) paths. touched_ holds the
// non-empty ranks in ascending order; counts[q*k + c] / sizes[q] are per-rank class
// counts / sizes; miss[c] the missing-value class counts.
SplitCandidate SplitFinder::scan_continuous(int32_t attr, int32_t n, int32_t n_miss, const int32_t* miss,
                                            const int32_t* counts, const int32_t* sizes, double parent_imp) {
    const int k = k_;
    const Metric m = p_.metric;
    const AttrInfo& a = s_.attrs[attr];
    const std::vector<double>& dv = distinct_[a.col];
    SplitCandidate best;
    best.attr = attr;
    best.kind = SplitKind::Threshold;
    const int32_t n_known = n - n_miss;
    if (n_known >= 2 && touched_.size() >= 2) {
        std::fill(total_.begin(), total_.end(), 0);
        std::fill(left_.begin(), left_.end(), 0);
        for (int32_t q : touched_)
            for (int c = 0; c < k; ++c) total_[c] += counts[static_cast<size_t>(q) * k + c];
        int32_t bsizes[2];
        int32_t nl = 0;
        for (size_t j = 0; j + 1 < touched_.size(); ++j) {
            const int32_t q = touched_[j];
            for (int c = 0; c < k; ++c) left_[c] += counts[static_cast<size_t>(q) * k + c];
            nl += sizes[q];
            const int32_t nr = n_known - nl;
            // Rows with a missing value are sent to the larger branch (ties -> left).
            const bool miss_left = nl >= nr;
            for (int c = 0; c < k; ++c) {
                buf_[c] = left_[c] + (miss_left ? miss[c] : 0);
                buf_[k + c] = total_[c] - left_[c] + (miss_left ? 0 : miss[c]);
            }
            bsizes[0] = nl + (miss_left ? n_miss : 0);
            bsizes[1] = nr + (miss_left ? 0 : n_miss);
            // Under gainratio the threshold is chosen by information gain (C4.5); the
            // ratio is computed afterwards, at the chosen threshold only.
            PartitionScore ps = score_partition(m == Metric::GainRatio ? Metric::Gain : m, parent_imp,
                                                buf_.data(), bsizes, 2, k, n);
            if (!ps.valid) continue;
            if (!best.valid || ps.score > best.score + kEps) {
                double lo = dv[q], hi = dv[touched_[j + 1]];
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
    }
    if (best.valid && m == Metric::GainRatio) {
        if (best.split_info < 1e-12) best.valid = false;  // cannot happen for a 2-way split; guard anyway
        else best.score = best.gain / best.split_info;
    }
    return best;
}

// Per-category class counts over `rows` into cat_counts_ / cat_sizes_ (indexed by
// category id, all ids of the attribute).
void SplitFinder::category_counts(const int32_t* rows, int32_t n, const AttrInfo& a) {
    const int k = k_;
    const int32_t nv = static_cast<int32_t>(a.categories.size());
    std::fill_n(cat_counts_.begin(), static_cast<size_t>(nv) * k, 0);
    std::fill_n(cat_sizes_.begin(), nv, 0);
    const int32_t* col = d_.cat_col(a.col);
    const int32_t* lab = d_.labels.data();
    for (int32_t i = 0; i < n; ++i) {
        const int32_t r = rows[i], v = col[r];  // training rows are always encoded (>= 0)
        ++cat_counts_[static_cast<size_t>(v) * k + lab[r]];
        ++cat_sizes_[v];
    }
}

// ---- categorical multiway split (gain, gainratio) ----
SplitCandidate SplitFinder::score_multiway(int32_t attr, const int32_t* counts, const int32_t* sizes, int32_t n,
                                           double parent_imp) {
    const AttrInfo& a = s_.attrs[attr];
    const int32_t nv = static_cast<int32_t>(a.categories.size());
    SplitCandidate best;
    best.attr = attr;
    best.kind = SplitKind::Multiway;
    for (int32_t v = 0; v < nv; ++v)
        if (sizes[v] > 0) best.branch_vals.push_back(v);
    if (best.branch_vals.size() < 2) return best;  // one value only: no split possible
    PartitionScore ps = score_partition(p_.metric, parent_imp, counts, sizes, nv, k_, n);
    best.valid = ps.valid;
    best.score = ps.score;
    best.gain = ps.gain;
    best.child_impurity = ps.child_impurity;
    best.split_info = ps.split_info;
    return best;
}

// ---- categorical binary subset split (gini) ----
SplitCandidate SplitFinder::score_subset(int32_t attr, const int32_t* counts, const int32_t* sizes, int32_t n,
                                         double parent_imp) {
    const int k = k_;
    const Metric m = p_.metric;
    const AttrInfo& a = s_.attrs[attr];
    const int32_t nv = static_cast<int32_t>(a.categories.size());
    SplitCandidate best;
    best.attr = attr;
    best.kind = SplitKind::Subset;
    std::vector<int32_t> present;
    for (int32_t v = 0; v < nv; ++v)
        if (sizes[v] > 0) present.push_back(v);
    const int pv = static_cast<int>(present.size());
    if (pv < 2) return best;

    int32_t bsizes[2];
    std::vector<uint8_t> is_left(pv);

    auto try_partition = [&]() {
        std::fill(buf_.begin(), buf_.end(), 0);
        bsizes[0] = bsizes[1] = 0;
        for (int i = 0; i < pv; ++i) {
            int side = is_left[i] ? 0 : 1;
            const int32_t v = present[i];
            for (int c = 0; c < k; ++c) buf_[side * k + c] += counts[static_cast<size_t>(v) * k + c];
            bsizes[side] += sizes[v];
        }
        PartitionScore ps = score_partition(m, parent_imp, buf_.data(), bsizes, 2, k, n);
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

    if (pv <= p_.max_subset_values) {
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

// ============================================================================ growth
//
// Rows live in one index array; a node owns the range [begin, end). Children are
// formed by a stable partition of the parent's range (through a scratch buffer), so
// no per-node row vectors are allocated. The split chosen for a node depends only on
// its set of rows, its depth and the categorical attributes already used on its
// path -- never on the order in which nodes are processed. That is what lets the
// level-wise (GPU) driver reproduce the depth-first tree exactly; only the internal
// node numbering differs, and nothing printed or predicted depends on it.

bool DecisionTree::init_node(const Dataset& d, const TreeParams& p, int k, int32_t node, const int32_t* rows,
                             int32_t nrows) {
    Node& nd = nodes_[node];
    nd.n = nrows;
    nd.counts.assign(k, 0);
    for (int32_t i = 0; i < nrows; ++i) ++nd.counts[d.labels[rows[i]]];
    nd.majority = majority_class(nd.counts);
    // Stopping rules. Returns true if the node stays a leaf.
    for (int c = 0; c < k; ++c) if (nd.counts[c] == nd.n) return true;  // pure
    if (nd.n == 0) return true;
    if (p.max_depth >= 0 && nd.depth >= p.max_depth) return true;
    if (nd.n < p.min_samples_split) return true;
    return false;
}

bool DecisionTree::choose_split(const TreeParams& p, std::vector<SplitCandidate>& cands, SplitCandidate& best) {
    const int bi = select_best(cands, p.metric, nullptr);
    if (bi < 0) return false;                  // no attributes left / no valid split
    best = std::move(cands[bi]);
    return best.score > kEps;                  // else: no improvement
}

void DecisionTree::apply_split(const Dataset& d, const Schema& s, Scratch& sc, const Work& w, SplitCandidate& best,
                               std::vector<Work>& children) {
    const int32_t node = w.node;
    const int32_t nrows = w.end - w.begin;
    const AttrInfo& a = s.attrs[best.attr];
    const int32_t child_depth = nodes_[node].depth + 1;
    std::vector<uint8_t> child_used = w.used;
    std::vector<int32_t> child_idx, child_begin;
    int32_t* seg = sc.idx.data() + w.begin;
    int32_t* out = sc.tmp.data() + w.begin;

    if (best.kind == SplitKind::Threshold || best.kind == SplitKind::Subset) {
        std::vector<uint8_t> in_left;
        int32_t nl = 0;
        auto distribute = [&](auto goes_left) {
            for (int32_t i = 0; i < nrows; ++i) if (goes_left(seg[i])) out[nl++] = seg[i];
            int32_t j = nl;
            for (int32_t i = 0; i < nrows; ++i) if (!goes_left(seg[i])) out[j++] = seg[i];
        };
        if (best.kind == SplitKind::Threshold) {
            const double* col = d.cont_col(a.col);
            const double t = best.threshold;
            const bool dl = best.default_left;
            distribute([&](int32_t r) { double v = col[r]; return std::isnan(v) ? dl : (v <= t); });
        } else {
            in_left.assign(a.categories.size(), best.default_left ? 1 : 0);
            for (int32_t v : best.left_vals) in_left[v] = 1;
            for (int32_t v : best.right_vals) in_left[v] = 0;
            const int32_t* col = d.cat_col(a.col);
            distribute([&](int32_t r) { return in_left[col[r]] != 0; });
        }
        std::copy(out, out + nrows, seg);
        const int32_t l = static_cast<int32_t>(nodes_.size());
        nodes_.emplace_back();
        nodes_.emplace_back();
        Node& me = nodes_[node];  // re-fetch after growth
        me.left = l;
        me.right = l + 1;
        me.in_left = std::move(in_left);
        me.left_vals = best.left_vals;
        me.right_vals = best.right_vals;
        child_idx = {l, l + 1};
        child_begin = {w.begin, w.begin + nl, w.end};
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
        // Stable counting distribution of the rows into the branches.
        const int32_t nb = static_cast<int32_t>(child_idx.size());
        const int32_t first = child_idx.front();
        const int32_t* col = d.cat_col(a.col);
        sc.bucket.assign(nb + 1, 0);
        for (int32_t i = 0; i < nrows; ++i) ++sc.bucket[child_of_value[col[seg[i]]] - first + 1];
        for (int32_t b = 0; b < nb; ++b) sc.bucket[b + 1] += sc.bucket[b];
        child_begin.resize(nb + 1);
        for (int32_t b = 0; b <= nb; ++b) child_begin[b] = w.begin + sc.bucket[b];
        for (int32_t i = 0; i < nrows; ++i) out[sc.bucket[child_of_value[col[seg[i]]] - first]++] = seg[i];
        std::copy(out, out + nrows, seg);
        Node& me = nodes_[node];
        me.child_of_value = std::move(child_of_value);
        me.branch_vals = best.branch_vals;
        me.branch_child = std::move(branch_child);
    }
    Node& me = nodes_[node];
    me.kind = best.kind;
    me.attr = best.attr;
    me.col = a.col;
    me.score = best.score;
    me.threshold = best.threshold;
    me.default_left = best.default_left;

    // Children in branch order.
    for (size_t i = 0; i < child_idx.size(); ++i) {
        nodes_[child_idx[i]].depth = child_depth;
        children.push_back(Work{child_idx[i], child_begin[i], child_begin[i + 1], child_used});
    }
}

void DecisionTree::grow_subtree(const Dataset& d, const Schema& s, const TreeParams& p, SplitFinder& finder,
                                Scratch& sc, Work root) {
    const int k = s.num_classes();
    const int32_t n_attrs = static_cast<int32_t>(s.attrs.size());
    std::vector<Work> stack;
    stack.push_back(std::move(root));
    std::vector<Work> children;
    while (!stack.empty()) {
        Work w = std::move(stack.back());
        stack.pop_back();
        const int32_t* rows = sc.idx.data() + w.begin;
        const int32_t nrows = w.end - w.begin;
        if (init_node(d, p, k, w.node, rows, nrows)) continue;
        sc.cands.clear();
        for (int32_t a = 0; a < n_attrs; ++a)
            if (!w.used[a]) sc.cands.push_back(finder.evaluate(rows, nrows, a, nodes_[w.node].counts));
        SplitCandidate best;
        if (!choose_split(p, sc.cands, best)) continue;
        children.clear();
        apply_split(d, s, sc, w, best, children);
        // Push in reverse so children are processed in order (deterministic DFS).
        for (size_t i = children.size(); i-- > 0;) stack.push_back(std::move(children[i]));
    }
}

DecisionTree::Work DecisionTree::start(const Dataset& d, const Schema& s, Scratch& sc) {
    nodes_.clear();
    sc.idx.resize(d.n_rows);
    sc.tmp.resize(d.n_rows);
    for (size_t r = 0; r < d.n_rows; ++r) sc.idx[r] = static_cast<int32_t>(r);
    nodes_.emplace_back();
    nodes_[0].depth = 0;
    return Work{0, 0, static_cast<int32_t>(d.n_rows), std::vector<uint8_t>(s.attrs.size(), 0)};
}

void DecisionTree::fit(const Dataset& d, const Schema& s, const TreeParams& p) {
    SplitFinder finder(d, s, p);
    Scratch sc;
    Work root = start(d, s, sc);
    grow_subtree(d, s, p, finder, sc, std::move(root));
}

void DecisionTree::fit_levelwise(const Dataset& d, const Schema& s, const TreeParams& p, SplitFinder& finder,
                                 NodeHistogrammer& hist, int32_t min_rows, LevelwiseStats* stats) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };
    LevelwiseStats st;
    const int k = s.num_classes();
    const int32_t n_attrs = static_cast<int32_t>(s.attrs.size());
    const HistLayout& lay = finder.layout();
    Scratch sc;
    std::vector<Work> level, next, big;
    level.push_back(start(d, s, sc));
    std::vector<NodeRange> ranges;

    while (!level.empty()) {
        ++st.levels;
        next.clear();
        big.clear();
        // Small nodes: the whole subtree on the CPU (depth-first, same code as fit()).
        auto t_small = clk::now();
        for (Work& w : level) {
            if (w.end - w.begin < min_rows) {
                ++st.small_subtrees;
                grow_subtree(d, s, p, finder, sc, std::move(w));
            } else if (!init_node(d, p, k, w.node, sc.idx.data() + w.begin, w.end - w.begin)) {
                big.push_back(std::move(w));
            }
        }
        st.small_ms += ms(t_small);
        if (big.empty()) break;

        // Large nodes: histograms on the device, in batches that fit its memory budget.
        auto t_h = clk::now();
        hist.begin_level(sc.idx.data(), sc.idx.size());
        st.hist_ms += ms(t_h);
        const size_t batch = static_cast<size_t>(std::max<int32_t>(1, hist.max_batch_nodes()));
        for (size_t b0 = 0; b0 < big.size(); b0 += batch) {
            const size_t b1 = std::min(big.size(), b0 + batch);
            ranges.clear();
            for (size_t i = b0; i < b1; ++i) ranges.push_back(NodeRange{big[i].begin, big[i].end});
            t_h = clk::now();
            const int32_t* buffer = hist.build(ranges);
            st.hist_ms += ms(t_h);
            ++st.batches;
            st.gpu_nodes += static_cast<long>(ranges.size());
            for (size_t i = b0; i < b1; ++i) {
                Work& w = big[i];
                const int32_t nrows = w.end - w.begin;
                const int32_t* h = buffer + (i - b0) * static_cast<size_t>(lay.per_node);
                auto t_s = clk::now();
                sc.cands.clear();
                for (int32_t a = 0; a < n_attrs; ++a)
                    if (!w.used[a])
                        sc.cands.push_back(finder.evaluate_hist(a, h + lay.offset[a], nrows, nodes_[w.node].counts));
                SplitCandidate best;
                const bool split = choose_split(p, sc.cands, best);
                st.score_ms += ms(t_s);
                if (split) apply_split(d, s, sc, w, best, next);
            }
        }
        level.swap(next);
    }
    if (stats) *stats = st;
}

// Reference histogrammer on the CPU: same layout and contract as the GPU one. Used
// by `dtree --levelwise` to test the level-wise driver without a GPU.
CpuHistogrammer::CpuHistogrammer(const Dataset& d, const SplitFinder& finder, int32_t max_batch)
    : d_(d), layout_(finder.layout()), max_batch_(max_batch) {
    const size_t n = d.n_rows, na = layout_.bins.size();
    codes_.resize(n * na);
    for (size_t a = 0; a < na; ++a)
        for (size_t r = 0; r < n; ++r) codes_[a * n + r] = finder.bin_code(static_cast<int32_t>(a), r);
}

const int32_t* CpuHistogrammer::build(const std::vector<NodeRange>& nodes) {
    const size_t n = d_.n_rows, na = layout_.bins.size();
    const int k = layout_.k;
    out_.assign(nodes.size() * static_cast<size_t>(layout_.per_node), 0);
    int32_t* out = out_.data();
    for (size_t j = 0; j < nodes.size(); ++j) {
        int32_t* h = out + j * static_cast<size_t>(layout_.per_node);
        for (size_t a = 0; a < na; ++a) {
            const int32_t* code = codes_.data() + a * n;
            int32_t* ha = h + layout_.offset[a];
            for (int32_t i = nodes[j].begin; i < nodes[j].end; ++i) {
                const int32_t r = idx_[i];
                ++ha[static_cast<size_t>(code[r]) * k + d_.labels[r]];
            }
        }
    }
    return out;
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
