#include "metrics.h"

#include <cmath>
#include <cstring>

const char* metric_name(Metric m) {
    switch (m) {
        case Metric::Gain: return "gain";
        case Metric::GainRatio: return "gainratio";
        case Metric::Gini: return "gini";
    }
    return "?";
}

bool parse_metric(const char* s, Metric& m) {
    if (std::strcmp(s, "gain") == 0) { m = Metric::Gain; return true; }
    if (std::strcmp(s, "gainratio") == 0) { m = Metric::GainRatio; return true; }
    if (std::strcmp(s, "gini") == 0) { m = Metric::Gini; return true; }
    return false;
}

double entropy(const int32_t* counts, int k, int32_t n) {
    if (n <= 0) return 0.0;
    double h = 0.0;
    for (int i = 0; i < k; ++i) {
        if (counts[i] <= 0) continue;
        double p = static_cast<double>(counts[i]) / n;
        h -= p * std::log2(p);
    }
    return h;
}

double gini(const int32_t* counts, int k, int32_t n) {
    if (n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < k; ++i) {
        double p = static_cast<double>(counts[i]) / n;
        s += p * p;
    }
    return 1.0 - s;
}

double impurity(Metric m, const int32_t* counts, int k, int32_t n) {
    return m == Metric::Gini ? gini(counts, k, n) : entropy(counts, k, n);
}

PartitionScore score_partition(Metric m, double parent_impurity, const int32_t* counts,
                               const int32_t* sizes, int nb, int k, int32_t n) {
    PartitionScore ps;
    if (n <= 0) return ps;
    int nonempty = 0;
    for (int b = 0; b < nb; ++b) {
        if (sizes[b] <= 0) continue;
        ++nonempty;
        double w = static_cast<double>(sizes[b]) / n;
        ps.child_impurity += w * impurity(m, counts + static_cast<size_t>(b) * k, k, sizes[b]);
        ps.split_info -= w * std::log2(w);
    }
    ps.gain = parent_impurity - ps.child_impurity;
    if (nonempty < 2) return ps;  // not a real split
    if (m == Metric::GainRatio) {
        // Guard: SplitInfo == 0 only when all rows fall in one branch; never divide by ~0.
        if (ps.split_info < 1e-12) return ps;
        ps.score = ps.gain / ps.split_info;
    } else {
        ps.score = ps.gain;
    }
    ps.valid = true;
    return ps;
}

double accuracy(const std::vector<int32_t>& pred, const std::vector<int32_t>& truth) {
    if (truth.empty()) return 0.0;
    size_t ok = 0;
    for (size_t i = 0; i < truth.size(); ++i)
        if (truth[i] >= 0 && pred[i] == truth[i]) ++ok;
    return static_cast<double>(ok) / truth.size();
}
