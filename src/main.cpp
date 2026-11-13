// dtree: decision tree induction for classification (ID3 gain, C4.5 gain ratio, CART Gini).
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dataset.h"
#include "metrics.h"
#include "tree.h"
#ifdef DTREE_CUDA
#include "gpu.h"
#endif

namespace {

// Nodes with fewer rows than this are grown on the CPU in the hybrid (GPU) build.
// Chosen by measurement; see README "GPU build".
constexpr int32_t kDefaultGpuMinRows = 512;

void usage(std::FILE* f) {
    std::fprintf(f,
        "usage: dtree --train train.csv [--test test.csv] --metric gain|gainratio|gini\n"
        "             [--max-depth N] [--min-samples-split N] [--label-col NAME|INDEX]\n"
        "             [--categorical col1,col2,...] [--print-tree] [--show-root-scores]\n"
        "             [--predictions out.csv]\n"
        "       dtree --train data.csv --describe [--label-col ..] [--categorical ..]\n"
        "             (print the inferred schema and exit)\n"
#ifdef DTREE_CUDA
        "GPU build: [--gpu-mem-mb N|min] (device memory budget; default half the free memory;\n"
        "           'min' = smallest that works) [--gpu-min-rows N] (smaller nodes grow on the CPU;\n"
        "           default %d)\n", kDefaultGpuMinRows
#else
        "testing:  [--levelwise [--gpu-min-rows N] [--levelwise-batch N]] grows the tree with the\n"
        "          hybrid level-wise driver and CPU histograms (the GPU build's code path)\n"
#endif
    );
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) out.push_back(item);
    return out;
}

int parse_int(const char* flag, const char* v) {
    char* end = nullptr;
    long x = std::strtol(v, &end, 10);
    if (*v == '\0' || *end != '\0') throw std::runtime_error(std::string(flag) + ": not an integer: " + v);
    return static_cast<int>(x);
}

// Peak resident set size of this process in KB. Linux keeps getrusage()'s ru_maxrss
// across fork+exec, so a child of a large parent (e.g. a Python driver) would
// report the parent's size. VmHWM belongs to this process's own address space, so
// it is read first; ru_maxrss is only a fallback.
long peak_rss_kb() {
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        long kb = -1;
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) break;
        std::fclose(f);
        if (kb > 0) return kb;
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return ru.ru_maxrss;  // kilobytes on Linux
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void show_root_scores(const Dataset& d, const Schema& s, const TreeParams& p) {
    std::vector<int32_t> rows(d.n_rows);
    for (size_t r = 0; r < d.n_rows; ++r) rows[r] = static_cast<int32_t>(r);
    std::vector<int32_t> counts(s.num_classes(), 0);
    for (int32_t r : rows) ++counts[d.labels[r]];
    const double parent = impurity(p.metric, counts.data(), s.num_classes(), static_cast<int32_t>(d.n_rows));

    std::vector<SplitCandidate> cands;
    SplitFinder finder(d, s, p);
    for (int32_t a = 0; a < static_cast<int32_t>(s.attrs.size()); ++a)
        cands.push_back(finder.evaluate(rows.data(), static_cast<int32_t>(rows.size()), a, counts));
    double avg_gain = 0.0;
    const int best = select_best(cands, p.metric, &avg_gain);

    const bool gini = p.metric == Metric::Gini;
    std::printf("Root attribute scores (metric=%s, n=%zu)\n", metric_name(p.metric), d.n_rows);
    std::printf("  %s = %.3f\n", gini ? "Gini(D)" : "Info(D)", parent);
    switch (p.metric) {
        case Metric::Gain:
            std::printf("  %-16s %-40s %10s %8s\n", "attribute", "split", "Info_A(D)", "Gain");
            break;
        case Metric::GainRatio:
            std::printf("  average gain over candidate attributes = %.3f (gain >= average is eligible)\n", avg_gain);
            std::printf("  %-16s %-40s %8s %10s %10s %9s\n", "attribute", "split", "Gain", "SplitInfo", "GainRatio",
                        "eligible");
            break;
        case Metric::Gini:
            std::printf("  %-16s %-40s %10s %8s\n", "attribute", "best binary split", "Gini_A(D)", "dGini");
            break;
    }
    for (const auto& c : cands) {
        const std::string& name = s.attrs[c.attr].name;
        const std::string split = describe_split(s, c);
        if (!c.valid) {
            std::printf("  %-16s %-40s %10s\n", name.c_str(), split.c_str(), "n/a");
            continue;
        }
        switch (p.metric) {
            case Metric::Gain:
                std::printf("  %-16s %-40s %10.3f %8.3f\n", name.c_str(), split.c_str(), c.child_impurity, c.gain);
                break;
            case Metric::GainRatio:
                std::printf("  %-16s %-40s %8.3f %10.3f %10.3f %9s\n", name.c_str(), split.c_str(), c.gain,
                            c.split_info, c.score, c.eligible ? "yes" : "no");
                break;
            case Metric::Gini:
                std::printf("  %-16s %-40s %10.3f %8.3f\n", name.c_str(), split.c_str(), c.child_impurity, c.gain);
                break;
        }
    }
    if (best >= 0)
        std::printf("  Best: %s  (%s, score=%.3f)%s\n", s.attrs[best].name.c_str(),
                    describe_split(s, cands[best]).c_str(), cands[best].score,
                    cands[best].score <= 1e-12 ? "  -- no improvement, root stays a leaf" : "");
    else
        std::printf("  Best: none (no valid split at root)\n");

    // Machine-readable, full precision (used by tests/test_textbook.sh).
    std::printf("root_impurity metric=%s value=%.6f\n", metric_name(p.metric), parent);
    for (const auto& c : cands) {
        std::printf("root_score metric=%s attr=%s valid=%d eligible=%d score=%.6f gain=%.6f child_impurity=%.6f "
                    "split_info=%.6f split=\"%s\"\n",
                    metric_name(p.metric), s.attrs[c.attr].name.c_str(), c.valid ? 1 : 0, c.eligible ? 1 : 0, c.score, c.gain,
                    c.child_impurity, c.split_info, describe_split(s, c).c_str());
    }
    std::printf("root_best metric=%s attr=%s\n", metric_name(p.metric),
                best >= 0 ? s.attrs[best].name.c_str() : "none");
}

void write_predictions(const std::string& path, const Schema& s, const Dataset& d,
                       const std::vector<int32_t>& pred) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "row,actual,predicted\n";
    for (size_t r = 0; r < d.n_rows; ++r) {
        out << r << "," << (d.labels[r] >= 0 ? s.classes[d.labels[r]] : "<unseen>") << ","
            << s.classes[pred[r]] << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string train_path, test_path, pred_path;
    LoadOptions lopts;
    TreeParams params;
    bool have_metric = false, print_tree = false, root_scores = false, describe = false;
    int32_t gpu_min_rows = kDefaultGpuMinRows;
#ifdef DTREE_CUDA
    int64_t gpu_mem_mb = 0;
#else
    bool levelwise = false;
    int32_t levelwise_batch = 1 << 30;
#endif

    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* flag) -> const char* {
                if (i + 1 >= argc) throw std::runtime_error(std::string(flag) + " requires a value");
                return argv[++i];
            };
            if (a == "--train") train_path = need("--train");
            else if (a == "--test") test_path = need("--test");
            else if (a == "--metric") {
                const char* v = need("--metric");
                if (!parse_metric(v, params.metric))
                    throw std::runtime_error(std::string("--metric: expected gain|gainratio|gini, got ") + v);
                have_metric = true;
            }
            else if (a == "--max-depth") params.max_depth = parse_int("--max-depth", need("--max-depth"));
            else if (a == "--min-samples-split")
                params.min_samples_split = parse_int("--min-samples-split", need("--min-samples-split"));
            else if (a == "--label-col") lopts.label_col = need("--label-col");
            else if (a == "--categorical") lopts.force_categorical = split_commas(need("--categorical"));
            else if (a == "--print-tree") print_tree = true;
            else if (a == "--describe") describe = true;
            else if (a == "--show-root-scores") root_scores = true;
            else if (a == "--predictions") pred_path = need("--predictions");
            else if (a == "--gpu-min-rows") gpu_min_rows = parse_int("--gpu-min-rows", need("--gpu-min-rows"));
#ifdef DTREE_CUDA
            else if (a == "--gpu-mem-mb") {
                const char* v = need("--gpu-mem-mb");
                gpu_mem_mb = std::strcmp(v, "min") == 0 ? -1 : parse_int("--gpu-mem-mb", v);
                if (gpu_mem_mb == 0 || gpu_mem_mb < -1) throw std::runtime_error("--gpu-mem-mb must be > 0 or 'min'");
            }
#else
            else if (a == "--levelwise") levelwise = true;
            else if (a == "--levelwise-batch") levelwise_batch = parse_int("--levelwise-batch", need("--levelwise-batch"));
            else if (a == "--gpu-mem-mb") throw std::runtime_error("--gpu-mem-mb is only available in dtree_cuda");
#endif
            else if (a == "-h" || a == "--help") { usage(stdout); return 0; }
            else throw std::runtime_error("unknown option: " + a);
        }
        if (train_path.empty() || (!have_metric && !describe)) {
            usage(stderr);
            return 2;
        }
        if (params.max_depth < -1) throw std::runtime_error("--max-depth must be >= 0");
        if (params.min_samples_split < 2) throw std::runtime_error("--min-samples-split must be >= 2");
        if (gpu_min_rows < 1) throw std::runtime_error("--gpu-min-rows must be >= 1");

        // load_ms covers parsing and encoding the training file and the test file (if given).
        auto t_load = std::chrono::steady_clock::now();
        Dataset train;
        Schema schema = load_training(train_path, lopts, train);
        if (describe) {
            // One line per attribute, as inferred by the loader, then the label.
            int ncat = 0, ncont = 0;
            for (const auto& a : schema.attrs) {
                if (a.type == AttrType::Categorical) {
                    ++ncat;
                    std::printf("attr name=%s type=categorical values=%zu\n", a.name.c_str(), a.categories.size());
                } else {
                    ++ncont;
                    std::printf("attr name=%s type=continuous\n", a.name.c_str());
                }
            }
            std::printf("label name=%s classes=%d\n", schema.label_name.c_str(), schema.num_classes());
            std::printf("DESCRIBE rows=%zu attributes=%zu categorical=%d continuous=%d classes=%d\n", train.n_rows,
                        schema.attrs.size(), ncat, ncont, schema.num_classes());
            return 0;
        }
        Dataset test;
        const bool have_test = !test_path.empty();
        if (have_test) test = load_with_schema(test_path, schema);
        const double load_ms = ms_since(t_load);

        if (root_scores) show_root_scores(train, schema, params);

        DecisionTree tree;
        std::vector<int32_t> train_pred, test_pred;
        double train_ms = 0, predict_ms = 0, predict_test_ms = 0;
#ifdef DTREE_CUDA
        // gpu_init_ms: context creation. transfer_ms: building and uploading the training
        // codes/labels (excluded from train_ms). train_ms: everything else in training:
        // rank precomputation, level-wise growth, CPU small-node subtrees.
        GpuContext ctx(gpu_mem_mb);
        GpuHistStats gst;
        LevelwiseStats lst;
        double rank_ms = 0;
        {
            auto t0 = std::chrono::steady_clock::now();
            auto t_rank = std::chrono::steady_clock::now();
            SplitFinder finder(train, schema, params);
            rank_ms = ms_since(t_rank);
            {
                std::unique_ptr<NodeHistogrammer> hist = make_gpu_histogrammer(ctx, train, finder, gpu_min_rows, &gst);
                tree.fit_levelwise(train, schema, params, finder, *hist, gpu_min_rows, &lst);
            }  // device training buffers released here
            train_ms = ms_since(t0) - gst.transfer_ms;
        }
        // predict_ms: GPU prediction of the training set plus the test set, including the
        // uploads of the rows and the tree; predict_test_ms: the test set alone.
        double ms = 0;
        train_pred = gpu_predict(ctx, tree, train, &ms);
        predict_ms += ms;
        if (have_test) {
            test_pred = gpu_predict(ctx, tree, test, &ms);
            predict_ms += ms;
            predict_test_ms = ms;
        }
#else
        auto t0 = std::chrono::steady_clock::now();
        if (levelwise) {
            SplitFinder finder(train, schema, params);
            CpuHistogrammer hist(train, finder, levelwise_batch);
            tree.fit_levelwise(train, schema, params, finder, hist, gpu_min_rows, nullptr);
        } else {
            tree.fit(train, schema, params);
        }
        train_ms = ms_since(t0);

        // predict_ms covers predicting the training set plus the test set (if given);
        // predict_test_ms is the test set alone (NA without --test).
        t0 = std::chrono::steady_clock::now();
        train_pred = tree.predict(train);
        auto t_test = std::chrono::steady_clock::now();
        if (have_test) test_pred = tree.predict(test);
        predict_test_ms = ms_since(t_test);
        predict_ms = ms_since(t0);
#endif

        if (print_tree) {
            std::cout << "Decision tree (metric=" << metric_name(params.metric) << ")\n";
            tree.print(std::cout, schema);
            std::cout.flush();
        }
        if (!pred_path.empty()) {
            if (have_test) write_predictions(pred_path, schema, test, test_pred);
            else write_predictions(pred_path, schema, train, train_pred);
        }

        char test_acc[32] = "NA", test_ms[32] = "NA";
        if (have_test) std::snprintf(test_ms, sizeof test_ms, "%.3f", predict_test_ms);
        if (have_test) std::snprintf(test_acc, sizeof test_acc, "%.6f", accuracy(test_pred, test.labels));
#ifdef DTREE_CUDA
        const GpuInfo& gi = ctx.info();
        std::printf("GPU name=\"%s\" cc=%d.%d mem_total_mb=%.0f mem_free_mb=%.0f\n", gi.name.c_str(), gi.cc_major,
                    gi.cc_minor, gi.total_bytes / 1048576.0, gi.free_bytes / 1048576.0);
#endif
        std::printf("SUMMARY metric=%s train_rows=%zu attributes=%zu nodes=%zu leaves=%zu depth=%d "
                    "train_acc=%.6f test_acc=%s load_ms=%.3f train_ms=%.3f predict_ms=%.3f predict_test_ms=%s peak_rss_kb=%ld",
                    metric_name(params.metric), train.n_rows, schema.attrs.size(), tree.num_nodes(),
                    tree.num_leaves(), tree.depth(), accuracy(train_pred, train.labels), test_acc, load_ms, train_ms,
                    predict_ms, test_ms, peak_rss_kb());
#ifdef DTREE_CUDA
        // train_ms = cpu_rank_ms + hist_ms + cpu_score_ms + cpu_small_ms + cpu_other_ms, where
        // hist_ms = hist_kernel_ms + hist_d2h_ms + idx_h2d_ms + hist_other_ms (memset, launch/sync).
        const double hist_other = lst.hist_ms - gst.kernel_ms - gst.d2h_ms - gst.idx_h2d_ms;
        const double cpu_other = train_ms - rank_ms - lst.hist_ms - lst.score_ms - lst.small_ms;
        std::printf(" gpu_init_ms=%.3f transfer_ms=%.3f cpu_rank_ms=%.3f hist_ms=%.3f hist_kernel_ms=%.3f "
                    "hist_d2h_ms=%.3f idx_h2d_ms=%.3f hist_other_ms=%.3f cpu_score_ms=%.3f cpu_small_ms=%.3f "
                    "cpu_other_ms=%.3f levels=%ld batches=%ld gpu_nodes=%ld cpu_subtrees=%ld gpu_min_rows=%d "
                    "gpu_mem_budget_mb=%.1f gpu_peak_mb=%.1f code_bytes=%zu",
                    ctx.init_ms(), gst.transfer_ms, rank_ms, lst.hist_ms, gst.kernel_ms, gst.d2h_ms, gst.idx_h2d_ms,
                    hist_other, lst.score_ms, lst.small_ms, cpu_other, lst.levels, lst.batches, lst.gpu_nodes,
                    lst.small_subtrees, gpu_min_rows, ctx.budget_bytes() / 1048576.0, ctx.peak_bytes() / 1048576.0,
                    gst.code_bytes);
#endif
        std::printf("\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dtree: error: %s\n", e.what());  // same prefix in both builds
        return 1;
    }
    return 0;
}
