#!/usr/bin/env python3
"""Figures for the report -> results/figures/*.png and *.pdf.

Reads results/bench_cv_summary.csv, bench_depth.csv, bench_scaling.csv,
compare.csv / compare_summary.csv, perf_before_after.csv and dataset_stats.csv.

Design rules: categorical colors in a fixed slot order (a validated
colorblind-safe palette). Bars always start at zero. Magnitudes spanning orders of
magnitude (tree size, fit time) are shown as dots on a log axis, not as log bars.
Never two y-scales on one axis. Recessive grid; legend on every multi-series chart.

usage: plot.py
"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

# Reference palette (light), fixed slot order: blue, orange, aqua, yellow, magenta, green.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, MUTED, GRID, REF = "#0b0b0b", "#52514e", "#8a8985", "#e4e3de", "#6f6e69"
METRICS = ["gain", "gainratio", "gini"]
METRIC_LABEL = {"gain": "information gain", "gainratio": "gain ratio", "gini": "Gini"}
METRIC_COLOR = dict(zip(METRICS, SLOTS))
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
DS_LABEL = {"covertype_50k": "covertype\n50k", "covertype_200k": "covertype\n200k", "covertype": "covertype\n581k"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "text.color": INK,
})


def read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  results/figures/{name}.png / .pdf")


def ds_ticks(ax, names):
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([DS_LABEL.get(n, n) for n in names])
    ax.grid(axis="x", visible=False)


def grouped_bars(ax, names, series, values, errors, colors, width=0.8):
    n = len(series)
    w = width / n
    for i, s in enumerate(series):
        xs = [j - width / 2 + w * (i + 0.5) for j in range(len(names))]
        ax.bar(xs, values[s], w * 0.92, color=colors[i], label=s, yerr=errors.get(s) if errors else None,
               error_kw={"elinewidth": 0.9, "ecolor": INK2, "capsize": 2}, zorder=2)


# ------------------------------------------------------------------------- figures

def fig_cv_accuracy():
    rows = read("bench_cv_summary.csv")
    stats = {r["dataset"]: float(r["majority_baseline"]) for r in read("dataset_stats.csv") or []}
    if not rows:
        return
    names = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    get = {(r["dataset"], r["metric"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    vals = {METRIC_LABEL[m]: [100 * float(get[d, m]["test_acc_mean"]) for d in names] for m in METRICS}
    errs = {METRIC_LABEL[m]: [100 * float(get[d, m]["test_acc_std"]) for d in names] for m in METRICS}
    grouped_bars(ax, names, [METRIC_LABEL[m] for m in METRICS], vals, errs, SLOTS)
    for j, d in enumerate(names):
        if d in stats:
            ax.plot([j - 0.45, j + 0.45], [100 * stats[d]] * 2, color=INK, lw=1.2, zorder=3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("test accuracy (%)")
    ds_ticks(ax, names)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=INK, lw=1.2))
    labels.append("majority-class baseline")
    ax.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("5-fold CV test accuracy by attribute selection measure (mean ± std)", pad=24)
    save(fig, "cv_accuracy")


def fig_tree_size():
    rows = read("bench_cv_summary.csv")
    if not rows:
        return
    names = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    get = {(r["dataset"], r["metric"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, m in enumerate(METRICS):
        xs = [j + (i - 1) * 0.22 for j in range(len(names))]
        ax.scatter(xs, [float(get[d, m]["nodes_mean"]) for d in names], s=36, color=METRIC_COLOR[m],
                   edgecolor="white", linewidth=1.2, label=METRIC_LABEL[m], zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("nodes (mean over 5 folds, log scale)")
    ds_ticks(ax, names)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Fully grown tree size", pad=24)
    save(fig, "tree_size")


def fig_depth():
    rows = read("bench_depth.csv")
    if not rows:
        return
    depths = ["1", "2", "3", "5", "8", "10", "15", "20", "30", "none"]
    names = [d for d in ["adult", "connect4", "covertype_200k"] if any(r["dataset"] == d for r in rows)]
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.4), sharey=False)
    for ax, d in zip(axes, names):
        for m in METRICS:
            sel = {r["max_depth"]: r for r in rows if r["dataset"] == d and r["metric"] == m}
            xs = range(len(depths))
            ax.plot(xs, [100 * float(sel[x]["test_acc"]) for x in depths], color=METRIC_COLOR[m], lw=2,
                    marker="o", ms=4)
            ax.plot(xs, [100 * float(sel[x]["train_acc"]) for x in depths], color=METRIC_COLOR[m], lw=1.4,
                    ls=(0, (3, 2)))
        ax.set_xticks(range(len(depths)))
        ax.set_xticklabels(depths)
        ax.set_xlabel("--max-depth")
        ax.set_title(d.replace("_", " "))
        ax.set_ylabel("accuracy (%)")
    handles = [Line2D([0], [0], color=METRIC_COLOR[m], lw=2) for m in METRICS]
    handles += [Line2D([0], [0], color=INK2, lw=2, marker="o", ms=4), Line2D([0], [0], color=INK2, lw=1.4, ls=(0, (3, 2)))]
    fig.legend(handles, [METRIC_LABEL[m] for m in METRICS] + ["test", "train"], ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "depth_sweep")


def fig_scaling():
    rows = read("bench_scaling.csv")
    if not rows:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for impl, variant, color, ls, label in (
            [("dtree", m, METRIC_COLOR[m], "-", f"dtree {METRIC_LABEL[m]}") for m in METRICS]
            + [("sklearn", "gini", REF, (0, (4, 2)), "sklearn tree (gini)"),
               ("sklearn", "entropy", REF, (0, (1, 1.5)), "sklearn tree (entropy)")]):
        sel = sorted((r for r in rows if r["impl"] == impl and r["variant"] == variant), key=lambda r: int(r["rows"]))
        if not sel:
            continue
        xs = [int(r["rows"]) for r in sel]
        a1.plot(xs, [float(r["train_ms"]) / 1000 for r in sel], color=color, ls=ls, lw=2, marker="o", ms=4,
                label=label)
        a2.plot(xs, [float(r["peak_rss_kb"]) / 1024 for r in sel], color=color, ls=ls, lw=2, marker="o", ms=4,
                label=label)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training rows (covertype subsamples, log scale)")
    a1.set_ylabel("train time (s, log scale)")
    a2.set_ylabel("peak RSS (MB, log scale)")
    a1.set_title("Training time vs rows")
    a2.set_title("Peak memory vs rows")
    a2.text(0.98, 0.03, "memory does not depend on the measure: the three dtree\nlines coincide, as do the two sklearn lines. sklearn RSS\nincludes the Python runtime and pandas data loading",
            transform=a2.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
    a1.text(0.98, 0.03, "all points use shuffled row order", transform=a1.transAxes, ha="right", va="bottom",
            fontsize=7.5, color=INK2)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "scaling")


def fig_compare():
    rows = read("compare_summary.csv")
    if not rows:
        return
    names = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    best = {r["dataset"]: r["classifier"] for r in rows if r["best_dtree"] == "1"}
    get = {(r["dataset"], r["classifier"]): r for r in rows}
    series = [("dtree (best measure)", None), ("naive Bayes", "nb"), ("k-NN (k=5)", "knn"),
              ("random forest (100)", "rf"), ("sklearn tree (gini)", "dt_gini")]
    if any(r["classifier"] == "dtree_tuned" for r in rows):
        series.append(("dtree tuned (depth + measure on validation)", "dtree_tuned"))

    def row(d, key):
        return get.get((d, best[d] if key is None else key))

    def num(r, k):
        return float(r[k]) if r and r.get(k) not in ("", None) else None

    # accuracy
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(series)
    for i, (label, key) in enumerate(series):
        for j, d in enumerate(names):
            r = row(d, key)
            x = j - 0.4 + w * (i + 0.5)
            v = num(r, "test_acc_mean")
            if v is None:
                ax.text(x, 2, "timeout" if r and "timeout" in r["status"] else "n/a", rotation=90, ha="center",
                        va="bottom", fontsize=7, color=INK2)
                continue
            ax.bar(x, 100 * v, w * 0.92, color=SLOTS[i], yerr=100 * (num(r, "test_acc_std") or 0),
                   error_kw={"elinewidth": 0.9, "ecolor": INK2, "capsize": 2}, zorder=2,
                   label=label if j == 0 or not ax.get_legend_handles_labels()[1].count(label) else None)
    ax.set_ylim(0, 100)
    ax.set_ylabel("test accuracy (%), 5-fold CV")
    ds_ticks(ax, names)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("dtree vs scikit-learn classifiers: accuracy", pad=40)
    save(fig, "compare_accuracy")

    # fit time (dots, log scale)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, (label, key) in enumerate(series):
        xs, ys = [], []
        for j, d in enumerate(names):
            v = num(row(d, key), "fit_ms_mean")
            if v is not None:
                xs.append(j - 0.3 + i * 0.12)
                ys.append(v / 1000)
            elif row(d, key) is not None:
                ax.text(j - 0.3 + i * 0.12, 0.002, "×", ha="center", color=SLOTS[i], fontsize=10)
        ax.scatter(xs, ys, s=34, color=SLOTS[i], edgecolor="white", linewidth=1.2, label=label, zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("fit time (s, log scale)")
    ds_ticks(ax, names)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    any_timeout = any("timeout" in r["status"] for r in rows)
    ax.set_title("Fit time per fold, single-threaded" + ("  (× = timeout)" if any_timeout else ""), pad=40)
    ax.text(0.99, 0.02, "dtree: tree growth only (CSV loading excluded); sklearn: pipeline.fit incl. one-hot/scaling",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
    save(fig, "compare_fit_time")


def fig_before_after():
    rows = read("perf_before_after.csv")
    if not rows:
        return
    rows = [r for r in rows if r["max_depth"] == "none"]
    names = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    get = {(r["dataset"], r["metric"]): r for r in rows}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((a1, "train_speedup", "Training speedup (v0 time / new time)"),
                           (a2, "rss_ratio", "Peak memory reduction (v0 RSS / new RSS)")):
        vals = {METRIC_LABEL[m]: [float(get[d, m][key]) for d in names] for m in METRICS}
        grouped_bars(ax, names, [METRIC_LABEL[m] for m in METRICS], vals, None, SLOTS)
        ax.axhline(1.0, color=INK, lw=1, zorder=3)
        ax.set_ylim(0, None)
        ax.set_ylabel("factor (×)")
        ax.set_title(title)
        ds_ticks(ax, names)
        ax.tick_params(axis="x", labelsize=7.5)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.04, "fully grown trees, 70/30 split, median of 3 runs; line at 1× = no change",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "before_after")


def main():
    for f in (fig_cv_accuracy, fig_tree_size, fig_depth, fig_scaling, fig_compare, fig_before_after):
        f()


if __name__ == "__main__":
    main()
