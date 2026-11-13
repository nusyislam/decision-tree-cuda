#!/usr/bin/env python3
"""Benchmark suite for ./dtree. All runs are serial; dtree is single-threaded.

  cv       5-fold stratified CV (data/processed/<name>.folds.csv over <name>.csv), all three
           metrics. Per fold: test accuracy, macro-F1, nodes, leaves, depth, load_ms,
           train_ms, predict_ms, predict_test_ms, peak_rss_kb. Each configuration runs
           --runs times (default 3); timings and peak RSS are the median of those runs.
           -> results/bench_cv.csv (per fold), results/bench_cv_summary.csv (mean, std)
  depth    --max-depth in {1,2,3,5,8,10,15,20,30,none} on adult, connect4 and
           covertype_200k (70/30 split), all metrics: train/test accuracy and size.
           Single run (no timings recorded). -> results/bench_depth.csv
  scaling  Training on all rows of covertype subsamples (10k ... 400k, and the full 581k
           in shuffled order; all points have random row order), all
           metrics, train_ms and peak_rss_kb (median of --runs). Includes the sklearn
           DecisionTreeClassifier (gini, entropy) reference, each run in its own
           subprocess. -> results/bench_scaling.csv
  machine  -> results/machine.txt

usage: run_bench.py [cv|depth|scaling|machine|all ...] [--runs 3] [--datasets a,b]
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchlib import (CV_DATASETS, DTREE, METRICS, PROC, RESULTS, ROOT, SINGLE_THREAD_ENV,  # noqa: E402
                      median_runs, peak_rss_kb, read_folds, read_lines, run_dtree, write_csv, write_fold_files)

DEPTH_DATASETS = ["adult", "connect4", "covertype_200k"]
DEPTHS = ["1", "2", "3", "5", "8", "10", "15", "20", "30", "none"]
SCALING = [("covertype_10k", 10_000), ("covertype_25k", 25_000), ("covertype_50k", 50_000),
           ("covertype_100k", 100_000), ("covertype_200k", 200_000), ("covertype_400k", 400_000),
           ("covertype_581k", 581_012)]  # all shuffled; see make_splits.py on row order
TIMED = ["load_ms", "train_ms", "predict_ms", "predict_test_ms", "peak_rss_kb"]


def macro_f1(pred_path):
    from sklearn.metrics import f1_score
    actual, pred = [], []
    with open(pred_path) as fh:
        next(fh)
        for ln in fh:
            _, a, p = ln.rstrip("\n").split(",")
            actual.append(a)
            pred.append(p)
    labels = sorted(set(actual) | set(pred))
    return f1_score(actual, pred, labels=labels, average="macro", zero_division=0)


# ----------------------------------------------------------------------------- cv

def bench_cv(datasets, runs):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tr, te, pred = (os.path.join(tmp, f) for f in ("train.csv", "test.csv", "pred.csv"))
        for name in datasets:
            header, lines = read_lines(name)
            folds = read_folds(name)
            for fold in range(5):
                write_fold_files(header, lines, folds, fold, tr, te)
                for metric in METRICS:
                    base = ["--train", tr, "--test", te, "--metric", metric]
                    first = run_dtree(base + ["--predictions", pred])
                    f1 = macro_f1(pred)
                    rest = [run_dtree(base) for _ in range(runs - 1)]
                    med = median_runs([first] + rest, TIMED)
                    row = {"dataset": name, "fold": fold, "metric": metric,
                           "train_rows": int(first["train_rows"]), "test_acc": float(first["test_acc"]),
                           "macro_f1": round(f1, 6), "nodes": int(first["nodes"]), "leaves": int(first["leaves"]),
                           "depth": int(first["depth"]), "runs": runs,
                           **{k: round(v, 3) for k, v in med.items()}}
                    rows.append(row)
                    print(f"  cv {name:<15} fold {fold} {metric:<9} acc={row['test_acc']:.4f} "
                          f"f1={row['macro_f1']:.4f} nodes={row['nodes']:>6} train_ms={row['train_ms']:>9.1f} "
                          f"rss_MB={row['peak_rss_kb'] / 1024:>5.0f}", flush=True)
    write_csv(os.path.join(RESULTS, "bench_cv.csv"), rows)

    summary = []
    for name in datasets:
        for metric in METRICS:
            sel = [r for r in rows if r["dataset"] == name and r["metric"] == metric]
            out = {"dataset": name, "metric": metric, "folds": len(sel)}
            for k in ["test_acc", "macro_f1", "nodes", "leaves", "depth"] + TIMED:
                vals = [float(r[k]) for r in sel]
                out[f"{k}_mean"] = round(statistics.mean(vals), 6)
                out[f"{k}_std"] = round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0
            summary.append(out)
    write_csv(os.path.join(RESULTS, "bench_cv_summary.csv"), summary)
    print("-> results/bench_cv.csv, results/bench_cv_summary.csv")


# -------------------------------------------------------------------------- depth

def bench_depth():
    rows = []
    for name in DEPTH_DATASETS:
        for metric in METRICS:
            for depth in DEPTHS:
                args = ["--train", os.path.join(PROC, f"{name}.train.csv"),
                        "--test", os.path.join(PROC, f"{name}.test.csv"), "--metric", metric]
                if depth != "none":
                    args += ["--max-depth", depth]
                s = run_dtree(args)
                rows.append({"dataset": name, "metric": metric, "max_depth": depth,
                             "train_acc": float(s["train_acc"]), "test_acc": float(s["test_acc"]),
                             "nodes": int(s["nodes"]), "leaves": int(s["leaves"]), "depth": int(s["depth"])})
                print(f"  depth {name:<15} {metric:<9} max_depth={depth:<4} train={float(s['train_acc']):.4f} "
                      f"test={float(s['test_acc']):.4f} nodes={s['nodes']}", flush=True)
    write_csv(os.path.join(RESULTS, "bench_depth.csv"), rows)
    print("-> results/bench_depth.csv")


# ------------------------------------------------------------------------ scaling

def sk_child(path, criterion):
    """Subprocess body: fit sklearn's tree on all rows of `path`, print JSON timings and memory."""
    import numpy as np
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier
    df = pd.read_csv(path)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy()
    rss_before = peak_rss_kb()
    t0 = time.perf_counter()
    DecisionTreeClassifier(criterion=criterion, random_state=0).fit(X, y)
    fit_ms = 1000 * (time.perf_counter() - t0)
    print(json.dumps({"fit_ms": fit_ms, "rss_before_fit_kb": rss_before,
                      "peak_rss_kb": peak_rss_kb()}))


def bench_scaling(runs):
    rows = []
    for name, n in SCALING:
        path = os.path.join(PROC, f"{name}.csv")
        for metric in METRICS:
            med = median_runs([run_dtree(["--train", path, "--metric", metric]) for _ in range(runs)],
                              ["load_ms", "train_ms", "peak_rss_kb"])
            rows.append({"impl": "dtree", "variant": metric, "rows": n, "train_ms": round(med["train_ms"], 3),
                         "load_ms": round(med["load_ms"], 3), "peak_rss_kb": int(med["peak_rss_kb"]),
                         "rss_before_fit_kb": "", "runs": runs})
            print(f"  scaling dtree   {metric:<9} rows={n:>7} train_ms={med['train_ms']:>9.1f} "
                  f"rss_MB={med['peak_rss_kb'] / 1024:>6.0f}", flush=True)
        for crit in ("gini", "entropy"):
            res = []
            for _ in range(runs):
                p = subprocess.run([sys.executable, os.path.abspath(__file__), "_sk_child", path, crit],
                                   capture_output=True, text=True, check=True, env=SINGLE_THREAD_ENV)
                res.append(json.loads(p.stdout.strip().splitlines()[-1]))
            med = {k: statistics.median(r[k] for r in res) for k in res[0]}
            rows.append({"impl": "sklearn", "variant": crit, "rows": n, "train_ms": round(med["fit_ms"], 3),
                         "load_ms": "", "peak_rss_kb": int(med["peak_rss_kb"]),
                         "rss_before_fit_kb": int(med["rss_before_fit_kb"]), "runs": runs})
            print(f"  scaling sklearn {crit:<9} rows={n:>7} fit_ms={med['fit_ms']:>11.1f} "
                  f"rss_MB={med['peak_rss_kb'] / 1024:>6.0f} (before fit {med['rss_before_fit_kb'] / 1024:.0f})",
                  flush=True)
    write_csv(os.path.join(RESULTS, "bench_scaling.csv"), rows)
    print("-> results/bench_scaling.csv")


# ------------------------------------------------------------------------ machine

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def write_machine():
    import numpy
    import pandas
    import sklearn
    mk = subprocess.run(["make", "-C", ROOT, "-n", "-B", "dtree", "dtree_debug"], capture_output=True, text=True).stdout
    flags = [" ".join(t for t in ln.split() if t.startswith("-") and t not in ("-o",))
             for ln in mk.replace("\\\n", " ").splitlines() if "g++" in ln or "c++" in ln]
    flags = [f"dtree: {flags[0]}", f"dtree_debug: {flags[1]}"] if len(flags) == 2 else flags
    text = "\n".join([
        f"date:         {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"cpu:          {sh('lscpu | grep -m1 \"Model name\" | cut -d: -f2-').strip()}",
        f"logical cpus: {os.cpu_count()}  (all benchmarks single-threaded, serial)",
        f"cores/socket: {sh('lscpu | grep -m1 \"Core(s) per socket\" | cut -d: -f2-').strip()}",
        f"ram:          {sh('free -h | awk \"/^Mem:/{print \\$2}\"')}",
        f"os:           {sh('. /etc/os-release && echo $PRETTY_NAME')}  kernel {platform.release()}",
        f"compiler:     {sh('g++ --version | head -1')}",
        "build flags:  " + " | ".join(flags),
        f"dtree commit: {sh('git -C ' + ROOT + ' rev-parse --short HEAD')}"
        + (" (dirty)" if sh('git -C ' + ROOT + ' status --porcelain -- src') else ""),
        f"python:       {platform.python_version()}  numpy {numpy.__version__}  pandas {pandas.__version__}  "
        f"scikit-learn {sklearn.__version__}",
        "threads:      OMP/OPENBLAS/MKL/BLIS_NUM_THREADS=1 for sklearn subprocesses; n_jobs=1",
    ])
    with open(os.path.join(RESULTS, "machine.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_sk_child":
        return sk_child(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["all"], choices=["cv", "depth", "scaling", "machine", "all"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--datasets", default=",".join(CV_DATASETS), help="datasets for the CV part")
    a = ap.parse_args()
    if not os.path.exists(DTREE):
        sys.exit("build ./dtree first (make)")
    parts = {"cv", "depth", "scaling", "machine"} if "all" in a.parts else set(a.parts)
    os.makedirs(RESULTS, exist_ok=True)
    if "machine" in parts:
        write_machine()
    if "cv" in parts:
        bench_cv(a.datasets.split(","), a.runs)
    if "depth" in parts:
        bench_depth()
    if "scaling" in parts:
        bench_scaling(a.runs)


if __name__ == "__main__":
    main()
