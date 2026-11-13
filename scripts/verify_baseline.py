#!/usr/bin/env python3
"""Prove ./dtree is output-identical to the v0-baseline tag, then time both.

1. Build the baseline from the git tag (default v0-baseline) into a temp dir,
   with the same flags as the Makefile's -O2 build.
2. Identity check, for every (dataset, metric, max_depth) in results/sanity.csv.
   Each binary is run with --print-tree --show-root-scores --predictions on the
   70/30 split, and again with the training file as --test to get the training-set
   predictions. Compared byte for byte (as SHA-256):
     * stdout (tree, root-score table and lines, SUMMARY), with the timing and
       memory fields removed (load_ms, train_ms, predict_ms, peak_rss_kb)
     * test-set predictions file
     * training-set predictions file
   -> results/baseline_identity.csv
3. Timing: plain runs (no printing), --runs times each (default 3), serial.
   Keeps the median train_ms / predict_ms / peak RSS. Peak RSS is measured
   externally with /usr/bin/time -f %M for BOTH binaries, because v0 reads
   getrusage(ru_maxrss), which Linux carries over from the (Python) parent
   across fork+exec.
   -> results/perf_before_after.csv

usage: verify_baseline.py [--tag v0-baseline] [--runs 3] [--skip-timing]
"""
import argparse
import csv
import hashlib
import os
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
TIMING = re.compile(r" (load_ms|train_ms|predict_ms|predict_test_ms|peak_rss_kb)=\S+")


def build_baseline(tag, tmp):
    src = os.path.join(tmp, "baseline")
    os.makedirs(src)
    archive = subprocess.run(["git", "-C", ROOT, "archive", tag, "src"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", src], input=archive, check=True)
    out = os.path.join(tmp, "dtree_baseline")
    cpp = sorted(os.path.join(src, "src", f) for f in os.listdir(os.path.join(src, "src")) if f.endswith(".cpp"))
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-O2", "-o", out] + cpp,
                   check=True)
    return out


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()[:16]


def args_for(ds, metric, depth):
    a = ["--train", os.path.join(PROC, f"{ds}.train.csv"), "--metric", metric]
    if depth != "none":
        a += ["--max-depth", depth]
    return a


def fingerprint(binary, ds, metric, depth, tmp):
    base = args_for(ds, metric, depth)
    pred_te, pred_tr = os.path.join(tmp, "te.csv"), os.path.join(tmp, "tr.csv")
    p = subprocess.run([binary] + base + ["--test", os.path.join(PROC, f"{ds}.test.csv"), "--print-tree",
                                          "--show-root-scores", "--predictions", pred_te],
                       capture_output=True, text=True, check=True)
    q = subprocess.run([binary] + base + ["--test", os.path.join(PROC, f"{ds}.train.csv"), "--predictions", pred_tr],
                       capture_output=True, text=True, check=True)
    out = TIMING.sub("", p.stdout)
    with open(pred_te, "rb") as fh:
        te = fh.read()
    with open(pred_tr, "rb") as fh:
        tr = fh.read()
    tree_lines = sum(1 for ln in out.splitlines() if ln.startswith(("|", "`", "root ")))
    return {"stdout": sha(out), "test_pred": sha(te), "train_pred": sha(tr), "tree_lines": tree_lines,
            "stdout_bytes": len(out)}


def timed(binary, ds, metric, depth):
    p = subprocess.run(["/usr/bin/time", "-f", "MAXRSS=%M", binary] + args_for(ds, metric, depth)
                       + ["--test", os.path.join(PROC, f"{ds}.test.csv")], capture_output=True, text=True, check=True)
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("SUMMARY"))
    kv = dict(t.split("=", 1) for t in line.split()[1:])
    kv["peak_rss_kb"] = re.search(r"MAXRSS=(\d+)", p.stderr).group(1)  # external measurement
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v0-baseline")
    ap.add_argument("--bin", default=os.path.join(ROOT, "dtree"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--skip-timing", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "results", "sanity.csv")) as fh:
        configs = [(r["dataset"], r["metric"], r["max_depth"]) for r in csv.DictReader(fh)]

    with tempfile.TemporaryDirectory() as tmp:
        base = build_baseline(a.tag, tmp)
        print(f"baseline {a.tag} built; checking {len(configs)} configurations")
        rows, bad = [], 0
        for ds, metric, depth in configs:
            b = fingerprint(base, ds, metric, depth, tmp)
            n = fingerprint(a.bin, ds, metric, depth, tmp)
            same = all(b[k] == n[k] for k in ("stdout", "test_pred", "train_pred"))
            bad += not same
            rows.append({"dataset": ds, "metric": metric, "max_depth": depth, "identical": int(same),
                         "tree_lines": n["tree_lines"], "stdout_sha_before": b["stdout"], "stdout_sha_after": n["stdout"],
                         "test_pred_sha_before": b["test_pred"], "test_pred_sha_after": n["test_pred"],
                         "train_pred_sha_before": b["train_pred"], "train_pred_sha_after": n["train_pred"]})
            print(f"  {'IDENTICAL' if same else 'DIFFERENT'}  {ds:<15} {metric:<9} depth={depth:<4} "
                  f"tree_lines={n['tree_lines']:<6} stdout {b['stdout']}/{n['stdout']}  "
                  f"test_pred {b['test_pred']}/{n['test_pred']}  train_pred {b['train_pred']}/{n['train_pred']}",
                  flush=True)
        with open(os.path.join(ROOT, "results", "baseline_identity.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"identity: {len(configs) - bad}/{len(configs)} configurations byte-identical "
              f"-> results/baseline_identity.csv")

        if a.skip_timing:
            return 1 if bad else 0
        print(f"timing: {a.runs} runs per binary per configuration (median)")
        perf = []
        for ds, metric, depth in configs:
            res = {}
            for label, binary in (("before", base), ("after", a.bin)):
                runs = [timed(binary, ds, metric, depth) for _ in range(a.runs)]
                res[label] = {
                    "train_ms": statistics.median(float(r["train_ms"]) for r in runs),
                    "predict_ms": statistics.median(float(r["predict_ms"]) for r in runs),
                    "load_ms": statistics.median(float(r["load_ms"]) for r in runs) if "load_ms" in runs[0] else "",
                    "peak_rss_kb": int(statistics.median(int(r["peak_rss_kb"]) for r in runs)),
                }
            b, n = res["before"], res["after"]
            row = {"dataset": ds, "metric": metric, "max_depth": depth,
                   "train_ms_before": b["train_ms"], "train_ms_after": n["train_ms"],
                   "train_speedup": round(b["train_ms"] / n["train_ms"], 2) if n["train_ms"] > 0 else "",
                   "predict_ms_before": b["predict_ms"], "predict_ms_after": n["predict_ms"],
                   "load_ms_after": n["load_ms"],
                   "peak_rss_kb_before": b["peak_rss_kb"], "peak_rss_kb_after": n["peak_rss_kb"],
                   "rss_ratio": round(b["peak_rss_kb"] / n["peak_rss_kb"], 2)}
            perf.append(row)
            print(f"  {ds:<15} {metric:<9} depth={depth:<4} train_ms {b['train_ms']:>9.1f} -> {n['train_ms']:>8.1f} "
                  f"({row['train_speedup']}x)  rss_MB {b['peak_rss_kb'] / 1024:>6.0f} -> {n['peak_rss_kb'] / 1024:>5.0f}",
                  flush=True)
        with open(os.path.join(ROOT, "results", "perf_before_after.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(perf[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(perf)
        print("-> results/perf_before_after.csv")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
