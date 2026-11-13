#!/usr/bin/env python3
"""First sanity run: every dataset x metric, fully grown and --max-depth 10.

Uses data/processed/<name>.train.csv / .test.csv and writes results/sanity.csv.
Runs are serial, so timings do not interfere with each other. Any run that takes
longer than --timeout seconds (default 300) is killed and recorded as "timeout".

usage: sanity_run.py [--bin ./dtree] [--timeout 300] [--datasets a,b,...]
"""
import argparse
import csv
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
METRICS = ["gain", "gainratio", "gini"]
FIELDS = ["dataset", "metric", "max_depth", "status", "nodes", "leaves", "depth", "train_acc", "test_acc",
          "train_ms", "predict_ms", "peak_rss_kb", "wall_s"]


def run(binary, name, metric, max_depth, timeout):
    cmd = [binary, "--train", os.path.join(PROC, f"{name}.train.csv"), "--test", os.path.join(PROC, f"{name}.test.csv"),
           "--metric", metric]
    if max_depth is not None:
        cmd += ["--max-depth", str(max_depth)]
    row = {"dataset": name, "metric": metric, "max_depth": max_depth if max_depth is not None else "none"}
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        row.update(status="timeout", wall_s=round(time.perf_counter() - t0, 1))
        return row
    row["wall_s"] = round(time.perf_counter() - t0, 2)
    if p.returncode != 0:
        row["status"] = f"error({p.returncode})"
        print(p.stderr, file=sys.stderr)
        return row
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("SUMMARY"))
    kv = dict(t.split("=", 1) for t in line.split()[1:])
    row.update(status="ok", **{k: kv[k] for k in FIELDS if k in kv})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "dtree"))
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "sanity.csv")
    rows = []
    print(f"{'dataset':<15} {'metric':<9} {'maxd':>4} {'status':<8} {'nodes':>7} {'leaves':>7} {'depth':>5} "
          f"{'train%':>7} {'test%':>7} {'train_ms':>10} {'pred_ms':>8} {'rss_MB':>7}")
    for name in a.datasets.split(","):
        for max_depth in (None, 10):
            for metric in METRICS:
                r = run(a.bin, name, metric, max_depth, a.timeout)
                rows.append(r)
                if r["status"] == "ok":
                    print(f"{name:<15} {metric:<9} {str(r['max_depth']):>4} {'ok':<8} {r['nodes']:>7} {r['leaves']:>7} "
                          f"{r['depth']:>5} {100 * float(r['train_acc']):>7.2f} {100 * float(r['test_acc']):>7.2f} "
                          f"{float(r['train_ms']):>10.1f} {float(r['predict_ms']):>8.1f} "
                          f"{int(r['peak_rss_kb']) / 1024:>7.0f}", flush=True)
                else:
                    print(f"{name:<15} {metric:<9} {str(r['max_depth']):>4} {r['status']:<8} after {r['wall_s']} s",
                          flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"-> {os.path.relpath(out, ROOT)}")
    slow = [r for r in rows if r["status"] != "ok"]
    if slow:
        print("NOT OK: " + ", ".join(f"{r['dataset']}/{r['metric']}/depth={r['max_depth']}: {r['status']}" for r in slow))


if __name__ == "__main__":
    main()
