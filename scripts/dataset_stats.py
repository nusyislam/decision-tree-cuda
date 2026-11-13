#!/usr/bin/env python3
"""Per-dataset statistics for data/processed/<name>.csv -> results/dataset_stats.csv.

Attribute types and category counts come from `./dtree --describe`, i.e. from
dtree's own type inference, not from a Python re-implementation of it.
"Rows with missing values" counts rows where any attribute is "?" or empty.

usage: dataset_stats.py [--bin ./dtree]
"""
import argparse
import csv
import os
import subprocess
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype", "covertype_50k", "covertype_200k"]


def describe(binary, path):
    out = subprocess.run([binary, "--train", path, "--describe"], capture_output=True, text=True, check=True).stdout
    attrs, summary = [], {}
    for ln in out.splitlines():
        kv = dict(t.split("=", 1) for t in ln.split()[1:])
        if ln.startswith("attr "):
            attrs.append(kv)
        elif ln.startswith("DESCRIBE"):
            summary = {k: int(v) for k, v in kv.items()}
    return attrs, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "dtree"))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    rows_out = []
    for name in DATASETS:
        path = os.path.join(PROC, f"{name}.csv")
        if not os.path.exists(path):
            sys.exit(f"missing {path}; run `make data` first")
        attrs, s = describe(a.bin, path)
        classes, missing, n = Counter(), 0, 0
        with open(path, newline="") as fh:
            rd = csv.reader(fh)
            next(rd)
            for r in rd:
                n += 1
                classes[r[-1]] += 1
                if any(v in ("?", "") for v in r[:-1]):
                    missing += 1
        assert n == s["rows"], (name, n, s)
        cat_values = [int(x["values"]) for x in attrs if x["type"] == "categorical"]
        dist = sorted(classes.items(), key=lambda kv: -kv[1])
        rows_out.append({
            "dataset": name,
            "rows": n,
            "attributes": s["attributes"],
            "categorical": s["categorical"],
            "continuous": s["continuous"],
            "classes": s["classes"],
            "class_distribution": " ".join(f"{k}:{v}" for k, v in dist),
            "majority_baseline": round(dist[0][1] / n, 4),
            "rows_with_missing": missing,
            "max_categorical_values": max(cat_values) if cat_values else 0,
            "file_size_bytes": os.path.getsize(path),
        })

    out = os.path.join(RESULTS, "dataset_stats.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)

    print(f"{'dataset':<15} {'rows':>7} {'attrs':>5} {'cat/cont':>8} {'cls':>3} {'majority':>8} "
          f"{'missing rows':>12} {'max cat vals':>12} {'size MB':>8}  class distribution")
    for r in rows_out:
        print(f"{r['dataset']:<15} {r['rows']:>7} {r['attributes']:>5} {str(r['categorical']) + '/' + str(r['continuous']):>8} "
              f"{r['classes']:>3} {100 * r['majority_baseline']:>7.2f}% {r['rows_with_missing']:>12} "
              f"{r['max_categorical_values']:>12} {r['file_size_bytes'] / 1e6:>8.2f}  {r['class_distribution']}")
    print(f"-> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
