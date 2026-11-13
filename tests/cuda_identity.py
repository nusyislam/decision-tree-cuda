#!/usr/bin/env python3
"""Byte-identity of a binary (dtree_cuda, or dtree --levelwise) against ./dtree.

For every (dataset, metric, max_depth) in results/sanity.csv whose 70/30 files exist,
both binaries run with --print-tree --show-root-scores --predictions on the test
split, and again with the training file as --test (training-set predictions). These
must match byte for byte (compared as SHA-256):
  * stdout, with timing/memory fields and the GPU build's extra output removed
    (the "GPU ..." line and everything after peak_rss_kb in SUMMARY)
  * the test-set predictions file
  * the training-set predictions file

usage: cuda_identity.py --bin ./dtree_cuda [--ref ./dtree] [--extra-args "..."] [--label name]
"""
import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
TIMING = re.compile(r" (load_ms|train_ms|predict_ms|predict_test_ms)=\S+")


def normalize(out):
    lines = []
    for ln in out.splitlines():
        if ln.startswith("GPU name="):
            continue
        if ln.startswith("SUMMARY"):
            ln = re.sub(r" peak_rss_kb=.*", "", TIMING.sub("", ln))
        lines.append(ln)
    return "\n".join(lines)


def fingerprint(cmd_prefix, ds, metric, depth, tmp):
    base = cmd_prefix + ["--train", os.path.join(PROC, f"{ds}.train.csv"), "--metric", metric]
    if depth != "none":
        base += ["--max-depth", depth]
    te, tr = os.path.join(tmp, "te.csv"), os.path.join(tmp, "tr.csv")
    p = subprocess.run(base + ["--test", os.path.join(PROC, f"{ds}.test.csv"), "--print-tree", "--show-root-scores",
                               "--predictions", te], capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr.strip()[-300:]
    q = subprocess.run(base + ["--test", os.path.join(PROC, f"{ds}.train.csv"), "--predictions", tr],
                       capture_output=True, text=True)
    if q.returncode != 0:
        return None, q.stderr.strip()[-300:]
    h = hashlib.sha256()
    h.update(normalize(p.stdout).encode())
    for f in (te, tr):
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16], ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--ref", default=os.path.join(ROOT, "dtree"))
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "results", "sanity.csv")) as fh:
        configs = [(r["dataset"], r["metric"], r["max_depth"]) for r in csv.DictReader(fh)]
    configs = [c for c in configs if os.path.exists(os.path.join(PROC, f"{c[0]}.train.csv"))]
    label = a.label or (a.bin + (" " + a.extra_args if a.extra_args else ""))
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for ds, metric, depth in configs:
            ref, err_r = fingerprint([a.ref], ds, metric, depth, tmp)
            got, err_g = fingerprint([a.bin] + a.extra_args.split(), ds, metric, depth, tmp)
            ok = ref is not None and ref == got
            bad += not ok
            if not ok:
                print(f"  DIFFERENT {ds} {metric} depth={depth}: ref={ref} got={got} {err_r or err_g}")
    print(f"identity [{label}]: {len(configs) - bad}/{len(configs)} configurations byte-identical to {a.ref}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
