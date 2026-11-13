#!/usr/bin/env python3
"""Compare ./dtree with sklearn.tree.DecisionTreeClassifier on continuous-only data.

Settings matched on both sides: fully grown tree (no max depth), min_samples_split=2,
--metric gini <-> criterion="gini", --metric gain <-> criterion="entropy". Every
dataset uses one stratified 70/30 split (random_state=42).

Known reasons the trees can still differ:
  * Ties between equally good splits. sklearn visits features in a random
    permutation (random_state); dtree takes the lowest column index.
  * sklearn casts X to float32 internally, so its thresholds are float32 midpoints.
  * Stopping: dtree refuses a split with zero improvement; sklearn can accept one
    (none occurred on these datasets when this script was written).
To check the tie-breaking explanation, sklearn is also fitted with random_state
0..9, and the range of its test accuracy is reported.

usage: compare_sklearn.py [--bin ./dtree] [--flag-points 3]
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

SPLIT_SEED = 42


def datasets():
    for name, loader in (("iris", load_iris), ("wine", load_wine), ("breast_cancer", load_breast_cancer)):
        d = loader()
        yield name, d.data, d.target
    for name, kw in (
        ("mk_500x10_2c", dict(n_samples=500, n_features=10, n_informative=5, n_redundant=2, n_classes=2)),
        ("mk_1000x20_3c", dict(n_samples=1000, n_features=20, n_informative=8, n_redundant=4, n_classes=3)),
        ("mk_2000x8_4c", dict(n_samples=2000, n_features=8, n_informative=6, n_redundant=0, n_classes=4,
                              flip_y=0.05)),
    ):
        X, y = make_classification(random_state=7, **kw)
        yield name, X, y


def write_csv(path, X, y):
    with open(path, "w") as fh:
        fh.write(",".join(f"f{j}" for j in range(X.shape[1])) + ",label\n")
        for row, lab in zip(X, y):
            # repr() round-trips doubles exactly, so dtree sees the same values sklearn does.
            fh.write(",".join(repr(float(v)) for v in row) + f",{int(lab)}\n")


def run_dtree(binary, metric, train, test):
    p = subprocess.run([binary, "--train", train, "--test", test, "--metric", metric, "--show-root-scores"],
                       capture_output=True, text=True)
    if p.returncode != 0 or re.search(r"AddressSanitizer|runtime error:", p.stderr):
        raise RuntimeError(f"dtree failed ({p.returncode}): {p.stderr[-2000:]}")
    summary = dict(kv.split("=", 1) for kv in
                   next(ln for ln in p.stdout.splitlines() if ln.startswith("SUMMARY")).split()[1:])
    best = re.search(r"^root_best \S+ attr=(\S+)", p.stdout, re.M).group(1)
    thr = None
    if best != "none":
        m = re.search(rf'^root_score .* attr={best} .*split="{best} <= (\S+)"', p.stdout, re.M)
        thr = float(m.group(1))
    return {"root": best, "thr": thr, "nodes": int(summary["nodes"]), "depth": int(summary["depth"]),
            "train_acc": float(summary["train_acc"]), "test_acc": float(summary["test_acc"]),
            "ms": float(summary["train_ms"])}


def run_sklearn(criterion, Xtr, ytr, Xte, yte, seed=0):
    clf = DecisionTreeClassifier(criterion=criterion, random_state=seed)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    ms = (time.perf_counter() - t0) * 1000
    t = clf.tree_
    return {"root": f"f{t.feature[0]}" if t.node_count > 1 else "none",
            "thr": float(t.threshold[0]) if t.node_count > 1 else None,
            "nodes": int(t.node_count), "depth": int(clf.get_depth()),
            "train_acc": clf.score(Xtr, ytr), "test_acc": clf.score(Xte, yte), "ms": ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./dtree")
    ap.add_argument("--flag-points", type=float, default=3.0)
    a = ap.parse_args()
    binary = os.path.abspath(a.bin)

    hdr = (f"{'dataset':<14} {'n_tr/n_te/f':<12} {'metric':<6} {'root dtree':<18} {'root sklearn':<18} "
           f"{'nodes d/s':<10} {'depth d/s':<9} {'train% d/s':<12} {'test% d/s':<12} {'Δtest':>6} "
           f"{'sk test% seeds0-9':<18} {'train ms d/s':<14}")
    print(f"compare_sklearn: bin={a.bin}  split=70/30 stratified, random_state={SPLIT_SEED}")
    print(hdr)
    print("-" * len(hdr))
    notes, bad = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, X, y in datasets():
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SPLIT_SEED, stratify=y)
            tr, te = os.path.join(tmp, "train.csv"), os.path.join(tmp, "test.csv")
            write_csv(tr, Xtr, ytr)
            write_csv(te, Xte, yte)
            for metric, criterion in (("gini", "gini"), ("gain", "entropy")):
                d = run_dtree(binary, metric, tr, te)
                s = run_sklearn(criterion, Xtr, ytr, Xte, yte)
                seeds = [run_sklearn(criterion, Xtr, ytr, Xte, yte, seed)["test_acc"] for seed in range(10)]
                lo, hi = 100 * min(seeds), 100 * max(seeds)
                diff = 100 * (d["test_acc"] - s["test_acc"])
                flag = abs(diff) > a.flag_points
                print(f"{name:<14} {f'{len(ytr)}/{len(yte)}/{X.shape[1]}':<12} {metric:<6} "
                      f"{d['root'] + ' <= ' + format(d['thr'], '.4g'):<18} "
                      f"{s['root'] + ' <= ' + format(s['thr'], '.4g'):<18} "
                      f"{str(d['nodes']) + '/' + str(s['nodes']):<10} {str(d['depth']) + '/' + str(s['depth']):<9} "
                      f"{100 * d['train_acc']:5.1f}/{100 * s['train_acc']:5.1f} "
                      f"{100 * d['test_acc']:5.1f}/{100 * s['test_acc']:5.1f} {diff:+6.1f}{'*' if flag else ' '} "
                      f"{f'{lo:.1f}-{hi:.1f}':<18} {d['ms']:6.1f}/{s['ms']:6.1f}")
                if d["train_acc"] < 1.0 or s["train_acc"] < 1.0:
                    notes.append(f"{name}/{metric}: train accuracy below 100% "
                                 f"(dtree {100 * d['train_acc']:.2f}%, sklearn {100 * s['train_acc']:.2f}%)")
                    bad += 1
                if flag:
                    inside = lo - 1e-3 <= 100 * d["test_acc"] <= hi + 1e-3  # dtree prints 6 dp
                    notes.append(f"{name}/{metric}: test accuracy differs by {diff:+.1f} points (> {a.flag_points}). "
                                 f"sklearn alone ranges {lo:.1f}-{hi:.1f}% over random_state 0-9, so dtree's "
                                 f"{100 * d['test_acc']:.1f}% is {'inside' if inside else 'OUTSIDE'} that range: "
                                 + ("consistent with tie-breaking." if inside else "not explained by seeds alone; investigate."))
                    if not inside:
                        bad += 1
    print("\n* = test accuracy difference larger than %.0f points" % a.flag_points)
    for n in notes:
        print("NOTE: " + n)
    if not notes:
        print("No flags: every train accuracy is 100% and no test difference exceeds the threshold.")
    return 1 if bad else 0


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    sys.exit(main())
