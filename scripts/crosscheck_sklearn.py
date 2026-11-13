#!/usr/bin/env python3
"""Cross-check ./dtree test accuracy against sklearn on the real datasets.

Same train/test files as the sanity run. sklearn gets the categorical attributes
one-hot encoded ("?" is just another category; categories unseen in training map
to all zeros). Which attributes are categorical is taken from `./dtree --describe`,
so both sides agree on the types. Continuous attributes are passed as floats.
Both sides grow fully (no depth limit).

Pairs compared:  dtree gini <-> sklearn gini;  dtree gain <-> sklearn entropy;
                 dtree gainratio <-> sklearn entropy (closest available criterion)
The split types differ (multiway or subset vs one-hot binary), so exact agreement
is not expected. A row is flagged when dtree is more than --flag-points worse.

usage: crosscheck_sklearn.py [--bin ./dtree] [--datasets a,b] [--flag-points 3]
"""
import argparse
import csv
import os
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
PAIRS = [("gini", "gini"), ("gain", "entropy"), ("gainratio", "entropy")]


def dtree_types(binary, path):
    out = subprocess.run([binary, "--train", path, "--describe"], capture_output=True, text=True, check=True).stdout
    return {kv["name"]: kv["type"] for kv in
            (dict(t.split("=", 1) for t in ln.split()[1:]) for ln in out.splitlines() if ln.startswith("attr "))}


def dtree_run(binary, name, metric):
    p = subprocess.run([binary, "--train", os.path.join(PROC, f"{name}.train.csv"),
                        "--test", os.path.join(PROC, f"{name}.test.csv"), "--metric", metric],
                       capture_output=True, text=True, check=True)
    kv = dict(t.split("=", 1) for t in next(l for l in p.stdout.splitlines() if l.startswith("SUMMARY")).split()[1:])
    return {"test_acc": float(kv["test_acc"]), "nodes": int(kv["nodes"]), "depth": int(kv["depth"]),
            "train_ms": float(kv["train_ms"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "dtree"))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--flag-points", type=float, default=3.0)
    a = ap.parse_args()

    rows, flags = [], []
    print(f"{'dataset':<15} {'dtree':<9} {'sklearn':<7} {'dtree test%':>11} {'sk test%':>9} {'Δ pts':>6}  "
          f"{'nodes d/s':>13} {'depth d/s':>9} {'train ms d/s':>16} {'onehot cols':>11}")
    for name in a.datasets.split(","):
        tr = pd.read_csv(os.path.join(PROC, f"{name}.train.csv"), dtype=str, keep_default_na=False, na_filter=False)
        te = pd.read_csv(os.path.join(PROC, f"{name}.test.csv"), dtype=str, keep_default_na=False, na_filter=False)
        types = dtree_types(a.bin, os.path.join(PROC, f"{name}.train.csv"))
        attrs, label = list(tr.columns[:-1]), tr.columns[-1]
        cat = [c for c in attrs if types[c] == "categorical"]
        cont = [c for c in attrs if types[c] == "continuous"]
        ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                                ("num", "passthrough", cont)], sparse_threshold=0.3)
        Xtr = ct.fit_transform(tr[attrs].assign(**{c: tr[c].astype(float) for c in cont}))
        Xte = ct.transform(te[attrs].assign(**{c: te[c].astype(float) for c in cont}))
        ytr, yte = tr[label].to_numpy(), te[label].to_numpy()
        sk = {}
        for crit in ("gini", "entropy"):
            clf = DecisionTreeClassifier(criterion=crit, random_state=0)
            t0 = time.perf_counter()
            clf.fit(Xtr, ytr)
            ms = 1000 * (time.perf_counter() - t0)
            sk[crit] = {"test_acc": float(np.mean(clf.predict(Xte) == yte)), "nodes": clf.tree_.node_count,
                        "depth": clf.get_depth(), "train_ms": ms}
        for metric, crit in PAIRS:
            d, s = dtree_run(a.bin, name, metric), sk[crit]
            delta = 100 * (d["test_acc"] - s["test_acc"])
            flag = delta < -a.flag_points
            rows.append({"dataset": name, "dtree_metric": metric, "sklearn_criterion": crit,
                         "dtree_test_acc": d["test_acc"], "sklearn_test_acc": round(s["test_acc"], 6),
                         "delta_points": round(delta, 2), "flag": int(flag),
                         "dtree_nodes": d["nodes"], "sklearn_nodes": s["nodes"],
                         "dtree_depth": d["depth"], "sklearn_depth": s["depth"],
                         "dtree_train_ms": d["train_ms"], "sklearn_train_ms": round(s["train_ms"], 1),
                         "onehot_columns": Xtr.shape[1]})
            if flag:
                flags.append(f"{name}: dtree {metric} is {-delta:.1f} points below sklearn {crit}")
            print(f"{name:<15} {metric:<9} {crit:<7} {100 * d['test_acc']:>11.2f} {100 * s['test_acc']:>9.2f} "
                  f"{delta:>+6.2f}{'*' if flag else ' '} {d['nodes']:>6}/{s['nodes']:<6} "
                  f"{d['depth']:>4}/{s['depth']:<4} {d['train_ms']:>8.0f}/{s['train_ms']:<7.0f} {Xtr.shape[1]:>11}",
                  flush=True)

    out = os.path.join(ROOT, "results", "sklearn_crosscheck.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"-> {os.path.relpath(out, ROOT)}")
    print("FLAGS (dtree > %.0f points worse): %s" % (a.flag_points, "; ".join(flags) if flags else "none"))


if __name__ == "__main__":
    main()
