#!/usr/bin/env python3
"""Why fully grown trees miss some training rows (report Section 5.4).

For each dataset and metric this script trains a fully grown tree with ./dtree on the
training split, predicts the same training rows, and reports:

  * train errors: rows whose prediction differs from their label;
  * conflicting rows: groups of training rows with identical attribute values but
    different labels. No tree can fit all of them; the minimum number of errors they
    force is sum(group size - largest class count) over the groups;
  * impure leaves (categorical-only datasets): every leaf with more than one class is
    re-scored by running ./dtree --show-root-scores on exactly the rows that reach it.
    A leaf whose attributes all score <= 1e-12 (or have no valid split) stopped because
    no split improves the measure, which is the tree's no-improvement stopping rule.

usage: scripts/training_error_analysis.py [--bin ./dtree] [--datasets connect4,adult]
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

EPS = 1e-12
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_csv(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def parse_tree(text):
    """Parse --print-tree output into leaves: (conditions, counts, predicted class)."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("root ["))
    leaves, path = [], []
    node_re = re.compile(r"^(.*?)(\|-- |`-- )(.+?) \[n=(\d+): (.*?)\](?: => (\S+))?(?: \.\.\.)?$")
    for line in lines[start + 1:]:
        m = node_re.match(line)
        if not m:
            break
        depth = len(m.group(1)) // 4 + 1
        cond, counts, pred = m.group(3), m.group(5), m.group(6)
        del path[depth - 1:]
        path.append(cond)
        if pred is not None:
            cnt = {k: int(v) for k, v in (kv.rsplit("=", 1) for kv in counts.split())}
            leaves.append((list(path), cnt, pred))
    return leaves


def cond_filter(cond, header):
    m = re.match(r"^(\S+) = (\S+)$", cond)
    if m:
        j, v = header.index(m.group(1)), m.group(2)
        return lambda row: row[j] == v
    m = re.match(r"^(\S+) in \{(.*)\}$", cond)
    if m:
        j, vs = header.index(m.group(1)), set(m.group(2).split(","))
        return lambda row: row[j] in vs
    return None  # threshold split: not handled (only used for categorical datasets)


def root_scores(binary, header, rows, metric):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
        tmp = f.name
    try:
        out = run([binary, "--train", tmp, "--metric", metric, "--show-root-scores"])
    finally:
        os.unlink(tmp)
    scores = []
    for m in re.finditer(r"^root_score .*? valid=(\d) eligible=(\d) score=(\S+)", out, re.M):
        scores.append((m.group(1) == "1", m.group(2) == "1", float(m.group(3))))
    return scores


def analyse(binary, name, metric, out):
    train = os.path.join(ROOT, "data", "processed", f"{name}.train.csv")
    header, rows = read_csv(train)
    feats = len(header) - 1
    with tempfile.TemporaryDirectory() as td:
        pred_path = os.path.join(td, "pred.csv")
        summary = run([binary, "--train", train, "--test", train, "--metric", metric,
                       "--predictions", pred_path])
        _, preds = read_csv(pred_path)
    tree_text = run([binary, "--train", train, "--metric", metric, "--print-tree"])
    nodes = re.search(r"nodes=(\d+)", summary).group(1)
    errors = [int(p[0]) for p in preds if p[1] != p[2]]

    groups = defaultdict(Counter)
    for row in rows:
        groups[tuple(row[:feats])][row[feats]] += 1
    conflicts = {k: c for k, c in groups.items() if len(c) > 1}
    forced = sum(sum(c.values()) - max(c.values()) for c in conflicts.values())
    in_conflict = sum(1 for i in errors if tuple(rows[i][:feats]) in conflicts)

    out.append(f"== {name} metric={metric} (fully grown, {nodes} nodes)")
    out.append(f"  training rows: {len(rows)}; training errors: {len(errors)} "
               f"(train_acc={1 - len(errors) / len(rows):.6f})")
    out.append(f"  groups of identical attribute vectors with different labels: {len(conflicts)}, "
               f"covering {sum(sum(c.values()) for c in conflicts.values())} rows; "
               f"errors they force on any classifier: {forced}")
    out.append(f"  training errors on rows inside such a group: {in_conflict} of {len(errors)}")
    for k, c in list(conflicts.items())[:3]:
        out.append(f"    conflicting group: {dict(sorted(c.items()))}  attributes: {','.join(k)}")

    leaves = parse_tree(tree_text)
    impure = [lf for lf in leaves if sum(1 for v in lf[1].values() if v > 0) > 1]
    out.append(f"  leaves: {len(leaves)}; impure leaves (more than one class): {len(impure)}, "
               f"holding {sum(sum(lf[1].values()) - max(lf[1].values()) for lf in impure)} "
               f"minority-class rows")
    filters_ok = all(cond_filter(c, header) for lf in impure for c in lf[0])
    if not filters_ok:
        out.append("  (tree has threshold splits; per-leaf re-scoring skipped for this dataset)")
        return
    n_zero = n_novalid = n_identical = 0
    example = None
    for path, cnt, pred in impure:
        fs = [cond_filter(c, header) for c in path]
        sub = [r for r in rows if all(f(r) for f in fs)]
        assert len(sub) == sum(cnt.values()), (path, len(sub), cnt)
        sc = root_scores(binary, header, sub, metric)
        valid = [s for v, e, s in sc if v and (e or metric != "gainratio")]
        if not valid:
            n_novalid += 1
        elif max(valid) <= EPS:
            n_zero += 1
        if len({tuple(r[:feats]) for r in sub}) == 1:
            n_identical += 1
        if example is None and len(sub) <= 6 and valid and max(valid) <= EPS:
            example = (path, cnt, sub, max(valid), len(valid))
    out.append(f"  impure leaves re-scored on their own rows: best score <= 1e-12 for {n_zero}, "
               f"no valid split for {n_novalid}, other {len(impure) - n_zero - n_novalid}; "
               f"leaves whose rows are all identical: {n_identical}")
    if example:
        path, cnt, sub, best, nvalid = example
        varying = [j for j in range(feats) if len({r[j] for r in sub}) > 1]
        out.append(f"  example impure leaf: {' AND '.join(path)}  counts {cnt}")
        out.append(f"    {nvalid} attributes have a valid split; best score {best:.6g}. "
                   f"Attributes that vary inside the leaf and the labels:")
        out.append("    " + "  ".join(f"{header[j]:>3}" for j in varying) + "  label")
        for r in sub:
            out.append("    " + "  ".join(f"{r[j]:>3}" for j in varying) + f"  {r[feats]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", default=os.path.join(ROOT, "dtree"))
    ap.add_argument("--datasets", default="connect4,adult")
    ap.add_argument("--metrics", default="gain,gainratio,gini")
    a = ap.parse_args()
    out = ["# scripts/training_error_analysis.py: training errors of fully grown trees "
           "(70/30 training split, data/processed/<name>.train.csv)"]
    for name in a.datasets.split(","):
        for metric in a.metrics.split(","):
            analyse(a.bin, name, metric, out)
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
