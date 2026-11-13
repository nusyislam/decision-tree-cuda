#!/usr/bin/env python3
"""Independent pure-Python reference for dtree (standard library only).

Implemented from the rules in README.md ("Design notes"), not translated from the
C++ sources. It is deliberately simple: recursion, Counters, and brute-force
re-counting for every candidate threshold. That makes it slow but easy to check
against the textbook definitions.

Rules (the shared specification both implementations follow):
  * Type inference: a column is continuous iff every non-missing value ("" / "?")
    parses as a finite number. Categories and class labels get ids in sorted order.
  * Node impurity: entropy (gain, gainratio) or Gini (gini).
  * Continuous: binary A <= t, t = midpoint of adjacent distinct values. Threshold
    picked by gain (gain, gainratio) or Gini reduction (gini). For gainratio the
    ratio is then computed at that threshold. Missing values go to the larger side
    (ties left).
  * Categorical, gain/gainratio: one branch per value present; used once per path.
  * Categorical, gini: best two-way partition of the present values. If there are
    <= 12 of them, every partition is tried, in this order: the lowest value is
    always on the left; mask m = 0, 1, ..., 2^(k-1)-2; bit i of m puts the
    (i+2)-th lowest value on the left. Otherwise each value is tried alone against
    the rest, in ascending order. Values absent at the node go to the larger side
    (ties left).
  * Gain ratio: an attribute is eligible only if its gain is >= the mean gain of
    the attributes that have a valid split (within 1e-12).
  * "Better" means strictly greater by more than 1e-12; the first candidate wins
    ties (attributes in column order, thresholds ascending, partitions in the
    order above).
  * Leaf if: pure, depth >= max_depth (root depth 0), n < min_samples_split, no
    valid split, or best score <= 1e-12. Leaf class is the majority, lowest id on
    ties. An unseen value at a multiway node predicts that node's majority.

Usage:
  reference_tree.py --train F --metric M [--test F] [--max-depth N]
                    [--min-samples-split N] [--print-tree] [--show-root-scores]
                    [--predictions OUT]
"""
import argparse
import csv
import math
import sys
from collections import Counter

EPS = 1e-12
MAX_SUBSET_VALUES = 12


class InputError(Exception):
    pass


# ----------------------------------------------------------------------------- data

def read_table(path):
    try:
        with open(path, newline="") as fh:
            raw = [[cell.strip() for cell in rec] for rec in csv.reader(fh)]
    except OSError:
        raise InputError(f"cannot open file: {path}")
    raw = [rec for rec in raw if any(rec) or len(rec) > 1]
    if not raw:
        raise InputError(f"empty file (no header): {path}")
    header, body = raw[0], raw[1:]
    for rec in body:
        if len(rec) != len(header):
            raise InputError(f"{path}: wrong number of fields")
    return header, body


def as_number(token):
    try:
        v = float(token)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def is_missing(token):
    return token in ("", "?")


class Schema:
    def __init__(self, header, body):
        if len(header) < 2:
            raise InputError("need at least one attribute column and one label column")
        if not body:
            raise InputError("no data rows")
        self.label = header[-1]
        self.names = header[:-1]
        self.continuous = []
        self.values = []  # sorted category names, per attribute (None for continuous)
        for j, name in enumerate(self.names):
            column = [rec[j] for rec in body]
            numeric = all(is_missing(t) or as_number(t) is not None for t in column)
            self.continuous.append(numeric)
            self.values.append(None if numeric else sorted(set(column)))
        self.classes = sorted({rec[-1] for rec in body})

    def encode(self, header, body):
        cols = []
        for name in self.names + [self.label]:
            if name not in header:
                raise InputError(f"missing column '{name}'")
            cols.append(header.index(name))
        X, y = [], []
        for rec in body:
            row = []
            for j, name in enumerate(self.names):
                tok = rec[cols[j]]
                if self.continuous[j]:
                    if is_missing(tok):
                        row.append(None)
                    else:
                        v = as_number(tok)
                        if v is None:
                            raise InputError(f"attribute '{name}' is continuous but value '{tok}' is not a number")
                        row.append(v)
                else:
                    vals = self.values[j]
                    row.append(vals.index(tok) if tok in vals else -1)
            X.append(row)
            lab = rec[cols[-1]]
            y.append(self.classes.index(lab) if lab in self.classes else -1)
        return X, y


# ----------------------------------------------------------------------- measures

def entropy(counts):
    n = sum(counts)
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in counts if c > 0)


def gini(counts):
    n = sum(counts)
    if n == 0:
        return 0.0
    return 1.0 - sum((c / n) ** 2 for c in counts)


class Stats:
    """Scores of one partition of a node into branches (lists of class counts)."""

    def __init__(self, metric, parent, branches):
        imp = gini if metric == "gini" else entropy
        n = sum(sum(b) for b in branches)
        weights = [sum(b) / n for b in branches if sum(b) > 0]
        nonempty = [b for b in branches if sum(b) > 0]
        self.child_impurity = sum(w * imp(b) for w, b in zip(weights, nonempty))
        self.split_info = -sum(w * math.log2(w) for w in weights)
        self.gain = imp(parent) - self.child_impurity
        self.ok = len(nonempty) >= 2


def ratio(stats):
    return stats.gain / stats.split_info if stats.split_info >= 1e-12 else None


# -------------------------------------------------------------------- candidates

class Candidate:
    def __init__(self, attr):
        self.attr = attr
        self.valid = False
        self.eligible = False
        self.score = self.gain = self.child_impurity = self.split_info = 0.0
        self.kind = None
        self.threshold = 0.0
        self.missing_left = True
        self.left = self.right = self.branches = ()

    def take(self, stats, score):
        self.valid = True
        self.score = score
        self.gain = stats.gain
        self.child_impurity = stats.child_impurity
        self.split_info = stats.split_info


def class_counts(labels, k):
    c = Counter(labels)
    return [c[i] for i in range(k)]


def continuous_candidate(attr, X, y, idx, k, metric):
    cand = Candidate(attr)
    cand.kind = "threshold"
    parent = class_counts([y[i] for i in idx], k)
    known = [i for i in idx if X[i][attr] is not None]
    missing = [y[i] for i in idx if X[i][attr] is None]
    points = sorted({X[i][attr] for i in known})
    best_key = None
    for lo, hi in zip(points, points[1:]):
        t = lo + (hi - lo) / 2.0
        if not t < hi:
            t = lo
        left = [y[i] for i in known if X[i][attr] <= lo]
        right = [y[i] for i in known if X[i][attr] > lo]
        go_left = len(left) >= len(right)
        if go_left:
            left = left + missing
        else:
            right = right + missing
        st = Stats(metric, parent, [class_counts(left, k), class_counts(right, k)])
        if not st.ok:
            continue
        key = st.gain  # gain for gain/gainratio, Gini reduction for gini
        if best_key is None or key > best_key + EPS:
            best_key = key
            cand.take(st, key)
            cand.threshold = t
            cand.missing_left = go_left
    if cand.valid and metric == "gainratio":
        r = ratio(cand)
        if r is None:
            cand.valid = False
        else:
            cand.score = r
    return cand


def present_values(attr, X, idx):
    return sorted({X[i][attr] for i in idx})


def multiway_candidate(attr, X, y, idx, k, metric):
    cand = Candidate(attr)
    cand.kind = "multiway"
    vals = present_values(attr, X, idx)
    cand.branches = tuple(vals)
    if len(vals) < 2:
        return cand
    parent = class_counts([y[i] for i in idx], k)
    groups = [class_counts([y[i] for i in idx if X[i][attr] == v], k) for v in vals]
    st = Stats(metric, parent, groups)
    if metric == "gainratio":
        r = ratio(st)
        if r is not None:
            cand.take(st, r)
    else:
        cand.take(st, st.gain)
    return cand


def two_way_partitions(vals):
    if len(vals) <= MAX_SUBSET_VALUES:
        rest = vals[1:]
        for m in range((1 << len(rest)) - 1):
            left = [vals[0]] + [v for b, v in enumerate(rest) if (m >> b) & 1]
            yield left, [v for v in vals if v not in left]
    else:
        for v in vals:
            yield [v], [u for u in vals if u != v]


def subset_candidate(attr, X, y, idx, k, metric):
    cand = Candidate(attr)
    cand.kind = "subset"
    vals = present_values(attr, X, idx)
    if len(vals) < 2:
        return cand
    parent = class_counts([y[i] for i in idx], k)
    for left, right in two_way_partitions(vals):
        lrows = [y[i] for i in idx if X[i][attr] in left]
        rrows = [y[i] for i in idx if X[i][attr] in right]
        st = Stats(metric, parent, [class_counts(lrows, k), class_counts(rrows, k)])
        if st.ok and (not cand.valid or st.gain > cand.score + EPS):
            cand.take(st, st.gain)
            cand.left, cand.right = tuple(left), tuple(right)
            cand.missing_left = len(lrows) >= len(rrows)
    return cand


def candidate(attr, schema, X, y, idx, metric):
    k = len(schema.classes)
    if schema.continuous[attr]:
        return continuous_candidate(attr, X, y, idx, k, metric)
    if metric == "gini":
        return subset_candidate(attr, X, y, idx, k, metric)
    return multiway_candidate(attr, X, y, idx, k, metric)


def choose(cands, metric):
    """Mark eligibility; return (winner or None, average gain)."""
    valid = [c for c in cands if c.valid]
    avg = sum(c.gain for c in valid) / len(valid) if valid else 0.0
    winner = None
    for c in cands:
        c.eligible = c.valid and (metric != "gainratio" or c.gain >= avg - EPS)
        if c.eligible and (winner is None or c.score > winner.score + EPS):
            winner = c
    return winner, avg


# -------------------------------------------------------------------------- tree

def majority(counts):
    return max(range(len(counts)), key=lambda c: (counts[c], -c))


def grow(schema, X, y, idx, metric, depth, used, max_depth, min_split):
    k = len(schema.classes)
    counts = class_counts([y[i] for i in idx], k)
    node = {"n": len(idx), "counts": counts, "majority": majority(counts), "depth": depth, "split": None}
    if max(counts) == len(idx):
        return node
    if max_depth >= 0 and depth >= max_depth:
        return node
    if len(idx) < min_split:
        return node
    cands = [candidate(a, schema, X, y, idx, metric) for a in range(len(schema.names)) if a not in used]
    best, _ = choose(cands, metric)
    if best is None or best.score <= EPS:
        return node

    a = best.attr
    node["split"] = best
    if best.kind == "multiway":
        node["children"] = []
        for v in best.branches:
            sub = [i for i in idx if X[i][a] == v]
            node["children"].append((v, grow(schema, X, y, sub, metric, depth + 1, used | {a}, max_depth, min_split)))
    else:
        if best.kind == "threshold":
            goes_left = lambda i: best.missing_left if X[i][a] is None else X[i][a] <= best.threshold
        else:
            goes_left = lambda i: (X[i][a] in best.left) or (X[i][a] not in best.right and best.missing_left)
        lidx = [i for i in idx if goes_left(i)]
        ridx = [i for i in idx if not goes_left(i)]
        node["left"] = grow(schema, X, y, lidx, metric, depth + 1, used, max_depth, min_split)
        node["right"] = grow(schema, X, y, ridx, metric, depth + 1, used, max_depth, min_split)
    return node


def predict_one(node, row):
    while node["split"] is not None:
        s = node["split"]
        v = row[s.attr]
        if s.kind == "multiway":
            nxt = dict(node["children"]).get(v)
            if nxt is None:
                return node["majority"]
            node = nxt
        elif s.kind == "threshold":
            node = node["left"] if (s.missing_left if v is None else v <= s.threshold) else node["right"]
        else:
            left = v in s.left or (v not in s.right and s.missing_left)
            node = node["left"] if left else node["right"]
    return node["majority"]


# ----------------------------------------------------------------------- output

def g10(x):
    return format(x, ".10g")


def fmt_counts(schema, node):
    return "[n=%d:%s]" % (node["n"], "".join(" %s=%d" % (c, n) for c, n in zip(schema.classes, node["counts"])))


def set_text(schema, attr, ids):
    return "{" + ",".join(schema.values[attr][v] for v in ids) + "}"


def describe(schema, c):
    if c.kind == "threshold":
        return f"{schema.names[c.attr]} <= {g10(c.threshold)}" if c.valid else "(no threshold)"
    if c.kind == "multiway":
        return "multiway " + set_text(schema, c.attr, c.branches)
    return f"{set_text(schema, c.attr, c.left)} | {set_text(schema, c.attr, c.right)}" if c.valid else "(one value)"


def tree_lines(schema, root):
    out = ["root " + fmt_counts(schema, root) + ("" if root["split"] else " => " + schema.classes[root["majority"]])]

    def walk(node, prefix):
        s = node["split"]
        if s is None:
            return
        name = schema.names[s.attr]
        if s.kind == "multiway":
            kids = [(f"{name} = {schema.values[s.attr][v]}", ch) for v, ch in node["children"]]
        elif s.kind == "threshold":
            kids = [(f"{name} <= {g10(s.threshold)}", node["left"]), (f"{name} > {g10(s.threshold)}", node["right"])]
        else:
            kids = [(f"{name} in {set_text(schema, s.attr, s.left)}", node["left"]),
                    (f"{name} in {set_text(schema, s.attr, s.right)}", node["right"])]
        for pos, (label, child) in enumerate(kids):
            last = pos == len(kids) - 1
            leaf = "" if child["split"] else " => " + schema.classes[child["majority"]]
            out.append(prefix + ("`-- " if last else "|-- ") + label + " " + fmt_counts(schema, child) + leaf)
            walk(child, prefix + ("    " if last else "|   "))

    walk(root, "")
    return out


def root_score_lines(schema, X, y, metric):
    idx = list(range(len(X)))
    counts = class_counts(y, len(schema.classes))
    parent = gini(counts) if metric == "gini" else entropy(counts)
    cands = [candidate(a, schema, X, y, idx, metric) for a in range(len(schema.names))]
    best, _ = choose(cands, metric)
    lines = ["root_impurity metric=%s value=%.6f" % (metric, parent)]
    for c in cands:
        lines.append('root_score metric=%s attr=%s valid=%d eligible=%d score=%.6f gain=%.6f child_impurity=%.6f '
                     'split_info=%.6f split="%s"' % (metric, schema.names[c.attr], c.valid, c.eligible, c.score,
                                                     c.gain, c.child_impurity, c.split_info, describe(schema, c)))
    lines.append("root_best metric=%s attr=%s" % (metric, schema.names[best.attr] if best else "none"))
    return lines


def tree_size(node):
    if node["split"] is None:
        return 1, 1, node["depth"]
    kids = [ch for _, ch in node["children"]] if node["split"].kind == "multiway" else [node["left"], node["right"]]
    sizes = [tree_size(ch) for ch in kids]
    return 1 + sum(s[0] for s in sizes), sum(s[1] for s in sizes), max(s[2] for s in sizes)


class Result:
    pass


def run(train, metric, test=None, max_depth=-1, min_samples_split=2):
    """Fit on `train` (path) and return a Result with root_lines, tree_lines, predictions."""
    header, body = read_table(train)
    schema = Schema(header, body)
    X, y = schema.encode(header, body)
    sys.setrecursionlimit(max(1000, 4 * len(X) + 100))
    root = grow(schema, X, y, list(range(len(X))), metric, 0, frozenset(), max_depth, min_samples_split)
    r = Result()
    r.schema = schema
    r.root_lines = root_score_lines(schema, X, y, metric)
    r.tree_lines = tree_lines(schema, root)
    r.nodes, r.leaves, r.depth = tree_size(root)
    if test is not None:
        X, y = schema.encode(*read_table(test))
    r.truth = y
    r.pred = [predict_one(root, row) for row in X]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--test")
    ap.add_argument("--metric", required=True, choices=["gain", "gainratio", "gini"])
    ap.add_argument("--max-depth", type=int, default=-1)
    ap.add_argument("--min-samples-split", type=int, default=2)
    ap.add_argument("--print-tree", action="store_true")
    ap.add_argument("--show-root-scores", action="store_true")
    ap.add_argument("--predictions")
    a = ap.parse_args()
    try:
        r = run(a.train, a.metric, a.test, a.max_depth, a.min_samples_split)
    except InputError as e:
        print(f"reference: error: {e}", file=sys.stderr)
        return 1
    if a.show_root_scores:
        print("\n".join(r.root_lines))
    if a.print_tree:
        print(f"Decision tree (metric={a.metric})")
        print("\n".join(r.tree_lines))
    if a.predictions:
        with open(a.predictions, "w") as fh:
            fh.write("row,actual,predicted\n")
            for i, (t, p) in enumerate(zip(r.truth, r.pred)):
                fh.write(f"{i},{r.schema.classes[t] if t >= 0 else '<unseen>'},{r.schema.classes[p]}\n")
    acc = sum(p == t for p, t in zip(r.pred, r.truth)) / len(r.truth) if r.truth else 0.0
    print(f"REFERENCE metric={a.metric} nodes={r.nodes} leaves={r.leaves} depth={r.depth} "
          f"{'test' if a.test else 'train'}_acc={acc:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
