#!/usr/bin/env python3
"""Differential test: ./dtree vs tests/reference_tree.py on random small datasets.

Each trial generates one training set and one held-out set, then runs all three
metrics with the same (sometimes random) --max-depth / --min-samples-split.
For each metric it requires all of these to be identical:
  * the printed tree
  * the root-score lines (numbers compared within 2e-6; they are printed to 6 dp)
  * the root choice
  * the held-out predictions
It also requires a zero exit code and no sanitizer output.

Each trial is reproducible from (seed, trial). Failures are saved to
tests/failures/seed<S>_trial<T>_<metric>/.

usage: differential.py [--bin ./dtree] [--trials 500] [--seed 1] [--jobs N] [--only T] [--extra-args "..."]
"""
import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference_tree as ref  # noqa: E402

METRICS = ("gain", "gainratio", "gini")
# Coverage counters. Split/tree counters are per (trial, metric); data counters per trial.
COVER_KEYS = ("split_threshold", "split_multiway", "split_subset", "tree_depth>=3", "single_leaf",
              "data_with_?", "test_unseen_cat", "duplicate_rows", "onevsrest_>12_values", "stopping_params")
FAIL_DIR = os.path.join(HERE, "failures")
SANITIZER = re.compile(r"AddressSanitizer|LeakSanitizer|runtime error:")


# --------------------------------------------------------------------- generator

def make_column(rng, n):
    """Return a column spec: a function producing one value token, and its kind."""
    kind = rng.choice(["cat", "cont"])
    p_missing = rng.choice([0.0, 0.0, 0.1, 0.25])
    constant = rng.random() < 0.12
    if kind == "cat":
        nvals = 1 if constant else (rng.randint(13, 15) if rng.random() < 0.05 else rng.randint(2, 5))
        vals = [f"c{i}" for i in range(nvals)]
        draw = lambda: rng.choice(vals)  # noqa: E731
    else:
        style = rng.choice(["smallint", "halves", "float"])
        if constant:
            c = rng.choice(["3", "2.5", "-1"])
            draw = lambda: c  # noqa: E731
        elif style == "smallint":  # many ties
            hi = rng.randint(1, 6)
            draw = lambda: str(rng.randint(0, hi))  # noqa: E731
        elif style == "halves":
            draw = lambda: str(rng.randint(-8, 8) / 2)  # noqa: E731
        else:
            draw = lambda: "%.3f" % rng.uniform(-50, 50)  # noqa: E731
    return {"kind": kind, "draw": draw, "p_missing": p_missing}


def gen_value(rng, col, unseen_ok=False):
    if rng.random() < col["p_missing"]:
        return "?"
    if unseen_ok and col["kind"] == "cat" and rng.random() < 0.08:
        return "zz_unseen"
    return col["draw"]()


def generate(rng):
    n = rng.randint(5, 60)
    n_attr = rng.randint(1, 6)
    k = rng.randint(2, 4)
    cols = [make_column(rng, n) for _ in range(n_attr)]
    classes = [f"k{i}" for i in range(k)]
    # Labels depend on one attribute (via a random value -> class table) plus noise,
    # or are fully random, so the trees are neither always trivial nor always pure.
    driver = rng.randrange(n_attr)
    table = {}
    noise = rng.choice([0.0, 0.1, 0.3, 1.0])

    def label(row):
        if rng.random() < noise:
            return rng.choice(classes)
        return table.setdefault(row[driver], rng.choice(classes))

    def rows(m, unseen_ok):
        out = []
        for _ in range(m):
            r = [gen_value(rng, c, unseen_ok) for c in cols]
            out.append(r + [label(r)])
        return out

    train = rows(n, False)
    # Duplicate rows: exact copies, and copies with a different label (conflicts).
    for _ in range(min(rng.choice([0, 0, 1, 3, 8]), 60 - n)):  # total stays within 5-60
        r = list(rng.choice(train))
        if rng.random() < 0.5:
            r[-1] = rng.choice(classes)
        train.append(r)
    rng.shuffle(train)

    test = rows(rng.randint(5, 30), True)
    # A "categorical" column whose training values are all "?" is inferred as
    # continuous (all missing); keep the held-out column consistent with that.
    for j, c in enumerate(cols):
        if c["kind"] == "cat" and all(r[j] == "?" for r in train):
            for r in test:
                r[j] = "?"
    header = [f"a{j}" for j in range(n_attr)] + ["cls"]
    params = {}
    if rng.random() < 0.4:
        params["max_depth"] = rng.randint(0, 4)
    if rng.random() < 0.4:
        params["min_samples_split"] = rng.randint(2, 12)
    return header, train, test, params


def write_csv(path, header, rows):
    with open(path, "w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(r) + "\n")


# ------------------------------------------------------------------------ checks

ROOT_LINE = re.compile(r'^root_score metric=\S+ attr=(\S+) (.*) split="(.*)"$')


def parse_root(lines):
    imp, best, scores = None, None, {}
    for ln in lines:
        if ln.startswith("root_impurity"):
            imp = float(ln.split("value=")[1])
        elif ln.startswith("root_best"):
            best = ln.split("attr=")[1]
        elif ln.startswith("root_score"):
            m = ROOT_LINE.match(ln)
            fields = dict(kv.split("=") for kv in m.group(2).split())
            scores[m.group(1)] = (fields, m.group(3))
    return imp, best, scores


def compare_root(cpp_lines, ref_lines):
    errs = []
    ci, cb, cs = parse_root(cpp_lines)
    ri, rb, rs = parse_root(ref_lines)
    if ci is None or abs(ci - ri) > 2e-6:
        errs.append(f"root impurity {ci} vs {ri}")
    if cb != rb:
        errs.append(f"root_best {cb} vs {rb}")
    if cs.keys() != rs.keys():
        errs.append("root_score attribute sets differ")
        return errs
    for a in cs:
        (cf, csplit), (rf, rsplit) = cs[a], rs[a]
        if csplit != rsplit:
            errs.append(f"{a}: split '{csplit}' vs '{rsplit}'")
        for key in ("valid", "eligible"):
            if cf[key] != rf[key]:
                errs.append(f"{a}: {key} {cf[key]} vs {rf[key]}")
        for key in ("score", "gain", "child_impurity", "split_info"):
            if abs(float(cf[key]) - float(rf[key])) > 2e-6:
                errs.append(f"{a}: {key} {cf[key]} vs {rf[key]}")
    return errs


def run_trial(args):
    binary, seed, trial, extra_args = args
    rng = random.Random(f"{seed}:{trial}")
    header, train, test, params = generate(rng)
    failures = []
    cover = {k: 0 for k in COVER_KEYS}
    with tempfile.TemporaryDirectory() as tmp:
        tr, te = os.path.join(tmp, "train.csv"), os.path.join(tmp, "test.csv")
        write_csv(tr, header, train)
        write_csv(te, header, test)
        extra = []
        if "max_depth" in params:
            extra += ["--max-depth", str(params["max_depth"])]
        if "min_samples_split" in params:
            extra += ["--min-samples-split", str(params["min_samples_split"])]
        for metric in METRICS:
            pred = os.path.join(tmp, f"pred_{metric}.csv")
            cmd = [binary, "--train", tr, "--test", te, "--metric", metric, "--print-tree",
                   "--show-root-scores", "--predictions", pred] + extra + extra_args
            p = subprocess.run(cmd, capture_output=True, text=True)
            errs = []
            if p.returncode != 0:
                errs.append(f"dtree exit code {p.returncode}")
            if SANITIZER.search(p.stderr):
                errs.append("sanitizer report")
            out = p.stdout.splitlines()
            cpp_root = [ln for ln in out if ln.startswith("root_")]
            try:
                start = out.index(f"Decision tree (metric={metric})") + 1
                end = next(i for i, ln in enumerate(out) if ln.startswith("SUMMARY"))
                cpp_tree = [ln for ln in out[start:end] if not ln.startswith("GPU name=")]  # dtree_cuda info line
            except (ValueError, StopIteration):
                cpp_tree = []
                errs.append("could not find tree in dtree output")
            cpp_pred = []
            if os.path.exists(pred):
                with open(pred) as fh:
                    cpp_pred = [ln.rstrip("\n").split(",")[2] for ln in fh.readlines()[1:]]

            r = ref.run(tr, metric, te, params.get("max_depth", -1), params.get("min_samples_split", 2))
            ref_pred = [r.schema.classes[c] for c in r.pred]
            if not errs:
                errs += compare_root(cpp_root, r.root_lines)
                if cpp_tree != r.tree_lines:
                    errs.append("trees differ")
                if cpp_pred != ref_pred:
                    bad = sum(a != b for a, b in zip(cpp_pred, ref_pred))
                    errs.append(f"predictions differ on {bad} of {len(ref_pred)} rows")
            cov = r.tree_lines
            cover["split_threshold"] += any(" <= " in ln for ln in cov)
            cover["split_multiway"] += any(re.search(r"-- a\d+ = ", ln) for ln in cov)
            cover["split_subset"] += any(" in {" in ln for ln in cov)
            cover["tree_depth>=3"] += r.depth >= 3
            cover["single_leaf"] += r.nodes == 1
            if errs:
                d = os.path.join(FAIL_DIR, f"seed{seed}_trial{trial}_{metric}")
                os.makedirs(d, exist_ok=True)
                shutil.copy(tr, d)
                shutil.copy(te, d)
                with open(os.path.join(d, "cpp_tree.txt"), "w") as fh:
                    fh.write("\n".join(cpp_root + [""] + cpp_tree) + "\n")
                with open(os.path.join(d, "ref_tree.txt"), "w") as fh:
                    fh.write("\n".join(r.root_lines + [""] + r.tree_lines) + "\n")
                with open(os.path.join(d, "report.txt"), "w") as fh:
                    fh.write(" ".join(cmd).replace(tmp, ".") + "\n\n" + "\n".join(errs) + "\n\nstderr:\n" + p.stderr)
                failures.append((trial, metric, errs, d))
    flat_train = [v for r in train for v in r]
    cover["data_with_?"] = "?" in flat_train
    cover["test_unseen_cat"] = any("zz_unseen" in r for r in test)
    cover["duplicate_rows"] = len({tuple(r[:-1]) for r in train}) < len(train)
    cat_values = [{r[j] for r in train} - {"?"} for j in range(len(header) - 1)]
    cover["onevsrest_>12_values"] = any(len(v) > 12 and all(x.startswith("c") for x in v) for v in cat_values)
    cover["stopping_params"] = bool(params)
    return trial, failures, {"rows": len(train), "cover": cover}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./dtree")
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--only", type=int, help="run a single trial number")
    ap.add_argument("--extra-args", default="", help="extra arguments for the binary (e.g. --gpu-min-rows 1)")
    a = ap.parse_args()
    binary = os.path.abspath(a.bin)
    trials = [a.only] if a.only is not None else range(a.trials)
    jobs = [(binary, a.seed, t, a.extra_args.split()) for t in trials]

    all_failures, n_rows = [], []
    cover = {k: 0 for k in COVER_KEYS}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for trial, failures, stats in ex.map(run_trial, jobs, chunksize=4):
            all_failures += failures
            n_rows.append(stats["rows"])
            for k, v in stats["cover"].items():
                cover[k] += int(v)
    total = len(jobs) * len(METRICS)
    print(f"differential: bin={a.bin}{' ' + a.extra_args if a.extra_args else ''} seed={a.seed} trials={len(jobs)} comparisons={total} "
          f"rows={min(n_rows)}-{max(n_rows)} failures={len(all_failures)}")
    print("  coverage: " + ", ".join(f"{k}={v}" for k, v in cover.items()))
    for trial, metric, errs, d in all_failures[:20]:
        print(f"  FAIL trial={trial} metric={metric}: {'; '.join(errs[:3])}  -> {os.path.relpath(d)}")
    return 1 if all_failures else 0


if __name__ == "__main__":
    sys.exit(main())
