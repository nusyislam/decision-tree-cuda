"""Shared helpers for the benchmark scripts (run_bench.py, compare_classifiers.py)."""
import csv
import os
import statistics
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
DTREE = os.path.join(ROOT, "dtree")
CV_DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
METRICS = ["gain", "gainratio", "gini"]

# Keep every library single-threaded, so timings compare with single-threaded dtree.
SINGLE_THREAD_ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                         BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def peak_rss_kb():
    """This process's peak RSS in KB. VmHWM, not ru_maxrss: Linux carries ru_maxrss over
    from the parent across fork+exec, which would report the driver's size."""
    with open("/proc/self/status") as fh:
        for ln in fh:
            if ln.startswith("VmHWM:"):
                return int(ln.split()[1])
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run_dtree(args, binary=DTREE, timeout=None):
    """Run dtree and return its SUMMARY fields as a dict of strings."""
    p = subprocess.run([binary] + args, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"dtree {' '.join(args)} failed ({p.returncode}): {p.stderr[-1000:]}")
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("SUMMARY"))
    return dict(t.split("=", 1) for t in line.split()[1:])


def median_runs(runs, keys):
    return {k: statistics.median(float(r[k]) for r in runs) for k in keys}


def read_lines(name):
    with open(os.path.join(PROC, f"{name}.csv")) as fh:
        lines = fh.readlines()
    return lines[0], lines[1:]


def read_folds(name):
    with open(os.path.join(PROC, f"{name}.folds.csv")) as fh:
        rd = csv.DictReader(fh)
        return [int(r["fold"]) for r in rd]


def write_fold_files(header, rows, folds, fold, tr_path, te_path):
    """Write fold `fold` as the test file and the other folds as the train file (raw lines)."""
    with open(tr_path, "w") as tr, open(te_path, "w") as te:
        tr.write(header)
        te.write(header)
        for line, f in zip(rows, folds):
            (te if f == fold else tr).write(line)


def dtree_types(name, binary=DTREE):
    """Attribute name -> 'categorical' | 'continuous', as inferred by dtree."""
    out = subprocess.run([binary, "--train", os.path.join(PROC, f"{name}.csv"), "--describe"],
                         capture_output=True, text=True, check=True).stdout
    types = {}
    for ln in out.splitlines():
        if ln.startswith("attr "):
            kv = dict(t.split("=", 1) for t in ln.split()[1:])
            types[kv["name"]] = kv["type"]
    return types


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
