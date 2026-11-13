#!/usr/bin/env python3
"""Compare dtree with sklearn classifiers on the same 5-fold CV splits.

dtree rows are taken from results/bench_cv.csv (run_bench.py cv), which uses the
same folds. All three metrics are listed, and the per-dataset best (highest mean
CV accuracy) is marked. Choosing the best metric on the same folds is slightly
optimistic.

sklearn classifiers. Every (dataset, fold, classifier) runs in its own subprocess
with n_jobs=1 and BLAS/OpenMP limited to one thread. Preprocessing is fitted on
the training fold only. Attribute types come from `dtree --describe`.
  nb      Mixed naive Bayes. CategoricalNB (alpha=1) on categorical attributes,
          GaussianNB on continuous ones; the joint log-likelihoods are summed
          (the class prior is counted once). Numeric columns that only take the
          values 0/1 in the training fold (covertype's indicators) are treated as
          categorical. A category not seen in training maps to an extra index
          that gets only the smoothing mass.
  knn     KNeighborsClassifier(n_neighbors=5). One-hot categoricals (unknown ->
          all zeros), StandardScaler on continuous attributes, 0/1 indicators
          passed through unscaled.
  rf      RandomForestClassifier(n_estimators=100, random_state=0). One-hot
          categoricals, numeric columns passed through.
  dt_gini / dt_entropy
          DecisionTreeClassifier(random_state=0), reference rows; same encoding as rf.
Recorded: accuracy, macro-F1, fit time, predict time (test fold only), process
peak RSS (VmHWM) and RSS after loading the data, before fitting. A run longer
than --timeout seconds (default 900) is killed and recorded as "timeout"; the
remaining folds of that classifier on that dataset are recorded as
"skipped_after_timeout" and not run. Nothing is subsampled.
dtree_tuned: inside each training fold, a stratified 20% (seed 42) is held out
as validation. --max-depth in {3,5,8,10,15,20,30,none} x the three metrics are
trained on the other 80% and scored on the validation part. The winner is the
highest validation accuracy; ties go to the shallower depth, then to the metric
order gain, gainratio, gini. The winner is retrained on the full training fold
and evaluated on the test fold. Per fold, the chosen metric/depth, the
validation accuracy and the total tuning time are recorded. fit_ms is the final
retrain only; tuning_ms is the 24 tuning fits.
-> results/compare.csv (per fold), results/compare_summary.csv (mean, std)

usage: compare_classifiers.py [--datasets a,b] [--classifiers nb,knn,rf,dt_gini,dt_entropy] [--timeout 900]
                              [--reuse-sklearn]   (keep the sklearn rows already in results/compare.csv)
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchlib import (CV_DATASETS, METRICS, PROC, RESULTS, SINGLE_THREAD_ENV, dtree_types, peak_rss_kb,  # noqa
                      read_folds, read_lines, run_dtree, write_csv, write_fold_files)

CLASSIFIERS = ["nb", "knn", "rf", "dt_gini", "dt_entropy"]
TUNE_DEPTHS = ["3", "5", "8", "10", "15", "20", "30", "none"]
FIELDS = ["dataset", "fold", "classifier", "best_dtree", "status", "test_acc", "macro_f1", "fit_ms", "predict_ms",
          "peak_rss_kb", "rss_after_load_kb", "train_rows", "tuned_metric", "tuned_depth", "val_acc", "tuning_ms"]


# ------------------------------------------------------------------- child process

class MixedNB:
    """CategoricalNB on categorical columns + GaussianNB on continuous columns."""

    def __init__(self, cat_idx, num_idx):
        self.cat_idx, self.num_idx = cat_idx, num_idx

    def _encode(self, X):
        import numpy as np
        out = np.empty((X.shape[0], len(self.cat_idx)), dtype=np.int64)
        for j, c in enumerate(self.cat_idx):
            m, unk = self.maps[j], len(self.maps[j])
            out[:, j] = [m.get(v, unk) for v in X[:, c]]
        return out

    def fit(self, X, y):
        import numpy as np
        from sklearn.naive_bayes import CategoricalNB, GaussianNB
        self.classes_ = np.unique(y)
        self.cnb = self.gnb = None
        if self.cat_idx:
            self.maps = [{v: i for i, v in enumerate(sorted(set(X[:, c])))} for c in self.cat_idx]
            self.cnb = CategoricalNB(alpha=1.0, min_categories=[len(m) + 1 for m in self.maps])
            self.cnb.fit(self._encode(X), y)
        if self.num_idx:
            self.gnb = GaussianNB().fit(X[:, self.num_idx].astype(float), y)
        return self

    def predict(self, X):
        import numpy as np
        jll = 0.0
        if self.cnb is not None:
            jll = jll + self.cnb.predict_joint_log_proba(self._encode(X))
        if self.gnb is not None:
            jll = jll + self.gnb.predict_joint_log_proba(X[:, self.num_idx].astype(float))
        if self.cnb is not None and self.gnb is not None:
            jll = jll - np.log(self.gnb.class_prior_)  # the prior was counted twice
        return self.classes_[np.argmax(jll, axis=1)]


def child(name, fold, clf_name):
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    types = json.loads(os.environ["DTREE_TYPES"])
    attrs = list(types)
    df = pd.read_csv(os.path.join(PROC, f"{name}.csv"), keep_default_na=False, na_filter=False,
                     dtype={a: (str if t == "categorical" else np.float64) for a, t in types.items()})
    label = df.columns[-1]
    df[label] = df[label].astype(str)
    folds = np.array(read_folds(name))
    tr, te = df[folds != fold], df[folds == fold]
    Xtr, Xte, ytr, yte = tr[attrs], te[attrs], tr[label].to_numpy(), te[label].to_numpy()
    cat = [a for a in attrs if types[a] == "categorical"]
    num = [a for a in attrs if types[a] == "continuous"]
    binary = [a for a in num if set(np.unique(Xtr[a])) <= {0.0, 1.0}]
    real = [a for a in num if a not in binary]
    rss_load = peak_rss_kb()

    if clf_name == "nb":
        nb_cat = cat + binary
        cols = nb_cat + real
        model = MixedNB(list(range(len(nb_cat))), list(range(len(nb_cat), len(cols))))
        Xtr_, Xte_ = Xtr[cols].to_numpy(dtype=object), Xte[cols].to_numpy(dtype=object)
    else:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if clf_name == "knn":
            ct = ColumnTransformer([("cat", onehot, cat), ("real", StandardScaler(), real),
                                    ("bin", "passthrough", binary)], sparse_threshold=0)
            est = KNeighborsClassifier(n_neighbors=5, n_jobs=1)
        else:
            ct = ColumnTransformer([("cat", onehot, cat), ("num", "passthrough", num)], sparse_threshold=0)
            est = (RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=0) if clf_name == "rf" else
                   DecisionTreeClassifier(criterion=clf_name.split("_")[1], random_state=0))
        model = make_pipeline(ct, est)
        Xtr_, Xte_ = Xtr, Xte

    t0 = time.perf_counter()
    model.fit(Xtr_, ytr)
    fit_ms = 1000 * (time.perf_counter() - t0)
    t0 = time.perf_counter()
    pred = model.predict(Xte_)
    predict_ms = 1000 * (time.perf_counter() - t0)
    print(json.dumps({
        "test_acc": accuracy_score(yte, pred),
        "macro_f1": f1_score(yte, pred, labels=sorted(set(yte) | set(pred)), average="macro", zero_division=0),
        "fit_ms": fit_ms, "predict_ms": predict_ms, "rss_after_load_kb": rss_load,
        "peak_rss_kb": peak_rss_kb(),
        "train_rows": len(ytr)}))


# --------------------------------------------------------------------------- driver

def macro_f1_file(pred_path):
    from sklearn.metrics import f1_score
    actual, pred = [], []
    with open(pred_path) as fh:
        next(fh)
        for ln in fh:
            _, a, p = ln.rstrip("\n").split(",")
            actual.append(a)
            pred.append(p)
    return f1_score(actual, pred, labels=sorted(set(actual) | set(pred)), average="macro", zero_division=0)


def tuned_rows(name):
    """dtree_tuned: choose (metric, max-depth) on an inner stratified 20% validation split."""
    import tempfile
    from sklearn.model_selection import train_test_split
    header, lines = read_lines(name)
    folds = read_folds(name)
    labels = [ln.rstrip("\n").rsplit(",", 1)[1] for ln in lines]
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        f = {k: os.path.join(tmp, f"{k}.csv") for k in ("train", "test", "sub", "val", "pred")}
        for fold in range(5):
            write_fold_files(header, lines, folds, fold, f["train"], f["test"])
            tr_idx = [i for i, fo in enumerate(folds) if fo != fold]
            sub, val = train_test_split(tr_idx, test_size=0.2, random_state=42, stratify=[labels[i] for i in tr_idx])
            for path, ids in ((f["sub"], sorted(sub)), (f["val"], sorted(val))):
                with open(path, "w") as fh:
                    fh.write(header)
                    fh.writelines(lines[i] for i in ids)
            t0 = time.perf_counter()
            scores = []
            for mi, metric in enumerate(METRICS):
                for di, depth in enumerate(TUNE_DEPTHS):
                    args = ["--train", f["sub"], "--test", f["val"], "--metric", metric]
                    if depth != "none":
                        args += ["--max-depth", depth]
                    acc = float(run_dtree(args)["test_acc"])
                    scores.append((-acc, di, mi, metric, depth, acc))
            tuning_ms = 1000 * (time.perf_counter() - t0)
            _, _, _, metric, depth, val_acc = min(scores)
            args = ["--train", f["train"], "--test", f["test"], "--metric", metric, "--predictions", f["pred"]]
            if depth != "none":
                args += ["--max-depth", depth]
            s = run_dtree(args)
            row = {"dataset": name, "fold": fold, "classifier": "dtree_tuned", "best_dtree": "", "status": "ok",
                   "test_acc": float(s["test_acc"]), "macro_f1": round(macro_f1_file(f["pred"]), 6),
                   "fit_ms": float(s["train_ms"]), "predict_ms": float(s["predict_test_ms"]),
                   "peak_rss_kb": int(s["peak_rss_kb"]), "rss_after_load_kb": "", "train_rows": int(s["train_rows"]),
                   "tuned_metric": metric, "tuned_depth": depth, "val_acc": val_acc, "tuning_ms": round(tuning_ms, 1)}
            out.append(row)
            print(f"  {name:<15} fold {fold} dtree_tuned metric={metric:<9} depth={depth:<4} val={val_acc:.4f} "
                  f"test={row['test_acc']:.4f} tuning={tuning_ms / 1000:.1f}s", flush=True)
    return out


def dtree_rows():
    path = os.path.join(RESULTS, "bench_cv.csv")
    if not os.path.exists(path):
        sys.exit("results/bench_cv.csv missing: run `scripts/run_bench.py cv` first")
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        return child(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(CV_DATASETS))
    ap.add_argument("--classifiers", default=",".join(CLASSIFIERS))
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--reuse-sklearn", action="store_true",
                    help="do not run the sklearn classifiers; keep their rows from results/compare.csv")
    a = ap.parse_args()
    datasets, clfs = a.datasets.split(","), a.classifiers.split(",")

    rows = []
    cv = dtree_rows()
    for name in datasets:
        sel = [r for r in cv if r["dataset"] == name]
        means = {m: statistics.mean(float(r["test_acc"]) for r in sel if r["metric"] == m) for m in METRICS}
        best = max(METRICS, key=lambda m: (means[m], -METRICS.index(m)))
        for r in sel:
            rows.append({"dataset": name, "fold": int(r["fold"]), "classifier": f"dtree_{r['metric']}",
                         "best_dtree": int(r["metric"] == best), "status": "ok",
                         "test_acc": float(r["test_acc"]), "macro_f1": float(r["macro_f1"]),
                         "fit_ms": float(r["train_ms"]), "predict_ms": float(r["predict_test_ms"]),
                         "peak_rss_kb": int(float(r["peak_rss_kb"])), "rss_after_load_kb": "",
                         "train_rows": int(r["train_rows"])})

    for name in datasets:
        rows += tuned_rows(name)

    if a.reuse_sklearn:
        with open(os.path.join(RESULTS, "compare.csv")) as fh:
            old = [r for r in csv.DictReader(fh) if r["classifier"] in clfs and r["dataset"] in datasets]
        rows += old
        print(f"reused {len(old)} sklearn rows from results/compare.csv")
    for name in ([] if a.reuse_sklearn else datasets):
        env = dict(SINGLE_THREAD_ENV, DTREE_TYPES=json.dumps(dtree_types(name)))
        for clf in clfs:
            timed_out = False
            for fold in range(5):
                row = {k: "" for k in FIELDS}
                row.update({"dataset": name, "fold": fold, "classifier": clf, "status": "ok"})
                if timed_out:
                    row["status"] = "skipped_after_timeout"
                    rows.append(row)
                    continue
                t0 = time.perf_counter()
                try:
                    p = subprocess.run([sys.executable, os.path.abspath(__file__), "_child", name, str(fold), clf],
                                       capture_output=True, text=True, env=env, timeout=a.timeout)
                    if p.returncode != 0:
                        row["status"] = f"error({p.returncode})"
                        print(p.stderr[-2000:], file=sys.stderr)
                    else:
                        row.update(json.loads(p.stdout.strip().splitlines()[-1]))
                except subprocess.TimeoutExpired:
                    row["status"] = "timeout"
                    timed_out = True
                rows.append(row)
                wall = time.perf_counter() - t0
                if row["status"] == "ok":
                    print(f"  {name:<15} fold {fold} {clf:<10} acc={row['test_acc']:.4f} f1={row['macro_f1']:.4f} "
                          f"fit={row['fit_ms'] / 1000:>8.2f}s pred={row['predict_ms'] / 1000:>8.2f}s "
                          f"rss_MB={row['peak_rss_kb'] / 1024:>6.0f}", flush=True)
                else:
                    print(f"  {name:<15} fold {fold} {clf:<10} {row['status']} after {wall:.0f}s", flush=True)
            write_csv(os.path.join(RESULTS, "compare.csv"), [{k: r.get(k, "") for k in FIELDS} for r in rows])

    rows = [{k: r.get(k, "") for k in FIELDS} for r in rows]
    write_csv(os.path.join(RESULTS, "compare.csv"), rows)
    summary = []
    for name in datasets:
        for clf in [f"dtree_{m}" for m in METRICS] + ["dtree_tuned"] + clfs:
            sel = [r for r in rows if r["dataset"] == name and r["classifier"] == clf]
            ok = [r for r in sel if r["status"] == "ok"]
            out = {"dataset": name, "classifier": clf, "best_dtree": sel[0]["best_dtree"] if sel else "",
                   "folds_ok": len(ok), "status": "ok" if len(ok) == len(sel) else
                   ",".join(sorted({r["status"] for r in sel if r["status"] != "ok"}))}
            for k in ("test_acc", "macro_f1", "fit_ms", "predict_ms", "peak_rss_kb", "tuning_ms"):
                vals = [float(r[k]) for r in ok if r.get(k) not in ("", None)]
                out[f"{k}_mean"] = round(statistics.mean(vals), 6) if vals else ""
                out[f"{k}_std"] = round(statistics.stdev(vals), 6) if len(vals) > 1 else ""
            out["tuned_settings"] = " ".join(f"{r['tuned_metric']}/{r['tuned_depth']}" for r in sel
                                             if r.get("tuned_metric"))
            summary.append(out)
    write_csv(os.path.join(RESULTS, "compare_summary.csv"), summary)
    print("-> results/compare.csv, results/compare_summary.csv")


if __name__ == "__main__":
    main()
