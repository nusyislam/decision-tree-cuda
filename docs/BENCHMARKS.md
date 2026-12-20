# Benchmarks

Datasets, benchmark scripts and how to reproduce the results in `results/`. Sections 5 and 6 of the [report](../report/report.pdf) discuss the results.

Back to the [README](../README.md).

## Data (UCI)

```
make data                                   # download, preprocess, split (needs network the first time)
.venv/bin/python scripts/dataset_stats.py   # -> results/dataset_stats.csv
.venv/bin/python scripts/sanity_run.py      # -> results/sanity.csv (fully grown and --max-depth 10)
.venv/bin/python scripts/crosscheck_sklearn.py   # -> results/sklearn_crosscheck.csv
scripts/tree_top.sh 3 ./dtree --train data/processed/mushroom.train.csv --metric gain   # top 3 levels
```

| Dataset | Rows | Attributes | Classes | Split used |
|---|---|---|---|---|
| mushroom | 8,124 | 22 categorical (`?` in stalk-root) | 2 | stratified 70/30, seed 42 |
| chess (kr-vs-kp) | 3,196 | 36 categorical | 2 | stratified 70/30, seed 42 |
| connect4 | 67,557 | 42 categorical | 3 | stratified 70/30, seed 42 |
| adult | 48,842 | 8 categorical + 6 continuous | 2 | UCI's adult.data / adult.test |
| covertype | 581,012 | 54 numeric (44 of them 0/1 indicators) | 7 | stratified 70/30, seed 42 |
| covertype_50k / _200k | 50,000 / 200,000 | as covertype | 7 | stratified subsample, then 70/30 |

- `scripts/download_data.sh` fetches the original files into `data/raw/`.
- `scripts/preprocess.py` writes `data/processed/<name>.csv`. Each file has the real attribute names (from the `.names`/`.info` files; kr-vs-kp's names come from the UCI metadata) and the class last. Fields are stripped of whitespace, and `?` is kept. Nothing else is transformed, so covertype's 0/1 indicator columns stay numeric and are inferred as continuous.
- `scripts/make_splits.py` writes `<name>.train.csv`/`.test.csv` and `<name>.folds.csv` (`row_index,fold`: a stratified 5-fold split of `<name>.csv`, seed 42).
- `./dtree --describe` prints the inferred schema without training.
- In `results/sanity.csv` (written before the RSS fix), peak RSS values below about 16 MB are the Python driver's size, not dtree's; see the `peak_rss_kb` note under [Usage](../README.md#usage).

## Running the benchmarks

```
make bench    # run_bench.py all + compare_classifiers.py (serial, single-threaded; about 1.5 h, mostly k-NN/RF on covertype)
make plots    # results/figures/*.png and *.pdf
make verify-baseline   # byte-identity vs the v0-baseline tag, plus before/after timing
```

| Script | Output |
|---|---|
| `scripts/run_bench.py cv` | `results/bench_cv.csv` (per fold) and `bench_cv_summary.csv`: 5-fold CV on the fold files, 3 metrics, accuracy, macro-F1, size, load/train/predict ms, peak RSS. Timings are the median of 3 runs. |
| `scripts/run_bench.py depth` | `results/bench_depth.csv`: `--max-depth` sweep on adult, connect4 and covertype_200k (70/30). |
| `scripts/run_bench.py scaling` | `results/bench_scaling.csv`: covertype 10k to 581k rows, dtree and scikit-learn's tree (median of 3, each in its own process). |
| `scripts/run_bench.py machine` | `results/machine.txt`: CPU, RAM, OS, compiler and flags, library versions. |
| `scripts/compare_classifiers.py` | `results/compare.csv` and `compare_summary.csv`: dtree (from `bench_cv.csv`) vs naive Bayes, k-NN (k=5), random forest (100 trees) and scikit-learn trees on the same folds. Preprocessing is fitted inside each fold (see the script docstring). n_jobs=1 and single-threaded BLAS; 15-minute timeout per run. |
| `compare_classifiers.py --reuse-sklearn` | Adds `dtree_tuned` without re-running scikit-learn: per training fold, a stratified 20% validation split chooses `--max-depth` ∈ {3,5,8,10,15,20,30,none} and the measure; the winner is retrained on the full fold. The chosen settings are in `compare.csv` (`tuned_metric`, `tuned_depth`, `val_acc`, `tuning_ms`). |
| `scripts/verify_baseline.py` | `results/baseline_identity.csv` and `perf_before_after.csv`: builds the `v0-baseline` tag, checks byte-identical output on all 42 sanity configurations, and times both binaries. |
| `scripts/plot.py` | `results/figures/`: cv_accuracy, tree_size, depth_sweep, scaling, compare_accuracy, compare_fit_time, before_after; and per GPU machine gpu_speedup_\<host\>, gpu_breakdown_\<host\>, gpu_scaling_\<host\>, plus gpu_machines when there is more than one `results/gpu_*.csv`. |
| `scripts/training_error_analysis.py` | Why fully grown Connect-4 and Adult trees miss training rows: conflicting identical rows, and impure leaves re-scored on their own rows. Used by `report/make_evidence.sh`. |
| `scripts/covertype_dependence.py` | Correlations among Covertype's continuous attributes and the one-hot structure of its 0/1 columns. Used by `report/make_evidence.sh`. |

## Selected results

**Classifier comparison** (mean test accuracy %, 5-fold CV; `results/compare_summary.csv`):

| dataset | dtree (best) | dtree tuned | naive Bayes | k-NN | random forest | sklearn tree (Gini) |
|---|---|---|---|---|---|---|
| mushroom | 100.00 (gain) | 100.00 | 95.27 | 100.00 | 100.00 | 100.00 |
| chess | 99.56 (Gini) | 99.44 | 87.70 | 93.34 | 99.22 | 99.59 |
| connect4 | 78.16 (ratio) | 78.03 | 72.15 | 72.94 | **83.00** | 76.25 |
| adult | 81.68 (Gini) | **85.98** | 82.71 | 83.48 | 85.40 | 81.43 |
| covertype_50k | 82.60 (ratio) | 82.14 | 65.72 | 83.17 | **87.59** | 82.11 |
| covertype_200k | 90.36 (ratio) | 90.35 | 65.44 | 89.24 | **92.77** | 89.84 |
| covertype | 94.36 (ratio) | 94.35 | 65.44 | 92.89 | **95.53** | 93.87 |

"dtree (best)" is the measure with the highest mean CV accuracy on each dataset, which is slightly optimistic because it is chosen on the same folds; `dtree tuned` picks depth and measure on a held-out validation split inside each training fold. On full Covertype the random forest is 1.2 points more accurate than the best single tree, at 18.6 times dtree's fit time (39,936 against 2,147 ms) and 6.3 times its memory (2,286 against 361 MB).

![Fit time per classifier](../results/figures/compare_fit_time.png)

**Performance pass** (fully grown, 70/30 split, median of 3; `results/perf_before_after.csv`):

| dataset | train ms gain (v0 → new) | gain ratio | Gini | peak RSS MB (v0 → new, Gini) |
|---|---|---|---|---|
| mushroom | 0.27 → 0.24 | 0.24 → 0.24 | 0.99 → 1.03 | 16.2 → 4.8 |
| chess | 0.57 → 0.54 | 0.60 → 0.56 | 0.74 → 0.69 | 13.3 → 4.6 |
| connect4 | 61.3 → 56.0 | 61.9 → 57.5 | 96.8 → 90.1 | 199.7 → 23.9 |
| adult | 50.4 → 27.3 | 83.5 → 37.7 | 120.2 → 61.3 | 42.0 → 14.1 |
| covertype_50k | 522 → 148 | 961 → 204 | 590 → 147 | 157.5 → 36.7 |
| covertype_200k | 2363 → 650 | 4358 → 859 | 2785 → 681 | 619.3 → 125.5 |
| covertype | 7698 → 2102 | 13487 → 2572 | 8913 → 2224 | 1792.5 → 348.8 |

![Performance pass](../results/figures/before_after.png)

**Scaling** (shuffled Covertype subsamples; `results/bench_scaling.csv`): from 10,000 to 581,012 rows (58×), dtree's Gini training time grows from 38.8 ms to 3,317.8 ms (85.5×) and scikit-learn's from 57.5 ms to 4,518.6 ms (78.5×).

![Scaling](../results/figures/scaling.png)

## Row order affects speed, not results

dtree's per-node passes read each column at the node's row ids. `covertype.csv` keeps UCI's spatially ordered rows, so a node's rows sit close together in memory. A shuffled copy grows the identical tree 1.6× more slowly (2.03 s vs 3.29 s); the 400k subsample put back into file order is 1.5× faster (2.16 s vs 1.42 s). Because of this, the scaling series uses shuffled order at every size (`covertype_581k` is the full set, shuffled). The CV fold files keep each dataset's file order: shuffled for the covertype_50k/200k subsamples, original order for full covertype.
