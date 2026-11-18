# dtree: Decision Tree Induction in C++17

A from-scratch decision tree classifier (no ML libraries). It supports three attribute selection measures:

| `--metric`  | Measure                    | Categorical split          | Continuous split |
|-------------|----------------------------|----------------------------|------------------|
| `gain`      | Information gain (ID3)     | multiway, one branch per value | binary `A <= t` |
| `gainratio` | Gain ratio (C4.5)          | multiway, one branch per value | binary `A <= t` |
| `gini`      | Gini index (CART)          | binary subset split            | binary `A <= t` |

## Build and test

```
make            # builds ./dtree (-O2) and ./dtree_debug (-g, ASan + UBSan)
make test       # creates .venv (requirements.txt) and runs every suite against both binaries
make test TRIALS=2000 SEED=7   # a longer differential run
```

See [Test suite](#test-suite) for what `make test` runs.

## Benchmark data (UCI)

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
- In `results/sanity.csv` (written before the RSS fix), peak RSS values below about 16 MB are the Python driver's size, not dtree's; see the `peak_rss_kb` note under Usage.

## Benchmarks

```
make bench    # run_bench.py all + compare_classifiers.py (serial, single-threaded; about 1.5 h, mostly k-NN/RF on covertype)
make plots    # results/figures/*.png and *.pdf
make verify-baseline   # byte-identity vs the v0-baseline tag, plus before/after timing
```

| Script | Output |
|---|---|
| `scripts/run_bench.py cv` | `results/bench_cv.csv` (per fold) and `bench_cv_summary.csv`: 5-fold CV on the fold files, 3 metrics, accuracy, macro-F1, size, load/train/predict ms, peak RSS. Timings are the median of 3 runs. |
| `scripts/run_bench.py depth` | `results/bench_depth.csv`: `--max-depth` sweep on adult, connect4 and covertype_200k (70/30). |
| `scripts/run_bench.py scaling` | `results/bench_scaling.csv`: covertype 10k to 581k rows, dtree and sklearn's tree (median of 3, each in its own process). |
| `scripts/run_bench.py machine` | `results/machine.txt`: CPU, RAM, OS, compiler and flags, library versions. |
| `scripts/compare_classifiers.py` | `results/compare.csv` and `compare_summary.csv`: dtree (from `bench_cv.csv`) vs naive Bayes, k-NN (k=5), random forest (100 trees) and sklearn trees on the same folds. Preprocessing is fitted inside each fold (see the script docstring). n_jobs=1 and single-threaded BLAS; 15-minute timeout per run. |
| `compare_classifiers.py --reuse-sklearn` | Adds `dtree_tuned` without re-running sklearn: per training fold, a stratified 20% validation split chooses `--max-depth` ∈ {3,5,8,10,15,20,30,none} and the measure; the winner is retrained on the full fold. The chosen settings are in `compare.csv` (`tuned_metric`, `tuned_depth`, `val_acc`, `tuning_ms`). |
| `scripts/plot.py` | `results/figures/`: cv_accuracy, tree_size, depth_sweep, scaling, compare_accuracy, compare_fit_time, before_after; and per GPU machine gpu_speedup_\<host\>, gpu_breakdown_\<host\>, gpu_scaling_\<host\>, plus gpu_machines when there is more than one `results/gpu_*.csv`. |
| `scripts/training_error_analysis.py` | Why fully grown Connect-4 and Adult trees miss training rows: conflicting identical rows, and impure leaves re-scored on their own rows. Used by `report/make_evidence.sh`. |
| `scripts/covertype_dependence.py` | Correlations among Covertype's continuous attributes and the one-hot structure of its 0/1 columns. Used by `report/make_evidence.sh`. |

**Row order affects speed, not results.** dtree's per-node passes read each column at the node's row ids. `covertype.csv` keeps UCI's spatially ordered rows, so a node's rows sit close together in memory. A shuffled copy grows the identical tree 1.6× more slowly (2.03 s vs 3.29 s); the 400k subsample put back into file order is 1.5× faster (2.16 s vs 1.42 s). Because of this, the scaling series uses shuffled order at every size (`covertype_581k` is the full set, shuffled). The CV fold files keep each dataset's file order: shuffled for the covertype_50k/200k subsamples, original order for full covertype.

## GPU build (`dtree_cuda`)

```
make cuda          # ./dtree_cuda (needs nvcc; the CPU targets and make test never do)
make test-cuda     # correctness suite, see below
make bench-gpu     # results/gpu_<host>.csv, gpu_minrows_<host>.csv, machine_<host>.txt
```

**Building.** The `.cpp` files, including all split scoring, are compiled by `$(CXX)` exactly as for `./dtree`. Only `src/gpu_split.cu` and `src/gpu_predict.cu` go through nvcc, and linking is done with `$(CXX)`.
- **Host compiler:** `scripts/find_nvcc_host.sh` picks the first host compiler nvcc accepts. Here nvcc 12.4 rejects the default g++ 15 ("gcc versions later than 13 are not supported"), so it uses **g++-13**. Ubuntu's packaged `/usr/bin/nvcc` also has a wrapper `g++` that silently picks g++-13, which is why the script tries versioned names first.
- **Architecture:** `scripts/cuda_arch.sh` reads the GPU's compute capability (sm_89 here, sm_87 on Jetson Orin).
- **Portability:** the CUDA code uses nothing newer than CUDA 11.4 (JetPack 5): int `atomicAdd`, shared memory, events and `cudaMemcpy2D`.
- **FMA:** all host code is built with `-ffp-contract=off`, so ARM and x86 produce bit-identical scores. On default x86-64 the flag changes nothing; the identity check against `v0-baseline` still gives 42/42.

**Design.**
- **Kernel 1 (histograms).** The tree grows level by level (`DecisionTree::fit_levelwise`). For the current level's nodes with ≥ `--gpu-min-rows` rows (default 512), the GPU builds integer class histograms per (node, attribute, bin), using `HistLayout`: value rank or missing bin for continuous attributes, category id for categorical ones.
  - Resident on the GPU for the whole run: the training data's bin codes (uint16 when every attribute has < 65,536 bins) and labels.
  - The row index array is uploaded once per level.
  - One block handles a 2,048-row chunk of one node for one attribute. Attributes with bins × classes ≤ 4,096 count in shared memory; larger ones use global atomics, in a separate launch so they don't reserve shared memory.
  - Counts are integers, so they're exact. The histograms come back to the host, and `SplitFinder::evaluate_hist` scores them with the same candidate order, `score_partition` code and tie-breaking as the CPU build.
  - Nodes below the cutoff grow their whole subtree on the CPU (`grow_subtree`, the same code as `fit`). A node's split depends only on its rows, depth and the categorical attributes used on its path, so the tree is identical. Only internal node numbering differs, and nothing printed or predicted depends on it.
- **Memory budget.** `--gpu-mem-mb N` is the budget for all of dtree_cuda's device allocations. The default is half the free memory; `min` means the smallest budget that works, i.e. one node per batch. Each level's nodes are processed in batches that fit; prediction processes rows in chunks that fit.
- **Kernel 2 (prediction).** The tree is flattened into arrays and each thread walks one row, with the same `v <= t` comparisons and NaN and unseen-category rules as `predict_row`.

**SUMMARY fields of dtree_cuda.** In addition to the CPU build's fields:
- `gpu_init_ms`: context creation.
- `transfer_ms`: building and uploading the codes and labels, excluded from `train_ms`.
- `train_ms` = `cpu_rank_ms + hist_ms + cpu_score_ms + cpu_small_ms + cpu_other_ms`, where `hist_ms` = `hist_kernel_ms + hist_d2h_ms + idx_h2d_ms + hist_other_ms` (memset and launch/sync).
- Counts: `levels`, `batches`, `gpu_nodes`, `cpu_subtrees`.
- Memory: `gpu_mem_budget_mb`, `gpu_peak_mb` (dtree_cuda's own allocations, excluding the context).
- A `GPU name=... cc=... mem_total_mb=...` line comes before SUMMARY.
- `predict_ms` covers GPU prediction including uploads.

**Correctness (`make test-cuda`).** Each check below runs in three modes: default; `--gpu-min-rows 1` (every non-leaf node on the GPU); and `--gpu-min-rows 1 --gpu-mem-mb min` (one node per batch).
- textbook tests, all edge cases, and the differential suite against the Python reference;
- byte-identical trees and test/train predictions against `./dtree` on all 42 `results/sanity.csv` configurations;
- the CPU build's `--levelwise` mode (same driver, CPU histograms), including under ASan/UBSan;
- compute-sanitizer memcheck, which cannot attach under WSL2, so it is reported as SKIP here.

**Choosing `--gpu-min-rows` (RTX 4070, gini, fully grown, median of 3; `results/gpu_minrows_<host>.csv`).**

| min rows | 32 | 128 | **512** | 2048 | 8192 | CPU |
|---|---|---|---|---|---|---|
| covertype (406k) train ms | 1981 | 1261 | **1163** | 1382 | 1678 | 2250 |
| covertype_200k (140k) | 817 | 535 | **476** | 521 | 608 | 714 |

Below 512, too many small nodes go to the GPU. Each covertype histogram is about 0.5 MB, because Elevation and the distance columns have thousands of bins, so the device-to-host copy and the CPU scan of mostly empty bins grow faster than the counting work they save. At min rows = 32, the copy is 377 ms and scoring 663 ms, against a kernel time of about 18 ms. Above 512, more of the tree stays on the slower CPU path. The fix for the low end would be compacting histograms on the GPU so only non-empty bins are copied back; that is not implemented.

## Usage

```
./dtree --train train.csv [--test test.csv] --metric gain|gainratio|gini
        [--max-depth N] [--min-samples-split N] [--label-col NAME|INDEX]
        [--categorical col1,col2] [--print-tree] [--show-root-scores]
        [--predictions out.csv]
./dtree --train data.csv --describe        # print inferred attribute types and exit
./dtree_cuda ... [--gpu-mem-mb N|min] [--gpu-min-rows N]   # GPU build, same output
./dtree ... --levelwise [--gpu-min-rows N] [--levelwise-batch N]   # GPU code path with CPU histograms (testing)
```

- `--label-col`: a column name, or a 0-based index if no column has that name. The default is the last column.
- `--categorical`: forces the named columns to be categorical.
- `--print-tree`: prints an indented tree with each branch condition and the class counts `[n=..: cls=count ...]` at every node. Leaves show `=> class`.
- `--show-root-scores`: prints a table, rounded to 3 decimals, of each attribute's best split and score at the root. It also prints `root_impurity`, `root_score` and `root_best` lines at 6-decimal precision, which the tests parse.
- `--predictions`: writes `row,actual,predicted` for the test set, or for the training set when no `--test` is given.
- The program always prints one line of the form:
  `SUMMARY metric= train_rows= attributes= nodes= leaves= depth= train_acc= test_acc= load_ms= train_ms= predict_ms= predict_test_ms= peak_rss_kb=`.
  - `load_ms`: parsing and encoding both CSV files.
  - `train_ms`: tree growth only.
  - `predict_ms`: predicting the training set plus the test set; `predict_test_ms` is the test set alone.
  - `test_acc` and `predict_test_ms` are `NA` when there is no test set.
  - `peak_rss_kb` is `VmHWM` from `/proc/self/status`. Do not use `getrusage(ru_maxrss)`: Linux carries it over from the parent process across `fork`+`exec`, so a run started from a large Python driver reports the driver's size.

## Design notes

**Data layout.** `Dataset` stores the data column-major in flat arrays, so split finding can later be ported to a GPU:
- `cont[c*n + r]` (double; NaN means missing)
- `cat[c*n + r]` (int32 category id)
- `labels[r]` (int32 class id)

Category and class ids are assigned in sorted name order, so the encoding does not depend on row order. The test set is encoded with the training schema, matching columns by header name. A category or class that does not appear in training is encoded as `-1`.

**Type inference.** A column is continuous if every non-missing value parses fully as a finite number. Otherwise it is categorical. `?` and the empty string count as missing for continuous columns. For categorical columns, `?` is an ordinary category.

**Split search.**
- *Continuous* attributes: candidate thresholds are the midpoints between adjacent sorted distinct values. The threshold that maximizes information gain (`gain`, `gainratio`) or Gini reduction (`gini`) is chosen. Under `gainratio`, as in C4.5, the ratio is computed only at that threshold and is used only to compare attributes. Continuous attributes can be reused further down a path.
- *Multiway* (gain, gainratio): creates one branch per value present at the node. A categorical attribute is used at most once per path. If SplitInfo is below 1e-12, the split is treated as invalid instead of dividing by it.
- *Subset* (gini): if the node has k ≤ 12 distinct values present, the search is exhaustive over all 2^(k-1)−1 two-way partitions. Otherwise it tries each value against the rest (one-vs-rest). A categorical attribute may be split again lower down on its remaining values, as in CART.
- *Missing continuous values* (a provisional policy) are sent to the larger branch, with ties going left. This applies both during evaluation and at prediction time.
- At a *subset* node, a categorical value that was not present at that node in training goes to the larger branch. At a *multiway* node, such a value falls back to the node's majority class.
- *Gain ratio average-gain constraint* (C4.5; Han, Kamber & Pei §8.2.2): an attribute is *eligible* only if its gain is ≥ the mean gain of the candidate attributes at the node. Candidates are the attributes that admit a valid split there. The winner is the eligible attribute with the highest gain ratio. If every gain is 0, the average is 0 and all are eligible, but every ratio is 0, so the node becomes a leaf under the no-improvement rule. `--show-root-scores` prints the average and an `eligible` column.
- *Subset enumeration order* (this matters for ties): values are sorted by id. The lowest value is always on the left, and mask m = 0 … 2^(k−1)−2 puts the (i+2)-th value on the left when bit i is set. One-vs-rest tries the values in ascending order.
- *Ties*: between attributes, the lowest attribute index wins. Between thresholds or subsets, the first one found wins. For leaf majority, the lowest class id wins. "Better" means `score > best + 1e-12`.

**Stopping rules.** A node becomes a leaf when any of these hold:
- the node is pure
- `depth >= --max-depth` (the root has depth 0; the default is unlimited)
- `n < --min-samples-split` (default 2)
- no attribute is left that can split the node
- the best score is ≤ 1e-12, i.e. the best split gives no improvement

**Tree storage.** Nodes are kept in one flat `std::vector<Node>`, and children are referenced by index. The tree is built with an explicit stack rather than recursion.

**Loading.** The CSV is streamed twice:
1. infer the column types and count the rows;
2. parse straight into the final column-major arrays, giving categories provisional ids, which are then remapped to sorted-name order.

No parsed copy of the file is kept, so peak memory is the encoded data plus one hash map of category strings per categorical column.

**Split search (`SplitFinder`).** Once per tree, each continuous attribute is mapped to dense value ranks (−1 means missing), using a hash table over value bits followed by a sort of the distinct values only. At a node, the rows are counted into per-rank class histograms. The distinct ranks present are visited in ascending order, either by sorting the few ranks touched or by scanning all bins, whichever is cheaper. This produces exactly the candidate sequence that sorting (value, label) pairs would: the same cumulative class counts at the same boundaries, in the same order. Scores and tie-breaking therefore cannot change, and `scripts/verify_baseline.py` checks this byte for byte against the `v0-baseline` tag. Rows live in one index array; children are stable in-place partitions of the parent's range, so nodes allocate no row vectors. A 0/1 column costs one counting pass per node.

## Validation: Han, Kamber & Pei, Table 8.1 (`data/examples/buys_computer.csv`)

There are 14 tuples: 9 `yes` and 5 `no`.

| Quantity | Program (6 dp) | Book | Hand calculation |
|---|---|---|---|
| Info(D) | 0.940286 | 0.940 | −(9/14)log₂(9/14) − (5/14)log₂(5/14) |
| Gain(age) | 0.246750 | 0.246 | 0.940286 − [5/14·0.970951·2 + 4/14·0] = 0.940286 − 0.693536 |
| Gain(income) | 0.029223 | 0.029 | 0.940286 − [4/14·1 + 6/14·0.918296 + 4/14·0.811278] |
| Gain(student) | 0.151836 | 0.151 | 0.940286 − [7/14·0.591673 + 7/14·0.985228] |
| Gain(credit_rating) | 0.048127 | 0.048 | 0.940286 − [8/14·0.811278 + 6/14·1] |
| SplitInfo(income) | 1.556657 | 1.557 | −2·(4/14)log₂(4/14) − (6/14)log₂(6/14) |
| GainRatio(income) | 0.018773 | 0.019 | 0.029223 / 1.556657 |
| Gini(D) | 0.459184 | 0.459 | 1 − (9/14)² − (5/14)² |
| Gini income {low,medium}\|{high} | 0.442857 | 0.443 | 10/14·(1−0.7²−0.3²) + 4/14·0.5 |
| Gini age {youth,senior}\|{middle_aged} | 0.357143 | 0.357 | 10/14·0.5 + 4/14·0 |
| Gini student | 0.367347 | 0.367 | 7/14·(12/49) + 7/14·(24/49) |
| Gini credit_rating | 0.428571 | 0.429 | 8/14·0.375 + 6/14·0.5 |

At 3 decimals, Gain(age) and Gain(student) print as **0.247 and 0.152**, while the book gives **0.246 and 0.151**. The book subtracts values that were already rounded: 0.940 − 0.694 = 0.246 and 0.940 − 0.789 = 0.151. The exact values are 0.24675 and 0.15184. Both differences are under the 0.001 tolerance, so the tests compare the 6-decimal values and pass.

All three metrics put `age` at the root. Figure 8.5 (p. 339) shows only this root split; the full tree is Figure 8.2 (p. 331). The gain and gain-ratio trees have Figure 8.2's structure (age at the root; youth → student, middle_aged → yes, senior → credit_rating). Figure 8.2 labels the senior leaves fair → no and excellent → yes, but Table 8.1 says the opposite: RIDs 4, 5 and 10 are senior/fair/yes and RIDs 6 and 14 are senior/excellent/no. Our tree learned senior/fair → yes and senior/excellent → no, which agrees with the table, so the figure's two leaves are swapped. The book's own Figure 8.5 (p. 339) lists the senior partition's tuples as fair → yes, yes, yes and excellent → no, no, which also agrees with Table 8.1 and with our tree. Figure 8.2's leaf labels therefore contradict the book's own Figure 8.5 as well as the table.

The book's Example 8.3 (p. 343) has a typo: it first gives the Gini index of the age split {youth, senior} | {middle_aged} as 0.375, then uses 0.459 − 0.357 = 0.102. The correct value is 0.357 (10/14·0.5 + 4/14·0), which is what dtree prints. Page numbers refer to Han, Kamber & Pei, *Data Mining: Concepts and Techniques*, 3rd ed., 2011.

## Validation: continuous toy example (`data/examples/threshold_toy.csv`)

There is one continuous attribute x. Sorted by x, the labels are:

```
x:     1  2  3   4  5   6   7   8
label: no no yes no yes yes yes yes      (3 no, 5 yes; the file rows are shuffled)
```

Info(D) = H(3/8) = 0.954434 and Gini(D) = 1 − (3/8)² − (5/8)² = 0.468750.

| t | left (no,yes) | right (no,yes) | Gain | SplitInfo | GainRatio | Gini_A |
|---|---|---|---|---|---|---|
| 1.5 | (1,0) | (2,5) | 0.199 | 0.544 | 0.366 | 0.357 |
| **2.5** | (2,0) | (1,5) | 0.467 | 0.811 | **0.576** | 0.208 |
| 3.5 | (2,1) | (1,4) | 0.159 | 0.954 | 0.166 | 0.367 |
| **4.5** | (3,1) | (0,4) | **0.549** | 1.000 | 0.549 | **0.1875** |
| 5.5 | (3,2) | (0,3) | 0.348 | 0.954 | 0.364 | 0.300 |
| 6.5 | (3,3) | (0,2) | 0.204 | 0.811 | 0.252 | 0.375 |
| 7.5 | (3,4) | (0,1) | 0.092 | 0.544 | 0.170 | 0.429 |

Expected root splits:
- **gain**: x ≤ 4.5, with Gain = 0.954434 − ½·H(1/4) = 0.954434 − 0.405639 = 0.548795
- **gini**: x ≤ 4.5, with Gini_A = ½·0.375 + ½·0 = 0.1875
- **gainratio**: x ≤ 4.5, chosen by gain as in C4.5. The ratio is computed there: GainRatio = 0.548795 / 1.000000 = 0.548795. If the threshold were chosen by maximizing the ratio itself (the behavior before this change), the root would be x ≤ 2.5 with ratio 0.575533. That unbalanced 2/6 split wins on ratio only because its SplitInfo is smaller. This is the bias C4.5 avoids.

## Validation: average-gain constraint (`data/examples/avg_gain_toy.csv`)

There are 8 rows (4 yes, 4 no), so Info(D) = 1.
- `code` has a distinct value in every row. Gain = 1, SplitInfo = log₂8 = 3, GainRatio = 0.333333.
- `flag` = b1 on two `yes` rows and b2 on the other six (2 yes, 4 no). Gain = 1 − (6/8)·H(1/3) = 1 − 0.688722 = 0.311278. SplitInfo = H(1/4) = 0.811278, so GainRatio = 0.383689.

The average gain is (1 + 0.311278)/2 = 0.655639, so `flag` is ineligible. The root is `code` even though `flag` has the higher ratio. Without the constraint, `flag` would win.

## Test suite

`make test` runs each suite below against `./dtree` and `./dtree_debug`, with ASan leak checking on and UBSan set to abort on error.

| Suite | What it checks |
|---|---|
| `tests/test_textbook.sh` | Hand-checked numbers for the three examples above (tolerance 0.001), and tree shape. Also: an unseen value falls back to the majority, `--max-depth`, `--min-samples-split`. |
| `tests/run_edge_cases.sh` | Each case in `tests/edge_cases/*/` is run under all three metrics, and the output is diffed against `expected.txt`. The cases: single row, all rows one class, identical attributes with mixed classes, one attribute, a constant attribute, header only (clean error), a test category unseen in training, a continuous column with all values equal, all-zero gain (XOR). `--update` regenerates the expected files; review the diff before committing. |
| `tests/differential.py` | Random datasets (5–60 rows, 1–6 attributes, 2–4 classes). They include categorical (2–5 values, occasionally more than 12) and continuous attributes, ties, `?`, constant columns, duplicate and conflicting rows, unseen test categories, and random `--max-depth`/`--min-samples-split`. `./dtree` must match `tests/reference_tree.py` exactly on the tree, the root scores and the held-out predictions. Failures are saved to `tests/failures/`. Options: `--trials`, `--seed`, `--only`. |
| `tests/reference_tree.py` | An independent pure-Python implementation of the same rules, standard library only. It can also be run as a CLI. |
| `tests/mutation_test.sh` | Not part of `make test`. Builds six copies of dtree, each with one injected bug (majority ties, missing-value routing, no average-gain rule, subset limit 3, unseen-value fallback, gain-ratio threshold by ratio), and runs `differential.py` against each. Every mutant must fail some comparisons; the counts go to `report/evidence/mutation_results.txt`. |
| `tests/compare_sklearn.py` | iris, wine, breast_cancer and three `make_classification` sets, with a stratified 70/30 split (seed 42). Compares against `DecisionTreeClassifier` (`gini`↔`gini`, `gain`↔`entropy`). Flags test-accuracy differences over 3 points and checks them against sklearn's own variation across `random_state` 0–9. |
