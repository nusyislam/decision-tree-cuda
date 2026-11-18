# Decision Tree Induction: Project 2 Report

Nusy Islam  
ESE 327, Prof. Alex Doboli  
Stony Brook University  
November 19, 2026

Every table and numeric claim is followed by an HTML comment naming the file it comes from. `report/evidence/` holds outputs of the committed binaries and scripts that the report quotes. `report/make_evidence.sh` regenerates them.

## 1. Introduction

The task is to implement decision tree induction for classification. It must support the three attribute selection measures discussed in class (information gain, gain ratio, Gini index) and be compared with three other classifiers on standard benchmarks.

What was built:

- **`dtree`.** A from-scratch C++17 implementation with no machine-learning libraries in the C++ code. It reads a CSV file, infers attribute types, grows a tree with any of the three measures, and prints the tree, the root-level scores of every attribute, and a machine-readable summary line with timings and memory use.
- **A test suite.** It checks the implementation against textbook values, hand-computed examples, nine edge cases, an independently written Python reference on 500 random datasets (1,500 comparisons), and scikit-learn. <!-- source: tests/edge_cases/ (9 cases); report/evidence/differential_seed1.txt -->
- **A benchmark pipeline.** It covers five UCI datasets (Mushroom, Chess KR-vs-KP, Connect-4, Adult, Covertype) plus two Covertype subsamples: 5-fold cross-validation, a depth sweep, a scaling study, and a comparison with naive Bayes, k-nearest neighbors and random forests from scikit-learn. <!-- source: results/dataset_stats.csv; results/bench_cv_summary.csv; results/compare_summary.csv -->
- **`dtree_cuda`, for extra credit.** A GPU build that computes the split-finding histograms on the GPU and produces byte-identical trees and predictions. It was tested and benchmarked on two machines: a desktop with an RTX 4070, and a Jetson Orin Nano. Training fully grown trees on full Covertype is 1.84–2.08× faster on the desktop and 2.32–2.51× faster on the Jetson. <!-- source: results/gpu_BLACK-OUT.csv; results/gpu_jetson-cad06.csv; results/test_cuda_jetson-cad06.log; report/evidence/test_cuda_summary.txt -->

## 2. Algorithm

### 2.1 Top-down induction

The tree is grown top down. A node holds a set of training rows. If a stopping rule applies (Section 2.6), the node becomes a leaf that predicts its majority class. Otherwise every candidate attribute is evaluated, the best split by the selected measure is applied, and the procedure recurses on each child.

```
grow(node):
    if stop(node): make leaf (majority class); return
    for each candidate attribute A: best split of A and its score
    choose the winning attribute (Section 2.3 for gain ratio, Section 2.8 for ties)
    if the winning score shows no improvement: make leaf; return
    partition the rows into children; grow(child) for each child
```

### 2.2 Information gain (ID3)

For a node with rows D and class proportions p_i:

- Info(D) = −Σ p_i log₂ p_i
- Info_A(D) = Σ_j |D_j|/|D| · Info(D_j) over the branches D_j of a split on A
- Gain(A) = Info(D) − Info_A(D)

Categorical attributes get a multiway split with one branch per value present at the node. A categorical attribute used in a multiway split is not used again on the same path. <!-- source: README.md "Design notes"; src/tree.cpp score_multiway -->

### 2.3 Gain ratio (C4.5) and the average-gain rule

- SplitInfo_A(D) = −Σ_j |D_j|/|D| log₂(|D_j|/|D|)
- GainRatio(A) = Gain(A) / SplitInfo_A(D)

A split with SplitInfo below 10⁻¹² is treated as invalid rather than divided by. Following C4.5 and Han, Kamber & Pei Section 8.2.2 (p. 341), an attribute is eligible only if its gain is at least the mean gain of the attributes that have a valid split at the node. The eligible attribute with the highest gain ratio wins. If every gain is zero, all attributes are eligible but every ratio is zero, so the no-improvement rule makes the node a leaf. For continuous attributes the threshold is chosen by information gain, and the ratio is computed only at that threshold. <!-- source: README.md "Design notes"; git log b742ff6; rule location in the textbook verified against the textbook by the author (Han, Kamber & Pei, Data Mining: Concepts and Techniques, 3rd ed., 2011, p. 341) -->

### 2.4 Gini index (CART)

- Gini(D) = 1 − Σ p_i²
- Gini_A(D) = Σ_j |D_j|/|D| · Gini(D_j)
- The score maximized is the reduction ΔGini = Gini(D) − Gini_A(D)

All Gini splits are binary. For a categorical attribute with k values present at the node:
- If k ≤ 12, every two-way partition of the values is tried: 2^(k−1) − 1 of them.
- Otherwise each value is tried on its own against the rest.
- A categorical attribute may be split again lower in the tree on its remaining values.
- The partitions are enumerated in a fixed order: the lowest value id is always on the left, and a bit mask over the other values counts up from 0.

<!-- source: README.md "Design notes"; src/tree.cpp score_subset -->

### 2.5 Continuous attributes

A column is continuous if every non-missing value parses as a finite number; otherwise it is categorical. For a continuous attribute the split is binary, A ≤ t. Candidate thresholds are the midpoints between adjacent distinct values present at the node. The threshold maximizing information gain (gain, gain ratio) or ΔGini (Gini) is chosen. Continuous attributes can be reused further down a path. <!-- source: README.md "Design notes" -->

### 2.6 Stopping rules

A node becomes a leaf when any of these hold:
- it is pure;
- its depth has reached `--max-depth` (the root has depth 0);
- it has fewer rows than `--min-samples-split` (default 2);
- no attribute admits a valid split;
- the best score is at most 10⁻¹², i.e. the best split gives no improvement.

<!-- source: README.md "Stopping rules" -->

### 2.7 Missing and unseen values

- **Missing categorical values.** `?` is treated as an ordinary category.
- **Missing continuous values** (`?` or empty) go to the larger branch of a threshold split, with ties going left, both while scoring candidates and at prediction time.
- **Unseen value at a Gini subset node.** A value not present at the node during training goes to the larger branch.
- **Unseen value at a multiway node.** The node's majority class is predicted.

<!-- source: README.md "Design notes" -->

### 2.8 Tie-breaking

"Better" means strictly greater by more than 10⁻¹². When scores tie:
- between attributes, the lowest column index wins;
- between thresholds or subsets, the first one in enumeration order wins;
- for leaf labels, the lowest class id wins (class ids follow sorted label order).

These rules make the output deterministic. They are also what lets two independent implementations be compared tree for tree (Section 4.5). <!-- source: README.md "Design notes" -->

## 3. Implementation

### 3.1 Data layout and loading

The data is stored column-major in flat arrays:
- continuous attributes as `double`, with NaN for missing;
- categorical attributes as `int32` category ids;
- class labels as `int32`.

Category and class ids follow sorted name order, so the encoding does not depend on row order. A test set is encoded with the training schema; categories or classes not seen in training get the code −1. <!-- source: README.md "Data layout"; src/dataset.h -->

The loader streams the CSV twice. The first pass infers types and counts rows; the second parses directly into the final arrays. It never keeps a parsed string copy of the file. <!-- source: README.md "Loading"; src/dataset.cpp -->

### 3.2 Command-line interface

```
./dtree --train train.csv [--test test.csv] --metric gain|gainratio|gini
        [--max-depth N] [--min-samples-split N] [--label-col NAME|INDEX]
        [--categorical col1,col2] [--print-tree] [--show-root-scores] [--predictions out.csv]
./dtree --train data.csv --describe
```

Every run prints one `SUMMARY` line with:
- tree statistics: nodes, leaves, depth;
- training and test accuracy;
- `load_ms`, `train_ms`, `predict_ms`, `predict_test_ms`;
- `peak_rss_kb`.

<!-- source: README.md "Usage" -->

### 3.3 Complexity

Let n be the rows at a node, A the number of attributes, k the number of classes, D_a the number of distinct values of attribute a over the whole training set, and m_a the number of distinct values present at the node.

- **Rank precomputation**, once per tree: each continuous value is replaced by its rank among the attribute's distinct values. This is O(N + D_a log D_a) per attribute using a hash table over the value bits, for N training rows.
- **Continuous attribute at a node:** O(n) to count rows into per-rank class histograms, plus O(min(m_a log m_a, D_a)) to visit the present ranks in ascending order, plus O(m_a · k) to score the candidates.
- **Categorical attribute:** O(n + V·k) for V values. Gini subset search adds O(2^(V−1) · V · k) when V ≤ 12.
- **One level of the tree:** the nodes' row sets are disjoint, so the counting work is O(N · A) per level. A tree of depth h costs O(N · A · h) plus scoring.
- **Prediction:** O(h) per row.

<!-- source: src/tree.cpp SplitFinder; README.md "Split search" -->

### 3.4 Performance pass

The first version sorted (value, label) pairs for every continuous attribute at every node. Phase timers on full Covertype showed 82% of training time in sorting and gathering those pairs: 449 million sorted elements to evaluate 11.4 million candidate thresholds. gprof could not attribute the time reliably in the optimized build. <!-- source: git log 3979351 -->

The optimized version:
- replaces values by dense ranks once per tree;
- builds per-node class histograms over the ranks;
- visits the present ranks in ascending order, either by sorting the touched ranks or by scanning all bins, whichever is cheaper;
- partitions rows in place in a single index array;
- uses the streaming loader of Section 3.1.

The candidate thresholds, their cumulative class counts and their order are the same as with sorting, so scores and tie-breaking cannot change. The commit before this pass is tagged `v0-baseline` (c402411). For all 42 dataset, measure and depth configurations of the first sanity run, the optimized binary's printed tree, root scores, and test and training predictions are byte-identical to the baseline's. <!-- source: results/baseline_identity.csv; scripts/verify_baseline.py; `git rev-parse v0-baseline` -->

| dataset | train ms gain (v0 → new) | gain ratio | Gini | peak RSS MB (v0 → new, Gini) |
|---|---|---|---|---|
| mushroom | 0.27 → 0.24 | 0.24 → 0.24 | 0.99 → 1.03 | 16.2 → 4.8 |
| chess | 0.57 → 0.54 | 0.60 → 0.56 | 0.74 → 0.69 | 13.3 → 4.6 |
| connect4 | 61.3 → 56.0 | 61.9 → 57.5 | 96.8 → 90.1 | 199.7 → 23.9 |
| adult | 50.4 → 27.3 | 83.5 → 37.7 | 120.2 → 61.3 | 42.0 → 14.1 |
| covertype_50k | 522 → 148 | 961 → 204 | 590 → 147 | 157.5 → 36.7 |
| covertype_200k | 2363 → 650 | 4358 → 859 | 2785 → 681 | 619.3 → 125.5 |
| covertype | 7698 → 2102 | 13487 → 2572 | 8913 → 2224 | 1792.5 → 348.8 |

Fully grown trees, 70/30 split, median of 3 runs. Peak RSS was measured externally for both binaries (Section 5.6). <!-- source: results/perf_before_after.csv (max_depth=none; MB = kB/1024); run count: scripts/verify_baseline.py (--runs, default 3) -->

![Training speedup and memory reduction of the performance pass](../results/figures/before_after.png)
<!-- source: results/figures/before_after.png, from results/perf_before_after.csv -->

- **Speed:** full Covertype trains 3.66×, 5.24× and 4.01× faster for gain, gain ratio and Gini. Adult trains 1.85–2.21× faster. The small categorical datasets are unchanged, since their training takes about a millisecond. <!-- source: results/perf_before_after.csv -->
- **Memory:** loading the Covertype training file alone peaks at 177 MB, against 173 MB of encoded data. <!-- source: git log 3979351 -->

**Row order affects speed, not results.** The per-node passes read each column at the node's row ids. In UCI's original Covertype file, rows that end up in the same node tend to sit close together in memory. A shuffled copy grows the identical tree in 3.29 s instead of 2.03 s, and the 400k subsample put back into file order trains in 1.42 s instead of 2.16 s. The scaling study therefore uses shuffled rows at every size. <!-- source: README.md "Row order affects speed, not results" -->

## 4. Validation

### 4.1 AllElectronics example (Han, Kamber & Pei, 3rd ed., Table 8.1, pp. 338–339)

The 14-tuple `buys_computer` table (9 yes, 5 no) is stored in `data/examples/buys_computer.csv`. Root-level scores printed by `dtree --show-root-scores` (3 decimals):

**Information gain** (Info(D) = 0.940)

| attribute | split | Info_A(D) | Gain |
|---|---|---|---|
| age | multiway {middle_aged, senior, youth} | 0.694 | 0.247 |
| income | multiway {high, low, medium} | 0.911 | 0.029 |
| student | multiway {no, yes} | 0.788 | 0.152 |
| credit_rating | multiway {excellent, fair} | 0.892 | 0.048 |

<!-- source: report/evidence/buys_computer_gain.txt -->

**Gain ratio** (average gain over candidate attributes = 0.119)

| attribute | Gain | SplitInfo | GainRatio | eligible |
|---|---|---|---|---|
| age | 0.247 | 1.577 | 0.156 | yes |
| income | 0.029 | 1.557 | 0.019 | no |
| student | 0.152 | 1.000 | 0.152 | yes |
| credit_rating | 0.048 | 0.985 | 0.049 | no |

<!-- source: report/evidence/buys_computer_gainratio.txt -->

**Gini index** (Gini(D) = 0.459)

| attribute | best binary split | Gini_A(D) | ΔGini |
|---|---|---|---|
| age | {middle_aged} \| {senior, youth} | 0.357 | 0.102 |
| income | {high} \| {low, medium} | 0.443 | 0.016 |
| student | {no} \| {yes} | 0.367 | 0.092 |
| credit_rating | {excellent} \| {fair} | 0.429 | 0.031 |

<!-- source: report/evidence/buys_computer_gini.txt -->

All three measures choose `age` at the root. <!-- source: report/evidence/buys_computer_*.txt -->

Comparison with the book: the dtree values are given to 6 decimals with hand calculations. Every "book" value below was verified against the textbook by the author, at the page given.

| quantity | dtree (6 dp) | book | book page | hand calculation |
|---|---|---|---|---|
| Info(D) | 0.940286 | 0.940 | 338–339 (Ex. 8.1) | −(9/14)log₂(9/14) − (5/14)log₂(5/14) |
| Gain(age) | 0.246750 | 0.246 | 338–339 (Ex. 8.1) | 0.940286 − 0.693536 |
| Gain(income) | 0.029223 | 0.029 | 338–339 (Ex. 8.1) | 0.940286 − 0.911063 |
| Gain(student) | 0.151836 | 0.151 | 338–339 (Ex. 8.1) | 0.940286 − (7/14·0.591673 + 7/14·0.985228) |
| Gain(credit_rating) | 0.048127 | 0.048 | 338–339 (Ex. 8.1) | 0.940286 − 0.892159 |
| SplitInfo(income) | 1.556657 | 1.557 | 341 (Ex. 8.2) | −2·(4/14)log₂(4/14) − (6/14)log₂(6/14) |
| GainRatio(income) | 0.018773 | 0.019 | 341 (Ex. 8.2) | 0.029223 / 1.556657 |
| Gini income {low,medium}\|{high} | 0.442857 | 0.443 | 343 (Ex. 8.3) | 10/14·(1 − 0.7² − 0.3²) + 4/14·0.5 |
| Gini age {youth,senior}\|{middle_aged} | 0.357143 | 0.357 (see below) | 343 (Ex. 8.3) | 10/14·0.5 + 4/14·0 |

<!-- source: dtree values: report/evidence/buys_computer_gain.txt, buys_computer_gainratio.txt, buys_computer_gini.txt (root_score lines); book values and pages: verified against the textbook by the author (Han, Kamber & Pei, Data Mining: Concepts and Techniques, 3rd ed., 2011, pp. 338–343) -->

All the book values match dtree when rounded to 3 decimals, with the two exceptions explained next. <!-- source: as above -->

At 3 decimals, our Gain(age) and Gain(student) print as 0.247 and 0.152, where the book has 0.246 and 0.151. The difference comes from the book subtracting rounded intermediate values (0.940 − 0.694 = 0.246 and 0.940 − 0.789 = 0.151); the exact values are 0.24675 and 0.15184. <!-- source: report/evidence/buys_computer_gain.txt; book values verified against the textbook by the author (Han, Kamber & Pei, Data Mining: Concepts and Techniques, 3rd ed., 2011, pp. 338–339) -->

The book has a typo in Example 8.3 (p. 343). It first states that the best split on age, {youth, senior} against {middle_aged}, has Gini index 0.375. Two sentences later it computes the reduction as 0.459 − 0.357 = 0.102, using 0.357. The correct value is 0.357. By hand:
- {youth, senior} holds 10 tuples, 5 yes and 5 no, so its Gini index is 1 − 0.5² − 0.5² = 0.5;
- {middle_aged} holds 4 tuples, all yes, so its Gini index is 0;
- Gini_age(D) = 10/14 · 0.5 + 4/14 · 0 = 0.357143, and ΔGini = 0.459184 − 0.357143 = 0.102041.

dtree prints 0.357 and 0.102 for this split (Gini table above). <!-- source: report/evidence/buys_computer_gini.txt; data/examples/buys_computer.csv; the book's printed 0.375 and 0.459 − 0.357 verified against the textbook by the author (Han, Kamber & Pei, Data Mining: Concepts and Techniques, 3rd ed., 2011, p. 343) -->

Printed trees (`dtree --print-tree`). Each node shows its row count and class counts; leaves show `=> class`.

Information gain and gain ratio produce the same tree (8 nodes, 5 leaves, depth 2):

```
root [n=14: no=5 yes=9]
|-- age = middle_aged [n=4: no=0 yes=4] => yes
|-- age = senior [n=5: no=2 yes=3]
|   |-- credit_rating = excellent [n=2: no=2 yes=0] => no
|   `-- credit_rating = fair [n=3: no=0 yes=3] => yes
`-- age = youth [n=5: no=3 yes=2]
    |-- student = no [n=3: no=3 yes=0] => no
    `-- student = yes [n=2: no=0 yes=2] => yes
```
<!-- source: report/evidence/buys_computer_gain.txt, report/evidence/buys_computer_gainratio.txt -->

Figure 8.5 (p. 339) shows only the root split on age, with the tuples of each partition; the full tree is Figure 8.2 (p. 331). Our gain and gain-ratio tree has the same structure as Figure 8.2: age at the root, youth → student, middle_aged → yes, senior → credit_rating. The one difference is the senior leaves. Figure 8.2 labels them fair → no and excellent → yes, but Table 8.1 says the opposite: RIDs 4, 5 and 10 are senior, fair and yes, and RIDs 6 and 14 are senior, excellent and no. Our tree learned senior/fair → yes (3 rows) and senior/excellent → no (2 rows), which agrees with the data. The figure's two leaves are swapped relative to the table. The book's own Figure 8.5 agrees with the table: it lists the senior partition's tuples as fair → yes, yes, yes and excellent → no, no. So Figure 8.2's leaf labels contradict both the table and Figure 8.5, and the book is inconsistent with itself, not only with the table. <!-- source: report/evidence/buys_computer_gain.txt; data/examples/buys_computer.csv (RIDs = row numbers 1–14); figures and table verified against the textbook by the author (Han, Kamber & Pei, Data Mining: Concepts and Techniques, 3rd ed., 2011, Figure 8.2 p. 331, Table 8.1 pp. 338–339, Figure 8.5 p. 339) -->

The Gini tree (13 nodes, 7 leaves, depth 4) uses binary splits and splits on `age` again lower down:

```
root [n=14: no=5 yes=9]
|-- age in {middle_aged} [n=4: no=0 yes=4] => yes
`-- age in {senior,youth} [n=10: no=5 yes=5]
    |-- student in {no} [n=5: no=4 yes=1]
    |   |-- age in {senior} [n=2: no=1 yes=1]
    |   |   |-- credit_rating in {excellent} [n=1: no=1 yes=0] => no
    |   |   `-- credit_rating in {fair} [n=1: no=0 yes=1] => yes
    |   `-- age in {youth} [n=3: no=3 yes=0] => no
    `-- student in {yes} [n=5: no=1 yes=4]
        |-- credit_rating in {excellent} [n=2: no=1 yes=1]
        |   |-- age in {senior} [n=1: no=1 yes=0] => no
        |   `-- age in {youth} [n=1: no=0 yes=1] => yes
        `-- credit_rating in {fair} [n=3: no=0 yes=3] => yes
```
<!-- source: report/evidence/buys_computer_gini.txt -->

### 4.2 Continuous toy example

`data/examples/threshold_toy.csv` has one continuous attribute x = 1, …, 8 with labels no, no, yes, no, yes, yes, yes, yes in x order. Every candidate threshold was computed by hand:

| t | Gain | SplitInfo | GainRatio | Gini_A |
|---|---|---|---|---|
| 1.5 | 0.199 | 0.544 | 0.366 | 0.357 |
| 2.5 | 0.467 | 0.811 | 0.576 | 0.208 |
| 3.5 | 0.159 | 0.954 | 0.166 | 0.367 |
| **4.5** | **0.549** | 1.000 | 0.549 | **0.1875** |
| 5.5 | 0.348 | 0.954 | 0.364 | 0.300 |
| 6.5 | 0.204 | 0.811 | 0.252 | 0.375 |
| 7.5 | 0.092 | 0.544 | 0.170 | 0.429 |

<!-- source: README.md "Validation: continuous toy example" -->

- **Gain and Gini** both choose x ≤ 4.5: Gain 0.549, Gini_A 0.1875. <!-- source: report/evidence/threshold_toy_gain.txt, threshold_toy_gini.txt -->
- **Gain ratio** also uses x ≤ 4.5, with ratio 0.549, because the threshold is chosen by gain. If the ratio itself were maximized, the unbalanced split at 2.5 would win on its smaller SplitInfo (ratio 0.576). That is the bias C4.5's rule avoids. <!-- source: report/evidence/threshold_toy_gainratio.txt; README.md -->

### 4.3 Average-gain toy example

`data/examples/avg_gain_toy.csv` has 8 rows and two attributes:
- `code` has a different value in every row: gain 1.000, SplitInfo 3.000, ratio 0.333.
- `flag` isolates two `yes` rows: gain 0.311, SplitInfo 0.811, ratio 0.384.

The average gain is 0.656, so `flag` is not eligible, and the root is `code` even though `flag` has the higher ratio. <!-- source: report/evidence/avg_gain_toy_gainratio.txt -->

### 4.4 Edge cases

Nine hand-checked cases each run under all three measures and are compared with golden outputs:
- a single row;
- all rows of one class;
- identical attributes with mixed classes;
- a single attribute;
- a constant attribute;
- a header-only file, which must give a clean error;
- a test category unseen in training;
- a continuous column with all values equal;
- an XOR dataset where every gain is zero.

<!-- source: tests/edge_cases/ (one directory per case, each with expected.txt); tests/run_edge_cases.sh -->

### 4.5 Differential testing against an independent reference

`tests/reference_tree.py` is a pure-Python implementation of the same rules, written from the specification rather than translated from the C++. `tests/differential.py` generates random datasets with:
- 5–60 rows, 1–6 attributes and 2–4 classes;
- a mix of categorical and continuous attributes, with ties, `?` values, constant columns, and duplicate and conflicting rows;
- unseen categories in the held-out set, and random depth and split limits.

It then requires identical trees, root scores and held-out predictions. <!-- source: README.md "Test suite"; tests/differential.py -->

A run with 500 trials (1,500 comparisons) found 0 differences. Coverage per run:
- 888 trees with threshold splits, 658 with multiway splits and 329 with subset splits;
- 717 trees of depth ≥ 3;
- 416 datasets with `?`, 358 with unseen test categories, and 11 with a categorical attribute of more than 12 values (one-vs-rest).

<!-- source: report/evidence/differential_seed1.txt -->

**Injected bugs.** A test that never fails proves little, so `tests/mutation_test.sh` builds six deliberately wrong copies of dtree. Each changes one line of `src/`, and the script runs the same differential test (500 trials, seed 1) against each copy. These are the six mutants used during development, re-applied to the current source.

| mutant | change | failing comparisons |
|---|---|---|
| majority ties | a majority-class tie goes to the highest class id instead of the lowest | 577 / 1,500 |
| missing-value routing | rows with `?` always go left instead of to the larger branch | 662 / 1,500 |
| no average-gain rule | gain ratio without C4.5's eligibility rule | 383 / 1,500 |
| subset limit 3 | Gini's exhaustive subset search stops at 3 values instead of 12 | 284 / 1,500 |
| unseen-value fallback | an unseen (or missing) value at a multiway node goes to the first branch instead of the node majority | 244 / 1,500 |
| gain-ratio threshold | continuous thresholds chosen by maximum ratio instead of maximum gain | 235 / 1,500 |

<!-- source: report/evidence/mutation_results.txt (exact source lines changed are listed there); tests/mutation_test.sh -->

The differential test catches every mutant, each in at least 235 comparisons. <!-- source: report/evidence/mutation_results.txt -->

### 4.6 Agreement with scikit-learn on small continuous datasets

`tests/compare_sklearn.py` compares `dtree` with `DecisionTreeClassifier` on iris, wine, breast_cancer and three `make_classification` datasets: same 70/30 split, fully grown, with Gini matched to `gini` and gain matched to `entropy`.

| dataset | measure | root dtree | root sklearn | nodes d/s | test % d/s |
|---|---|---|---|---|---|
| iris | Gini | f2 ≤ 2.45 | f3 ≤ 0.7 | 15/15 | 91.1/97.8 |
| iris | gain | f2 ≤ 2.45 | f3 ≤ 0.7 | 15/15 | 91.1/88.9 |
| wine | Gini | f9 ≤ 3.82 | f9 ≤ 3.82 | 15/15 | 98.1/96.3 |
| wine | gain | f6 ≤ 1.575 | f6 ≤ 1.575 | 11/11 | 90.7/92.6 |
| breast_cancer | Gini | f20 ≤ 16.8 | f20 ≤ 16.8 | 31/31 | 93.0/91.8 |
| breast_cancer | gain | f20 ≤ 16.8 | f20 ≤ 16.8 | 29/29 | 95.3/94.7 |

<!-- source: report/evidence/compare_sklearn_small.txt -->

- **Fully grown trees** from both implementations reach 100% training accuracy on all twelve runs. <!-- source: report/evidence/compare_sklearn_small.txt -->
- **iris with Gini** differs by 6.7 points in test accuracy, with different root features. scikit-learn alone ranges from 91.1% to 97.8% over `random_state` 0–9, so dtree's 91.1% is inside that range, consistent with a tie between equally good root splits being broken differently. scikit-learn visits features in a random order; dtree takes the lowest column index. <!-- source: report/evidence/compare_sklearn_small.txt; tests/compare_sklearn.py docstring -->

### 4.7 Agreement with scikit-learn on the UCI data

On the 70/30 splits of the benchmark datasets, scikit-learn received one-hot encoded categoricals. dtree is never more than 3 points worse in test accuracy; the largest shortfall is 1.34 points (Connect-4, gain against entropy), and the largest gap in dtree's favor is 2.02 points (Connect-4, gain ratio). On Covertype, where all attributes are numeric and both use binary threshold splits, the node counts nearly match: 44,207 against 44,171 for Gini, and 38,891 against 38,885 for gain against entropy. <!-- source: results/sklearn_crosscheck.csv -->

### 4.8 Sanitizers

`make test` runs every suite against both `./dtree` and `./dtree_debug`. The debug build uses AddressSanitizer and UndefinedBehaviorSanitizer, and any report aborts the run. <!-- source: Makefile; README.md "Test suite" -->

`make test` passes for both binaries:
- textbook checks 39 of 39;
- edge cases 9 of 9;
- differential test 0 failures in 1,500 comparisons;
- the scikit-learn comparison runs to completion.

<!-- source: report/evidence/make_test_summary.txt -->

## 5. Benchmarks

### 5.1 Datasets

| dataset | rows | attributes (cat/cont) | classes | majority baseline | rows with `?` | max categorical values | size MB (10⁶ bytes) |
|---|---|---|---|---|---|---|---|
| mushroom | 8,124 | 22 (22/0) | 2 | 51.80% | 2,480 | 12 | 0.37 |
| chess (kr-vs-kp) | 3,196 | 36 (36/0) | 2 | 52.22% | 0 | 3 | 0.25 |
| connect4 | 67,557 | 42 (42/0) | 3 | 65.83% | 0 | 3 | 5.97 |
| adult | 48,842 | 14 (8/6) | 2 | 76.07% | 3,620 | 42 | 5.28 |
| covertype | 581,012 | 54 (0/54) | 7 | 48.76% | 0 | 0 | 75.17 |
| covertype_50k | 50,000 | 54 (0/54) | 7 | 48.76% | 0 | 0 | 6.47 |
| covertype_200k | 200,000 | 54 (0/54) | 7 | 48.76% | 0 | 0 | 25.88 |

<!-- source: results/dataset_stats.csv -->

- **Attribute types** are as inferred by `dtree --describe`. Covertype's 44 binary indicator columns are numeric 0/1 and therefore continuous. <!-- source: results/dataset_stats.csv; README.md "Benchmark data" -->
- **Splits:** Adult uses UCI's provided train/test split for the 70/30 experiments. All cross-validation uses stratified 5-fold indices (seed 42). <!-- source: README.md "Benchmark data" -->
- **Machine:** an Intel Core i7-14700K under WSL2 Ubuntu 26.04, compiled with g++ 15.2 `-O2`. All runs are serial and single-threaded, and timings are the median of 3 runs. <!-- source: results/machine.txt; scripts/run_bench.py docstring -->

### 5.2 Cross-validation accuracy per measure

| dataset | gain acc % | gain ratio acc % | Gini acc % | macro-F1 (gain / ratio / Gini) |
|---|---|---|---|---|
| mushroom | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 1.000 / 1.000 / 1.000 |
| chess | 99.53 ± 0.49 | 99.50 ± 0.47 | 99.56 ± 0.36 | 0.995 / 0.995 / 0.996 |
| connect4 | 75.04 ± 0.39 | **78.16 ± 0.96** | 76.55 ± 0.32 | 0.600 / 0.639 / 0.615 |
| adult | 81.11 ± 0.28 | 81.58 ± 0.31 | 81.68 ± 0.48 | 0.741 / 0.748 / 0.750 |
| covertype_50k | 81.76 ± 0.32 | 82.60 ± 0.50 | 81.78 ± 0.48 | 0.742 / 0.751 / 0.735 |
| covertype_200k | 90.16 ± 0.22 | 90.36 ± 0.17 | 89.80 ± 0.22 | 0.850 / 0.848 / 0.844 |
| covertype | 94.30 ± 0.06 | 94.36 ± 0.09 | 93.80 ± 0.08 | 0.908 / 0.908 / 0.901 |

Mean ± standard deviation over 5 folds, fully grown trees. <!-- source: results/bench_cv_summary.csv -->

![5-fold CV accuracy by measure](../results/figures/cv_accuracy.png)
<!-- source: results/figures/cv_accuracy.png, from results/bench_cv_summary.csv and results/dataset_stats.csv -->

- **Gain ratio** has the highest mean accuracy on Connect-4 and on all three Covertype sizes. <!-- source: results/bench_cv_summary.csv -->
- **The largest gap** is Connect-4, where gain ratio beats information gain by 3.1 points (78.16 against 75.04). <!-- source: results/bench_cv_summary.csv -->
- **Elsewhere** the three measures are within about one point of each other. <!-- source: results/bench_cv_summary.csv -->

### 5.3 Tree size

| dataset | nodes gain | gain ratio | Gini | depth gain / ratio / Gini |
|---|---|---|---|---|
| mushroom | 29 | 25 | 19 | 4.0 / 5.0 / 7.8 |
| chess | 89 | 89 | 98 | 14.0 / 14.8 / 14.0 |
| connect4 | 27,933 | 25,368 | 24,768 | 19.2 / 24.2 / 36.2 |
| adult | 13,267 | 12,544 | 10,997 | 45.6 / 63.6 / 49.6 |
| covertype_50k | 9,239 | 9,556 | 10,013 | 36.0 / 63.6 / 35.0 |
| covertype_200k | 23,015 | 23,900 | 25,579 | 36.8 / 63.6 / 39.8 |
| covertype | 42,773 | 43,954 | 48,779 | 41.2 / 66.2 / 43.4 |

Means over 5 folds, fully grown. <!-- source: results/bench_cv_summary.csv -->

![Tree size](../results/figures/tree_size.png)
<!-- source: results/figures/tree_size.png, from results/bench_cv_summary.csv -->

Multiway splits on categorical data give shallow, wide trees: Connect-4 has depth 19.2 with gain against 36.2 with binary Gini splits. On Covertype, gain ratio grows the deepest trees, 63.6–66.2 levels. <!-- source: results/bench_cv_summary.csv -->

A readable example: the top three levels of the Mushroom Gini tree (UCI one-letter codes):

```
root [n=5686: e=2945 p=2741]
|-- odor in {a,l,n} [n=3033: e=2945 p=88]
|   |-- spore-print-color in {b,h,k,n,o,u,w,y} [n=2978: e=2945 p=33]
|   |   |-- stalk-color-below-ring in {e,g,n,o,p,w} [n=2961: e=2945 p=16] ...
|   |   `-- stalk-color-below-ring in {y} [n=17: e=0 p=17] => p
|   `-- spore-print-color in {r} [n=55: e=0 p=55] => p
`-- odor in {c,f,m,p,s,y} [n=2653: e=0 p=2653] => p
```
<!-- source: report/evidence/mushroom_top3_gini.txt (training split of the 70/30 Mushroom split) -->

Codes, from the UCI description file:
- **class:** e = edible, p = poisonous;
- **odor:** a = almond, c = creosote, f = foul, l = anise, m = musty, n = none, p = pungent, s = spicy, y = fishy;
- **spore-print-color:** b = buff, h = chocolate, k = black, n = brown, o = orange, r = green, u = purple, w = white, y = yellow;
- **stalk-color-below-ring:** b = buff, c = cinnamon, e = red, g = gray, n = brown, o = orange, p = pink, w = white, y = yellow;
- **gill-size** (third level of the gain-ratio tree): b = broad, n = narrow;
- **habitat** (third level of the gain tree): d = woods, g = grasses, l = leaves, m = meadows, p = paths, u = urban, w = waste.

<!-- source: report/evidence/mushroom_legend.txt (extracted from data/raw/agaricus-lepiota.names by report/make_evidence.sh); levels: report/evidence/mushroom_top3_gain.txt, mushroom_top3_gainratio.txt -->

In words: every mushroom in the training split that smells of creosote, foul, musty, pungent, spicy or fishy is poisonous (2,653 rows). Among those with almond, anise or no odor, a green spore print means poisonous (55 rows). <!-- source: report/evidence/mushroom_top3_gini.txt -->

### 5.4 Depth sweep and overfitting on Adult

| max depth | 1 | 2 | 3 | 5 | 8 | 10 | 15 | 20 | 30 | none |
|---|---|---|---|---|---|---|---|---|---|---|
| Gini train % | 75.92 | 82.91 | 84.46 | 85.27 | 86.13 | 87.31 | 90.47 | 94.49 | 98.96 | 100.00 |
| Gini test % | 76.38 | 83.05 | 84.45 | 85.18 | 85.39 | **85.87** | 84.89 | 83.02 | 81.22 | 80.87 |
| Gini nodes | 3 | 7 | 15 | 55 | 251 | 541 | 2,257 | 4,925 | 8,319 | 9,113 |
| gain test % | 76.38 | 82.96 | 84.25 | 84.23 | 82.76 | 81.75 | 81.10 | 80.68 | 80.59 | 80.53 |

Adult, provided train/test split. <!-- source: results/bench_depth.csv -->

![Depth sweep](../results/figures/depth_sweep.png)
<!-- source: results/figures/depth_sweep.png, from results/bench_depth.csv -->

The fully grown Gini tree fits the training data to 99.997% but scores 80.87% on the test set. Limiting depth to 10 shrinks it from 9,113 nodes to 541 and raises test accuracy to 85.87%. Information gain peaks earlier, at depth 3 (84.25%), and then declines steadily. <!-- source: results/bench_depth.csv -->

Fully grown trees do not always reach 100% training accuracy. Connect-4 reaches 99.92–99.96% and Adult 99.997%. <!-- source: results/sanity.csv --> `scripts/training_error_analysis.py` finds a different cause for each:

| dataset | measure | training errors | impure leaves | identical rows with different labels |
|---|---|---|---|---|
| Connect-4 | gain | 19 | 9 | none |
| Connect-4 | gain ratio | 18 | 9 | none |
| Connect-4 | Gini | 40 | 19 | none |
| Adult | each measure | 1 | 1 | 1 pair |

<!-- source: report/evidence/training_error_analysis.txt -->

- **Connect-4: zero-gain leaves.** No two Connect-4 training rows conflict, so a perfect fit exists. But when each impure leaf's own rows are re-scored, every attribute scores 0 under that leaf's measure. The no-improvement rule (Section 2.6) therefore stops there. This is the XOR pattern of the edge-case test. For example, one gain-ratio leaf holds 4 rows that differ only in b1, f1, g1 and g3. Each value of each of these attributes covers one loss and one draw, so no single split separates them, although a split on b1 followed by g1 would. <!-- source: report/evidence/training_error_analysis.txt -->
- **Adult: one conflicting pair.** The training split has exactly one pair of rows with identical attribute values but different labels (one `<=50K`, one `>50K`). Any classifier must miss one of them, and that row is the single training error for all three measures. <!-- source: report/evidence/training_error_analysis.txt -->

### 5.5 Gain ratio at limited depth on Covertype

On covertype_200k at depth 10, gain ratio reaches 59.85% test accuracy, against 76.69% for gain and 77.50% for Gini. Fully grown, it catches up: 89.18% against 89.64% and 89.09%. <!-- source: results/bench_depth.csv -->

The root scores on covertype_50k show the mechanism:
- The 40 sparse Soil_Type indicator columns pull the average gain down to 0.029. The rule still excludes 37 of the 53 attributes with a valid split, including several Soil_Type columns with ratios of 0.35–0.39, but the bar is low enough that Wilderness_Area4 (gain 0.210) stays eligible.
- `Wilderness_Area4 ≤ 0.5` has gain 0.210 but SplitInfo only 0.340, giving a ratio of 0.619. That beats `Elevation ≤ 2717.5`, with gain 0.298, SplitInfo 0.669 and ratio 0.446.

Gain ratio therefore spends early levels splitting off small groups of rows, which leaves less of a depth budget for the informative splits. <!-- source: report/evidence/covertype_50k_gainratio_root_scores.txt -->

### 5.6 Execution time, scaling and memory

**Execution time.** Full Covertype (464,809 training rows in fold 0) trains in 1,685 ms with gain, 2,147 ms with gain ratio and 1,713 ms with Gini. Loading the two CSV files takes about 1,150 ms. Mushroom and Chess train in under 1.5 ms. <!-- source: results/bench_cv_summary.csv; results/bench_cv.csv (train_rows) -->

**Scaling.** dtree and scikit-learn's tree were each trained on all rows of shuffled Covertype subsamples of 10k to 581k rows. From 10,000 to 581,012 rows (58×):
- dtree Gini training time grows from 38.8 ms to 3,317.8 ms;
- scikit-learn's Gini tree grows from 57.5 ms to 4,518.6 ms.

Both grow roughly linearly, slightly faster than the row count: from 10k to 581k rows (58×), dtree's Gini training time grows 85.5× and scikit-learn's 78.5×. <!-- source: results/bench_scaling.csv -->

![Scaling](../results/figures/scaling.png)
<!-- source: results/figures/scaling.png, from results/bench_scaling.csv -->

**Memory.** Peak RSS of a cross-validation run ranges from 5 MB (Mushroom, Chess) to 361 MB (full Covertype). <!-- source: results/bench_cv_summary.csv --> In the scaling study at 581k rows:
- dtree peaks at 386 MB;
- scikit-learn's process peaks at 1,052 MB, of which 900 MB is already in use before `fit` (Python, pandas and the loaded data).

<!-- source: results/bench_scaling.csv (peak_rss_kb, rss_before_fit_kb; MB = kB/1024) -->

**A measurement problem we found.** Peak memory was first read with `getrusage(RUSAGE_SELF).ru_maxrss`. Linux carries that value across `fork` and `exec`, so a dtree run started from a large Python driver reported the driver's size instead of its own: Mushroom showed 16 MB instead of 5 MB. dtree now reads `VmHWM` from `/proc/self/status`, which belongs to the process's own address space. The before/after comparison measured both binaries externally with `/usr/bin/time`. Small RSS values in `results/sanity.csv`, recorded before the fix, are therefore the driver's size. <!-- source: git log 3979351; README.md "Usage" and "Benchmark data"; scripts/verify_baseline.py docstring -->

## 6. Comparison with other classifiers

### 6.1 Setup

All classifiers use the same 5-fold cross-validation splits. Each scikit-learn run executes in its own process with `n_jobs=1` and single-threaded BLAS, so timings compare with single-threaded dtree. Preprocessing is fitted inside each training fold:

- **Naive Bayes.** CategoricalNB on categorical attributes and GaussianNB on continuous ones, with their joint log-likelihoods summed and the class prior counted once. Numeric columns that only take the values 0/1 are treated as categorical.
- **k-NN (k = 5).** One-hot categoricals, standardized continuous attributes, 0/1 indicators passed through unchanged.
- **Random forest (100 trees)** and **scikit-learn's decision tree:** one-hot categoricals.
- **dtree_tuned.** A stratified 20% of each training fold is held out. `--max-depth` ∈ {3, 5, 8, 10, 15, 20, 30, none} and the measure are chosen on it, and the winner is retrained on the full fold.
- **Timeouts.** Each run has a 15-minute limit; none was reached.

<!-- source: scripts/compare_classifiers.py docstring; git log a64bde8 -->

"dtree (best)" is the measure with the highest mean CV accuracy on each dataset. Choosing it on the same folds is slightly optimistic; `dtree_tuned` does not have that problem.

### 6.2 Accuracy and macro-F1

| dataset | dtree (best) | dtree tuned | naive Bayes | k-NN | random forest | sklearn tree (Gini) |
|---|---|---|---|---|---|---|
| mushroom | 100.00 (gain) | 100.00 | 95.27 | 100.00 | 100.00 | 100.00 |
| chess | 99.56 (Gini) | 99.44 | 87.70 | 93.34 | 99.22 | 99.59 |
| connect4 | 78.16 (ratio) | 78.03 | 72.15 | 72.94 | **83.00** | 76.25 |
| adult | 81.68 (Gini) | **85.98** | 82.71 | 83.48 | 85.40 | 81.43 |
| covertype_50k | 82.60 (ratio) | 82.14 | 65.72 | 83.17 | **87.59** | 82.11 |
| covertype_200k | 90.36 (ratio) | 90.35 | 65.44 | 89.24 | **92.77** | 89.84 |
| covertype | 94.36 (ratio) | 94.35 | 65.44 | 92.89 | **95.53** | 93.87 |

Mean test accuracy %, 5-fold CV. <!-- source: results/compare_summary.csv -->

| dataset | dtree (best) | dtree tuned | naive Bayes | k-NN | random forest | sklearn tree |
|---|---|---|---|---|---|---|
| connect4 | 0.639 | 0.631 | 0.482 | 0.540 | 0.630 | 0.611 |
| adult | 0.750 | 0.792 | 0.730 | 0.764 | 0.788 | 0.747 |
| covertype | 0.908 | 0.908 | 0.522 | 0.876 | 0.926 | 0.902 |

Macro-F1 on the three hardest datasets. <!-- source: results/compare_summary.csv -->

![Classifier accuracy](../results/figures/compare_accuracy.png)
<!-- source: results/figures/compare_accuracy.png, from results/compare_summary.csv -->

Settings `dtree_tuned` chose:
- gini at depth 8–10 on Adult;
- gain ratio at depth 15 on Connect-4;
- fully grown trees (gain or gain ratio) on covertype and covertype_200k in every fold, and on covertype_50k in four of five folds (the fifth chose gain at depth 30).

<!-- source: results/compare_summary.csv (tuned_settings) -->

### 6.3 Time and memory

| dataset | dtree (best) fit / predict ms | naive Bayes | k-NN | random forest | sklearn tree |
|---|---|---|---|---|---|
| connect4 | 59.0 / 1.6 | 171.0 / 20.8 | 182.0 / 3,447.3 | 3,376.3 / 189.6 | 458.1 / 33.7 |
| adult | 75.3 / 0.9 | 83.4 / 4.5 | 57.3 / 1,608.0 | 2,445.0 / 116.3 | 314.6 / 9.6 |
| covertype | 2,147.2 / 13.5 | 2,418.0 / 280.8 | 516.9 / 149,545.7 | 39,936.2 / 1,316.6 | 3,616.2 / 28.7 |

Per-fold means. dtree's fit time is tree growth only. scikit-learn's includes its preprocessing pipeline. Predict times are for the test fold. <!-- source: results/compare_summary.csv -->

| dataset | dtree | naive Bayes | k-NN | random forest | sklearn tree |
|---|---|---|---|---|---|
| adult | 14 | 201 | 254 | 354 | 254 |
| covertype | 361 | 2,092 | 1,098 | 2,286 | 1,083 |

Peak RSS in MB, including each process's own data loading; the Python processes also include the interpreter and libraries. <!-- source: results/compare_summary.csv -->

![Fit time](../results/figures/compare_fit_time.png)
<!-- source: results/figures/compare_fit_time.png, from results/compare_summary.csv -->

### 6.4 Discussion

- **Against scikit-learn's tree.** A single tree from dtree is at least as accurate as scikit-learn's Gini tree on every dataset except Chess, where it is 0.03 points lower (99.56 against 99.59). It trains faster in every row of the timing table: 1.7× on Covertype (2,147 against 3,616 ms) and 7.8× on Connect-4. It also uses far less memory. <!-- source: results/compare_summary.csv -->
- **Against the random forest.** The forest is the most accurate classifier on Connect-4 and the three Covertype sets, by 1.2 to 5.0 points over the best single dtree. On Covertype that costs 18.6 times dtree's fit time (39,936 against 2,147 ms) and 6.3 times its memory (2,286 against 361 MB). <!-- source: results/compare_summary.csv -->
- **Depth tuning on Adult.** The tuned tree beats the forest on Adult, 85.98% against 85.40%, because depth limiting removes the overfitting of the fully grown tree (Section 5.4). <!-- source: results/compare_summary.csv -->
- **Naive Bayes.** It does well on Adult (82.71%) but poorly on Covertype (65.44%). <!-- source: results/compare_summary.csv --> A likely cause, which we did not test directly, is that Covertype breaks naive Bayes' assumption that attributes are independent given the class. The data show strong dependence: <!-- interpretation; not tested -->
  - Hillshade_9am and Hillshade_3pm have a correlation of −0.75 to −0.85 within each class. Six of the 45 pairs of continuous attributes have |r| ≥ 0.5 over all rows.
  - The 4 Wilderness_Area and 40 Soil_Type columns are one-hot blocks, with exactly one 1 per row in each block. Our naive Bayes gives each column to CategoricalNB as a separate attribute, so the columns of a block are counted as independent evidence although they are fully dependent.

  <!-- source: report/evidence/covertype_dependence.txt (scripts/covertype_dependence.py, all 581,012 rows); scripts/compare_classifiers.py (MixedNB) -->
- **k-NN.** Its fit time is low, but prediction on Covertype takes 149.5 s per fold, against 13.5 ms for dtree. <!-- source: results/compare_summary.csv -->

## 7. GPU implementation (extra credit)

`dtree_cuda` was tested and benchmarked on two machines: the desktop PC with an RTX 4070 (Sections 7.2–7.6) and a Jetson Orin Nano (Section 7.8).
- **Correctness.** On both machines every functional check passes in every mode, and all 63 benchmark run pairs give identical results. compute-sanitizer could not run on either machine.
- **Speed.** Fully grown, training on full Covertype is 1.84–2.08× faster than the CPU build on the PC and 2.32–2.51× faster on the Jetson.
- **Why the Jetson gains more.** Its ARM CPU runs the CPU build 3.6–5.4× slower than the i7 (Gini, fully grown). The costs of copying data to and from the GPU grow much less, 1.1–1.9× on full Covertype, and creating the GPU context is faster on the Jetson.
- **Small datasets.** On both machines the GPU build is slower on the small categorical datasets.

<!-- source: report/evidence/test_cuda_summary.txt; results/test_cuda_jetson-cad06.log; results/gpu_BLACK-OUT.csv; results/gpu_jetson-cad06.csv -->

### 7.1 Design

`dtree_cuda` grows the tree level by level.
- **Histograms on the GPU.** For the nodes of the current level with at least `--gpu-min-rows` rows (default 512), the GPU builds integer class histograms per (node, attribute, bin). The bins are the value ranks of Section 3.4 plus one bin for missing values, or the category ids.
- **What stays on the GPU.** The training data's bin codes (16-bit when every attribute has fewer than 65,536 bins) and the labels stay resident for the whole run. The row index array is uploaded once per level.
- **Kernel layout.** Each block handles a 2,048-row chunk of one node for one attribute. Attributes whose histogram fits in 4,096 counters are counted in shared memory and flushed with one atomic per non-zero counter; larger ones use global atomics in a separate launch.
- **Scoring on the CPU.** The histograms are copied back and scored on the CPU by the same scoring code as the CPU build, compiled by the same host compiler.
- **Small nodes on the CPU.** Nodes below the cutoff grow their whole subtree on the CPU with the depth-first code.
- **Memory budget.** `--gpu-mem-mb` bounds all device allocations: the default is half the free memory, and `min` means one node per batch. Each level's nodes are processed in batches that fit.
- **Prediction (kernel 2).** The tree is flattened into arrays and one thread classifies each row, using the same comparisons as the CPU code.

<!-- source: README.md "GPU build (dtree_cuda)"; src/gpu_split.cu; src/gpu_predict.cu -->

A node's split depends only on its rows, its depth and the categorical attributes already used on its path. Changing the processing order from depth-first to level-wise therefore changes only the internal node numbering, which nothing printed or predicted depends on. Histogram counts are integers, so the order of the atomic additions cannot change them. <!-- source: README.md "GPU build (dtree_cuda)"; src/tree.cpp comments -->

### 7.2 Correctness

`make test-cuda` runs each check in three modes: default, all nodes on the GPU (`--gpu-min-rows 1`), and minimum memory (`--gpu-min-rows 1 --gpu-mem-mb min`, one node per batch). The checks:
- the textbook tests;
- the nine edge cases;
- the 500-trial differential suite against the Python reference;
- byte-identity of trees and test/training predictions with `./dtree` on all 42 sanity configurations;
- the CPU build's level-wise driver, also under ASan/UBSan.

| check | result |
|---|---|
| textbook, 3 modes | 39 passed, 0 failed (each mode) |
| edge cases, 3 GPU modes + 2 CPU level-wise | 9 passed, 0 failed (each) |
| differential, 3 modes | 1,500 comparisons, 0 failures (each mode) |
| byte-identity vs `./dtree`, 3 modes + CPU level-wise | 42/42 configurations (each) |
| ASan/UBSan, level-wise path | clean |
| compute-sanitizer memcheck | skipped: cannot attach to the GPU under WSL2 (could not run on the Jetson either; Section 7.8) |

<!-- source: report/evidence/test_cuda_summary.txt; git log eff5b67; Jetson: results/test_cuda_jetson-cad06.log -->

In the benchmark below, every one of the 63 CPU/GPU run pairs reported identical node counts, leaf counts, depth and accuracies. <!-- source: results/gpu_BLACK-OUT.csv (same_result column) -->

### 7.3 Results on the RTX 4070

The machine is the same i7-14700K with an NVIDIA GeForce RTX 4070 (compute capability 8.9, 12,282 MB), CUDA 12.4, and g++ 13.4 as nvcc's host compiler. <!-- source: results/machine_BLACK-OUT.txt -->

| dataset | CPU train ms | GPU train ms | speedup | end-to-end speedup | GPU init + upload ms | GPU memory MB |
|---|---|---|---|---|---|---|
| mushroom | 1.0 | 2.7 | 0.38 | 0.008 | 131.5 + 1.3 | 0.5 |
| chess | 0.7 | 2.7 | 0.26 | 0.006 | 133.4 + 1.3 | 0.3 |
| connect4 | 90.7 | 65.2 | 1.39 | 0.52 | 117.5 + 4.6 | 8.6 |
| adult | 62.9 | 66.1 | 0.95 | 0.35 | 121.8 + 4.0 | 11.9 |
| covertype_50k | 144.4 | 136.4 | 1.06 | 0.52 | 133.8 + 10.8 | 27.7 |
| covertype_200k | 680.2 | 467.8 | 1.45 | 1.08 | 123.2 + 47.3 | 125.7 |
| covertype | 2,281.3 | 1,148.0 | **1.99** | 1.65 | 143.2 + 117.8 | 380.9 |

Gini, fully grown, 70/30 split, median of 3 runs. End-to-end means everything after loading the CSVs: CPU training plus prediction, against GPU context creation, upload, training and prediction. <!-- source: results/gpu_BLACK-OUT.csv; run count: scripts/bench_gpu.py (--runs, default 3) -->

On full Covertype the training speedup is 1.84× for gain and 2.08× for gain ratio when fully grown. At depth 10 it is 3.14× for gain, 2.53× for gain ratio and 3.19× for Gini. <!-- source: results/gpu_BLACK-OUT.csv -->

![GPU speedup](../results/figures/gpu_speedup_BLACK-OUT.png)
<!-- source: results/figures/gpu_speedup_BLACK-OUT.png, from results/gpu_BLACK-OUT.csv -->

### 7.4 Where the time goes

| component (ms) | connect4 | adult | covertype_200k | covertype |
|---|---|---|---|---|
| CPU: value ranks | 0.0 | 2.6 | 21.7 | 60.4 |
| GPU: histogram kernels | 0.7 | 0.5 | 3.6 | 13.5 |
| copy: histograms to host | 0.8 | 3.0 | 24.2 | 66.6 |
| copy: row index to GPU | 0.8 | 0.8 | 3.8 | 9.2 |
| GPU: memset, launch, sync | 2.2 | 2.8 | 11.0 | 20.0 |
| CPU: scoring from histograms | 1.5 | 15.9 | 79.1 | 198.1 |
| CPU: small-node subtrees | 55.2 | 36.2 | 299.8 | 690.4 |
| CPU: partition and bookkeeping | 3.6 | 3.4 | 24.9 | 83.7 |
| GPU train_ms | 65.2 | 66.1 | 467.8 | 1,148.0 |

Gini, fully grown, median of 3 runs per component, so the components do not sum exactly to train_ms. <!-- source: results/gpu_BLACK-OUT.csv; run count: scripts/bench_gpu.py -->

![GPU time breakdown](../results/figures/gpu_breakdown_BLACK-OUT.png)
<!-- source: results/figures/gpu_breakdown_BLACK-OUT.png, from results/gpu_BLACK-OUT.csv -->

The histogram kernels themselves are a small part of the time: 13.5 ms of 1,148 ms on Covertype. Most of the time is the CPU work below the cutoff (690 ms) and CPU scoring of the histograms (198 ms). <!-- source: results/gpu_BLACK-OUT.csv -->

GPU context creation alone takes 106–175 ms (the range of the per-configuration medians). With Gini and fully grown trees, that is longer than the whole CPU training run on four of the seven datasets: Mushroom, Chess, Connect-4 and Adult. <!-- source: results/gpu_BLACK-OUT.csv (gpu_init_ms, cpu_train_ms) -->

### 7.5 Choosing the hybrid cutoff

| `--gpu-min-rows` | 32 | 128 | 512 | 2048 | 8192 | CPU only |
|---|---|---|---|---|---|---|
| covertype train ms | 1,980.9 | 1,260.5 | **1,163.2** | 1,381.6 | 1,677.7 | 2,250.2 |
| covertype_200k train ms | 816.6 | 534.7 | **475.6** | 520.7 | 608.2 | 713.8 |
| covertype: histograms to host ms | 376.7 | 182.2 | 64.0 | 18.3 | 5.7 | |
| covertype: CPU scoring ms | 663.4 | 401.1 | 200.9 | 82.6 | 29.8 | |
| covertype: CPU small nodes ms | 148.7 | 346.3 | 691.9 | 1,143.6 | 1,530.9 | |

Gini, fully grown, median of 3 runs. <!-- source: results/gpu_minrows_BLACK-OUT.csv; run count: scripts/bench_gpu.py -->

512 is best on both datasets and is the default. Below it, too many small nodes go to the GPU. Each Covertype node's histogram is dense over thousands of bins, so copying it back and scanning it costs more than counting on the CPU. Above it, more of the tree stays on the slower CPU path. <!-- source: results/gpu_minrows_BLACK-OUT.csv; README.md "Choosing --gpu-min-rows" -->

### 7.6 Scaling

| training rows | 10k | 100k | 581k |
|---|---|---|---|
| Gini training speedup | 0.94 | 1.31 | 2.16 |
| Gini end-to-end speedup | 0.22 | 0.89 | 1.85 |
| gain ratio training speedup | 0.99 | 1.38 | 2.27 |
| GPU memory MB | 6.3 | 87.9 | 549.9 |

Shuffled Covertype subsamples, trained on all rows. <!-- source: results/gpu_BLACK-OUT.csv (section=scaling) -->

![GPU speedup vs rows](../results/figures/gpu_scaling_BLACK-OUT.png)
<!-- source: results/figures/gpu_scaling_BLACK-OUT.png, from results/gpu_BLACK-OUT.csv -->

Training speedup is 0.94–0.99× at 10k rows and above 1× from 25k rows. End to end, the GPU build breaks even at about 100k rows (0.89–1.01×). The advantage grows with the data size. <!-- source: results/gpu_BLACK-OUT.csv (section=scaling) -->

### 7.7 Limitations

- **Histograms are dense.** Copying them back and scanning them limits how small the GPU nodes can be. Compacting histograms on the GPU, so that only non-empty bins are copied, is the natural next step. It is not implemented. <!-- source: README.md "Choosing --gpu-min-rows" -->
- **`transfer_ms` includes allocating the pinned host buffer for histogram downloads.** That buffer is sized for the largest batch, so the cost grows at small cutoffs: 1,508.6 ms with 5,427 MB of GPU memory at `--gpu-min-rows 32` on Covertype. <!-- source: results/gpu_minrows_BLACK-OUT.csv -->
- **Host memory.** The GPU build's process uses more host memory (peak RSS):
  - about 104 MB more on Mushroom and Chess (109 MB against 5 MB), a roughly fixed overhead of the GPU process;
  - 443 MB more on full Covertype, fully grown: 791 MB against 349 MB, or 2.3 times as much;
  - 592 MB more on the 581k-row shuffled copy in the scaling runs (978 MB against 386 MB).

  The extra memory grows with the data, so it is not only the fixed overhead. <!-- source: results/gpu_BLACK-OUT.csv (gpu_peak_rss_kb, cpu_peak_rss_kb; MB = kB/1024) -->
- **compute-sanitizer could not run on either machine.** Under WSL2 it cannot attach to the GPU. On the Jetson it reported "GPU debugging features are disabled". Device memory errors were therefore checked only indirectly, through the identity and differential tests. <!-- source: report/evidence/test_cuda_summary.txt; results/test_cuda_jetson-cad06.log -->
- **Scoring stays on the CPU.** This was a deliberate choice to guarantee byte-identical results.

### 7.8 Jetson Orin Nano results

**Machine.** The second machine is a Jetson Orin Nano (board CAD06). It has an Arm Cortex-A78AE CPU with 6 logical CPUs and 7.4 GiB of RAM, which the CPU and the GPU share. Its Orin GPU has compute capability 8.7 and reports 7,546 MB in total and 4,127 MB free when the benchmark starts. Software: Ubuntu 24.04.4 with L4T R39.2.1, CUDA 13.2, driver 595.78, and g++ 13.3.0 for the host code of both builds. The power mode was 25W (`nvpmodel` mode 1). The benchmarked commit is 586e348. As on the PC, runs are serial and single-threaded and every timing is the median of 3 runs. <!-- source: results/machine_jetson-cad06.txt; results/bench_gpu_jetson-cad06.log (header); board name: results file names (jetson-cad06); board model: JETSON.md; run count: scripts/bench_gpu.py (--runs, default 3) -->

**Correctness.** `make test-cuda` ran the same checks as in Section 7.2. All 16 functional checks passed in every mode. The compute-sanitizer step could not run:

| check | result on the Jetson |
|---|---|
| textbook, 3 modes | 39 passed, 0 failed (each mode) |
| edge cases, 3 GPU modes + 2 CPU level-wise | 9 passed, 0 failed (each) |
| differential, 3 modes | 1,500 comparisons, 0 failures (each mode) |
| byte-identity vs `./dtree`, 3 modes + CPU level-wise | 42/42 configurations (each) |
| ASan/UBSan, level-wise path | clean |
| compute-sanitizer memcheck | could not run: "Error: GPU debugging features are disabled" (logged as FAIL, see below) |

<!-- source: results/test_cuda_jetson-cad06.log -->

compute-sanitizer printed "Error: GPU debugging features are disabled" and then ran the program without checking it. The only error in its summary is that message. The log records this as FAIL, so the run ended with `test-cuda: FAILURES`, because the test script at that commit recognized only the WSL2 version of the "cannot attach" message. `tests/test_cuda.sh` now reports this message as SKIP as well. The suite has not been rerun on the Jetson since that change. compute-sanitizer therefore could not run on either machine. <!-- source: results/test_cuda_jetson-cad06.log; tests/test_cuda.sh (section 5) -->

In the benchmark, all 63 CPU/GPU run pairs reported identical node counts, leaf counts, depth and accuracies, as on the PC. <!-- source: results/gpu_jetson-cad06.csv (same_result column) -->

**CPU vs GPU.**

| dataset | CPU train ms | GPU train ms | speedup | end-to-end speedup | GPU init + upload ms | GPU memory MB |
|---|---|---|---|---|---|---|
| mushroom | 3.8 | 5.8 | 0.66 | 0.042 | 86.4 + 2.3 | 0.5 |
| chess | 2.5 | 3.9 | 0.64 | 0.029 | 86.2 + 1.3 | 0.3 |
| connect4 | 492.5 | 358.3 | 1.37 | 1.16 | 89.5 + 14.3 | 8.6 |
| adult | 277.1 | 278.5 | 0.995 | 0.78 | 92.6 + 6.0 | 11.9 |
| covertype_50k | 717.7 | 622.5 | 1.15 | 1.00 | 91.5 + 16.6 | 27.7 |
| covertype_200k | 3,589.2 | 1,984.5 | 1.81 | 1.71 | 91.7 + 58.9 | 125.7 |
| covertype | 11,895.2 | 4,745.6 | **2.51** | 2.40 | 89.6 + 221.5 | 380.9 |

Gini, fully grown, 70/30 split, median of 3 runs. End-to-end is defined as in Section 7.3. <!-- source: results/gpu_jetson-cad06.csv -->

On full Covertype, fully grown, the training speedup is 2.32× for gain and 2.49× for gain ratio. At depth 10 it is 3.65× for gain, 2.88× for gain ratio and 3.79× for Gini. <!-- source: results/gpu_jetson-cad06.csv -->

![GPU speedup on the Jetson](../results/figures/gpu_speedup_jetson-cad06.png)
<!-- source: results/figures/gpu_speedup_jetson-cad06.png, from results/gpu_jetson-cad06.csv -->

**Where the time goes.**

| component (ms) | connect4 | adult | covertype_200k | covertype |
|---|---|---|---|---|
| CPU: value ranks | 0.0 | 8.0 | 63.4 | 174.2 |
| GPU: histogram kernels | 11.7 | 4.1 | 86.7 | 354.2 |
| copy: histograms to host | 0.8 | 4.4 | 36.6 | 76.1 |
| copy: row index to GPU | 1.8 | 1.6 | 6.8 | 15.7 |
| GPU: memset, launch, sync | 16.4 | 19.3 | 36.4 | 61.2 |
| CPU: scoring from histograms | 7.3 | 69.5 | 359.7 | 903.2 |
| CPU: small-node subtrees | 308.5 | 163.1 | 1,318.5 | 2,815.0 |
| CPU: partition and bookkeeping | 10.5 | 8.4 | 77.0 | 344.7 |
| GPU train_ms | 358.3 | 278.5 | 1,984.5 | 4,745.6 |

Gini, fully grown, median of 3 runs per component. <!-- source: results/gpu_jetson-cad06.csv -->

![GPU time breakdown on the Jetson](../results/figures/gpu_breakdown_jetson-cad06.png)
<!-- source: results/figures/gpu_breakdown_jetson-cad06.png, from results/gpu_jetson-cad06.csv -->

As on the PC, most of the GPU build's time is CPU work. On full Covertype, small-node subtrees take 2,815 ms and scoring takes 903 ms of 4,746 ms. The histogram kernels take 354 ms (7.5%). GPU context creation takes 82–98 ms, the range of the per-configuration medians. That is longer than the whole CPU training run (Gini, fully grown) only on Mushroom and Chess. <!-- source: results/gpu_jetson-cad06.csv (gpu_init_ms, cpu_train_ms) -->

**Memory.** Full Covertype fits easily. Its GPU allocations peak at 380.9 MB, and at 549.9 MB on the 581k-row scaling run. The default budget is 1,923–2,034 MB (half the free memory). The GPU build's process peaks at 1,182 MB of host RSS on full Covertype, against 349 MB for `./dtree`. On the 581k-row scaling run it peaks at 1,538 MB, against 386 MB. Both are well within the board's 7.4 GiB. <!-- source: results/gpu_jetson-cad06.csv (gpu_peak_mb, gpu_mem_budget_mb, gpu_peak_rss_kb, cpu_peak_rss_kb; MB = kB/1024); results/machine_jetson-cad06.txt -->

**Scaling.**

| training rows | 10k | 25k | 50k | 100k | 200k | 400k | 581k |
|---|---|---|---|---|---|---|---|
| Gini training speedup | 0.97 | 1.08 | 1.26 | 1.58 | 2.00 | 2.47 | 2.84 |
| Gini end-to-end speedup | 0.63 | 0.89 | 1.12 | 1.46 | 1.88 | 2.33 | 2.68 |
| gain ratio training speedup | 1.02 | 1.11 | 1.26 | 1.60 | 1.98 | 2.47 | 2.76 |
| gain training speedup | 1.00 | 1.07 | 1.22 | 1.53 | 1.85 | 2.29 | 2.56 |
| GPU memory MB | 6.3 | 18.7 | 41.2 | 87.9 | 182.4 | 374.4 | 549.9 |

Shuffled Covertype subsamples, trained on all rows. <!-- source: results/gpu_jetson-cad06.csv (section=scaling) -->

![GPU speedup vs rows on the Jetson](../results/figures/gpu_scaling_jetson-cad06.png)
<!-- source: results/figures/gpu_scaling_jetson-cad06.png, from results/gpu_jetson-cad06.csv -->

At 10k rows the training speedup is 0.97–1.02×. End to end, the GPU build breaks even between 25k rows (0.89–0.98×) and 50k rows (1.10–1.17×), compared with between 100k and 200k rows on the PC, where only gain ratio breaks even at 100k (1.01×). <!-- source: results/gpu_jetson-cad06.csv (section=scaling); results/gpu_BLACK-OUT.csv (section=scaling) -->

**Choosing the hybrid cutoff.**

| `--gpu-min-rows` | 32 | 128 | 512 | 2048 | 8192 | CPU only |
|---|---|---|---|---|---|---|
| covertype train ms | 5,563.2 | 4,872.1 | **4,672.4** | 6,216.3 | 9,434.8 | 11,924.7 |
| covertype_200k train ms | 2,935.0 | 2,021.4 | **2,002.3** | 2,557.6 | 3,278.8 | 3,594.3 |
| covertype: histograms to host ms | 270.0 | 156.8 | 75.7 | 27.6 | 7.7 | |
| covertype: CPU scoring ms | 2,834.9 | 1,776.9 | 899.7 | 373.0 | 137.7 | |
| covertype: CPU small nodes ms | 644.5 | 1,466.3 | 2,811.6 | 5,156.9 | 8,800.9 | |

Gini, fully grown, median of 3 runs. <!-- source: results/gpu_minrows_jetson-cad06.csv; run count: scripts/bench_gpu.py -->

512 is best on both datasets here too, so the default needs no change for the Jetson. On covertype_200k it beats 128 by only 19 ms (under 1%). Raising the cutoff costs more here than on the PC. At 8192, full Covertype is 2.02× slower than at 512 on the Jetson, against 1.44× on the PC, which is consistent with the extra small-node work running on the slower CPU: its time grows by 5,989 ms on the Jetson from 512 to 8192, against 839 ms on the PC. <!-- source: results/gpu_minrows_jetson-cad06.csv; results/gpu_minrows_BLACK-OUT.csv -->

**Comparison with the RTX 4070.**

| dataset | CPU build, Jetson ÷ PC time | GPU build, Jetson ÷ PC time | training speedup, PC → Jetson | end-to-end speedup, PC → Jetson |
|---|---|---|---|---|
| mushroom | 3.71 | 2.14 | 0.38 → 0.66 | 0.008 → 0.042 |
| chess | 3.57 | 1.47 | 0.26 → 0.64 | 0.006 → 0.029 |
| connect4 | 5.43 | 5.50 | 1.39 → 1.37 | 0.52 → 1.16 |
| adult | 4.40 | 4.22 | 0.95 → 0.995 | 0.35 → 0.78 |
| covertype_50k | 4.97 | 4.56 | 1.06 → 1.15 | 0.52 → 1.00 |
| covertype_200k | 5.28 | 4.24 | 1.45 → 1.81 | 1.08 → 1.71 |
| covertype | 5.21 | 4.13 | 1.99 → 2.51 | 1.65 → 2.40 |

Gini, fully grown, train_ms ratios of the medians. <!-- source: results/gpu_jetson-cad06.csv; results/gpu_BLACK-OUT.csv -->

![CPU vs GPU across machines](../results/figures/gpu_machines.png)
<!-- source: results/figures/gpu_machines.png, from results/gpu_BLACK-OUT.csv and results/gpu_jetson-cad06.csv -->

The GPU build gains more on the Jetson. On full Covertype the training speedup is 2.32–2.51× against 1.84–2.08× on the PC. On the 581k-row shuffled copy it is 2.56–2.84× against 2.10–2.27×. <!-- source: results/gpu_jetson-cad06.csv; results/gpu_BLACK-OUT.csv -->

The data are consistent with a simple explanation: the two machines' CPUs differ much more than their transfer costs do. With Gini, fully grown, the Jetson's Cortex-A78AE runs the CPU build 3.6–5.4× slower than the i7-14700K, and 5.21× slower on full Covertype. On full Covertype, the GPU build's own CPU parts slow down by a similar factor: scoring by 4.56× and small-node subtrees by 4.08×. The costs that come with using the GPU grow much less, and context creation even gets faster:
- copying histograms to the host: 66.6 → 76.1 ms (1.14×);
- uploading the row index each level: 9.2 → 15.7 ms (1.71×);
- uploading the training data: 117.8 → 221.5 ms (1.88×);
- context creation: 143.2 → 89.6 ms, faster on the Jetson.

The Orin's histogram kernels are 26× slower than the RTX 4070's (13.5 → 354.2 ms), but they are still only 7.5% of the GPU build's training time. Overall the GPU build slows down by 4.13× and the CPU build by 5.21×. The ratio of the two, 1.26, is how much larger the speedup is on the Jetson. <!-- source: results/gpu_jetson-cad06.csv; results/gpu_BLACK-OUT.csv (Gini, fully grown, full covertype rows); CPU names: results/machine_jetson-cad06.txt, results/machine_BLACK-OUT.txt -->

The difference is largest end to end. GPU initialization and upload grow far less than CPU time: 261 → 311 ms on full Covertype, against 5.21× for CPU training. Connect-4 has the same training speedup on both machines (1.39× and 1.37×), since 86% of its GPU-build time is CPU small-node subtrees. Its end-to-end speedup, however, rises from 0.52× to 1.16× because the roughly 100 ms of initialization and upload is now set against 493 ms of CPU training instead of 91 ms. Overall, end-to-end speedup exceeds 1 in 17 of the 42 dataset configurations on the Jetson, against 8 on the PC. The nine new ones are:
- Connect-4 with gain ratio and Gini, fully grown (1.12×, 1.16×) and at depth 10 (1.03×, 1.12×);
- covertype_50k with gain ratio, fully grown (1.09×);
- covertype_200k at depth 10 (1.49–2.03×);
- full Covertype with gain ratio at depth 10 (1.87×, against 0.996× on the PC).

In the scaling series, end-to-end speedup is above 1 from 50k rows for all three measures (1.10–1.17×). On the PC, the same 50k runs give 0.64–0.77×. <!-- source: results/gpu_jetson-cad06.csv; results/gpu_BLACK-OUT.csv (e2e_speedup, hist components) -->

The small categorical datasets remain slower on the GPU on both machines, in training time as well as end to end. <!-- source: results/gpu_jetson-cad06.csv; results/gpu_BLACK-OUT.csv -->

## 8. Conclusion

We implemented decision tree induction with information gain, gain ratio (with C4.5's average-gain rule) and the Gini index (with binary subset search). The validation evidence:
- the textbook example's root scores, two hand-computed toy examples, and nine edge cases;
- an independent Python reference that agreed on 1,500 random trees;
- scikit-learn, whose trees nearly match ours on purely numeric data (e.g. 44,207 against 44,171 nodes on Covertype).

<!-- source: report/evidence/; results/sklearn_crosscheck.csv -->

On the benchmarks, gain ratio was the most accurate measure on Connect-4 and Covertype, but it was the worst of the three on covertype_200k at every depth limit from 2 to 30. Fully grown trees overfit Adult, and tuning the depth on a validation split raised Adult's accuracy from 81.68% to 85.98%, above a 100-tree random forest. <!-- source: results/bench_cv_summary.csv; results/bench_depth.csv; results/compare_summary.csv; scripts/compare_classifiers.py (n_estimators=100) -->

A single tree trained faster than the random forest and scikit-learn's tree on every dataset, and used less memory than every scikit-learn model. k-NN fits faster on some datasets but predicts far more slowly; naive Bayes fits faster than the gain-ratio tree on the two Covertype subsamples, though not faster than the gain and Gini trees. The random forest remained the most accurate on Connect-4 and Covertype, at many times the cost. <!-- source: results/compare_summary.csv -->

For fully grown trees, the performance pass made Covertype training 3.7–5.2× faster and cut its peak memory 5.1×, without changing any output. The GPU build produces byte-identical results and passed every functional correctness check on both machines it was tested on (compute-sanitizer could not run on either). On the largest dataset it trains 1.84–2.08× faster than the CPU build on an RTX 4070 desktop and 2.32–2.51× faster on a Jetson Orin Nano. The Jetson gains more because its ARM CPU is 3.6–5.4× slower than the desktop's i7 (Gini, fully grown), while transfer costs grow only 1.1–1.9× and context creation is faster. On the Jetson the end-to-end speedup also exceeds 1 on Connect-4 with gain ratio and Gini, which it never does on the desktop. The GPU build does not help on the small categorical datasets on either machine. There, GPU context creation dominates end-to-end time, and fixed per-level GPU overheads outweigh the little histogram work there is. <!-- source: results/perf_before_after.csv; results/gpu_BLACK-OUT.csv; results/gpu_jetson-cad06.csv; results/test_cuda_jetson-cad06.log -->

## Appendix A. Machines

| | CPU experiments | GPU experiments (PC) | GPU experiments (Jetson) |
|---|---|---|---|
| CPU | Intel Core i7-14700K, 28 logical CPUs | same | Arm Cortex-A78AE, 6 logical CPUs |
| RAM | 15 GiB | 15.6 GiB | 7.4 GiB, shared with the GPU |
| OS | Ubuntu 26.04 LTS on WSL2 (kernel 6.18.58.1) | same | Ubuntu 24.04.4 LTS, L4T R39.2.1 (kernel 6.8.12-1021-tegra), power mode 25W |
| Compiler | g++ 15.2.0, `-std=c++17 -O2` | g++ 15.2.0 for host code; nvcc 12.4 with g++ 13.4.0 for `.cu` files | g++ 13.3.0 for host code; nvcc 13.2 with g++ 13.3.0 for `.cu` files |
| GPU | | NVIDIA GeForce RTX 4070, compute capability 8.9, 12,282 MB, driver 610.88 | Orin, compute capability 8.7, 7,546 MB (shared), driver 595.78 |
| Python | 3.14.4, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1 | | |

<!-- source: results/machine.txt; results/machine_BLACK-OUT.txt; results/machine_jetson-cad06.txt -->

## Appendix B. Building and reproducing

```
make                 # ./dtree and ./dtree_debug (ASan + UBSan)
make test            # all CPU test suites against both binaries
make data            # download UCI data, preprocess, splits and folds
make bench           # cross-validation, depth sweep, scaling, classifier comparison
make plots           # results/figures/
make verify-baseline # byte-identity against the v0-baseline tag, before/after timing
make cuda            # ./dtree_cuda (needs nvcc)
make test-cuda       # GPU correctness suite
make bench-gpu       # CPU vs GPU benchmark for this machine
report/make_evidence.sh   # regenerate report/evidence/ (SKIP_TESTS=1 skips the slow parts)
tests/mutation_test.sh    # six injected bugs against the differential test
```

<!-- source: Makefile; README.md -->

## Appendix C. Files

| path | contents |
|---|---|
| `src/dataset.{h,cpp}` | CSV loading, type inference, encoding |
| `src/metrics.{h,cpp}` | entropy, Gini, partition scores, accuracy |
| `src/tree.{h,cpp}` | split search, tree growth (depth-first and level-wise), prediction, printing |
| `src/main.cpp` | command-line interface |
| `src/gpu.h`, `src/gpu_split.cu`, `src/gpu_predict.cu`, `src/gpu_common.cuh` | GPU build |
| `tests/` | textbook tests, edge cases, Python reference, differential, mutation and GPU tests, sklearn comparison |
| `scripts/` | data pipeline, benchmarks, plots, baseline verification, the training-error and Covertype dependence analyses |
| `data/examples/` | AllElectronics table and the two toy examples |
| `results/` | benchmark CSVs, machine files, figures |
| `report/` | this report, its evidence files and the script that regenerates them |
| `JETSON.md` | Jetson Orin Nano instructions |
