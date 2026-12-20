# dtree: Decision Tree Induction in C++17

Decision tree induction written from scratch in C++17 (no ML libraries), with a CUDA GPU build that produces byte-identical trees. Built as Project 2 for ESE 327 at Stony Brook University (Prof. Alex Doboli), Fall 2026.

## Highlights

- **Three attribute selection measures and continuous attributes.** Information gain (ID3), gain ratio with C4.5's average-gain eligibility rule, and the Gini index with exhaustive binary subset search (CART). Continuous attributes get binary threshold splits; missing and unseen values have defined routing rules.
- **Validation.** Root scores match the Han, Kamber & Pei textbook values and hand calculations (to 6 decimals). An independently written Python reference agrees on 1,500 of 1,500 random differential comparisons. A mutation test injects 6 single-line bugs, and the differential test catches every one (235 to 662 failing comparisons each). On the UCI benchmarks dtree is never more than 3 points below scikit-learn's tree (largest shortfall 1.34 points).
- **Found two errors in the textbook.** Figure 8.2 has its two senior/credit_rating leaves swapped relative to Table 8.1 and the book's own Figure 8.5, and Example 8.3 gives a Gini value of 0.375 where the correct value, which the book itself goes on to use, is 0.357.
- **Compared with naive Bayes, k-NN and random forest** on 5 UCI datasets with 5-fold CV. The random forest is most accurate on Connect-4 and the three Covertype sets (by 1.2 to 5.0 points over the best single tree), but on full Covertype it takes 18.6× dtree's fit time and 6.3× its memory. On Adult, a depth-tuned dtree beats the random forest: 85.98% against 85.40%.
- **Performance pass with no change in output.** Replacing per-node sorting with rank histograms made full Covertype train 3.66 to 5.24× faster and cut peak memory from 1,792.5 MB to 348.8 MB, with byte-identical output on all 42 benchmark configurations.
- **GPU build on two machines.** On full Covertype (fully grown), training is 1.84 to 2.08× faster than the CPU build on an RTX 4070 and 2.32 to 2.51× faster on a Jetson Orin Nano. The Jetson gains more because its ARM CPU is 3.6 to 5.4× slower than the desktop's i7, while the GPU transfer costs on full Covertype grow only 1.1 to 1.9×.

## Key figures

**Accuracy against other classifiers** (5-fold CV). The depth-tuned tree (dark green) is the most accurate classifier on Adult.

![Classifier accuracy](results/figures/compare_accuracy.png)

**Depth sweep on Adult.** The fully grown Gini tree fits the training set but overfits; limiting depth to 10 cuts it from 9,113 nodes to 541 and raises test accuracy from 80.87% to 85.87%.

![Depth sweep](results/figures/depth_sweep.png)

**CPU vs GPU training time on both machines** (Gini, fully grown, log scale). The GPU loses on the small categorical datasets, where context creation dominates, and wins on the larger Covertype sets.

![CPU vs GPU across machines](results/figures/gpu_machines.png)

## Quick start

Requires a C++17 compiler and make. Python 3 is used for the test harness and benchmarks (`make test` creates a venv from `requirements.txt`).

```bash
git clone https://github.com/nusyislam/decision-tree-cuda.git
cd dtree
make            # builds ./dtree (-O2) and ./dtree_debug (-g, ASan + UBSan)
make test       # every test suite, against both binaries
make data       # downloads and splits the UCI benchmark datasets (optional)
```

Train on the 14-row AllElectronics example from Han, Kamber & Pei (Table 8.1):

```
$ ./dtree --train data/examples/buys_computer.csv --metric gain --print-tree
Decision tree (metric=gain)
root [n=14: no=5 yes=9]
|-- age = middle_aged [n=4: no=0 yes=4] => yes
|-- age = senior [n=5: no=2 yes=3]
|   |-- credit_rating = excellent [n=2: no=2 yes=0] => no
|   `-- credit_rating = fair [n=3: no=0 yes=3] => yes
`-- age = youth [n=5: no=3 yes=2]
    |-- student = no [n=3: no=3 yes=0] => no
    `-- student = yes [n=2: no=0 yes=2] => yes
SUMMARY metric=gain train_rows=14 attributes=4 nodes=8 leaves=5 depth=2 train_acc=1.000000 test_acc=NA load_ms=0.190 train_ms=0.011 predict_ms=0.000 predict_test_ms=NA peak_rss_kb=4432
```

Add `--show-root-scores` to see each attribute's gain at the root, or use `--metric gainratio` / `--metric gini`.

GPU build (needs the CUDA toolkit; nothing else in the repo does):

```bash
make cuda       # builds ./dtree_cuda
make test-cuda  # checks the GPU build against ./dtree, byte for byte
```

## Report

The full project report, with methodology, every result table, and a source file named for each number: [report/report.pdf](report/report.pdf) (also [report/report.docx](report/report.docx); Markdown source [report/report.md](report/report.md)).

## Repository layout

```
src/        C++17 and CUDA source: data loading, split search, tree growth, GPU kernels
tests/      textbook checks, edge cases, Python reference, differential and mutation tests
scripts/    data download/preprocessing, benchmarks, classifier comparison, plotting
data/       example datasets (UCI data is downloaded by make data, not committed)
results/    benchmark CSVs, machine descriptions and figures
report/     project report (Markdown, PDF, Word) and the evidence files it quotes
docs/       detailed write-ups: validation, benchmarks, GPU build
JETSON.md   step-by-step instructions for running the GPU build on a Jetson Orin Nano
```

## Detailed documentation

- [docs/VALIDATION.md](docs/VALIDATION.md): textbook values with hand calculations, the textbook errors, toy examples, differential and mutation testing, scikit-learn agreement, and the test suite.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): datasets, benchmark scripts, classifier comparison, performance pass and scaling results.
- [docs/GPU.md](docs/GPU.md): GPU build, design, correctness checks, RTX 4070 and Jetson results, and limitations.

The rest of this README covers the measures, the command-line interface and the design.

## Attribute selection measures

| `--metric`  | Measure                    | Categorical split              | Continuous split |
|-------------|----------------------------|--------------------------------|------------------|
| `gain`      | Information gain (ID3)     | multiway, one branch per value | binary `A <= t`  |
| `gainratio` | Gain ratio (C4.5)          | multiway, one branch per value | binary `A <= t`  |
| `gini`      | Gini index (CART)          | binary subset split            | binary `A <= t`  |

## Build and test

```
make            # builds ./dtree (-O2) and ./dtree_debug (-g, ASan + UBSan)
make test       # creates .venv (requirements.txt) and runs every suite against both binaries
make test TRIALS=2000 SEED=7   # a longer differential run
tests/mutation_test.sh         # mutation test (not part of make test)
```

`make test` runs the textbook checks, nine edge cases under all three measures, the differential test against the Python reference, and the scikit-learn comparison, each against both `./dtree` and the sanitizer build. See [docs/VALIDATION.md](docs/VALIDATION.md#test-suite) for what each suite checks.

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

`dtree_cuda` prints additional timing and memory fields; see [docs/GPU.md](docs/GPU.md#summary-fields-of-dtree_cuda).

## Design notes

**Data layout.** `Dataset` stores the data column-major in flat arrays, so split finding can be ported to a GPU:
- `cont[c*n + r]` (double; NaN means missing)
- `cat[c*n + r]` (int32 category id)
- `labels[r]` (int32 class id)

Category and class ids are assigned in sorted name order, so the encoding does not depend on row order. The test set is encoded with the training schema, matching columns by header name. A category or class that does not appear in training is encoded as `-1`.

**Type inference.** A column is continuous if every non-missing value parses fully as a finite number. Otherwise it is categorical. `?` and the empty string count as missing for continuous columns. For categorical columns, `?` is an ordinary category.

**Split rules.**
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

## How this was built

This project was built with Claude Code (Anthropic's coding agent) working from my prompts and specifications. I directed the design (the measures and their split rules, data layout, validation strategy, datasets, benchmark design and GPU goals), reviewed the results and asked for corrections, ran the Jetson Orin Nano experiments myself, and verified the textbook values and errors against my own copy of Han, Kamber & Pei. Claude Code wrote the code, tests, scripts and documentation and ran the desktop experiments.
