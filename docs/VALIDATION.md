# Validation

How dtree's output was checked: hand-computed textbook values, two toy examples built to isolate specific rules, nine edge cases, differential testing against an independent Python implementation, a mutation test of that differential test, and comparisons with scikit-learn. Section 4 of the [report](../report/report.pdf) has the full write-up with sources for every number.

Back to the [README](../README.md).

## Han, Kamber & Pei, Table 8.1 (`data/examples/buys_computer.csv`)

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

**Rounding.** At 3 decimals, Gain(age) and Gain(student) print as **0.247 and 0.152**, while the book gives **0.246 and 0.151**. The book subtracts values that were already rounded: 0.940 − 0.694 = 0.246 and 0.940 − 0.789 = 0.151. The exact values are 0.24675 and 0.15184. Both differences are under the 0.001 tolerance, so the tests compare the 6-decimal values and pass.

**Figure 8.2's senior leaves are swapped.** All three metrics put `age` at the root. Figure 8.5 (p. 339) shows only this root split; the full tree is Figure 8.2 (p. 331). The gain and gain-ratio trees have Figure 8.2's structure (age at the root; youth → student, middle_aged → yes, senior → credit_rating). Figure 8.2 labels the senior leaves fair → no and excellent → yes, but Table 8.1 says the opposite: RIDs 4, 5 and 10 are senior/fair/yes and RIDs 6 and 14 are senior/excellent/no. dtree learned senior/fair → yes and senior/excellent → no, which agrees with the table. The book's own Figure 8.5 lists the senior partition's tuples as fair → yes, yes, yes and excellent → no, no, which also agrees with Table 8.1 and with dtree. Figure 8.2's leaf labels therefore contradict both the table and Figure 8.5.

**The 0.375 typo.** The book's Example 8.3 (p. 343) first gives the Gini index of the age split {youth, senior} | {middle_aged} as 0.375, then uses 0.459 − 0.357 = 0.102. The correct value is 0.357 (10/14·0.5 + 4/14·0), which is what dtree prints.

Page numbers refer to Han, Kamber & Pei, *Data Mining: Concepts and Techniques*, 3rd ed., 2011.

## Continuous toy example (`data/examples/threshold_toy.csv`)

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
- **gainratio**: x ≤ 4.5, chosen by gain as in C4.5. The ratio is computed there: GainRatio = 0.548795 / 1.000000 = 0.548795. If the threshold were chosen by maximizing the ratio itself, the root would be x ≤ 2.5 with ratio 0.575533. That unbalanced 2/6 split wins on ratio only because its SplitInfo is smaller. This is the bias C4.5 avoids.

## Average-gain constraint (`data/examples/avg_gain_toy.csv`)

There are 8 rows (4 yes, 4 no), so Info(D) = 1.
- `code` has a distinct value in every row. Gain = 1, SplitInfo = log₂8 = 3, GainRatio = 0.333333.
- `flag` = b1 on two `yes` rows and b2 on the other six (2 yes, 4 no). Gain = 1 − (6/8)·H(1/3) = 1 − 0.688722 = 0.311278. SplitInfo = H(1/4) = 0.811278, so GainRatio = 0.383689.

The average gain is (1 + 0.311278)/2 = 0.655639, so `flag` is ineligible. The root is `code` even though `flag` has the higher ratio. Without the constraint, `flag` would win.

## Differential testing and the mutation test

`tests/reference_tree.py` is a pure-Python implementation of the same rules (standard library only), written from the specification rather than translated from the C++. `tests/differential.py` generates random datasets and requires dtree and the reference to agree exactly on the tree, the root scores and the held-out predictions.

A run with 500 trials (1,500 comparisons, seed 1) found 0 differences. Its coverage: 888 trees with threshold splits, 658 with multiway splits, 329 with subset splits, 717 trees of depth ≥ 3, 416 datasets with `?`, 358 with unseen test categories, and 11 with a categorical attribute of more than 12 values (one-vs-rest). Source: `report/evidence/differential_seed1.txt`.

A test that never fails proves little, so `tests/mutation_test.sh` builds six deliberately wrong copies of dtree, each changing one line of `src/`, and runs the same differential test against each:

| mutant | change | failing comparisons |
|---|---|---|
| majority ties | a majority-class tie goes to the highest class id instead of the lowest | 577 / 1,500 |
| missing-value routing | rows with `?` always go left instead of to the larger branch | 662 / 1,500 |
| no average-gain rule | gain ratio without C4.5's eligibility rule | 383 / 1,500 |
| subset limit 3 | Gini's exhaustive subset search stops at 3 values instead of 12 | 284 / 1,500 |
| unseen-value fallback | an unseen (or missing) value at a multiway node goes to the first branch instead of the node majority | 244 / 1,500 |
| gain-ratio threshold | continuous thresholds chosen by maximum ratio instead of maximum gain | 235 / 1,500 |

Every mutant is caught. The exact source lines changed are in `report/evidence/mutation_results.txt`.

## Agreement with scikit-learn

- **Small continuous datasets** (`tests/compare_sklearn.py`): iris, wine, breast_cancer and three `make_classification` sets, fully grown, Gini matched to `gini` and gain to `entropy`. Both implementations reach 100% training accuracy on all twelve runs. The one notable gap, iris with Gini (6.7 points), comes from different root features; scikit-learn alone ranges from 91.1% to 97.8% over `random_state` 0–9, and dtree's 91.1% is inside that range, consistent with a tie between equally good root splits being broken differently.
- **UCI benchmark data** (`scripts/crosscheck_sklearn.py`, scikit-learn given one-hot categoricals): dtree is never more than 3 points worse in test accuracy. The largest shortfall is 1.34 points (Connect-4, gain against entropy) and the largest gap in dtree's favor is 2.02 points (Connect-4, gain ratio). On Covertype, where both use binary threshold splits, the node counts nearly match: 44,207 against 44,171 for Gini, and 38,891 against 38,885 for gain against entropy. Source: `results/sklearn_crosscheck.csv`.

## Test suite

`make test` runs each suite below against `./dtree` and `./dtree_debug`, with ASan leak checking on and UBSan set to abort on error.

| Suite | What it checks |
|---|---|
| `tests/test_textbook.sh` | Hand-checked numbers for the three examples above (tolerance 0.001), and tree shape. Also: an unseen value falls back to the majority, `--max-depth`, `--min-samples-split`. |
| `tests/run_edge_cases.sh` | Each case in `tests/edge_cases/*/` is run under all three metrics, and the output is diffed against `expected.txt`. The cases: single row, all rows one class, identical attributes with mixed classes, one attribute, a constant attribute, header only (clean error), a test category unseen in training, a continuous column with all values equal, all-zero gain (XOR). `--update` regenerates the expected files; review the diff before committing. |
| `tests/differential.py` | Random datasets (5–60 rows, 1–6 attributes, 2–4 classes). They include categorical (2–5 values, occasionally more than 12) and continuous attributes, ties, `?`, constant columns, duplicate and conflicting rows, unseen test categories, and random `--max-depth`/`--min-samples-split`. `./dtree` must match `tests/reference_tree.py` exactly on the tree, the root scores and the held-out predictions. Failures are saved to `tests/failures/`. Options: `--trials`, `--seed`, `--only`. |
| `tests/reference_tree.py` | An independent pure-Python implementation of the same rules, standard library only. It can also be run as a CLI. |
| `tests/mutation_test.sh` | Not part of `make test`. Builds the six mutants above and runs `differential.py` against each. Every mutant must fail some comparisons; the counts go to `report/evidence/mutation_results.txt`. |
| `tests/compare_sklearn.py` | iris, wine, breast_cancer and three `make_classification` sets, with a stratified 70/30 split (seed 42). Compares against `DecisionTreeClassifier` (`gini`↔`gini`, `gain`↔`entropy`). Flags test-accuracy differences over 3 points and checks them against scikit-learn's own variation across `random_state` 0–9. |

The GPU build has its own suite, `make test-cuda`; see [GPU.md](GPU.md#correctness-make-test-cuda).
