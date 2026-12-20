# GPU build (`dtree_cuda`)

`dtree_cuda` moves histogram building and prediction to an NVIDIA GPU while producing byte-identical trees and predictions to the CPU build. It was tested on a desktop RTX 4070 and on a Jetson Orin Nano. Section 7 of the [report](../report/report.pdf) has the full results; [JETSON.md](../JETSON.md) has the step-by-step instructions used on the Jetson.

Back to the [README](../README.md).

```
make cuda          # ./dtree_cuda (needs nvcc; the CPU targets and make test never do)
make test-cuda     # correctness suite, see below
make bench-gpu     # results/gpu_<host>.csv, gpu_minrows_<host>.csv, machine_<host>.txt
```

## Building

The `.cpp` files, including all split scoring, are compiled by `$(CXX)` exactly as for `./dtree`. Only `src/gpu_split.cu` and `src/gpu_predict.cu` go through nvcc, and linking is done with `$(CXX)`.
- **Host compiler:** `scripts/find_nvcc_host.sh` picks the first host compiler nvcc accepts. On the development PC, nvcc 12.4 rejects the default g++ 15 ("gcc versions later than 13 are not supported"), so it uses **g++-13**. Ubuntu's packaged `/usr/bin/nvcc` also has a wrapper `g++` that silently picks g++-13, which is why the script tries versioned names first.
- **Architecture:** `scripts/cuda_arch.sh` reads the GPU's compute capability (sm_89 on the RTX 4070, sm_87 on Jetson Orin).
- **Portability:** the CUDA code uses nothing newer than CUDA 11.4 (JetPack 5): int `atomicAdd`, shared memory, events and `cudaMemcpy2D`.
- **FMA:** all host code is built with `-ffp-contract=off`, so ARM and x86 produce bit-identical scores. On default x86-64 the flag changes nothing; the identity check against `v0-baseline` still gives 42/42.

## Design

- **Kernel 1 (histograms).** The tree grows level by level (`DecisionTree::fit_levelwise`). For the current level's nodes with ≥ `--gpu-min-rows` rows (default 512), the GPU builds integer class histograms per (node, attribute, bin), using `HistLayout`: value rank or missing bin for continuous attributes, category id for categorical ones.
  - Resident on the GPU for the whole run: the training data's bin codes (uint16 when every attribute has < 65,536 bins) and labels.
  - The row index array is uploaded once per level.
  - One block handles a 2,048-row chunk of one node for one attribute. Attributes with bins × classes ≤ 4,096 count in shared memory; larger ones use global atomics, in a separate launch so they don't reserve shared memory.
  - Counts are integers, so they're exact. The histograms come back to the host, and `SplitFinder::evaluate_hist` scores them with the same candidate order, `score_partition` code and tie-breaking as the CPU build.
  - Nodes below the cutoff grow their whole subtree on the CPU (`grow_subtree`, the same code as `fit`). A node's split depends only on its rows, depth and the categorical attributes used on its path, so the tree is identical. Only internal node numbering differs, and nothing printed or predicted depends on it.
- **Memory budget.** `--gpu-mem-mb N` is the budget for all of dtree_cuda's device allocations. The default is half the free memory; `min` means the smallest budget that works, i.e. one node per batch. Each level's nodes are processed in batches that fit; prediction processes rows in chunks that fit.
- **Kernel 2 (prediction).** The tree is flattened into arrays and each thread walks one row, with the same `v <= t` comparisons and NaN and unseen-category rules as `predict_row`.
- **Scoring stays on the CPU.** This is deliberate: it guarantees byte-identical results.

## SUMMARY fields of dtree_cuda

In addition to the CPU build's fields:
- `gpu_init_ms`: context creation.
- `transfer_ms`: building and uploading the codes and labels, excluded from `train_ms`.
- `train_ms` = `cpu_rank_ms + hist_ms + cpu_score_ms + cpu_small_ms + cpu_other_ms`, where `hist_ms` = `hist_kernel_ms + hist_d2h_ms + idx_h2d_ms + hist_other_ms` (memset and launch/sync).
- Counts: `levels`, `batches`, `gpu_nodes`, `cpu_subtrees`.
- Memory: `gpu_mem_budget_mb`, `gpu_peak_mb` (dtree_cuda's own allocations, excluding the context).
- A `GPU name=... cc=... mem_total_mb=...` line comes before SUMMARY.
- `predict_ms` covers GPU prediction including uploads.

## Correctness (`make test-cuda`)

Each check below runs in three modes: default; `--gpu-min-rows 1` (every non-leaf node on the GPU); and `--gpu-min-rows 1 --gpu-mem-mb min` (one node per batch).
- textbook tests, all edge cases, and the differential suite against the Python reference;
- byte-identical trees and test/train predictions against `./dtree` on all 42 `results/sanity.csv` configurations;
- the CPU build's `--levelwise` mode (same driver, CPU histograms), including under ASan/UBSan;
- compute-sanitizer memcheck.

Every functional check passed in every mode on both the RTX 4070 and the Jetson, and all 63 CPU/GPU benchmark run pairs on each machine reported identical node counts, leaf counts, depth and accuracies. compute-sanitizer could not run on either machine: it cannot attach to the GPU under WSL2, and on the Jetson it reported "GPU debugging features are disabled". `tests/test_cuda.sh` reports both cases as SKIP. Device memory errors were therefore checked only indirectly, through the identity and differential tests.

## Results

Gini, fully grown, 70/30 split, median of 3 runs. End-to-end means everything after loading the CSVs: CPU training plus prediction, against GPU context creation, upload, training and prediction.

**RTX 4070** (i7-14700K host; `results/gpu_BLACK-OUT.csv`):

| dataset | CPU train ms | GPU train ms | speedup | end-to-end speedup | GPU init + upload ms | GPU memory MB |
|---|---|---|---|---|---|---|
| mushroom | 1.0 | 2.7 | 0.38 | 0.008 | 131.5 + 1.3 | 0.5 |
| chess | 0.7 | 2.7 | 0.26 | 0.006 | 133.4 + 1.3 | 0.3 |
| connect4 | 90.7 | 65.2 | 1.39 | 0.52 | 117.5 + 4.6 | 8.6 |
| adult | 62.9 | 66.1 | 0.95 | 0.35 | 121.8 + 4.0 | 11.9 |
| covertype_50k | 144.4 | 136.4 | 1.06 | 0.52 | 133.8 + 10.8 | 27.7 |
| covertype_200k | 680.2 | 467.8 | 1.45 | 1.08 | 123.2 + 47.3 | 125.7 |
| covertype | 2,281.3 | 1,148.0 | **1.99** | 1.65 | 143.2 + 117.8 | 380.9 |

On full Covertype the training speedup is 1.84× for gain and 2.08× for gain ratio when fully grown. At depth 10 it is 3.14× for gain, 2.53× for gain ratio and 3.19× for Gini.

**Jetson Orin Nano** (Cortex-A78AE CPU, 25W mode; `results/gpu_jetson-cad06.csv`):

| dataset | CPU train ms | GPU train ms | speedup | end-to-end speedup | GPU init + upload ms | GPU memory MB |
|---|---|---|---|---|---|---|
| mushroom | 3.8 | 5.8 | 0.66 | 0.042 | 86.4 + 2.3 | 0.5 |
| chess | 2.5 | 3.9 | 0.64 | 0.029 | 86.2 + 1.3 | 0.3 |
| connect4 | 492.5 | 358.3 | 1.37 | 1.16 | 89.5 + 14.3 | 8.6 |
| adult | 277.1 | 278.5 | 0.995 | 0.78 | 92.6 + 6.0 | 11.9 |
| covertype_50k | 717.7 | 622.5 | 1.15 | 1.00 | 91.5 + 16.6 | 27.7 |
| covertype_200k | 3,589.2 | 1,984.5 | 1.81 | 1.71 | 91.7 + 58.9 | 125.7 |
| covertype | 11,895.2 | 4,745.6 | **2.51** | 2.40 | 89.6 + 221.5 | 380.9 |

On full Covertype the training speedup is 2.32× for gain and 2.49× for gain ratio when fully grown. At depth 10 it is 3.65× for gain, 2.88× for gain ratio and 3.79× for Gini.

![GPU speedup on the RTX 4070](../results/figures/gpu_speedup_BLACK-OUT.png)

## Where the time goes

| component (ms), full Covertype | RTX 4070 | Jetson |
|---|---|---|
| CPU: value ranks | 60.4 | 174.2 |
| GPU: histogram kernels | 13.5 | 354.2 |
| copy: histograms to host | 66.6 | 76.1 |
| copy: row index to GPU | 9.2 | 15.7 |
| GPU: memset, launch, sync | 20.0 | 61.2 |
| CPU: scoring from histograms | 198.1 | 903.2 |
| CPU: small-node subtrees | 690.4 | 2,815.0 |
| CPU: partition and bookkeeping | 83.7 | 344.7 |
| GPU train_ms | 1,148.0 | 4,745.6 |

Gini, fully grown, median of 3 runs per component, so the components do not sum exactly to train_ms.

The histogram kernels are a small part of the time on both machines. Most of the GPU build's time is CPU work: the subtrees below the cutoff and scoring the histograms. GPU context creation takes 106–175 ms on the PC and 82–98 ms on the Jetson (ranges of the per-configuration medians).

![GPU time breakdown on the RTX 4070](../results/figures/gpu_breakdown_BLACK-OUT.png)

## Why the Jetson gains more

The two machines' CPUs differ much more than their transfer costs do. With Gini, fully grown, the Jetson's Cortex-A78AE runs the CPU build 3.6–5.4× slower than the i7-14700K, and 5.21× slower on full Covertype. The GPU build's own CPU parts slow down by a similar factor (scoring 4.56×, small-node subtrees 4.08×). The costs that come with using the GPU grow much less, and context creation even gets faster:
- copying histograms to the host: 66.6 → 76.1 ms (1.14×);
- uploading the row index each level: 9.2 → 15.7 ms (1.71×);
- uploading the training data: 117.8 → 221.5 ms (1.88×);
- context creation: 143.2 → 89.6 ms.

The Orin's histogram kernels are 26× slower than the RTX 4070's (13.5 → 354.2 ms), but they are still only 7.5% of the GPU build's training time. Overall the GPU build slows down 4.13× and the CPU build 5.21×; their ratio, 1.26, is how much larger the speedup is on the Jetson. End-to-end speedup exceeds 1 in 17 of the 42 dataset configurations on the Jetson, against 8 on the PC.

| dataset | CPU build, Jetson ÷ PC time | GPU build, Jetson ÷ PC time | training speedup, PC → Jetson | end-to-end speedup, PC → Jetson |
|---|---|---|---|---|
| mushroom | 3.71 | 2.14 | 0.38 → 0.66 | 0.008 → 0.042 |
| chess | 3.57 | 1.47 | 0.26 → 0.64 | 0.006 → 0.029 |
| connect4 | 5.43 | 5.50 | 1.39 → 1.37 | 0.52 → 1.16 |
| adult | 4.40 | 4.22 | 0.95 → 0.995 | 0.35 → 0.78 |
| covertype_50k | 4.97 | 4.56 | 1.06 → 1.15 | 0.52 → 1.00 |
| covertype_200k | 5.28 | 4.24 | 1.45 → 1.81 | 1.08 → 1.71 |
| covertype | 5.21 | 4.13 | 1.99 → 2.51 | 1.65 → 2.40 |

Gini, fully grown, train_ms ratios of the medians.

## Scaling

Shuffled Covertype subsamples, trained on all rows.

| training rows | 10k | 100k | 581k |
|---|---|---|---|
| RTX 4070: Gini training speedup | 0.94 | 1.31 | 2.16 |
| RTX 4070: Gini end-to-end speedup | 0.22 | 0.89 | 1.85 |
| Jetson: Gini training speedup | 0.97 | 1.58 | 2.84 |
| Jetson: Gini end-to-end speedup | 0.63 | 1.46 | 2.68 |
| GPU memory MB | 6.3 | 87.9 | 549.9 |

End to end, the GPU build breaks even between 100k and 200k rows on the PC (only gain ratio reaches 1.01× at 100k) and between 25k and 50k rows on the Jetson.

![GPU speedup vs rows on the Jetson](../results/figures/gpu_scaling_jetson-cad06.png)

## Choosing `--gpu-min-rows`

RTX 4070, Gini, fully grown, median of 3 (`results/gpu_minrows_BLACK-OUT.csv`):

| min rows | 32 | 128 | **512** | 2048 | 8192 | CPU |
|---|---|---|---|---|---|---|
| covertype (406k) train ms | 1981 | 1261 | **1163** | 1382 | 1678 | 2250 |
| covertype_200k (140k) | 817 | 535 | **476** | 521 | 608 | 714 |

Below 512, too many small nodes go to the GPU. Each covertype histogram is about 0.5 MB, because Elevation and the distance columns have thousands of bins, so the device-to-host copy and the CPU scan of mostly empty bins grow faster than the counting work they save. At min rows = 32, the copy is 377 ms and scoring 663 ms, against a kernel time of about 18 ms. Above 512, more of the tree stays on the slower CPU path. 512 is also best on the Jetson (`results/gpu_minrows_jetson-cad06.csv`), so the default needs no per-machine change.

## Limitations

- **Histograms are dense.** Copying them back and scanning them limits how small the GPU nodes can be. Compacting histograms on the GPU, so only non-empty bins are copied back, is the natural next step. It is not implemented.
- **`transfer_ms` includes allocating the pinned host buffer for histogram downloads.** That buffer is sized for the largest batch, so the cost grows at small cutoffs: 1,508.6 ms with 5,427 MB of GPU memory at `--gpu-min-rows 32` on Covertype (RTX 4070).
- **Host memory.** The GPU build's process uses more host memory: on the RTX 4070, 791 MB against 349 MB peak RSS on full Covertype, and about 104 MB more as fixed overhead on the small datasets.
- **Small datasets.** On both machines the GPU build is slower on the small categorical datasets, in training time as well as end to end. There, context creation dominates and fixed per-level overheads outweigh the little histogram work there is.
