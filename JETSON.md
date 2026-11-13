# Running dtree_cuda on a Jetson Orin Nano

These steps build and test the GPU version on a Jetson Orin Nano (8 GB of memory shared by the CPU and GPU, ARM64), run the CPU vs GPU benchmark, and push the results back on a branch. They were written for JetPack 5.1.x (L4T 35, CUDA 11.4, Ubuntu 20.04, gcc 9, Python 3.8) and also apply to JetPack 6 (CUDA 12.x, Ubuntu 22.04).

The Jetson needs nothing beyond JetPack itself. `make test-cuda` and `make bench-gpu` use only the Python standard library, and the CUDA code avoids features newer than CUDA 11.4.

## 1. Prepare the board

```bash
# Maximum performance and fixed clocks, so timings are repeatable.
sudo nvpmodel -m 0          # MAXN (check the mode list with: sudo nvpmodel -q --verbose)
sudo jetson_clocks

# nvcc is not on PATH by default on JetPack.
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version              # expect: release 11.4 (JetPack 5) or 12.x (JetPack 6)
sudo apt-get install -y git make g++ python3   # usually present already
```

`bench_gpu.py` records the power mode in `results/machine_<hostname>.txt`.

## 2. Clone and build

```bash
git clone git@github.com:nusyislam/dtree.git     # or the https URL
cd dtree
make dtree dtree_debug      # CPU builds (needed as the reference)
make cuda                   # GPU build -> ./dtree_cuda
```

`make cuda` prints which nvcc host compiler and architecture it chose, for example `nvcc host compiler: /usr/bin/g++-9 (9.4.0); arch flags: -arch=sm_87`.
- **Host compiler:** `scripts/find_nvcc_host.sh` tries `g++-14` down to `g++-9`, then `g++`, and keeps the first one nvcc accepts. On a Jetson that is normally the system g++.
- **Architecture:** `scripts/cuda_arch.sh` asks the GPU for its compute capability (8.7 on Orin).
- **Overrides:** `make cuda NVCC_HOST=g++-9 CUDA_ARCH=-arch=sm_87` (or `NVCC=/usr/local/cuda/bin/nvcc`).

## 3. Get the data

**Recommended: copy the processed data from the PC.** That guarantees the same splits as the PC's results. It is about 400 MB:

```bash
# on the Jetson, from the repo root:
rsync -av --progress <user>@<pc>:dtree/data/processed/ data/processed/
```

**Alternatively, build the data on the Jetson.** This needs network access plus pandas and scikit-learn. The versions pinned in `requirements.txt` may have no wheels for Python 3.8 on ARM, so install unpinned versions into a venv:

```bash
python3 -m venv .venv && .venv/bin/pip install numpy pandas scikit-learn && touch .venv/.installed
make data
```

Different library versions can produce different stratified splits. If you go this way, compare CPU vs GPU *on the Jetson*, which is still valid, but not absolute accuracies against the PC.

## 4. Test

```bash
make test-cuda              # TRIALS=200 make test-cuda for a faster run
```

This runs textbook checks, all edge cases, the differential suite against the Python reference, byte-identity with `./dtree` on every dataset/metric/depth in `results/sanity.csv`, and compute-sanitizer memcheck. Each runs in three GPU modes: default, all-GPU (`--gpu-min-rows 1`) and minimum memory (`--gpu-mem-mb min`, one node per batch). It ends with `test-cuda: ALL PASSED`. The differential part starts thousands of short CUDA processes, so expect 10 to 20 minutes on the Orin Nano.

## 5. Benchmark

```bash
make bench-gpu              # writes results/gpu_<host>.csv, gpu_minrows_<host>.csv, machine_<host>.txt
```

The benchmark is serial, with 3 runs per configuration (medians). Datasets missing from `data/processed/` are skipped. Pass options through `BENCH_GPU_ARGS`, for example `make bench-gpu BENCH_GPU_ARGS="--runs 1 --skip-sweep"`.

### If full covertype does not fit in memory

CPU and GPU share the 8 GB. Full covertype needs about 0.5 GB of host memory per process plus about 0.2–0.4 GB of GPU allocations at the default `--gpu-min-rows`. That should fit, but the desktop and other processes also use memory. In order of preference:

1. **Free memory:** close the desktop (`sudo systemctl isolate multi-user.target`) and other processes, then retry.
2. **Lower the GPU budget:** `./dtree_cuda --gpu-mem-mb 512 ...`. The level's nodes are then processed in more batches. Results are identical; it is only slower. `--gpu-mem-mb min` is the smallest possible budget (one node per batch).
3. **Add swap** (timings with swapping are not meaningful; note it if you do this):
   `sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile`
4. **Skip the largest sizes:**
   `make bench-gpu BENCH_GPU_ARGS="--datasets mushroom,chess,connect4,adult,covertype_50k,covertype_200k"`.
   In the scaling section, any size that fails is recorded with its error in the CSV, and the run continues.

Write down in the report which of these you used.

## 6. Push the results back on a branch

```bash
git checkout -b results-$(hostname)
git add results/gpu_$(hostname).csv results/gpu_minrows_$(hostname).csv results/machine_$(hostname).txt
git commit -m "GPU benchmark results from $(hostname)"
git push -u origin results-$(hostname)
```

Pushing needs GitHub credentials on the Jetson: an SSH key added to your account, or HTTPS with a personal access token. Then on the PC:

```bash
git fetch origin
git checkout main
git checkout origin/results-<jetson-hostname> -- results/
make plots      # adds results/figures/gpu_*_<jetson-hostname>.* and the cross-machine chart gpu_machines.*
```
