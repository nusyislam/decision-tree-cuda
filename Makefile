CXX      ?= g++
# -ffp-contract=off: no fused multiply-add in host code, so scores (and therefore
# trees) are bit-identical across x86-64 and ARM (Jetson). No effect on default x86-64.
WARN     := -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -ffp-contract=off
SRCS     := $(wildcard src/*.cpp)
HDRS     := $(wildcard src/*.h)
CU_SRCS  := $(wildcard src/*.cu)
CU_HDRS  := $(wildcard src/*.cuh)

# ---- CUDA build (only evaluated by the cuda targets; CPU targets never need nvcc) ----
NVCC      ?= nvcc
# Host compiler nvcc accepts (the default g++ may be too new); override with NVCC_HOST=...
NVCC_HOST ?= $(shell scripts/find_nvcc_host.sh $(NVCC))
# -arch for GPU 0, e.g. -arch=sm_89 (RTX 4070), -arch=sm_87 (Jetson Orin); override with CUDA_ARCH=...
CUDA_ARCH ?= $(shell scripts/cuda_arch.sh $(NVCC) $(NVCC_HOST))
CUDA_HOME ?= $(abspath $(dir $(shell command -v $(NVCC)))..)
CUDA_LIBDIRS = $(wildcard $(CUDA_HOME)/lib64 $(CUDA_HOME)/targets/*/lib)
NVCCFLAGS  = -std=c++14 -O2 --fmad=false -Xcompiler -O2 $(CUDA_ARCH)
CUDA_OBJ  := build/cuda
comma     := ,
VENV     := .venv
PY       := $(VENV)/bin/python
BINS     := ./dtree ./dtree_debug
TRIALS   ?= 500
SEED     ?= 1

.PHONY: all test venv data bench plots verify-baseline clean cuda test-cuda bench-gpu

all: dtree dtree_debug

dtree: $(SRCS) $(HDRS)
	$(CXX) $(WARN) -O2 -o $@ $(SRCS)

# -fno-sanitize-recover makes any UBSan report abort with a non-zero exit code,
# so tests fail loudly instead of just printing a warning.
dtree_debug: $(SRCS) $(HDRS)
	$(CXX) $(WARN) -g -O0 -fno-omit-frame-pointer -fsanitize=address,undefined \
	    -fno-sanitize-recover=undefined -o $@ $(SRCS)

venv: $(VENV)/.installed
$(VENV)/.installed: requirements.txt
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -q -r requirements.txt
	touch $@

# UCI benchmark data: download (skips existing files) -> data/processed/<name>.csv
# -> 70/30 splits, 5-fold indices, covertype subsamples. data/ is gitignored.
data: $(VENV)/.installed
	bash scripts/download_data.sh
	$(PY) scripts/preprocess.py
	$(PY) scripts/make_splits.py

# The .cpp files are compiled by $(CXX) exactly as for ./dtree (same scoring code);
# only the .cu files go through nvcc with a compatible host compiler. Linking with
# $(CXX) keeps its (newer) libstdc++.
cuda: dtree_cuda

dtree_cuda: $(SRCS) $(HDRS) $(CU_SRCS) $(CU_HDRS)
	@test -n "$(NVCC_HOST)" || { echo "error: no host compiler accepted by $(NVCC); set NVCC_HOST=g++-N" >&2; exit 1; }
	@echo "nvcc: $$($(NVCC) --version | tail -1)"
	@echo "nvcc host compiler: $(NVCC_HOST) ($$($(NVCC_HOST) -dumpfullversion)); arch flags: $(or $(CUDA_ARCH),nvcc default)"
	@mkdir -p $(CUDA_OBJ)
	$(CXX) $(WARN) -O2 -DDTREE_CUDA -c src/main.cpp -o $(CUDA_OBJ)/main.o
	$(CXX) $(WARN) -O2 -c src/dataset.cpp -o $(CUDA_OBJ)/dataset.o
	$(CXX) $(WARN) -O2 -c src/metrics.cpp -o $(CUDA_OBJ)/metrics.o
	$(CXX) $(WARN) -O2 -c src/tree.cpp -o $(CUDA_OBJ)/tree.o
	$(NVCC) $(NVCCFLAGS) -ccbin $(NVCC_HOST) -c src/gpu_split.cu -o $(CUDA_OBJ)/gpu_split.o
	$(NVCC) $(NVCCFLAGS) -ccbin $(NVCC_HOST) -c src/gpu_predict.cu -o $(CUDA_OBJ)/gpu_predict.o
	$(CXX) -o $@ $(CUDA_OBJ)/*.o $(addprefix -L,$(CUDA_LIBDIRS)) $(addprefix -Wl$(comma)-rpath$(comma),$(CUDA_LIBDIRS)) -lcudart

# test-cuda and bench-gpu need only the Python standard library (no venv), so they
# also run on a Jetson where the pinned sklearn/pandas wheels are unavailable.
PYSTD = $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)

test-cuda: dtree dtree_debug dtree_cuda
	bash tests/test_cuda.sh ./dtree_cuda ./dtree

bench-gpu: dtree dtree_cuda
	$(PYSTD) scripts/bench_gpu.py $(BENCH_GPU_ARGS)

# Benchmarks (serial, single-threaded; takes a while, compare_classifiers longest).
bench: dtree $(VENV)/.installed
	$(PY) scripts/run_bench.py all
	$(PY) scripts/compare_classifiers.py

plots: $(VENV)/.installed
	$(PY) scripts/plot.py

# Byte-identical output vs the v0-baseline tag on every sanity configuration, plus timing.
verify-baseline: dtree $(VENV)/.installed
	$(PY) scripts/verify_baseline.py

# Every suite runs against both binaries; all suites run even if one fails, and
# the target fails at the end if any did.
test: export ASAN_OPTIONS = detect_leaks=1:abort_on_error=1
test: export UBSAN_OPTIONS = print_stacktrace=1
test: dtree dtree_debug $(VENV)/.installed
	@fail=0; \
	for b in $(BINS); do \
	    echo; echo "################ $$b"; \
	    bash tests/test_textbook.sh $$b                                       || fail=1; \
	    bash tests/run_edge_cases.sh $$b                                      || fail=1; \
	    $(PY) tests/differential.py --bin $$b --trials $(TRIALS) --seed $(SEED) || fail=1; \
	    $(PY) tests/compare_sklearn.py --bin $$b                              || fail=1; \
	done; \
	echo; if [ $$fail -eq 0 ]; then echo "make test: ALL SUITES PASSED"; else echo "make test: FAILURES (see above)"; fi; \
	exit $$fail

clean:
	rm -f dtree dtree_debug dtree_cuda $(CUDA_OBJ)/*.o
	-rmdir $(CUDA_OBJ) build 2>/dev/null
	rm -rf tests/failures
