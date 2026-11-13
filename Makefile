CXX      ?= g++
WARN     := -std=c++17 -Wall -Wextra -Wpedantic -Wshadow
SRCS     := $(wildcard src/*.cpp)
HDRS     := $(wildcard src/*.h)
VENV     := .venv
PY       := $(VENV)/bin/python
BINS     := ./dtree ./dtree_debug
TRIALS   ?= 500
SEED     ?= 1

.PHONY: all test venv data bench plots verify-baseline clean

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
	rm -f dtree dtree_debug
	rm -rf tests/failures
