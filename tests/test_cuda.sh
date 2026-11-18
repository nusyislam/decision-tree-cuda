#!/usr/bin/env bash
# Correctness suite for the GPU build.
#   usage: tests/test_cuda.sh [./dtree_cuda] [./dtree]
# Every check runs in three GPU modes:
#   default               hybrid, default --gpu-min-rows, default memory budget
#   all-gpu               --gpu-min-rows 1: every non-leaf node's histogram on the GPU
#   all-gpu+min-memory    --gpu-min-rows 1 --gpu-mem-mb min: one node per batch (max batching)
# plus the CPU build's level-wise driver (./dtree --levelwise), which runs the same
# hybrid code path with CPU histograms.
set -u
CUDA=${1:-./dtree_cuda}
CPU=${2:-./dtree}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY=python3
TRIALS=${TRIALS:-500}
fail=0
results=()
record() { results+=("$(printf '%-6s %s' "$1" "$2")"); [ "$1" = FAIL ] && fail=1; return 0; }

MODES=("default|" "all-gpu|--gpu-min-rows 1" "all-gpu+min-memory|--gpu-min-rows 1 --gpu-mem-mb min")

echo "== GPU: $("$CUDA" --train "$ROOT/data/examples/buys_computer.csv" --metric gain | grep '^GPU')"

# 1. textbook examples (numbers, tree shape, behaviour checks); test_textbook.sh takes
#    no extra args, so wrap the binary.
for m in "${MODES[@]}"; do
    name=${m%%|*}; extra=${m#*|}
    wrap=$(mktemp)
    printf '#!/usr/bin/env bash\nexec %q "$@" %s\n' "$(realpath "$CUDA")" "$extra" > "$wrap"
    chmod +x "$wrap"
    out=$(bash "$ROOT/tests/test_textbook.sh" "$wrap" | tail -1)
    rm -f "$wrap"
    echo "$out" | grep -q ', 0 failed' && record PASS "textbook [$name]: $out" || record FAIL "textbook [$name]: $out"
done

# 2. edge cases (same expected.txt as the CPU build)
for m in "${MODES[@]}"; do
    name=${m%%|*}; extra=${m#*|}
    out=$(EXTRA_ARGS="$extra" bash "$ROOT/tests/run_edge_cases.sh" "$CUDA")
    last=$(echo "$out" | tail -1)
    echo "$last" | grep -q ', 0 failed' && record PASS "edge cases [$name]: $last" || { echo "$out"; record FAIL "edge cases [$name]: $last"; }
done
out=$(EXTRA_ARGS="--levelwise --gpu-min-rows 1 --levelwise-batch 1" bash "$ROOT/tests/run_edge_cases.sh" "$CPU" | tail -1)
echo "$out" | grep -q ', 0 failed' && record PASS "edge cases [dtree --levelwise]: $out" || record FAIL "edge cases [dtree --levelwise]: $out"

# 2b. the shared host code of the hybrid path under ASan/UBSan (dtree_debug --levelwise)
DEBUG="$(dirname "$CPU")/dtree_debug"
if [ -x "$DEBUG" ]; then
    out=$(ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 EXTRA_ARGS="--levelwise --gpu-min-rows 1 --levelwise-batch 3" \
          bash "$ROOT/tests/run_edge_cases.sh" "$DEBUG" | tail -1)
    echo "$out" | grep -q ', 0 failed' && record PASS "edge cases [dtree_debug --levelwise, ASan/UBSan]: $out" \
                                       || record FAIL "edge cases [dtree_debug --levelwise, ASan/UBSan]: $out"
    asan_fail=0
    for f in "$ROOT"/data/examples/*.csv "$ROOT"/data/processed/{mushroom,chess,adult,connect4}.train.csv; do
        [ -f "$f" ] || continue
        for m in gain gainratio gini; do
            ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 "$DEBUG" --train "$f" --metric "$m" --levelwise \
                --gpu-min-rows 1 --levelwise-batch 3 >/dev/null 2>&1 || { asan_fail=1; echo "ASan failure: $f $m"; }
        done
    done
    [ $asan_fail -eq 0 ] && record PASS "ASan/UBSan dtree_debug --levelwise on examples + datasets: clean" \
                         || record FAIL "ASan/UBSan dtree_debug --levelwise: failures"
else
    record SKIP "dtree_debug not built: no ASan run of the level-wise path"
fi

# 3. differential vs the independent Python reference
for m in "${MODES[@]}"; do
    name=${m%%|*}; extra=${m#*|}
    out=$("$PY" "$ROOT/tests/differential.py" --bin "$CUDA" --trials "$TRIALS" --extra-args "$extra" | head -1)
    echo "$out" | grep -q 'failures=0' && record PASS "differential [$name]: $out" || record FAIL "differential [$name]: $out"
done

# 4. byte-identical trees and predictions vs ./dtree on every sanity configuration
if [ -f "$ROOT/results/sanity.csv" ] && ls "$ROOT"/data/processed/*.train.csv >/dev/null 2>&1; then
    for m in "${MODES[@]}"; do
        name=${m%%|*}; extra=${m#*|}
        out=$("$PY" "$ROOT/tests/cuda_identity.py" --bin "$CUDA" --ref "$CPU" --extra-args "$extra" --label "$name")
        echo "$out" | grep DIFFERENT
        last=$(echo "$out" | tail -1)
        echo "$last" | grep -qE ': ([0-9]+)/\1 ' && record PASS "$last" || record FAIL "$last"
    done
    out=$("$PY" "$ROOT/tests/cuda_identity.py" --bin "$CPU" --ref "$CPU" --extra-args "--levelwise --gpu-min-rows 1" --label "dtree --levelwise --gpu-min-rows 1" | tail -1)
    echo "$out" | grep -qE ': ([0-9]+)/\1 ' && record PASS "$out" || record FAIL "$out"
else
    record SKIP "identity on datasets: data/processed or results/sanity.csv missing (run make data)"
fi

# 5. compute-sanitizer memcheck on a small mixed dataset (if the tool exists)
if command -v compute-sanitizer >/dev/null 2>&1; then
    f="$ROOT/data/processed/adult.train.csv"
    [ -f "$f" ] || f="$ROOT/data/examples/buys_computer.csv"
    out=$(compute-sanitizer --tool memcheck --error-exitcode 9 "$CUDA" --train "$f" --metric gini --gpu-min-rows 1 2>&1)
    rc=$?
    summary=$(echo "$out" | grep -E 'ERROR SUMMARY' | tail -1)
    if echo "$out" | grep -qE 'Device not supported|Failed to initialize WDDM|debugger interface|GPU debugging features are disabled'; then
        # e.g. WSL2, or Jetson ("GPU debugging features are disabled"): the sanitizer cannot
        # attach to the GPU at all (not a memory error)
        record SKIP "compute-sanitizer cannot run on this system: $(echo "$out" | grep -m1 -oE 'Error: [^.]*' )"
    elif [ $rc -eq 0 ]; then
        record PASS "compute-sanitizer memcheck ($(basename "$f"), all-gpu): $summary"
    else
        echo "$out" | tail -20; record FAIL "compute-sanitizer memcheck: rc=$rc $summary"
    fi
else
    record SKIP "compute-sanitizer not installed"
fi

echo
echo "== test-cuda summary"
printf '  %s\n' "${results[@]}"
[ $fail -eq 0 ] && echo "test-cuda: ALL PASSED" || echo "test-cuda: FAILURES"
exit $fail
