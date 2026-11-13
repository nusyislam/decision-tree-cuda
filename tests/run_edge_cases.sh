#!/usr/bin/env bash
# Run every case in tests/edge_cases/<case>/ under all three metrics and diff the
# output against <case>/expected.txt.
#   usage: tests/run_edge_cases.sh [path/to/dtree] [--update]
#   EXTRA_ARGS="..." adds arguments to every run (e.g. --gpu-min-rows 1 for dtree_cuda).
# The GPU build's extra output (the "GPU ..." line and the SUMMARY fields after
# peak_rss_kb) is removed, so both builds are checked against the same expected.txt.
# Each case directory has train.csv and optionally test.csv. The run uses
# --print-tree and --show-root-scores (plus --test/--predictions when test.csv exists).
# Timing and memory fields in the SUMMARY line are masked. --update rewrites
# expected.txt; review the diff before committing it.
set -u
BIN=$(realpath "${1:-./dtree}")
UPDATE=0
[ "${2:-}" = "--update" ] && UPDATE=1
DIR=$(cd "$(dirname "$0")/edge_cases" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
echo "== edge cases: $BIN"
for case_dir in "$DIR"/*/; do
    name=$(basename "$case_dir")
    actual="$TMP/$name.txt"
    : >"$actual"
    for m in gain gainratio gini; do
        args=(--train train.csv --metric "$m" --print-tree --show-root-scores ${EXTRA_ARGS:-})
        [ -f "$case_dir/test.csv" ] && args+=(--test test.csv --predictions "$TMP/pred.csv")
        rm -f "$TMP/pred.csv"
        {
            echo "### metric=$m"
            (cd "$case_dir" && "$BIN" "${args[@]}" 2>&1)
            echo "exit=$?"
            [ -f "$TMP/pred.csv" ] && { echo "predictions:"; cat "$TMP/pred.csv"; }
        } | sed -E 's/load_ms=[0-9.]+/load_ms=*/; s/train_ms=[0-9.]+/train_ms=*/; s/predict_ms=[0-9.]+/predict_ms=*/; s/predict_test_ms=[0-9.]+/predict_test_ms=*/; s/peak_rss_kb=[0-9-]+.*/peak_rss_kb=*/; /^GPU name=/d' >>"$actual"
    done
    if [ $UPDATE -eq 1 ]; then
        cp "$actual" "$case_dir/expected.txt"
        echo "  updated $name"
    elif diff -u "$case_dir/expected.txt" "$actual" >"$TMP/diff"; then
        pass=$((pass + 1)); echo "  ok    $name"
    else
        fail=$((fail + 1)); echo "  FAIL  $name"; cat "$TMP/diff"
    fi
done
echo "== edge cases: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
