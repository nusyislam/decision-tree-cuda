#!/usr/bin/env bash
# Regenerate report/evidence/: deterministic outputs of the committed binaries and
# scripts that the report quotes (trees, root-score tables, small-data sklearn check,
# differential summary). Timing and memory fields are masked so the files only change
# when the results do.
#   usage: report/make_evidence.sh   (after `make`, and `make data` for the UCI parts)
set -euo pipefail
cd "$(dirname "$0")/.."
E=report/evidence
mkdir -p "$E"
mask() { sed -E 's/ (load_ms|train_ms|predict_ms|predict_test_ms|peak_rss_kb)=[^ ]+/ \1=*/g'; }

for m in gain gainratio gini; do
    ./dtree --train data/examples/buys_computer.csv --metric "$m" --show-root-scores --print-tree | mask > "$E/buys_computer_$m.txt"
    ./dtree --train data/examples/threshold_toy.csv --metric "$m" --show-root-scores --print-tree | mask > "$E/threshold_toy_$m.txt"
done
./dtree --train data/examples/avg_gain_toy.csv --metric gainratio --show-root-scores | mask > "$E/avg_gain_toy_gainratio.txt"

if [ -f data/processed/mushroom.train.csv ]; then
    for m in gain gainratio gini; do
        scripts/tree_top.sh 3 ./dtree --train data/processed/mushroom.train.csv --metric "$m" > "$E/mushroom_top3_$m.txt"
    done
    ./dtree --train data/processed/covertype_50k.train.csv --metric gainratio --show-root-scores \
        | grep -E '^(Root|  |root_)' > "$E/covertype_50k_gainratio_root_scores.txt"
fi

PY=.venv/bin/python
"$PY" tests/compare_sklearn.py --bin ./dtree > "$E/compare_sklearn_small.txt" || true
"$PY" tests/differential.py --bin ./dtree --trials 500 --seed 1 > "$E/differential_seed1.txt"
echo "evidence written to $E/"
ls "$E"
