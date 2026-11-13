#!/usr/bin/env bash
# Regenerate report/evidence/: deterministic outputs of the committed binaries and
# scripts that the report quotes (trees, root-score tables, small-data sklearn check,
# differential summary). Timing and memory fields are masked so the files only change
# when the results do.
#   usage: report/make_evidence.sh   (after `make`, and `make data` for the UCI parts)
#   SKIP_TESTS=1 skips the mutation test and the `make test` summary.
#   test_cuda_summary.txt is not written here: it is the summary block of `make test-cuda`
#   (needs nvcc and a GPU).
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

# UCI code legends for the attributes in the Mushroom trees (data/raw is git-ignored)
if [ -f data/raw/agaricus-lepiota.names ]; then
    python3 -I - data/raw/agaricus-lepiota.names > "$E/mushroom_legend.txt" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
block = text[text.index("7. Attribute Information"):text.index("8. Missing Attribute Values")]
print("# from data/raw/agaricus-lepiota.names, section 7 (downloaded by scripts/download_data.sh)")
print(re.search(r"\(classes: [^)]*\)", block).group(0))
want = ["odor", "spore-print-color", "habitat", "gill-size", "stalk-color-below-ring"]
for m in re.finditer(r"^\s*\d+\. ([a-z?-]+):\s+(.*?)(?=^\s*\d+\. |\Z)", block, re.M | re.S):
    if m.group(1) in want:
        print(f"{m.group(1)}: " + " ".join(m.group(2).split()))
EOF
fi

PY=.venv/bin/python
if [ -f data/processed/connect4.train.csv ] && [ -f data/processed/adult.train.csv ]; then
    "$PY" scripts/training_error_analysis.py --bin ./dtree > "$E/training_error_analysis.txt"
fi
if [ -f data/processed/covertype.csv ]; then
    "$PY" scripts/covertype_dependence.py > "$E/covertype_dependence.txt"
fi

"$PY" tests/compare_sklearn.py --bin ./dtree | sed -E 's#  +[0-9.]+/ *[0-9.]+ *$#  (time masked)#' > "$E/compare_sklearn_small.txt" || true
"$PY" tests/differential.py --bin ./dtree --trials 500 --seed 1 > "$E/differential_seed1.txt"
# Slower parts; SKIP_TESTS=1 skips them.
if [ "${SKIP_TESTS:-0}" != 1 ]; then
    bash tests/mutation_test.sh "$E/mutation_results.txt"
    # make test: keep the per-suite result lines (the full log has timing columns)
    log=$(mktemp)
    make test > "$log" 2>&1 || true
    grep -E '^################|^== .*(passed|failed)|^differential:|^  coverage:|^compare_sklearn:|^NOTE|^make test:' "$log" \
        | sed -E "s#$(pwd)/#./#g" > "$E/make_test_summary.txt"
    rm -f "$log"
fi
echo "evidence written to $E/"
ls "$E"
