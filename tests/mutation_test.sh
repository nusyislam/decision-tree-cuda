#!/usr/bin/env bash
# Mutation test for the differential suite: builds six deliberately wrong copies of
# dtree, runs tests/differential.py against each, and records how many of the
# comparisons fail. A mutant that passes (0 failures) means the differential test
# cannot see that bug, so the script exits non-zero in that case.
#   usage: tests/mutation_test.sh [out_file]   (default: report/evidence/mutation_results.txt)
#   TRIALS (default 500) and SEED (default 1) are passed to differential.py.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
OUT=${1:-report/evidence/mutation_results.txt}
TRIALS=${TRIALS:-500}
SEED=${SEED:-1}
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
CXX=${CXX:-g++}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# name ~ file ~ original text (must occur exactly once) ~ replacement ~ description
MUTANTS=(
"majority_tie_high~tree.cpp~if (counts[c] > counts[best])~if (counts[c] >= counts[best])~majority-class ties go to the highest class id instead of the lowest"
"missing_always_left~tree.cpp~const bool miss_left = nl >= nr;~const bool miss_left = true;~rows with a missing value always go to the left branch instead of the larger one"
"no_avg_gain_constraint~tree.cpp~(m != Metric::GainRatio || c.gain >= avg - kEps)~(true)~gain ratio without C4.5's average-gain eligibility rule"
"subset_limit_3~tree.h~int max_subset_values = 12;~int max_subset_values = 3;~Gini exhaustive subset search limited to 3 values instead of 12 (one-vs-rest above)"
"unseen_multiway_child0~tree.cpp~if (child < 0) return nd.majority;~if (child < 0) { idx = nd.branch_child[0]; break; }~an unseen or missing value at a multiway node goes to the first branch instead of the node majority"
"gr_threshold_by_ratio~tree.cpp~m == Metric::GainRatio ? Metric::Gain : m~m~gain-ratio thresholds chosen by maximum ratio instead of maximum gain"
)

{
echo "# tests/mutation_test.sh: differential test (tests/differential.py --trials $TRIALS --seed $SEED) against six mutants"
echo "# compiler: $($CXX --version | head -1); flags: -std=c++17 -O2 -ffp-contract=off"
echo "# source commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$OUT.tmp"

survived=0
for spec in "${MUTANTS[@]}"; do
    IFS='~' read -r name file old new desc <<<"$spec"
    mkdir -p "$WORK/$name"
    cp src/*.cpp src/*.h "$WORK/$name/"
    "$PY" - "$WORK/$name/$file" "$old" "$new" <<'EOF'
import sys
p, old, new = sys.argv[1:]
s = open(p).read()
assert s.count(old) == 1, f"{p}: expected exactly one occurrence of {old!r}, found {s.count(old)}"
open(p, "w").write(s.replace(old, new))
EOF
    "$CXX" -std=c++17 -O2 -ffp-contract=off -o "$WORK/$name.bin" "$WORK/$name"/*.cpp
    line=$("$PY" tests/differential.py --bin "$WORK/$name.bin" --trials "$TRIALS" --seed "$SEED" | head -1 || true)
    fails=$(echo "$line" | grep -oE 'failures=[0-9]+' | cut -d= -f2)
    comps=$(echo "$line" | grep -oE 'comparisons=[0-9]+' | cut -d= -f2)
    [ "${fails:-0}" -gt 0 ] && verdict=CAUGHT || { verdict=SURVIVED; survived=1; }
    printf '%-24s %-8s failures=%s/%s  src/%s: %s -> %s  (%s)\n' \
        "$name" "$verdict" "${fails:-?}" "${comps:-?}" "$file" "$old" "$new" "$desc" | tee -a "$OUT.tmp"
done
[ $survived -eq 0 ] && echo "mutation_test: all 6 mutants caught" >> "$OUT.tmp" \
                    || echo "mutation_test: SOME MUTANTS SURVIVED" >> "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
tail -1 "$OUT"
exit $survived
