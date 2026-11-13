#!/usr/bin/env bash
# Validate dtree against hand-checked values.
#   usage: tests/test_textbook.sh [path/to/dtree]
# Compares the full-precision `root_score` lines printed by --show-root-scores
# against expected values with tolerance 0.001.
set -u
BIN=${1:-./dtree}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BC="$ROOT/data/examples/buys_computer.csv"
TOY="$ROOT/data/examples/threshold_toy.csv"
AVG="$ROOT/data/examples/avg_gain_toy.csv"
TOL=0.001
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FAIL  %s\n' "$1"; }

# run NAME ARGS...: run the binary, capture stdout+stderr, fail on non-zero exit
# or any sanitizer report.
run() {
    local name=$1; shift
    "$BIN" "$@" >"$TMP/$name.out" 2>"$TMP/$name.err"
    local rc=$?
    if [ $rc -ne 0 ]; then
        bad "$name: exit code $rc"; cat "$TMP/$name.err"
    elif grep -qE 'AddressSanitizer|LeakSanitizer|runtime error:' "$TMP/$name.err"; then
        bad "$name: sanitizer report"; cat "$TMP/$name.err"
    fi
}

# field FILE ATTR KEY -> value of KEY= on the root_score line for ATTR
field() {
    grep "^root_score .* attr=$2 " "$1" | sed -n "s/.* $3=\([^ ]*\).*/\1/p"
}

# check LABEL ACTUAL EXPECTED
check() {
    local label=$1 actual=$2 expected=$3
    if [ -z "$actual" ]; then bad "$label: no value printed"; return; fi
    if awk -v a="$actual" -v e="$expected" -v t="$TOL" 'BEGIN { d = a - e; if (d < 0) d = -d; exit !(d <= t) }'; then
        ok "$label = $actual (expected $expected)"
    else
        bad "$label = $actual (expected $expected +/- $TOL)"
    fi
}

# check_str LABEL ACTUAL EXPECTED
check_str() {
    if [ "$2" = "$3" ]; then ok "$1 = $2"; else bad "$1 = '$2' (expected '$3')"; fi
}

root_imp() { sed -n 's/^root_impurity .* value=\([^ ]*\).*/\1/p' "$1"; }
root_best() { sed -n 's/^root_best .* attr=\([^ ]*\).*/\1/p' "$1"; }
summary() { sed -n "s/^SUMMARY .* $2=\([^ ]*\).*/\1/p" "$1"; }

echo "== $BIN"

# ---------------- Han, Kamber & Pei Table 8.1, information gain ----------------
echo "-- buys_computer, gain"
run bc_gain --train "$BC" --metric gain --show-root-scores --print-tree
F="$TMP/bc_gain.out"
check "Info(D)" "$(root_imp "$F")" 0.940
check "Gain(age)" "$(field "$F" age gain)" 0.246
check "Gain(income)" "$(field "$F" income gain)" 0.029
check "Gain(student)" "$(field "$F" student gain)" 0.151
check "Gain(credit_rating)" "$(field "$F" credit_rating gain)" 0.048
check_str "root attribute" "$(root_best "$F")" age
# Book's Figure 8.5 tree: age at root; youth->student, middle_aged->yes, senior->credit_rating.
check_str "tree shape nodes/leaves/depth" \
    "$(summary "$F" nodes)/$(summary "$F" leaves)/$(summary "$F" depth)" "8/5/2"
check_str "train accuracy" "$(summary "$F" train_acc)" 1.000000

# ---------------- gain ratio ----------------
echo "-- buys_computer, gainratio"
run bc_gr --train "$BC" --metric gainratio --show-root-scores --print-tree
F="$TMP/bc_gr.out"
check "SplitInfo(income)" "$(field "$F" income split_info)" 1.557
check "GainRatio(income)" "$(field "$F" income score)" 0.019
check_str "root attribute" "$(root_best "$F")" age

# ---------------- Gini index ----------------
echo "-- buys_computer, gini"
run bc_gini --train "$BC" --metric gini --show-root-scores --print-tree
F="$TMP/bc_gini.out"
check "Gini(D)" "$(root_imp "$F")" 0.459
check "Gini_income{low,medium}|{high}" "$(field "$F" income child_impurity)" 0.443
check_str "best income split" "$(grep 'attr=income ' "$F" | sed -n 's/.*split="\(.*\)"/\1/p')" "{high} | {low,medium}"
check "Gini_age{youth,senior}|{middle_aged}" "$(field "$F" age child_impurity)" 0.357
check_str "best age split" "$(grep 'attr=age ' "$F" | sed -n 's/.*split="\(.*\)"/\1/p')" "{middle_aged} | {senior,youth}"
check "Gini_student" "$(field "$F" student child_impurity)" 0.367
check "Gini_credit_rating" "$(field "$F" credit_rating child_impurity)" 0.429
check_str "root attribute" "$(root_best "$F")" age
check_str "train accuracy" "$(summary "$F" train_acc)" 1.000000

# ---------------- continuous toy example (hand-computed, see README) ----------------
echo "-- threshold_toy (continuous)"
run toy_gain --train "$TOY" --metric gain --show-root-scores
F="$TMP/toy_gain.out"
check "gain: Info(D)" "$(root_imp "$F")" 0.954
check "gain: threshold" "$(grep 'attr=x ' "$F" | sed -n 's/.*split="x <= \(.*\)"/\1/p')" 4.5
check "gain: Gain(x<=4.5)" "$(field "$F" x gain)" 0.549

run toy_gr --train "$TOY" --metric gainratio --show-root-scores
F="$TMP/toy_gr.out"
# C4.5: threshold chosen by gain (4.5), ratio computed there. (Maximizing the ratio
# itself would pick 2.5 with GainRatio 0.576; see README.)
check "gainratio: threshold" "$(grep 'attr=x ' "$F" | sed -n 's/.*split="x <= \(.*\)"/\1/p')" 4.5
check "gainratio: SplitInfo(x<=4.5)" "$(field "$F" x split_info)" 1.000
check "gainratio: GainRatio(x<=4.5)" "$(field "$F" x score)" 0.549

run toy_gini --train "$TOY" --metric gini --show-root-scores
F="$TMP/toy_gini.out"
check "gini: Gini(D)" "$(root_imp "$F")" 0.469
check "gini: threshold" "$(grep 'attr=x ' "$F" | sed -n 's/.*split="x <= \(.*\)"/\1/p')" 4.5
check "gini: Gini_A(x<=4.5)" "$(field "$F" x child_impurity)" 0.1875

# ---------------- average-gain constraint (hand-computed, see README) ----------------
echo "-- avg_gain_toy (gain ratio average-gain constraint)"
run avg --train "$AVG" --metric gainratio --show-root-scores
F="$TMP/avg.out"
check "Gain(code)" "$(field "$F" code gain)" 1.000
check "GainRatio(code)" "$(field "$F" code score)" 0.333
check "Gain(flag)" "$(field "$F" flag gain)" 0.311
check "GainRatio(flag)" "$(field "$F" flag score)" 0.384
check_str "flag ineligible (gain < average 0.656)" "$(field "$F" flag eligible)" 0
check_str "root attribute (code, despite lower ratio)" "$(root_best "$F")" code

# ---------------- behaviour checks ----------------
echo "-- behaviour"
# Unseen category at a multiway node falls back to that node's majority class.
# Root (age) majority is yes (9 vs 5); age=teen was never seen in training.
cat >"$TMP/unseen.csv" <<'EOF'
age,income,student,credit_rating,buys_computer
teen,high,no,fair,yes
youth,high,no,fair,no
EOF
run unseen --train "$BC" --test "$TMP/unseen.csv" --metric gain --predictions "$TMP/pred.csv"
check_str "unseen value -> node majority" "$(sed -n '2p;3p' "$TMP/pred.csv" | tr '\n' ' ')" "0,yes,yes 1,no,no "
check_str "test accuracy" "$(summary "$TMP/unseen.out" test_acc)" 1.000000

run depth1 --train "$BC" --metric gini --max-depth 1
check_str "--max-depth 1 -> depth" "$(summary "$TMP/depth1.out" depth)" 1
run mss --train "$BC" --metric gain --min-samples-split 15
check_str "--min-samples-split 15 -> single leaf" "$(summary "$TMP/mss.out" nodes)" 1

echo "== $BIN: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
