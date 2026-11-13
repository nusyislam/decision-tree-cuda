#!/usr/bin/env bash
# Print the top N levels of a dtree tree (default 3). Internal nodes whose
# children are hidden are marked with " ...".
#   usage: scripts/tree_top.sh N ./dtree --train f.csv --metric gain [other dtree args]
set -euo pipefail
N=$1; shift
"$@" --print-tree | awk -v N="$N" '
  /^SUMMARY/ { next }
  /^Decision tree/ { print; next }
  /^root/ { print; next }
  {
    match($0, /^([|` ]   )*/); d = RLENGTH / 4 + 1          # branch depth (1 = child of root)
    if (d > N) next
    line = $0
    if (d == N && line !~ / => /) line = line " ..."
    print line
  }'
