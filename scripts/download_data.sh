#!/usr/bin/env bash
# Download the original UCI files into data/raw/. Existing files are skipped.
# Exits non-zero with a clear message if any download fails or looks wrong.
set -euo pipefail
BASE="https://archive.ics.uci.edu/ml/machine-learning-databases"
RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW"

FILES=(
  "mushroom/agaricus-lepiota.data"
  "mushroom/agaricus-lepiota.names"
  "chess/king-rook-vs-king-pawn/kr-vs-kp.data"
  "chess/king-rook-vs-king-pawn/kr-vs-kp.names"
  "connect-4/connect-4.data.Z"
  "connect-4/connect-4.names"
  "adult/adult.data"
  "adult/adult.test"
  "adult/adult.names"
  "covtype/covtype.data.gz"
  "covtype/covtype.info"
)

fetch() {
  local rel=$1 dest="$RAW/$(basename "$1")"
  if [ -s "$dest" ]; then echo "skip     $(basename "$dest") (exists)"; return; fi
  echo "download $BASE/$rel"
  if ! curl -fsSL --retry 3 --max-time 600 -o "$dest.part" "$BASE/$rel"; then
    rm -f "$dest.part"; echo "ERROR: download failed: $BASE/$rel" >&2; exit 1
  fi
  if [ ! -s "$dest.part" ] || head -c 512 "$dest.part" | grep -qi '<html'; then
    rm -f "$dest.part"; echo "ERROR: $rel is empty or an HTML error page" >&2; exit 1
  fi
  mv "$dest.part" "$dest"
}

for f in "${FILES[@]}"; do fetch "$f"; done

# Python has no LZW (.Z) decoder; gzip can read it.
if [ ! -s "$RAW/connect-4.data" ]; then
  echo "decompress connect-4.data.Z"
  gzip -dc "$RAW/connect-4.data.Z" > "$RAW/connect-4.data.part" || { echo "ERROR: cannot decompress connect-4.data.Z" >&2; exit 1; }
  mv "$RAW/connect-4.data.part" "$RAW/connect-4.data"
fi
echo "raw data ready in $RAW"
