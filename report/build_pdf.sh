#!/usr/bin/env bash
# Build report/report.pdf from report/report.md with pandoc + a XeLaTeX engine.
#   usage: report/build_pdf.sh            (uses tectonic if found, else xelatex)
# HTML source comments are stripped from the PDF (they stay in report.md).
set -euo pipefail
cd "$(dirname "$0")"
ENGINE=${PDF_ENGINE:-$(command -v tectonic || command -v xelatex)}
[ -n "$ENGINE" ] || { echo "need tectonic or xelatex" >&2; exit 1; }
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
# Drop the markdown title block (lines up to the first blank line after the author
# lines); the YAML metadata below supplies it. Rewrite the sentence about HTML comments.
awk 'NR==1 && /^# /{skip=1} skip && /^November/ {skip=0; next} !skip' report.md \
  | sed 's|^Every table and numeric claim is followed by an HTML comment naming the file it comes from\.|Every table and numeric claim in `report/report.md` is followed by an HTML comment naming the file it comes from; the comments are omitted from this PDF.|' \
  > "$tmp"
pandoc "$tmp" -f markdown-implicit_figures+pipe_tables-tex_math_dollars+lists_without_preceding_blankline \
  --lua-filter pdf/filter.lua -H pdf/header.tex \
  --resource-path=.:.. --pdf-engine="$ENGINE" \
  --toc --toc-depth=2 \
  -V documentclass=article -V fontsize=11pt -V geometry:margin=2.5cm -V papersize=letter \
  -V mainfont=texgyrepagella -V mainfontoptions="Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic" -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.85" \
  -V colorlinks=true -V linkcolor=black -V urlcolor=blue -V toccolor=black \
  -M title="Decision Tree Induction: Project 2 Report" \
  -M author="Nusy Islam" \
  -M subtitle="ESE 327, Prof. Alex Doboli — Stony Brook University" \
  -M date="November 19, 2026" \
  -o "${OUT:-report.pdf}"
[[ "${OUT:-report.pdf}" == *.pdf ]] && echo "report/report.pdf: $(pdfinfo report.pdf 2>/dev/null | awk '/^Pages/{print $2}') pages" || true
