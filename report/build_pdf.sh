#!/usr/bin/env bash
# Build report/report.pdf and/or report/report.docx from report/report.md with pandoc.
#   usage: report/build_pdf.sh [pdf|docx|all]     (default: pdf)
# The PDF needs a XeLaTeX engine (tectonic if found, else xelatex); the docx needs
# only pandoc. Both get the same preprocessing: the markdown title block is replaced
# by pandoc metadata, and the HTML source comments are stripped (they stay in report.md).
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-pdf}
case "$WHAT" in pdf|docx|all) ;; *) echo "usage: $0 [pdf|docx|all]" >&2; exit 2 ;; esac

tmp=$(mktemp --suffix=.md)
trap 'rm -f "$tmp"' EXIT
# Drop the markdown title block (heading through the date line); the metadata below
# supplies it. Rewrite the sentence about HTML comments, which are not in the output.
awk 'NR==1 && /^# /{skip=1} skip && /^November/ {skip=0; next} !skip' report.md \
  | sed 's|^Every table and numeric claim is followed by an HTML comment naming the file it comes from\.|Every table and numeric claim in `report/report.md` is followed by an HTML comment naming the file it comes from; the comments are omitted here.|' \
  > "$tmp"

COMMON=(
  -f markdown-implicit_figures+pipe_tables-tex_math_dollars+lists_without_preceding_blankline
  --lua-filter pdf/filter.lua --resource-path=.:..
  --toc --toc-depth=2
  -M title="Decision Tree Induction: Project 2 Report"
  -M author="Nusy Islam"
  -M subtitle="ESE 327, Prof. Alex Doboli — Stony Brook University"
  -M date="November 19, 2026"
)

build_pdf() {
  local engine=${PDF_ENGINE:-$(command -v tectonic || command -v xelatex || true)}
  [ -n "$engine" ] || { echo "need tectonic or xelatex for the PDF" >&2; exit 1; }
  pandoc "$tmp" "${COMMON[@]}" -H pdf/header.tex --pdf-engine="$engine" \
    -V documentclass=article -V fontsize=11pt -V geometry:margin=2.5cm -V papersize=letter \
    -V mainfont=texgyrepagella -V mainfontoptions="Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic" \
    -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.85" \
    -V colorlinks=true -V linkcolor=black -V urlcolor=blue -V toccolor=black \
    -o "${OUT:-report.pdf}"
  [[ "${OUT:-report.pdf}" == *.pdf ]] && echo "report/report.pdf: $(pdfinfo report.pdf 2>/dev/null | awk '/^Pages/{print $2}') pages" || true
}

build_docx() {
  local ref; ref=$(mktemp --suffix=.docx)
  python3 pdf/make_reference_docx.py "$ref"
  pandoc "$tmp" "${COMMON[@]}" --reference-doc="$ref" -o report.docx
  rm -f "$ref"
  # Fill the TOC (with page numbers) via LibreOffice if it is available; without it
  # the TOC is an empty field until Word updates fields.
  if command -v soffice >/dev/null && /usr/bin/python3 -c 'import uno' 2>/dev/null; then
    /usr/bin/python3 pdf/docx_fill_toc.py report.docx
  else
    echo "note: LibreOffice/python3-uno not found; the docx TOC fills in when Word updates fields" >&2
  fi
  echo "report/report.docx: $(stat -c %s report.docx) bytes"
}

case "$WHAT" in
  pdf)  build_pdf ;;
  docx) build_docx ;;
  all)  build_pdf; build_docx ;;
esac
