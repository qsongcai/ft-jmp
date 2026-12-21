#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

run_pdflatex() {
  local job="$1"
  echo "==> pdflatex ${job}.tex"
  if ! pdflatex -interaction=nonstopmode -halt-on-error "${job}.tex" >"build_${job}.log" 2>&1; then
    tail -n 120 "build_${job}.log" >&2
    exit 1
  fi
}

run_bibtex() {
  local job="$1"
  echo "==> bibtex ${job}"
  if ! bibtex "${job}" >"build_${job}.bibtex.log" 2>&1; then
    cat "build_${job}.bibtex.log" >&2
    exit 1
  fi
}

build_with_bibtex() {
  local job="$1"
  run_pdflatex "${job}"
  run_bibtex "${job}"
  run_pdflatex "${job}"
  run_pdflatex "${job}"
}

# supplementary.tex imports ftjmp.aux through xr-hyper. Build the full
# Highlights version first so its labels are available.
build_with_bibtex ftjmp

# Build the manuscript version used for submission.
build_with_bibtex ftjmp_no_highlights

# Build supplementary material and resolve its bibliography.
build_with_bibtex supplementary

# Cross-document references require additional alternating passes after both
# .aux files and bibliographies are stable.
for _ in 1 2; do
  run_pdflatex ftjmp
  run_pdflatex ftjmp_no_highlights
  run_pdflatex supplementary
done

# Standalone submission components.
run_pdflatex highlights
run_pdflatex highlights
run_pdflatex cover_letter
run_pdflatex cover_letter

echo "Build completed:"
echo "  ftjmp_no_highlights.pdf"
echo "  supplementary.pdf"
echo "  highlights.pdf"
echo "  cover_letter.pdf"
