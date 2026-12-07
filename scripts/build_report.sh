#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../report"
if command -v tectonic >/dev/null 2>&1; then
  tectonic main.tex
elif command -v pdflatex >/dev/null 2>&1; then
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  bibtex main
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
else
  echo "Install Tectonic or TeX Live, then rerun this script." >&2
  exit 1
fi
