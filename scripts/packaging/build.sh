#!/bin/bash
# Rebuilds site/index.html, site/NUMBERS.md and paper/report/fold_recall_report.{tex,pdf}
# from the tables in results/. Run from anywhere: scripts/packaging/build.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
(cd "$HERE" && python3 gen.py)
B="$(mktemp -d)"
cp "$REPO/paper/report/fold_recall_report.tex" "$REPO/paper/report/refs.bib" "$B/"
(cd "$B" && latexmk -pdf -interaction=nonstopmode fold_recall_report.tex > build.log 2>&1) || true
awk '/^!/ {print; getline; print}' "$B/fold_recall_report.log" | head -20
grep -c "Overfull" "$B/fold_recall_report.log" || true
cp "$B/fold_recall_report.pdf" "$REPO/paper/report/fold_recall_report.pdf"
ls -la "$REPO/paper/report/fold_recall_report.pdf"
cp "$REPO/paper/report/fold_recall_report.pdf" "$REPO/site/fold_recall_report.pdf"
