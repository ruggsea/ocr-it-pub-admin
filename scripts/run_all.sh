#!/bin/bash
set -e
cd /data/nfs/ruggsea/ocr-it-pub-admin
export CUDA_VISIBLE_DEVICES=1

VENV_BASE="/data/ruggsea/ocr-venvs"

echo "=== OLMOCR ==="
source "$VENV_BASE/olmocr/bin/activate"
python scripts/run_olmocr.py
deactivate

echo "=== DEEPSEEK ==="
source "$VENV_BASE/deepseek/bin/activate"
python scripts/run_deepseek.py
deactivate

echo "=== MARKER ==="
source "$VENV_BASE/marker/bin/activate"
python scripts/run_marker.py
deactivate

echo "=== SURYA ==="
source "$VENV_BASE/surya/bin/activate"
python scripts/run_surya.py
deactivate

echo "=== COMMITTING ==="
git add data/raw/pdfs/ data/processed/
git commit -m "Add OCR transcriptions (olmocr, deepseek, marker, surya)" || echo "Nothing to commit"
git push

echo "=== DONE ==="
