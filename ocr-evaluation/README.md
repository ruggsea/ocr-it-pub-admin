# OCR Evaluation

This folder collects criteria, notes, and tooling for comparing OCR outputs.

## Contents

- `OCR_EVALUATION_CRITERIA.md`: proposed evaluation criteria and scoring profiles
- `score_ocr.py`: scoring script comparing OCR outputs against pdftotext baseline

## How `score_ocr.py` works

### Baseline extraction
- Uses `pdftotext` CLI to extract text from PDFs as ground truth
- Normalizes text: strips page markers, collapses whitespace, unifies quotes
- Computes both raw and "clean" versions (markup stripped)

### Metrics computed

**Error rates:**
- **WER** (Word Error Rate): Levenshtein distance at word level / total words
- **CER** (Character Error Rate): Levenshtein distance at char level / total chars
- **Jaccard similarity**: 3-gram overlap between baseline and OCR

All metrics computed twice: raw and clean (after removing markdown/HTML markup).

**Quality indicators:**
- Word counts and ratios
- Line statistics (count, avg length)
- Header/footer detection (domain-specific checks)
- Markup flags (page markers, markdown, HTML tags)
- Repeated lines detection

### Performance optimizations
- Uses `rapidfuzz` for 10x faster Levenshtein computation
- Baseline caching in batch mode (avoid re-extracting PDFs)
- Progress bar with `tqdm` (use `--verbose` flag)
- DP work capped at 5M cells to prevent memory issues

### CSV output
Fields ordered logically:
1. Identifiers (method, digest, pdf, txt)
2. Main metrics (wer, cer, jaccard3)
3. Clean metrics (wer_clean, cer_clean, jaccard3_clean)
4. Word counts and ratios
5. Line statistics
6. Detection flags
7. Quality indicators

## Quick start

```bash
# Score single file
python3 ocr-evaluation/score_ocr.py one --pdf data/raw/pdfs/UFOF2PN766IP.pdf --txt data/processed/olmocr_UFOF2PN766IP.txt

# Score single file with verbose output
python3 ocr-evaluation/score_ocr.py one --pdf data/raw/pdfs/UFOF2PN766IP.pdf --txt data/processed/olmocr_UFOF2PN766IP.txt --verbose

# Score all files and export CSV
python3 ocr-evaluation/score_ocr.py all --pdf-dir data/raw/pdfs --txt-dir data/processed --out ocr-evaluation/ocr_scores.csv --verbose
```

## Results summary

Performance on 5 PDFs (Italian public administration documents):

| Method   | WER (mean) | Jaccard (mean) | Word Ratio (median) |
|----------|------------|----------------|---------------------|
| **Surya**    | **0.0093** ⭐ | **0.5796** ⭐     | 1.01                |
| olmOCR   | 0.2056     | 0.5481         | 0.82                |
| Marker   | 0.2136     | 0.4850         | 0.87                |
| DeepSeek | 0.5204     | 0.4372         | 1.07                |

**Winner: Surya** - lowest WER (0.9% error rate) and highest Jaccard similarity.

### Notes
- Word ratio shows over-extraction issues (deepseek: 16.31x, marker: 10.47x)
- Some methods have Jaccard=0 outliers (likely failures on specific PDFs)
- olmOCR and Marker show competitive performance on clean metrics
