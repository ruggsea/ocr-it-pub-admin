# OCR Evaluation Criteria (Proposed)

This document proposes practical criteria for comparing OCR outputs across tools on the same PDF. It supports both **faithful transcription** and **clean text** use cases.

## Core Criteria

1) Text correctness (content fidelity)

- Goal: The transcribed words match the PDF.
- How to measure: Word Error Rate (WER) or Character Error Rate (CER) against a baseline (e.g., `pdftotext` or manual gold).
- Notes: Low WER/CER is the primary signal for faithfulness.

2) Header/Footer inclusion

- Goal: Decide whether headers/footers should be captured.
- How to measure: Boolean detection (e.g., presence of known header/footer tokens) and count consistency.
- Notes: If the target is “clean text”, headers/footers may be penalized rather than rewarded.

3) Structural fidelity

- Goal: Preserve key structure (titles, dates, numbered points, signatures).
- How to measure: Regex checks for expected markers (e.g., “Oggetto:”, numbered sections, dates).
- Notes: Structure errors can be more harmful than minor spelling errors.

4) Critical errors (high‑impact mistakes)

- Goal: Avoid substitutions that change meaning (e.g., “Peraltro” → “Pertanto”), and avoid numeric/date errors.
- How to measure: Rule‑based checks for protected tokens (laws, dates, protocol numbers).
- Notes: Even a few critical errors can outweigh a lower WER.

5) Noise and formatting artifacts

- Goal: Reduce OCR noise (random symbols, broken words, repeated lines).
- How to measure: Heuristics for abnormal character sequences and line duplication.
- Notes: Noise degrades downstream NLP and human readability.

6) Output format cleanliness (markup artifacts)

- Goal: Avoid unwanted markup in “plain text” outputs.
- How to measure: Detect HTML tags (`<td>`, `<b>`, `<u>`), Markdown images/tables, or OCR metadata tags.
- Notes: Some engines emit structure as HTML/Markdown; decide whether this is acceptable or a penalty.

7) Table handling and numeric stability

- Goal: Preserve tabular content and numeric values without distortion.
- How to measure: Presence of table structure (if required) and checks on numeric formats (e.g., “10.552.386,91”).
- Notes: For finance-heavy PDFs, numeric correctness may outweigh prose fidelity.

8) Page coverage and duplication

- Goal: Ensure all pages are captured without repetition.
- How to measure: Page markers count vs PDF page count; detect repeated page headers/footers.
- Notes: Frequent repeated lines can signal header/footer duplication or table row repetition.

9) Baseline suitability

- Goal: Use a reliable reference for comparison.
- How to measure: If `pdftotext` yields near‑zero words (image‑only PDF), switch to manual gold or a trusted OCR baseline.
- Notes: A weak baseline makes WER/CER misleading.

## Suggested Scoring (Weighted)

Two profiles are recommended, depending on the goal.

### A) Faithful Transcription Score
```
score = 0.50 * (1 - WER) +
        0.20 * ngram_similarity +
        0.20 * structure_score -
        0.10 * critical_error_penalty
```

- `ngram_similarity`: Jaccard similarity on character 3‑grams vs baseline.
- `structure_score`: 0–1 based on presence of expected headers, dates, and numbered sections.
- `critical_error_penalty`: 0–1 penalty for mismatches on protected tokens.

### B) Clean Text Score

```
score = 0.45 * (1 - WER) +
        0.20 * ngram_similarity +
        0.20 * structure_score -
        0.10 * header_footer_penalty -
        0.05 * noise_penalty -
        0.05 * markup_penalty
```

- `header_footer_penalty`: penalize if headers/footers appear when not desired.
- `noise_penalty`: penalize repeated lines, stray symbols, or excessive line breaks.
- `markup_penalty`: penalize unwanted HTML/Markdown/metadata tags in plain-text targets.

## Baselines and Ground Truth

- Preferred: manual gold transcription for a small sample set.
- Alternative: `pdftotext` as a pragmatic baseline, acknowledging it is not perfect.
- Recommendation: use the same baseline for all systems to ensure comparability.

## Practical Evaluation Workflow

1) Normalize text (collapse whitespace, standardize quotes, remove page markers).
2) Compute WER/CER and n‑gram similarity vs baseline.
3) Check headers/footers and critical tokens (dates, protocol numbers, laws).
4) Flag markup artifacts (HTML/Markdown/metadata tags) and table handling issues.
5) Apply the appropriate weighted score.
6) Review top disagreements for error type (content vs structure vs noise).

## Reporting Template (per document)

### Current implementation (`score_ocr.py` output)

```
- Tool: name
- WER: 0.xxxx (word error rate)
- CER: 0.xxxx (character error rate)
- Jaccard3: 0.xxxx (3-gram similarity)
- WER (clean): 0.xxxx (markup stripped)
- CER (clean): 0.xxxx (markup stripped)
- Jaccard3 (clean): 0.xxxx (markup stripped)
- Word ratio: x.xx (ocr_words / pdf_words)
- Lines: count (avg length: xx.x)
- Header detected: yes/no
- Footer detected: yes/no
- Page markers: count
- Markup flags: list of detected markup types
- Repeated lines: top patterns
```

### Notes
- Both WER and CER are computed; CER is more sensitive to small errors
- "Clean" metrics strip markdown/HTML before comparison
- Word ratio >1 indicates over-extraction (noise/duplication)
- Markup flags: page_markers, md_img, md_table, html_tags, ref_tags, underlines
