#!/usr/bin/env python3
"""
Lightweight OCR scoring.
Compares OCR TXT outputs against a PDF baseline generated via pdftotext.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from tqdm import tqdm


WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
QUOTE_RE = re.compile(r'["""]')
TAG_RE = re.compile(r"<[^>]+>")
MAX_DP_CELLS = 5_000_000  # cap for levenshtein DP work

# Logical CSV field order
CSV_FIELD_ORDER = [
    # Identifiers (added dynamically in run_all)
    "method",
    "digest",
    "pdf",
    "txt",
    # Main metrics
    "wer",
    "cer",
    "jaccard3",
    # Clean metrics (no markup)
    "wer_clean",
    "cer_clean",
    "jaccard3_clean",
    # Word counts
    "pdf_words",
    "ocr_words",
    "word_ratio",
    "pdf_words_clean",
    "ocr_words_clean",
    "word_ratio_clean",
    # Line statistics
    "lines",
    "avg_line_len",
    # Detection flags
    "header_detected",
    "footer_detected",
    "page_markers",
    # Markup flags
    "markup_page_markers",
    "markup_md_img",
    "markup_md_table",
    "markup_html_tags",
    "markup_ref_tags",
    "markup_underlines",
    # Quality indicators
    "repeated_lines_top",
]


def normalize(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"^--- Page \d+ ---\n", "", text, flags=re.M)
    text = text.replace("\f", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = QUOTE_RE.sub('"', text)
    return text.strip()


def strip_markup(text: str) -> str:
    # Remove HTML tags and simple Markdown constructs that pollute plain text.
    text = TAG_RE.sub("", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)  # markdown images
    text = re.sub(r"\[[^\]]+\]\([^)]+\)", "", text)  # markdown links
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)  # markdown headings
    text = re.sub(r"\|", " ", text)  # table pipes
    return text


def words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def levenshtein(a: list[str], b: list[str]) -> int:
    """Compute Levenshtein distance using rapidfuzz (much faster than pure Python)."""
    return Levenshtein.distance(a, b)


def safe_wer(a: list[str], b: list[str]) -> tuple[float | None, int | None]:
    if not a:
        return None, None
    if len(a) * len(b) > MAX_DP_CELLS:
        return None, None
    dist = levenshtein(a, b)
    return dist / max(1, len(a)), dist


def safe_cer(a: str, b: str) -> tuple[float | None, int | None]:
    """Character Error Rate (CER) - edit distance at character level."""
    if not a:
        return None, None
    if len(a) * len(b) > MAX_DP_CELLS:
        return None, None
    dist = Levenshtein.distance(a, b)
    return dist / max(1, len(a)), dist


def ngrams(text: str, n: int = 3) -> set[str]:
    text = re.sub(r"\s+", " ", text)
    if len(text) < n:
        return set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def line_metrics(text: str) -> tuple[int, float]:
    lines = [ln for ln in text.split("\n") if ln.strip()]
    avg_len = sum(len(ln) for ln in lines) / len(lines) if lines else 0.0
    return len(lines), avg_len


def repeated_lines(text: str, min_len: int = 15, top_n: int = 5) -> list[tuple[str, int]]:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    lines = [ln for ln in lines if len(ln) >= min_len]
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln] = counts.get(ln, 0) + 1
    reps = [(ln, c) for ln, c in counts.items() if c >= 2]
    reps.sort(key=lambda x: (-x[1], -len(x[0])))
    return reps[:top_n]


def detect_markup(raw: str) -> dict[str, bool]:
    return {
        "page_markers": bool(re.search(r"^--- Page \d+ ---$", raw, flags=re.M)),
        "md_img": "![" in raw or "![](" in raw,
        "md_table": bool(re.search(r"\|[- ]*\|", raw)),
        "html_tags": bool(TAG_RE.search(raw)),
        "ref_tags": "<|ref|>" in raw or "<|det|>" in raw,
        "underlines": "<u>" in raw,
    }


def count_page_markers(raw: str) -> int:
    return len(re.findall(r"^--- Page \d+ ---$", raw, flags=re.M))


def pdf_to_text(pdf_path: Path) -> str:
    res = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pdftotext failed: {res.stderr.strip()}")
    return res.stdout


def score_against_baseline(
    pdf_path: Path,
    txt_path: Path,
    pdf_text: str,
    pdf_words: list[str],
    pdf_ngrams: set[str],
    pdf_text_clean: str,
    pdf_words_clean: list[str],
    pdf_ngrams_clean: set[str],
) -> dict[str, object]:
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    ocr_text = normalize(raw)
    ocr_text_clean = normalize(strip_markup(ocr_text))

    ocr_words = words(ocr_text)
    ocr_words_clean = words(ocr_text_clean)

    wer, _ = safe_wer(pdf_words, ocr_words)
    cer, _ = safe_cer(pdf_text, ocr_text)
    jac = jaccard(pdf_ngrams, ngrams(ocr_text, 3))

    wer_clean, _ = safe_wer(pdf_words_clean, ocr_words_clean)
    cer_clean, _ = safe_cer(pdf_text_clean, ocr_text_clean)
    jac_clean = jaccard(pdf_ngrams_clean, ngrams(ocr_text_clean, 3))

    lines, avg_len = line_metrics(ocr_text)
    reps = repeated_lines(ocr_text)
    markers = detect_markup(raw)

    has_header = "Repubblica Italiana" in ocr_text
    has_footer = "via Caltanissetta" in ocr_text
    page_markers_count = count_page_markers(raw)

    return {
        "pdf": pdf_path.name,
        "txt": txt_path.name,
        "wer": round(wer, 4) if wer is not None else None,
        "cer": round(cer, 4) if cer is not None else None,
        "jaccard3": round(jac, 4),
        "wer_clean": round(wer_clean, 4) if wer_clean is not None else None,
        "cer_clean": round(cer_clean, 4) if cer_clean is not None else None,
        "jaccard3_clean": round(jac_clean, 4),
        "pdf_words": len(pdf_words),
        "ocr_words": len(ocr_words),
        "word_ratio": round(len(ocr_words) / len(pdf_words), 2) if pdf_words else 0.0,
        "pdf_words_clean": len(pdf_words_clean),
        "ocr_words_clean": len(ocr_words_clean),
        "word_ratio_clean": round(len(ocr_words_clean) / len(pdf_words_clean), 2) if pdf_words_clean else 0.0,
        "lines": lines,
        "avg_line_len": round(avg_len, 1),
        "header_detected": has_header,
        "footer_detected": has_footer,
        "page_markers": page_markers_count,
        "repeated_lines_top": "; ".join([f"{c}x:{ln[:60]}" for ln, c in reps]),
        **{f"markup_{k}": v for k, v in markers.items()},
    }


def score_one(pdf_path: Path, txt_path: Path) -> dict[str, object]:
    pdf_text = normalize(pdf_to_text(pdf_path))
    pdf_words = words(pdf_text)
    pdf_ngrams = ngrams(pdf_text, 3)
    pdf_text_clean = normalize(strip_markup(pdf_text))
    pdf_words_clean = words(pdf_text_clean)
    pdf_ngrams_clean = ngrams(pdf_text_clean, 3)
    return score_against_baseline(
        pdf_path,
        txt_path,
        pdf_text,
        pdf_words,
        pdf_ngrams,
        pdf_text_clean,
        pdf_words_clean,
        pdf_ngrams_clean,
    )


def run_single(pdf: Path, txt: Path, verbose: bool = False) -> None:
    row = score_one(pdf, txt)
    print("OCR evaluation (baseline = pdftotext):")
    print(f"PDF: {row['pdf']}")
    print(f"TXT: {row['txt']}")
    print(f"PDF words: {row['pdf_words']}")
    print(f"OCR words: {row['ocr_words']}")
    print(f"WER: {row['wer']}")
    print(f"CER: {row['cer']}")
    print(f"3-gram Jaccard: {row['jaccard3']}")
    if verbose:
        print(f"WER (clean): {row['wer_clean']}")
        print(f"CER (clean): {row['cer_clean']}")
        print(f"Jaccard (clean): {row['jaccard3_clean']}")
    print(f"Lines: {row['lines']} (avg length {row['avg_line_len']})")
    print(f"Header detected: {'yes' if row['header_detected'] else 'no'}")
    print(f"Footer detected: {'yes' if row['footer_detected'] else 'no'}")
    print(f"Page markers: {row['page_markers']}")
    if verbose:
        print("Markup flags:")
        for k, v in row.items():
            if k.startswith("markup_") and v:
                print(f"- {k.replace('markup_', '')}")
    if row["repeated_lines_top"]:
        print("Repeated lines:")
        print(row["repeated_lines_top"])


def run_all(pdf_dir: Path, txt_dir: Path, out_csv: Path | None, verbose: bool = False) -> None:
    pdf_map = {p.stem: p for p in pdf_dir.glob("*.pdf")}
    rows: list[dict[str, object]] = []

    baseline_cache: dict[str, tuple[str, list[str], set[str], str, list[str], set[str]]] = {}

    txt_files = sorted(txt_dir.glob("*.txt"))
    for txt in tqdm(txt_files, desc="Scoring OCR outputs", disable=not verbose):
        name = txt.stem
        if "_" not in name:
            continue
        method, digest = name.split("_", 1)
        pdf = pdf_map.get(digest)
        if not pdf:
            continue
        if digest not in baseline_cache:
            pdf_text = normalize(pdf_to_text(pdf))
            pdf_words = words(pdf_text)
            pdf_ngrams = ngrams(pdf_text, 3)
            pdf_text_clean = normalize(strip_markup(pdf_text))
            pdf_words_clean = words(pdf_text_clean)
            pdf_ngrams_clean = ngrams(pdf_text_clean, 3)
            baseline_cache[digest] = (
                pdf_text,
                pdf_words,
                pdf_ngrams,
                pdf_text_clean,
                pdf_words_clean,
                pdf_ngrams_clean,
            )
        (
            pdf_text,
            pdf_words,
            pdf_ngrams,
            pdf_text_clean,
            pdf_words_clean,
            pdf_ngrams_clean,
        ) = baseline_cache[digest]
        row = score_against_baseline(
            pdf,
            txt,
            pdf_text,
            pdf_words,
            pdf_ngrams,
            pdf_text_clean,
            pdf_words_clean,
            pdf_ngrams_clean,
        )
        row["method"] = method
        row["digest"] = digest
        rows.append(row)

    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            if rows:
                # Use logical field order, include any extra fields at end
                all_keys = set(rows[0].keys())
                ordered_fields = [k for k in CSV_FIELD_ORDER if k in all_keys]
                extra_fields = sorted(all_keys - set(ordered_fields))
                fieldnames = ordered_fields + extra_fields

                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
        print(f"Wrote {len(rows)} rows to {out_csv}")
    else:
        for r in rows:
            print(
                f"{r['digest']} {r['method']} WER={r['wer']} CER={r['cer']} J3={r['jaccard3']} "
                f"word_ratio={r['word_ratio']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score OCR text vs PDF baseline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_one = sub.add_parser("one", help="Score a single OCR text against a PDF")
    p_one.add_argument("--pdf", required=True, type=Path, help="Path to PDF file")
    p_one.add_argument("--txt", required=True, type=Path, help="Path to OCR txt file")
    p_one.add_argument("--verbose", "-v", action="store_true", help="Show detailed output")

    p_all = sub.add_parser("all", help="Score all OCR txt files under a folder")
    p_all.add_argument("--pdf-dir", required=True, type=Path, help="Folder with PDFs")
    p_all.add_argument("--txt-dir", required=True, type=Path, help="Folder with OCR txt files")
    p_all.add_argument("--out", type=Path, help="Optional CSV output path")
    p_all.add_argument("--verbose", "-v", action="store_true", help="Show progress bar")

    args = parser.parse_args()

    if args.cmd == "one":
        run_single(args.pdf, args.txt, verbose=args.verbose)
    else:
        run_all(args.pdf_dir, args.txt_dir, args.out, verbose=args.verbose)


if __name__ == "__main__":
    main()
