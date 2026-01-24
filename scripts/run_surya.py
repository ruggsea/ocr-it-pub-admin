#!/usr/bin/env python3
"""OCR using surya-ocr"""
from pathlib import Path
from PIL import Image
import fitz
from surya.models import load_predictors

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading surya-ocr models...")
predictors = load_predictors()
recognition = predictors["recognition"]
detection = predictors["detection"]

for pdf in sorted(PDF_DIR.glob("*.pdf")):
    out_path = OUT_DIR / f"surya_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)")
        continue

    print(f"Processing {pdf.name}...")
    doc = fitz.open(pdf)
    texts = []

    for page_num, page in enumerate(doc, 1):
        # Render page to image
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Run OCR
        try:
            preds = recognition([img], det_predictor=detection)
            # Extract text from text_lines
            result = preds[0]
            if hasattr(result, 'text_lines'):
                page_text = "\n".join(line.text for line in result.text_lines if hasattr(line, 'text'))
            elif hasattr(result, 'text'):
                page_text = result.text
            else:
                page_text = str(result)
            texts.append(f"--- Page {page_num} ---\n{page_text}")
            print(f"  Page {page_num}: {len(page_text)} chars")
        except Exception as e:
            print(f"  Page {page_num} error: {e}")
            texts.append(f"--- Page {page_num} ---\n[Error: {e}]")

    doc.close()
    out_path.write_text("\n\n---\n\n".join(texts))
    print(f"  Saved to {out_path.name} ({len(texts)} pages)")

print("surya-ocr complete!")
