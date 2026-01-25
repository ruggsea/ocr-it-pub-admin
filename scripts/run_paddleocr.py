#!/usr/bin/env python3
"""OCR using PaddleOCR"""
from pathlib import Path
from PIL import Image
import fitz  # pymupdf
from paddleocr import PaddleOCR
import os

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading PaddleOCR model...")
# Use multilingual model with Italian support (CPU mode due to cudnn issues)
ocr = PaddleOCR(use_angle_cls=True, lang='it', use_gpu=False, show_log=False)

for pdf in sorted(PDF_DIR.glob("*.pdf")):
    out_path = OUT_DIR / f"paddleocr_{pdf.stem}.txt"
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

        # Save to temp file (PaddleOCR prefers file path)
        tmp_path = f"/tmp/paddleocr_page_{page_num}.png"
        img.save(tmp_path)

        try:
            # Run OCR
            result = ocr.ocr(tmp_path, cls=True)

            # Extract text from results
            page_lines = []
            if result and result[0]:
                for line in result[0]:
                    if line and len(line) >= 2:
                        text = line[1][0] if isinstance(line[1], (list, tuple)) else str(line[1])
                        page_lines.append(text)

            page_text = "\n".join(page_lines)
            texts.append(f"--- Page {page_num} ---\n{page_text}")
            print(f"  Page {page_num}: {len(page_text)} chars")
        except Exception as e:
            print(f"  Page {page_num} error: {e}")
            texts.append(f"--- Page {page_num} ---\n[Error: {e}]")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    doc.close()
    out_path.write_text("\n\n".join(texts), encoding='utf-8')
    print(f"  Saved to {out_path.name} ({len(texts)} pages)")

print("PaddleOCR complete!")
