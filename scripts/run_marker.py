#!/usr/bin/env python3
"""OCR using marker-pdf"""
from pathlib import Path
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading marker-pdf models...")
converter = PdfConverter(artifact_dict=create_model_dict())

for pdf in sorted(PDF_DIR.glob("*.pdf")):
    out_path = OUT_DIR / f"marker_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)")
        continue

    print(f"Processing {pdf.name}...")
    try:
        rendered = converter(str(pdf))
        text, _, _ = text_from_rendered(rendered)
        out_path.write_text(text)
        print(f"  Saved to {out_path.name} ({len(text)} chars)")
    except Exception as e:
        print(f"  Error: {e}")
        out_path.write_text(f"[Error: {e}]")

print("marker-pdf complete!")
