#!/usr/bin/env python3
"""OCR using DeepSeek-OCR"""
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
import fitz  # pymupdf
from PIL import Image
from io import BytesIO
import base64

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading DeepSeek-OCR model...")
model = AutoModel.from_pretrained(
    'deepseek-ai/DeepSeek-OCR',
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
).eval().cuda()
tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)

for pdf in sorted(PDF_DIR.glob("*.pdf")):
    out_path = OUT_DIR / f"deepseek_{pdf.stem}.txt"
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

        # Convert to base64
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        img_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Run OCR
        try:
            result = model.chat(
                tokenizer=tokenizer,
                image=img,
                question="Please transcribe all the text in this image."
            )
            texts.append(f"--- Page {page_num} ---\n{result}")
            print(f"  Page {page_num}: {len(result)} chars")
        except Exception as e:
            print(f"  Page {page_num} error: {e}")
            texts.append(f"--- Page {page_num} ---\n[Error: {e}]")

    doc.close()
    out_path.write_text("\n\n".join(texts))
    print(f"  Saved to {out_path.name} ({len(texts)} pages)")

print("DeepSeek-OCR complete!")
