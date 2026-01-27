#!/usr/bin/env python3
"""OCR using DeepSeek-OCR-2 (3B Vision-Language Model)"""
import os
import sys
import tempfile
from pathlib import Path

import fitz  # pymupdf
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading DeepSeek-OCR-2 model...", flush=True)
model_name = "deepseek-ai/DeepSeek-OCR-2"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    _attn_implementation="flash_attention_2",
    trust_remote_code=True,
    use_safetensors=True,
)
model = model.eval().cuda().to(torch.bfloat16)
print("Model loaded.", flush=True)

PROMPT = "<image>\n<|grounding|>Convert the document to markdown. "

# Sort by page count (small first)
all_pdfs = sorted(PDF_DIR.glob("*.pdf"))
all_pdfs.sort(key=lambda p: len(fitz.open(p)))

for pdf in all_pdfs:
    out_path = OUT_DIR / f"deepseek_ocr2_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)", flush=True)
        continue

    doc = fitz.open(pdf)
    num_pages = len(doc)
    print(f"Processing {pdf.name} ({num_pages} pages)...", flush=True)
    texts = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for page_num, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=150)
            img_path = os.path.join(tmpdir, f"page_{page_num}.png")
            pix.save(img_path)

            try:
                page_text = model.infer(
                    tokenizer,
                    prompt=PROMPT,
                    image_file=img_path,
                    output_path=tmpdir,
                    base_size=1024,
                    image_size=768,
                    crop_mode=True,
                    save_results=False,
                    eval_mode=True,
                )
                if page_text is None:
                    page_text = ""
                texts.append(f"--- Page {page_num} ---\n{page_text}")
                print(f"  Page {page_num}/{num_pages}: {len(page_text)} chars", flush=True)
            except Exception as e:
                print(f"  Page {page_num}/{num_pages} error: {e}", flush=True)
                texts.append(f"--- Page {page_num} ---\n[Error: {e}]")

    doc.close()
    out_path.write_text("\n\n".join(texts), encoding="utf-8")
    print(f"  Saved to {out_path.name} ({len(texts)} pages)", flush=True)

print("DeepSeek-OCR-2 complete!", flush=True)
