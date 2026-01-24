#!/usr/bin/env python3
"""OCR using DeepSeek-OCR"""
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
import fitz  # pymupdf
from PIL import Image
import os

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
TMP_DIR = "/tmp/deepseek_ocr_tmp"
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

print("Loading DeepSeek-OCR model...")
model = AutoModel.from_pretrained(
    'deepseek-ai/DeepSeek-OCR',
    trust_remote_code=True,
    use_safetensors=True
)
model = model.eval().cuda().to(torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)

PROMPT = "<image>\n<|grounding|>Convert the document to markdown. "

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

        # Save to temp file
        tmp_path = f"/tmp/deepseek_ocr_page_{page_num}.png"
        img.save(tmp_path)

        # Run OCR using infer method
        try:
            result = model.infer(
                tokenizer,
                prompt=PROMPT,
                image_file=tmp_path,
                output_path=TMP_DIR,
                base_size=1024,
                image_size=640,
                crop_mode=True,
                save_results=False,
                test_compress=False,
                eval_mode=True  # Required to get text output returned
            )
            if isinstance(result, dict):
                page_text = result.get('text', str(result))
            elif isinstance(result, str):
                page_text = result
            else:
                page_text = str(result)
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

print("DeepSeek-OCR complete!")
