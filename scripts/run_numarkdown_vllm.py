#!/usr/bin/env python3
"""OCR using NuMarkdown-8B-Thinking via vLLM server (OpenAI-compatible API)"""
import base64
import io
import json
import sys
from pathlib import Path

import fitz  # pymupdf
import requests
from PIL import Image

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VLLM_URL = "http://localhost:8234/v1/chat/completions"
MODEL_NAME = "numind/NuMarkdown-8B-Thinking"


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def ocr_page(img: Image.Image) -> str:
    b64 = image_to_base64(img)
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                ],
            }
        ],
        "max_tokens": 2048,
        "temperature": 0,
    }
    resp = requests.post(VLLM_URL, json=payload, timeout=300)
    resp.raise_for_status()
    result = resp.json()
    text = result["choices"][0]["message"]["content"]
    # Strip thinking tags if present
    if "<answer>" in text and "</answer>" in text:
        text = text.split("<answer>")[1].split("</answer>")[0]
    return text.strip()


# Sort by page count (small first)
all_pdfs = sorted(PDF_DIR.glob("*.pdf"))
all_pdfs.sort(key=lambda p: len(fitz.open(p)))

for pdf in all_pdfs:
    out_path = OUT_DIR / f"numarkdown_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)", flush=True)
        continue

    doc = fitz.open(pdf)
    num_pages = len(doc)
    print(f"Processing {pdf.name} ({num_pages} pages)...", flush=True)
    texts = []

    for page_num, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        try:
            page_text = ocr_page(img)
            texts.append(f"--- Page {page_num} ---\n{page_text}")
            print(f"  Page {page_num}/{num_pages}: {len(page_text)} chars", flush=True)
        except Exception as e:
            print(f"  Page {page_num}/{num_pages} error: {e}", flush=True)
            texts.append(f"--- Page {page_num} ---\n[Error: {e}]")

    doc.close()
    out_path.write_text("\n\n".join(texts), encoding="utf-8")
    print(f"  Saved to {out_path.name} ({len(texts)} pages)", flush=True)

print("NuMarkdown (vLLM) complete!", flush=True)
