#!/usr/bin/env python3
"""OCR using NuMarkdown-8B-Thinking (NuMind)"""
from pathlib import Path
import torch
from PIL import Image
import fitz  # pymupdf
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import os
import sys

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading NuMarkdown-8B-Thinking model...", flush=True)
model_id = "numind/NuMarkdown-8B-Thinking"

processor = AutoProcessor.from_pretrained(
    model_id,
    trust_remote_code=True,
    min_pixels=100*28*28,
    max_pixels=5000*28*28
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto",
    trust_remote_code=True,
)
print("Model loaded.", flush=True)

# Process smallest PDFs first
all_pdfs = sorted(PDF_DIR.glob("*.pdf"))
import fitz as fitz_check
all_pdfs.sort(key=lambda p: len(fitz_check.open(p)))

for pdf in all_pdfs:
    out_path = OUT_DIR / f"numarkdown_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)", flush=True)
        continue

    print(f"Processing {pdf.name}...", flush=True)
    doc = fitz.open(pdf)
    num_pages = len(doc)
    texts = []

    for page_num, page in enumerate(doc, 1):
        # Render page to image
        pix = page.get_pixmap(dpi=100)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        try:
            # Build conversation (NuMarkdown uses just image, no text prompt)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                    ],
                }
            ]

            prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            model_input = processor(
                text=prompt,
                images=[img],
                return_tensors="pt"
            ).to(model.device)

            with torch.no_grad():
                model_output = model.generate(
                    **model_input,
                    max_new_tokens=1024,
                    do_sample=False
                )

            # Decode and extract answer
            result = processor.decode(model_output[0], skip_special_tokens=False)

            # Extract answer from <answer> tags if present
            if "<answer>" in result and "</answer>" in result:
                page_text = result.split("<answer>")[1].split("</answer>")[0]
            else:
                # Fallback: just use the decoded output
                page_text = processor.decode(model_output[0][model_input.input_ids.shape[1]:], skip_special_tokens=True)

            texts.append(f"--- Page {page_num} ---\n{page_text}")
            print(f"  Page {page_num}/{num_pages}: {len(page_text)} chars", flush=True)
        except Exception as e:
            print(f"  Page {page_num}/{num_pages} error: {e}", flush=True)
            texts.append(f"--- Page {page_num} ---\n[Error: {e}]")

    doc.close()
    out_path.write_text("\n\n".join(texts), encoding='utf-8')
    print(f"  Saved to {out_path.name} ({len(texts)} pages)", flush=True)

print("NuMarkdown complete!", flush=True)
