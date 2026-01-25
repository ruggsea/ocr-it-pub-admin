#!/usr/bin/env python3
"""OCR using dots.ocr (Xiaohongshu)"""
from pathlib import Path
import torch
from PIL import Image
import fitz  # pymupdf
from transformers import AutoProcessor, AutoModelForCausalLM
from qwen_vl_utils import process_vision_info
import os
import tempfile

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dots.ocr model...")
model_id = "/data/ruggsea/DotsOCR/weights/DotsOCR"

processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="sdpa",
    device_map="auto"
)

# Prompt for markdown conversion
PROMPT = "Convert this document to markdown format."

for pdf in sorted(PDF_DIR.glob("*.pdf")):
    out_path = OUT_DIR / f"dotsocr_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)")
        continue

    print(f"Processing {pdf.name}...")
    doc = fitz.open(pdf)
    texts = []

    for page_num, page in enumerate(doc, 1):
        # Render page to image and save to temp file
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Save to temp file (qwen_vl_utils needs file path)
        tmp_path = f"/tmp/dotsocr_page_{page_num}.png"
        img.save(tmp_path)

        try:
            # Build conversation with file path
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": tmp_path},
                        {"type": "text", "text": PROMPT}
                    ]
                }
            ]

            # Process with qwen_vl_utils
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                return_tensors="pt",
                padding=True
            ).to("cuda")

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=8000,
                    do_sample=False
                )

            # Decode output
            generated_ids_trimmed = outputs[0][inputs.input_ids.shape[1]:]
            page_text = processor.decode(generated_ids_trimmed, skip_special_tokens=True)
            texts.append(f"--- Page {page_num} ---\n{page_text}")
            print(f"  Page {page_num}: {len(page_text)} chars")
        except Exception as e:
            print(f"  Page {page_num} error: {e}")
            import traceback
            traceback.print_exc()
            texts.append(f"--- Page {page_num} ---\n[Error: {e}]")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    doc.close()
    out_path.write_text("\n\n".join(texts), encoding='utf-8')
    print(f"  Saved to {out_path.name} ({len(texts)} pages)")

print("dots.ocr complete!")
