#!/usr/bin/env python3
"""OCR using olmocr (Allen AI)"""
from pathlib import Path
import torch
from olmocr.prompts import build_no_anchoring_v4_yaml_prompt
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from PIL import Image
import fitz  # pymupdf
import base64
from io import BytesIO
import yaml
import re

PDF_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/raw/pdfs")
OUT_DIR = Path("/data/nfs/ruggsea/ocr-it-pub-admin/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading olmOCR model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "allenai/olmOCR-2-7B-1025", torch_dtype=torch.bfloat16
).eval().cuda()
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

# Get the prompt template
PROMPT_TEMPLATE = build_no_anchoring_v4_yaml_prompt()

def render_page_to_image(pdf_path: str, page_num: int, target_dim: int = 1288) -> Image.Image:
    """Render a PDF page to PIL Image using pymupdf."""
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]  # 0-indexed

    # Calculate scale to get target dimension
    rect = page.rect
    longest_dim = max(rect.width, rect.height)
    scale = target_dim / longest_dim

    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img

def extract_text_from_response(text: str) -> str:
    """Extract natural text from YAML-like response."""
    # Try to parse as YAML
    try:
        # Find the YAML content (may be in code blocks)
        yaml_match = re.search(r'```(?:yaml)?\s*(.*?)```', text, re.DOTALL)
        if yaml_match:
            yaml_content = yaml_match.group(1)
        else:
            yaml_content = text

        data = yaml.safe_load(yaml_content)
        if isinstance(data, dict) and 'natural_text' in data:
            return data['natural_text'] or ""
    except:
        pass

    # Fallback: look for natural_text field
    match = re.search(r'natural_text:\s*[|>]?\s*(.*?)(?:\n\w+:|$)', text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Last fallback: return raw text after removing front matter
    if '---' in text:
        parts = text.split('---')
        if len(parts) > 2:
            return parts[-1].strip()

    return text.strip()

for pdf in sorted(PDF_DIR.glob("*.pdf")):
    out_path = OUT_DIR / f"olmocr_{pdf.stem}.txt"
    if out_path.exists():
        print(f"Skipping {pdf.name} (already processed)")
        continue

    print(f"Processing {pdf.name}...")
    doc = fitz.open(pdf)
    num_pages = len(doc)
    doc.close()

    texts = []

    for page_num in range(1, num_pages + 1):
        try:
            img = render_page_to_image(str(pdf), page_num, 1288)
        except Exception as e:
            print(f"  Page {page_num} render error: {e}")
            continue

        # Build conversation for Qwen2.5-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": PROMPT_TEMPLATE}
                ]
            }
        ]

        # Apply chat template
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            images=[img],
            return_tensors="pt",
            padding=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=4096,
                do_sample=False
            )

        # Decode output
        response = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        # Extract text
        page_text = extract_text_from_response(response)
        texts.append(f"--- Page {page_num} ---\n{page_text}")

        print(f"  Page {page_num}: {len(page_text)} chars")

    out_path.write_text("\n\n".join(texts))
    print(f"  Saved to {out_path.name} ({len(texts)} pages)")

print("olmOCR complete!")
