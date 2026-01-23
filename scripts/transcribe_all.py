#!/usr/bin/env python3
"""
Transcribe all PDFs using multiple OCR models.
Saves output to data/processed/{model_name}_{pdf_name}.txt
Cleans GPU memory after each model.
"""

import gc
import subprocess
import time
from pathlib import Path

import torch

PDF_DIR = Path(__file__).parent.parent / "data/raw/pdfs"
OUTPUT_DIR = Path(__file__).parent.parent / "data/processed"
OUTPUT_DIR.mkdir(exist_ok=True)

pdf_files = sorted(PDF_DIR.glob("*.pdf"))
print(f"Found {len(pdf_files)} PDFs: {[p.name for p in pdf_files]}")


def clean_gpu():
    """Clean GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"GPU memory cleared. Allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB")


def save_result(model_name: str, pdf_path: Path, text: str, elapsed: float):
    """Save OCR result to file."""
    out_path = OUTPUT_DIR / f"{model_name}_{pdf_path.stem}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Model: {model_name}\n")
        f.write(f"# PDF: {pdf_path.name}\n")
        f.write(f"# Time: {elapsed:.2f}s\n")
        f.write(f"# Chars: {len(text)}\n")
        f.write("#" + "="*60 + "\n\n")
        f.write(text)
    print(f"  Saved: {out_path.name} ({len(text):,} chars)")


def pdf_to_images(pdf_path: Path, dpi: int = 150):
    """Convert PDF to images using pymupdf."""
    import fitz  # pymupdf
    doc = fitz.open(pdf_path)
    images = []
    for page in doc:
        mat = fitz.Matrix(dpi/72, dpi/72)
        pix = page.get_pixmap(matrix=mat)
        from PIL import Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images


# ============================================================
# 1. PaddleOCR (Top scorer: 92.86)
# ============================================================
def run_paddleocr():
    print("\n" + "="*60)
    print("1. PADDLEOCR")
    print("="*60)

    try:
        from paddleocr import PaddleOCR

        print("Loading PaddleOCR...")
        ocr = PaddleOCR(use_angle_cls=True, lang='it', use_gpu=True, show_log=False)

        for pdf_path in pdf_files:
            print(f"\nProcessing: {pdf_path.name}")
            start = time.time()

            # Convert PDF to images first
            images = pdf_to_images(pdf_path)

            texts = []
            for img in images:
                import numpy as np
                img_array = np.array(img)
                result = ocr.ocr(img_array, cls=True)

                if result and result[0]:
                    page_texts = []
                    for line in result[0]:
                        if line and len(line) >= 2:
                            page_texts.append(line[1][0])
                    texts.append("\n".join(page_texts))

            text = "\n\n---\n\n".join(texts)
            elapsed = time.time() - start
            save_result("paddleocr", pdf_path, text, elapsed)

    except Exception as e:
        print(f"PaddleOCR failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        clean_gpu()


# ============================================================
# 2. MinerU (Score: 90.67)
# ============================================================
def run_mineru():
    print("\n" + "="*60)
    print("2. MINERU")
    print("="*60)

    try:
        from magic_pdf.data.dataset import PymuDocDataset
        from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze

        for pdf_path in pdf_files:
            print(f"\nProcessing: {pdf_path.name}")
            start = time.time()

            # Read PDF bytes
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()

            # Create dataset and run analysis
            ds = PymuDocDataset(pdf_bytes)

            # Use the apply method with doc_analyze
            result = ds.apply(doc_analyze, ocr=True)

            # Get markdown from result
            if hasattr(result, 'get_markdown'):
                text = result.get_markdown()
            elif hasattr(result, 'pipe_ocr_mode'):
                pipe_result = result.pipe_ocr_mode(None)
                text = pipe_result.get_markdown()
            else:
                # Try to extract text directly
                text = str(result)

            elapsed = time.time() - start
            save_result("mineru", pdf_path, text, elapsed)

    except Exception as e:
        print(f"MinerU failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        clean_gpu()


# ============================================================
# 3. Surya OCR (CLI)
# ============================================================
def run_surya():
    print("\n" + "="*60)
    print("3. SURYA OCR (via CLI)")
    print("="*60)

    try:
        import tempfile
        import json

        for pdf_path in pdf_files:
            print(f"\nProcessing: {pdf_path.name}")
            start = time.time()

            with tempfile.TemporaryDirectory() as tmpdir:
                # Run surya CLI
                result = subprocess.run(
                    ["surya_ocr", str(pdf_path), "--output_dir", tmpdir],
                    capture_output=True,
                    text=True,
                    timeout=300
                )

                # Find output JSON
                json_files = list(Path(tmpdir).glob("**/*.json"))

                texts = []
                for jf in json_files:
                    with open(jf) as f:
                        data = json.load(f)

                    # Extract text from surya JSON output
                    if isinstance(data, dict):
                        for page_key, page_data in data.items():
                            if isinstance(page_data, dict) and 'text_lines' in page_data:
                                for line in page_data['text_lines']:
                                    if isinstance(line, dict) and 'text' in line:
                                        texts.append(line['text'])
                            elif isinstance(page_data, list):
                                for line in page_data:
                                    if isinstance(line, dict) and 'text' in line:
                                        texts.append(line['text'])
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and 'text' in item:
                                texts.append(item['text'])

                text = "\n".join(texts) if texts else f"CLI output:\n{result.stdout}\n{result.stderr}"

            elapsed = time.time() - start
            save_result("surya", pdf_path, text, elapsed)

    except Exception as e:
        print(f"Surya failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        clean_gpu()


# ============================================================
# 4. GOT-OCR 2.0 (via transformers)
# ============================================================
def run_got_ocr():
    print("\n" + "="*60)
    print("4. GOT-OCR 2.0")
    print("="*60)

    try:
        from transformers import AutoModel, AutoTokenizer
        import tempfile

        print("Loading GOT-OCR 2.0...")
        tokenizer = AutoTokenizer.from_pretrained(
            "stepfun-ai/GOT-OCR2_0",
            trust_remote_code=True
        )
        model = AutoModel.from_pretrained(
            "stepfun-ai/GOT-OCR2_0",
            trust_remote_code=True,
            device_map="cuda",
            torch_dtype=torch.bfloat16
        ).eval()

        for pdf_path in pdf_files:
            print(f"\nProcessing: {pdf_path.name}")
            start = time.time()

            images = pdf_to_images(pdf_path)
            texts = []

            for i, img in enumerate(images):
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    img.save(tmp.name)
                    page_text = model.chat(tokenizer, tmp.name, ocr_type='ocr')
                    texts.append(page_text)
                    Path(tmp.name).unlink()

            text = "\n\n---\n\n".join(texts)
            elapsed = time.time() - start
            save_result("got_ocr", pdf_path, text, elapsed)

        del model, tokenizer

    except Exception as e:
        print(f"GOT-OCR failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        clean_gpu()


# ============================================================
# 5. marker-pdf (uses surya internally)
# ============================================================
def run_marker():
    print("\n" + "="*60)
    print("5. MARKER-PDF")
    print("="*60)

    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict

        print("Loading Marker models...")
        models = create_model_dict()
        converter = PdfConverter(artifact_dict=models)

        for pdf_path in pdf_files:
            print(f"\nProcessing: {pdf_path.name}")
            start = time.time()

            result = converter(str(pdf_path))
            text = result.markdown if hasattr(result, 'markdown') else str(result)

            elapsed = time.time() - start
            save_result("marker", pdf_path, text, elapsed)

        del converter, models

    except Exception as e:
        print(f"Marker failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        clean_gpu()


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("OCR TRANSCRIPTION PIPELINE")
    print(f"PDFs: {len(pdf_files)}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*60)

    total_start = time.time()

    # Run each OCR model
    run_paddleocr()
    run_mineru()
    run_surya()
    run_got_ocr()
    run_marker()

    # Final cleanup
    clean_gpu()

    total_elapsed = time.time() - total_start
    print("\n" + "="*60)
    print(f"COMPLETED in {total_elapsed:.1f}s")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("="*60)

    # List outputs
    outputs = sorted(OUTPUT_DIR.glob("*.txt"))
    print(f"\nGenerated {len(outputs)} files:")
    for f in outputs:
        print(f"  {f.name}")
