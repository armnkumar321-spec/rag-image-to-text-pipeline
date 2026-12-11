"""Run the RAG indexing pipeline (steps 1-3 for now).

Usage
    python main.py                         # everything inside ./data
    python main.py data/notes.pdf          # one PDF
    python main.py data/chapter1/          # a folder of page images
    python main.py data/ --mode auto       # use PDF text layer when present, OCR otherwise
    python main.py data/ --lang eng+hin    # multi-language OCR
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from rag_pipeline.cleaner import clean_pages
from rag_pipeline.config import SETTINGS
from rag_pipeline.loader import check_tesseract, discover_inputs, extract_document
from rag_pipeline.logging_utils import get_logger, kv, preview, step_header
from rag_pipeline.models import save_pages

log = get_logger()


def parse_args():
    ap = argparse.ArgumentParser(description="Image-to-Text RAG pipeline (steps 1-3)")
    ap.add_argument("input", nargs="?", default=str(SETTINGS.paths.data_dir),
                    help="PDF, image, or folder (default: ./data)")
    ap.add_argument("--out", default=str(SETTINGS.paths.output_dir), help="output folder")
    ap.add_argument("--mode", choices=["ocr", "auto"], default=SETTINGS.ocr.mode,
                    help="ocr = always OCR (default); auto = use PDF text layer if present")
    ap.add_argument("--dpi", type=int, default=SETTINGS.ocr.dpi)
    ap.add_argument("--lang", default=SETTINGS.ocr.language)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    ocr_cfg = replace(SETTINGS.ocr, mode=args.mode, dpi=args.dpi, language=args.lang)
    out_dir = Path(args.out)

    # ------------------------------------------------------------- STEP 1
    step_header(1, "INPUT DATA")
    try:
        docs = discover_inputs(Path(args.input))
    except (FileNotFoundError, ValueError) as e:
        log.error(str(e))
        return 1
    kv("Input path", args.input)
    kv("Documents found", len(docs))
    for d in docs:
        kv(f"  - {d.doc_id}", f"{d.kind}, {len(d.files)} file(s)")

    # ------------------------------------------------------------- STEP 2
    step_header(2, "LOAD & EXTRACT  (image -> text via OCR, page number kept)")
    try:
        kv("Tesseract version", check_tesseract())
    except RuntimeError as e:
        log.error(str(e))
        return 1
    kv("Mode / DPI / language", f"{ocr_cfg.mode} / {ocr_cfg.dpi} / {ocr_cfg.language}")

    t0 = time.time()
    raw_pages = []
    for d in docs:
        pages = extract_document(d, ocr_cfg)
        raw_pages.extend(pages)
        for p in pages:
            conf = f"conf {p.ocr_confidence:5.1f}" if p.ocr_confidence is not None else "text layer"
            print(f"  [{p.doc_id}] page {p.page_number:>3}  {len(p.text):>6} chars  {conf}")

    raw_path = save_pages(raw_pages, out_dir / "pages_raw.jsonl")
    confs = [p.ocr_confidence for p in raw_pages if p.ocr_confidence is not None]
    kv("Pages extracted", len(raw_pages))
    kv("Mean OCR confidence", f"{sum(confs) / len(confs):.1f}" if confs else "n/a")
    kv("Time", f"{time.time() - t0:.1f}s")
    kv("Saved", raw_path)
    if raw_pages:
        print("  Sample (raw, page 1):")
        preview(raw_pages[0].text)

    # ------------------------------------------------------------- STEP 3
    step_header(3, "CLEAN")
    clean, report = clean_pages(raw_pages)
    clean_path = save_pages(clean, out_dir / "pages_clean.jsonl")

    kv("Page-number lines removed", report.get("page_number_lines_removed", 0))
    kv("OCR noise lines removed", report.get("ocr_noise_lines_removed", 0))
    kv("Header/footer lines removed", report.get("header_footer_lines_removed", 0))
    kv("Duplicate lines removed", report.get("duplicate_lines_removed", 0))
    kv("Duplicate paragraphs removed", report.get("duplicate_paragraphs_removed", 0))
    kv("Duplicate pages emptied", report.get("duplicate_pages", 0))
    for doc_id, lines in report["boilerplate"].items():
        kv(f"Header/footer patterns [{doc_id}]", lines if lines else "none detected")
    before, after = report.get("chars_before", 0), report.get("chars_after", 0)
    if before:
        kv("Characters", f"{before} -> {after} ({100 * (before - after) / before:.1f}% removed)")
    kv("Saved", clean_path)

    with (out_dir / "clean_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    non_empty = [p for p in clean if p.text]
    if non_empty:
        print(f"  Sample (clean, page {non_empty[0].page_number}):")
        preview(non_empty[0].text)

    print("\nDone. Next: step 4 (semantic chunking) reads output/pages_clean.jsonl\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
