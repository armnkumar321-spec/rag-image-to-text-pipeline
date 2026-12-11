"""Image-to-Text RAG pipeline - full run, STEP 0 to STEP 8.

    python main.py                                  # data/ + golden_test_set.csv
    python main.py --ask "your question here"       # extra (instructor) question in STEP 7
    python main.py data/notes.pdf --golden my_golden.csv

Prints one block per step and saves the same text to terminal_output.txt,
plus results.csv (evaluation) and output/ (pages, chunks, Chroma index).

Set GEMINI_API_KEY to generate answers with Gemini; without it answers are extractive.
"""

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from rag_pipeline.cleaner import clean_pages
from rag_pipeline.config import PROJECT_ROOT, SETTINGS
from rag_pipeline.loader import check_tesseract, discover_inputs, extract_document
from rag_pipeline.logging_utils import get_logger, kv, preview, step_header
from rag_pipeline.models import save_pages

log = get_logger()

DEMO_QUESTIONS = [
    "What is a process?",
    "Which CPU scheduling algorithms are common?",
    "What is the capital of France?",          # not in the document -> must refuse
]


class Tee:
    """Write everything printed to the terminal AND to terminal_output.txt."""
    def __init__(self, path: Path):
        self.file = path.open("w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def parse_args():
    ap = argparse.ArgumentParser(description="Image-to-Text RAG pipeline (steps 0-8)")
    ap.add_argument("input", nargs="?", default=str(SETTINGS.paths.data_dir))
    ap.add_argument("--golden", default=str(PROJECT_ROOT / "golden_test_set.csv"))
    ap.add_argument("--ask", action="append", default=[], help="extra question (repeatable)")
    ap.add_argument("--mode", choices=["ocr", "auto"], default=SETTINGS.ocr.mode)
    ap.add_argument("--dpi", type=int, default=SETTINGS.ocr.dpi)
    ap.add_argument("--lang", default=SETTINGS.ocr.language)
    ap.add_argument("--k", type=int, default=3)
    return ap.parse_args()


def show_hits(hits):
    for r, h in enumerate(hits, 1):
        ranks = f"bm25 #{h.bm25_rank or '-'}, dense #{h.dense_rank or '-'}"
        print(f"    {r}. [page {h.chunk.page_number}] score {h.score:.4f}  cos {h.dense:.3f}  ({ranks})")
        print(f"       {h.chunk.text[:110]}{'...' if len(h.chunk.text) > 110 else ''}")


def main() -> int:
    args = parse_args()
    out_dir = SETTINGS.paths.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(PROJECT_ROOT / "terminal_output.txt")
    t_start = time.time()
    ocr_cfg = replace(SETTINGS.ocr, mode=args.mode, dpi=args.dpi, language=args.lang)

    # ---------------------------------------------------------------- STEP 0
    step_header(0, "RUN INFO")
    try:
        tess = check_tesseract()
        docs = discover_inputs(Path(args.input))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        log.error(str(e))
        return 1
    from rag_pipeline.generator import Generator
    generator = Generator()
    kv("Started", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    kv("Python / OS", f"{platform.python_version()} / {platform.system()} {platform.machine()}")
    kv("Tesseract", tess)
    kv("Input", args.input)
    for d in docs:
        kv(f"  - {d.doc_id}", f"{d.kind}, {len(d.files)} file(s)")
    kv("OCR mode / DPI / lang", f"{ocr_cfg.mode} / {ocr_cfg.dpi} / {ocr_cfg.language}")
    kv("Embedding model", "sentence-transformers/all-MiniLM-L6-v2")
    kv("Vector store", "ChromaDB (cosine)")
    kv("Retrieval", f"Hybrid BM25 + dense, RRF, top K = {args.k}")
    kv("Answer generator", generator.backend)

    # ---------------------------------------------------------------- STEP 1
    step_header(1, "LOAD & EXTRACT  (image -> text via OCR, page number kept)")
    t0 = time.time()
    raw = []
    for d in docs:
        pages = extract_document(d, ocr_cfg)
        raw.extend(pages)
        for p in pages:
            conf = f"conf {p.ocr_confidence:5.1f}" if p.ocr_confidence is not None else "text layer"
            print(f"  [{p.doc_id}] page {p.page_number:>3}  {len(p.text):>6} chars  {conf}")
    confs = [p.ocr_confidence for p in raw if p.ocr_confidence is not None]
    kv("Pages extracted", len(raw))
    kv("Mean OCR confidence", f"{sum(confs) / len(confs):.1f}" if confs else "n/a")
    kv("Time", f"{time.time() - t0:.1f}s")
    kv("Saved", save_pages(raw, out_dir / "pages_raw.jsonl").relative_to(PROJECT_ROOT))

    # ---------------------------------------------------------------- STEP 2
    step_header(2, "CLEAN")
    clean, report = clean_pages(raw)
    save_pages(clean, out_dir / "pages_clean.jsonl")
    with (out_dir / "clean_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    kv("Whitespace / normalization", "applied to all pages")
    kv("Page-number lines removed", report.get("page_number_lines_removed", 0))
    kv("Header/footer lines removed", report.get("header_footer_lines_removed", 0))
    kv("OCR noise lines removed", report.get("ocr_noise_lines_removed", 0))
    kv("Duplicate lines removed", report.get("duplicate_lines_removed", 0))
    kv("Duplicate paragraphs removed", report.get("duplicate_paragraphs_removed", 0))
    for doc_id, pats in report["boilerplate"].items():
        kv(f"Header/footer [{doc_id}]", pats or "none detected")
    b, a = report.get("chars_before", 0), report.get("chars_after", 0)
    kv("Characters", f"{b} -> {a} ({100 * (b - a) / b:.1f}% removed)" if b else "0")
    pages_ok = [p for p in clean if p.text]
    if pages_ok:
        print(f"  Sample (clean, page {pages_ok[0].page_number}):")
        preview(pages_ok[0].text, 200)

    # ---------------------------------------------------------------- STEP 3
    step_header(3, "CHUNK  (semantic chunking)")
    from rag_pipeline.chunker import semantic_chunk
    from rag_pipeline.embedder import Embedder
    embedder = Embedder()
    chunks = semantic_chunk(pages_ok, embedder)
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    lens = [len(c.text) for c in chunks]
    kv("Chunks created", len(chunks))
    kv("Chars per chunk min/avg/max", f"{min(lens)} / {sum(lens) // len(lens)} / {max(lens)}")
    for c in chunks[:3]:
        print(f"  {c.chunk_id:<24} page {c.page_number}  {c.text[:70]}...")

    # ---------------------------------------------------------------- STEP 4
    step_header(4, "EMBED  (Sentence Transformers / SBERT)")
    t0 = time.time()
    vectors = embedder.encode([c.text for c in chunks])
    kv("Model", embedder.model_name)
    kv("Vectors", f"{vectors.shape[0]} x {vectors.shape[1]}  (L2-normalised)")
    kv("Time", f"{time.time() - t0:.2f}s")

    # ---------------------------------------------------------------- STEP 5
    step_header(5, "VECTOR STORE  (ChromaDB)")
    from rag_pipeline.vector_store import VectorStore
    store = VectorStore(out_dir / "chroma")
    count = store.rebuild(chunks, vectors)
    kv("Collection", store.name)
    kv("Distance", "cosine")
    kv("Documents stored", count)
    kv("Path", (out_dir / "chroma").relative_to(PROJECT_ROOT))

    # ---------------------------------------------------------------- STEP 6
    step_header(6, f"RETRIEVE  (Hybrid: BM25 + dense, RRF, top K = {args.k})")
    from rag_pipeline.retriever import Retriever
    retriever = Retriever(chunks, store, embedder, k=args.k)
    questions = DEMO_QUESTIONS + args.ask
    retrieved = {}
    for q in questions:
        retrieved[q] = retriever.hybrid(q)
        print(f"  Q: {q}")
        show_hits(retrieved[q])

    # ---------------------------------------------------------------- STEP 7
    step_header(7, "ANSWERS  (only from retrieved context, page cited, refuse if absent)")
    kv("Generator", generator.backend)
    for q in questions:
        ans = generator.answer(q, retrieved[q])
        print(f"\n  Q: {q}")
        print(f"  A: {ans.text}")
        print(f"     cited pages: {ans.pages or '-'}   refused: {ans.refused}")

    # ---------------------------------------------------------------- STEP 8
    step_header(8, "EVALUATION  (golden test set, K = 3): Naive RAG vs Required pipeline")
    from rag_pipeline.evaluation import evaluate, load_golden, write_results
    golden = load_golden(Path(args.golden))
    n_ref = sum(g["should_refuse"] for g in golden)
    kv("Golden set", f"{args.golden.split('/')[-1]}: {len(golden)} questions "
                     f"({len(golden) - n_ref} answerable, {n_ref} to refuse)")
    results = {
        "A. Naive RAG (dense top-3)": evaluate(golden, retriever.naive, generator),
        "B. Required (hybrid RRF top-3)": evaluate(golden, retriever.hybrid, generator),
    }
    names = list(next(iter(results.values()))["metrics"])
    print()
    print(f"  {'Metric':<22}" + "".join(f"{p.split(' (')[0]:>16}" for p in results))
    print("  " + "-" * (22 + 16 * len(results)))
    for n in names:
        print(f"  {n:<22}" + "".join(f"{results[p]['metrics'][n]:>16.3f}" for p in results))
    print()
    print("  Per question (B. Required):")
    for r in results["B. Required (hybrid RRF top-3)"]["rows"]:
        tag = ("refused OK" if r["refused"] else "NOT refused") if r["should_refuse"] else \
              f"hit={'Y' if r['hit'] else 'N'} correct={'Y' if r['correct'] else 'N'}"
        print(f"    - {r['question'][:52]:<52} pages [{r['retrieved_pages']}]  {tag}")
    write_results(PROJECT_ROOT / "results.csv", results)
    kv("Saved", "results.csv")

    print("\n" + "=" * 72)
    print(f" RUN COMPLETE  in {time.time() - t_start:.1f}s  |  terminal_output.txt, results.csv saved")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
