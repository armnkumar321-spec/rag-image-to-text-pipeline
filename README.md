# RAG Assignment · Image-to-Text Pipeline

A RAG assistant over documents whose text lives inside images (scanned PDFs / page photos).

| Step | Name | Status |
|---|---|---|
| 1 | Input data — scanned PDF / page images | ✅ |
| 2 | Load & Extract — image → text (OCR), page number kept | ✅ |
| 3 | Clean — whitespace · header & footer · page number · duplicate text · normalization | ✅ |
| 4 | Semantic chunking (SBERT similarity between sentences, never crosses pages) | ✅ |
| 5 | Embed (SBERT `all-MiniLM-L6-v2`) | ✅ |
| 6 | Vector store (ChromaDB, cosine) | ✅ |
| 7 | Hybrid retrieval (BM25 + dense, RRF, K=3) + answer with page citation / refusal | ✅ |
| 8 | Evaluation: Naive RAG vs Required (Hit Rate@3, MRR, Correctness, Faithfulness, Refusal Rate) | ✅ |

## Setup (macOS)

```bash
brew install tesseract                # the OCR engine itself
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/make_sample_pdf.py     # optional: creates data/sample_scanned.pdf (image-only)
python main.py                        # full run STEP 0-8 -> terminal_output.txt, results.csv
python main.py --ask "your question"  # add an instructor question
export GEMINI_API_KEY=...             # optional: LLM answers (otherwise extractive)
python main.py data/notes.pdf         # one PDF
python main.py data/chapter1/         # a folder of page images (page order = file-name order)
python main.py --mode auto            # use a PDF's own text layer when it has one
python main.py --lang eng+hin         # multi-language OCR (brew install tesseract-lang)
python -m pytest -q                   # tests
python webapp.py                      # browser UI at http://127.0.0.1:8000
```

**Browser UI** (`webapp.py`, standard library only): upload a scanned PDF or page images,
see Step 1 / Step 2 (per-page OCR confidence) / Step 3 stats and raw-vs-clean text page by page.

The terminal prints one block per step. Outputs go to `output/`:

| File | Content |
|---|---|
| `pages_raw.jsonl` | step 2 — one JSON per page: `doc_id, source, page_number, text, method, ocr_confidence` |
| `pages_clean.jsonl` | step 3 — same records, cleaned text (input for step 4) |
| `clean_report.json` | what the cleaner removed, incl. detected header/footer patterns |

## Project layout

```
main.py                    CLI, prints one block per step
webapp.py + web/index.html browser UI for steps 1-3
rag_pipeline/
  config.py                every tunable value (DPI, language, thresholds)
  models.py                Page dataclass + JSONL save/load
  loader.py                step 1 (discover inputs) + step 2 (render + OCR)
  cleaner.py               step 3
  logging_utils.py         terminal output blocks
scripts/make_sample_pdf.py synthetic scanned PDF for testing
tests/test_cleaner.py
```

## Design decisions

**Step 2 – OCR**
- PDF pages are rendered at **300 DPI** with PyMuPDF (no poppler dependency), then OCR'd by Tesseract (`--oem 3 --psm 3`).
- Preprocessing: EXIF rotation fix, grayscale, upscale small images, autocontrast.
- Text is rebuilt from Tesseract's block → paragraph → line structure, so **line breaks survive** (the cleaner needs them to find headers/footers).
- Every page keeps its **1-based `page_number`** from extraction to the final citation. Mean word confidence is stored per page and low-confidence pages are flagged.

**Step 3 – Clean** (order matters)
1. **Text normalization** — Unicode NFC, ligatures (`ﬁ`→`fi`), smart quotes, dashes, bullets, invisible chars (zero-width, BOM, soft hyphen), control chars. Runs first so later comparisons see identical characters.
2. **Page numbers** — `12`, `- 12 -`, `Page 3 of 10`, `3/10`, roman `xii`. Searched **only in the top/bottom zone**, so numbers in body text and tables survive. OCR junk from ruled lines (`a ES`) is removed in the same zone.
3. **Header & footer** — a line is boilerplate if it shows up at the top/bottom of ≥ 50 % of a document's pages. Matching is fuzzy (≥ 0.85 similarity) with digits ignored, so `Unit 1 – p.14` matches `Unit 1 – p.15` despite OCR noise. Only short edge blocks (≤ 2 lines) are candidates, so a real paragraph that happens to repeat at the bottom of pages is never deleted as a "footer".
4. **Duplicate text** — repeated consecutive lines (OCR artifact), repeated paragraphs across the document (the **first** copy is kept, so citations point to where the text first appears), and fully duplicate pages.
5. **Whitespace** — end-of-line de-hyphenation (`hard-\nware` → `hardware`), wrapped lines re-flowed into paragraphs, list items kept on their own lines, extra spaces / blank lines collapsed. Runs last because steps 2–3 need the original line layout.
