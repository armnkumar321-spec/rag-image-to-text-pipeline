"""Browser UI for the pipeline (steps 1-3). Standard library only - nothing extra to install.

    python webapp.py            -> opens http://127.0.0.1:8000

Upload a scanned PDF or page images (or use the sample in ./data) and see
Step 1 (input), Step 2 (OCR per page, confidence) and Step 3 (raw vs clean text).
"""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from rag_pipeline.cleaner import clean_pages
from rag_pipeline.config import SETTINGS
from rag_pipeline.loader import check_tesseract, discover_inputs, extract_document
from rag_pipeline.models import save_pages

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
INDEX_HTML = ROOT / "web" / "index.html"
HOST, PORT = "127.0.0.1", 8000
MAX_UPLOAD = 50 * 1024 * 1024  # 50 MB per file
ALLOWED = set(SETTINGS.inputs.pdf_extensions) | set(SETTINGS.inputs.image_extensions)


def run_pipeline(input_path: Path, mode: str, dpi: int, lang: str) -> dict:
    ocr_cfg = replace(SETTINGS.ocr, mode=mode, dpi=dpi, language=lang)

    # Step 1
    docs = discover_inputs(input_path)
    step1 = {"input": input_path.name,
             "documents": [{"doc_id": d.doc_id, "kind": d.kind, "files": [f.name for f in d.files]}
                           for d in docs]}

    # Step 2
    t0 = time.time()
    tess = check_tesseract()
    raw = []
    for d in docs:
        raw.extend(extract_document(d, ocr_cfg))
    confs = [p.ocr_confidence for p in raw if p.ocr_confidence is not None]
    out_dir = SETTINGS.paths.output_dir
    save_pages(raw, out_dir / "pages_raw.jsonl")
    step2 = {"tesseract": tess, "mode": mode, "dpi": dpi, "lang": lang,
             "seconds": round(time.time() - t0, 2),
             "mean_conf": round(sum(confs) / len(confs), 1) if confs else None}

    # Step 3
    clean, report = clean_pages(raw)
    save_pages(clean, out_dir / "pages_clean.jsonl")
    with (out_dir / "clean_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    clean_by_key = {(p.doc_id, p.page_number): p for p in clean}
    pages = []
    for p in raw:
        c = clean_by_key[(p.doc_id, p.page_number)]
        pages.append({"doc_id": p.doc_id, "source": p.source, "page_number": p.page_number,
                      "method": p.method, "conf": p.ocr_confidence,
                      "raw": p.text, "clean": c.text,
                      "duplicate_of": c.metadata.get("duplicate_of_page")})
    return {"step1": step1, "step2": step2, "step3": report, "pages": pages,
            "saved": str(out_dir)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter terminal
        print("  [web]", fmt % args)

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path in ("/", "/index.html"):
            body = INDEX_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/api/upload":
                return self._upload(q)
            if url.path == "/api/run":
                return self._run(q)
            self._json({"error": "not found"}, 404)
        except Exception as e:  # show the real error in the UI instead of a blank page
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _upload(self, q):
        batch = re.sub(r"[^a-f0-9]", "", q.get("batch", ""))[:32]
        name = Path(unquote(q.get("name", ""))).name          # strip any folder parts
        if not batch or not name or Path(name).suffix.lower() not in ALLOWED:
            return self._json({"error": f"Unsupported file: {name}"}, 400)
        size = int(self.headers.get("Content-Length", 0))
        if size <= 0 or size > MAX_UPLOAD:
            return self._json({"error": "File empty or larger than 50 MB"}, 400)
        folder = UPLOADS / batch
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(self.rfile.read(size))
        self._json({"ok": True, "name": name})

    def _run(self, q):
        mode = q.get("mode", "ocr") if q.get("mode") in ("ocr", "auto") else "ocr"
        dpi = max(100, min(600, int(q.get("dpi", 300))))
        lang = re.sub(r"[^a-z+_]", "", q.get("lang", "eng")) or "eng"
        if q.get("sample") == "1":
            path = SETTINGS.paths.data_dir
        else:
            batch = re.sub(r"[^a-f0-9]", "", q.get("batch", ""))[:32]
            path = UPLOADS / batch
            if not batch or not path.is_dir():
                return self._json({"error": "Upload a file first"}, 400)
        self._json(run_pipeline(path, mode, dpi, lang))


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"\n  RAG pipeline UI running at {url}   (Ctrl+C to stop)\n")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped")


if __name__ == "__main__":
    main()
