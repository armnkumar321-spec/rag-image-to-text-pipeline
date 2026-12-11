"""Step 1 (Input data) + Step 2 (Load & Extract: image -> text via OCR, keep page number).

Supported inputs
    * Scanned PDF            -> every page rendered to an image at `dpi`, then OCR'd
    * Folder of page images  -> each image is one page; page order = natural sort of file names
                                (page_1.png, page_2.png, ..., page_10.png)
"""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

try:                         # PyMuPDF renders PDF pages without needing poppler
    import pymupdf as fitz   # new import name (PyMuPDF >= 1.24)
except ImportError:          # pragma: no cover
    import fitz
import pytesseract
from PIL import Image, ImageOps

from .config import SETTINGS, InputConfig, OCRConfig
from .logging_utils import get_logger
from .models import Page

log = get_logger()


# --------------------------------------------------------------------------- #
# Step 1 - discover input
# --------------------------------------------------------------------------- #
@dataclass
class InputDocument:
    doc_id: str
    kind: str                # "pdf" or "images"
    files: List[Path]        # 1 file for pdf, N files (already in page order) for images


def _natural_key(path: Path):
    """page_2.png < page_10.png (plain sort would put 10 before 2)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def discover_inputs(input_path: Path, cfg: InputConfig = SETTINGS.inputs) -> List[InputDocument]:
    """Turn a file or folder into a list of documents.

    * a .pdf file                      -> one document
    * a single image                   -> one document with one page
    * a folder                         -> each PDF is a document; all loose images in the
                                          folder form ONE document (pages in name order);
                                          each sub-folder of images is its own document
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    def is_pdf(p: Path) -> bool:
        return p.suffix.lower() in cfg.pdf_extensions

    def is_img(p: Path) -> bool:
        return p.suffix.lower() in cfg.image_extensions

    if input_path.is_file():
        if is_pdf(input_path):
            return [InputDocument(input_path.stem, "pdf", [input_path])]
        if is_img(input_path):
            return [InputDocument(input_path.stem, "images", [input_path])]
        raise ValueError(f"Unsupported file type: {input_path.suffix}")

    docs: List[InputDocument] = []
    entries = sorted((p for p in input_path.iterdir() if not p.name.startswith(".")), key=_natural_key)

    for p in entries:
        if p.is_file() and is_pdf(p):
            docs.append(InputDocument(p.stem, "pdf", [p]))

    loose_images = [p for p in entries if p.is_file() and is_img(p)]
    if loose_images:
        docs.append(InputDocument(input_path.name, "images", loose_images))

    for sub in (p for p in entries if p.is_dir()):
        imgs = sorted((p for p in sub.iterdir() if p.is_file() and is_img(p)), key=_natural_key)
        if imgs:
            docs.append(InputDocument(sub.name, "images", imgs))

    if not docs:
        raise ValueError(f"No PDF or image files found in {input_path}")
    return docs


# --------------------------------------------------------------------------- #
# Step 2 - OCR helpers
# --------------------------------------------------------------------------- #
def check_tesseract() -> str:
    """Fail early with a helpful message instead of a stack trace mid-run."""
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "Tesseract OCR engine not found.\n"
            "  macOS : brew install tesseract\n"
            "  Ubuntu: sudo apt install tesseract-ocr\n"
            "  Windows: https://github.com/UB-Mannheim/tesseract/wiki"
        )
    return str(pytesseract.get_tesseract_version())


def preprocess_for_ocr(img: Image.Image, cfg: OCRConfig) -> Image.Image:
    """Cheap, safe preprocessing that reliably improves tesseract accuracy."""
    img = ImageOps.exif_transpose(img)            # respect phone-camera rotation
    img = img.convert("L")                        # grayscale
    if img.width < cfg.min_image_width:           # tesseract likes ~300 DPI glyph sizes
        scale = cfg.min_image_width / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=1)    # stretch faded scans
    return img


def ocr_image(img: Image.Image, cfg: OCRConfig) -> Tuple[str, float]:
    """Return (text, mean word confidence). Layout (lines/paragraphs) is preserved."""
    img = preprocess_for_ocr(img, cfg)
    data = pytesseract.image_to_data(
        img, lang=cfg.language, config=cfg.tesseract_config, output_type=pytesseract.Output.DICT
    )

    # Rebuild text from tesseract's block/paragraph/line structure so that
    # line breaks survive - the cleaner needs lines to spot headers/footers.
    lines: Dict[Tuple[int, int, int], List[str]] = {}
    confs: List[float] = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confs.append(conf)

    out: List[str] = []
    prev_para = None
    for (block, par, _line), words in lines.items():
        para = (block, par)
        if prev_para is not None and para != prev_para:
            out.append("")                         # blank line between paragraphs
        out.append(" ".join(words))
        prev_para = para

    mean_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
    return "\n".join(out), mean_conf


# --------------------------------------------------------------------------- #
# Step 2 - extract per document type
# --------------------------------------------------------------------------- #
def _extract_pdf(doc: InputDocument, cfg: OCRConfig) -> List[Page]:
    pages: List[Page] = []
    pdf_path = doc.files[0]
    with fitz.open(pdf_path) as pdf:
        for index, pdf_page in enumerate(pdf):
            page_no = index + 1

            if cfg.mode == "auto":
                layer = pdf_page.get_text("text").strip()
                if len(layer) >= cfg.min_text_layer_chars:
                    pages.append(Page(doc.doc_id, pdf_path.name, page_no, layer, method="text_layer"))
                    continue

            pix = pdf_page.get_pixmap(dpi=cfg.dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text, conf = ocr_image(img, cfg)
            pages.append(Page(doc.doc_id, pdf_path.name, page_no, text, "ocr", conf,
                              {"dpi": cfg.dpi, "size_px": [pix.width, pix.height]}))
    return pages


def _extract_images(doc: InputDocument, cfg: OCRConfig) -> List[Page]:
    pages: List[Page] = []
    for index, path in enumerate(doc.files):
        with Image.open(path) as img:
            text, conf = ocr_image(img, cfg)
            size = list(img.size)
        pages.append(Page(doc.doc_id, path.name, index + 1, text, "ocr", conf, {"size_px": size}))
    return pages


def extract_document(doc: InputDocument, cfg: OCRConfig = SETTINGS.ocr) -> List[Page]:
    pages = _extract_pdf(doc, cfg) if doc.kind == "pdf" else _extract_images(doc, cfg)
    for p in pages:
        if p.method == "ocr" and p.ocr_confidence is not None and p.ocr_confidence < cfg.low_confidence_warning:
            log.warning(f"{p.source} p.{p.page_number}: low OCR confidence ({p.ocr_confidence})")
        if not p.text.strip():
            log.warning(f"{p.source} p.{p.page_number}: no text extracted (blank page?)")
    return pages
