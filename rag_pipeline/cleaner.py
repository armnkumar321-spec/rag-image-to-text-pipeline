"""Step 3 - Clean.

Order matters, so the five operations run like this:

    1. Text normalization   unicode, ligatures, smart quotes, dashes, invisible chars
                            (first, so every later comparison sees the same characters)
    2. Page numbers         "12", "- 12 -", "Page 3 of 10", "xii" in the top/bottom lines
    3. Header & footer      lines repeated at the top/bottom of many pages (fuzzy match,
                            digits ignored, so "Chapter 2 - p.14" matches "Chapter 2 - p.15")
    4. Duplicate text       repeated lines, repeated paragraphs, whole duplicate pages
    5. Whitespace           de-hyphenation, re-flowing wrapped lines, extra spaces/blank lines
                            (last, because steps 2-3 need the original line structure)

The page_number on every Page is never touched - it is what the LLM cites later.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Dict, List, Set, Tuple

from .config import SETTINGS, CleanConfig
from .models import Page

# --------------------------------------------------------------------------- #
# 1. Text normalization
# --------------------------------------------------------------------------- #
_CHAR_MAP = {
    # ligatures (common in OCR / PDF text)
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "ﬅ": "st", "ﬆ": "st",
    # quotes
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "″": '"', "«": '"', "»": '"',
    # dashes / minus
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    "−": "-",
    # ellipsis
    "…": "...",
    # bullets -> one canonical bullet
    "•": "-", "●": "-", "▪": "-", "■": "-", "◦": "-", "‣": "-",
    "⁃": "-", "·": "-",
    # odd spaces -> normal space
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", "　": " ",
    "\t": " ",
}
_DELETE_CHARS = {"​", "‌", "‍", "⁠", "﻿", "­"}  # zero-width, BOM, soft hyphen
_TRANSLATE = str.maketrans({**_CHAR_MAP, **{c: None for c in _DELETE_CHARS}})
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)        # compose accents (e + ´ -> é)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_TRANSLATE)
    text = _CONTROL.sub("", text)
    return text


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _nonblank_indices(lines: List[str]) -> List[int]:
    return [i for i, l in enumerate(lines) if l.strip()]


def _blocks(lines: List[str]) -> List[List[int]]:
    """Group non-blank line indices into blocks separated by blank lines."""
    blocks, cur = [], []
    for i, l in enumerate(lines):
        if l.strip():
            cur.append(i)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def _edge_indices(lines: List[str], k: int, max_block_lines: int = 2) -> Set[int]:
    """The header/footer zone: up to k lines from the top and from the bottom.

    The very first and last non-blank lines are always in the zone. Beyond that the
    zone only extends through SHORT blocks (<= max_block_lines). Headers and footers
    are short standalone blocks; a real paragraph that happens to sit at the bottom
    of a page is not, so it is never mistaken for a footer.
    """
    idx = _nonblank_indices(lines)
    if not idx:
        return set()
    zone = {idx[0], idx[-1]}
    blocks = _blocks(lines)
    for ordered in (blocks, blocks[::-1]):
        taken = 0
        for block in ordered:
            if len(block) > max_block_lines or taken >= k:
                break
            for i in block[:k - taken]:
                zone.add(i)
            taken += len(block)
    return zone


def _signature(line: str) -> str:
    """Comparable form of a line: lowercase, digits -> #, punctuation dropped."""
    s = re.sub(r"\d+", "#", line.lower())
    s = re.sub(r"[^a-z#]+", " ", s)
    return s.strip()


# --------------------------------------------------------------------------- #
# 2. Page numbers
# --------------------------------------------------------------------------- #
_ROMAN = r"(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"     # 1..99 - enough for front matter
_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^[\s\-\[\(|.]*\d{1,4}[\s\-\]\)|.]*$"),                                   # 12  - 12 -  [12]
    re.compile(r"^(?:page|pg\.?|p\.)\s*\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\.?$", re.I),     # Page 3 / Page 3 of 10
    re.compile(r"^\d{1,4}\s*(?:of|/)\s*\d{1,4}$", re.I),                                  # 3 of 10 / 3/10
    re.compile(rf"^[\s\-\[\(]*(?=[ivxl])({_ROMAN})[\s\-\]\)]*$", re.I),                   # xii
]


def is_page_number_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and len(s) <= 20 and any(p.match(s) for p in _PAGE_NUMBER_PATTERNS)


def is_ocr_noise_line(line: str) -> bool:
    """Ruled lines, stamps and specks OCR into junk like 'a ES', '~—_', '| |'.
    A real line has at least one run of 3+ letters/digits."""
    s = line.strip()
    return bool(s) and not re.search(r"[A-Za-z0-9]{3,}", s)


def remove_page_numbers(text: str, k: int) -> Tuple[str, int, int]:
    """Remove page numbers (and OCR junk) in the top/bottom zone only, so numbers
    inside tables/body text survive. Returns (text, page_numbers, noise_lines)."""
    lines = text.split("\n")
    edges = _edge_indices(lines, k)
    kept, n_page, n_noise = [], 0, 0
    for i, line in enumerate(lines):
        if i in edges and is_page_number_line(line):
            n_page += 1
            continue
        if i in edges and is_ocr_noise_line(line):
            n_noise += 1
            continue
        kept.append(line)
    return "\n".join(kept), n_page, n_noise


# --------------------------------------------------------------------------- #
# 3. Header & footer
# --------------------------------------------------------------------------- #
def find_boilerplate(pages: List[Page], cfg: CleanConfig) -> List[str]:
    """Return signatures of lines that repeat in the edge zone of many pages."""
    if len(pages) < cfg.header_footer_min_pages:
        return []

    clusters: List[str] = []                 # representative signature per cluster
    pages_per_cluster: Dict[int, Set[int]] = defaultdict(set)

    for page_idx, page in enumerate(pages):
        lines = page.text.split("\n")
        for i in _edge_indices(lines, cfg.edge_lines):
            sig = _signature(lines[i])
            if len(sig) < 3:
                continue
            for c_idx, rep in enumerate(clusters):
                if sig == rep or SequenceMatcher(None, sig, rep).ratio() >= cfg.fuzzy_threshold:
                    pages_per_cluster[c_idx].add(page_idx)
                    break
            else:
                clusters.append(sig)
                pages_per_cluster[len(clusters) - 1].add(page_idx)

    needed = max(cfg.header_footer_min_pages, int(cfg.header_footer_min_ratio * len(pages) + 0.999))
    return [clusters[c] for c, pg in pages_per_cluster.items() if len(pg) >= needed]


def remove_header_footer(text: str, boilerplate: List[str], cfg: CleanConfig) -> Tuple[str, List[str]]:
    if not boilerplate:
        return text, []
    lines = text.split("\n")
    edges = _edge_indices(lines, cfg.edge_lines)
    kept, removed = [], []
    for i, line in enumerate(lines):
        if i in edges:
            sig = _signature(line)
            if sig and any(sig == b or SequenceMatcher(None, sig, b).ratio() >= cfg.fuzzy_threshold
                           for b in boilerplate):
                removed.append(line.strip())
                continue
        kept.append(line)
    return "\n".join(kept), removed


# --------------------------------------------------------------------------- #
# 4. Duplicate text
# --------------------------------------------------------------------------- #
def _hash(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()


def remove_consecutive_duplicate_lines(text: str) -> Tuple[str, int]:
    """OCR sometimes emits the same line twice in a row."""
    out, removed, prev = [], 0, None
    for line in text.split("\n"):
        key = line.strip().lower()
        if key and key == prev:
            removed += 1
            continue
        out.append(line)
        prev = key if key else prev
    return "\n".join(out), removed


def remove_duplicate_paragraphs(text: str, seen: Set[str], min_chars: int) -> Tuple[str, int]:
    """Drop a paragraph already seen earlier in the same document (keeps the first copy,
    so the citation points to the page where the text first appears)."""
    paras = re.split(r"\n\s*\n", text)
    kept, removed = [], 0
    for para in paras:
        if len(para.strip()) >= min_chars:
            h = _hash(para)
            if h in seen:
                removed += 1
                continue
            seen.add(h)
        kept.append(para)
    return "\n\n".join(kept), removed


# --------------------------------------------------------------------------- #
# 5. Whitespace
# --------------------------------------------------------------------------- #
_LIST_START = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)]|[a-z][.)]|\([a-z0-9]{1,3}\))\s+", re.I)


def clean_whitespace(text: str) -> str:
    # join words split by end-of-line hyphenation: "informa-\ntion" -> "information"
    text = re.sub(r"(\w)-\n\s*([a-z])", r"\1\2", text)

    paragraphs = []
    for para in re.split(r"\n\s*\n", text):
        lines = [re.sub(r" {2,}", " ", l).strip() for l in para.split("\n")]
        lines = [l for l in lines if l]
        if not lines:
            continue
        # re-flow wrapped lines into one line, but keep list items / headings on their own line
        merged = [lines[0]]
        for line in lines[1:]:
            prev = merged[-1]
            if _LIST_START.match(line) or prev.endswith(":"):
                merged.append(line)
            else:
                merged[-1] = prev + " " + line
        block = "\n".join(merged)
        # OCR often puts every list item in its own paragraph - glue the list back together
        if paragraphs and _LIST_START.match(block):
            last_line = paragraphs[-1].split("\n")[-1]
            if _LIST_START.match(last_line) or last_line.endswith(":"):
                paragraphs[-1] += "\n" + block
                continue
        paragraphs.append(block)

    text = "\n\n".join(paragraphs)
    text = re.sub(r" +([,.;:!?)\]])", r"\1", text)   # "word ," -> "word,"
    text = re.sub(r"([(\[]) +", r"\1", text)         # "( word" -> "(word"
    return text.strip()


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def clean_pages(pages: List[Page], cfg: CleanConfig = SETTINGS.clean) -> Tuple[List[Page], dict]:
    """Clean every page. Pages are grouped by document because header/footer and
    duplicate detection only make sense inside one document."""
    stats = Counter()
    boilerplate_found: Dict[str, List[str]] = {}
    cleaned: List[Page] = []

    by_doc: Dict[str, List[Page]] = defaultdict(list)
    for p in pages:
        by_doc[p.doc_id].append(p)

    for doc_id, doc_pages in by_doc.items():
        doc_pages = sorted(doc_pages, key=lambda p: p.page_number)
        stats["chars_before"] += sum(len(p.text) for p in doc_pages)

        # 1. normalize  +  2. page numbers
        work: List[Page] = []
        for p in doc_pages:
            text = normalize_text(p.text)
            text, n, junk = remove_page_numbers(text, cfg.edge_lines)
            stats["page_number_lines_removed"] += n
            stats["ocr_noise_lines_removed"] += junk
            work.append(replace(p, text=text))

        # 3. header / footer (needs all pages of the document at once)
        boilerplate = find_boilerplate(work, cfg)
        boilerplate_found[doc_id] = boilerplate
        tmp = []
        for p in work:
            text, removed = remove_header_footer(p.text, boilerplate, cfg)
            stats["header_footer_lines_removed"] += len(removed)
            # a page number can sit just below a running header - check the zone again
            text, n, junk = remove_page_numbers(text, cfg.edge_lines)
            stats["page_number_lines_removed"] += n
            stats["ocr_noise_lines_removed"] += junk
            tmp.append(replace(p, text=text))
        work = tmp

        # 4. duplicates  +  5. whitespace
        seen_pages: Dict[str, int] = {}
        seen_paras: Set[str] = set()
        for p in work:
            meta = dict(p.metadata)
            page_hash = _hash(p.text)
            if p.text.strip() and page_hash in seen_pages:
                stats["duplicate_pages"] += 1
                meta["duplicate_of_page"] = seen_pages[page_hash]
                cleaned.append(replace(p, text="", metadata=meta))
                continue
            seen_pages[page_hash] = p.page_number

            text, n = remove_consecutive_duplicate_lines(p.text)
            stats["duplicate_lines_removed"] += n
            text, n = remove_duplicate_paragraphs(text, seen_paras, cfg.min_duplicate_paragraph_chars)
            stats["duplicate_paragraphs_removed"] += n
            text = clean_whitespace(text)
            cleaned.append(replace(p, text=text, metadata=meta))

        stats["chars_after"] += sum(len(p.text) for p in cleaned if p.doc_id == doc_id)

    report = dict(stats)
    report["boilerplate"] = boilerplate_found
    return cleaned, report
