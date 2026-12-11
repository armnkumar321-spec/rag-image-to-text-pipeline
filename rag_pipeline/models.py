"""Data model shared by every step. One Page = one physical page of one document."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass
class Page:
    doc_id: str                 # stable id of the source document (file stem)
    source: str                 # file name the page came from
    page_number: int            # 1-based page number - carried all the way to citations
    text: str                   # current text of the page (raw after step 2, clean after step 3)
    method: str = "ocr"         # "ocr" or "text_layer"
    ocr_confidence: Optional[float] = None   # mean tesseract word confidence (0-100)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        return cls(**d)


def save_pages(pages: Iterable[Page], path: Path) -> Path:
    """Write pages as JSON Lines (one page per line) - easy to diff and stream."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_pages(path: Path) -> List[Page]:
    with path.open(encoding="utf-8") as f:
        return [Page.from_dict(json.loads(line)) for line in f if line.strip()]
