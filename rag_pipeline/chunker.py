"""Step 3 - Semantic chunking.

A page is split into sentences; neighbouring sentences are embedded with SBERT and a
new chunk starts where the meaning shifts (cosine similarity between neighbours drops
below a threshold) or when the chunk gets too long. Chunks never cross pages, so every
chunk keeps exactly one page_number for citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

import numpy as np

from .models import Page

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    page_number: int
    text: str
    metadata: dict = field(default_factory=dict)


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def semantic_chunk(pages: List[Page], embedder, threshold: float = 0.45,
                   max_chars: int = 700, min_chars: int = 80) -> List[Chunk]:
    chunks: List[Chunk] = []
    for page in pages:
        sents = split_sentences(page.text)
        if not sents:
            continue
        vecs = embedder.encode(sents) if len(sents) > 1 else None

        groups, cur = [], [sents[0]]
        for i in range(1, len(sents)):
            sim = float(np.dot(vecs[i - 1], vecs[i]))
            cur_len = sum(len(s) + 1 for s in cur)
            topic_shift = sim < threshold and cur_len >= min_chars
            if topic_shift or cur_len + len(sents[i]) > max_chars:
                groups.append(cur)
                cur = [sents[i]]
            else:
                cur.append(sents[i])
        groups.append(cur)

        # merge a tiny trailing group into the previous one (keeps headings with their text)
        merged: List[List[str]] = []
        for g in groups:
            if merged and sum(len(s) for s in merged[-1]) < min_chars:
                merged[-1].extend(g)
            else:
                merged.append(g)

        for n, g in enumerate(merged, 1):
            chunks.append(Chunk(
                chunk_id=f"{page.doc_id}_p{page.page_number}_c{n}",
                doc_id=page.doc_id, source=page.source, page_number=page.page_number,
                text=" ".join(g)))
    return chunks
