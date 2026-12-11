"""Step 6 - Retrieve.

Required : Hybrid search = BM25 keyword ranking + dense (vector) ranking,
           merged with Reciprocal Rank Fusion, top K = 3.
Baseline : Naive RAG = plain dense top-3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from rank_bm25 import BM25Okapi

from .chunker import Chunk

_STOP = set("a an the is are was were be of to in on for and or what which who how why does do did "
            "it its this that with as by from at into about can".split())


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float          # RRF score (hybrid) or cosine (naive)
    dense: float          # cosine similarity to the question
    bm25_rank: int | None
    dense_rank: int | None


class Retriever:
    def __init__(self, chunks: List[Chunk], store, embedder, k: int = 3,
                 candidates: int = 10, rrf_k: int = 60):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.order = [c.chunk_id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.store, self.embedder = store, embedder
        self.k, self.candidates, self.rrf_k = k, candidates, rrf_k

    def _dense(self, question: str):
        vec = self.embedder.encode([question])[0]
        return self.store.query(vec, self.candidates)          # [(id, cosine)] best first

    def _bm25(self, question: str):
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self.order, scores), key=lambda x: -x[1])
        return [(cid, s) for cid, s in ranked[: self.candidates] if s > 0]

    def naive(self, question: str) -> List[Hit]:
        dense = self._dense(question)[: self.k]
        return [Hit(self.chunks[cid], cos, cos, None, r + 1) for r, (cid, cos) in enumerate(dense)]

    def hybrid(self, question: str) -> List[Hit]:
        dense = self._dense(question)
        bm25 = self._bm25(question)
        cos: Dict[str, float] = dict(dense)
        d_rank = {cid: r + 1 for r, (cid, _) in enumerate(dense)}
        b_rank = {cid: r + 1 for r, (cid, _) in enumerate(bm25)}
        fused: Dict[str, float] = {}
        for ranks in (d_rank, b_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r)
        top = sorted(fused.items(), key=lambda x: -x[1])[: self.k]
        if any(cid not in cos for cid, _ in top):                # cosine for BM25-only hits
            qv = self.embedder.encode([question])[0]
            for cid, _ in top:
                if cid not in cos:
                    cos[cid] = float(self.embedder.encode([self.chunks[cid].text])[0] @ qv)
        return [Hit(self.chunks[cid], s, cos[cid], b_rank.get(cid), d_rank.get(cid)) for cid, s in top]
