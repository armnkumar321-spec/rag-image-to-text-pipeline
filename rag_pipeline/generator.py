"""Step 7 - Generate the answer.

Rules (assignment): answer ONLY from retrieved context, cite the page, refuse if the
answer is not in the document.

* With GEMINI_API_KEY set  -> Gemini writes the answer from the top-3 chunks.
* Without a key            -> extractive answer: the best-matching sentences from the
                              top-3 chunks, quoted with their page (no LLM, fully offline).
Both paths share the same refusal gate: if the best chunk is not similar enough to the
question, the system refuses instead of guessing.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List

from .chunker import split_sentences
from .retriever import Hit, tokenize

REFUSAL = "I cannot answer this from the document."


@dataclass
class Answer:
    text: str
    pages: List[int]
    refused: bool
    backend: str


class Generator:
    def __init__(self, min_similarity: float = 0.35):
        self.min_similarity = min_similarity
        self.client = None
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if key:
            from google import genai
            self.client = genai.Client(api_key=key)
            self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            self.backend = f"gemini ({self.model})"
        else:
            self.backend = "extractive (no LLM key set)"

    def answer(self, question: str, hits: List[Hit]) -> Answer:
        if not hits or max(h.dense for h in hits) < self.min_similarity:
            return Answer(REFUSAL, [], True, self.backend)
        return self._gemini(question, hits) if self.client else self._extractive(question, hits)

    # ------------------------------------------------------------------ LLM
    def _gemini(self, question: str, hits: List[Hit]) -> Answer:
        context = "\n\n".join(f"[page {h.chunk.page_number}] {h.chunk.text}" for h in hits)
        prompt = (
            "You answer questions using ONLY the context below.\n"
            "- Answer in 1-3 sentences.\n"
            "- End with the page you used, like (page 2).\n"
            f'- If the context does not contain the answer, reply exactly: "{REFUSAL}"\n\n'
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        resp = self.client.models.generate_content(model=self.model, contents=prompt)
        text = (resp.text or "").strip()
        refused = REFUSAL.lower().rstrip(".") in text.lower()
        pages = sorted({int(p) for p in re.findall(r"page\s*(\d+)", text, re.I)}) if not refused else []
        return Answer(text, pages, refused, self.backend)

    # ------------------------------------------------------------ extractive
    def _extractive(self, question: str, hits: List[Hit]) -> Answer:
        q = set(tokenize(question))
        scored = []
        for rank, h in enumerate(hits):
            for s in split_sentences(h.chunk.text):
                overlap = len(q & set(tokenize(s)))
                if overlap:
                    # prefer overlap, then higher-ranked chunk
                    scored.append((overlap, -rank, s, h.chunk.page_number))
        if not scored:
            return Answer(REFUSAL, [], True, self.backend)
        scored.sort(reverse=True)
        best = scored[:2]
        best.sort(key=lambda x: (-x[1], hits[-x[1]].chunk.text.find(x[2])))  # reading order
        pages = sorted({b[3] for b in best})
        text = " ".join(b[2] for b in best) + f" (page {', '.join(map(str, pages))})"
        return Answer(text, pages, False, self.backend)
