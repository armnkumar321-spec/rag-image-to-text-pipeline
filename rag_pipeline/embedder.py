"""Step 4 - Embed with Sentence Transformers (SBERT)."""

from __future__ import annotations

from typing import List

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer  # heavy import, load once
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str]) -> np.ndarray:
        # normalised vectors -> dot product == cosine similarity
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                 convert_to_numpy=True)
