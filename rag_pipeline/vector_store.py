"""Step 5 - Vector store (ChromaDB, persisted on disk, cosine distance)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from .chunker import Chunk


class VectorStore:
    def __init__(self, path: Path, collection: str = "rag_chunks"):
        import chromadb
        from chromadb.config import Settings
        self.client = chromadb.PersistentClient(path=str(path),
                                                settings=Settings(anonymized_telemetry=False))
        self.name = collection

    def rebuild(self, chunks: List[Chunk], vectors: np.ndarray):
        try:
            self.client.delete_collection(self.name)       # fresh index every run
        except Exception:
            pass
        self.col = self.client.create_collection(self.name, metadata={"hnsw:space": "cosine"})
        self.col.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "source": c.source, "page_number": c.page_number}
                       for c in chunks],
        )
        return self.col.count()

    def query(self, vector: np.ndarray, k: int):
        res = self.col.query(query_embeddings=[vector.tolist()], n_results=min(k, self.col.count()))
        return [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]
