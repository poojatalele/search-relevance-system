"""FAISS-based vector index with save/load support."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    """Thin FAISS wrapper — swap for Qdrant without touching pipeline code.

    Uses IndexFlatIP (brute-force inner product on normalized vectors = cosine sim).
    At 17K vectors this returns results in <5ms.
    """

    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index: faiss.IndexFlatIP | None = None
        self.doc_ids: list[str] = []

    def build(self, embeddings: np.ndarray, doc_ids: list[str]) -> None:
        """Build index from embeddings matrix and document IDs."""
        assert embeddings.shape[0] == len(doc_ids)
        assert embeddings.shape[1] == self.dimension

        # Normalize for cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        normalized = (embeddings / norms).astype(np.float32)

        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(normalized)
        self.doc_ids = list(doc_ids)

    def search(
        self, query_vector: np.ndarray, top_k: int = 100
    ) -> list[tuple[str, float]]:
        """Search for top_k most similar documents. Returns (doc_id, score) pairs."""
        if self.index is None or self.index.ntotal == 0:
            return []

        # Normalize query
        query = query_vector.reshape(1, -1).astype(np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                results.append((self.doc_ids[idx], float(score)))
        return results

    def save(self, directory: str | Path) -> None:
        """Save index and doc_ids to directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self.index is not None:
            faiss.write_index(self.index, str(directory / "faiss.index"))

        np.save(directory / "doc_ids.npy", np.array(self.doc_ids, dtype=object))

    @classmethod
    def load(cls, directory: str | Path, dimension: int = 768) -> VectorIndex:
        """Load index from directory."""
        directory = Path(directory)
        vi = cls(dimension=dimension)
        vi.index = faiss.read_index(str(directory / "faiss.index"))
        vi.doc_ids = list(np.load(directory / "doc_ids.npy", allow_pickle=True))
        return vi

    @property
    def count(self) -> int:
        return self.index.ntotal if self.index else 0
