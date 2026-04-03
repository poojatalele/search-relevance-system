"""SentenceTransformer wrapper with batching."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Wraps SentenceTransformer for batch embedding and single-query embedding."""

    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_batch(
        self, texts: list[str], batch_size: int = 64, show_progress: bool = True
    ) -> np.ndarray:
        """Embed a batch of texts. Returns (n, dim) float32 array."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Returns (dim,) float32 array."""
        return self.model.encode(
            query,
            normalize_embeddings=True,
        )

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()
