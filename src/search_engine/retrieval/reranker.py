"""Cross-encoder reranking."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from search_engine.types import SearchDocument


class Reranker:
    """Cross-encoder reranker for precision refinement of retrieval results."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        documents: list[SearchDocument],
        top_k: int = 20,
    ) -> list[tuple[SearchDocument, float]]:
        """Rerank documents using cross-encoder. Returns (doc, score) pairs sorted by score."""
        if not documents:
            return []

        pairs = [(query, doc.rich_text) for doc in documents]
        scores = self.model.predict(pairs, batch_size=32)

        scored = list(zip(documents, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
