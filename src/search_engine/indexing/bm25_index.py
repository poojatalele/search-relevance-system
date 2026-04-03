"""BM25 index wrapper using rank_bm25."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


class BM25Index:
    """Wrapper around rank_bm25 with save/load support."""

    def __init__(self):
        self.index: BM25Okapi | None = None
        self.doc_ids: list[str] = []
        self.corpus_tokens: list[list[str]] = []

    def build(self, texts: list[str], doc_ids: list[str]) -> None:
        """Build BM25 index from document texts."""
        assert len(texts) == len(doc_ids)
        self.corpus_tokens = [_tokenize(t) for t in texts]
        self.index = BM25Okapi(self.corpus_tokens)
        self.doc_ids = list(doc_ids)

    def search(
        self, query: str, top_n: int = 100
    ) -> list[tuple[str, float]]:
        """Search for top_n documents. Returns (doc_id, score) pairs."""
        if self.index is None:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        # Get top-n indices
        top_indices = scores.argsort()[::-1][:top_n]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:
                results.append((self.doc_ids[idx], score))
        return results

    def save(self, directory: str | Path) -> None:
        """Save BM25 index to directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "bm25.pkl", "wb") as f:
            pickle.dump(
                {
                    "corpus_tokens": self.corpus_tokens,
                    "doc_ids": self.doc_ids,
                },
                f,
            )

    @classmethod
    def load(cls, directory: str | Path) -> BM25Index:
        """Load BM25 index from directory."""
        directory = Path(directory)
        bm25 = cls()
        with open(directory / "bm25.pkl", "rb") as f:
            data = pickle.load(f)
        bm25.corpus_tokens = data["corpus_tokens"]
        bm25.doc_ids = data["doc_ids"]
        bm25.index = BM25Okapi(bm25.corpus_tokens)
        return bm25

    @property
    def count(self) -> int:
        return len(self.doc_ids)
