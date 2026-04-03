"""SearchCorpus: holds FAISS + BM25 indices + documents together."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from search_engine.config import INDICES_DIR
from search_engine.indexing.bm25_index import BM25Index
from search_engine.indexing.embedder import Embedder
from search_engine.indexing.vector_index import VectorIndex
from search_engine.types import SearchDocument


class SearchCorpus:
    """Holds all indices and documents for a single search direction."""

    def __init__(
        self,
        documents: list[SearchDocument],
        vector_index: VectorIndex,
        bm25_index: BM25Index,
        embedder: Embedder,
    ):
        self.documents = documents
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.embedder = embedder
        # Build lookup for fast access
        self._doc_map: dict[str, SearchDocument] = {d.id: d for d in documents}

    def get_document(self, doc_id: str) -> SearchDocument | None:
        return self._doc_map.get(doc_id)

    def get_documents(self, doc_ids: list[str]) -> list[SearchDocument]:
        return [self._doc_map[did] for did in doc_ids if did in self._doc_map]

    @classmethod
    def build(
        cls,
        documents: list[SearchDocument],
        embedder: Embedder,
        show_progress: bool = True,
    ) -> SearchCorpus:
        """Build all indices from a list of SearchDocuments."""
        print(f"  Building corpus with {len(documents)} documents...")

        # Extract texts and IDs
        rich_texts = [d.rich_text for d in documents]
        doc_ids = [d.id for d in documents]

        # Build embeddings
        print("  Embedding documents...")
        embeddings = embedder.embed_batch(rich_texts, show_progress=show_progress)

        # Build FAISS index
        print("  Building FAISS index...")
        vector_index = VectorIndex(dimension=embeddings.shape[1])
        vector_index.build(embeddings, doc_ids)

        # Build BM25 index
        print("  Building BM25 index...")
        bm25_index = BM25Index()
        bm25_index.build(rich_texts, doc_ids)

        print(f"  Corpus built: {vector_index.count} vectors, {bm25_index.count} BM25 docs")
        return cls(documents, vector_index, bm25_index, embedder)

    def save(self, name: str) -> None:
        """Save all indices and documents to disk."""
        directory = INDICES_DIR / name
        directory.mkdir(parents=True, exist_ok=True)

        self.vector_index.save(directory)
        self.bm25_index.save(directory)

        with open(directory / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)

        print(f"  Saved corpus '{name}' to {directory}")

    @classmethod
    def load(cls, name: str, embedder: Embedder) -> SearchCorpus:
        """Load corpus from disk."""
        directory = INDICES_DIR / name
        if not directory.exists():
            raise FileNotFoundError(f"Corpus '{name}' not found at {directory}")

        print(f"  Loading corpus '{name}' from {directory}...")

        vector_index = VectorIndex.load(directory, dimension=embedder.dimension)
        bm25_index = BM25Index.load(directory)

        with open(directory / "documents.pkl", "rb") as f:
            documents = pickle.load(f)

        print(f"  Loaded: {vector_index.count} vectors, {bm25_index.count} BM25 docs, {len(documents)} documents")
        return cls(documents, vector_index, bm25_index, embedder)
