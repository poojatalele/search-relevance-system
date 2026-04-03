"""Hybrid retrieval: BM25 + Dense + RRF fusion."""

from __future__ import annotations

import numpy as np

from search_engine.indexing.corpus import SearchCorpus
from search_engine.types import ParsedQuery


def rrf_fusion(
    bm25_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    top_k: int = 50,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion of two ranked lists.

    Combines BM25 and dense retrieval results into a single ranked list.
    k=60 is the standard RRF constant from the original paper.
    """
    scores: dict[str, float] = {}
    for rank, (doc_id, _) in enumerate(bm25_results):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    for rank, (doc_id, _) in enumerate(dense_results):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return ranked[:top_k]


def hybrid_retrieve(
    query: ParsedQuery,
    corpus: SearchCorpus,
    bm25_top_n: int = 100,
    dense_top_n: int = 100,
    rrf_top_k: int = 50,
    rrf_k: int = 60,
    mode: str = "hybrid",
) -> list[tuple[str, float]]:
    """Run hybrid retrieval: BM25 + Dense + RRF fusion.

    Args:
        mode: "bm25" for BM25-only, "dense" for dense-only, "hybrid" for both + RRF
    """
    if mode == "bm25":
        return corpus.bm25_index.search(query.semantic_query, top_n=rrf_top_k)

    query_vec = corpus.embedder.embed_query(query.semantic_query)

    if mode == "dense":
        return corpus.vector_index.search(query_vec, top_k=rrf_top_k)

    # Hybrid: both arms + RRF
    bm25_results = corpus.bm25_index.search(query.semantic_query, top_n=bm25_top_n)
    dense_results = corpus.vector_index.search(query_vec, top_k=dense_top_n)

    return rrf_fusion(bm25_results, dense_results, top_k=rrf_top_k, k=rrf_k)
