"""Main search pipeline wiring all components together."""

from __future__ import annotations

from search_engine.config import SearchConfig
from search_engine.indexing.corpus import SearchCorpus
from search_engine.retrieval.hybrid_retriever import hybrid_retrieve
from search_engine.retrieval.query_parser import parse_query
from search_engine.retrieval.reranker import Reranker
from search_engine.retrieval.structured_scorer import (
    generate_explanation,
    score_document,
)
from search_engine.types import ParsedQuery, SearchResult


def search(
    query: str,
    corpus: SearchCorpus,
    config: SearchConfig,
    reranker: Reranker | None = None,
    mode: str = "full",
) -> list[SearchResult]:
    """Execute the full search pipeline.

    This is the ONLY search function. Both directions (candidates, jobs) use it.
    Direction is determined by which corpus and config are passed in.

    Args:
        query: Natural language search query
        corpus: SearchCorpus containing FAISS + BM25 indices + documents
        config: SearchConfig with weights, model names, top_k values
        reranker: Optional Reranker instance (shared across queries for efficiency)
        mode: Pipeline variant for ablation:
              "bm25" - BM25 only
              "dense" - Dense only
              "hybrid" - BM25 + Dense + RRF (no reranker, no structured scoring)
              "hybrid_reranker" - Hybrid + cross-encoder reranking
              "full" - Full pipeline with structured scoring
    """
    # Step 1: Parse query
    parsed = parse_query(query)

    # Step 2: Hybrid retrieval
    retrieval_mode = "hybrid"
    if mode == "bm25":
        retrieval_mode = "bm25"
    elif mode == "dense":
        retrieval_mode = "dense"

    retrieved = hybrid_retrieve(
        query=parsed,
        corpus=corpus,
        bm25_top_n=config.bm25_top_n,
        dense_top_n=config.dense_top_n,
        rrf_top_k=config.rerank_depth,
        rrf_k=config.rrf_k,
        mode=retrieval_mode,
    )

    # Get full documents
    doc_ids = [doc_id for doc_id, _ in retrieved]
    retrieval_scores = {doc_id: score for doc_id, score in retrieved}
    documents = corpus.get_documents(doc_ids)

    if not documents:
        return []

    # For simple modes, return without reranking or structured scoring
    if mode in ("bm25", "dense", "hybrid"):
        results = []
        for rank, doc in enumerate(documents[: config.final_top_k]):
            from search_engine.types import ScoreBreakdown
            results.append(SearchResult(
                document=doc,
                final_score=retrieval_scores.get(doc.id, 0.0),
                rank=rank + 1,
                score_breakdown=ScoreBreakdown(retrieval_score=retrieval_scores.get(doc.id, 0.0)),
                explanation={},
            ))
        return results

    # Step 3: Cross-encoder reranking
    if reranker is None:
        reranker = Reranker(config.reranker_model)

    reranked = reranker.rerank(
        parsed.semantic_query,
        documents,
        top_k=config.final_top_k,
    )

    if mode == "hybrid_reranker":
        results = []
        for rank, (doc, reranker_score) in enumerate(reranked):
            from search_engine.types import ScoreBreakdown
            results.append(SearchResult(
                document=doc,
                final_score=reranker_score,
                rank=rank + 1,
                score_breakdown=ScoreBreakdown(reranker_score=reranker_score),
                explanation={},
            ))
        return results

    # Step 4: Structured scoring overlay (full mode)
    results = []
    for doc, reranker_score in reranked:
        final_score, breakdown = score_document(
            doc, parsed, reranker_score, config.weights
        )
        explanation = generate_explanation(doc, parsed, breakdown)
        results.append(SearchResult(
            document=doc,
            final_score=final_score,
            rank=0,
            score_breakdown=breakdown,
            explanation=explanation,
        ))

    # Re-sort by final score
    results.sort(key=lambda r: r.final_score, reverse=True)
    for i, r in enumerate(results):
        r.rank = i + 1

    return results
