"""Debug script: trace every step of the search pipeline for a given query.

Shows the output of every function call, every intermediate result,
every normalization, every score computation — everything.

Output is saved to data/debug_pipeline_output.txt (clean, no ANSI codes).
"""

from __future__ import annotations

import re as _re
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from search_engine.config import load_config, PROJECT_ROOT
from search_engine.indexing.corpus import SearchCorpus
from search_engine.indexing.embedder import Embedder
from search_engine.retrieval.reranker import Reranker


# ═══════════════════════════════════════════════════════════════════════════════
# Output tee: write to both terminal (with colors) and file (clean text)
# ═══════════════════════════════════════════════════════════════════════════════

_ANSI_ESCAPE = _re.compile(r"\033\[[0-9;]*m")
_output_file = None


def _open_output_file():
    global _output_file
    out_path = PROJECT_ROOT / "data" / "debug_pipeline_output (1).txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _output_file = open(out_path, "w", encoding="utf-8")
    return out_path


def _close_output_file():
    global _output_file
    if _output_file:
        _output_file.close()
        _output_file = None


def _print(msg: str = ""):
    """Print to terminal AND append clean text to output file."""
    print(msg)
    if _output_file:
        clean = _ANSI_ESCAPE.sub("", msg)
        _output_file.write(clean + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Formatting helpers
# ═══════════════════════════════════════════════════════════════════════════════

CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def header(title: str):
    _print(f"\n{BOLD}{CYAN}{'=' * 80}{RESET}")
    _print(f"{BOLD}{CYAN}  {title}{RESET}")
    _print(f"{BOLD}{CYAN}{'=' * 80}{RESET}\n")


def step(number: int, title: str):
    _print(f"\n{BOLD}{GREEN}  STEP {number}: {title}{RESET}")
    _print(f"  {GREEN}{'-' * 70}{RESET}\n")


def substep(title: str):
    _print(f"    {YELLOW}>> {title}{RESET}")


def kv(key: str, value, indent: int = 6):
    pad = " " * indent
    _print(f"{pad}{DIM}{key}:{RESET} {value}")


def section_divider():
    _print(f"\n  {DIM}{'·' * 70}{RESET}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Query Parsing — deep trace
# ═══════════════════════════════════════════════════════════════════════════════

def trace_query_parsing(query: str):
    import re
    from search_engine.retrieval.query_parser import (
        SKILL_PATTERN,
        YEARS_PATTERN,
        SENIORITY_PATTERN,
        NEGATION_PATTERN,
        SENIORITY_MAP,
        parse_query,
    )
    from search_engine.preprocessing.normalizers import (
        canonicalize_skill,
        location_aliases,
    )

    step(1, "QUERY PARSING")

    substep("Raw input")
    kv("query", repr(query))

    # --- Skill extraction ---
    substep("Skill extraction (regex matching)")
    kv("pattern", SKILL_PATTERN.pattern[:100] + "...")
    raw_matches = SKILL_PATTERN.findall(query)
    kv("raw regex matches", raw_matches)

    substep("Skill canonicalization")
    for raw in raw_matches:
        canonical = canonicalize_skill(raw)
        kv(f"  '{raw}'", f"-> '{canonical}'")

    # --- Years extraction ---
    section_divider()
    substep("Years extraction (regex)")
    kv("pattern", YEARS_PATTERN.pattern)
    years_match = YEARS_PATTERN.search(query)
    if years_match:
        kv("matched text", repr(years_match.group(0)))
        kv("extracted years", years_match.group(1))
    else:
        kv("result", "No match found")

    # --- Seniority extraction ---
    section_divider()
    substep("Seniority extraction (regex)")
    kv("pattern", SENIORITY_PATTERN.pattern[:80] + "...")
    seniority_match = SENIORITY_PATTERN.search(query)
    if seniority_match:
        raw_seniority = seniority_match.group(1).lower().strip()
        kv("matched text", repr(seniority_match.group(0)))
        kv("raw seniority", raw_seniority)
        kv("mapped to", SENIORITY_MAP.get(raw_seniority, "NOT FOUND"))
    else:
        kv("result", "No match found")

    # --- Location extraction ---
    section_divider()
    substep("Location extraction (alias lookup)")
    loc_aliases = location_aliases()
    query_lower = query.lower()
    kv("total location aliases loaded", len(loc_aliases))
    location_found = None
    for alias in sorted(loc_aliases.keys(), key=len, reverse=True):
        if alias in query_lower:
            location_found = alias
            kv("matched alias", f"'{alias}' -> '{loc_aliases[alias]}'")
            break
    if not location_found:
        kv("result", "No location alias matched")

    # --- Negation extraction ---
    section_divider()
    substep("Negation/exclusion extraction (regex)")
    kv("pattern", NEGATION_PATTERN.pattern)
    negations = NEGATION_PATTERN.findall(query)
    kv("excluded patterns", negations if negations else "None")

    # --- Domain preference ---
    section_divider()
    substep("Domain preference extraction (keyword matching)")
    domain_keywords = {
        "fintech": ["fintech", "financial", "payments", "banking"],
        "ecommerce": ["ecommerce", "e-commerce", "marketplace", "retail"],
        "healthtech": ["healthtech", "health", "medical"],
        "edtech": ["edtech", "education"],
        "saas": ["saas"],
        "gaming": ["gaming"],
    }
    domain_found = None
    for domain, keywords in domain_keywords.items():
        for kw in keywords:
            if kw in query_lower:
                domain_found = domain
                kv("matched keyword", f"'{kw}' -> domain '{domain}'")
                break
        if domain_found:
            break
    if not domain_found:
        kv("result", "No domain keyword matched")

    # --- Final ParsedQuery ---
    section_divider()
    substep("FINAL ParsedQuery")
    parsed = parse_query(query)
    kv("raw_query", parsed.raw_query)
    kv("semantic_query", parsed.semantic_query)
    kv("required_skills", parsed.required_skills)
    kv("excluded_patterns", parsed.excluded_patterns)
    kv("location", parsed.location)
    kv("min_years", parsed.min_years)
    kv("seniority", parsed.seniority)
    kv("domain_preference", parsed.domain_preference)

    return parsed


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Query Embedding
# ═══════════════════════════════════════════════════════════════════════════════

def trace_query_embedding(parsed, embedder):
    import numpy as np

    step(2, "QUERY EMBEDDING")

    substep(f"Embedding model: {embedder.model_name}")
    kv("embedding dimension", embedder.dimension)

    t0 = time.time()
    query_vec = embedder.embed_query(parsed.semantic_query)
    elapsed = time.time() - t0

    kv("input text", repr(parsed.semantic_query[:100]))
    kv("output shape", query_vec.shape)
    kv("output dtype", query_vec.dtype)
    kv("first 10 values", [f"{v:.4f}" for v in query_vec[:10]])
    kv("vector norm", f"{float(np.linalg.norm(query_vec)):.6f}")
    kv("time", f"{elapsed * 1000:.1f}ms")

    return query_vec


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: BM25 Retrieval
# ═══════════════════════════════════════════════════════════════════════════════

def trace_bm25_retrieval(parsed, corpus, top_n=100):
    import re

    step(3, "BM25 RETRIEVAL")

    # Show tokenization
    substep("Query tokenization")
    query_text = parsed.semantic_query
    tokens = [t for t in re.sub(r"[^\w\s]", " ", query_text.lower()).split() if len(t) > 1]
    kv("input", repr(query_text))
    kv("tokens", tokens)
    kv("num tokens", len(tokens))

    substep("BM25 index stats")
    kv("total documents in index", corpus.bm25_index.count)
    kv("avg document length (tokens)", f"{sum(len(d) for d in corpus.bm25_index.corpus_tokens) / len(corpus.bm25_index.corpus_tokens):.1f}")

    substep("BM25 scoring")
    t0 = time.time()
    bm25_results = corpus.bm25_index.search(query_text, top_n=top_n)
    elapsed = time.time() - t0

    kv("top_n", top_n)
    kv("results returned", len(bm25_results))
    kv("time", f"{elapsed * 1000:.1f}ms")

    substep("Top-10 BM25 results")
    for i, (doc_id, score) in enumerate(bm25_results[:10]):
        doc = corpus.get_document(doc_id)
        title = doc.structured.normalized_title if doc else "?"
        kv(f"  #{i+1}", f"score={score:.4f}  id={doc_id}  title='{title[:50]}'")

    return bm25_results


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Dense (FAISS) Retrieval
# ═══════════════════════════════════════════════════════════════════════════════

def trace_dense_retrieval(query_vec, corpus, top_k=100):
    step(4, "DENSE (FAISS) RETRIEVAL")

    substep("FAISS index stats")
    kv("index type", "IndexFlatIP (brute-force inner product)")
    kv("total vectors", corpus.vector_index.count)
    kv("dimension", corpus.vector_index.dimension)

    t0 = time.time()
    dense_results = corpus.vector_index.search(query_vec, top_k=top_k)
    elapsed = time.time() - t0

    kv("top_k", top_k)
    kv("results returned", len(dense_results))
    kv("time", f"{elapsed * 1000:.1f}ms")

    substep("Top-10 Dense results")
    for i, (doc_id, score) in enumerate(dense_results[:10]):
        doc = corpus.get_document(doc_id)
        title = doc.structured.normalized_title if doc else "?"
        kv(f"  #{i+1}", f"cosine_sim={score:.4f}  id={doc_id}  title='{title[:50]}'")

    return dense_results


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: RRF Fusion
# ═══════════════════════════════════════════════════════════════════════════════

def trace_rrf_fusion(bm25_results, dense_results, top_k=50, rrf_k=60):
    from search_engine.retrieval.hybrid_retriever import rrf_fusion

    step(5, "RECIPROCAL RANK FUSION (RRF)")

    substep("RRF parameters")
    kv("k constant", rrf_k)
    kv("formula", "score(d) = sum( 1 / (k + rank_i) ) across both lists")
    kv("BM25 input size", len(bm25_results))
    kv("Dense input size", len(dense_results))

    # Show overlap
    bm25_ids = set(d for d, _ in bm25_results[:50])
    dense_ids = set(d for d, _ in dense_results[:50])
    overlap = bm25_ids & dense_ids
    kv("overlap in top-50", f"{len(overlap)} documents appear in both lists")
    kv("unique to BM25 (top-50)", len(bm25_ids - dense_ids))
    kv("unique to Dense (top-50)", len(dense_ids - bm25_ids))

    t0 = time.time()
    fused = rrf_fusion(bm25_results, dense_results, top_k=top_k, k=rrf_k)
    elapsed = time.time() - t0

    kv("fused results", len(fused))
    kv("time", f"{elapsed * 1000:.2f}ms")

    substep("Top-10 RRF-fused results (with source analysis)")
    for i, (doc_id, rrf_score) in enumerate(fused[:10]):
        bm25_rank = next((r for r, (d, _) in enumerate(bm25_results) if d == doc_id), None)
        dense_rank = next((r for r, (d, _) in enumerate(dense_results) if d == doc_id), None)
        bm25_str = f"BM25 rank={bm25_rank+1}" if bm25_rank is not None else "not in BM25 top-100"
        dense_str = f"Dense rank={dense_rank+1}" if dense_rank is not None else "not in Dense top-100"
        kv(f"  #{i+1}", f"rrf={rrf_score:.5f}  id={doc_id}  [{bm25_str}, {dense_str}]")

    return fused


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: Cross-Encoder Reranking
# ═══════════════════════════════════════════════════════════════════════════════

def trace_reranking(parsed, fused, corpus, reranker, top_k=20):
    step(6, "CROSS-ENCODER RERANKING")

    doc_ids = [d for d, _ in fused]
    documents = corpus.get_documents(doc_ids)

    substep("Reranker model")
    kv("model", reranker.model_name)
    kv("input documents", len(documents))
    kv("output top_k", top_k)

    substep("Input pairs (query, doc.rich_text) — first 3")
    for i, doc in enumerate(documents[:3]):
        kv(f"  pair[{i}] query", repr(parsed.semantic_query[:60]))
        kv(f"  pair[{i}] doc", repr(doc.rich_text[:80]) + "...")
        _print()

    t0 = time.time()
    reranked = reranker.rerank(parsed.semantic_query, documents, top_k=top_k)
    elapsed = time.time() - t0

    kv("time", f"{elapsed * 1000:.1f}ms")

    substep("Top-10 Reranked results (with score shift)")
    for i, (doc, score) in enumerate(reranked[:10]):
        # Find original RRF rank
        orig_rank = next((r+1 for r, (d, _) in enumerate(fused) if d == doc.id), "?")
        sigmoid = 1.0 / (1.0 + 2.718281828 ** (-score))
        kv(f"  #{i+1}", f"raw_score={score:.4f}  sigmoid={sigmoid:.4f}  "
           f"was_rrf_rank={orig_rank}  title='{doc.structured.normalized_title[:40]}'")

    return reranked


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: Structured Scoring — deep trace on each document
# ═══════════════════════════════════════════════════════════════════════════════

def trace_structured_scoring(parsed, reranked, config):
    from search_engine.retrieval.structured_scorer import (
        compute_skill_overlap,
        compute_title_relevance,
        compute_location_match,
        compute_experience_fit,
        compute_domain_match,
        compute_exact_skill_bonus,
        compute_penalty,
        score_document,
        generate_explanation,
    )
    from search_engine.preprocessing.normalizers import normalize_location

    step(7, "STRUCTURED SCORING OVERLAY")

    substep("Scoring weights (from config)")
    w = config.weights
    kv("reranker weight", w.reranker)
    kv("skill_overlap weight", w.skill_overlap)
    kv("title_relevance weight", w.title_relevance)
    kv("location_match weight", w.location_match)
    kv("domain_match weight", w.domain_match)
    kv("experience_fit weight", w.experience_fit)
    kv("exact_skill_bonus", f"{w.exact_skill_bonus} per skill (max {w.max_skill_bonus})")
    kv("missing_skill_penalty", w.missing_skill_penalty)
    kv("negation_penalty", w.negation_penalty)

    substep("Query constraints used for scoring")
    kv("required_skills", parsed.required_skills)
    kv("seniority", parsed.seniority)
    kv("location", parsed.location)
    if parsed.location:
        kv("normalized location", normalize_location(parsed.location))
    kv("min_years", parsed.min_years)
    kv("domain_preference", parsed.domain_preference)
    kv("excluded_patterns", parsed.excluded_patterns)

    results = []
    for rank_idx, (doc, reranker_score) in enumerate(reranked[:10]):
        section_divider()
        s = doc.structured
        _print(f"    {BOLD}Document #{rank_idx+1}: {doc.id}{RESET}")
        kv("title", s.normalized_title)
        kv("seniority", s.seniority_level.value)
        kv("skills", s.canonical_skills[:10])
        kv("location", s.normalized_location)
        kv("city", s.city)
        kv("country", s.country)
        kv("years_experience", s.years_experience)
        kv("current_company", s.current_company)
        kv("companies", s.company_names[:5])
        kv("domain_tags", s.domain_tags)
        kv("education", s.education_level)

        _print()
        substep(f"  Scoring each signal for {doc.id}")

        # Reranker score normalization
        sigmoid = 1.0 / (1.0 + 2.718281828 ** (-reranker_score))
        kv("reranker raw", f"{reranker_score:.4f}")
        kv("reranker sigmoid", f"{sigmoid:.4f}")
        kv("reranker contribution", f"{w.reranker} x {sigmoid:.4f} = {w.reranker * sigmoid:.4f}")

        # Skill overlap
        skill_score = compute_skill_overlap(doc, parsed)
        if parsed.required_skills:
            doc_skills = set(s.canonical_skills)
            query_skills = set(parsed.required_skills)
            matched = doc_skills & query_skills
            missing = query_skills - doc_skills
            kv("skill overlap", f"|{matched}| / |{query_skills}| = {len(matched)}/{len(query_skills)} = {skill_score:.2f}")
            kv("  matched skills", sorted(matched))
            kv("  missing skills", sorted(missing))
        else:
            kv("skill overlap", f"{skill_score:.2f} (no skills in query)")
        kv("skill contribution", f"{w.skill_overlap} x {skill_score:.2f} = {w.skill_overlap * skill_score:.4f}")

        # Title relevance
        title_score = compute_title_relevance(doc, parsed)
        if parsed.seniority:
            kv("title relevance", f"query={parsed.seniority.value} vs doc={s.seniority_level.value} -> {title_score:.2f}")
        else:
            kv("title relevance", f"{title_score:.2f} (no seniority constraint)")
        kv("title contribution", f"{w.title_relevance} x {title_score:.2f} = {w.title_relevance * title_score:.4f}")

        # Location match
        loc_score = compute_location_match(doc, parsed)
        if parsed.location:
            query_loc = normalize_location(parsed.location)
            kv("location match", f"query='{query_loc}' vs doc='{s.normalized_location}' -> {loc_score:.2f}")
        else:
            kv("location match", f"{loc_score:.2f} (no location constraint)")
        kv("location contribution", f"{w.location_match} x {loc_score:.2f} = {w.location_match * loc_score:.4f}")

        # Experience fit
        exp_score = compute_experience_fit(doc, parsed)
        if parsed.min_years is not None:
            kv("experience fit", f"query>={parsed.min_years}yr vs doc={s.years_experience}yr -> {exp_score:.2f}")
        else:
            kv("experience fit", f"{exp_score:.2f} (no years constraint)")
        kv("experience contribution", f"{w.experience_fit} x {exp_score:.2f} = {w.experience_fit * exp_score:.4f}")

        # Domain match
        domain_score = compute_domain_match(doc, parsed)
        if parsed.domain_preference:
            kv("domain match", f"query='{parsed.domain_preference}' in doc_tags={s.domain_tags} -> {domain_score:.2f}")
        else:
            kv("domain match", f"{domain_score:.2f} (no domain constraint)")
        kv("domain contribution", f"{w.domain_match} x {domain_score:.2f} = {w.domain_match * domain_score:.4f}")

        # Bonus
        bonus = compute_exact_skill_bonus(doc, parsed, w)
        kv("exact skill bonus", f"+{bonus:.2f}")

        # Penalty
        penalty = compute_penalty(doc, parsed, w)
        kv("penalty", f"-{penalty:.2f}")

        # Final
        final, breakdown = score_document(doc, parsed, reranker_score, w)
        _print()
        kv(f"{BOLD}FINAL SCORE{RESET}", f"{w.reranker}*{sigmoid:.3f} + {w.skill_overlap}*{skill_score:.2f} + "
           f"{w.title_relevance}*{title_score:.2f} + {w.location_match}*{loc_score:.2f} + "
           f"{w.domain_match}*{domain_score:.2f} + {w.experience_fit}*{exp_score:.2f} + "
           f"{bonus:.2f} - {penalty:.2f} = {BOLD}{final:.4f}{RESET}")

        # Explanation
        explanation = generate_explanation(doc, parsed, breakdown)
        kv("explanation", explanation)

        results.append((doc, final, breakdown, explanation))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: Final ranking
# ═══════════════════════════════════════════════════════════════════════════════

def trace_final_ranking(scored_results):
    step(8, "FINAL RANKING")

    substep("Re-sorted by final_score (descending)")
    sorted_results = sorted(scored_results, key=lambda x: x[1], reverse=True)

    for rank, (doc, score, breakdown, explanation) in enumerate(sorted_results[:10]):
        s = doc.structured
        _print(f"    {BOLD}#{rank+1}{RESET}  score={BOLD}{score:.4f}{RESET}  "
               f"title='{s.normalized_title[:40]}'  "
               f"company='{s.current_company}'  "
               f"loc='{s.normalized_location}'  "
               f"years={s.years_experience}  "
               f"skills={s.canonical_skills[:5]}")
        _print(f"         confidence={explanation.get('confidence')}  "
               f"matched={explanation.get('matched_skills')}  "
               f"missing={explanation.get('missing_skills')}")
        _print()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_full_trace(query: str, corpus, config, embedder, reranker):
    """Run the complete pipeline with full tracing for one query."""
    header(f'FULL PIPELINE TRACE: "{query}"')

    # Step 1: Parse
    parsed = trace_query_parsing(query)

    # Step 2: Embed
    query_vec = trace_query_embedding(parsed, embedder)

    # Step 3: BM25
    bm25_results = trace_bm25_retrieval(parsed, corpus, top_n=config.bm25_top_n)

    # Step 4: Dense
    dense_results = trace_dense_retrieval(query_vec, corpus, top_k=config.dense_top_n)

    # Step 5: RRF
    fused = trace_rrf_fusion(bm25_results, dense_results, top_k=config.rerank_depth, rrf_k=config.rrf_k)

    # Step 6: Rerank
    reranked = trace_reranking(parsed, fused, corpus, reranker, top_k=config.final_top_k)

    # Step 7: Structured Scoring
    scored = trace_structured_scoring(parsed, reranked, config)

    # Step 8: Final Ranking
    trace_final_ranking(scored)

    _print(f"\n{BOLD}{CYAN}{'=' * 80}{RESET}")
    _print(f"{BOLD}{CYAN}  END OF TRACE{RESET}")
    _print(f"{BOLD}{CYAN}{'=' * 80}{RESET}\n")


def main():
    config = load_config()
    config.final_top_k = 10

    out_path = _open_output_file()

    _print("Loading models and corpus...")
    embedder = Embedder(config.embedding_model)
    corpus = SearchCorpus.load("candidates", embedder)
    reranker = Reranker(config.reranker_model)
    _print("Ready.\n")

    queries = [
        "fresh grad, strong fundamentals, has built real side projects",
        "looking for backend interns from tier-1 colleges, 2025 batch",
        "engineering manager who still codes max 8 people team, series A startup",
        "ML engineer who's done production deployment, not just notebooks"

    ]

    for query in queries:
        run_full_trace(query, corpus, config, embedder, reranker)

    _close_output_file()
    print(f"\nOutput saved to: {out_path}")


if __name__ == "__main__":
    main()
