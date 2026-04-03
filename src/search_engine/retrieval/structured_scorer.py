"""Structured scoring overlay and explanation generation."""

from __future__ import annotations

from search_engine.config import ScoringWeights
from search_engine.preprocessing.normalizers import normalize_location
from search_engine.types import (
    ParsedQuery,
    ScoreBreakdown,
    SearchDocument,
    SearchResult,
    SeniorityLevel,
)


SENIORITY_ORDER = [
    SeniorityLevel.INTERN,
    SeniorityLevel.JUNIOR,
    SeniorityLevel.MID,
    SeniorityLevel.SENIOR,
    SeniorityLevel.STAFF,
    SeniorityLevel.PRINCIPAL,
    SeniorityLevel.LEAD,
    SeniorityLevel.DIRECTOR,
    SeniorityLevel.VP,
]


def compute_skill_overlap(doc: SearchDocument, query: ParsedQuery) -> float:
    """Fraction of required query skills present in document."""
    if not query.required_skills:
        return 1.0
    doc_skills = set(doc.structured.canonical_skills)
    query_skills = set(query.required_skills)
    if not query_skills:
        return 1.0
    return len(doc_skills & query_skills) / len(query_skills)


def compute_title_relevance(doc: SearchDocument, query: ParsedQuery) -> float:
    """Seniority alignment score."""
    if not query.seniority:
        return 0.7  # Neutral
    doc_seniority = doc.structured.seniority_level
    if doc_seniority == SeniorityLevel.UNKNOWN:
        return 0.5

    try:
        doc_idx = SENIORITY_ORDER.index(doc_seniority)
        query_idx = SENIORITY_ORDER.index(query.seniority)
    except ValueError:
        return 0.5

    distance = abs(doc_idx - query_idx)
    if distance == 0:
        return 1.0
    if distance == 1:
        return 0.7
    return max(0.3, 1.0 - distance * 0.15)


def compute_location_match(doc: SearchDocument, query: ParsedQuery) -> float:
    """Location matching score."""
    if not query.location:
        return 1.0  # No location constraint
    query_loc = normalize_location(query.location).lower()
    doc_loc = doc.structured.normalized_location.lower()

    if not doc_loc:
        return 0.3  # Unknown location, slight penalty

    if query_loc == doc_loc:
        return 1.0

    # Same city
    query_city = query_loc.split(",")[0].strip()
    doc_city = doc_loc.split(",")[0].strip()
    if query_city and doc_city and query_city == doc_city:
        return 1.0

    # Same country
    query_country = query_loc.split(",")[-1].strip() if "," in query_loc else ""
    doc_country = doc_loc.split(",")[-1].strip() if "," in doc_loc else ""
    if query_country and doc_country and query_country == doc_country:
        return 0.5

    return 0.0


def compute_experience_fit(doc: SearchDocument, query: ParsedQuery) -> float:
    """Experience fit score."""
    if query.min_years is None:
        return 1.0
    doc_years = doc.structured.years_experience
    if doc_years is None:
        return 0.5  # Unknown

    diff = doc_years - query.min_years
    if abs(diff) <= 2:
        return 1.0
    # Linear decay
    return max(0.0, 1.0 - abs(diff) * 0.1)


def compute_domain_match(doc: SearchDocument, query: ParsedQuery) -> float:
    """Domain matching score."""
    if not query.domain_preference:
        return 1.0
    if query.domain_preference in doc.structured.domain_tags:
        return 1.0
    return 0.0


def compute_exact_skill_bonus(doc: SearchDocument, query: ParsedQuery, weights: ScoringWeights) -> float:
    """Bonus for each exact skill match."""
    if not query.required_skills:
        return 0.0
    doc_skills = set(doc.structured.canonical_skills)
    matches = sum(1 for s in query.required_skills if s in doc_skills)
    return min(matches * weights.exact_skill_bonus, weights.max_skill_bonus)


def compute_penalty(doc: SearchDocument, query: ParsedQuery, weights: ScoringWeights) -> float:
    """Penalty for missing must-have skills or matching exclusion patterns."""
    penalty = 0.0

    # Missing must-have skill penalty
    if query.required_skills:
        doc_skills = set(doc.structured.canonical_skills)
        for skill in query.required_skills:
            if skill not in doc_skills:
                penalty += weights.missing_skill_penalty
                break  # Apply once, not per skill

    # Exclusion pattern penalty
    if query.excluded_patterns:
        doc_text = doc.rich_text.lower()
        for pattern in query.excluded_patterns:
            if pattern.lower() in doc_text:
                penalty += weights.negation_penalty
                break

    return penalty


def score_document(
    doc: SearchDocument,
    query: ParsedQuery,
    reranker_score: float,
    weights: ScoringWeights,
) -> tuple[float, ScoreBreakdown]:
    """Compute final score and breakdown for a document."""
    # Normalize reranker score to 0-1 range (cross-encoder outputs unbounded)
    reranker_normalized = 1.0 / (1.0 + 2.718281828 ** (-reranker_score))

    skill_overlap = compute_skill_overlap(doc, query)
    title_relevance = compute_title_relevance(doc, query)
    location_match = compute_location_match(doc, query)
    experience_fit = compute_experience_fit(doc, query)
    domain_match = compute_domain_match(doc, query)
    penalty = compute_penalty(doc, query, weights)

    raw_score = (
        weights.reranker * reranker_normalized
        + weights.skill_overlap * skill_overlap
        + weights.title_relevance * title_relevance
        + weights.location_match * location_match
        + weights.domain_match * domain_match
        + weights.experience_fit * experience_fit
        - penalty
    )

    # Normalize to 0-1 range (clamp since penalty can push below 0)
    final_score = max(0.0, min(1.0, raw_score))

    breakdown = ScoreBreakdown(
        reranker_score=reranker_normalized,
        skill_overlap_score=skill_overlap,
        title_relevance_score=title_relevance,
        location_match_score=location_match,
        experience_fit_score=experience_fit,
        domain_match_score=domain_match,
        bonus=0.0,
        penalty=penalty,
    )

    return final_score, breakdown


def generate_explanation(
    doc: SearchDocument, query: ParsedQuery, breakdown: ScoreBreakdown
) -> dict:
    """Generate human-readable explanation for a search result."""
    doc_skills = set(doc.structured.canonical_skills)
    query_skills = set(query.required_skills) if query.required_skills else set()

    matched = sorted(doc_skills & query_skills) if query_skills else []
    missing = sorted(query_skills - doc_skills) if query_skills else []

    # Title alignment
    if query.seniority:
        if doc.structured.seniority_level == query.seniority:
            title_alignment = "exact match"
        elif breakdown.title_relevance_score >= 0.7:
            title_alignment = "adjacent level"
        else:
            title_alignment = "mismatch"
    else:
        title_alignment = "no constraint"

    # Location status
    if not query.location:
        location_status = "no constraint"
    elif breakdown.location_match_score >= 1.0:
        location_status = "match"
    elif breakdown.location_match_score >= 0.5:
        location_status = "same country"
    else:
        location_status = "mismatch"

    # Experience fit
    if query.min_years is None:
        exp_fit = "no constraint"
    elif doc.structured.years_experience is not None:
        exp_fit = f"{doc.structured.years_experience} years (>={query.min_years} required)"
    else:
        exp_fit = "unknown"

    # Confidence
    total = breakdown.reranker_score + breakdown.skill_overlap_score
    if total > 1.4:
        confidence = "high"
    elif total > 1.0:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "title_alignment": title_alignment,
        "location_status": location_status,
        "experience_fit": exp_fit,
        "domain_relevance": ", ".join(doc.structured.domain_tags[:3]) or "none",
        "confidence": confidence,
    }
