"""Rich text template rendering for SearchDocuments."""

from __future__ import annotations

from search_engine.types import SourceType, StructuredFields


def render_rich_text(
    structured: StructuredFields,
    source_type: SourceType,
    summary: str = "",
) -> str:
    """Render a SearchDocument's rich_text from its structured fields.

    Produces 50-200 word representations optimized for both BM25 and embeddings.
    """
    if source_type == SourceType.CANDIDATE:
        return _render_candidate(structured, summary)
    return _render_job(structured, summary)


def _render_candidate(s: StructuredFields, summary: str) -> str:
    parts: list[str] = []

    # Title and company
    title = s.normalized_title or "Professional"
    if s.seniority_level.value not in ("unknown", "mid"):
        title = f"{s.seniority_level.value.title()} {title}"
    if s.current_company:
        parts.append(f"{title} at {s.current_company}.")
    else:
        parts.append(f"{title}.")

    # Skills
    if s.canonical_skills:
        skills_str = ", ".join(s.canonical_skills[:20])
        parts.append(f"Skills: {skills_str}.")

    # Summary
    if summary:
        # Truncate to ~100 words
        words = summary.split()[:100]
        parts.append(" ".join(words) + ".")

    # Previous companies
    if len(s.company_names) > 1:
        prev = ", ".join(s.company_names[1:4])
        parts.append(f"Previously at: {prev}.")

    # Education
    if s.education_level:
        edu = s.education_level.title()
        if s.institutions:
            parts.append(f"Education: {edu} from {s.institutions[0]}.")
        else:
            parts.append(f"Education: {edu}.")

    # Location
    if s.normalized_location:
        parts.append(f"Location: {s.normalized_location}.")

    # Years
    if s.years_experience is not None:
        parts.append(f"{s.years_experience} years of experience.")

    # Domain
    if s.domain_tags:
        parts.append(f"Domain: {', '.join(s.domain_tags[:5])}.")

    return " ".join(parts)


def _render_job(s: StructuredFields, summary: str) -> str:
    parts: list[str] = []

    # Title and company
    title = s.normalized_title or "Role"
    if s.current_company:
        parts.append(f"{title} at {s.current_company}.")
    else:
        parts.append(f"{title}.")

    # Required skills
    if s.canonical_skills:
        skills_str = ", ".join(s.canonical_skills[:20])
        parts.append(f"Required skills: {skills_str}.")

    # Summary
    if summary:
        words = summary.split()[:200]
        parts.append(" ".join(words))

    # Location
    if s.normalized_location:
        parts.append(f"Location: {s.normalized_location}.")

    # Experience requirement
    if s.years_experience is not None:
        parts.append(f"Requires {s.years_experience}+ years of experience.")

    # Education
    if s.education_level:
        parts.append(f"Education: {s.education_level.title()} required.")

    return " ".join(parts)
