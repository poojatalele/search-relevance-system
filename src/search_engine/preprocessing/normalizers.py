"""Normalization functions for skills, titles, locations, and seniority."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from search_engine.config import LOOKUPS_DIR
from search_engine.types import SeniorityLevel


@lru_cache(maxsize=1)
def _load_lookup(filename: str) -> dict:
    path = LOOKUPS_DIR / filename
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def skill_aliases() -> dict[str, str]:
    return _load_lookup("skill_aliases.json")


def title_normalization() -> dict[str, str]:
    return _load_lookup("title_normalization.json")


def location_aliases() -> dict[str, str]:
    return _load_lookup("location_aliases.json")


def company_domains() -> dict[str, list[str]]:
    return _load_lookup("company_domains.json")


def seniority_rules() -> dict:
    return _load_lookup("seniority_rules.json")


# ---------------------------------------------------------------------------
# Skill normalization
# ---------------------------------------------------------------------------

def canonicalize_skill(raw: str) -> str:
    """Normalize a single skill string to its canonical form."""
    cleaned = raw.strip().lower()
    cleaned = re.sub(r"[^\w\s.#+/-]", "", cleaned)
    cleaned = cleaned.strip()
    aliases = skill_aliases()
    return aliases.get(cleaned, cleaned)


def extract_skills_from_text(text: str) -> list[str]:
    """Match known skills anywhere in text and return canonical forms."""
    text_lower = text.lower()
    aliases = skill_aliases()
    found: set[str] = set()

    # Sort by length descending so longer matches take priority
    for surface_form, canonical in sorted(aliases.items(), key=lambda x: -len(x[0])):
        # Word-boundary match for multi-word skills
        pattern = r"(?<!\w)" + re.escape(surface_form) + r"(?!\w)"
        if re.search(pattern, text_lower):
            found.add(canonical)

    return sorted(found)


def canonicalize_skill_list(raw_skills: list[str]) -> list[str]:
    """Canonicalize and deduplicate a list of skill strings."""
    seen: set[str] = set()
    result: list[str] = []
    for s in raw_skills:
        canonical = canonicalize_skill(s)
        if canonical and canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result


# ---------------------------------------------------------------------------
# Title normalization
# ---------------------------------------------------------------------------

def normalize_title(raw_title: str) -> str:
    """Normalize a job title to a canonical form."""
    cleaned = raw_title.strip().lower()
    # Remove seniority prefixes for lookup
    cleaned_no_seniority = re.sub(
        r"^(senior|sr\.?|junior|jr\.?|lead|staff|principal|intern)\s+",
        "",
        cleaned,
    )
    mapping = title_normalization()
    normalized = mapping.get(cleaned, mapping.get(cleaned_no_seniority, cleaned_no_seniority))
    return normalized


# ---------------------------------------------------------------------------
# Location normalization
# ---------------------------------------------------------------------------

def normalize_location(raw_location: str) -> str:
    """Normalize a location string to 'City, Country' form."""
    if not raw_location:
        return ""
    cleaned = raw_location.strip().lower()
    cleaned = re.sub(r"[,\s]+$", "", cleaned)
    aliases = location_aliases()

    # Try exact match first
    if cleaned in aliases:
        return aliases[cleaned]

    # Try matching each known alias as a substring
    for alias, normalized in aliases.items():
        if alias in cleaned:
            return normalized

    # Return title-cased original if no match
    return raw_location.strip().title()


def extract_city_country(normalized_location: str) -> tuple[str, str]:
    """Split 'City, Country' into (city, country)."""
    if not normalized_location:
        return "", ""
    parts = [p.strip() for p in normalized_location.split(",")]
    if len(parts) >= 2:
        return parts[0], parts[-1]
    return parts[0], ""


# ---------------------------------------------------------------------------
# Seniority inference
# ---------------------------------------------------------------------------

def infer_seniority_from_title(title: str) -> SeniorityLevel:
    """Infer seniority level from a job title string."""
    title_lower = title.strip().lower()
    rules = seniority_rules()
    keywords = rules.get("title_keywords", {})

    # Check longest keywords first
    for keyword, level in sorted(keywords.items(), key=lambda x: -len(x[0])):
        if keyword in title_lower:
            try:
                return SeniorityLevel(level)
            except ValueError:
                pass

    return SeniorityLevel.UNKNOWN


def infer_seniority_from_years(years: Optional[int]) -> SeniorityLevel:
    """Infer seniority from years of experience."""
    if years is None:
        return SeniorityLevel.UNKNOWN
    if years <= 1:
        return SeniorityLevel.INTERN
    if years <= 3:
        return SeniorityLevel.JUNIOR
    if years <= 6:
        return SeniorityLevel.MID
    if years <= 10:
        return SeniorityLevel.SENIOR
    if years <= 15:
        return SeniorityLevel.STAFF
    return SeniorityLevel.PRINCIPAL


def infer_seniority(title: str, years: Optional[int] = None) -> SeniorityLevel:
    """Infer seniority from title first, falling back to years."""
    from_title = infer_seniority_from_title(title)
    if from_title != SeniorityLevel.UNKNOWN:
        return from_title
    return infer_seniority_from_years(years)


# ---------------------------------------------------------------------------
# Domain tagging
# ---------------------------------------------------------------------------

def get_domain_tags(company_names: list[str], text: str = "") -> list[str]:
    """Infer domain tags from company names and text content."""
    domains_map = company_domains()
    tags: set[str] = set()

    for company in company_names:
        company_lower = company.strip().lower()
        if company_lower in domains_map:
            tags.update(domains_map[company_lower])
        else:
            # Try partial matching
            for known, domain_list in domains_map.items():
                if known in company_lower or company_lower in known:
                    tags.update(domain_list)
                    break

    # Keyword-based domain detection from text
    text_lower = text.lower()
    domain_keywords = {
        "fintech": ["payment", "banking", "financial", "trading", "investment", "lending", "wallet"],
        "ecommerce": ["e-commerce", "ecommerce", "marketplace", "retail", "shopping"],
        "healthtech": ["health", "medical", "clinical", "hospital", "pharma", "telemedicine"],
        "edtech": ["education", "learning", "teaching", "student", "course", "training platform"],
        "saas": ["saas", "subscription", "platform as a service"],
        "gaming": ["gaming", "game development", "esports"],
        "logistics": ["logistics", "supply chain", "warehouse", "shipping", "delivery"],
        "cybersecurity": ["security", "cybersecurity", "threat", "vulnerability", "soc", "siem"],
    }
    for domain, keywords in domain_keywords.items():
        if any(kw in text_lower for kw in keywords):
            tags.add(domain)

    return sorted(tags)
