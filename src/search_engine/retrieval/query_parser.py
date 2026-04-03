"""Parse natural language queries into structured ParsedQuery."""

from __future__ import annotations

import re

from search_engine.preprocessing.normalizers import (
    canonicalize_skill,
    location_aliases,
)
from search_engine.types import ParsedQuery, SeniorityLevel


# Skill patterns — match common tech skills in queries
SKILL_WORDS = [
    "python", "java", "javascript", "typescript", "go", "golang", "rust", "ruby",
    "scala", "kotlin", "swift", "dart", "php", "c\\+\\+", "cpp", "c#", "csharp",
    "react", "angular", "vue", "nextjs", "next\\.js", "nodejs", "node\\.js",
    "django", "flask", "fastapi", "spring", "spring boot",
    "docker", "kubernetes", "k8s", "aws", "gcp", "azure",
    "postgresql", "postgres", "mysql", "mongodb", "redis", "elasticsearch",
    "kafka", "rabbitmq", "graphql", "rest",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
    "machine learning", "ml", "deep learning", "nlp", "computer vision",
    "data science", "data engineering", "devops", "sre",
    "flutter", "react native", "android", "ios",
    "sql", "nosql", "microservices", "serverless",
    "git", "linux", "terraform", "ansible", "jenkins",
    "figma", "ui/ux", "agile", "scrum",
]

SKILL_PATTERN = re.compile(
    r"\b(" + "|".join(SKILL_WORDS) + r")\b",
    re.IGNORECASE,
)

YEARS_PATTERN = re.compile(
    r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
    re.IGNORECASE,
)

SENIORITY_PATTERN = re.compile(
    r"\b(intern|junior|mid(?:[\s-]?level)?|senior|staff|lead|principal|"
    r"entry[\s-]?level|fresher)\b",
    re.IGNORECASE,
)

NEGATION_PATTERN = re.compile(
    r"(?:not|no|without|exclude|excluding|except)\s+(.+?)(?:\s*[,.]|\s+(?:and|or|but)\s|$)",
    re.IGNORECASE,
)

SENIORITY_MAP = {
    "intern": SeniorityLevel.INTERN,
    "junior": SeniorityLevel.JUNIOR,
    "entry level": SeniorityLevel.JUNIOR,
    "entry-level": SeniorityLevel.JUNIOR,
    "fresher": SeniorityLevel.JUNIOR,
    "mid": SeniorityLevel.MID,
    "mid level": SeniorityLevel.MID,
    "mid-level": SeniorityLevel.MID,
    "senior": SeniorityLevel.SENIOR,
    "staff": SeniorityLevel.STAFF,
    "lead": SeniorityLevel.LEAD,
    "principal": SeniorityLevel.PRINCIPAL,
}


def parse_query(query: str) -> ParsedQuery:
    """Parse a natural language search query into a structured ParsedQuery."""
    # Extract skills
    skill_matches = SKILL_PATTERN.findall(query)
    skills = [canonicalize_skill(s) for s in skill_matches]
    # Deduplicate preserving order
    seen: set[str] = set()
    unique_skills: list[str] = []
    for s in skills:
        if s not in seen:
            seen.add(s)
            unique_skills.append(s)

    # Extract years
    years_match = YEARS_PATTERN.search(query)
    min_years = int(years_match.group(1)) if years_match else None

    # Extract seniority
    seniority_match = SENIORITY_PATTERN.search(query)
    seniority = None
    if seniority_match:
        raw = seniority_match.group(1).lower().strip()
        seniority = SENIORITY_MAP.get(raw)

    # Extract location
    location = None
    loc_aliases = location_aliases()
    query_lower = query.lower()
    for alias in sorted(loc_aliases.keys(), key=len, reverse=True):
        if alias in query_lower:
            location = alias
            break

    # Extract negation patterns
    negations = NEGATION_PATTERN.findall(query)
    excluded = [n.strip() for n in negations if n.strip()]

    # Extract domain preference
    domain_keywords = {
        "fintech": ["fintech", "financial", "payments", "banking"],
        "ecommerce": ["ecommerce", "e-commerce", "marketplace", "retail"],
        "healthtech": ["healthtech", "health", "medical"],
        "edtech": ["edtech", "education"],
        "saas": ["saas"],
        "gaming": ["gaming"],
    }
    domain_preference = None
    for domain, keywords in domain_keywords.items():
        if any(kw in query_lower for kw in keywords):
            domain_preference = domain
            break

    return ParsedQuery(
        raw_query=query,
        semantic_query=query,
        required_skills=unique_skills,
        excluded_patterns=excluded,
        location=location,
        min_years=min_years,
        seniority=seniority,
        domain_preference=domain_preference,
    )
