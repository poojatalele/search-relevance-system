"""Core data models for the search relevance engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SourceType(str, Enum):
    CANDIDATE = "candidate"
    JOB = "job"


class SeniorityLevel(str, Enum):
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    PRINCIPAL = "principal"
    LEAD = "lead"
    DIRECTOR = "director"
    VP = "vp"
    UNKNOWN = "unknown"


@dataclass
class StructuredFields:
    normalized_title: str = ""
    seniority_level: SeniorityLevel = SeniorityLevel.UNKNOWN
    canonical_skills: list[str] = field(default_factory=list)
    normalized_location: str = ""
    city: str = ""
    country: str = ""
    years_experience: Optional[int] = None
    domain_tags: list[str] = field(default_factory=list)
    company_names: list[str] = field(default_factory=list)
    current_company: str = ""
    education_level: Optional[str] = None
    institutions: list[str] = field(default_factory=list)


@dataclass
class SearchDocument:
    id: str
    source_type: SourceType
    rich_text: str
    structured: StructuredFields
    raw_text: str = ""


@dataclass
class ParsedQuery:
    raw_query: str
    semantic_query: str
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    excluded_patterns: list[str] = field(default_factory=list)
    location: Optional[str] = None
    min_years: Optional[int] = None
    max_years: Optional[int] = None
    seniority: Optional[SeniorityLevel] = None
    domain_preference: Optional[str] = None
    company_preference: Optional[str] = None


@dataclass
class ScoreBreakdown:
    retrieval_score: float = 0.0
    reranker_score: float = 0.0
    skill_overlap_score: float = 0.0
    title_relevance_score: float = 0.0
    location_match_score: float = 0.0
    experience_fit_score: float = 0.0
    domain_match_score: float = 0.0
    bonus: float = 0.0
    penalty: float = 0.0


@dataclass
class SearchResult:
    document: SearchDocument
    final_score: float
    rank: int
    score_breakdown: ScoreBreakdown
    explanation: dict = field(default_factory=dict)
