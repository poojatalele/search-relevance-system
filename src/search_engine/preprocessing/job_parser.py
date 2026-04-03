"""Parser for semi-structured job data into SearchDocument."""

from __future__ import annotations

import re
from typing import Optional

from search_engine.preprocessing.normalizers import (
    canonicalize_skill_list,
    extract_city_country,
    extract_skills_from_text,
    get_domain_tags,
    infer_seniority,
    normalize_location,
    normalize_title,
)
from search_engine.types import SearchDocument, SourceType, StructuredFields


YEARS_PATTERN = re.compile(
    r"(\d+)\+?\s*[-–]?\s*(?:\d+\s*)?(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
    re.IGNORECASE,
)

LOCATION_PATTERN = re.compile(
    r"\b(?:bangalore|bengaluru|mumbai|delhi|hyderabad|chennai|pune|kolkata|"
    r"gurgaon|gurugram|noida|ahmedabad|jaipur|indore|bhopal|kochi|"
    r"new\s+york|san\s+francisco|seattle|austin|boston|london|"
    r"berlin|singapore|dubai|toronto|remote)\b",
    re.IGNORECASE,
)

SALARY_PATTERN = re.compile(
    r"(?:₹|INR|USD|\$)\s*[\d,]+(?:\s*[-–]\s*(?:₹|INR|USD|\$)?\s*[\d,]+)?(?:\s*(?:LPA|PA|per\s+annum|/yr|/year))?",
    re.IGNORECASE,
)

EDUCATION_PATTERN = re.compile(
    r"\b(?:bachelor|master|ph\.?d|b\.?tech|m\.?tech|b\.?e\.?|m\.?e\.?|"
    r"mba|bca|mca|b\.?sc|m\.?sc|b\.?a\.?|m\.?a\.?|diploma|degree)\b",
    re.IGNORECASE,
)

DEGREE_LEVEL = {
    "phd": "doctorate",
    "ph.d": "doctorate",
    "doctorate": "doctorate",
    "master": "masters",
    "masters": "masters",
    "m.tech": "masters",
    "mtech": "masters",
    "m.e": "masters",
    "me": "masters",
    "mba": "masters",
    "mca": "masters",
    "m.sc": "masters",
    "msc": "masters",
    "m.a": "masters",
    "bachelor": "bachelors",
    "bachelors": "bachelors",
    "b.tech": "bachelors",
    "btech": "bachelors",
    "b.e": "bachelors",
    "be": "bachelors",
    "bca": "bachelors",
    "b.sc": "bachelors",
    "bsc": "bachelors",
    "b.a": "bachelors",
    "diploma": "diploma",
}


class JobParser:
    """Parses semi-structured job data into a SearchDocument."""

    def parse(
        self,
        job_id: str,
        title: str,
        description: str,
        company_name: str,
    ) -> SearchDocument:
        skills = extract_skills_from_text(f"{title} {description}")
        location = self._extract_location(description)
        normalized_loc = normalize_location(location)
        city, country = extract_city_country(normalized_loc)
        years_required = self._extract_years(description)
        education_level = self._extract_education_level(description)
        norm_title = normalize_title(title)
        seniority = infer_seniority(title, years_required)
        domain_tags = get_domain_tags([company_name], description)

        structured = StructuredFields(
            normalized_title=norm_title,
            seniority_level=seniority,
            canonical_skills=skills,
            normalized_location=normalized_loc,
            city=city,
            country=country,
            years_experience=years_required,
            domain_tags=domain_tags,
            company_names=[company_name],
            current_company=company_name,
            education_level=education_level,
            institutions=[],
        )

        from search_engine.preprocessing.rich_text import render_rich_text

        summary = self._extract_summary(description)
        rich_text = render_rich_text(structured, SourceType.JOB, summary)

        return SearchDocument(
            id=job_id,
            source_type=SourceType.JOB,
            rich_text=rich_text,
            structured=structured,
            raw_text=description[:2000],
        )

    def _extract_location(self, description: str) -> str:
        match = LOCATION_PATTERN.search(description)
        return match.group(0) if match else ""

    def _extract_years(self, description: str) -> Optional[int]:
        match = YEARS_PATTERN.search(description)
        if match:
            years = int(match.group(1))
            if 0 < years < 50:
                return years
        return None

    def _extract_education_level(self, description: str) -> Optional[str]:
        text_lower = description.lower()
        # Check highest level first
        for keyword, level in sorted(
            DEGREE_LEVEL.items(), key=lambda x: {"doctorate": 0, "masters": 1, "bachelors": 2, "diploma": 3}.get(x[1], 4)
        ):
            if keyword in text_lower:
                return level
        return None

    def _extract_summary(self, description: str) -> str:
        """Get first ~200 words of description as summary."""
        # Remove common boilerplate headers
        cleaned = re.sub(
            r"^(?:Description|About\s+(?:the\s+)?(?:Role|Job|Position)|Overview)\s*:?\s*\n?",
            "",
            description,
            flags=re.IGNORECASE,
        )
        words = cleaned.split()[:200]
        return " ".join(words)
