"""Parser for unstructured resume text into SearchDocument."""

from __future__ import annotations

import re
from datetime import datetime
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


# ---------------------------------------------------------------------------
# Section detection patterns
# ---------------------------------------------------------------------------

SECTION_PATTERNS = {
    "summary": re.compile(
        r"^(?:SUMMARY|PROFILE|OBJECTIVE|ABOUT(?:\s+ME)?|CAREER\s+SUMMARY|PROFESSIONAL\s+SUMMARY)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "experience": re.compile(
        r"^(?:EXPERIENCE|WORK\s+EXPERIENCE|EMPLOYMENT|PROFESSIONAL\s+EXPERIENCE|WORK\s+HISTORY)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "education": re.compile(
        r"^(?:EDUCATION|ACADEMIC|QUALIFICATIONS|EDUCATIONAL\s+BACKGROUND)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "skills": re.compile(
        r"^(?:SKILLS|TECHNICAL\s+SKILLS|CORE\s+COMPETENCIES|TECHNOLOGIES|TECH\s+STACK|KEY\s+SKILLS)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "projects": re.compile(
        r"^(?:PROJECTS?|PERSONAL\s+PROJECTS|SIDE\s+PROJECTS)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "certifications": re.compile(
        r"^(?:CERTIFICATIONS?|LICENSES?|CREDENTIALS?)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "awards": re.compile(
        r"^(?:HONORS?\s*(?:&|AND)?\s*AWARDS?|ACHIEVEMENTS?|ACCOMPLISHMENTS?)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "extracurricular": re.compile(
        r"^(?:EXTRACURRICULARS?|CO-?CURRICULAR|ACTIVITIES|VOLUNTEER)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
}

# ---------------------------------------------------------------------------
# Extraction patterns
# ---------------------------------------------------------------------------

DATE_PATTERN = re.compile(
    r"(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s*[,.]?\s*)?\d{4}",
    re.IGNORECASE,
)

DATE_RANGE_PATTERN = re.compile(
    r"("
    r"(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)[,.]?\s*)?\d{4}"
    r")"
    r"\s*[-–—~to]+\s*"
    r"("
    r"(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)[,.]?\s*)?\d{4}"
    r"|[Pp]resent|[Cc]urrent|[Oo]ngoing|[Nn]ow"
    r")",
    re.IGNORECASE,
)

DEGREE_PATTERNS = {
    "doctorate": re.compile(r"\b(?:ph\.?d|doctor(?:ate)?)\b", re.IGNORECASE),
    "masters": re.compile(
        r"\b(?:m\.?s\.?|m\.?sc|m\.?tech|m\.?e\.?|mca|mba|master(?:s|'s)?)\b",
        re.IGNORECASE,
    ),
    "bachelors": re.compile(
        r"\b(?:b\.?s\.?|b\.?sc|b\.?tech|b\.?e\.?|bca|bachelor(?:s|'s)?|b\.?a\.?)\b",
        re.IGNORECASE,
    ),
    "diploma": re.compile(r"\b(?:diploma|associate)\b", re.IGNORECASE),
}

TITLE_LINE_PATTERN = re.compile(
    r"^(.+?(?:engineer|developer|analyst|scientist|architect|manager|lead|"
    r"designer|consultant|intern|trainee|sde|swe|devops|qa|sdet|"
    r"product\s+engineer|full[\s-]?stack|front[\s-]?end|back[\s-]?end|"
    r"mobile|android|ios|data|ml|ai|cloud|platform|software).*?)$",
    re.IGNORECASE | re.MULTILINE,
)

COMPANY_TITLE_PATTERN = re.compile(
    r"^(.+?)\s*[,|·•]\s*(.+?(?:engineer|developer|analyst|scientist|architect|"
    r"manager|lead|designer|consultant|intern|sde|swe).*?)$",
    re.IGNORECASE | re.MULTILINE,
)

LOCATION_PATTERN = re.compile(
    r"\b(?:bangalore|bengaluru|mumbai|delhi|hyderabad|chennai|pune|kolkata|"
    r"gurgaon|gurugram|noida|ahmedabad|jaipur|indore|bhopal|kochi|coimbatore|"
    r"nagpur|chandigarh|lucknow|surat|vadodara|mysore|mangalore|"
    r"new\s+york|san\s+francisco|seattle|austin|boston|chicago|london|"
    r"berlin|amsterdam|toronto|vancouver|singapore|dubai|tokyo|sydney|"
    r"remote|india|usa|uk|canada|germany|netherlands)\b",
    re.IGNORECASE,
)

YEARS_EXP_PATTERN = re.compile(
    r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
    re.IGNORECASE,
)

MONTH_TO_NUM = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


class ResumeParser:
    """Parses unstructured resume text into a SearchDocument."""

    def parse(self, raw_text: str, doc_id: str) -> SearchDocument:
        sections = self._detect_sections(raw_text)
        location = self._extract_location(raw_text)
        skills = self._extract_skills(raw_text, sections.get("skills", ""))
        experience_entries = self._extract_experience(
            sections.get("experience", ""), raw_text
        )
        years_exp = self._calculate_years(experience_entries, raw_text)
        current_title, current_company, all_companies = self._extract_current_role(
            experience_entries, raw_text
        )
        education_level, institutions = self._extract_education(
            sections.get("education", ""), raw_text
        )
        summary = self._extract_summary(sections.get("summary", ""), raw_text)

        normalized_loc = normalize_location(location)
        city, country = extract_city_country(normalized_loc)
        norm_title = normalize_title(current_title) if current_title else ""
        seniority = infer_seniority(current_title or "", years_exp)
        domain_tags = get_domain_tags(all_companies, raw_text)

        structured = StructuredFields(
            normalized_title=norm_title,
            seniority_level=seniority,
            canonical_skills=skills,
            normalized_location=normalized_loc,
            city=city,
            country=country,
            years_experience=years_exp,
            domain_tags=domain_tags,
            company_names=all_companies,
            current_company=current_company,
            education_level=education_level,
            institutions=institutions,
        )

        from search_engine.preprocessing.rich_text import render_rich_text

        rich_text = render_rich_text(structured, SourceType.CANDIDATE, summary)

        return SearchDocument(
            id=doc_id,
            source_type=SourceType.CANDIDATE,
            rich_text=rich_text,
            structured=structured,
            raw_text=raw_text,
        )

    # -----------------------------------------------------------------------
    # Section detection
    # -----------------------------------------------------------------------

    def _detect_sections(self, text: str) -> dict[str, str]:
        """Split resume into named sections based on header patterns."""
        matches: list[tuple[str, int, int]] = []
        for section_name, pattern in SECTION_PATTERNS.items():
            for m in pattern.finditer(text):
                matches.append((section_name, m.start(), m.end()))

        if not matches:
            return {}

        matches.sort(key=lambda x: x[1])
        sections: dict[str, str] = {}
        for i, (name, _, header_end) in enumerate(matches):
            if i + 1 < len(matches):
                section_text = text[header_end : matches[i + 1][1]]
            else:
                section_text = text[header_end:]
            sections[name] = section_text.strip()

        return sections

    # -----------------------------------------------------------------------
    # Location extraction
    # -----------------------------------------------------------------------

    def _extract_location(self, text: str) -> str:
        """Extract location from resume text."""
        # Check first 15 lines (contact area) first
        header_text = "\n".join(text.split("\n")[:15])
        match = LOCATION_PATTERN.search(header_text)
        if match:
            return match.group(0)

        # Fall back to searching entire text
        match = LOCATION_PATTERN.search(text)
        if match:
            return match.group(0)
        return ""

    # -----------------------------------------------------------------------
    # Skills extraction
    # -----------------------------------------------------------------------

    def _extract_skills(self, full_text: str, skills_section: str) -> list[str]:
        """Extract and canonicalize skills from the resume."""
        # Combine skills from the skills section and full text matching
        section_skills: list[str] = []
        if skills_section:
            # Remove category labels like "Soft skills:", "Developer Tools:", etc.
            cleaned_section = re.sub(
                r"(?:^|\n)\s*(?:soft\s+skills?|developer\s+tools?|languages?|"
                r"frameworks?|databases?|tools?\s*&?\s*(?:technologies)?|"
                r"technologies?|web\s+(?:frontend|backend)|mobile\s+development|"
                r"cloud|devops|other|core\s+competencies?|technical\s+skills?|"
                r"programming|libraries)\s*[:;–-]\s*",
                "\n",
                skills_section,
                flags=re.IGNORECASE,
            )
            # Split skills section by common delimiters
            raw = re.split(r"[,|•·\n]+", cleaned_section)
            raw = [s.strip() for s in raw if s.strip()]
            # Remove remaining noise entries
            raw = [
                s
                for s in raw
                if not re.match(
                    r"^(soft\s+skills?|developer\s+tools?|languages?|frameworks?|"
                    r"databases?|tools?|technologies?|other|web|mobile|cloud|"
                    r"page\s+\d|[\d.]+|and|or|etc\.?|.+page\s+\d+\s+of\s+\d+)$",
                    s,
                    re.IGNORECASE,
                )
                and len(s) < 40
                and "page" not in s.lower().split()[-2:]  # skip "- page N of M"
            ]
            section_skills = canonicalize_skill_list(raw)

        # Also do dictionary-based extraction from full text
        text_skills = extract_skills_from_text(full_text)

        # Merge: section skills first, then text skills
        seen: set[str] = set()
        merged: list[str] = []
        for s in section_skills + text_skills:
            if s not in seen:
                seen.add(s)
                merged.append(s)
        return merged

    # -----------------------------------------------------------------------
    # Experience extraction
    # -----------------------------------------------------------------------

    def _extract_experience(
        self, experience_section: str, full_text: str
    ) -> list[dict]:
        """Extract experience entries with title, company, dates."""
        entries: list[dict] = []
        text = experience_section or full_text

        # Find all date ranges
        date_ranges = list(DATE_RANGE_PATTERN.finditer(text))
        if not date_ranges:
            return entries

        for i, match in enumerate(date_ranges):
            # Get context around the date range (lines before and after)
            start_pos = max(0, match.start() - 300)
            context_before = text[start_pos : match.start()]
            context_after = text[match.end() : match.end() + 200]
            lines_before = [l.strip() for l in context_before.split("\n") if l.strip()]
            lines_after = [l.strip() for l in context_after.split("\n") if l.strip()]

            title = ""
            company = ""

            # Pattern 1: "Title\nDate\nCompany" (common format)
            # Look at line after date for company name
            if lines_after:
                first_after = lines_after[0]
                if (
                    not first_after.startswith(("•", "-", "*", "–"))
                    and len(first_after) < 80
                    and not DATE_RANGE_PATTERN.search(first_after)
                ):
                    company = first_after.strip()

            # Look for title/company in the 1-3 lines before the date
            for line in reversed(lines_before[-3:]):
                # Skip bullet points and section headers
                if line.startswith(("•", "-", "*", "–")):
                    continue
                if any(p.match(line) for p in SECTION_PATTERNS.values()):
                    continue

                # Check for "Title, Company" or "Company, Title" on one line
                combo = re.match(r"^(.+?)\s*[,|·]\s*(.+)$", line)
                if combo:
                    part1, part2 = combo.group(1).strip(), combo.group(2).strip()
                    if TITLE_LINE_PATTERN.match(part1):
                        title = part1
                        if not company:
                            company = part2
                    elif TITLE_LINE_PATTERN.match(part2):
                        title = part2
                        if not company:
                            company = part1
                    else:
                        if not company:
                            company = part1
                    continue

                # Try matching as a title
                if not title:
                    title_match = TITLE_LINE_PATTERN.match(line)
                    if title_match:
                        title = title_match.group(1).strip()
                        continue

                # Otherwise might be a company name
                if not company:
                    if len(line) < 80 and not line.startswith(("•", "-")):
                        company = line.strip()

            start_date = self._parse_date(match.group(1))
            end_str = match.group(2).strip().lower()
            if end_str in ("present", "current", "ongoing", "now"):
                end_date = datetime.now()
            else:
                end_date = self._parse_date(match.group(2))

            entries.append(
                {
                    "title": title,
                    "company": company,
                    "start_date": start_date,
                    "end_date": end_date,
                    "raw": match.group(0),
                }
            )

        return entries

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse a date string like 'Jan 2025' or '2023' into datetime."""
        date_str = date_str.strip().rstrip(",.")
        # Try "Month Year"
        m = re.match(
            r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
            r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
            r"Dec(?:ember)?)[,.]?\s*(\d{4})",
            date_str,
            re.IGNORECASE,
        )
        if m:
            month_str = m.group(1).lower()[:3]
            month = MONTH_TO_NUM.get(month_str, 1)
            year = int(m.group(2))
            return datetime(year, month, 1)

        # Try just year
        m = re.match(r"(\d{4})", date_str)
        if m:
            return datetime(int(m.group(1)), 1, 1)

        return None

    # -----------------------------------------------------------------------
    # Years calculation
    # -----------------------------------------------------------------------

    def _calculate_years(
        self, entries: list[dict], full_text: str
    ) -> Optional[int]:
        """Calculate total years of experience."""
        # First try explicit mention
        match = YEARS_EXP_PATTERN.search(full_text)
        if match:
            years = int(match.group(1))
            if 0 < years < 50:
                return years

        # Calculate from date ranges
        if not entries:
            return None

        dates = []
        for e in entries:
            if e.get("start_date"):
                dates.append(e["start_date"])
            if e.get("end_date"):
                dates.append(e["end_date"])

        if len(dates) >= 2:
            min_date = min(dates)
            max_date = max(dates)
            years = (max_date - min_date).days // 365
            if 0 < years < 50:
                return years

        return None

    # -----------------------------------------------------------------------
    # Current role extraction
    # -----------------------------------------------------------------------

    def _extract_current_role(
        self, entries: list[dict], full_text: str
    ) -> tuple[str, str, list[str]]:
        """Extract current title, current company, and all company names."""
        all_companies: list[str] = []
        current_title = ""
        current_company = ""

        if entries:
            # Sort by start_date, most recent first
            sorted_entries = sorted(
                entries,
                key=lambda x: x.get("start_date") or datetime.min,
                reverse=True,
            )
            for entry in sorted_entries:
                company = entry.get("company", "").strip()
                if company:
                    # Clean company name
                    company = re.sub(r"\s*[,|]\s*$", "", company)
                    if company and company not in all_companies:
                        all_companies.append(company)

            # Most recent entry
            if sorted_entries:
                current_title = sorted_entries[0].get("title", "")
                current_company = sorted_entries[0].get("company", "")

        # Fallback: try to find title from first few lines
        if not current_title:
            lines = full_text.strip().split("\n")
            for line in lines[:10]:
                line = line.strip()
                if TITLE_LINE_PATTERN.match(line):
                    current_title = line
                    break

        return current_title, current_company, all_companies

    # -----------------------------------------------------------------------
    # Education extraction
    # -----------------------------------------------------------------------

    def _extract_education(
        self, education_section: str, full_text: str
    ) -> tuple[Optional[str], list[str]]:
        """Extract education level and institution names."""
        text = education_section or full_text
        education_level = None
        institutions: list[str] = []

        # Check degree patterns in order of highest to lowest
        for level, pattern in DEGREE_PATTERNS.items():
            if pattern.search(text):
                education_level = level
                break

        # Extract institution names (heuristic: lines with known patterns)
        institution_patterns = [
            r"(?:University|Institute|College|School|Academy|IIT|NIT|BITS|VIT|"
            r"IIIT|ISB|IIM|NSIT|DTU|IISC|MIT|Stanford|Harvard|CMU)\b[^.\n]*",
        ]
        for pat in institution_patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                inst = m.group(0).strip()
                if inst and inst not in institutions and len(inst) < 100:
                    institutions.append(inst)

        return education_level, institutions

    # -----------------------------------------------------------------------
    # Summary extraction
    # -----------------------------------------------------------------------

    def _extract_summary(self, summary_section: str, full_text: str) -> str:
        """Extract a summary/profile text."""
        if summary_section:
            # Take first 200 words
            words = summary_section.split()[:200]
            return " ".join(words)

        # Try to find summary-like content in first 10 lines
        lines = full_text.strip().split("\n")
        for line in lines[:10]:
            line = line.strip()
            # Look for longer descriptive lines (likely a summary)
            if len(line) > 80 and not line.startswith(("•", "-", "*")):
                if not re.search(r"[@\[\]]", line):
                    return line

        return ""
