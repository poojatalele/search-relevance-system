"""Export processed SearchDocuments to a readable CSV for manual inspection.

Creates a CSV with one row per candidate/job, showing:
- All structured fields (title, skills, location, seniority, years, etc.)
- The rich_text used for embedding/BM25
- First 500 chars of the original raw resume text
"""

from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from search_engine.config import PROCESSED_DIR, PROJECT_ROOT


def export_to_csv(source: str):
    pkl_path = PROCESSED_DIR / f"{source}.pkl"
    if not pkl_path.exists():
        print(f"ERROR: {pkl_path} not found. Run preprocess.py first.")
        return

    with open(pkl_path, "rb") as f:
        documents = pickle.load(f)

    out_path = PROJECT_ROOT / "data" / f"{source}_processed.csv"

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id",
            "normalized_title",
            "seniority_level",
            "canonical_skills",
            "normalized_location",
            "city",
            "country",
            "years_experience",
            "current_company",
            "all_companies",
            "domain_tags",
            "education_level",
            "institutions",
            "rich_text",
            "raw_text_first_500",
        ])

        for doc in documents:
            s = doc.structured
            writer.writerow([
                doc.id,
                s.normalized_title,
                s.seniority_level.value,
                " | ".join(s.canonical_skills),
                s.normalized_location,
                s.city,
                s.country,
                s.years_experience if s.years_experience is not None else "",
                s.current_company,
                " | ".join(s.company_names),
                " | ".join(s.domain_tags),
                s.education_level or "",
                " | ".join(s.institutions),
                doc.rich_text,
                doc.raw_text[:500].replace("\n", " "),
            ])

    print(f"Exported {len(documents)} {source} to {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Export processed data to CSV")
    parser.add_argument("--source", choices=["candidates", "jobs", "all"], default="candidates")
    args = parser.parse_args()

    if args.source in ("candidates", "all"):
        export_to_csv("candidates")
    if args.source in ("jobs", "all"):
        export_to_csv("jobs")


if __name__ == "__main__":
    main()
