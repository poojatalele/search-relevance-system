"""Preprocess raw CSVs into SearchDocuments and save to disk."""

from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from search_engine.config import PROCESSED_DIR, PROJECT_ROOT
from search_engine.preprocessing.job_parser import JobParser
from search_engine.preprocessing.resume_parser import ResumeParser
from search_engine.types import SearchDocument


def preprocess_candidates(csv_paths: list[Path] | None = None) -> list[SearchDocument]:
    """Parse all candidate CSVs into SearchDocuments."""
    parser = ResumeParser()
    documents: list[SearchDocument] = []
    candidate_id = 0

    if csv_paths is None:
        csv_paths = [
            PROJECT_ROOT / "Candidates and Jobs.xlsx - candidate dump 1.csv",
            PROJECT_ROOT / "Candidates and Jobs.xlsx - candidate dump 2.csv",
        ]

    for csv_path in csv_paths:
        if not csv_path.exists():
            print(f"  WARNING: {csv_path.name} not found, skipping")
            continue

        print(f"  Parsing {csv_path.name}...")
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if not row:
                    continue
                raw_text = row[0].strip()
                if not raw_text or len(raw_text) < 50:
                    continue
                try:
                    doc = parser.parse(raw_text, f"candidate_{candidate_id:04d}")
                    documents.append(doc)
                    candidate_id += 1
                except Exception as e:
                    print(f"  WARNING: Failed to parse candidate {candidate_id}: {e}")
                    candidate_id += 1

    return documents


def preprocess_jobs(jobs_csv: Path | None = None) -> list[SearchDocument]:
    """Parse jobs CSV into SearchDocuments."""
    parser = JobParser()
    documents: list[SearchDocument] = []

    csv_path = jobs_csv or PROJECT_ROOT / "Candidates and Jobs.xlsx - Jobs.csv"
    if not csv_path.exists():
        print(f"  WARNING: {csv_path.name} not found")
        return documents

    print(f"  Parsing {csv_path.name}...")
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                doc = parser.parse(
                    job_id=row.get("id", f"job_{i:05d}"),
                    title=row.get("title", ""),
                    description=row.get("description", ""),
                    company_name=row.get("company_name", ""),
                )
                documents.append(doc)
            except Exception as e:
                print(f"  WARNING: Failed to parse job {i}: {e}")

    return documents


def save_documents(documents: list[SearchDocument], name: str) -> None:
    """Save documents to disk as pickle."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(documents, f)
    print(f"  Saved {len(documents)} documents to {path}")


def main():
    import argparse

    arg_parser = argparse.ArgumentParser(description="Preprocess raw data")
    arg_parser.add_argument(
        "--source",
        choices=["candidates", "jobs", "all"],
        default="all",
        help="Which dataset to preprocess",
    )
    arg_parser.add_argument(
        "--candidate-csvs",
        nargs="+",
        default=None,
        help="Paths to candidate CSV files (default: built-in paths)",
    )
    arg_parser.add_argument(
        "--jobs-csv",
        default=None,
        help="Path to jobs CSV file (default: built-in path)",
    )
    args = arg_parser.parse_args()

    candidate_paths = [Path(p) for p in args.candidate_csvs] if args.candidate_csvs else None
    jobs_path = Path(args.jobs_csv) if args.jobs_csv else None

    if args.source in ("candidates", "all"):
        print("\n=== Preprocessing Candidates ===")
        candidates = preprocess_candidates(candidate_paths)
        save_documents(candidates, "candidates")

        # Print sample
        if candidates:
            sample = candidates[0]
            print(f"\n  Sample candidate: {sample.id}")
            print(f"  Title: {sample.structured.normalized_title}")
            print(f"  Seniority: {sample.structured.seniority_level.value}")
            print(f"  Skills: {sample.structured.canonical_skills[:10]}")
            print(f"  Location: {sample.structured.normalized_location}")
            print(f"  Years: {sample.structured.years_experience}")
            print(f"  Company: {sample.structured.current_company}")
            print(f"  Rich text (first 200): {sample.rich_text[:200]}")

    if args.source in ("jobs", "all"):
        print("\n=== Preprocessing Jobs ===")
        jobs = preprocess_jobs(jobs_path)
        save_documents(jobs, "jobs")

        if jobs:
            sample = jobs[0]
            print(f"\n  Sample job: {sample.id}")
            print(f"  Title: {sample.structured.normalized_title}")
            print(f"  Skills: {sample.structured.canonical_skills[:10]}")
            print(f"  Location: {sample.structured.normalized_location}")
            print(f"  Company: {sample.structured.current_company}")

    print("\nDone!")


if __name__ == "__main__":
    main()
