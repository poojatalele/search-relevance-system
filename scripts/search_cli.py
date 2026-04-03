"""Interactive search CLI with role-based flow."""

from __future__ import annotations

import argparse
import re as _re
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import time

from search_engine.config import load_config
from search_engine.indexing.corpus import SearchCorpus
from search_engine.indexing.embedder import Embedder
from search_engine.retrieval.pipeline import search
from search_engine.retrieval.query_parser import parse_query
from search_engine.retrieval.reranker import Reranker

# ── Output tee: terminal (with colors) + file (clean text) ──────────────
_ANSI_ESCAPE = _re.compile(r"\033\[[0-9;]*m")
_output_file = None


def _open_output_file(path: Path):
    global _output_file
    path.parent.mkdir(parents=True, exist_ok=True)
    _output_file = open(path, "w", encoding="utf-8")


def _close_output_file():
    global _output_file
    if _output_file:
        _output_file.close()
        _output_file = None


def _print(msg: str = ""):
    print(msg)
    if _output_file:
        _output_file.write(_ANSI_ESCAPE.sub("", msg) + "\n")


def format_result(result, config=None, show_explanation: bool = True) -> str:
    """Format a SearchResult for display with detailed ranking explanation."""
    doc = result.document
    s = doc.structured
    b = result.score_breakdown
    e = result.explanation or {}

    w = config.weights if config else None

    lines = []

    
    lines.append(f"  \033[1m#{result.rank}\033[0m  \033[90m[{doc.id}]\033[0m  — Score: \033[1m{result.final_score:.4f}\033[0m")
    lines.append(f"      Title: {s.normalized_title or 'N/A'}  |  Company: {s.current_company or 'N/A'}")
    lines.append(f"      Location: {s.normalized_location or 'N/A'}  |  Seniority: {s.seniority_level.value}  |  Years: {s.years_experience or 'N/A'}  |  Education: {s.education_level or 'N/A'}")
    lines.append(f"      Skills: {', '.join(s.canonical_skills[:12]) or 'N/A'}")
    if s.domain_tags:
        lines.append(f"      Domain: {', '.join(s.domain_tags)}")

    if not show_explanation:
        return "\n".join(lines)

    # Score breakdown table
    lines.append("")
    lines.append("      \033[93mScore Breakdown:\033[0m")

    if w:
        lines.append(f"        Semantic relevance (reranker):  {b.reranker_score:.3f}  x {w.reranker:.2f} weight  = {b.reranker_score * w.reranker:.4f}")
        lines.append(f"        Skill overlap:                  {b.skill_overlap_score:.3f}  x {w.skill_overlap:.2f} weight  = {b.skill_overlap_score * w.skill_overlap:.4f}")
        lines.append(f"        Title/seniority alignment:      {b.title_relevance_score:.3f}  x {w.title_relevance:.2f} weight  = {b.title_relevance_score * w.title_relevance:.4f}")
        lines.append(f"        Location match:                 {b.location_match_score:.3f}  x {w.location_match:.2f} weight  = {b.location_match_score * w.location_match:.4f}")
        lines.append(f"        Domain match:                   {b.domain_match_score:.3f}  x {w.domain_match:.2f} weight  = {b.domain_match_score * w.domain_match:.4f}")
        lines.append(f"        Experience fit:                 {b.experience_fit_score:.3f}  x {w.experience_fit:.2f} weight  = {b.experience_fit_score * w.experience_fit:.4f}")
    else:
        lines.append(f"        Semantic relevance (reranker):  {b.reranker_score:.3f}")
        lines.append(f"        Skill overlap:                  {b.skill_overlap_score:.3f}")
        lines.append(f"        Title/seniority alignment:      {b.title_relevance_score:.3f}")
        lines.append(f"        Location match:                 {b.location_match_score:.3f}")
        lines.append(f"        Domain match:                   {b.domain_match_score:.3f}")
        lines.append(f"        Experience fit:                 {b.experience_fit_score:.3f}")

    if b.penalty > 0:
        lines.append(f"        Penalty:                        -{b.penalty:.3f}")

    # Why this result — one concise line
    lines.append("")
    lines.append("      \033[92mWhy this result:\033[0m")

    parts = []

    # Semantic / reranker signal
    if b.reranker_score >= 0.8:
        parts.append("strong semantic match via reranker")
    elif b.reranker_score >= 0.5:
        parts.append("moderate semantic relevance")
    else:
        parts.append("weak semantic match, boosted by structured signals")

    # Skills
    matched = e.get("matched_skills", [])
    missing = e.get("missing_skills", [])
    if matched and not missing:
        parts.append(f"all required skills found ({', '.join(matched)})")
    elif matched and missing:
        parts.append(f"skills {', '.join(matched)} matched but missing {', '.join(missing)}")
    elif missing:
        parts.append(f"missing required skills: {', '.join(missing)}")

    # Seniority + location + experience in brief
    alignment = e.get("title_alignment", "")
    loc_status = e.get("location_status", "")
    fits = []
    if alignment == "exact match":
        fits.append("seniority")
    if loc_status == "match":
        fits.append("location")
    if b.experience_fit_score >= 1.0 and e.get("experience_fit", "") not in ("no constraint", "unknown", ""):
        fits.append("experience")
    if fits:
        parts.append(f"{', '.join(fits)} match")

    # Negatives
    if alignment == "mismatch":
        parts.append(f"seniority mismatch ({s.seniority_level.value})")
    if loc_status == "mismatch":
        parts.append(f"location mismatch ({s.normalized_location})")

    lines.append(f"        {'; '.join(parts)}.")

    return "\n".join(lines)


# ── Role selection helpers ───────────────────────────────────────────────

def _ask_role() -> str:
    """Ask the user whether they are a recruiter or a job seeker."""
    print("\n\033[1m\033[96m" + "=" * 60 + "\033[0m")
    print("\033[1m  Welcome to the Search Relevance Engine\033[0m")
    print("\033[1m\033[96m" + "=" * 60 + "\033[0m\n")
    print("  How are you using this system?\n")
    print("    \033[1m1.\033[0m  Recruiter    — search for candidates")
    print("    \033[1m2.\033[0m  Job Seeker   — search for jobs\n")

    while True:
        choice = input("  Enter 1 or 2: ").strip()
        if choice in ("1", "recruiter"):
            return "recruiter"
        if choice in ("2", "job seeker", "jobseeker", "candidate"):
            return "job_seeker"
        print("  Please enter 1 or 2.")


def _recruiter_weight_setup(config) -> int:
    """Let a recruiter optionally adjust scoring weights and top-k."""
    print("\n\033[93m  Current scoring weights:\033[0m")
    w = config.weights
    print(f"    1. Reranker (semantic relevance):  {w.reranker:.2f}")
    print(f"    2. Skill overlap:                  {w.skill_overlap:.2f}")
    print(f"    3. Title/seniority relevance:      {w.title_relevance:.2f}")
    print(f"    4. Experience fit:                  {w.experience_fit:.2f}")
    print(f"    5. Location match:                  {w.location_match:.2f}")
    print(f"    6. Domain match:                    {w.domain_match:.2f}")
    print()

    adjust = input("  Adjust weights? (y/n, default n): ").strip().lower()
    if adjust in ("y", "yes"):
        print("\n  Enter new weight for each signal (0.0 – 1.0). Press Enter to keep current.\n")

        fields = [
            ("reranker", "Reranker (semantic relevance)"),
            ("skill_overlap", "Skill overlap"),
            ("title_relevance", "Title/seniority relevance"),
            ("experience_fit", "Experience fit"),
            ("location_match", "Location match"),
            ("domain_match", "Domain match"),
        ]
        for attr, label in fields:
            current = getattr(w, attr)
            val = input(f"    {label} [{current:.2f}]: ").strip()
            if val:
                try:
                    setattr(w, attr, float(val))
                except ValueError:
                    print(f"      Invalid — keeping {current:.2f}")

        # Show updated weights
        print("\n\033[92m  Updated weights:\033[0m")
        for attr, label in fields:
            print(f"    {label}:  {getattr(w, attr):.2f}")

    # Top-K
    top_k_input = input(f"\n  Number of results to return [{config.final_top_k}]: ").strip()
    if top_k_input:
        try:
            config.final_top_k = int(top_k_input)
        except ValueError:
            print(f"    Invalid — keeping {config.final_top_k}")

    return config.final_top_k


def main():
    parser = argparse.ArgumentParser(description="Search CLI")
    parser.add_argument("query", nargs="?", default=None, help="Search query")
    parser.add_argument("--corpus", default=None, help="Corpus to search (candidates/jobs)")
    parser.add_argument("--mode", default="full", choices=["bm25", "dense", "hybrid", "hybrid_reranker", "full"])
    parser.add_argument("--top-k", type=int, default=None, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--output", "-o", default=None, help="Save output to file")
    parser.add_argument("--role", default=None, choices=["recruiter", "job_seeker"], help="Skip role prompt")
    args = parser.parse_args()

    # Default output path
    out_path = Path(args.output) if args.output else (
        Path(__file__).resolve().parent.parent / "output" / "output.txt"
    )
    _open_output_file(out_path)

    # ── Role selection ──────────────────────────────────────────────
    role = args.role or _ask_role()

    config = load_config()

    if role == "recruiter":
        corpus_name = args.corpus or "candidates"
        _print(f"\n  \033[1mMode: Recruiter\033[0m — searching {corpus_name}")
        if args.top_k:
            config.final_top_k = args.top_k
        _recruiter_weight_setup(config)
    else:
        corpus_name = args.corpus or "jobs"
        _print(f"\n  \033[1mMode: Job Seeker\033[0m — searching {corpus_name}")
        if args.top_k:
            config.final_top_k = args.top_k
        # Fixed weights for job seekers — no customization
        _print("  (Using default scoring weights)\n")

    # ── Load corpus & models ────────────────────────────────────────
    embedder = Embedder(config.embedding_model)
    _print(f"  Loading {corpus_name} corpus...")

    try:
        corpus = SearchCorpus.load(corpus_name, embedder)
    except FileNotFoundError:
        _print(f"\n  \033[91mError: '{corpus_name}' index not found.\033[0m")
        _print(f"  Build it first:  python scripts/build_index.py --corpus {corpus_name}")
        _close_output_file()
        sys.exit(1)

    reranker = None
    if args.mode in ("hybrid_reranker", "full"):
        _print("  Loading reranker...")
        reranker = Reranker(config.reranker_model)

    def run_query(query: str):
        _print(f"\n\033[1m\033[96m{'=' * 80}\033[0m")
        _print(f"\033[1mQuery:\033[0m {query}")
        _print(f"\033[1mMode:\033[0m {args.mode}  |  \033[1mCorpus:\033[0m {corpus_name}  |  \033[1mTop-K:\033[0m {config.final_top_k}")
        _print(f"\033[1m\033[96m{'=' * 80}\033[0m")

        # Show parsed query
        parsed = parse_query(query)
        _print(f"\n  \033[93mParsed Query:\033[0m")
        _print(f"    Semantic text:  {parsed.semantic_query}")
        if parsed.required_skills:
            _print(f"    Skills:         {', '.join(parsed.required_skills)}")
        if parsed.seniority:
            _print(f"    Seniority:      {parsed.seniority.value}")
        if parsed.location:
            _print(f"    Location:       {parsed.location}")
        if parsed.min_years is not None:
            _print(f"    Min years:      {parsed.min_years}")
        if parsed.domain_preference:
            _print(f"    Domain:         {parsed.domain_preference}")
        if parsed.excluded_patterns:
            _print(f"    Excluded:       {', '.join(parsed.excluded_patterns)}")

        t0 = time.time()
        results = search(query, corpus, config, reranker=reranker, mode=args.mode)
        elapsed = time.time() - t0

        _print(f"\n  \033[1m{len(results)} results in {elapsed:.2f}s\033[0m\n")
        _print(f"  {'─' * 76}\n")
        for r in results:
            _print(format_result(r, config=config))
            _print(f"\n  {'─' * 76}\n")

    # ── Run query / interactive loop ────────────────────────────────
    if args.query:
        run_query(args.query)

    if args.interactive or not args.query:
        prompt_label = "Recruiter" if role == "recruiter" else "JobSeeker"
        _print(f"\n  Interactive mode. Type 'quit' to exit.\n")
        while True:
            try:
                query = input(f"  {prompt_label}> ").strip()
                if query.lower() in ("quit", "exit", "q"):
                    break
                if query:
                    run_query(query)
            except (EOFError, KeyboardInterrupt):
                break

    _close_output_file()
    print(f"\n  Output saved to: {out_path}")
    print("  Bye!")


if __name__ == "__main__":
    main()
