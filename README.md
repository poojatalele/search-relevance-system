# Search Relevance Engine

A search and relevance system that ranks candidates against job queries (or jobs against candidate queries) using a hybrid retrieval pipeline. Built for a dataset of ~1,700 resumes and ~15,900 job listings.

## How It Works

The system processes a natural language query through a multi-stage pipeline:

```
Query
  |
  v
[1] Query Parsing        -- extract skills, seniority, location, years, domain
  |
  v
[2] Hybrid Retrieval     -- BM25 (keyword) + FAISS (semantic) + RRF fusion
  |
  v
[3] Cross-Encoder        -- rerank top candidates with a fine-tuned reranker
  |
  v
[4] Structured Scoring   -- overlay skill match, title, location, experience, domain signals
  |
  v
Top 20 results with score breakdowns and explanations
```

### Pipeline Details

| Stage | Method | Purpose |
|-------|--------|---------|
| BM25 | `rank_bm25` (BM25Okapi) | Term-level keyword matching with length normalization |
| Dense | FAISS `IndexFlatIP` (768-dim) | Semantic similarity via sentence embeddings |
| Fusion | Reciprocal Rank Fusion (k=60) | Merges BM25 + Dense ranked lists into a single list |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-12-v2` | Cross-attention reranking for deep relevance |
| Structured | Weighted signal overlay | Skill overlap, seniority alignment, location, experience, domain |

 I'm thinking instead of Streamlit, let's just skip it. It's really hard to get done right now. Whenever the main pipeline, that is search_cli.py, is run initially, it should ask a question like, "Are you a recruiter or a job seeker?" Something, and based on that the flow should go 
```

All weights are configurable via YAML in `config/`.

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Place raw CSVs in data/raw/
#   - candidates.csv (resume data)
#   - jobs.csv (job listing data)
```

## Usage

### Step 1: Preprocess raw data

Parses raw CSVs into structured `SearchDocument` objects (skill extraction, title normalization, location resolution, experience parsing).

```bash
python scripts/preprocess.py --source candidates
python scripts/preprocess.py --source jobs
```

### Step 2: Build search indices

Generates sentence embeddings, builds FAISS vector index and BM25 index.

```bash
python scripts/build_index.py --corpus candidates
python scripts/build_index.py --corpus jobs
```

### Step 3: Search

```bash
# Single query
python scripts/search_cli.py "senior backend engineer, 4+ years, Python and Go, Bangalore"

# Interactive mode
python scripts/search_cli.py --interactive

# Specify corpus and result count
python scripts/search_cli.py "data scientist with ML experience" --corpus candidates --top-k 10

# Run specific pipeline variant (for comparison)
python scripts/search_cli.py "react developer" --mode bm25
```

Output is automatically saved to `output/output.txt` (or use `--output path/to/file.txt`).

### Pipeline Modes

| Mode | Pipeline |
|------|----------|
| `bm25` | BM25 only |
| `dense` | FAISS only |
| `hybrid` | BM25 + Dense + RRF |
| `hybrid_reranker` | Hybrid + Cross-Encoder |
| `full` (default) | Hybrid + Cross-Encoder + Structured Scoring |

### Other Scripts

```bash
# Run ablation study across all pipeline variants
python scripts/run_evaluation.py --corpus candidates --ablation

# Debug trace showing every intermediate output
python scripts/debug_pipeline.py

# Export processed documents to CSV for manual inspection
python scripts/export_processed.py --corpus candidates
```

## Project Structure

```
search-relevance-system/
|-- config/
|   |-- default.yaml              # Default scoring weights and model config
|   |-- candidate_search.yaml     # Candidate-specific overrides
|   |-- job_search.yaml           # Job-specific overrides
|-- data/
|   |-- raw/                      # Input CSVs (candidates.csv, jobs.csv)
|   |-- processed/                # Parsed SearchDocument pickles
|   |-- indices/                  # FAISS + BM25 indices per corpus
|   |-- lookups/                  # Skill aliases, title normalization, location aliases
|-- scripts/
|   |-- preprocess.py             # Parse raw CSVs into SearchDocuments
|   |-- build_index.py            # Build FAISS + BM25 indices
|   |-- search_cli.py             # Interactive search CLI
|   |-- run_evaluation.py         # Evaluation and ablation runner
|   |-- debug_pipeline.py         # Full pipeline trace for debugging
|   |-- export_processed.py       # Export processed docs to readable CSV
|-- src/search_engine/
|   |-- types.py                  # Core data models (SearchDocument, ScoreBreakdown, etc.)
|   |-- config.py                 # YAML-driven configuration
|   |-- preprocessing/
|   |   |-- normalizers.py        # Skill, title, location normalization
|   |   |-- resume_parser.py      # Unstructured resume text parsing
|   |   |-- job_parser.py         # Semi-structured job CSV parsing
|   |   |-- rich_text.py          # Template rendering for embedding input
|   |-- indexing/
|   |   |-- embedder.py           # SentenceTransformer wrapper
|   |   |-- vector_index.py       # FAISS IndexFlatIP wrapper
|   |   |-- bm25_index.py         # rank_bm25 wrapper
|   |   |-- corpus.py             # SearchCorpus (FAISS + BM25 + documents)
|   |-- retrieval/
|   |   |-- query_parser.py       # Natural language query parsing
|   |   |-- hybrid_retriever.py   # BM25 + Dense + RRF fusion
|   |   |-- reranker.py           # Cross-encoder reranker
|   |   |-- structured_scorer.py  # Signal scoring and explanation generation
|   |   |-- pipeline.py           # Main search() entry point
|   |-- evaluation/
|       |-- queries.py            # 20 evaluation queries (easy/medium/hard/edge)
|       |-- ablation.py           # Ablation study across pipeline variants
|-- output/                       # Search output files
|-- requirements.txt
|-- pyproject.toml
|-- Makefile
```

## Design Decisions

- **FAISS over managed vector DBs** -- For ~17K documents, brute-force `IndexFlatIP` gives exact results in <5ms. No server, no network overhead, no extra infra. A `VectorIndex` protocol abstraction allows swapping to Qdrant/Pinecone later if scale demands it.
- **Direction-agnostic** -- The same `search(query, corpus, config)` function handles both "find candidates for this role" and "find jobs for this candidate". Direction is determined by which corpus and config are passed in.
- **Protocol-based abstractions** -- `VectorIndex` is interface-driven, making the vector store swappable without changing retrieval logic.
- **YAML-driven configuration** -- No magic numbers in code. All weights, model names, and top-k values are configurable per search direction.
- **Lookup tables** -- Skill aliases (~200), title normalization (~50), location aliases (~65), and company-to-domain mappings (~90) are maintained as JSON files, not hardcoded.

## Models Used

| Model | Role | Size |
|-------|------|------|
| `all-mpnet-base-v2` | Bi-encoder for document/query embeddings (768-dim) | ~420MB |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | Cross-encoder for reranking | ~130MB |
