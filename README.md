# Search Relevance Engine

A direction-agnostic search and relevance system that ranks candidates against job queries (or jobs against candidate queries) using a hybrid retrieval pipeline. Built for a dataset of ~1,700 resumes and ~15,900 job listings.

## How It Works

The system has two phases: **offline** (run once to prepare data and indices) and **online** (every search query, takes 2-5 seconds).

### Pipeline

```
                            OFFLINE (run once)
                ─────────────────────────────────────
Raw CSVs
  │
  ▼
[1] Preprocessing         Parse resumes/jobs → extract skills, title,
  │                       seniority, location, experience, domain
  ▼
[2] Indexing               Embed rich_text (768-dim) → FAISS index
                           Tokenize rich_text → BM25 index
                           Save to disk


                            ONLINE (every search)
                ─────────────────────────────────────
User Query
  │
  ▼
[3] Query Parsing          Extract skills, seniority, location, years, domain
  │
  ▼
[4] Hybrid Retrieval       BM25 top-100 + FAISS top-100 → RRF fusion → top-50
  │
  ▼
[5] Cross-Encoder          Rerank top-50 with transformer → top-20
  │
  ▼
[6] Structured Scoring     6 weighted signals → final score (0-1)
  │
  ▼
Top 20 results with score breakdowns and explanations
```

### Scoring Formula

Each result is scored as a weighted combination of 6 signals, all normalized to 0-1:

```
final_score = 0.40 x reranker (semantic relevance)
            + 0.22 x skill_overlap
            + 0.15 x title/seniority alignment
            + 0.10 x experience_fit
            + 0.08 x location_match
            + 0.05 x domain_match
```

Weights sum to 1.0, so the final score is always between 0 and 1. All weights are configurable via `config/default.yaml`.

### Role-Based Flow

When the CLI starts, it asks: **"Are you a recruiter or a job seeker?"**

| Role | Corpus | Weights |
|------|--------|---------|
| Recruiter | Candidates | Adjustable (prompted at startup) |
| Job Seeker | Jobs | Fixed defaults |

Same pipeline, different corpus and configuration — that's the direction-agnostic design.

## Setup

```bash
pip install -r requirements.txt
```

Place raw CSVs in the project root:
- `Candidates and Jobs.xlsx - candidate dump 1.csv`
- `Candidates and Jobs.xlsx - candidate dump 2.csv`
- `Candidates and Jobs.xlsx - Jobs.csv`

## Usage

### Step 1: Preprocess raw data

Parses raw CSVs into structured `SearchDocument` objects (skill extraction, title normalization, location resolution, experience calculation).

```bash
python scripts/preprocess.py --source all
```

Or individually:

```bash
python scripts/preprocess.py --source candidates
python scripts/preprocess.py --source jobs
```

Custom CSV paths:

```bash
python scripts/preprocess.py --source candidates --candidate-csvs path/to/file1.csv path/to/file2.csv
python scripts/preprocess.py --source jobs --jobs-csv path/to/jobs.csv
```

### Step 2: Build search indices

Generates sentence embeddings (all-mpnet-base-v2, 768-dim), builds FAISS vector index and BM25 index.

```bash
python scripts/build_index.py --corpus all
```

Or individually:

```bash
python scripts/build_index.py --corpus candidates
python scripts/build_index.py --corpus jobs
```

### Step 3: Search

```bash
# Interactive mode (recommended)
python scripts/search_cli.py

# Single query with role flag
python scripts/search_cli.py "senior backend engineer, Python and Go, Bangalore" --role recruiter

# Specify result count and pipeline mode
python scripts/search_cli.py "data scientist with ML experience" --top-k 10 --mode full
```

Output is automatically saved to `output/output.txt` (or use `--output path/to/file.txt`).

### Pipeline Modes (for ablation)

| Mode | Pipeline |
|------|----------|
| `bm25` | BM25 keyword search only |
| `dense` | FAISS semantic search only |
| `hybrid` | BM25 + Dense + RRF fusion |
| `hybrid_reranker` | Hybrid + Cross-Encoder reranking |
| `full` (default) | Hybrid + Cross-Encoder + Structured Scoring |

### Other Scripts

```bash
# Ablation study — compare all 5 pipeline variants on 20 eval queries
python scripts/run_evaluation.py --corpus candidates --ablation

# Debug trace — shows every intermediate result for a query
python scripts/debug_pipeline.py

# Export processed documents to CSV for manual inspection
python scripts/export_processed.py --source candidates
```

## Sample Output

Query: `"senior backend engineer, 4+ years, Python and Go, Bangalore"`

```
#1  [candidate_1136]  — Score: 0.9999
    Title: senior software engineer  |  Company: Fintech Startup
    Location: Bangalore, India  |  Seniority: senior  |  Years: 4
    Skills: python, go, javascript, fastapi, django, postgresql, redis

    Score Breakdown:
      Semantic relevance (reranker):  1.000  x 0.40  =  0.4000
      Skill overlap:                  1.000  x 0.22  =  0.2200
      Title/seniority alignment:      1.000  x 0.15  =  0.1500
      Experience fit:                 1.000  x 0.10  =  0.1000
      Location match:                 1.000  x 0.08  =  0.0800
      Domain match:                   1.000  x 0.05  =  0.0500

    Why this result:
      strong semantic match via reranker; all required skills found
      (go, python); seniority, location, experience match.
```

## Project Structure

```
search-relevance-system/
├── config/
│   └── default.yaml              # Scoring weights and model config
├── data/
│   ├── processed/                # Parsed SearchDocument pickles
│   ├── indices/                  # FAISS + BM25 indices per corpus
│   └── lookups/                  # Skill aliases, title normalization,
│                                 # location aliases, company domains,
│                                 # seniority rules (JSON)
├── scripts/
│   ├── preprocess.py             # Parse raw CSVs → SearchDocuments
│   ├── build_index.py            # Build FAISS + BM25 indices
│   ├── search_cli.py             # Interactive search CLI (main entry point)
│   ├── run_evaluation.py         # Evaluation and ablation runner
│   ├── debug_pipeline.py         # Full pipeline trace for debugging
│   └── export_processed.py       # Export processed docs to CSV
├── src/search_engine/
│   ├── types.py                  # Core data models
│   ├── config.py                 # YAML-driven configuration
│   ├── preprocessing/
│   │   ├── normalizers.py        # Skill, title, location normalization
│   │   ├── resume_parser.py      # Unstructured resume text → SearchDocument
│   │   ├── job_parser.py         # Job CSV row → SearchDocument
│   │   └── rich_text.py          # Render structured fields into embeddable text
│   ├── indexing/
│   │   ├── embedder.py           # SentenceTransformer wrapper
│   │   ├── vector_index.py       # FAISS IndexFlatIP wrapper
│   │   ├── bm25_index.py         # rank_bm25 wrapper
│   │   └── corpus.py             # SearchCorpus (indices + documents)
│   ├── retrieval/
│   │   ├── query_parser.py       # Natural language → ParsedQuery
│   │   ├── hybrid_retriever.py   # BM25 + Dense + RRF fusion
│   │   ├── reranker.py           # Cross-encoder reranker
│   │   ├── structured_scorer.py  # 6-signal scoring + explanation
│   │   └── pipeline.py           # Main search() entry point
│   └── evaluation/
│       ├── queries.py            # 20 eval queries (easy/medium/hard/edge)
│       └── ablation.py           # Ablation study across pipeline variants
├── output/                       # Search output files
├── requirements.txt
└── README.md
```

## Design Decisions

- **Direction-agnostic** — The same `search(query, corpus, config)` function handles both "find candidates for this role" and "find jobs for this candidate". Direction is determined by which corpus is loaded.
- **Hybrid retrieval** — BM25 catches exact keyword matches ("Python", "Bangalore"); dense embeddings catch semantic similarity ("backend engineer" ~ "server-side developer"). RRF fusion combines both without needing to normalize incompatible score distributions.
- **FAISS over managed vector DBs** — At ~17K documents, brute-force `IndexFlatIP` gives exact results in <5ms. No server, no network overhead. The `VectorIndex` wrapper allows swapping to Qdrant/Pinecone if scale demands it.
- **Cross-encoder reranking** — Bi-encoders are fast but shallow. The cross-encoder reads query and document together for deeper relevance understanding, applied only to the top-50 from retrieval.
- **Transparent scoring** — Every result shows exactly how its score was computed across 6 signals. Recruiters can adjust weights to prioritize what matters to them.
- **Lookup-driven normalization** — Skill aliases (~200 entries), title normalization (~50), location aliases (~65), and company-to-domain mappings (~90) are maintained as JSON files, not hardcoded. Easy to extend.
- **YAML configuration** — All weights, model names, and retrieval parameters are configurable. No magic numbers in code.

## Models Used

| Model | Role | Size |
|-------|------|------|
| `all-mpnet-base-v2` | Bi-encoder for document/query embeddings (768-dim) | ~420MB |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | Cross-encoder for precision reranking | ~130MB |

## Known Limitations

- **Negation queries** — "Python developer not in Bangalore" still surfaces Bangalore candidates because the location extractor and retrieval stage don't strip negated terms.
- **Vague/intent queries** — "Engineering manager who still codes" produces neutral structured scores since no explicit skills or seniority are extracted. Ranking relies heavily on the reranker.
- **Niche skills** — Skills not in the ~200-entry alias dictionary (e.g., WASM, WebGPU) are invisible to structured scoring; only the dense arm and BM25 can match them.
- **Single location** — The parser captures only one location per query; "Bangalore or Pune" matches only the first.

[Approach Document](https://docs.google.com/document/d/1ven66VxE5fVAzTheBGglqWa7R9d8lGwKQlb93yjor4s/edit?usp=sharing)
[Flow Chart](https://miro.com/online-whiteboard/board/uXjVGn0jpO8=/?boardAccessToken=XrTHKxEP5ppFFTbCyKrfpAX9apPh7ve0)
