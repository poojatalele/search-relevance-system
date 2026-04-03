"""Build FAISS + BM25 indices from preprocessed documents."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from search_engine.config import PROCESSED_DIR, load_config
from search_engine.indexing.corpus import SearchCorpus
from search_engine.indexing.embedder import Embedder


def main():
    parser = argparse.ArgumentParser(description="Build search indices")
    parser.add_argument(
        "--corpus",
        choices=["candidates", "jobs", "all"],
        default="all",
        help="Which corpus to build",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override embedding model name",
    )
    args = parser.parse_args()

    config = load_config()
    model_name = args.model or config.embedding_model
    embedder = Embedder(model_name)

    corpora = []
    if args.corpus in ("candidates", "all"):
        corpora.append("candidates")
    if args.corpus in ("jobs", "all"):
        corpora.append("jobs")

    for corpus_name in corpora:
        pkl_path = PROCESSED_DIR / f"{corpus_name}.pkl"
        if not pkl_path.exists():
            print(f"\nERROR: {pkl_path} not found. Run preprocess.py first.")
            continue

        print(f"\n=== Building {corpus_name} index ===")
        with open(pkl_path, "rb") as f:
            documents = pickle.load(f)

        corpus = SearchCorpus.build(documents, embedder)
        corpus.save(corpus_name)

    print("\nDone!")


if __name__ == "__main__":
    main()
