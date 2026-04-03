"""Configuration management for the search engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
LOOKUPS_DIR = DATA_DIR / "lookups"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDICES_DIR = DATA_DIR / "indices"


@dataclass
class ScoringWeights:
    reranker: float = 0.40
    skill_overlap: float = 0.22
    title_relevance: float = 0.15
    experience_fit: float = 0.10
    location_match: float = 0.08
    domain_match: float = 0.05
    missing_skill_penalty: float = 0.30
    negation_penalty: float = 0.20


@dataclass
class SearchConfig:
    embedding_model: str = "all-mpnet-base-v2"
    embedding_dim: int = 768
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    rerank_depth: int = 50
    final_top_k: int = 20
    bm25_top_n: int = 100
    dense_top_n: int = 100
    rrf_k: int = 60
    weights: ScoringWeights = field(default_factory=ScoringWeights)


def load_config(config_name: Optional[str] = None) -> SearchConfig:
    """Load search config from YAML, falling back to defaults."""
    config = SearchConfig()

    default_path = CONFIG_DIR / "default.yaml"
    if default_path.exists():
        with open(default_path) as f:
            data = yaml.safe_load(f) or {}
        config = _apply_yaml(config, data)

    if config_name:
        override_path = CONFIG_DIR / f"{config_name}.yaml"
        if override_path.exists():
            with open(override_path) as f:
                data = yaml.safe_load(f) or {}
            config = _apply_yaml(config, data)

    return config


def _apply_yaml(config: SearchConfig, data: dict) -> SearchConfig:
    """Apply YAML values onto a SearchConfig."""
    weights_data = data.pop("weights", None)
    for k, v in data.items():
        if hasattr(config, k):
            setattr(config, k, v)
    if weights_data:
        for k, v in weights_data.items():
            if hasattr(config.weights, k):
                setattr(config.weights, k, v)
    return config
