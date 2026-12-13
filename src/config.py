"""Configuration management loading YAML defaults + environment overrides.

Secrets (database passwords, LLM API keys) are NEVER stored in YAML files;
they are read exclusively from environment variables (or a local `.env` file).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import quote_plus

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


class ProjectConfig(BaseModel):
    name: str = "cse445-dynamic-topic-trends"
    seed: int = 42
    log_level: str = "INFO"
    data_path: str = "data/posts.csv"
    artifacts_dir: str = "artifacts"


class PreprocessingConfig(BaseModel):
    default_platform: str = "reddit"
    missing_timestamp_policy: Literal[
        "impute_median", "impute_prev", "impute_now", "drop"
    ] = "impute_median"
    min_text_length: int = 3
    max_text_length: int = 10000
    deduplicate_exact: bool = True
    deduplicate_normalized: bool = True
    lowercase_clean_text: bool = False
    preserve_hashtags: bool = True
    preserve_mentions: bool = True
    strip_urls: bool = True


class EmbeddingsConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 64
    normalize_embeddings: bool = True
    device: str = "auto"
    cache_path: str = "artifacts/posts_embeddings.npz"


class DenStreamConfig(BaseModel):
    epsilon: float = 0.74
    beta: float = 0.4
    mu: float = 5.0
    lambda_decay: float = 0.002
    time_unit: Literal["hours", "seconds", "days"] = "hours"
    init_buffer_size: int = 40
    pruning_interval: int = 50
    macro_cluster_interval: int = 100
    macro_eps_multiplier: float = 1.32
    macro_min_weight: float = 4.0
    distance_metric: str = "euclidean_l2_normalized"


class TrackingConfig(BaseModel):
    continuation_threshold: float = 0.70
    split_merge_threshold: float = 0.55
    dormant_reactivation_threshold: float = 0.65
    centroid_weight: float = 0.60
    keyword_weight: float = 0.15
    composition_weight: float = 0.15
    temporal_weight: float = 0.10
    max_temporal_gap_hours: float = 168.0
    min_new_topic_posts: int = 3


class KeyBERTConfig(BaseModel):
    ngram_min: int = 1
    ngram_max: int = 3
    top_n: int = 8
    use_mmr: bool = True
    diversity: float = 0.5
    representative_posts_count: int = 5


class LLMConfig(BaseModel):
    provider: str = "openai_compatible"
    model: str = "gpt-4o-mini"
    api_base: str = ""
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 256
    timeout_seconds: int = 30
    centroid_drift_threshold: float = 0.18
    keyword_turnover_threshold: float = 0.50
    min_posts_for_relabel: int = 5


class LabelingConfig(BaseModel):
    keybert: KeyBERTConfig = Field(default_factory=KeyBERTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)


class TrendsConfig(BaseModel):
    window_size_hours: float = 24.0
    short_rolling_windows: int = 3
    long_rolling_windows: int = 7
    growth_pseudocount: float = 1.0
    min_volume_emerging: int = 3
    min_volume_trending: int = 5
    min_consecutive_windows: int = 2
    emerging_max_age_windows: int = 4
    emerging_growth_threshold: float = 0.35
    trending_growth_threshold: float = 0.50
    trending_z_score_threshold: float = 1.5
    declining_growth_threshold: float = -0.30
    declining_z_score_threshold: float = -1.0
    dormant_inactivity_windows: int = 3
    cusum_threshold: float = 2.5
    cusum_drift: float = 0.5


class DatabaseConfig(BaseModel):
    url: Optional[str] = None
    host: str = "localhost"
    port: int = 5432
    name: str = "cse445_trends"
    user: str = "postgres"
    password: str = ""
    pool_min_size: int = 1
    pool_max_size: int = 10
    vector_index_type: Literal["hnsw", "ivfflat"] = "hnsw"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64

    @property
    def dsn(self) -> str:
        """Build a PostgreSQL connection DSN without logging credentials."""
        if self.url:
            return self.url
        user_enc = quote_plus(self.user)
        if self.password:
            pwd_enc = quote_plus(self.password)
            auth = f"{user_enc}:{pwd_enc}"
        else:
            auth = user_enc
        return f"postgresql://{auth}@{self.host}:{self.port}/{self.name}"


class APIConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    denstream: DenStreamConfig = Field(default_factory=DenStreamConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    trends: TrendsConfig = Field(default_factory=TrendsConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    api: APIConfig = Field(default_factory=APIConfig)


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides for secrets and runtime settings."""
    data = {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()}

    # Project overrides
    project = dict(data.get("project", {}))
    if os.getenv("LOG_LEVEL"):
        project["log_level"] = os.environ["LOG_LEVEL"]
    data["project"] = project

    # Database overrides (secrets loaded strictly from env)
    db = dict(data.get("database", {}))
    if os.getenv("DATABASE_URL"):
        db["url"] = os.environ["DATABASE_URL"]
    if os.getenv("DB_HOST"):
        db["host"] = os.environ["DB_HOST"]
    if os.getenv("DB_PORT"):
        db["port"] = int(os.environ["DB_PORT"])
    if os.getenv("DB_NAME"):
        db["name"] = os.environ["DB_NAME"]
    if os.getenv("DB_USER"):
        db["user"] = os.environ["DB_USER"]
    if os.getenv("DB_PASSWORD") is not None:
        db["password"] = os.environ["DB_PASSWORD"]
    data["database"] = db

    # LLM overrides
    labeling = dict(data.get("labeling", {}))
    llm = dict(labeling.get("llm", {}))
    if os.getenv("LLM_PROVIDER"):
        llm["provider"] = os.environ["LLM_PROVIDER"]
    if os.getenv("LLM_MODEL"):
        llm["model"] = os.environ["LLM_MODEL"]
    if os.getenv("LLM_API_BASE"):
        llm["api_base"] = os.environ["LLM_API_BASE"]
    elif llm.get("provider") == "ollama" and os.getenv("OLLAMA_API_BASE"):
        llm["api_base"] = os.environ["OLLAMA_API_BASE"]

    if os.getenv("LLM_API_KEY"):
        llm["api_key"] = os.environ["LLM_API_KEY"]
    elif llm.get("provider") == "gemini" and os.getenv("GEMINI_API_KEY"):
        llm["api_key"] = os.environ["GEMINI_API_KEY"]

    labeling["llm"] = llm
    data["labeling"] = labeling
    return data


def load_config(
    config_path: Optional[str | Path] = None,
    env_file: Optional[str | Path] = None,
) -> AppConfig:
    """Load application configuration from YAML file + environment variables."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    resolved_path = Path(
        config_path
        or os.getenv("APP_CONFIG_PATH")
        or DEFAULT_CONFIG_PATH
    )
    raw: dict[str, Any] = {}
    if resolved_path.exists():
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw = loaded

    merged = _apply_env_overrides(raw)
    return AppConfig.model_validate(merged)


def configure_logging(level: str = "INFO") -> None:
    """Configure structured root logging for pipeline modules."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


__all__ = [
    "AppConfig",
    "ProjectConfig",
    "PreprocessingConfig",
    "EmbeddingsConfig",
    "DenStreamConfig",
    "TrackingConfig",
    "KeyBERTConfig",
    "LLMConfig",
    "LabelingConfig",
    "TrendsConfig",
    "DatabaseConfig",
    "APIConfig",
    "DEFAULT_CONFIG_PATH",
    "load_config",
    "configure_logging",
]
