"""Canonical inter-module data contracts (Pydantic v2 models).

All pipeline stages exchange instances of these schemas so ingestion,
preprocessing, SBERT embeddings, DenStream clustering, persistent topic
tracking, KeyBERT/LLM labeling, emerging trend detection, PostgreSQL
persistence, and the API/dashboard remain decoupled and type-safe.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TopicStatus(StrEnum):
    """Five-state lifecycle classification for persistent topics."""

    EMERGING = "emerging"
    TRENDING = "trending"
    STABLE = "stable"
    DECLINING = "declining"
    DORMANT = "dormant"


class MicroClusterType(StrEnum):
    """DenStream micro-cluster category."""

    POTENTIAL = "potential"
    OUTLIER = "outlier"


class EvolutionRelationship(StrEnum):
    """Lineage edge type between previous and current persistent topics."""

    CONTINUATION = "continuation"
    SPLIT = "split"
    MERGE = "merge"


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize naive datetimes to UTC and convert aware datetimes to UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _to_float_list(value: Any) -> list[float]:
    """Convert sequences or NumPy arrays into a plain Python list[float]."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(x) for x in value]


class _BaseSchema(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
        use_enum_values=False,
    )


class PostRecord(_BaseSchema):
    """Raw social media post produced by an ingestion adapter."""

    source_id: str
    platform: str = "reddit"
    raw_text: str
    timestamp: Optional[datetime] = None
    raw_timestamp: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", mode="after")
    @classmethod
    def _normalize_ts(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _ensure_utc(v)


class PreprocessedPost(_BaseSchema):
    """Cleaned, deduplicated post with globally unique post_id and UTC timestamp."""

    post_id: str
    source_id: str
    platform: str
    raw_text: str
    clean_text: str
    timestamp: datetime
    timestamp_imputed: bool = False
    content_hash: str = ""
    hashtags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class EmbeddedPost(_BaseSchema):
    """Post paired 1-to-1 with its 384-dimensional SBERT semantic embedding."""

    post_id: str
    timestamp: datetime
    embedding: list[float]
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    platform: str = "reddit"
    persistent_topic_id: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("embedding", mode="before")
    @classmethod
    def _coerce_embedding(cls, v: Any) -> list[float]:
        return _to_float_list(v)

    @field_validator("timestamp", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class MicroClusterState(_BaseSchema):
    """Serializable DenStream micro-cluster state for exact PostgreSQL recovery.

    Stores linear sum `cf1` (384-dim), scalar squared-norm sum `cf2` (plus
    optional element-wise `cf2_vec`), decayed `weight`, `center`, `radius`,
    lifecycle timestamps, and associated post IDs.
    """

    micro_cluster_id: str
    micro_cluster_type: MicroClusterType
    cf1: list[float]
    cf2: float
    cf2_vec: Optional[list[float]] = None
    weight: float
    center: list[float] = Field(default_factory=list)
    radius: float = 0.0
    creation_time: datetime
    last_updated: datetime
    associated_topic_id: Optional[str] = None
    post_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("cf1", "center", mode="before")
    @classmethod
    def _coerce_vec(cls, v: Any) -> list[float]:
        return _to_float_list(v)

    @field_validator("cf2_vec", mode="before")
    @classmethod
    def _coerce_opt_vec(cls, v: Any) -> Optional[list[float]]:
        if v is None:
            return None
        return _to_float_list(v)

    @field_validator("creation_time", "last_updated", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class MacroCluster(_BaseSchema):
    """Ephemeral cluster produced by a single DenStream offline macro-clustering pass."""

    macro_cluster_id: str
    micro_cluster_ids: list[str] = Field(default_factory=list)
    post_ids: list[str] = Field(default_factory=list)
    centroid: list[float]
    total_weight: float = 0.0
    post_count: int = 0
    created_at: datetime
    keywords: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("centroid", mode="before")
    @classmethod
    def _coerce_centroid(cls, v: Any) -> list[float]:
        return _to_float_list(v)

    @field_validator("created_at", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class TopicLabelResult(_BaseSchema):
    """Structured output of KeyBERT keyword extraction + LLM topic labeling."""

    topic_id: str
    topic_name: str
    description: str
    main_subject: str
    subtopics: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    representative_post_ids: list[str] = Field(default_factory=list)
    provider: str = "fallback"
    model_name: str = ""
    generated_at: datetime
    trigger_reason: str = "new_topic"
    cached: bool = False

    @field_validator("generated_at", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class PersistentTopic(_BaseSchema):
    """Persistent topic identity tracked across macro-clustering passes."""

    topic_id: str
    topic_name: str = ""
    description: str = ""
    main_subject: str = ""
    subtopics: list[str] = Field(default_factory=list)
    representative_embedding: list[float]
    keywords: list[str] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime
    current_status: TopicStatus = TopicStatus.EMERGING
    post_count: int = 0
    post_ids: list[str] = Field(default_factory=list)
    micro_cluster_ids: list[str] = Field(default_factory=list)
    platform_distribution: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("representative_embedding", mode="before")
    @classmethod
    def _coerce_rep_embedding(cls, v: Any) -> list[float]:
        return _to_float_list(v)

    @field_validator("first_seen", "last_seen", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class TopicEvolutionEvent(_BaseSchema):
    """Recorded lineage transition (continuation, split, merge) between persistent topics."""

    event_id: Optional[int] = None
    previous_topic_id: str
    current_topic_id: str
    relationship_type: EvolutionRelationship
    similarity_score: float
    cosine_similarity: Optional[float] = None
    keyword_overlap: Optional[float] = None
    composition_overlap: Optional[float] = None
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class TopicActivityWindow(_BaseSchema):
    """Per-topic temporal activity and indicator metrics for one time window."""

    topic_id: str
    time_window: datetime
    window_size_hours: float = 24.0
    post_count: int = 0
    cumulative_post_count: int = 0
    arrival_rate: float = 0.0
    volume_delta: float = 0.0
    growth_rate: float = 0.0
    rolling_average: float = 0.0
    long_rolling_average: float = 0.0
    z_score: float = 0.0
    change_point_score: float = 0.0
    change_point_detected: bool = False
    trend_status: TopicStatus = TopicStatus.STABLE
    platform_distribution: dict[str, int] = Field(default_factory=dict)

    @field_validator("time_window", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


class TrendClassification(_BaseSchema):
    """Independent temporal trend classification result for a persistent topic."""

    topic_id: str
    status: TopicStatus
    previous_status: Optional[TopicStatus] = None
    evaluated_at: datetime
    window_size_hours: float = 24.0
    post_count_window: int = 0
    total_post_count: int = 0
    rolling_average: float = 0.0
    baseline_average: float = 0.0
    growth_rate: float = 0.0
    z_score: float = 0.0
    change_point_detected: bool = False
    change_point_score: float = 0.0
    consecutive_active_windows: int = 0
    is_newly_discovered: bool = False
    is_reactivated: bool = False
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("evaluated_at", mode="after")
    @classmethod
    def _normalize_ts(cls, v: datetime) -> datetime:
        result = _ensure_utc(v)
        assert result is not None
        return result


__all__ = [
    "TopicStatus",
    "MicroClusterType",
    "EvolutionRelationship",
    "PostRecord",
    "PreprocessedPost",
    "EmbeddedPost",
    "MicroClusterState",
    "MacroCluster",
    "TopicLabelResult",
    "PersistentTopic",
    "TopicEvolutionEvent",
    "TopicActivityWindow",
    "TrendClassification",
]
