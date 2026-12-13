"""Multi-signal cluster-to-topic matching engine.

Combines four complementary similarity signals (never relying on cosine similarity alone
when additional evidence is available):
1. Representative embedding cosine similarity
2. KeyBERT keyword / topic-label token overlap
3. Cluster composition overlap (shared post IDs and/or shared p-micro-cluster IDs)
4. Temporal continuity (recency of prior topic activity)

For dormant topics, semantic reactivation scoring avoids penalizing expected time gaps
and zero shared recent post IDs while enforcing ``dormant_reactivation_threshold``.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Sequence, Union

import numpy as np

from src.config import TrackingConfig as AppTrackingConfig
from src.schemas import MacroCluster, PersistentTopic, TopicStatus

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class TrackerConfig:
    """Configurable thresholds and signal weights for persistent topic tracking.

    Aligns directly with ``src.config.TrackingConfig``.
    """

    continuation_threshold: float = 0.72
    split_merge_threshold: float = 0.58
    dormant_reactivation_threshold: float = 0.68
    centroid_weight: float = 0.60
    keyword_weight: float = 0.15
    composition_weight: float = 0.15
    temporal_weight: float = 0.10
    max_temporal_gap_hours: float = 168.0
    dormant_inactivity_hours: float = 72.0
    min_new_topic_posts: int = 3
    min_cosine_floor: float = 0.35
    centroid_update_alpha: float = 0.35

    def __post_init__(self) -> None:
        if not (0.0 <= self.split_merge_threshold <= 1.0):
            raise ValueError(f"split_merge_threshold must be in [0, 1], got {self.split_merge_threshold}")
        if not (0.0 <= self.continuation_threshold <= 1.0):
            raise ValueError(f"continuation_threshold must be in [0, 1], got {self.continuation_threshold}")
        if not (0.0 <= self.dormant_reactivation_threshold <= 1.0):
            raise ValueError(
                f"dormant_reactivation_threshold must be in [0, 1], got {self.dormant_reactivation_threshold}"
            )
        weight_sum = (
            self.centroid_weight
            + self.keyword_weight
            + self.composition_weight
            + self.temporal_weight
        )
        if weight_sum <= 0.0:
            raise ValueError("Sum of signal weights must be positive")
        if self.max_temporal_gap_hours <= 0.0:
            raise ValueError("max_temporal_gap_hours must be > 0")
        if self.dormant_inactivity_hours < 0.0:
            raise ValueError("dormant_inactivity_hours must be >= 0")
        if self.min_new_topic_posts < 1:
            raise ValueError("min_new_topic_posts must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrackerConfig":
        return cls(**data)

    @classmethod
    def from_app_config(cls, cfg: AppTrackingConfig) -> "TrackerConfig":
        """Build ``TrackerConfig`` from canonical ``src.config.TrackingConfig``."""
        return cls(
            continuation_threshold=float(cfg.continuation_threshold),
            split_merge_threshold=float(cfg.split_merge_threshold),
            dormant_reactivation_threshold=float(cfg.dormant_reactivation_threshold),
            centroid_weight=float(cfg.centroid_weight),
            keyword_weight=float(cfg.keyword_weight),
            composition_weight=float(cfg.composition_weight),
            temporal_weight=float(cfg.temporal_weight),
            max_temporal_gap_hours=float(cfg.max_temporal_gap_hours),
            min_new_topic_posts=int(cfg.min_new_topic_posts),
        )


@dataclass
class MatchScore:
    """Multi-signal similarity breakdown between one prior topic and one macro-cluster."""

    previous_topic_id: str
    macro_cluster_id: str
    cosine_similarity: float
    keyword_overlap: Optional[float]
    composition_overlap: float
    temporal_continuity: float
    composite_score: float
    reactivation_score: float
    is_prior_dormant: bool
    gap_hours: float

    @property
    def effective_score(self) -> float:
        """Score used for decision-making (reactivation score for dormant topics)."""
        return self.reactivation_score if self.is_prior_dormant else self.composite_score


def compute_cosine_similarity(
    vec_a: Union[np.ndarray, Sequence[float]],
    vec_b: Union[np.ndarray, Sequence[float]],
) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two vectors."""
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Incompatible vector shapes for cosine similarity: {a.shape} vs {b.shape}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    sim = float(np.dot(a, b)) / (na * nb)
    return max(-1.0, min(1.0, sim))


def _normalize_keyword_terms(
    keywords: Sequence[str], label_text: str = ""
) -> tuple[set[str], set[str]]:
    """Return ``(exact_phrases, word_tokens)`` sets for keyword/label comparison."""
    phrases: set[str] = set()
    tokens: set[str] = set()
    for kw in keywords:
        cleaned = kw.strip().lower()
        if cleaned:
            phrases.add(cleaned)
            tokens.update(_TOKEN_RE.findall(cleaned))
    if label_text:
        tokens.update(_TOKEN_RE.findall(label_text.lower()))
    return phrases, tokens


def compute_keyword_overlap(
    keywords_a: Sequence[str],
    keywords_b: Sequence[str],
    label_a: str = "",
    label_b: str = "",
) -> Optional[float]:
    """Compute keyword + label overlap in ``[0.0, 1.0]``, or ``None`` if unavailable.

    Combines exact keyphrase Jaccard (60%) and token-level Jaccard (40%) so partial
    n-gram matches (e.g. ``"nasa artemis"`` vs ``"artemis moon mission"``) still register.
    Returns ``None`` when either side has no keywords or label text.
    """
    phrases_a, tokens_a = _normalize_keyword_terms(keywords_a, label_a)
    phrases_b, tokens_b = _normalize_keyword_terms(keywords_b, label_b)
    if not tokens_a or not tokens_b:
        return None

    token_union = tokens_a | tokens_b
    token_jacc = len(tokens_a & tokens_b) / len(token_union) if token_union else 0.0

    if phrases_a and phrases_b:
        phrase_union = phrases_a | phrases_b
        phrase_jacc = len(phrases_a & phrases_b) / len(phrase_union) if phrase_union else 0.0
        return 0.6 * phrase_jacc + 0.4 * token_jacc

    return token_jacc


def _set_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Blend Jaccard and overlap coefficient (0.5 each) for split/merge sensitivity."""
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0
    jaccard = inter / len(set_a | set_b)
    overlap_coeff = inter / min(len(set_a), len(set_b))
    return 0.5 * jaccard + 0.5 * overlap_coeff


def compute_composition_overlap(
    post_ids_a: Sequence[str],
    post_ids_b: Sequence[str],
    mc_ids_a: Sequence[str] = (),
    mc_ids_b: Sequence[str] = (),
) -> float:
    """Compute cluster composition overlap from shared post IDs and p-micro-cluster IDs."""
    post_sim = _set_similarity(set(post_ids_a), set(post_ids_b))
    mc_sim = _set_similarity(set(mc_ids_a), set(mc_ids_b))
    return max(post_sim, mc_sim)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_temporal_continuity(
    prior_last_seen: datetime,
    current_time: datetime,
    max_temporal_gap_hours: float = 168.0,
) -> tuple[float, float]:
    """Return ``(continuity_score in [0, 1], gap_hours >= 0)``."""
    t_prev = _ensure_utc(prior_last_seen)
    t_curr = _ensure_utc(current_time)
    gap_hours = max(0.0, (t_curr - t_prev).total_seconds() / 3600.0)
    if max_temporal_gap_hours <= 0.0:
        return (1.0 if gap_hours == 0.0 else 0.0, gap_hours)
    # Smooth exponential decay reaching ~0.368 at max_temporal_gap_hours, bounded [0, 1]
    score = math.exp(-gap_hours / max_temporal_gap_hours)
    return (score, gap_hours)


def compute_match_score(
    prior_topic: PersistentTopic,
    macro_cluster: MacroCluster,
    config: TrackerConfig,
    *,
    current_time: Optional[datetime] = None,
) -> MatchScore:
    """Compute full multi-signal ``MatchScore`` between a prior topic and a macro-cluster.

    Signal weights are dynamically renormalized whenever optional KeyBERT keywords are
    not yet available, so thresholds remain consistent across both unlabeled and labeled passes.
    """
    t_now = _ensure_utc(current_time or macro_cluster.created_at)
    raw_cos = compute_cosine_similarity(
        prior_topic.representative_embedding, macro_cluster.centroid
    )
    cos_pos = max(0.0, raw_cos)

    kw_overlap = compute_keyword_overlap(
        prior_topic.keywords,
        macro_cluster.keywords,
        label_a=prior_topic.topic_name,
        label_b=str(macro_cluster.metadata.get("topic_name", "")),
    )

    comp_overlap = compute_composition_overlap(
        prior_topic.post_ids,
        macro_cluster.post_ids,
        mc_ids_a=prior_topic.micro_cluster_ids,
        mc_ids_b=macro_cluster.micro_cluster_ids,
    )

    temp_cont, gap_hours = compute_temporal_continuity(
        prior_topic.last_seen,
        t_now,
        max_temporal_gap_hours=config.max_temporal_gap_hours,
    )

    is_dormant = (
        prior_topic.current_status == TopicStatus.DORMANT
        or gap_hours >= config.dormant_inactivity_hours
    )

    # Composite score for active topics (dynamically renormalize if keywords unavailable)
    active_terms: list[tuple[float, float]] = [
        (config.centroid_weight, cos_pos),
        (config.composition_weight, comp_overlap),
        (config.temporal_weight, temp_cont),
    ]
    if kw_overlap is not None:
        active_terms.append((config.keyword_weight, kw_overlap))

    total_w = sum(w for w, _ in active_terms)
    composite = sum(w * v for w, v in active_terms) / total_w if total_w > 0.0 else 0.0

    # Semantic reactivation score for dormant topics:
    # Do not penalize dormant topics for expected time gap or non-overlapping recent post_ids,
    # while still incorporating keyword overlap (and any shared posts if present).
    react_terms: list[tuple[float, float]] = [(config.centroid_weight, cos_pos)]
    if kw_overlap is not None:
        react_terms.append((config.keyword_weight, kw_overlap))
    if comp_overlap > 0.0:
        react_terms.append((config.composition_weight, comp_overlap))
    react_w = sum(w for w, _ in react_terms)
    reactivation = sum(w * v for w, v in react_terms) / react_w if react_w > 0.0 else 0.0

    return MatchScore(
        previous_topic_id=prior_topic.topic_id,
        macro_cluster_id=macro_cluster.macro_cluster_id,
        cosine_similarity=raw_cos,
        keyword_overlap=kw_overlap,
        composition_overlap=comp_overlap,
        temporal_continuity=temp_cont,
        composite_score=composite,
        reactivation_score=reactivation,
        is_prior_dormant=is_dormant,
        gap_hours=gap_hours,
    )
