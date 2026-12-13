"""Persistent Topic Identity & Cluster Evolution Tracking (separate from DenStream).

Maps ephemeral DenStream macro-clusters across successive offline clustering passes
to persistent topic identities using multi-signal similarity (centroid cosine similarity,
KeyBERT keyword overlap, post/micro-cluster composition overlap, temporal continuity),
and tracks full topic lineage (continuation, split, merge, new topic, dormant reactivation).
"""

from src.tracking.evolution import TopicTracker, TrackingPassResult
from src.tracking.matcher import (
    MatchScore,
    TrackerConfig,
    compute_composition_overlap,
    compute_cosine_similarity,
    compute_keyword_overlap,
    compute_match_score,
    compute_temporal_continuity,
)

__all__ = [
    "TopicTracker",
    "TrackingPassResult",
    "TrackerConfig",
    "MatchScore",
    "compute_cosine_similarity",
    "compute_keyword_overlap",
    "compute_composition_overlap",
    "compute_temporal_continuity",
    "compute_match_score",
]
