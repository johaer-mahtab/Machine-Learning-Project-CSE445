"""Persistent topic identity tracking & cluster evolution lineage engine.

Strictly separate from DenStream. Receives ephemeral ``MacroCluster`` objects from
each offline macro-clustering pass and resolves them into persistent topic identities,
detecting:
- **Continuation**: 1 prior active topic -> 1 new macro-cluster (inherits ``topic_id``).
- **Dormant Reactivation**: 1 prior dormant topic -> 1 new macro-cluster (restores
  ``topic_id`` with ``is_reactivated=True`` and ``is_newly_discovered=False``,
  preserving full prior history).
- **Split**: 1 prior topic -> multiple new macro-clusters (preserves prior topic record
  intact; creates distinct child ``topic_id``s with ``SPLIT`` evolution edges).
- **Merge**: multiple prior topics -> 1 new macro-cluster (preserves all prior topic
  records intact; creates merged ``topic_id`` with ``MERGE`` evolution edges).
- **New Topic**: unmatched valid macro-cluster (``post_count >= min_new_topic_posts``)
  receives a brand-new ``topic_id`` with ``is_newly_discovered=True``.

Matching & Tie-Breaking Policy
------------------------------
1. Compute multi-signal ``MatchScore`` for every ``(prior_topic, new_cluster)`` pair.
2. Reject any pair with ``cosine_similarity < min_cosine_floor``.
3. Keep eligible edges:
   - Active prior topic: ``composite_score >= split_merge_threshold``
   - Dormant prior topic: ``reactivation_score >= dormant_reactivation_threshold``
4. Assign primary directions:
   - Each new cluster ``c`` picks its highest-scoring eligible prior topic ``best_prior[c]``
     (tie-breaking deterministically by cosine similarity, composition overlap, topic_id).
   - Each prior topic ``p`` picks its highest-scoring eligible new cluster ``best_cluster[p]``.
5. Classify connected relationships cleanly:
   - **Split**: Prior topic ``p`` is ``best_prior`` for >= 2 new clusters (each >= ``split_merge_threshold``).
   - **Merge**: New cluster ``c`` is ``best_cluster`` for >= 2 prior topics (each >= ``split_merge_threshold``)
     and those prior topics are not splitting elsewhere.
   - **1-to-1 Continuation / Dormant Reactivation**: Mutual best match ``(p, c)`` where:
     - Dormant ``p``: ``reactivation_score >= dormant_reactivation_threshold``
     - Active ``p``: ``composite_score >= continuation_threshold``
   - **Unmatched clusters**: Become new persistent topics if ``post_count >= min_new_topic_posts``.
   - **Unmatched prior topics**: Remain in registry untouched; transition to ``DORMANT``
     once inactivity exceeds ``dormant_inactivity_hours``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence, Union

import numpy as np

from src.clustering.macro_cluster import EphemeralMacroCluster
from src.clustering.micro_cluster import normalize_vector
from src.config import TrackingConfig as AppTrackingConfig
from src.schemas import (
    EvolutionRelationship,
    MacroCluster,
    PersistentTopic,
    TopicEvolutionEvent,
    TopicStatus,
)
from src.tracking.matcher import MatchScore, TrackerConfig, compute_match_score

logger = logging.getLogger(__name__)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _merge_ordered_unique(existing: list[str], incoming: Sequence[str]) -> list[str]:
    seen = set(existing)
    merged = list(existing)
    for item in incoming:
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _score_sort_key(score: MatchScore) -> tuple[float, float, float, str]:
    """Deterministic tie-breaking key: effective score -> cosine -> composition -> id."""
    return (
        round(score.effective_score, 12),
        round(score.cosine_similarity, 12),
        round(score.composition_overlap, 12),
        score.previous_topic_id,
    )


@dataclass
class TrackingPassResult:
    """Structured outcome of matching one offline macro-clustering pass."""

    pass_time: datetime
    macro_to_topic: dict[str, str] = field(default_factory=dict)
    continued_topic_ids: list[str] = field(default_factory=list)
    reactivated_topic_ids: list[str] = field(default_factory=list)
    new_topic_ids: list[str] = field(default_factory=list)
    split_events: list[TopicEvolutionEvent] = field(default_factory=list)
    merge_events: list[TopicEvolutionEvent] = field(default_factory=list)
    continuation_events: list[TopicEvolutionEvent] = field(default_factory=list)
    all_events: list[TopicEvolutionEvent] = field(default_factory=list)
    rejected_macro_cluster_ids: list[str] = field(default_factory=list)
    marked_dormant_topic_ids: list[str] = field(default_factory=list)


class TopicTracker:
    """Persistent topic identity registry and evolution tracker."""

    def __init__(
        self,
        config: Optional[Union[TrackerConfig, AppTrackingConfig]] = None,
        *,
        time_unit_seconds: float = 3600.0,
        **kwargs: Any,
    ) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either a config object or keyword arguments, not both")
        if isinstance(config, AppTrackingConfig):
            self.config = TrackerConfig.from_app_config(config)
        elif config is not None:
            self.config = config
        else:
            self.config = TrackerConfig(**kwargs)

        self.time_unit_seconds: float = float(time_unit_seconds)
        self.topics: dict[str, PersistentTopic] = {}
        self.evolution_history: list[TopicEvolutionEvent] = []
        self._next_topic_seq: int = 1
        self._next_event_id: int = 1
        self._pass_count: int = 0

    def _new_topic_id(self) -> str:
        tid = f"topic_{self._next_topic_seq:04d}"
        self._next_topic_seq += 1
        return tid

    def _record_event(
        self,
        previous_topic_id: str,
        current_topic_id: str,
        relationship: EvolutionRelationship,
        score: MatchScore,
        timestamp: datetime,
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> TopicEvolutionEvent:
        meta = {
            "macro_cluster_id": score.macro_cluster_id,
            "temporal_continuity": score.temporal_continuity,
            "gap_hours": score.gap_hours,
            "pass_index": self._pass_count,
        }
        if extra_metadata:
            meta.update(extra_metadata)

        event = TopicEvolutionEvent(
            event_id=self._next_event_id,
            previous_topic_id=previous_topic_id,
            current_topic_id=current_topic_id,
            relationship_type=relationship,
            similarity_score=float(score.effective_score),
            cosine_similarity=float(score.cosine_similarity),
            keyword_overlap=score.keyword_overlap,
            composition_overlap=float(score.composition_overlap),
            timestamp=timestamp,
            metadata=meta,
        )
        self._next_event_id += 1
        self.evolution_history.append(event)
        return event

    def _coerce_macro_clusters(
        self, clusters: Sequence[Union[MacroCluster, EphemeralMacroCluster]]
    ) -> list[MacroCluster]:
        result: list[MacroCluster] = []
        for c in clusters:
            if isinstance(c, MacroCluster):
                result.append(c)
            elif isinstance(c, EphemeralMacroCluster):
                result.append(c.to_schema(time_unit_seconds=self.time_unit_seconds))
            else:
                raise TypeError(f"Expected MacroCluster or EphemeralMacroCluster, got {type(c).__name__}")
        return result

    def _create_topic_from_macro(
        self,
        macro: MacroCluster,
        pass_time: datetime,
        *,
        is_newly_discovered: bool,
        parent_topic_ids: Optional[list[str]] = None,
        origin_event: Optional[str] = None,
    ) -> PersistentTopic:
        tid = self._new_topic_id()
        rep_vec = normalize_vector(macro.centroid).tolist()
        meta = dict(macro.metadata or {})
        meta["is_newly_discovered"] = is_newly_discovered
        meta["is_reactivated"] = False
        meta["last_macro_cluster_id"] = macro.macro_cluster_id
        if parent_topic_ids:
            meta["parent_topic_ids"] = list(parent_topic_ids)
        if origin_event:
            meta["origin_event"] = origin_event

        post_ids = list(dict.fromkeys(macro.post_ids))
        topic = PersistentTopic(
            topic_id=tid,
            topic_name=str(meta.get("topic_name", "")),
            description=str(meta.get("description", "")),
            main_subject=str(meta.get("main_subject", "")),
            subtopics=list(meta.get("subtopics", [])),
            representative_embedding=rep_vec,
            keywords=list(macro.keywords),
            first_seen=pass_time,
            last_seen=pass_time,
            current_status=TopicStatus.EMERGING if is_newly_discovered else TopicStatus.STABLE,
            post_count=len(post_ids) if post_ids else int(macro.post_count),
            post_ids=post_ids,
            micro_cluster_ids=list(macro.micro_cluster_ids),
            platform_distribution=dict(meta.get("platform_distribution", {})),
            metadata=meta,
        )
        self.topics[tid] = topic
        return topic

    def _update_existing_topic(
        self,
        topic: PersistentTopic,
        macro: MacroCluster,
        pass_time: datetime,
        *,
        reactivated: bool,
    ) -> None:
        """Update an existing topic in place while preserving its full history."""
        old_vec = normalize_vector(topic.representative_embedding)
        new_vec = normalize_vector(macro.centroid)
        alpha = float(self.config.centroid_update_alpha)
        blended = normalize_vector((1.0 - alpha) * old_vec + alpha * new_vec)

        merged_posts = _merge_ordered_unique(topic.post_ids, macro.post_ids)
        topic.representative_embedding = blended.tolist()
        topic.last_seen = max(topic.last_seen, pass_time)
        topic.post_ids = merged_posts
        topic.post_count = max(len(merged_posts), topic.post_count + macro.post_count if not macro.post_ids else len(merged_posts))
        topic.micro_cluster_ids = list(macro.micro_cluster_ids)

        if macro.keywords:
            topic.keywords = list(macro.keywords)

        # Preserve historical first_seen; update lifecycle flags explicitly
        topic.metadata["last_macro_cluster_id"] = macro.macro_cluster_id
        topic.metadata["is_newly_discovered"] = False
        if reactivated:
            topic.metadata["is_reactivated"] = True
            topic.metadata["reactivated_at"] = pass_time.isoformat()
            topic.metadata["reactivation_count"] = int(topic.metadata.get("reactivation_count", 0)) + 1
            # Move out of DORMANT (trend classifier will refine exact state to TRENDING/STABLE)
            if topic.current_status == TopicStatus.DORMANT:
                topic.current_status = TopicStatus.TRENDING
        else:
            topic.metadata.setdefault("is_reactivated", False)

    def update(
        self,
        macro_clusters: Sequence[Union[MacroCluster, EphemeralMacroCluster]],
        current_time: Optional[datetime] = None,
    ) -> TrackingPassResult:
        """Match a new pass of ephemeral macro-clusters against persistent topics.

        Detects continuations, dormant reactivations, splits, merges, and new topics
        while preserving complete historical records and lineage.
        """
        self._pass_count += 1
        macros = self._coerce_macro_clusters(macro_clusters)

        if current_time is not None:
            pass_time = _ensure_utc(current_time)
        elif macros:
            pass_time = max(_ensure_utc(m.created_at) for m in macros)
        else:
            pass_time = datetime.now(timezone.utc)

        result = TrackingPassResult(pass_time=pass_time)

        # Eligible prior topics are those not already superseded by a prior split/merge archive
        prior_topics = [
            t for t in self.topics.values() if not t.metadata.get("archived_lineage", False)
        ]

        # Fast path: no prior topics yet -> create valid new topics
        if not prior_topics:
            for macro in macros:
                effective_count = max(macro.post_count, len(macro.post_ids))
                if effective_count < self.config.min_new_topic_posts:
                    result.rejected_macro_cluster_ids.append(macro.macro_cluster_id)
                    continue
                topic = self._create_topic_from_macro(
                    macro, pass_time, is_newly_discovered=True
                )
                result.macro_to_topic[macro.macro_cluster_id] = topic.topic_id
                result.new_topic_ids.append(topic.topic_id)
            return result

        # Step 1: Compute pairwise multi-signal scores
        macro_by_id = {m.macro_cluster_id: m for m in macros}
        prior_by_id = {t.topic_id: t for t in prior_topics}

        scores_by_pair: dict[tuple[str, str], MatchScore] = {}
        eligible_for_macro: dict[str, list[MatchScore]] = {m.macro_cluster_id: [] for m in macros}
        eligible_for_prior: dict[str, list[MatchScore]] = {t.topic_id: [] for t in prior_topics}

        for topic in prior_topics:
            for macro in macros:
                ms = compute_match_score(topic, macro, self.config, current_time=pass_time)
                scores_by_pair[(topic.topic_id, macro.macro_cluster_id)] = ms
                if ms.cosine_similarity < self.config.min_cosine_floor:
                    continue
                threshold = (
                    self.config.dormant_reactivation_threshold
                    if ms.is_prior_dormant
                    else self.config.split_merge_threshold
                )
                if ms.effective_score >= threshold:
                    eligible_for_macro[macro.macro_cluster_id].append(ms)
                    eligible_for_prior[topic.topic_id].append(ms)

        # Step 2: Determine primary directed preferences (deterministic tie-breaking)
        best_prior_for_macro: dict[str, MatchScore] = {}
        for mid, candidates in eligible_for_macro.items():
            if candidates:
                best_prior_for_macro[mid] = max(candidates, key=_score_sort_key)

        best_macro_for_prior: dict[str, MatchScore] = {}
        for tid, candidates in eligible_for_prior.items():
            if candidates:
                best_macro_for_prior[tid] = max(candidates, key=_score_sort_key)

        # Groupings from primary directions:
        # prior_claims[tid] = list of macro_ids whose #1 prior match is tid
        prior_claims: dict[str, list[str]] = {}
        for mid, ms in best_prior_for_macro.items():
            prior_claims.setdefault(ms.previous_topic_id, []).append(mid)

        # macro_claims[mid] = list of prior topic_ids whose #1 macro match is mid
        macro_claims: dict[str, list[str]] = {}
        for tid, ms in best_macro_for_prior.items():
            macro_claims.setdefault(ms.macro_cluster_id, []).append(tid)

        resolved_macros: set[str] = set()
        resolved_priors: set[str] = set()

        # Step 3a: Detect SPLITS (1 prior topic -> >= 2 new macro-clusters)
        for tid, claimed_mids in sorted(prior_claims.items()):
            if len(claimed_mids) < 2:
                continue
            prior_topic = prior_by_id[tid]
            # Preserve prior topic history intact (mark archived so it doesn't double-match later)
            prior_topic.metadata["archived_lineage"] = True
            prior_topic.metadata["split_at"] = pass_time.isoformat()

            child_ids: list[str] = []
            for mid in sorted(claimed_mids):
                macro = macro_by_id[mid]
                ms = scores_by_pair[(tid, mid)]
                child = self._create_topic_from_macro(
                    macro,
                    pass_time,
                    is_newly_discovered=False,
                    parent_topic_ids=[tid],
                    origin_event="split",
                )
                child_ids.append(child.topic_id)
                result.macro_to_topic[mid] = child.topic_id
                ev = self._record_event(
                    previous_topic_id=tid,
                    current_topic_id=child.topic_id,
                    relationship=EvolutionRelationship.SPLIT,
                    score=ms,
                    timestamp=pass_time,
                    extra_metadata={"split_sibling_count": len(claimed_mids)},
                )
                result.split_events.append(ev)
                result.all_events.append(ev)
                resolved_macros.add(mid)

            prior_topic.metadata["split_children"] = child_ids
            resolved_priors.add(tid)

        # Step 3b: Detect MERGES (>= 2 unresolved prior topics -> 1 unresolved new macro-cluster)
        for mid, claimed_tids in sorted(macro_claims.items()):
            if mid in resolved_macros:
                continue
            active_parents = [tid for tid in sorted(claimed_tids) if tid not in resolved_priors]
            if len(active_parents) < 2:
                continue

            macro = macro_by_id[mid]
            merged_topic = self._create_topic_from_macro(
                macro,
                pass_time,
                is_newly_discovered=False,
                parent_topic_ids=active_parents,
                origin_event="merge",
            )
            # Preserve earliest historical appearance in metadata while keeping parent records untouched
            earliest_first_seen = min(prior_by_id[tid].first_seen for tid in active_parents)
            merged_topic.metadata["earliest_parent_first_seen"] = earliest_first_seen.isoformat()
            merged_topic.metadata["merged_from"] = list(active_parents)

            result.macro_to_topic[mid] = merged_topic.topic_id
            for tid in active_parents:
                parent_topic = prior_by_id[tid]
                parent_topic.metadata["archived_lineage"] = True
                parent_topic.metadata["merged_into"] = merged_topic.topic_id
                parent_topic.metadata["merged_at"] = pass_time.isoformat()

                ms = scores_by_pair[(tid, mid)]
                ev = self._record_event(
                    previous_topic_id=tid,
                    current_topic_id=merged_topic.topic_id,
                    relationship=EvolutionRelationship.MERGE,
                    score=ms,
                    timestamp=pass_time,
                    extra_metadata={"merged_parent_count": len(active_parents)},
                )
                result.merge_events.append(ev)
                result.all_events.append(ev)
                resolved_priors.add(tid)

            resolved_macros.add(mid)

        # Step 3c: Detect 1-to-1 CONTINUATIONS and DORMANT REACTIVATIONS
        # Sort remaining candidate pairs by descending score for greedy optimal 1-to-1 matching
        remaining_pairs: list[MatchScore] = []
        for mid in macro_by_id:
            if mid in resolved_macros:
                continue
            for ms in eligible_for_macro[mid]:
                if ms.previous_topic_id in resolved_priors:
                    continue
                req_threshold = (
                    self.config.dormant_reactivation_threshold
                    if ms.is_prior_dormant
                    else self.config.continuation_threshold
                )
                if ms.effective_score >= req_threshold:
                    remaining_pairs.append(ms)

        remaining_pairs.sort(key=_score_sort_key, reverse=True)
        for ms in remaining_pairs:
            tid = ms.previous_topic_id
            mid = ms.macro_cluster_id
            if tid in resolved_priors or mid in resolved_macros:
                continue

            topic = prior_by_id[tid]
            macro = macro_by_id[mid]
            reactivated = ms.is_prior_dormant

            self._update_existing_topic(topic, macro, pass_time, reactivated=reactivated)
            result.macro_to_topic[mid] = tid
            if reactivated:
                result.reactivated_topic_ids.append(tid)
            else:
                result.continued_topic_ids.append(tid)

            ev = self._record_event(
                previous_topic_id=tid,
                current_topic_id=tid,
                relationship=EvolutionRelationship.CONTINUATION,
                score=ms,
                timestamp=pass_time,
                extra_metadata={"reactivation": reactivated},
            )
            result.continuation_events.append(ev)
            result.all_events.append(ev)
            resolved_priors.add(tid)
            resolved_macros.add(mid)

        # Step 3d: Unmatched macro-clusters -> NEW persistent topics (subject to validity)
        for macro in macros:
            mid = macro.macro_cluster_id
            if mid in resolved_macros:
                continue
            effective_count = max(macro.post_count, len(macro.post_ids))
            if effective_count < self.config.min_new_topic_posts:
                result.rejected_macro_cluster_ids.append(mid)
                continue
            new_topic = self._create_topic_from_macro(
                macro, pass_time, is_newly_discovered=True
            )
            result.macro_to_topic[mid] = new_topic.topic_id
            result.new_topic_ids.append(new_topic.topic_id)

        # Step 4: Mark long-inactive unmatched topics as DORMANT (never deleting history)
        for tid, topic in prior_by_id.items():
            if tid in resolved_priors:
                continue
            gap_hours = max(0.0, (pass_time - _ensure_utc(topic.last_seen)).total_seconds() / 3600.0)
            if (
                gap_hours >= self.config.dormant_inactivity_hours
                and topic.current_status != TopicStatus.DORMANT
            ):
                topic.current_status = TopicStatus.DORMANT
                topic.metadata["marked_dormant_at"] = pass_time.isoformat()
                result.marked_dormant_topic_ids.append(tid)

        return result

    def mark_topic_dormant(self, topic_id: str) -> None:
        """Explicitly mark a tracked topic as ``DORMANT`` (e.g. from trend detector)."""
        if topic_id not in self.topics:
            raise KeyError(f"Unknown topic_id: {topic_id}")
        self.topics[topic_id].current_status = TopicStatus.DORMANT

    def update_topic_keywords(self, topic_id: str, keywords: Sequence[str], topic_name: Optional[str] = None) -> None:
        """Attach KeyBERT keywords (and optional LLM topic name) to a persistent topic."""
        if topic_id not in self.topics:
            raise KeyError(f"Unknown topic_id: {topic_id}")
        self.topics[topic_id].keywords = list(keywords)
        if topic_name is not None:
            self.topics[topic_id].topic_name = topic_name

    def get_topic(self, topic_id: str) -> PersistentTopic:
        return self.topics[topic_id]

    def get_active_topics(self) -> list[PersistentTopic]:
        return [
            t
            for t in self.topics.values()
            if not t.metadata.get("archived_lineage", False)
            and t.current_status != TopicStatus.DORMANT
        ]

    def get_all_topics(self) -> list[PersistentTopic]:
        return list(self.topics.values())

    def get_lineage(self, topic_id: str) -> list[TopicEvolutionEvent]:
        """Return all evolution events involving ``topic_id`` as parent or child."""
        return [
            ev
            for ev in self.evolution_history
            if ev.previous_topic_id == topic_id or ev.current_topic_id == topic_id
        ]

    def get_state(self) -> dict[str, Any]:
        """Serialize complete tracker state for exact restart recovery."""
        return {
            "version": 1,
            "config": self.config.to_dict(),
            "time_unit_seconds": self.time_unit_seconds,
            "next_topic_seq": self._next_topic_seq,
            "next_event_id": self._next_event_id,
            "pass_count": self._pass_count,
            "topics": [t.model_dump(mode="json") for t in self.topics.values()],
            "evolution_history": [ev.model_dump(mode="json") for ev in self.evolution_history],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore complete tracker state in place from a ``get_state()`` payload."""
        self.config = TrackerConfig.from_dict(state["config"])
        self.time_unit_seconds = float(state.get("time_unit_seconds", 3600.0))
        self._next_topic_seq = int(state["next_topic_seq"])
        self._next_event_id = int(state["next_event_id"])
        self._pass_count = int(state["pass_count"])
        self.topics = {}
        for item in state.get("topics", []):
            topic = PersistentTopic.model_validate(item)
            self.topics[topic.topic_id] = topic
        self.evolution_history = [
            TopicEvolutionEvent.model_validate(item)
            for item in state.get("evolution_history", [])
        ]

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "TopicTracker":
        tracker = cls(TrackerConfig.from_dict(state["config"]))
        tracker.load_state(state)
        return tracker
