"""Comprehensive unit tests for Persistent Topic Identity & Cluster Evolution Tracking (Iteration 2).

Covers:
1. Continuation (1 prior -> 1 new, preserving persistent topic_id & full history)
2. New persistent topic creation & minimum validity rejection
3. Topic split (1 prior -> multiple new, preserving prior topic lineage intact)
4. Topic merge (multiple prior -> 1 new, preserving all parent histories intact)
5. Dormant reactivation (distinguished explicitly from newly discovered topic)
6. Multi-signal tie-breaking (cosine tie resolved by KeyBERT keywords + composition overlap)
7. State serialization round-trip & AppConfig / EphemeralMacroCluster integration
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.clustering import EphemeralMacroCluster, normalize_vector
from src.config import TrackingConfig as AppTrackingConfig
from src.schemas import EvolutionRelationship, MacroCluster, TopicStatus
from src.tracking import (
    TopicTracker,
    TrackerConfig,
    compute_composition_overlap,
    compute_cosine_similarity,
    compute_keyword_overlap,
    compute_match_score,
)


def _basis_vec(index: int, dim: int = 384) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float64)
    v[index] = 1.0
    return v


def _blend(a: np.ndarray, b: np.ndarray, cos_with_a: float) -> np.ndarray:
    """Return unit vector ``u`` with exact ``dot(u, a) == cos_with_a`` (for orthogonal unit a, b)."""
    sin_part = math.sqrt(max(0.0, 1.0 - cos_with_a * cos_with_a))
    return normalize_vector(cos_with_a * a + sin_part * b)


def _make_macro(
    macro_id: str,
    centroid: np.ndarray,
    post_ids: list[str],
    created_at: datetime,
    *,
    mc_ids: list[str] | None = None,
    keywords: list[str] | None = None,
) -> MacroCluster:
    return MacroCluster(
        macro_cluster_id=macro_id,
        micro_cluster_ids=mc_ids or [],
        post_ids=post_ids,
        centroid=normalize_vector(centroid).tolist(),
        total_weight=float(len(post_ids)),
        post_count=len(post_ids),
        created_at=created_at,
        keywords=keywords or [],
    )


class TestMultiSignalMatcher:
    def test_cosine_and_keyword_and_composition_helpers(self) -> None:
        v0 = _basis_vec(0)
        v1 = _blend(v0, _basis_vec(1), 0.80)
        assert compute_cosine_similarity(v0, v1) == pytest.approx(0.80, abs=1e-10)

        # Partial n-gram overlap should yield non-zero score
        kw_sim = compute_keyword_overlap(
            ["nasa artemis", "moon landing"],
            ["artemis moon mission", "nasa"],
        )
        assert kw_sim is not None
        assert 0.2 < kw_sim < 1.0
        assert compute_keyword_overlap([], ["space"]) is None

        # Composition overlap handles 50/50 split cleanly
        comp = compute_composition_overlap(
            ["p1", "p2", "p3", "p4"],
            ["p1", "p2"],
        )
        # jaccard=0.5, overlap_coeff=1.0 -> blended=0.75
        assert comp == pytest.approx(0.75, abs=1e-10)

    def test_multi_signal_tie_breaking_resolves_equal_cosine_similarity(self) -> None:
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(hours=4)

        e0, e1, e2 = _basis_vec(0), _basis_vec(1), _basis_vec(2)
        # Candidate is equidistant in cosine (0.7071) to Topic A (e0) and Topic B (e1)
        cand_vec = normalize_vector(e0 + e1)
        assert compute_cosine_similarity(e0, cand_vec) == pytest.approx(
            compute_cosine_similarity(e1, cand_vec), abs=1e-12
        )

        tracker = TopicTracker(
            TrackerConfig(
                continuation_threshold=0.65,
                split_merge_threshold=0.55,
                centroid_weight=0.55,
                keyword_weight=0.20,
                composition_weight=0.15,
                temporal_weight=0.10,
                min_new_topic_posts=3,
            )
        )

        # Pass 1: create Topic A (space) and Topic B (sports)
        m_a = _make_macro(
            "m0_a", e0, ["p1", "p2", "p3", "p4"], t0,
            mc_ids=["mc_a"], keywords=["nasa", "artemis", "moon"],
        )
        m_b = _make_macro(
            "m0_b", e1, ["p10", "p11", "p12", "p13"], t0,
            mc_ids=["mc_b"], keywords=["nba", "playoffs", "basketball"],
        )
        r1 = tracker.update([m_a, m_b], current_time=t0)
        tid_a = r1.macro_to_topic["m0_a"]
        tid_b = r1.macro_to_topic["m0_b"]

        # Pass 2: candidate has IDENTICAL cosine similarity to A and B,
        # but shares keywords & posts with Topic A (while Topic B gets its own cluster on e1+0.1*e2)
        m_tie = _make_macro(
            "m1_tie",
            cand_vec,
            ["p3", "p4", "p5", "p6"],
            t1,
            mc_ids=["mc_a"],
            keywords=["nasa", "artemis", "lunar"],
        )
        m_b2 = _make_macro(
            "m1_b2",
            _blend(e1, e2, 0.96),
            ["p12", "p13", "p14", "p15"],
            t1,
            mc_ids=["mc_b"],
            keywords=["nba", "playoffs", "finals"],
        )

        score_a = compute_match_score(tracker.get_topic(tid_a), m_tie, tracker.config, current_time=t1)
        score_b = compute_match_score(tracker.get_topic(tid_b), m_tie, tracker.config, current_time=t1)
        assert score_a.cosine_similarity == pytest.approx(score_b.cosine_similarity, abs=1e-10)
        assert score_a.composite_score > score_b.composite_score + 0.15

        r2 = tracker.update([m_tie, m_b2], current_time=t1)
        assert r2.macro_to_topic["m1_tie"] == tid_a
        assert r2.macro_to_topic["m1_b2"] == tid_b
        assert tid_a in r2.continued_topic_ids
        assert tid_b in r2.continued_topic_ids


class TestTopicEvolution:
    def test_continuation_and_new_topic_and_min_size_rejection(self) -> None:
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(hours=6)

        e0, e1, e2, e3 = _basis_vec(0), _basis_vec(1), _basis_vec(2), _basis_vec(3)
        tracker = TopicTracker(TrackerConfig(min_new_topic_posts=3))

        # Pass 1: 1 valid cluster + 1 too-small cluster (rejected)
        r1 = tracker.update(
            [
                _make_macro("p1_c0", e0, ["a1", "a2", "a3", "a4"], t0, mc_ids=["mc0"]),
                _make_macro("p1_tiny", e3, ["z1", "z2"], t0, mc_ids=["mc_tiny"]),
            ],
            current_time=t0,
        )
        assert len(r1.new_topic_ids) == 1
        assert r1.rejected_macro_cluster_ids == ["p1_tiny"]
        tid_0 = r1.macro_to_topic["p1_c0"]
        assert tracker.get_topic(tid_0).metadata["is_newly_discovered"] is True

        # Pass 2: continuation of topic 0 (different ephemeral macro_id!) + brand new topic 1
        r2 = tracker.update(
            [
                _make_macro(
                    "p2_completely_different_id",
                    _blend(e0, e2, 0.94),
                    ["a3", "a4", "a5", "a6"],
                    t1,
                    mc_ids=["mc0"],
                ),
                _make_macro("p2_brand_new", e1, ["b1", "b2", "b3", "b4"], t1, mc_ids=["mc1"]),
            ],
            current_time=t1,
        )
        assert r2.macro_to_topic["p2_completely_different_id"] == tid_0
        assert tid_0 in r2.continued_topic_ids
        assert len(r2.new_topic_ids) == 1
        assert len(r2.continuation_events) == 1
        assert r2.continuation_events[0].relationship_type == EvolutionRelationship.CONTINUATION

        # Full history preserved (all 6 posts a1..a6 and original first_seen)
        t_obj = tracker.get_topic(tid_0)
        assert t_obj.first_seen == t0
        assert t_obj.last_seen == t1
        assert set(t_obj.post_ids) == {"a1", "a2", "a3", "a4", "a5", "a6"}
        assert t_obj.post_count == 6

    def test_topic_split_preserves_parent_history_and_records_split_edges(self) -> None:
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(hours=5)

        e0, e1, e2 = _basis_vec(0), _basis_vec(1), _basis_vec(2)
        tracker = TopicTracker(
            TrackerConfig(continuation_threshold=0.75, split_merge_threshold=0.58)
        )

        # Pass 1: Broad "Gaming" topic combining PC and Console posts
        parent_posts = ["g1", "g2", "g3", "g4", "g5", "g6"]
        r1 = tracker.update(
            [
                _make_macro(
                    "m0_gaming", e0, parent_posts, t0,
                    mc_ids=["mc_pc", "mc_console"],
                    keywords=["gaming", "rpg", "release"],
                )
            ],
            current_time=t0,
        )
        parent_tid = r1.macro_to_topic["m0_gaming"]

        # Pass 2: Splits into two sub-topics both moderately similar (~0.74 cos) to parent
        # and each inheriting half of parent's posts / micro-clusters
        child_vec_1 = _blend(e0, e1, 0.76)
        child_vec_2 = _blend(e0, e2, 0.76)
        r2 = tracker.update(
            [
                _make_macro(
                    "m1_pc", child_vec_1, ["g1", "g2", "g3", "g7"], t1,
                    mc_ids=["mc_pc"], keywords=["gaming", "steam", "rpg"],
                ),
                _make_macro(
                    "m1_console", child_vec_2, ["g4", "g5", "g6", "g8"], t1,
                    mc_ids=["mc_console"], keywords=["gaming", "switch", "release"],
                ),
            ],
            current_time=t1,
        )

        assert len(r2.split_events) == 2
        assert all(ev.relationship_type == EvolutionRelationship.SPLIT for ev in r2.split_events)
        assert all(ev.previous_topic_id == parent_tid for ev in r2.split_events)

        child_tids = {ev.current_topic_id for ev in r2.split_events}
        assert len(child_tids) == 2
        assert parent_tid not in child_tids

        # Parent history MUST remain completely intact and not overwritten!
        parent = tracker.get_topic(parent_tid)
        assert parent.post_ids == parent_posts
        assert parent.last_seen == t0
        assert set(parent.metadata["split_children"]) == child_tids
        assert len(tracker.get_lineage(parent_tid)) == 2

    def test_topic_merge_preserves_parent_histories_and_records_merge_edges(self) -> None:
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(hours=6)

        e0, e1 = _basis_vec(0), _basis_vec(1)
        tracker = TopicTracker(
            TrackerConfig(continuation_threshold=0.75, split_merge_threshold=0.58)
        )

        # Pass 1: Two distinct prior topics (e0 and e1)
        r1 = tracker.update(
            [
                _make_macro(
                    "m0_a", e0, ["a1", "a2", "a3", "a4"], t0,
                    mc_ids=["mc_a"], keywords=["rocket", "launch", "spacex"],
                ),
                _make_macro(
                    "m0_b", e1, ["b1", "b2", "b3", "b4"], t0,
                    mc_ids=["mc_b"], keywords=["mars", "orbit", "spacex"],
                ),
            ],
            current_time=t0,
        )
        tid_a = r1.macro_to_topic["m0_a"]
        tid_b = r1.macro_to_topic["m0_b"]

        # Pass 2: Converge into one combined macro-cluster centered between e0 & e1
        merged_vec = normalize_vector(e0 + e1)
        r2 = tracker.update(
            [
                _make_macro(
                    "m1_merged",
                    merged_vec,
                    ["a3", "a4", "b3", "b4", "ab5"],
                    t1,
                    mc_ids=["mc_a", "mc_b"],
                    keywords=["rocket", "mars", "spacex"],
                )
            ],
            current_time=t1,
        )

        assert len(r2.merge_events) == 2
        assert all(ev.relationship_type == EvolutionRelationship.MERGE for ev in r2.merge_events)
        merged_tid = r2.macro_to_topic["m1_merged"]
        assert {ev.previous_topic_id for ev in r2.merge_events} == {tid_a, tid_b}
        assert all(ev.current_topic_id == merged_tid for ev in r2.merge_events)
        assert merged_tid not in (tid_a, tid_b)

        # Both original parent topics stay preserved intact in the registry!
        assert tracker.get_topic(tid_a).post_ids == ["a1", "a2", "a3", "a4"]
        assert tracker.get_topic(tid_b).post_ids == ["b1", "b2", "b3", "b4"]
        assert set(tracker.get_topic(merged_tid).metadata["merged_from"]) == {tid_a, tid_b}

    def test_dormant_reactivation_distinguished_from_new_topic(self) -> None:
        t0 = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
        t_dormant = t0 + timedelta(hours=100)  # > dormant_inactivity_hours (72h)
        t_return = t0 + timedelta(hours=220)   # > max_temporal_gap_hours (168h)

        e0, e1, e2 = _basis_vec(0), _basis_vec(1), _basis_vec(2)
        tracker = TopicTracker(
            TrackerConfig(
                continuation_threshold=0.72,
                dormant_reactivation_threshold=0.68,
                dormant_inactivity_hours=72.0,
                max_temporal_gap_hours=168.0,
            )
        )

        # Pass 1: Topic A appears
        r1 = tracker.update(
            [
                _make_macro(
                    "m0_a", e0, ["old1", "old2", "old3", "old4"], t0,
                    keywords=["eclipse", "solar", "astronomy"],
                )
            ],
            current_time=t0,
        )
        tid_a = r1.macro_to_topic["m0_a"]

        # Pass 2 (100h later): Only unrelated Topic B is active -> Topic A becomes DORMANT
        r2 = tracker.update(
            [_make_macro("m1_b", e1, ["b1", "b2", "b3"], t_dormant)],
            current_time=t_dormant,
        )
        assert tid_a in r2.marked_dormant_topic_ids
        assert tracker.get_topic(tid_a).current_status == TopicStatus.DORMANT

        # Pass 3 (220h later): Topic A reappears with BRAND NEW post IDs (0 composition overlap)
        # and a long time gap, alongside a genuinely brand-new Topic C!
        r3 = tracker.update(
            [
                _make_macro(
                    "m2_a_returns",
                    _blend(e0, e2, 0.90),
                    ["new1", "new2", "new3", "new4"],
                    t_return,
                    keywords=["eclipse", "solar", "telescope"],
                ),
                _make_macro("m2_c_new", e2, ["c1", "c2", "c3", "c4"], t_return),
            ],
            current_time=t_return,
        )

        # Topic A MUST reactivate its original persistent_topic_id (NOT create a duplicate new topic!)
        assert r3.macro_to_topic["m2_a_returns"] == tid_a
        assert r3.reactivated_topic_ids == [tid_a]
        assert len(r3.new_topic_ids) == 1
        tid_c = r3.new_topic_ids[0]

        reactivated_topic = tracker.get_topic(tid_a)
        new_topic = tracker.get_topic(tid_c)

        # Explicit distinction between newly discovered vs reactivated established topic
        assert reactivated_topic.metadata["is_reactivated"] is True
        assert reactivated_topic.metadata["is_newly_discovered"] is False
        assert reactivated_topic.first_seen == t0  # original history preserved!
        assert reactivated_topic.last_seen == t_return
        assert set(reactivated_topic.post_ids) == {
            "old1", "old2", "old3", "old4", "new1", "new2", "new3", "new4"
        }

        assert new_topic.metadata["is_newly_discovered"] is True
        assert new_topic.metadata["is_reactivated"] is False

    def test_state_serialization_and_ephemeral_macro_and_app_config_integration(self) -> None:
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(hours=2)
        e0, e1 = _basis_vec(0), _basis_vec(1)

        app_cfg = AppTrackingConfig()
        tracker = TopicTracker(app_cfg)

        # Feed EphemeralMacroCluster directly from DenStream
        ephemeral = EphemeralMacroCluster(
            macro_cluster_id="macro_0_0",
            p_micro_cluster_ids=["mc_0"],
            post_ids=["p1", "p2", "p3", "p4"],
            centroid=e0,
            total_weight=4.0,
            post_count=4,
            created_at=t0.timestamp() / 3600.0,
        )
        r1 = tracker.update([ephemeral], current_time=t0)
        tid0 = r1.macro_to_topic["macro_0_0"]

        # Serialize & restore across restart
        blob = json.dumps(tracker.get_state())
        restored = TopicTracker.from_state(json.loads(blob))
        assert tid0 in restored.topics

        # Continue after restart
        r2 = restored.update(
            [_make_macro("macro_1_0", _blend(e0, e1, 0.95), ["p3", "p4", "p5"], t1)],
            current_time=t1,
        )
        assert r2.macro_to_topic["macro_1_0"] == tid0
        assert len(restored.evolution_history) == 1
