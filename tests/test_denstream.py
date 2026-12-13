"""Comprehensive unit tests for faithful incremental DenStream (Iteration 1).

Verifies all 8 required DenStream mechanisms on 384-dimensional L2-normalized vectors:
1. Potential micro-clusters (p-micro-clusters)
2. Outlier micro-clusters (o-micro-clusters)
3. Exact exponential temporal decay (2^{-lambda * delta_t}) & center/radius invariance
4. Clean warm-up initialization from initial buffer
5. Online incremental insertion & radius-bounded merging (try_merge_radius <= epsilon)
6. Promotion (o-mc -> p-mc when decayed weight >= beta * mu)
7. Periodic pruning (weak p-mc < beta * mu and stale o-mc via xi(t_c, t_0))
8. Periodic / on-demand offline macro-clustering over p-micro-clusters only
Plus: 384-dim unit-sphere math, state serialization / restart recovery, and schema adapters.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.clustering import (
    DenStream,
    DenStreamConfig,
    EphemeralMacroCluster,
    MicroCluster,
    normalize_vector,
    run_macro_clustering,
    to_stream_time,
)
from src.config import DenStreamConfig as AppDenStreamConfig
from src.schemas import EmbeddedPost, MacroCluster, MicroClusterState


def _make_unit_cluster(
    rng: np.random.Generator,
    anchor: np.ndarray,
    n: int,
    noise_scale: float = 0.02,
) -> np.ndarray:
    """Generate ``n`` L2-normalized 384-dim points clustered tightly around ``anchor``."""
    anchor = normalize_vector(anchor)
    dim = anchor.shape[0]
    pts = []
    for _ in range(n):
        perturbed = anchor + rng.normal(0.0, noise_scale, size=dim)
        pts.append(normalize_vector(perturbed))
    return np.vstack(pts)


def _orthogonal_anchors(rng: np.random.Generator, k: int, dim: int = 384) -> list[np.ndarray]:
    """Generate ``k`` mutually orthogonal unit vectors in R^dim."""
    mat = rng.normal(0.0, 1.0, size=(dim, k))
    q, _ = np.linalg.qr(mat)
    return [normalize_vector(q[:, i]) for i in range(k)]


# ---------------------------------------------------------------------------
# MicroCluster math, decay, 384-dim precision, and serialization
# ---------------------------------------------------------------------------


class TestMicroClusterMath:
    def test_single_point_has_zero_radius_on_384d_unit_vector(self) -> None:
        rng = np.random.default_rng(1)
        p = normalize_vector(rng.normal(size=384))
        mc = MicroCluster("mc_0", initial_point=p, creation_time=0.0, post_id="reddit:1")
        assert mc.dim == 384
        assert mc.weight == pytest.approx(1.0)
        assert mc.radius == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(mc.center, p, atol=1e-12)

    def test_identical_points_stay_zero_radius_without_nan(self) -> None:
        rng = np.random.default_rng(2)
        p = normalize_vector(rng.normal(size=384))
        mc = MicroCluster("mc_0", initial_point=p, creation_time=0.0, decay_lambda=0.01)
        for i in range(1, 25):
            r_try = mc.try_merge_radius(p, timestamp=float(i))
            assert r_try == pytest.approx(0.0, abs=1e-12)
            r_after = mc.insert(p, timestamp=float(i), post_id=f"reddit:{i}")
            assert math.isfinite(r_after)
            assert r_after == pytest.approx(0.0, abs=1e-12)

    def test_two_unit_vectors_exact_radius_and_cosine_relation(self) -> None:
        # Two unit vectors at exact cosine similarity s = 0.60
        # Euclidean distance d = sqrt(2 * (1 - s)) = sqrt(0.8)
        # 2-point micro-cluster radius r = d / 2 = sqrt((1 - s) / 2) = sqrt(0.2)
        u = np.zeros(384, dtype=np.float64)
        v = np.zeros(384, dtype=np.float64)
        s = 0.60
        u[0] = 1.0
        v[0] = s
        v[1] = math.sqrt(1.0 - s * s)

        mc = MicroCluster("mc_0", initial_point=u, creation_time=10.0, decay_lambda=0.0)
        expected_r = math.sqrt((1.0 - s) / 2.0)
        assert mc.try_merge_radius(v, timestamp=10.0) == pytest.approx(expected_r, abs=1e-10)
        r_after = mc.insert(v, timestamp=10.0, post_id="reddit:2")
        assert r_after == pytest.approx(expected_r, abs=1e-10)
        assert mc.weight == pytest.approx(2.0)

    def test_exponential_decay_exact_and_center_radius_invariant(self) -> None:
        rng = np.random.default_rng(3)
        anchor = normalize_vector(rng.normal(size=384))
        pts = _make_unit_cluster(rng, anchor, n=6, noise_scale=0.02)

        lam = 0.05  # half-life = 20 hours
        mc = MicroCluster("mc_0", initial_point=pts[0], creation_time=0.0, decay_lambda=lam)
        for i in range(1, 6):
            mc.insert(pts[i], timestamp=0.0, post_id=f"p{i}")

        center_before = mc.center.copy()
        radius_before = mc.radius
        weight_before = mc.weight
        assert weight_before == pytest.approx(6.0)
        assert radius_before > 0.0

        # Decay by exactly 1 half-life (20.0 hours) -> weight halves, center & radius invariant
        assert mc.decayed_weight(20.0) == pytest.approx(weight_before * 0.5, rel=1e-12)
        factor = mc.decay(20.0)
        assert factor == pytest.approx(0.5, rel=1e-12)
        assert mc.weight == pytest.approx(3.0, rel=1e-12)
        np.testing.assert_allclose(mc.center, center_before, atol=1e-12)
        assert mc.radius == pytest.approx(radius_before, rel=1e-12)

        # Decay by another 40 hours (2 more half-lives) -> weight / 4
        mc.decay(60.0)
        assert mc.weight == pytest.approx(0.75, rel=1e-12)
        np.testing.assert_allclose(mc.center, center_before, atol=1e-12)
        assert mc.radius == pytest.approx(radius_before, rel=1e-12)

    def test_try_merge_radius_is_non_mutating_and_accounts_for_decay(self) -> None:
        u = np.zeros(384, dtype=np.float64)
        v = np.zeros(384, dtype=np.float64)
        u[0] = 1.0
        v[0] = 0.5
        v[1] = math.sqrt(0.75)

        mc = MicroCluster("mc_0", initial_point=u, creation_time=0.0, decay_lambda=0.1)
        w_orig = mc.weight
        t_orig = mc.last_updated

        # At t=10 (1 half-life), old weight=0.5, new weight=1.0 -> total weight=1.5
        r_pred = mc.try_merge_radius(v, timestamp=10.0)
        # Verify mc was NOT mutated
        assert mc.weight == w_orig
        assert mc.last_updated == t_orig

        # Now actually insert and confirm exact match with predicted radius
        r_actual = mc.insert(v, timestamp=10.0)
        assert r_actual == pytest.approx(r_pred, rel=1e-12)
        assert mc.weight == pytest.approx(1.5, rel=1e-12)

    def test_timestamp_conversion_hours_unit(self) -> None:
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(hours=5, minutes=30)
        s0 = to_stream_time(t0, time_unit_seconds=3600.0)
        s1 = to_stream_time(t1.isoformat(), time_unit_seconds=3600.0)
        assert s1 - s0 == pytest.approx(5.5, abs=1e-9)

    def test_micro_cluster_dict_and_schema_round_trip(self) -> None:
        rng = np.random.default_rng(7)
        pts = _make_unit_cluster(rng, rng.normal(size=384), n=5, noise_scale=0.03)
        t0 = datetime(2026, 10, 18, 12, 0, 0, tzinfo=timezone.utc)
        mc = MicroCluster(
            "mc_42",
            initial_point=pts[0],
            creation_time=to_stream_time(t0),
            mc_type="potential",
            post_id="reddit:1",
            decay_lambda=0.02,
        )
        for i in range(1, 5):
            mc.insert(pts[i], timestamp=to_stream_time(t0 + timedelta(hours=i)), post_id=f"reddit:{i+1}")

        # Dict JSON round-trip
        payload = json.loads(json.dumps(mc.to_dict()))
        restored = MicroCluster.from_dict(payload)
        assert restored.mc_id == mc.mc_id
        assert restored.mc_type == "potential"
        assert restored.weight == pytest.approx(mc.weight, rel=1e-12)
        assert restored.radius == pytest.approx(mc.radius, rel=1e-12)
        assert restored.post_ids == mc.post_ids
        np.testing.assert_allclose(restored.cf1, mc.cf1, atol=1e-12)
        np.testing.assert_allclose(restored.cf2, mc.cf2, atol=1e-12)

        # Scalar-only cf2 deserialization (PostgreSQL compatibility)
        payload_scalar = dict(payload)
        del payload_scalar["cf2"]
        restored_scalar = MicroCluster.from_dict(payload_scalar)
        assert restored_scalar.radius == pytest.approx(mc.radius, rel=1e-12)

        # Canonical Pydantic MicroClusterState round-trip
        schema_obj = mc.to_schema()
        assert isinstance(schema_obj, MicroClusterState)
        restored_schema = MicroCluster.from_schema(schema_obj)
        assert restored_schema.weight == pytest.approx(mc.weight, rel=1e-12)
        assert restored_schema.radius == pytest.approx(mc.radius, rel=1e-12)
        np.testing.assert_allclose(restored_schema.center, mc.center, atol=1e-12)


# ---------------------------------------------------------------------------
# DenStream 8 Mechanisms Integration Tests
# ---------------------------------------------------------------------------


class TestDenStreamMechanisms:
    def test_warmup_initialization_forms_valid_p_and_o_micro_clusters(self) -> None:
        rng = np.random.default_rng(10)
        anchors = _orthogonal_anchors(rng, k=3, dim=384)
        # 2 dense groups of 6 points each + 2 isolated outlier points = 14 init points
        c1 = _make_unit_cluster(rng, anchors[0], n=6, noise_scale=0.015)
        c2 = _make_unit_cluster(rng, anchors[1], n=6, noise_scale=0.015)
        noise1 = normalize_vector(anchors[2])
        noise2 = normalize_vector(-anchors[2])

        points = np.vstack([c1, c2, noise1, noise2])
        timestamps = [float(i) * 0.1 for i in range(len(points))]
        post_ids = [f"reddit:{i}" for i in range(len(points))]

        cfg = DenStreamConfig(
            epsilon=0.45,
            beta=0.5,
            mu=6.0,  # beta * mu = 3.0
            decay_lambda=0.005,
            init_points=len(points),
        )
        ds = DenStream(cfg)
        results = ds.process_stream(points, timestamps, post_ids)

        assert ds.initialized is True
        assert all(r.action == "buffered" for r in results)
        assert len(ds.p_micro_clusters) == 2
        assert len(ds.o_micro_clusters) == 2

        # Every micro-cluster must strictly satisfy radius <= epsilon
        for mc in ds.p_micro_clusters:
            assert mc.mc_type == "potential"
            assert mc.radius <= cfg.epsilon + 1e-12
            assert mc.weight >= cfg.beta_mu
        for mc in ds.o_micro_clusters:
            assert mc.mc_type == "outlier"
            assert mc.radius <= cfg.epsilon + 1e-12
            assert mc.weight < cfg.beta_mu

    def test_online_insertion_radius_bound_and_promotion(self) -> None:
        rng = np.random.default_rng(20)
        anchors = _orthogonal_anchors(rng, k=2, dim=384)

        cfg = DenStreamConfig(
            epsilon=0.45,
            beta=0.5,
            mu=6.0,  # promotion threshold beta*mu = 3.0
            decay_lambda=0.001,
            init_points=0,  # pure online start
        )
        ds = DenStream(cfg)

        # Stream 4 points from cluster 0 -> 1st creates o-mc, 2nd merges into o-mc,
        # 3rd crosses weight >= 3.0 and promotes to p-mc, 4th merges into p-mc!
        pts0 = _make_unit_cluster(rng, anchors[0], n=4, noise_scale=0.01)
        r0 = ds.partial_fit(pts0[0], timestamp=0.0, post_id="p0")
        assert r0.action == "created_o"
        assert len(ds.o_micro_clusters) == 1
        assert len(ds.p_micro_clusters) == 0

        r1 = ds.partial_fit(pts0[1], timestamp=0.1, post_id="p1")
        assert r1.action == "merged_o"
        assert r1.promoted is False
        assert len(ds.o_micro_clusters) == 1
        assert len(ds.p_micro_clusters) == 0

        r2 = ds.partial_fit(pts0[2], timestamp=0.2, post_id="p2")
        # After tiny decay, weight of 3 points is ~2.9997 < 3.0, so 4th guarantees >= 3.0
        # Let's check exact promotion on 3rd or 4th
        r3 = ds.partial_fit(pts0[3], timestamp=0.3, post_id="p3")
        assert (r2.promoted or r3.promoted) is True
        assert len(ds.p_micro_clusters) == 1
        assert len(ds.o_micro_clusters) == 0
        assert ds.p_micro_clusters[0].radius <= cfg.epsilon

        # Distant point from orthogonal anchor[1] must NOT merge into p-mc (radius would exceed eps)
        far_pt = anchors[1]
        r_far = ds.partial_fit(far_pt, timestamp=0.4, post_id="p_far")
        assert r_far.action == "created_o"
        assert len(ds.p_micro_clusters) == 1
        assert len(ds.o_micro_clusters) == 1

    def test_pruning_removes_decayed_p_mc_and_stale_o_mc_via_xi(self) -> None:
        rng = np.random.default_rng(30)
        anchors = _orthogonal_anchors(rng, k=3, dim=384)

        cfg = DenStreamConfig(
            epsilon=0.45,
            beta=0.5,
            mu=6.0,  # beta * mu = 3.0
            decay_lambda=0.05,  # half-life = 20h -> T_p = ceil(20 * log2(3/2)) = 12h
            init_points=0,
        )
        ds = DenStream(cfg)
        assert ds.pruning_period == pytest.approx(12.0)

        # Verify xi(t_c, t_0) mathematical properties
        assert ds.compute_xi(0.0, 0.0) == pytest.approx(1.0, rel=1e-12)
        xi_after_tp = ds.compute_xi(ds.pruning_period, 0.0)
        assert xi_after_tp > 1.0
        xi_inf = ds.compute_xi(10000.0, 0.0)
        assert xi_inf <= cfg.beta_mu + 0.1

        # Create 1 active p-mc (4 points at t=0) and 1 stale o-mc (1 point at t=0)
        pts_p = _make_unit_cluster(rng, anchors[0], n=4, noise_scale=0.01)
        for i, p in enumerate(pts_p):
            ds.partial_fit(p, timestamp=0.0, post_id=f"p_{i}")
        ds.partial_fit(anchors[1], timestamp=0.0, post_id="stale_o")
        assert len(ds.p_micro_clusters) == 1
        assert len(ds.o_micro_clusters) == 1

        # Advance time by 1.5 * T_p = 18h with a fresh point on anchor[2]:
        # - stale_o has age=18 >= T_p=12, weight = 2^(-0.05*18) = 0.536 < xi(18,0) -> PRUNED!
        # - p_mc had weight 4.0 -> at t=18, weight = 4 * 0.536 = 2.14 < beta*mu=3.0 -> PRUNED!
        # - fresh_o at anchor[2] has age=0 < grace -> KEPT!
        res = ds.partial_fit(anchors[2], timestamp=18.0, post_id="fresh_o")
        assert res.pruned_p == 1
        assert res.pruned_o == 1
        assert len(ds.p_micro_clusters) == 0
        assert len(ds.o_micro_clusters) == 1
        assert ds.o_micro_clusters[0].post_ids == ["fresh_o"]

    def test_macro_clustering_excludes_outliers_and_merges_reachable_p_mcs(self) -> None:
        rng = np.random.default_rng(40)
        anchors = _orthogonal_anchors(rng, k=3, dim=384)

        # Create two nearby p-micro-clusters belonging to Topic A (cannot merge into a
        # single p-mc because radius would exceed epsilon=0.35, yet unit centers are within
        # 2 * epsilon = 0.70 so offline macro-clustering links them via density-reachability),
        # plus one distant p-micro-cluster for Topic B and an o-micro-cluster (noise).
        base_a = anchors[0]
        # cos(a1, a2) = 0.79 -> ||a1 - a2||_2 = sqrt(2*(1-0.79)) = 0.648 < 0.70
        a1 = normalize_vector(base_a)
        a2 = normalize_vector(0.79 * base_a + math.sqrt(1.0 - 0.79**2) * anchors[2])
        assert 0.62 < float(np.linalg.norm(a1 - a2)) < 0.67

        b1 = anchors[1]

        cfg = DenStreamConfig(
            epsilon=0.35,
            beta=0.5,
            mu=4.0,  # beta * mu = 2.0
            decay_lambda=0.001,
            init_points=0,
            macro_epsilon_factor=2.0,  # macro_eps = 0.70 -> links a1 & a2, separates b1 (~1.41)
            macro_min_weight=4.0,
        )
        ds = DenStream(cfg)

        # Populate a1 (3 pts -> p-mc with r~0.24), a2 (3 pts -> separate p-mc), b1 (5 pts -> p-mc)
        for i, p in enumerate(_make_unit_cluster(rng, a1, n=3, noise_scale=0.014)):
            ds.partial_fit(p, timestamp=float(i) * 0.1, post_id=f"a1_{i}")
        for i, p in enumerate(_make_unit_cluster(rng, a2, n=3, noise_scale=0.014)):
            ds.partial_fit(p, timestamp=0.5 + float(i) * 0.1, post_id=f"a2_{i}")
        for i, p in enumerate(_make_unit_cluster(rng, b1, n=5, noise_scale=0.010)):
            ds.partial_fit(p, timestamp=1.0 + float(i) * 0.1, post_id=f"b1_{i}")
        # Isolated outlier point
        outlier_vec = normalize_vector(-b1)
        ds.partial_fit(outlier_vec, timestamp=1.6, post_id="outlier_only")

        assert len(ds.p_micro_clusters) == 3
        assert len(ds.o_micro_clusters) == 1

        macros = ds.macro_cluster()
        assert len(macros) == 2
        assert all(isinstance(m, EphemeralMacroCluster) for m in macros)

        # Verify outlier post is NEVER included in any macro-cluster
        all_macro_posts = {pid for m in macros for pid in m.post_ids}
        assert "outlier_only" not in all_macro_posts
        assert len(all_macro_posts) == 11  # 3 + 3 + 5

        # One macro-cluster merged a1 + a2 (6 posts, 2 p-mcs), the other has b1 (5 posts, 1 p-mc)
        sizes = sorted(m.post_count for m in macros)
        assert sizes == [5, 6]

        # Verify successive macro-clustering passes produce distinct ephemeral IDs
        macros_pass2 = ds.macro_cluster()
        assert {m.macro_cluster_id for m in macros}.isdisjoint(
            {m.macro_cluster_id for m in macros_pass2}
        )

        # Verify schema export produces valid Pydantic MacroCluster objects
        schema_macros = ds.macro_cluster_schemas()
        assert len(schema_macros) == 2
        assert all(isinstance(m, MacroCluster) for m in schema_macros)

    def test_state_serialization_and_exact_restart_recovery(self) -> None:
        rng = np.random.default_rng(50)
        anchors = _orthogonal_anchors(rng, k=3, dim=384)
        stream_pts = np.vstack(
            [
                _make_unit_cluster(rng, anchors[0], n=8, noise_scale=0.015),
                _make_unit_cluster(rng, anchors[1], n=8, noise_scale=0.015),
                _make_unit_cluster(rng, anchors[2], n=4, noise_scale=0.015),
            ]
        )
        # Interleave deterministically
        order = rng.permutation(len(stream_pts))
        stream_pts = stream_pts[order]
        timestamps = [float(i) * 0.5 for i in range(len(stream_pts))]
        post_ids = [f"reddit:{i}" for i in range(len(stream_pts))]

        cfg = DenStreamConfig(epsilon=0.48, beta=0.5, mu=4.0, decay_lambda=0.01, init_points=10)

        # Engine A: continuous run over all 20 points
        ds_continuous = DenStream(cfg)
        ds_continuous.process_stream(stream_pts, timestamps, post_ids)
        macros_cont = ds_continuous.macro_cluster()

        # Engine B: run first 13 points, serialize to JSON, crash/restore, run remaining 7 points
        ds_part1 = DenStream(cfg)
        ds_part1.process_stream(stream_pts[:13], timestamps[:13], post_ids[:13])
        state_json = json.dumps(ds_part1.get_state())

        ds_restored = DenStream.from_state(json.loads(state_json))
        ds_restored.process_stream(stream_pts[13:], timestamps[13:], post_ids[13:])
        macros_rest = ds_restored.macro_cluster()

        # Exact equivalence of micro-clusters and macro-clusters after restart!
        assert len(ds_restored.p_micro_clusters) == len(ds_continuous.p_micro_clusters)
        assert len(ds_restored.o_micro_clusters) == len(ds_continuous.o_micro_clusters)
        for mc_a, mc_b in zip(ds_continuous.p_micro_clusters, ds_restored.p_micro_clusters):
            assert mc_a.mc_id == mc_b.mc_id
            assert mc_a.weight == pytest.approx(mc_b.weight, rel=1e-12)
            assert mc_a.radius == pytest.approx(mc_b.radius, rel=1e-12)
            assert mc_a.post_ids == mc_b.post_ids
            np.testing.assert_allclose(mc_a.center, mc_b.center, atol=1e-12)

        assert len(macros_rest) == len(macros_cont)
        for ma, mb in zip(macros_cont, macros_rest):
            assert ma.post_ids == mb.post_ids
            assert ma.total_weight == pytest.approx(mb.total_weight, rel=1e-12)
            np.testing.assert_allclose(ma.centroid, mb.centroid, atol=1e-12)

    def test_app_config_and_embedded_post_schema_integration(self) -> None:
        rng = np.random.default_rng(60)
        anchor = normalize_vector(rng.normal(size=384))
        pts = _make_unit_cluster(rng, anchor, n=6, noise_scale=0.01)
        t0 = datetime(2026, 10, 18, 0, 0, 0, tzinfo=timezone.utc)

        app_cfg = AppDenStreamConfig(
            epsilon=0.55,
            beta=0.5,
            mu=4.0,
            lambda_decay=0.005,
            init_buffer_size=0,
        )
        ds = DenStream(app_cfg)

        posts = [
            EmbeddedPost(
                post_id=f"reddit:{i}",
                timestamp=t0 + timedelta(hours=i),
                embedding=pts[i],
            )
            for i in range(len(pts))
        ]
        ds.process_embedded_posts(posts)

        assert len(ds.p_micro_clusters) == 1
        mc_states = ds.export_micro_cluster_states()
        assert len(mc_states) == 1
        assert isinstance(mc_states[0], MicroClusterState)

        # Reload into a fresh DenStream instance via canonical MicroClusterState list
        ds_reloaded = DenStream(app_cfg)
        ds_reloaded.load_micro_cluster_states(mc_states)
        assert len(ds_reloaded.p_micro_clusters) == 1
        assert ds_reloaded.p_micro_clusters[0].weight == pytest.approx(
            ds.p_micro_clusters[0].weight, rel=1e-10
        )

    def test_run_macro_clustering_defensively_filters_outlier_micro_clusters(self) -> None:
        rng = np.random.default_rng(70)
        p = normalize_vector(rng.normal(size=384))
        o_mc = MicroCluster("o_0", initial_point=p, creation_time=0.0, mc_type="outlier", weight=10.0)
        # Even if someone passes an o-micro-cluster with high weight directly to run_macro_clustering,
        # it MUST be excluded!
        macros = run_macro_clustering([o_mc], current_time=0.0, epsilon=0.5, mu=2.0)
        assert macros == []

    def test_high_dim_unit_center_normalization_prevents_orthogonal_collapse(self) -> None:
        # Two orthogonal 384-dim p-micro-clusters each with large realistic SBERT radius (~0.72)
        # have raw center norm sqrt(1 - 0.72^2) ~ 0.69 -> raw center dist ~ 0.98 < 1.32*0.74,
        # whereas unit_center chordal distance is sqrt(2) ~ 1.414 > 0.977, keeping them distinct!
        rng = np.random.default_rng(88)
        anchors = _orthogonal_anchors(rng, k=2, dim=384)
        pts_a = _make_unit_cluster(rng, anchors[0], n=8, noise_scale=0.055)
        pts_b = _make_unit_cluster(rng, anchors[1], n=8, noise_scale=0.055)

        mc_a = MicroCluster("mc_a", initial_point=pts_a[0], creation_time=0.0, mc_type="potential", decay_lambda=0.0)
        for i in range(1, len(pts_a)):
            mc_a.insert(pts_a[i], timestamp=0.0, post_id=f"a_{i}")
        mc_b = MicroCluster("mc_b", initial_point=pts_b[0], creation_time=0.0, mc_type="potential", decay_lambda=0.0)
        for i in range(1, len(pts_b)):
            mc_b.insert(pts_b[i], timestamp=0.0, post_id=f"b_{i}")

        assert mc_a.radius > 0.65 and mc_b.radius > 0.65
        macros = run_macro_clustering(
            [mc_a, mc_b],
            current_time=0.0,
            epsilon=0.74,
            mu=4.0,
            macro_epsilon_factor=1.32,
            normalize_centers=True,
        )
        assert len(macros) == 2

    def test_real_sbert_calibration_chronological_and_restart_recovery(self) -> None:
        from pathlib import Path
        from src.clustering.calibration import (
            DEFAULT_DATA_PATH,
            DEFAULT_EMBEDDINGS_PATH,
            run_calibration,
        )

        if not (DEFAULT_DATA_PATH.exists() and DEFAULT_EMBEDDINGS_PATH.exists()):
            pytest.skip("Real dataset or Colab SBERT embeddings artifact not present")

        report = run_calibration(write_artifacts=False)
        metrics = report["final_metrics"]
        assert metrics["p_micro_clusters"] > 0
        assert metrics["active_topics"] >= 5
        assert metrics["weighted_subreddit_purity"] >= 0.85
        assert metrics["cosine_silhouette"] > 0.0
        assert metrics["midstream_restart_exact_match"] is True
        assert metrics["total_evolution_events"] > 0


