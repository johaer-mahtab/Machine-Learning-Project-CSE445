"""Comprehensive tests for Evaluation & Comparative Experiments (src/evaluation/).

Covers:
- Quantitative clustering metrics (cosine silhouette, Davies-Bouldin, cluster
  size distribution, noise proportion, exact intra-cluster cosine coherence)
- Human-assessment rubric JSON & Markdown export
- Strictly chronological trend detection benchmark harness (recall, detection
  delay, FPR, surge responsiveness, spike vs sustained growth, reactivation
  distinction, outlier rejection)
- Comparative experiments (DenStream primary vs OPTICS & HDBSCAN) on 384-dim
  embeddings and DenStream parameter sensitivity sweep (epsilon, beta, mu, lambda)
- CLI runner report generation (JSON + Markdown)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.clustering import DenStreamConfig
from src.evaluation import (
    evaluate_clustering,
    evaluate_real_stream_trends,
    evaluate_trend_detection_chronological,
    export_human_assessment_rubric,
    generate_evaluation_markdown,
    generate_synthetic_stream_dataset,
    run_denstream_experiment,
    run_denstream_sensitivity_sweep,
    run_full_evaluation_suite,
    run_hdbscan_experiment,
    run_optics_experiment,
)
from src.evaluation.run_experiments import main as run_experiments_main


class TestClusteringEvaluation:
    def test_well_separated_clusters_and_exact_coherence(self) -> None:
        rng = np.random.default_rng(7)
        c1 = np.zeros(384)
        c1[0] = 1.0
        c2 = np.zeros(384)
        c2[1] = 1.0

        pts1 = c1 + rng.normal(0.0, 0.02, size=(12, 384))
        pts2 = c2 + rng.normal(0.0, 0.02, size=(10, 384))
        noise = rng.normal(0.0, 1.0, size=(3, 384))
        emb = np.vstack([pts1, pts2, noise])
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        labels = [0] * 12 + [1] * 10 + [-1] * 3
        ref = ["space"] * 12 + ["gaming"] * 10 + ["misc"] * 3

        res = evaluate_clustering(emb, labels, reference_labels=ref)
        assert res.total_posts == 25
        assert res.assigned_posts == 22
        assert res.noise_posts == 3
        assert res.noise_proportion == pytest.approx(3 / 25)
        assert res.num_clusters == 2
        assert res.silhouette_cosine is not None and res.silhouette_cosine > 0.7
        assert res.davies_bouldin is not None and res.davies_bouldin < 0.8
        assert res.intra_cluster_coherence_weighted is not None
        assert res.intra_cluster_coherence_weighted > 0.8
        assert res.inter_cluster_cosine_distance_mean is not None
        assert res.inter_cluster_cosine_distance_mean > 0.9
        assert res.reference_ari == pytest.approx(1.0)
        assert res.reference_nmi == pytest.approx(1.0)

        # Verify closed-form intra-cluster coherence equals brute-force pairwise cosine
        sub0 = emb[:12]
        sim_mat = sub0 @ sub0.T
        brute_pairwise = float(np.mean(sim_mat[np.triu_indices(12, k=1)]))
        assert res.per_cluster_coherence["0"] == pytest.approx(brute_pairwise, abs=1e-6)

    def test_edge_cases_all_noise_and_single_cluster(self) -> None:
        emb = np.eye(6, 384)
        res_noise = evaluate_clustering(emb, [-1] * 6)
        assert res_noise.num_clusters == 0
        assert res_noise.noise_proportion == pytest.approx(1.0)
        assert res_noise.silhouette_cosine is None
        assert res_noise.davies_bouldin is None

        res_one = evaluate_clustering(emb, [0] * 6)
        assert res_one.num_clusters == 1
        assert res_one.silhouette_cosine is None
        assert res_one.davies_bouldin is None
        assert res_one.size_distribution.has_degenerate_mega_cluster is True

    def test_human_assessment_rubric_export(self, tmp_path: Path) -> None:
        ds = generate_synthetic_stream_dataset(
            seed=11, n_clusters=2, points_per_cluster=8, noise_points=2, dim=384
        )
        labels = [0 if r == "topic_group_0" else (1 if r == "topic_group_1" else -1) for r in ds["reference_labels"]]
        json_out = tmp_path / "rubric.json"
        md_out = tmp_path / "rubric.md"

        rubric = export_human_assessment_rubric(
            ds["embeddings"],
            labels,
            ds["texts"],
            post_ids=ds["post_ids"],
            topic_metadata={
                "0": {"topic_name": "Topic Zero", "keywords": ["alpha", "beta"]},
                "1": {"topic_name": "Topic One", "keywords": ["gamma", "delta"]},
            },
            top_k_representative=3,
            output_json_path=json_out,
            output_md_path=md_out,
        )
        assert rubric["total_topics_for_review"] == 2
        assert len(rubric["criteria"]) == 5
        assert len(rubric["topics"][0]["representative_posts"]) == 3
        assert json_out.exists()
        assert md_out.exists()
        loaded = json.loads(json_out.read_text(encoding="utf-8"))
        assert loaded["total_topics_for_review"] == 2
        assert "Topic Zero" in md_out.read_text(encoding="utf-8")


class TestChronologicalTrendEvaluation:
    def test_standard_chronological_benchmark_metrics(self) -> None:
        res = evaluate_trend_detection_chronological(seed=42)
        assert res.evaluation_mode == "strictly_chronological_causal"
        assert res.total_scenarios >= 15

        # Planted emerging & trending recall should be 100%
        assert res.emerging_recall == pytest.approx(1.0)
        assert res.trending_recall == pytest.approx(1.0)
        assert res.overall_positive_f1 == pytest.approx(1.0)

        # Zero false positives on spikes, outlier micro-clusters, and flat huge topics
        assert res.false_positive_rate == pytest.approx(0.0)
        assert res.temporary_spike_rejection_rate == pytest.approx(1.0)
        assert res.outlier_rejection_rate == pytest.approx(1.0)
        assert res.high_volume_flat_rejection_rate == pytest.approx(1.0)

        # Reactivated topics classified as Trending (not Emerging)
        assert res.reactivation_distinction_accuracy == pytest.approx(1.0)

        # Sudden surge responsiveness & bounded detection delay (1 window due to 2-window guard)
        assert res.surge_responsiveness_rate == pytest.approx(1.0)
        assert res.surge_change_point_rate >= 0.8
        assert res.mean_detection_delay_windows is not None
        assert 1.0 <= res.mean_detection_delay_windows <= 2.0
        assert res.scenario_pass_rate == pytest.approx(1.0)

    def test_real_stream_chronological_evaluation(self) -> None:
        ds = generate_synthetic_stream_dataset(
            seed=99, n_clusters=3, points_per_cluster=15, noise_points=5, dim=384
        )
        records = [
            {
                "topic_id": lbl if lbl != "noise" else None,
                "timestamp": ts,
                "platform": "reddit",
                "post_id": pid,
            }
            for lbl, ts, pid in zip(
                ds["reference_labels"], ds["timestamps"], ds["post_ids"]
            )
        ]
        summary = evaluate_real_stream_trends(records, window="12h")
        assert summary["evaluation_mode"] == "strictly_chronological_real_stream"
        assert summary["total_topics"] == 3
        assert sum(summary["state_distribution"].values()) == 3


class TestComparativeExperimentsAndSensitivity:
    def test_comparative_denstream_vs_optics_and_hdbscan(self) -> None:
        ds = generate_synthetic_stream_dataset(
            seed=42, n_clusters=4, points_per_cluster=25, noise_points=12, dim=384
        )
        ds_cfg = DenStreamConfig(
            epsilon=0.58,
            beta=0.5,
            mu=4.0,
            decay_lambda=0.01,
            dim=384,
            init_points=20,
            macro_epsilon_factor=1.6,
        )
        ds_res, _ = run_denstream_experiment(
            ds["embeddings"],
            ds["timestamps"],
            ds["post_ids"],
            config=ds_cfg,
            reference_labels=ds["reference_labels"],
        )
        opt_res, _ = run_optics_experiment(
            ds["embeddings"], reference_labels=ds["reference_labels"]
        )
        hdb_res, _ = run_hdbscan_experiment(
            ds["embeddings"], reference_labels=ds["reference_labels"]
        )

        # Algorithm-Lock Policy: DenStream is primary and incremental
        assert ds_res.is_primary is True
        assert ds_res.supports_incremental_streaming is True
        assert opt_res.is_primary is False
        assert opt_res.supports_incremental_streaming is False
        assert hdb_res.is_primary is False
        assert hdb_res.supports_incremental_streaming is False

        # DenStream discovers the synthetic clusters with high coherence
        assert ds_res.metrics.num_clusters >= 3
        assert ds_res.metrics.intra_cluster_coherence_weighted is not None
        assert ds_res.metrics.intra_cluster_coherence_weighted > 0.3

    def test_denstream_parameter_sensitivity_sweep(self) -> None:
        ds = generate_synthetic_stream_dataset(
            seed=42, n_clusters=3, points_per_cluster=20, noise_points=10, dim=384
        )
        entries = run_denstream_sensitivity_sweep(
            ds["embeddings"],
            ds["timestamps"],
            ds["post_ids"],
            param_sweep={
                "epsilon": [0.50, 0.65],
                "beta": [0.3, 0.6],
                "mu": [3.0, 5.0],
                "decay_lambda": [0.005, 0.05],
            },
            reference_labels=ds["reference_labels"],
        )
        assert len(entries) == 8
        swept_params = {e.swept_param for e in entries}
        assert swept_params == {"epsilon", "beta", "mu", "decay_lambda"}

    def test_cli_runner_synthetic_end_to_end(self, tmp_path: Path) -> None:
        out_json = tmp_path / "evaluation_report.json"
        out_md = tmp_path / "evaluation_results.md"
        out_rubric = tmp_path / "human_rubric.json"

        report = run_experiments_main(
            [
                "--synthetic",
                "--seed",
                "42",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
                "--out-rubric-json",
                str(out_rubric),
            ]
        )
        assert out_json.exists()
        assert out_md.exists()
        assert out_rubric.exists()
        assert report["metadata"]["primary_algorithm"] == "DenStream"
        assert len(report["comparative_clustering"]) == 3
        assert len(report["denstream_sensitivity"]) >= 12
        md_text = out_md.read_text(encoding="utf-8")
        assert "DenStream" in md_text
        assert "OPTICS" in md_text
        assert "HDBSCAN" in md_text
        assert "Strictly Chronological Trend Detection Evaluation" in md_text
