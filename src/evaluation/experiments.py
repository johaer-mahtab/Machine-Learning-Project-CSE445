"""Seeded, reproducible comparative experiments and DenStream sensitivity sweeps.

Covers Section 3 of ``.agent/08-evaluation-testing.md``:
- Keeps **DenStream** as the primary streaming clustering algorithm
  (Algorithm-Lock Policy).
- Compares DenStream against batch density baselines **OPTICS** and **HDBSCAN**
  (``sklearn.cluster.OPTICS`` / ``sklearn.cluster.HDBSCAN``) on equivalent
  384-dimensional L2-normalized embeddings.
- Sweeps DenStream hyperparameters ``epsilon``, ``beta``, ``mu``, and
  ``lambda`` (``decay_lambda``) to characterize high-dimensional sensitivity.
- Combines clustering evaluation, chronological trend detection evaluation, and
  qualitative human-assessment rubric generation into structured JSON and
  Markdown reports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN, OPTICS

from src.clustering import DenStream, DenStreamConfig
from src.evaluation.clustering_eval import (
    ClusteringEvalResult,
    HUMAN_RUBRIC_CRITERIA,
    evaluate_clustering,
    export_human_assessment_rubric,
)
from src.evaluation.trend_eval import (
    TrendEvalResult,
    evaluate_real_stream_trends,
    evaluate_trend_detection_chronological,
)
from src.trends.aggregator import parse_utc_timestamp


@dataclass
class AlgorithmRunResult:
    """Structured result for one clustering algorithm run."""

    algorithm: str
    is_primary: bool
    supports_incremental_streaming: bool
    runtime_seconds: float
    params: dict[str, Any]
    metrics: ClusteringEvalResult
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "is_primary": self.is_primary,
            "supports_incremental_streaming": self.supports_incremental_streaming,
            "runtime_seconds": round(self.runtime_seconds, 5),
            "params": dict(self.params),
            "metrics": self.metrics.to_dict(),
            "extra": dict(self.extra),
        }


@dataclass
class SensitivityEntry:
    """Single point in a DenStream parameter sensitivity sweep."""

    swept_param: str
    param_value: float
    epsilon: float
    beta: float
    mu: float
    decay_lambda: float
    runtime_seconds: float
    num_p_micro_clusters: int
    num_o_micro_clusters: int
    metrics: ClusteringEvalResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "swept_param": self.swept_param,
            "param_value": self.param_value,
            "epsilon": self.epsilon,
            "beta": self.beta,
            "mu": self.mu,
            "decay_lambda": self.decay_lambda,
            "runtime_seconds": round(self.runtime_seconds, 5),
            "num_p_micro_clusters": self.num_p_micro_clusters,
            "num_o_micro_clusters": self.num_o_micro_clusters,
            "metrics": self.metrics.to_dict(),
        }


def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe


def _normalize_timestamps_chronological(
    timestamps: Sequence[Any],
) -> tuple[list[datetime], list[int]]:
    """Parse timestamps (imputing nulls with median) and return chronological order indices."""
    parsed: list[datetime | None] = []
    valid_epochs: list[float] = []
    for raw in timestamps:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            parsed.append(None)
            continue
        try:
            dt = parse_utc_timestamp(raw)
            parsed.append(dt)
            valid_epochs.append(dt.timestamp())
        except (TypeError, ValueError):
            parsed.append(None)

    if valid_epochs:
        median_dt = datetime.fromtimestamp(float(np.median(valid_epochs)), tz=timezone.utc)
    else:
        median_dt = datetime(2026, 10, 18, tzinfo=timezone.utc)

    resolved: list[datetime] = [
        dt if dt is not None else median_dt for dt in parsed
    ]
    order = sorted(range(len(resolved)), key=lambda i: (resolved[i], i))
    return resolved, order


def run_denstream_experiment(
    embeddings: np.ndarray,
    timestamps: Sequence[Any],
    post_ids: Sequence[str],
    *,
    config: DenStreamConfig | None = None,
    reference_labels: Sequence[Any] | None = None,
) -> tuple[AlgorithmRunResult, list[int]]:
    """Run DenStream incrementally in strict chronological order and evaluate macro-clusters."""
    emb = _normalize_embeddings(embeddings)
    n, dim = emb.shape
    resolved_ts, order = _normalize_timestamps_chronological(timestamps)
    pids = [str(p) for p in post_ids]

    cfg = config or DenStreamConfig(dim=dim)
    if cfg.dim != dim:
        cfg_dict = cfg.to_dict()
        cfg_dict["dim"] = dim
        cfg = DenStreamConfig.from_dict(cfg_dict)

    ordered_emb = emb[order]
    ordered_ts = [resolved_ts[i] for i in order]
    ordered_pids = [pids[i] for i in order]

    t0 = time.perf_counter()
    engine = DenStream(cfg)
    engine.process_stream(ordered_emb, ordered_ts, ordered_pids)
    macros = engine.macro_cluster()
    elapsed = time.perf_counter() - t0

    pid_to_cluster: dict[str, int] = {}
    for c_idx, mc in enumerate(macros):
        for pid in mc.post_ids:
            pid_to_cluster[str(pid)] = c_idx

    labels = [pid_to_cluster.get(pid, -1) for pid in pids]
    metrics = evaluate_clustering(emb, labels, reference_labels=reference_labels)

    run_res = AlgorithmRunResult(
        algorithm="DenStream",
        is_primary=True,
        supports_incremental_streaming=True,
        runtime_seconds=elapsed,
        params={
            "epsilon": cfg.epsilon,
            "beta": cfg.beta,
            "mu": cfg.mu,
            "decay_lambda": cfg.decay_lambda,
            "init_points": cfg.init_points,
            "macro_epsilon_factor": cfg.macro_epsilon_factor,
            "macro_min_weight": cfg.macro_min_weight,
            "distance_metric": cfg.distance_metric,
        },
        metrics=metrics,
        extra={
            "num_p_micro_clusters": len(engine.p_micro_clusters),
            "num_o_micro_clusters": len(engine.o_micro_clusters),
            "pruning_period": (
                None if not np.isfinite(engine.pruning_period) else float(engine.pruning_period)
            ),
            "num_macro_clusters": len(macros),
        },
    )
    return run_res, labels


def run_optics_experiment(
    embeddings: np.ndarray,
    *,
    min_samples: int = 5,
    xi: float = 0.05,
    min_cluster_size: int = 5,
    metric: str = "cosine",
    reference_labels: Sequence[Any] | None = None,
) -> tuple[AlgorithmRunResult, list[int]]:
    """Run batch OPTICS baseline on equivalent embeddings."""
    emb = _normalize_embeddings(embeddings)
    n = emb.shape[0]
    eff_min_samples = max(2, min(min_samples, max(2, n - 1)))
    eff_min_cluster = max(2, min(min_cluster_size, max(2, n - 1)))

    t0 = time.perf_counter()
    model = OPTICS(
        min_samples=eff_min_samples,
        xi=xi,
        min_cluster_size=eff_min_cluster,
        metric=metric,
    )
    labels_arr = model.fit_predict(emb)
    elapsed = time.perf_counter() - t0

    labels = [int(x) for x in labels_arr]
    metrics = evaluate_clustering(emb, labels, reference_labels=reference_labels)
    run_res = AlgorithmRunResult(
        algorithm="OPTICS",
        is_primary=False,
        supports_incremental_streaming=False,
        runtime_seconds=elapsed,
        params={
            "min_samples": eff_min_samples,
            "xi": xi,
            "min_cluster_size": eff_min_cluster,
            "metric": metric,
        },
        metrics=metrics,
        extra={"cluster_method": "xi"},
    )
    return run_res, labels


def run_hdbscan_experiment(
    embeddings: np.ndarray,
    *,
    min_cluster_size: int = 5,
    min_samples: int = 3,
    metric: str = "cosine",
    reference_labels: Sequence[Any] | None = None,
) -> tuple[AlgorithmRunResult, list[int]]:
    """Run batch HDBSCAN baseline on equivalent embeddings."""
    emb = _normalize_embeddings(embeddings)
    n = emb.shape[0]
    eff_min_cluster = max(2, min(min_cluster_size, max(2, n - 1)))
    eff_min_samples = max(2, min(min_samples, eff_min_cluster))

    t0 = time.perf_counter()
    model = HDBSCAN(
        min_cluster_size=eff_min_cluster,
        min_samples=eff_min_samples,
        metric=metric,
        copy=True,
    )
    labels_arr = model.fit_predict(emb)
    elapsed = time.perf_counter() - t0

    labels = [int(x) for x in labels_arr]
    metrics = evaluate_clustering(emb, labels, reference_labels=reference_labels)
    run_res = AlgorithmRunResult(
        algorithm="HDBSCAN",
        is_primary=False,
        supports_incremental_streaming=False,
        runtime_seconds=elapsed,
        params={
            "min_cluster_size": eff_min_cluster,
            "min_samples": eff_min_samples,
            "metric": metric,
        },
        metrics=metrics,
        extra={"cluster_selection_method": "eom"},
    )
    return run_res, labels


def run_denstream_sensitivity_sweep(
    embeddings: np.ndarray,
    timestamps: Sequence[Any],
    post_ids: Sequence[str],
    *,
    base_config: DenStreamConfig | None = None,
    param_sweep: Mapping[str, Sequence[float]] | None = None,
    reference_labels: Sequence[Any] | None = None,
) -> list[SensitivityEntry]:
    """Perform one-at-a-time hyperparameter sensitivity sweep over DenStream.

    Sweeps ``epsilon``, ``beta``, ``mu``, and ``decay_lambda`` around
    ``base_config`` to quantify effects on cluster count, noise ratio,
    semantic coherence, silhouette score, Davies-Bouldin index, and runtime.
    """
    emb = _normalize_embeddings(embeddings)
    dim = emb.shape[1]
    base = base_config or DenStreamConfig(dim=dim)
    base_dict = base.to_dict()
    base_dict["dim"] = dim

    default_sweep: dict[str, list[float]] = {
        "epsilon": [0.50, 0.58, 0.65, 0.72, 0.80],
        "beta": [0.20, 0.35, 0.50, 0.70],
        "mu": [2.0, 3.0, 4.0, 6.0],
        "decay_lambda": [0.001, 0.005, 0.01, 0.05],
    }
    sweep = param_sweep if param_sweep is not None else default_sweep

    entries: list[SensitivityEntry] = []
    for param_name, values in sweep.items():
        for val in values:
            cfg_dict = dict(base_dict)
            cfg_dict[param_name] = float(val)
            # Keep macro_min_weight aligned when sweeping mu if base had None
            if param_name == "mu" and base.macro_min_weight is None:
                cfg_dict["macro_min_weight"] = None
            cfg = DenStreamConfig.from_dict(cfg_dict)
            run_res, _ = run_denstream_experiment(
                emb,
                timestamps,
                post_ids,
                config=cfg,
                reference_labels=reference_labels,
            )
            entries.append(
                SensitivityEntry(
                    swept_param=param_name,
                    param_value=float(val),
                    epsilon=cfg.epsilon,
                    beta=cfg.beta,
                    mu=cfg.mu,
                    decay_lambda=cfg.decay_lambda,
                    runtime_seconds=run_res.runtime_seconds,
                    num_p_micro_clusters=int(run_res.extra["num_p_micro_clusters"]),
                    num_o_micro_clusters=int(run_res.extra["num_o_micro_clusters"]),
                    metrics=run_res.metrics,
                )
            )
    return entries


def generate_synthetic_stream_dataset(
    *,
    seed: int = 42,
    n_clusters: int = 5,
    points_per_cluster: int = 30,
    noise_points: int = 20,
    dim: int = 384,
    target_cluster_radius: float = 0.35,
) -> dict[str, Any]:
    """Generate a deterministic, seeded 384-dim L2-normalized stream dataset.

    Per-coordinate Gaussian perturbation is scaled by ``target_cluster_radius / sqrt(dim)``
    so the expected L2 perturbation norm stays well-calibrated (~``target_cluster_radius``)
    in high-dimensional spaces (e.g. 384-dim SBERT).
    """
    rng = np.random.default_rng(seed)
    per_coord_std = float(target_cluster_radius) / float(np.sqrt(dim))

    # Create well-separated unit prototypes in R^dim
    centers = rng.normal(0.0, 1.0, size=(n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    embeddings_list: list[np.ndarray] = []
    ref_labels: list[str] = []
    texts: list[str] = []
    timestamps: list[datetime] = []
    post_ids: list[str] = []

    base_time = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
    idx = 0

    for c in range(n_clusters):
        for j in range(points_per_cluster):
            vec = centers[c] + rng.normal(0.0, per_coord_std, size=dim)
            vec /= np.linalg.norm(vec)
            embeddings_list.append(vec)
            ref_labels.append(f"topic_group_{c}")
            texts.append(f"Synthetic post {j} discussing topic_group_{c} theme details.")
            # Spread over ~72 hours chronologically
            offset_hours = float(rng.uniform(0.0, 72.0))
            timestamps.append(base_time + timedelta(hours=offset_hours))
            post_ids.append(f"syn_{idx}")
            idx += 1

    for j in range(noise_points):
        vec = rng.normal(0.0, 1.0, size=dim)
        vec /= np.linalg.norm(vec)
        embeddings_list.append(vec)
        ref_labels.append("noise")
        texts.append(f"Random off-topic outlier post {j}.")
        offset_hours = float(rng.uniform(0.0, 72.0))
        timestamps.append(base_time + timedelta(hours=offset_hours))
        post_ids.append(f"syn_{idx}")
        idx += 1

    # Sort chronologically so stream order is deterministic and causal
    order = sorted(range(len(timestamps)), key=lambda i: (timestamps[i], i))
    emb_arr = np.vstack([embeddings_list[i] for i in order]).astype(np.float32)

    return {
        "embeddings": emb_arr,
        "timestamps": [timestamps[i] for i in order],
        "post_ids": [post_ids[i] for i in order],
        "reference_labels": [ref_labels[i] for i in order],
        "texts": [texts[i] for i in order],
    }


def run_full_evaluation_suite(
    embeddings: np.ndarray,
    timestamps: Sequence[Any],
    post_ids: Sequence[str],
    *,
    dataset_name: str = "dataset",
    seed: int = 42,
    denstream_config: DenStreamConfig | None = None,
    optics_params: Mapping[str, Any] | None = None,
    hdbscan_params: Mapping[str, Any] | None = None,
    param_sweep: Mapping[str, Sequence[float]] | None = None,
    reference_labels: Sequence[Any] | None = None,
    texts: Sequence[str] | None = None,
    platforms: Sequence[str] | None = None,
    trend_window: str | float = "6h",
    rubric_json_path: str | Path | None = None,
    rubric_md_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the complete reproducible evaluation and comparative experiment suite."""
    np.random.seed(seed)
    emb = _normalize_embeddings(embeddings)

    # 1. Comparative Clustering Experiments (DenStream primary vs OPTICS & HDBSCAN)
    ds_res, ds_labels = run_denstream_experiment(
        emb,
        timestamps,
        post_ids,
        config=denstream_config,
        reference_labels=reference_labels,
    )
    opt_kwargs = dict(optics_params or {})
    opt_res, _ = run_optics_experiment(
        emb, reference_labels=reference_labels, **opt_kwargs
    )
    hdb_kwargs = dict(hdbscan_params or {})
    hdb_res, _ = run_hdbscan_experiment(
        emb, reference_labels=reference_labels, **hdb_kwargs
    )

    # 2. DenStream Parameter Sensitivity Sweep
    sensitivity_entries = run_denstream_sensitivity_sweep(
        emb,
        timestamps,
        post_ids,
        base_config=denstream_config,
        param_sweep=param_sweep,
        reference_labels=reference_labels,
    )

    # 3. Strictly Chronological Trend Detection Benchmark Evaluation
    trend_bench: TrendEvalResult = evaluate_trend_detection_chronological(seed=seed)

    # 4. Chronological Trend Evaluation on DenStream-discovered topics for this stream
    resolved_ts, _ = _normalize_timestamps_chronological(timestamps)
    plat_list = (
        [str(p) for p in platforms]
        if platforms is not None
        else ["reddit"] * len(post_ids)
    )
    stream_records = [
        {
            "topic_id": f"denstream_topic_{lbl}" if lbl >= 0 else None,
            "timestamp": resolved_ts[i],
            "platform": plat_list[i],
            "post_id": str(post_ids[i]),
        }
        for i, lbl in enumerate(ds_labels)
    ]
    real_stream_trends = evaluate_real_stream_trends(
        stream_records, window=trend_window
    )

    # 5. Optional Human-Assessment Rubric Export
    rubric_summary: dict[str, Any] = {
        "criteria_count": len(HUMAN_RUBRIC_CRITERIA),
        "criteria": [c["criterion"] for c in HUMAN_RUBRIC_CRITERIA],
        "topics_exported": 0,
    }
    if texts is not None:
        rubric = export_human_assessment_rubric(
            emb,
            [f"denstream_topic_{lbl}" if lbl >= 0 else -1 for lbl in ds_labels],
            texts,
            post_ids=post_ids,
            output_json_path=rubric_json_path,
            output_md_path=rubric_md_path,
        )
        rubric_summary["topics_exported"] = rubric["total_topics_for_review"]
        if rubric_json_path is not None:
            rubric_summary["rubric_json_path"] = str(rubric_json_path)
        if rubric_md_path is not None:
            rubric_summary["rubric_md_path"] = str(rubric_md_path)

    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset_name,
            "seed": seed,
            "num_posts": int(emb.shape[0]),
            "embedding_dim": int(emb.shape[1]),
            "primary_algorithm": "DenStream",
            "algorithm_lock_policy": (
                "DenStream remains the primary streaming clustering algorithm; "
                "OPTICS and HDBSCAN are evaluated strictly as batch comparative baselines."
            ),
        },
        "comparative_clustering": [
            ds_res.to_dict(),
            opt_res.to_dict(),
            hdb_res.to_dict(),
        ],
        "denstream_sensitivity": [entry.to_dict() for entry in sensitivity_entries],
        "trend_detection_benchmark": trend_bench.to_dict(),
        "stream_trend_analysis": real_stream_trends,
        "human_assessment_rubric": rubric_summary,
    }


def _fmt_opt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def generate_evaluation_markdown(report: Mapping[str, Any]) -> str:
    """Format a structured evaluation report dictionary into Markdown."""
    meta = report["metadata"]
    comp = report["comparative_clustering"]
    sens = report["denstream_sensitivity"]
    tbench = report["trend_detection_benchmark"]
    stream_t = report["stream_trend_analysis"]
    rubric = report.get("human_assessment_rubric", {})

    lines: list[str] = [
        "# Evaluation & Comparative Experiments Report",
        "",
        f"- **Dataset:** `{meta['dataset_name']}` ({meta['num_posts']} posts, {meta['embedding_dim']}-dim L2-normalized embeddings)",
        f"- **Seed:** `{meta['seed']}`",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **Primary Algorithm (Algorithm-Lock Policy):** **{meta['primary_algorithm']}**",
        "",
        f"> {meta['algorithm_lock_policy']}",
        "",
        "---",
        "",
        "## 1. Comparative Clustering Experiments (DenStream vs. OPTICS & HDBSCAN)",
        "",
        "| Algorithm | Primary | Incremental Stream | Clusters (K) | Assigned | Noise % | Silhouette (Cosine) | Davies-Bouldin | Intra-Coherence (Weighted) | Inter-Cluster Dist | Ref ARI | Ref NMI | Runtime (s) |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in comp:
        m = row["metrics"]
        lines.append(
            f"| **{row['algorithm']}** "
            f"| {'Yes' if row['is_primary'] else 'No'} "
            f"| {'Yes' if row['supports_incremental_streaming'] else 'No (Batch)'} "
            f"| {m['num_clusters']} "
            f"| {m['assigned_posts']}/{m['total_posts']} "
            f"| {m['noise_proportion'] * 100:.1f}% "
            f"| {_fmt_opt(m['silhouette_cosine'])} "
            f"| {_fmt_opt(m['davies_bouldin'])} "
            f"| {_fmt_opt(m['intra_cluster_coherence_weighted'])} "
            f"| {_fmt_opt(m['inter_cluster_cosine_distance_mean'])} "
            f"| {_fmt_opt(m['reference_ari'])} "
            f"| {_fmt_opt(m['reference_nmi'])} "
            f"| {row['runtime_seconds']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Algorithm Suitability & Structural Notes",
            "",
        ]
    )
    for row in comp:
        sd = row["metrics"]["size_distribution"]
        extra_str = ""
        if row["algorithm"] == "DenStream":
            ex = row.get("extra", {})
            extra_str = (
                f" (`p-mc={ex.get('num_p_micro_clusters')}`, "
                f"`o-mc={ex.get('num_o_micro_clusters')}`, "
                f"`T_p={ex.get('pruning_period')}`)"
            )
        lines.append(
            f"- **{row['algorithm']}**{extra_str}: K={sd['num_clusters']}, "
            f"min/median/max size={sd['min_size']}/{sd['median_size']}/{sd['max_size']}, "
            f"largest share={sd['largest_cluster_share'] * 100:.1f}%, "
            f"size entropy={sd['size_entropy']:.3f}."
        )
        for note in row["metrics"].get("notes", []):
            lines.append(f"  - *{note}*")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. DenStream Parameter Sensitivity Analysis",
            "",
            "One-at-a-time sensitivity sweep over `epsilon`, `beta`, `mu`, and `lambda` (`decay_lambda`) on identical chronologically ordered 384-dim embeddings:",
            "",
            "| Swept Param | Value | p-MC | o-MC | Clusters (K) | Noise % | Silhouette (Cosine) | Davies-Bouldin | Coherence (Weighted) | Ref NMI | Runtime (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for entry in sens:
        m = entry["metrics"]
        lines.append(
            f"| `{entry['swept_param']}` "
            f"| {entry['param_value']} "
            f"| {entry['num_p_micro_clusters']} "
            f"| {entry['num_o_micro_clusters']} "
            f"| {m['num_clusters']} "
            f"| {m['noise_proportion'] * 100:.1f}% "
            f"| {_fmt_opt(m['silhouette_cosine'])} "
            f"| {_fmt_opt(m['davies_bouldin'])} "
            f"| {_fmt_opt(m['intra_cluster_coherence_weighted'])} "
            f"| {_fmt_opt(m['reference_nmi'])} "
            f"| {entry['runtime_seconds']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Strictly Chronological Trend Detection Evaluation",
            "",
            f"- **Evaluation Mode:** `{tbench['evaluation_mode']}` (zero random splitting; causal window-by-window stepping)",
            f"- **Total Scenarios:** `{tbench['total_scenarios']}`",
            "",
            "| Metric | Result |",
            "| :--- | ---: |",
            f"| Overall Scenario Pass Rate | {tbench['scenario_pass_rate'] * 100:.1f}% |",
            f"| Known Emerging Topic Recall | {tbench['emerging_recall'] * 100:.1f}% |",
            f"| Known Trending Surge Recall | {tbench['trending_recall'] * 100:.1f}% |",
            f"| Overall Positive Precision / Recall / F1 | {tbench['overall_positive_precision']:.3f} / {tbench['overall_positive_recall']:.3f} / {tbench['overall_positive_f1']:.3f} |",
            f"| Mean / Median / Max Detection Delay (windows) | {_fmt_opt(tbench['mean_detection_delay_windows'], 2)} / {_fmt_opt(tbench['median_detection_delay_windows'], 2)} / {tbench['max_detection_delay_windows']} |",
            f"| False Positive Rate (Noise, Spikes, Flat Topics) | {tbench['false_positive_rate'] * 100:.1f}% ({tbench['false_positive_count']}/{tbench['negative_scenario_count']}) |",
            f"| Sudden Surge Responsiveness Rate | {tbench['surge_responsiveness_rate'] * 100:.1f}% |",
            f"| Sudden Surge Change-Point Trigger Rate | {tbench['surge_change_point_rate'] * 100:.1f}% (mean peak Z={_fmt_opt(tbench['mean_surge_peak_z_score'], 2)}) |",
            f"| Temporary 1-Window Spike Rejection Rate | {tbench['temporary_spike_rejection_rate'] * 100:.1f}% |",
            f"| Temporary Spike vs. Sustained Growth F1 | {tbench['spike_vs_sustained_f1']:.3f} |",
            f"| Dormant Reactivation Distinction Accuracy (`Trending`, not `Emerging`) | {tbench['reactivation_distinction_accuracy'] * 100:.1f}% |",
            f"| Outlier Micro-Cluster Rejection Rate | {tbench['outlier_rejection_rate'] * 100:.1f}% |",
            f"| High-Volume Flat Topic Rejection Rate | {tbench['high_volume_flat_rejection_rate'] * 100:.1f}% |",
            "",
            "---",
            "",
            "## 4. Stream Chronological Trend Analysis",
            "",
            f"- **Window Size:** `{stream_t['window_hours']}h` | **Evaluated Topics:** `{stream_t['total_topics']}` | **Topics with Change-Points:** `{stream_t['topics_with_change_points']}`",
            f"- **State Distribution:** `{json.dumps(stream_t['state_distribution'])}`",
            "",
            "---",
            "",
            "## 5. Qualitative Human Assessment Protocol",
            "",
            f"- **Rubric Criteria ({rubric.get('criteria_count', 5)} dimensions, 1-5 Likert scale):** `{', '.join(rubric.get('criteria', []))}`",
            f"- **Topics Exported for Human Review:** `{rubric.get('topics_exported', 0)}`",
        ]
    )
    if rubric.get("rubric_json_path"):
        lines.append(f"- **Rubric Artifact:** `{rubric['rubric_json_path']}`")
    lines.append("")

    return "\n".join(lines)
