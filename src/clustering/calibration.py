"""Real-data calibration & verification runner for DenStream + TopicTracker.

Processes ``data/posts.csv`` + ``artifacts/posts_embeddings.npz`` in strict chronological
stream order using faithful incremental DenStream and persistent TopicTracker, evaluates
calibrated 384-dim L2-normalized SBERT hyperparameters, verifies mid-stream restart
recovery, and exports:
- ``artifacts/topic_assignments.json`` (consumed by ``scripts/colab_keybert.py``)
- ``artifacts/denstream_calibration_report.json`` (recommended config values + metrics)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.clustering.denstream import DenStream, DenStreamConfig
from src.preprocessing import PreprocessingPipeline
from src.tracking.evolution import TopicTracker
from src.tracking.matcher import TrackerConfig

DEFAULT_DATA_PATH = Path("data/posts.csv")
DEFAULT_EMBEDDINGS_PATH = Path("artifacts/posts_embeddings.npz")
DEFAULT_ASSIGNMENTS_OUT = Path("artifacts/topic_assignments.json")
DEFAULT_REPORT_OUT = Path("artifacts/denstream_calibration_report.json")


def _cosine_silhouette(embeddings: np.ndarray, labels: list[int]) -> float:
    """Compute exact cosine silhouette score without requiring optional sklearn."""
    n = len(labels)
    unique = sorted(set(labels))
    if n < 3 or len(unique) < 2:
        return 0.0

    # Unit-normalized embeddings -> cosine distance = 1 - dot
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings / np.where(norms > 0.0, norms, 1.0)
    dist = np.clip(1.0 - (unit @ unit.T), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    label_arr = np.asarray(labels)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        own = label_arr == label_arr[i]
        own_count = int(np.sum(own)) - 1
        a_i = float(np.sum(dist[i, own])) / own_count if own_count > 0 else 0.0
        b_i = float("inf")
        for lbl in unique:
            if lbl == label_arr[i]:
                continue
            other = label_arr == lbl
            mean_d = float(np.mean(dist[i, other]))
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0.0 else 0.0
    return float(np.mean(scores))


def run_calibration(
    data_path: Path = DEFAULT_DATA_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    assignments_out: Path = DEFAULT_ASSIGNMENTS_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    *,
    macro_cluster_interval: int = 100,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Run chronological DenStream + TopicTracker calibration on the real 500-post dataset."""
    pipe = PreprocessingPipeline()
    posts = pipe.process_csv(data_path)
    posts.sort(key=lambda p: p.timestamp)

    with np.load(embeddings_path, allow_pickle=False) as npz:
        emb_map = {
            str(pid): npz["embeddings"][i].astype(np.float64)
            for i, pid in enumerate(npz["post_ids"])
        }
        sub_map = {
            str(pid): str(npz["subreddits"][i])
            for i, pid in enumerate(npz["post_ids"])
        }

    # Recommended calibrated configuration for 384-dim L2-normalized SBERT embeddings
    # on a ~37-day social stream (keeping beta * mu = 2.0 > 1.0 so single outlier
    # posts never auto-promote to p-micro-clusters).
    denstream_cfg = DenStreamConfig(
        epsilon=0.74,
        beta=0.4,
        mu=5.0,
        decay_lambda=0.002,
        dim=384,
        time_unit_seconds=3600.0,
        init_points=40,
        macro_epsilon_factor=1.32,
        macro_min_weight=4.0,
        distance_metric="euclidean_l2_normalized",
        normalize_inputs=True,
    )
    tracker_cfg = TrackerConfig(
        continuation_threshold=0.70,
        split_merge_threshold=0.55,
        dormant_reactivation_threshold=0.65,
        centroid_weight=0.60,
        keyword_weight=0.15,
        composition_weight=0.15,
        temporal_weight=0.10,
        max_temporal_gap_hours=168.0,
        dormant_inactivity_hours=72.0,
        min_new_topic_posts=3,
    )

    ds = DenStream(denstream_cfg)
    tracker = TopicTracker(tracker_cfg)
    pass_summaries: list[dict[str, Any]] = []

    for idx, post in enumerate(posts, start=1):
        vec = emb_map[post.source_id]
        ds.partial_fit(vec, post.timestamp, post_id=post.post_id)

        if idx % macro_cluster_interval == 0 or idx == len(posts):
            macros = ds.macro_cluster_schemas(current_time=post.timestamp)
            res = tracker.update(macros, current_time=post.timestamp)
            pass_summaries.append(
                {
                    "processed_posts": idx,
                    "timestamp": post.timestamp.isoformat(),
                    "p_micro_clusters": len(ds.p_micro_clusters),
                    "o_micro_clusters": len(ds.o_micro_clusters),
                    "macro_clusters": len(macros),
                    "new_topics": len(res.new_topic_ids),
                    "continued_topics": len(res.continued_topic_ids),
                    "reactivated_topics": len(res.reactivated_topic_ids),
                    "split_events": len(res.split_events),
                    "merge_events": len(res.merge_events),
                    "marked_dormant": len(res.marked_dormant_topic_ids),
                }
            )

    # Verify exact mid-stream crash/restart recovery at midpoint (250 posts)
    mid = len(posts) // 2
    ds_r1 = DenStream(denstream_cfg)
    for post in posts[:mid]:
        ds_r1.partial_fit(emb_map[post.source_id], post.timestamp, post_id=post.post_id)
    ds_r2 = DenStream.from_state(json.loads(json.dumps(ds_r1.get_state())))
    for post in posts[mid:]:
        ds_r2.partial_fit(emb_map[post.source_id], post.timestamp, post_id=post.post_id)

    restart_exact_match = (
        len(ds_r2.p_micro_clusters) == len(ds.p_micro_clusters)
        and len(ds_r2.o_micro_clusters) == len(ds.o_micro_clusters)
        and all(
            a.mc_id == b.mc_id and a.post_ids == b.post_ids and abs(a.weight - b.weight) < 1e-10
            for a, b in zip(ds.p_micro_clusters, ds_r2.p_micro_clusters)
        )
    )

    # Evaluate final active persistent topics (non-archived)
    all_topics = tracker.get_all_topics()
    active_topics = [
        t for t in all_topics if not t.metadata.get("archived_lineage", False)
    ]
    active_topics.sort(key=lambda t: t.post_count, reverse=True)

    pid_to_emb = {p.post_id: emb_map[p.source_id] for p in posts}
    pid_to_sub = {p.post_id: sub_map[p.source_id] for p in posts}
    pid_to_text = {p.post_id: p.clean_text for p in posts}

    eval_embs: list[np.ndarray] = []
    eval_labels: list[int] = []
    covered_pids: set[str] = set()
    purity_num = 0.0
    purity_den = 0
    topic_entries: list[dict[str, Any]] = []

    for t_idx, topic in enumerate(active_topics):
        sub_dist: dict[str, int] = {}
        for pid in topic.post_ids:
            sr = pid_to_sub.get(pid, "unknown")
            sub_dist[sr] = sub_dist.get(sr, 0) + 1
            if pid not in covered_pids and pid in pid_to_emb:
                covered_pids.add(pid)
                eval_embs.append(pid_to_emb[pid])
                eval_labels.append(t_idx)
        dominant_sub = max(sub_dist, key=lambda k: sub_dist[k]) if sub_dist else "unknown"
        purity = (sub_dist[dominant_sub] / len(topic.post_ids)) if topic.post_ids else 0.0
        purity_num += purity * len(topic.post_ids)
        purity_den += len(topic.post_ids)

        topic_entries.append(
            {
                "topic_id": topic.topic_id,
                "post_count": len(topic.post_ids),
                "post_ids": list(topic.post_ids),
                "micro_cluster_ids": list(topic.micro_cluster_ids),
                "centroid": [round(float(x), 6) for x in topic.representative_embedding],
                "first_seen": topic.first_seen.isoformat(),
                "last_seen": topic.last_seen.isoformat(),
                "current_status": topic.current_status.value,
                "dominant_subreddit": dominant_sub,
                "subreddit_purity": round(purity, 4),
                "subreddit_distribution": sub_dist,
                "sample_posts": [pid_to_text[pid] for pid in topic.post_ids[:3] if pid in pid_to_text],
                "metadata": topic.metadata,
            }
        )

    weighted_purity = purity_num / purity_den if purity_den else 0.0
    cosine_sil = _cosine_silhouette(np.vstack(eval_embs), eval_labels) if eval_embs else 0.0
    coverage = len(covered_pids) / len(posts) if posts else 0.0

    # Calibration sweep table documenting parameter sensitivity on 384-dim unit vectors
    sweep_rows: list[dict[str, Any]] = []
    for eps, mf, mw in [
        (0.68, 1.45, 3.0),
        (0.72, 1.35, 4.0),
        (0.74, 1.28, 4.0),
        (0.74, 1.32, 4.0),
        (0.74, 1.32, 5.0),
        (0.75, 1.30, 4.0),
    ]:
        s_cfg = DenStreamConfig(
            epsilon=eps,
            beta=0.4,
            mu=5.0,
            decay_lambda=0.002,
            init_points=40,
            macro_epsilon_factor=mf,
            macro_min_weight=mw,
        )
        s_ds = DenStream(s_cfg)
        for post in posts:
            s_ds.partial_fit(emb_map[post.source_id], post.timestamp, post_id=post.post_id)
        s_macros = s_ds.macro_cluster()
        s_embs, s_lbls, s_seen = [], [], set()
        s_pnum, s_pden = 0.0, 0
        s_doms: set[str] = set()
        for mi, m in enumerate(s_macros):
            sd: dict[str, int] = {}
            for pid in m.post_ids:
                sr = pid_to_sub.get(pid, "unknown")
                sd[sr] = sd.get(sr, 0) + 1
                if pid not in s_seen and pid in pid_to_emb:
                    s_seen.add(pid)
                    s_embs.append(pid_to_emb[pid])
                    s_lbls.append(mi)
            dom = max(sd, key=lambda k: sd[k]) if sd else "unknown"
            s_doms.add(dom)
            s_pnum += sd.get(dom, 0)
            s_pden += len(m.post_ids)
        sweep_rows.append(
            {
                "epsilon": eps,
                "macro_epsilon_factor": mf,
                "macro_min_weight": mw,
                "p_micro_clusters": len(s_ds.p_micro_clusters),
                "o_micro_clusters": len(s_ds.o_micro_clusters),
                "macro_clusters": len(s_macros),
                "subreddits_represented": len(s_doms),
                "coverage": round(len(s_seen) / len(posts), 4),
                "weighted_subreddit_purity": round(s_pnum / s_pden, 4) if s_pden else 0.0,
                "cosine_silhouette": round(
                    _cosine_silhouette(np.vstack(s_embs), s_lbls), 4
                )
                if s_embs
                else 0.0,
            }
        )

    assignments_payload = {
        "source_dataset": str(data_path),
        "source_embeddings": str(embeddings_path),
        "total_posts": len(posts),
        "assigned_posts": len(covered_pids),
        "outlier_or_unassigned_posts": len(posts) - len(covered_pids),
        "num_active_topics": len(topic_entries),
        "num_total_persistent_topics": len(all_topics),
        "recommended_denstream_config": {
            "epsilon": denstream_cfg.epsilon,
            "beta": denstream_cfg.beta,
            "mu": denstream_cfg.mu,
            "lambda_decay": denstream_cfg.decay_lambda,
            "time_unit": "hours",
            "init_buffer_size": denstream_cfg.init_points,
            "macro_cluster_interval": macro_cluster_interval,
            "macro_eps_multiplier": denstream_cfg.macro_epsilon_factor,
            "macro_min_weight": denstream_cfg.macro_min_weight,
            "distance_metric": denstream_cfg.distance_metric,
            "note": "beta * mu = 2.0 > 1.0 prevents single-post o-micro-clusters from auto-promoting; unit-center normalization in offline macro-clustering prevents high-dimensional hypersphere collapse.",
        },
        "recommended_tracking_config": tracker_cfg.to_dict(),
        "topics": topic_entries,
        "evolution_events": [ev.model_dump(mode="json") for ev in tracker.evolution_history],
    }

    report_payload = {
        "dataset": {
            "path": str(data_path),
            "embeddings_path": str(embeddings_path),
            "num_posts": len(posts),
            "earliest_timestamp": posts[0].timestamp.isoformat(),
            "latest_timestamp": posts[-1].timestamp.isoformat(),
            "span_hours": round(
                (posts[-1].timestamp - posts[0].timestamp).total_seconds() / 3600.0, 2
            ),
        },
        "recommended_denstream_config": assignments_payload["recommended_denstream_config"],
        "recommended_tracking_config": tracker_cfg.to_dict(),
        "final_metrics": {
            "p_micro_clusters": len(ds.p_micro_clusters),
            "o_micro_clusters": len(ds.o_micro_clusters),
            "active_topics": len(topic_entries),
            "total_persistent_topics": len(all_topics),
            "assigned_posts": len(covered_pids),
            "coverage": round(coverage, 4),
            "noise_proportion": round(1.0 - coverage, 4),
            "weighted_subreddit_purity": round(weighted_purity, 4),
            "cosine_silhouette": round(cosine_sil, 4),
            "total_evolution_events": len(tracker.evolution_history),
            "continuation_events": sum(
                1 for e in tracker.evolution_history if e.relationship_type.value == "continuation"
            ),
            "split_events": sum(
                1 for e in tracker.evolution_history if e.relationship_type.value == "split"
            ),
            "merge_events": sum(
                1 for e in tracker.evolution_history if e.relationship_type.value == "merge"
            ),
            "midstream_restart_exact_match": restart_exact_match,
        },
        "chronological_passes": pass_summaries,
        "calibration_sweep": sweep_rows,
    }

    if write_artifacts:
        assignments_out.parent.mkdir(parents=True, exist_ok=True)
        assignments_out.write_text(
            json.dumps(assignments_payload, indent=2), encoding="utf-8"
        )
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return report_payload


if __name__ == "__main__":
    report = run_calibration()
    print(json.dumps(report["final_metrics"], indent=2))
