"""Quantitative and qualitative clustering evaluation utilities.

Covers Section 1 of ``.agent/08-evaluation-testing.md``:
- Silhouette score (cosine distance) on assigned non-noise posts
- Davies-Bouldin index
- Cluster size distribution & degeneracy checks (mega-clusters / fragmentation)
- Noise / outlier proportion
- Intra-cluster semantic coherence (exact pairwise cosine similarity + centroid cosine)
- Inter-cluster centroid separation
- Structured human-assessment rubric export (JSON & Markdown)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe_norms


def _is_noise_label(label: Any) -> bool:
    if label is None:
        return True
    if isinstance(label, (int, np.integer)):
        return int(label) < 0
    s = str(label).strip().lower()
    return s in {"", "-1", "noise", "outlier", "unassigned", "none"}


@dataclass
class ClusterSizeStats:
    """Distribution statistics for discovered cluster sizes."""

    num_clusters: int
    min_size: int
    max_size: int
    mean_size: float
    median_size: float
    std_size: float
    largest_cluster_share: float
    size_entropy: float
    has_degenerate_mega_cluster: bool
    has_excessive_fragmentation: bool
    per_cluster_sizes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_clusters": self.num_clusters,
            "min_size": self.min_size,
            "max_size": self.max_size,
            "mean_size": round(self.mean_size, 4),
            "median_size": round(self.median_size, 4),
            "std_size": round(self.std_size, 4),
            "largest_cluster_share": round(self.largest_cluster_share, 4),
            "size_entropy": round(self.size_entropy, 4),
            "has_degenerate_mega_cluster": self.has_degenerate_mega_cluster,
            "has_excessive_fragmentation": self.has_excessive_fragmentation,
            "per_cluster_sizes": dict(self.per_cluster_sizes),
        }


@dataclass
class ClusteringEvalResult:
    """Comprehensive clustering quality metrics (quantitative + structural)."""

    total_posts: int
    assigned_posts: int
    noise_posts: int
    noise_proportion: float
    num_clusters: int
    silhouette_cosine: float | None
    davies_bouldin: float | None
    intra_cluster_coherence_mean: float | None
    intra_cluster_coherence_weighted: float | None
    centroid_cosine_mean: float | None
    inter_cluster_cosine_distance_mean: float | None
    per_cluster_coherence: dict[str, float]
    size_distribution: ClusterSizeStats
    reference_ari: float | None = None
    reference_nmi: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None) -> float | None:
            return None if val is None else round(float(val), 4)

        return {
            "total_posts": self.total_posts,
            "assigned_posts": self.assigned_posts,
            "noise_posts": self.noise_posts,
            "noise_proportion": round(self.noise_proportion, 4),
            "num_clusters": self.num_clusters,
            "silhouette_cosine": _r(self.silhouette_cosine),
            "davies_bouldin": _r(self.davies_bouldin),
            "intra_cluster_coherence_mean": _r(self.intra_cluster_coherence_mean),
            "intra_cluster_coherence_weighted": _r(self.intra_cluster_coherence_weighted),
            "centroid_cosine_mean": _r(self.centroid_cosine_mean),
            "inter_cluster_cosine_distance_mean": _r(self.inter_cluster_cosine_distance_mean),
            "per_cluster_coherence": {
                k: round(v, 4) for k, v in self.per_cluster_coherence.items()
            },
            "size_distribution": self.size_distribution.to_dict(),
            "reference_ari": _r(self.reference_ari),
            "reference_nmi": _r(self.reference_nmi),
            "notes": list(self.notes),
        }


def compute_intra_cluster_coherence(
    normed_embeddings: np.ndarray,
    labels: Sequence[str],
) -> tuple[dict[str, float], float | None, float | None, float | None, float | None]:
    """Compute exact intra-cluster pairwise cosine coherence and centroid separation.

    For a cluster of ``m >= 2`` unit-norm vectors ``{u_1, ..., u_m}``, the exact
    mean pairwise cosine similarity is ``(||sum(u_i)||_2^2 - m) / (m * (m - 1))``.
    """
    indices_by_cluster: dict[str, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        indices_by_cluster[lbl].append(idx)

    per_cluster_pairwise: dict[str, float] = {}
    centroid_sims: list[float] = []
    weighted_sum = 0.0
    weighted_count = 0
    centroids: list[np.ndarray] = []

    for cid, idxs in sorted(indices_by_cluster.items()):
        sub = normed_embeddings[idxs]
        m = len(idxs)
        vec_sum = np.sum(sub, axis=0)
        sum_norm_sq = float(np.dot(vec_sum, vec_sum))
        c_norm = math.sqrt(max(sum_norm_sq, 1e-18))
        centroid = vec_sum / c_norm
        centroids.append(centroid)

        # Mean cosine to unit centroid
        c_sim = float(np.mean(sub @ centroid))
        centroid_sims.append(c_sim)

        if m >= 2:
            pairwise = (sum_norm_sq - m) / (m * (m - 1))
            pairwise = float(np.clip(pairwise, -1.0, 1.0))
            per_cluster_pairwise[cid] = pairwise
            weighted_sum += pairwise * m
            weighted_count += m
        else:
            per_cluster_pairwise[cid] = 1.0

    multi_vals = [
        per_cluster_pairwise[cid]
        for cid, idxs in indices_by_cluster.items()
        if len(idxs) >= 2
    ]
    unweighted_mean = float(np.mean(multi_vals)) if multi_vals else None
    weighted_mean = (weighted_sum / weighted_count) if weighted_count > 0 else None
    centroid_mean = float(np.mean(centroid_sims)) if centroid_sims else None

    # Inter-cluster mean pairwise cosine distance between cluster centroids
    if len(centroids) >= 2:
        c_mat = np.vstack(centroids)
        sim_mat = np.clip(c_mat @ c_mat.T, -1.0, 1.0)
        tri_u = sim_mat[np.triu_indices(len(centroids), k=1)]
        inter_dist = float(np.mean(1.0 - tri_u))
    else:
        inter_dist = None

    return (
        per_cluster_pairwise,
        unweighted_mean,
        weighted_mean,
        centroid_mean,
        inter_dist,
    )


def evaluate_clustering(
    embeddings: np.ndarray,
    labels: Sequence[Any],
    *,
    reference_labels: Sequence[Any] | None = None,
    mega_cluster_threshold: float = 0.70,
) -> ClusteringEvalResult:
    """Evaluate a clustering assignment over semantic embeddings.

    Parameters
    ----------
    embeddings:
        Array of shape ``(N, D)`` (e.g., 384-dim SBERT embeddings).
    labels:
        Sequence of length ``N``. Negative integers (``-1``), ``None``, or
        ``"noise"`` / ``"unassigned"`` are counted as noise/outliers.
    reference_labels:
        Optional reference category labels (e.g. subreddits) for diagnostic
        ARI / NMI computation on assigned posts.
    mega_cluster_threshold:
        Fraction of assigned posts in the single largest cluster above which
        ``has_degenerate_mega_cluster`` is flagged True.
    """
    emb = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float64))
    n = emb.shape[0]
    if len(labels) != n:
        raise ValueError(f"Length mismatch: {n} embeddings vs {len(labels)} labels")
    if reference_labels is not None and len(reference_labels) != n:
        raise ValueError(
            f"Length mismatch: {n} embeddings vs {len(reference_labels)} reference_labels"
        )

    notes: list[str] = []
    if n == 0:
        empty_stats = ClusterSizeStats(
            num_clusters=0,
            min_size=0,
            max_size=0,
            mean_size=0.0,
            median_size=0.0,
            std_size=0.0,
            largest_cluster_share=0.0,
            size_entropy=0.0,
            has_degenerate_mega_cluster=False,
            has_excessive_fragmentation=False,
            per_cluster_sizes={},
        )
        return ClusteringEvalResult(
            total_posts=0,
            assigned_posts=0,
            noise_posts=0,
            noise_proportion=0.0,
            num_clusters=0,
            silhouette_cosine=None,
            davies_bouldin=None,
            intra_cluster_coherence_mean=None,
            intra_cluster_coherence_weighted=None,
            centroid_cosine_mean=None,
            inter_cluster_cosine_distance_mean=None,
            per_cluster_coherence={},
            size_distribution=empty_stats,
            notes=["Empty dataset."],
        )

    assigned_indices: list[int] = []
    assigned_str_labels: list[str] = []
    for idx, lbl in enumerate(labels):
        if not _is_noise_label(lbl):
            assigned_indices.append(idx)
            assigned_str_labels.append(str(lbl))

    assigned_count = len(assigned_indices)
    noise_count = n - assigned_count
    noise_prop = noise_count / n

    counts = Counter(assigned_str_labels)
    num_clusters = len(counts)

    if num_clusters == 0:
        empty_stats = ClusterSizeStats(
            num_clusters=0,
            min_size=0,
            max_size=0,
            mean_size=0.0,
            median_size=0.0,
            std_size=0.0,
            largest_cluster_share=0.0,
            size_entropy=0.0,
            has_degenerate_mega_cluster=False,
            has_excessive_fragmentation=False,
            per_cluster_sizes={},
        )
        notes.append("All posts classified as noise/unassigned; internal metrics undefined.")
        return ClusteringEvalResult(
            total_posts=n,
            assigned_posts=0,
            noise_posts=noise_count,
            noise_proportion=noise_prop,
            num_clusters=0,
            silhouette_cosine=None,
            davies_bouldin=None,
            intra_cluster_coherence_mean=None,
            intra_cluster_coherence_weighted=None,
            centroid_cosine_mean=None,
            inter_cluster_cosine_distance_mean=None,
            per_cluster_coherence={},
            size_distribution=empty_stats,
            notes=notes,
        )

    sizes = np.array(list(counts.values()), dtype=np.float64)
    probs = sizes / np.sum(sizes)
    entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
    largest_share = float(np.max(sizes) / assigned_count)
    median_size = float(np.median(sizes))

    size_stats = ClusterSizeStats(
        num_clusters=num_clusters,
        min_size=int(np.min(sizes)),
        max_size=int(np.max(sizes)),
        mean_size=float(np.mean(sizes)),
        median_size=median_size,
        std_size=float(np.std(sizes, ddof=0)),
        largest_cluster_share=largest_share,
        size_entropy=entropy,
        has_degenerate_mega_cluster=(num_clusters >= 1 and largest_share > mega_cluster_threshold),
        has_excessive_fragmentation=(num_clusters > 20 and median_size <= 2.0),
        per_cluster_sizes=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    )

    assigned_emb = emb[assigned_indices]

    # Map string labels to compact integer IDs for sklearn metrics
    unique_lbls = sorted(counts.keys())
    lbl_to_int = {lbl: i for i, lbl in enumerate(unique_lbls)}
    int_labels = np.array([lbl_to_int[lbl] for lbl in assigned_str_labels], dtype=np.int64)

    sil: float | None = None
    dbi: float | None = None
    if num_clusters >= 2 and assigned_count > num_clusters:
        sil = float(silhouette_score(assigned_emb, int_labels, metric="cosine"))
        dbi = float(davies_bouldin_score(assigned_emb, int_labels))
    else:
        notes.append(
            f"Silhouette and Davies-Bouldin require >= 2 clusters and N_assigned > K "
            f"(got K={num_clusters}, N_assigned={assigned_count})."
        )

    (
        per_cluster_coh,
        coh_mean,
        coh_weighted,
        cent_mean,
        inter_dist,
    ) = compute_intra_cluster_coherence(assigned_emb, assigned_str_labels)

    ref_ari: float | None = None
    ref_nmi: float | None = None
    if reference_labels is not None and assigned_count >= 2:
        ref_subset = [str(reference_labels[i]) for i in assigned_indices]
        ref_ari = float(adjusted_rand_score(ref_subset, assigned_str_labels))
        ref_nmi = float(normalized_mutual_info_score(ref_subset, assigned_str_labels))

    if size_stats.has_degenerate_mega_cluster:
        notes.append(
            f"Warning: largest cluster contains {largest_share:.1%} of assigned posts."
        )
    if size_stats.has_excessive_fragmentation:
        notes.append(
            f"Warning: excessive micro-fragmentation (K={num_clusters}, median_size={median_size:.1f})."
        )

    return ClusteringEvalResult(
        total_posts=n,
        assigned_posts=assigned_count,
        noise_posts=noise_count,
        noise_proportion=noise_prop,
        num_clusters=num_clusters,
        silhouette_cosine=sil,
        davies_bouldin=dbi,
        intra_cluster_coherence_mean=coh_mean,
        intra_cluster_coherence_weighted=coh_weighted,
        centroid_cosine_mean=cent_mean,
        inter_cluster_cosine_distance_mean=inter_dist,
        per_cluster_coherence=per_cluster_coh,
        size_distribution=size_stats,
        reference_ari=ref_ari,
        reference_nmi=ref_nmi,
        notes=notes,
    )


HUMAN_RUBRIC_CRITERIA: list[dict[str, Any]] = [
    {
        "criterion": "semantic_coherence",
        "scale": "1-5",
        "description": "Do representative posts in this topic clearly belong to a single coherent theme?",
        "anchors": {
            "1": "Unrelated posts mixed randomly",
            "3": "Mostly related with noticeable off-topic contamination",
            "5": "Tightly cohesive discussion around one clear theme",
        },
    },
    {
        "criterion": "topic_distinctness",
        "scale": "1-5",
        "description": "Is this topic meaningfully distinct from other discovered topics (not a duplicate fragment)?",
        "anchors": {
            "1": "Duplicate fragment of another topic",
            "3": "Partially overlaps another topic",
            "5": "Clearly distinct thematic niche",
        },
    },
    {
        "criterion": "label_faithfulness",
        "scale": "1-5",
        "description": "Does the LLM-generated topic_name and description accurately reflect the representative posts without hallucination?",
        "anchors": {
            "1": "Misleading or hallucinated label",
            "3": "Broadly accurate but overly generic",
            "5": "Concise, accurate, and grounded in the posts",
        },
    },
    {
        "criterion": "keyword_relevance",
        "scale": "1-5",
        "description": "Are the KeyBERT keywords meaningful, topic-specific, and free of boilerplate noise?",
        "anchors": {
            "1": "Noisy/generic stopwords or irrelevant tokens",
            "3": "Mixed useful and generic terms",
            "5": "High-signal, discriminative topic phrases",
        },
    },
    {
        "criterion": "noise_isolation",
        "scale": "1-5",
        "description": "Are spam/outlier posts excluded from this topic's core representation?",
        "anchors": {
            "1": "Dominated by noise or single-post outliers",
            "3": "Minor noise present",
            "5": "Clean, genuine multi-post topic",
        },
    },
]


def export_human_assessment_rubric(
    embeddings: np.ndarray,
    labels: Sequence[Any],
    texts: Sequence[str],
    *,
    post_ids: Sequence[str] | None = None,
    topic_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    top_k_representative: int = 5,
    output_json_path: str | Path | None = None,
    output_md_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export a structured qualitative human-assessment rubric for discovered topics.

    Selects the ``top_k_representative`` posts closest to each cluster's centroid
    and attaches any available KeyBERT keywords and LLM topic labels alongside
    standardized 1-5 evaluation criteria.
    """
    emb = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float64))
    n = emb.shape[0]
    if len(labels) != n or len(texts) != n:
        raise ValueError("embeddings, labels, and texts must have equal length")

    pids = [str(p) for p in post_ids] if post_ids is not None else [str(i) for i in range(n)]
    meta_map = topic_metadata or {}

    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        if not _is_noise_label(lbl):
            grouped[str(lbl)].append(idx)

    topic_sheets: list[dict[str, Any]] = []
    for cid, idxs in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        sub = emb[idxs]
        centroid = np.sum(sub, axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-12:
            centroid = centroid / c_norm
        sims = sub @ centroid
        order = np.argsort(-sims)[:top_k_representative]

        rep_posts = [
            {
                "post_id": pids[idxs[int(pos)]],
                "cosine_to_centroid": round(float(sims[int(pos)]), 4),
                "text": str(texts[idxs[int(pos)]])[:400],
            }
            for pos in order
        ]
        t_meta = dict(meta_map.get(cid, {}))
        topic_sheets.append(
            {
                "topic_id": cid,
                "post_count": len(idxs),
                "topic_name": t_meta.get("topic_name", ""),
                "description": t_meta.get("description", ""),
                "keywords": list(t_meta.get("keywords", [])),
                "representative_posts": rep_posts,
                "human_scores": {c["criterion"]: None for c in HUMAN_RUBRIC_CRITERIA},
                "reviewer_notes": "",
            }
        )

    rubric = {
        "protocol_version": "1.0",
        "instructions": (
            "Independently score each discovered topic on the five 1-5 rubric criteria "
            "using the representative posts, KeyBERT keywords, and LLM topic label. "
            "Compute inter-annotator agreement (e.g., Krippendorff's alpha) when >= 2 "
            "reviewers score the same rubric."
        ),
        "criteria": HUMAN_RUBRIC_CRITERIA,
        "total_topics_for_review": len(topic_sheets),
        "topics": topic_sheets,
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rubric, indent=2, ensure_ascii=False), encoding="utf-8")

    if output_md_path is not None:
        md_lines = [
            "# Human Assessment Rubric for Discovered Topics",
            "",
            rubric["instructions"],
            "",
            "## Scoring Criteria (1-5 Scale)",
            "",
            "| Criterion | Scale | Description |",
            "| :--- | :---: | :--- |",
        ]
        for c in HUMAN_RUBRIC_CRITERIA:
            md_lines.append(f"| `{c['criterion']}` | {c['scale']} | {c['description']} |")
        md_lines.append("")
        md_lines.append(f"## Topics to Review ({len(topic_sheets)})")
        md_lines.append("")
        for sheet in topic_sheets:
            title = sheet["topic_name"] or sheet["topic_id"]
            md_lines.append(f"### {sheet['topic_id']} — {title} ({sheet['post_count']} posts)")
            if sheet["description"]:
                md_lines.append(f"- **Description:** {sheet['description']}")
            if sheet["keywords"]:
                md_lines.append(f"- **Keywords:** {', '.join(sheet['keywords'])}")
            md_lines.append("- **Representative Posts:**")
            for rp in sheet["representative_posts"]:
                clean_snip = rp["text"].replace("\n", " ").replace("\r", " ")
                md_lines.append(
                    f"  - `[{rp['post_id']}]` (cos={rp['cosine_to_centroid']:.3f}): {clean_snip}"
                )
            md_lines.append(
                "- **Scores (1-5):** Coherence: `[ ]` | Distinctness: `[ ]` | "
                "Label Faithfulness: `[ ]` | Keywords: `[ ]` | Noise Isolation: `[ ]`"
            )
            md_lines.append("")

        out_md = Path(output_md_path)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(md_lines), encoding="utf-8")

    return rubric
