"""Offline macro-clustering over DenStream p-micro-clusters.

Implements Mechanism 8 of DenStream (Cao et al., 2006, Section 3.4):
- Operates EXCLUSIVELY on potential micro-clusters (p-micro-clusters).
- Outlier micro-clusters (o-micro-clusters) are never included in macro-clusters.
- Applies DBSCAN-style density-reachability over p-micro-cluster centers & weights.
- Produces EPHEMERAL macro-cluster IDs (NOT persistent topic IDs; persistent identity
  is managed separately in ``src/tracking/``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from src.clustering.micro_cluster import (
    MicroCluster,
    normalize_vector,
    stream_time_to_datetime,
    to_stream_time,
)
from src.schemas import MacroCluster


@dataclass
class EphemeralMacroCluster:
    """An ephemeral topic candidate discovered by a single DenStream offline pass.

    ``macro_cluster_id`` is strictly ephemeral to the pass that created it and must
    be matched by ``src/tracking/`` to obtain a ``persistent_topic_id``.
    """

    macro_cluster_id: str
    p_micro_cluster_ids: list[str]
    post_ids: list[str]
    centroid: np.ndarray
    total_weight: float
    post_count: int
    created_at: float
    pass_id: int = 0
    avg_mc_radius: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "macro_cluster_id": self.macro_cluster_id,
            "p_micro_cluster_ids": list(self.p_micro_cluster_ids),
            "post_ids": list(self.post_ids),
            "centroid": self.centroid.tolist(),
            "total_weight": float(self.total_weight),
            "post_count": int(self.post_count),
            "created_at": float(self.created_at),
            "pass_id": int(self.pass_id),
            "avg_mc_radius": float(self.avg_mc_radius),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EphemeralMacroCluster":
        return cls(
            macro_cluster_id=str(data["macro_cluster_id"]),
            p_micro_cluster_ids=list(data["p_micro_cluster_ids"]),
            post_ids=list(data["post_ids"]),
            centroid=np.asarray(data["centroid"], dtype=np.float64),
            total_weight=float(data["total_weight"]),
            post_count=int(data["post_count"]),
            created_at=float(data["created_at"]),
            pass_id=int(data.get("pass_id", 0)),
            avg_mc_radius=float(data.get("avg_mc_radius", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )

    def to_schema(self, time_unit_seconds: float = 3600.0) -> MacroCluster:
        """Convert to canonical ``src.schemas.MacroCluster``."""
        meta = dict(self.metadata)
        meta.setdefault("pass_id", self.pass_id)
        meta.setdefault("avg_mc_radius", self.avg_mc_radius)
        meta.setdefault("created_stream_time", self.created_at)
        return MacroCluster(
            macro_cluster_id=self.macro_cluster_id,
            micro_cluster_ids=list(self.p_micro_cluster_ids),
            post_ids=list(self.post_ids),
            centroid=self.centroid.tolist(),
            total_weight=float(self.total_weight),
            post_count=int(self.post_count),
            created_at=stream_time_to_datetime(self.created_at, time_unit_seconds),
            keywords=list(meta.get("keywords", [])),
            metadata=meta,
        )

    @classmethod
    def from_schema(
        cls, macro: MacroCluster, time_unit_seconds: float = 3600.0
    ) -> "EphemeralMacroCluster":
        """Construct from a canonical ``src.schemas.MacroCluster``."""
        meta = dict(macro.metadata or {})
        if macro.keywords and "keywords" not in meta:
            meta["keywords"] = list(macro.keywords)
        created_stream = float(
            meta.get(
                "created_stream_time",
                to_stream_time(macro.created_at, time_unit_seconds=time_unit_seconds),
            )
        )
        return cls(
            macro_cluster_id=macro.macro_cluster_id,
            p_micro_cluster_ids=list(macro.micro_cluster_ids),
            post_ids=list(macro.post_ids),
            centroid=np.asarray(macro.centroid, dtype=np.float64),
            total_weight=float(macro.total_weight),
            post_count=int(macro.post_count or len(macro.post_ids)),
            created_at=created_stream,
            pass_id=int(meta.get("pass_id", 0)),
            avg_mc_radius=float(meta.get("avg_mc_radius", 0.0)),
            metadata=meta,
        )


def _pairwise_distances(centers: np.ndarray, metric: str) -> np.ndarray:
    """Compute (M, M) pairwise distance matrix between p-micro-cluster centers."""
    m = centers.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64)

    if metric in ("euclidean", "euclidean_l2_normalized"):
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        return np.linalg.norm(diff, axis=-1)

    if metric == "cosine":
        norms = np.linalg.norm(centers, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        unit = centers / safe_norms
        sim = np.clip(unit @ unit.T, -1.0, 1.0)
        dist = 1.0 - sim
        np.fill_diagonal(dist, 0.0)
        return dist

    raise ValueError(f"Unsupported distance metric '{metric}'; expected 'euclidean' or 'cosine'")


def run_macro_clustering(
    p_micro_clusters: Sequence[MicroCluster],
    current_time: float,
    epsilon: float,
    mu: float,
    *,
    decay_lambda: float = 0.01,
    macro_epsilon_factor: float = 1.4,
    distance_metric: str = "euclidean",
    macro_min_weight: Optional[float] = None,
    macro_min_p_clusters: int = 1,
    strict_core_mc: bool = False,
    normalize_centers: bool = True,
    pass_id: int = 0,
) -> list[EphemeralMacroCluster]:
    """Run DBSCAN-style density-reachability macro-clustering over p-micro-clusters.

    Two p-micro-clusters ``c_p`` and ``c_q`` are directly density-reachable neighbors if
    ``dist(center_p, center_q) <= macro_epsilon_factor * epsilon``.

    High-dimensional L2-normalized embedding adaptation:
    On 384-dim unit-sphere SBERT embeddings, raw mean centers ``CF1 / w`` shrink inside
    the sphere with norm ``sqrt(1 - r^2)``, artificially collapsing Euclidean distance
    between orthogonal micro-clusters. Setting ``normalize_centers=True`` (default)
    projects each p-micro-cluster center onto the unit hypersphere (``unit_center``) so
    chordal Euclidean distance ``sqrt(2(1 - cos(u, v)))`` preserves exact angular separation.

    A p-micro-cluster ``c_p`` is a core micro-cluster when:
    - ``strict_core_mc=True``: ``w_p >= min_weight`` (strict Cao et al. single-mc core), OR
    - ``strict_core_mc=False`` (default): neighborhood weight
      ``sum_{q in N(p)} w_q >= min_weight`` (weighted DBSCAN generalization, which
      strictly includes all single-mc cores ``w_p >= min_weight``).
    """
    # Enforce methodological constraint: o-micro-clusters must NEVER enter macro-clustering
    potentials = [mc for mc in p_micro_clusters if mc.mc_type == "potential"]
    if not potentials:
        return []

    t_now = float(current_time)
    weights = np.array(
        [mc.decayed_weight(t_now, decay_lambda=decay_lambda) for mc in potentials],
        dtype=np.float64,
    )

    # Filter out any completely decayed micro-clusters
    active_indices = [i for i, w in enumerate(weights) if w > 0.0]
    if not active_indices:
        return []

    potentials = [potentials[i] for i in active_indices]
    weights = weights[active_indices]
    n_mc = len(potentials)

    if normalize_centers:
        centers = np.vstack([mc.unit_center for mc in potentials])
    else:
        centers = np.vstack([mc.center for mc in potentials])
    dist_matrix = _pairwise_distances(centers, metric=distance_metric)

    macro_eps = float(macro_epsilon_factor) * float(epsilon)
    min_weight = float(mu if macro_min_weight is None else macro_min_weight)

    # Build density-reachability adjacency list: dist(c_i, c_j) <= macro_eps
    neighbors: list[list[int]] = []
    for i in range(n_mc):
        nbrs = [j for j in range(n_mc) if dist_matrix[i, j] <= macro_eps]
        neighbors.append(nbrs)

    # Identify core p-micro-clusters
    is_core: list[bool] = []
    for i in range(n_mc):
        if strict_core_mc:
            core = bool(weights[i] >= min_weight)
        else:
            nbr_weight = float(np.sum(weights[neighbors[i]]))
            core = bool(nbr_weight >= min_weight)
        is_core.append(core)

    # Standard DBSCAN expansion over p-micro-clusters
    labels = [-1] * n_mc
    cluster_idx = 0

    for i in range(n_mc):
        if labels[i] != -1 or not is_core[i]:
            continue

        labels[i] = cluster_idx
        queue: deque[int] = deque(neighbors[i])
        while queue:
            j = queue.popleft()
            if labels[j] == -1:
                labels[j] = cluster_idx
                if is_core[j]:
                    for k in neighbors[j]:
                        if labels[k] == -1:
                            queue.append(k)
        cluster_idx += 1

    # Assemble EphemeralMacroCluster objects
    macro_clusters: list[EphemeralMacroCluster] = []
    for cid in range(cluster_idx):
        member_indices = [i for i, lbl in enumerate(labels) if lbl == cid]
        if len(member_indices) < macro_min_p_clusters:
            continue

        member_mcs = [potentials[i] for i in member_indices]
        member_weights = weights[member_indices]
        total_w = float(np.sum(member_weights))

        # Weighted centroid of constituent p-micro-cluster centers, L2-normalized
        weighted_sum = np.zeros(member_mcs[0].dim, dtype=np.float64)
        for mc, w in zip(member_mcs, member_weights):
            weighted_sum += w * mc.center
        centroid = normalize_vector(weighted_sum)

        # Deterministic deduplicated post_id union preserving order
        seen_posts: set[str] = set()
        post_ids: list[str] = []
        for mc in member_mcs:
            for pid in mc.post_ids:
                if pid not in seen_posts:
                    seen_posts.add(pid)
                    post_ids.append(pid)

        avg_radius = float(np.mean([mc.radius for mc in member_mcs]))
        macro_id = f"macro_{pass_id}_{len(macro_clusters)}"
        macro_clusters.append(
            EphemeralMacroCluster(
                macro_cluster_id=macro_id,
                p_micro_cluster_ids=[mc.mc_id for mc in member_mcs],
                post_ids=post_ids,
                centroid=centroid,
                total_weight=total_w,
                post_count=len(post_ids),
                created_at=t_now,
                pass_id=pass_id,
                avg_mc_radius=avg_radius,
                metadata={
                    "num_p_micro_clusters": len(member_mcs),
                    "macro_epsilon": macro_eps,
                    "min_weight": min_weight,
                },
            )
        )

    return macro_clusters
