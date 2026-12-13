"""Faithful incremental DenStream implementation for 384-dim SBERT embedding streams.

Implements Cao, Ester, Qian & Zhou (2006) "Density-Based Clustering over an Evolving
Data Stream with Noise" adapted cleanly for high-dimensional L2-normalized embeddings:

1. Potential micro-clusters (p-micro-clusters)
2. Outlier micro-clusters (o-micro-clusters)
3. Exact exponential temporal decay: ``2 ** (-lambda * delta_t)``
4. Warm-up initialization from initial stream buffer (producing strictly radius-bounded
   p-micro-clusters and o-micro-clusters)
5. Online incremental merging (nearest p-mc if radius <= eps, else nearest o-mc if
   radius <= eps, else create new o-mc)
6. Promotion: o-mc -> p-mc when decayed weight >= beta * mu
7. Periodic pruning: remove p-mc with weight < beta * mu, remove stale o-mc using
   DenStream's expected lifespan threshold ``xi(t_c, t_0)``
8. Periodic / on-demand offline macro-clustering over p-micro-clusters only

State serialization (``get_state()`` / ``load_state()``) enables exact crash and
restart recovery without re-clustering from scratch.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np

from src.clustering.macro_cluster import EphemeralMacroCluster, run_macro_clustering
from src.clustering.micro_cluster import (
    MicroCluster,
    TimestampLike,
    normalize_vector,
    to_stream_time,
)
from src.config import DenStreamConfig as AppDenStreamConfig
from src.schemas import EmbeddedPost, MacroCluster, MicroClusterState

logger = logging.getLogger(__name__)

InsertAction = Literal["buffered", "merged_p", "merged_o", "promoted_to_p", "created_o"]

_TIME_UNIT_MAP = {
    "seconds": 1.0,
    "hours": 3600.0,
    "days": 86400.0,
}


@dataclass
class DenStreamConfig:
    """Configuration parameters for DenStream on 384-dim SBERT embeddings.

    Parameters
    ----------
    epsilon:
        Maximum micro-cluster radius. For L2-normalized 384-dim SBERT embeddings,
        ``r = sqrt(1 - ||c||_2^2)``; typical well-calibrated values lie in ``[0.45, 0.72]``.
    beta:
        Outlier weight fraction in ``(0, 1]``. Promotion/demotion threshold is ``beta * mu``.
    mu:
        Minimum weight for a core micro-cluster / macro-cluster density threshold.
    decay_lambda:
        Exponential temporal decay rate ``lambda`` in ``2 ** (-lambda * delta_t)``.
        With ``time_unit_seconds=3600.0`` (hours), ``lambda=0.01`` gives a half-life
        of 100 hours (~4.2 days); ``lambda=0.02`` gives 50 hours (~2.1 days).
    dim:
        Embedding dimensionality (384 for ``all-MiniLM-L6-v2``).
    time_unit_seconds:
        Number of seconds per stream clock unit when datetime/ISO timestamps are passed.
        Default ``3600.0`` (hours).
    init_points:
        Number of initial stream points buffered for warm-up initialization. Set ``0``
        for immediate pure-online start without buffering.
    pruning_interval:
        Optional override for pruning period ``T_p`` in stream time units. When ``None``,
        computed automatically using Cao et al. (2006) formula
        ``ceil((1 / lambda) * log2((beta * mu) / (beta * mu - 1)))``.
    o_mc_grace_period:
        Minimum age (in stream time units) before an o-micro-cluster is evaluated
        against ``xi(t_c, t_0)`` during pruning. When ``None``, defaults to ``T_p`` so
        newly created o-micro-clusters receive one full pruning period to accumulate
        posts on asynchronous social streams. Set ``0.0`` for strict immediate checks.
    macro_epsilon_factor:
        Multiplier applied to ``epsilon`` for density-reachability between p-micro-clusters
        during offline macro-clustering (Cao et al. default is ``2.0``).
    macro_min_weight:
        Minimum weight threshold for core p-micro-clusters during offline macro-clustering.
        Defaults to ``mu`` when ``None``.
    macro_min_p_clusters:
        Minimum number of p-micro-clusters required to emit an ``EphemeralMacroCluster``.
    strict_core_mc:
        If ``True``, requires individual p-mc weight ``>= macro_min_weight``; if ``False``
        (default), uses neighborhood weight ``>= macro_min_weight`` (weighted DBSCAN).
    distance_metric:
        ``"euclidean"`` (exact match to CF1/CF2 radius on L2-normalized vectors) or ``"cosine"``.
    normalize_inputs:
        Whether to L2-normalize incoming embeddings before insertion (recommended ``True``).
    """

    epsilon: float = 0.74
    beta: float = 0.4
    mu: float = 5.0
    decay_lambda: float = 0.002
    dim: int = 384
    time_unit_seconds: float = 3600.0
    init_points: int = 40
    pruning_interval: Optional[float] = None
    o_mc_grace_period: Optional[float] = None
    macro_epsilon_factor: float = 1.32
    macro_min_weight: Optional[float] = 4.0
    macro_min_p_clusters: int = 1
    strict_core_mc: bool = False
    distance_metric: str = "euclidean_l2_normalized"
    normalize_inputs: bool = True

    def __post_init__(self) -> None:
        if self.epsilon <= 0.0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if not (0.0 < self.beta <= 1.0):
            raise ValueError(f"beta must be in (0, 1], got {self.beta}")
        if self.mu <= 0.0:
            raise ValueError(f"mu must be > 0, got {self.mu}")
        if self.decay_lambda < 0.0:
            raise ValueError(f"decay_lambda must be >= 0, got {self.decay_lambda}")
        if self.dim <= 0:
            raise ValueError(f"dim must be > 0, got {self.dim}")
        if self.time_unit_seconds <= 0.0:
            raise ValueError(f"time_unit_seconds must be > 0, got {self.time_unit_seconds}")
        if self.init_points < 0:
            raise ValueError(f"init_points must be >= 0, got {self.init_points}")
        if self.pruning_interval is not None and self.pruning_interval <= 0.0:
            raise ValueError(f"pruning_interval must be > 0, got {self.pruning_interval}")
        if self.o_mc_grace_period is not None and self.o_mc_grace_period < 0.0:
            raise ValueError(f"o_mc_grace_period must be >= 0, got {self.o_mc_grace_period}")
        if self.distance_metric not in ("euclidean", "euclidean_l2_normalized", "cosine"):
            raise ValueError(
                f"distance_metric must be 'euclidean', 'euclidean_l2_normalized', or 'cosine', got {self.distance_metric}"
            )

    @property
    def beta_mu(self) -> float:
        return self.beta * self.mu

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DenStreamConfig":
        return cls(**data)

    @classmethod
    def from_app_config(
        cls, cfg: AppDenStreamConfig, *, dim: int = 384
    ) -> "DenStreamConfig":
        """Build a ``DenStreamConfig`` from ``src.config.DenStreamConfig``."""
        t_unit = _TIME_UNIT_MAP.get(cfg.time_unit, 3600.0)
        return cls(
            epsilon=float(cfg.epsilon),
            beta=float(cfg.beta),
            mu=float(cfg.mu),
            decay_lambda=float(cfg.lambda_decay),
            dim=int(dim),
            time_unit_seconds=t_unit,
            init_points=int(cfg.init_buffer_size),
            pruning_interval=float(cfg.pruning_interval) if cfg.pruning_interval else None,
            macro_epsilon_factor=float(cfg.macro_eps_multiplier),
            macro_min_weight=float(cfg.macro_min_weight),
            distance_metric=str(cfg.distance_metric),
            normalize_inputs=True,
        )


@dataclass
class InsertResult:
    """Result of incrementally processing a single stream item in DenStream."""

    post_id: Optional[str]
    stream_time: float
    action: InsertAction
    assigned_mc_id: Optional[str] = None
    assigned_mc_type: Optional[Literal["potential", "outlier"]] = None
    promoted: bool = False
    pruned_p: int = 0
    pruned_o: int = 0
    radius_after: float = 0.0
    weight_after: float = 0.0


class DenStream:
    """True incremental stream DenStream engine with crash/restart state recovery."""

    def __init__(
        self,
        config: Optional[Union[DenStreamConfig, AppDenStreamConfig]] = None,
        **kwargs: Any,
    ) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either a DenStreamConfig instance or keyword arguments, not both")
        if isinstance(config, AppDenStreamConfig):
            self.config = DenStreamConfig.from_app_config(config)
        elif config is not None:
            self.config = config
        else:
            self.config = DenStreamConfig(**kwargs)

        self.p_micro_clusters: list[MicroCluster] = []
        self.o_micro_clusters: list[MicroCluster] = []

        self._init_buffer: list[tuple[np.ndarray, float, Optional[str]]] = []
        self._initialized: bool = self.config.init_points == 0

        self._next_mc_seq: int = 0
        self._macro_pass_seq: int = 0
        self._total_processed: int = 0
        self._current_time: Optional[float] = None
        self._last_pruning_time: Optional[float] = None

        self._pruning_period: float = self._compute_pruning_period()

    @property
    def pruning_period(self) -> float:
        """Effective pruning interval ``T_p`` in stream time units."""
        return self._pruning_period

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def current_time(self) -> Optional[float]:
        return self._current_time

    @property
    def total_processed(self) -> int:
        return self._total_processed

    def _compute_pruning_period(self) -> float:
        """Compute Cao et al. (2006) pruning interval ``T_p``.

        ``T_p = ceil((1 / lambda) * log2((beta * mu) / (beta * mu - 1)))``
        when ``pruning_interval`` is not overridden and ``lambda > 0, beta * mu > 1``.
        """
        if self.config.pruning_interval is not None:
            return float(self.config.pruning_interval)
        lam = self.config.decay_lambda
        bm = self.config.beta_mu
        if lam <= 0.0:
            return float("inf")
        if bm <= 1.0:
            # Safe fallback when beta * mu <= 1 (log2 denominator <= 0)
            return max(1.0, math.ceil(1.0 / lam))
        tp = (1.0 / lam) * math.log2(bm / (bm - 1.0))
        return float(max(1.0, math.ceil(tp)))

    def compute_xi(self, current_time: float, creation_time: float) -> float:
        """Compute DenStream's expected minimum weight threshold ``xi(t_c, t_0)``.

        From Cao et al. (2006), Eq. (5):
        ``xi(t_c, t_0) = (2 ** (-lambda * (t_c - t_0 + T_p)) - 1) / (2 ** (-lambda * T_p) - 1)``

        Properties:
        - At ``t_c == t_0``: ``xi == 1.0``.
        - As ``t_c - t_0 -> inf``: ``xi -> 1 / (1 - 2 ** (-lambda * T_p))``
          (which equals ``beta * mu`` when ``T_p`` is exact).
        """
        lam = self.config.decay_lambda
        tp = self._pruning_period
        if lam <= 0.0 or not math.isfinite(tp) or tp <= 0.0:
            return 0.0

        dt = max(0.0, float(current_time) - float(creation_time))
        denom = math.pow(2.0, -lam * tp) - 1.0
        if abs(denom) < 1e-15:
            return 0.0
        numer = math.pow(2.0, -lam * (dt + tp)) - 1.0
        return numer / denom

    def _new_mc_id(self, prefix: str) -> str:
        mc_id = f"{prefix}_{self._next_mc_seq}"
        self._next_mc_seq += 1
        return mc_id

    def _prepare_vector(self, embedding: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        arr = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if arr.shape[0] != self.config.dim:
            raise ValueError(
                f"Expected embedding of dimension {self.config.dim}, got {arr.shape[0]}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embedding contains NaN or Inf values")
        if self.config.normalize_inputs:
            return normalize_vector(arr)
        return arr.copy()

    def _find_nearest_mc(
        self, point: np.ndarray, clusters: list[MicroCluster]
    ) -> Optional[MicroCluster]:
        if not clusters:
            return None
        best_mc: Optional[MicroCluster] = None
        best_dist = float("inf")
        metric = self.config.distance_metric
        for mc in clusters:
            d = mc.distance_to(point, metric=metric)
            if d < best_dist:
                best_dist = d
                best_mc = mc
        return best_mc

    def initialize_from_buffer(self) -> tuple[int, int]:
        """Mechanism 4: Warm-up initialization from buffered initial stream points.

        Runs DBSCAN-style density grouping over the initial buffer, then partitions each
        dense component into strictly radius-bounded (``radius <= epsilon``) micro-clusters.
        Micro-clusters with decayed weight ``>= beta * mu`` become p-micro-clusters;
        remaining sparse points become o-micro-clusters.

        Returns ``(num_p_created, num_o_created)``.
        """
        if self._initialized:
            return (0, 0)

        self._initialized = True
        if not self._init_buffer:
            return (0, 0)

        # Sort buffer chronologically to keep temporal decay exact
        buf = sorted(self._init_buffer, key=lambda item: item[1])
        self._init_buffer = []

        t_init = buf[-1][1]
        self._current_time = t_init if self._current_time is None else max(self._current_time, t_init)
        if self._last_pruning_time is None:
            self._last_pruning_time = self._current_time

        points = np.vstack([item[0] for item in buf])
        times = [item[1] for item in buf]
        post_ids = [item[2] for item in buf]
        n = len(buf)

        # Point weights decayed to t_init
        lam = self.config.decay_lambda
        point_weights = np.array(
            [math.pow(2.0, -lam * max(0.0, t_init - t)) if lam > 0.0 else 1.0 for t in times],
            dtype=np.float64,
        )

        # Pairwise distances for warm-up DBSCAN (neighborhood <= 2*epsilon for radius <= epsilon)
        if self.config.distance_metric in ("euclidean", "euclidean_l2_normalized"):
            diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
            dists = np.linalg.norm(diff, axis=-1)
        else:
            sim = np.clip(points @ points.T, -1.0, 1.0)
            dists = 1.0 - sim
            np.fill_diagonal(dists, 0.0)

        # Two unit points within 2*epsilon have 2-point radius <= epsilon
        eps_nbr = 2.0 * self.config.epsilon
        bm = self.config.beta_mu

        neighbors = [list(np.where(dists[i] <= eps_nbr)[0]) for i in range(n)]
        is_core = [float(np.sum(point_weights[neighbors[i]])) >= bm for i in range(n)]

        labels = [-1] * n
        comp_id = 0
        for i in range(n):
            if labels[i] != -1 or not is_core[i]:
                continue
            labels[i] = comp_id
            q: deque[int] = deque(neighbors[i])
            while q:
                j = q.popleft()
                if labels[j] == -1:
                    labels[j] = comp_id
                    if is_core[j]:
                        for k in neighbors[j]:
                            if labels[k] == -1:
                                q.append(k)
            comp_id += 1

        p_created = 0
        o_created = 0

        # Convert each dense component into strictly radius-bounded micro-clusters
        for cid in range(comp_id):
            idxs = [i for i, lbl in enumerate(labels) if lbl == cid]
            comp_mcs: list[MicroCluster] = []
            for idx in idxs:
                p, t, pid = points[idx], times[idx], post_ids[idx]
                nearest = self._find_nearest_mc(p, comp_mcs)
                if nearest is not None and nearest.try_merge_radius(p, t, lam) <= self.config.epsilon:
                    nearest.insert(p, t, post_id=pid, decay_lambda=lam)
                else:
                    mc = MicroCluster(
                        mc_id=self._new_mc_id("mc"),
                        initial_point=p,
                        creation_time=t,
                        mc_type="outlier",
                        post_id=pid,
                        decay_lambda=lam,
                        time_unit_seconds=self.config.time_unit_seconds,
                    )
                    comp_mcs.append(mc)

            for mc in comp_mcs:
                mc.decay(t_init, decay_lambda=lam)
                if mc.weight >= bm:
                    mc.mc_type = "potential"
                    self.p_micro_clusters.append(mc)
                    p_created += 1
                else:
                    mc.mc_type = "outlier"
                    self.o_micro_clusters.append(mc)
                    o_created += 1

        # Process unclustered / noise points into o-micro-clusters (radius <= epsilon)
        noise_idxs = [i for i, lbl in enumerate(labels) if lbl == -1]
        for idx in noise_idxs:
            p, t, pid = points[idx], times[idx], post_ids[idx]
            nearest_o = self._find_nearest_mc(p, self.o_micro_clusters)
            if (
                nearest_o is not None
                and nearest_o.try_merge_radius(p, t, lam) <= self.config.epsilon
            ):
                nearest_o.insert(p, t, post_id=pid, decay_lambda=lam)
                if nearest_o.decayed_weight(t_init, lam) >= bm:
                    nearest_o.decay(t_init, lam)
                    nearest_o.mc_type = "potential"
                    self.o_micro_clusters.remove(nearest_o)
                    self.p_micro_clusters.append(nearest_o)
                    p_created += 1
                    o_created = max(0, o_created - 1)
            else:
                mc = MicroCluster(
                    mc_id=self._new_mc_id("mc"),
                    initial_point=p,
                    creation_time=t,
                    mc_type="outlier",
                    post_id=pid,
                    decay_lambda=lam,
                    time_unit_seconds=self.config.time_unit_seconds,
                )
                mc.decay(t_init, decay_lambda=lam)
                if mc.weight >= bm:
                    mc.mc_type = "potential"
                    self.p_micro_clusters.append(mc)
                    p_created += 1
                else:
                    self.o_micro_clusters.append(mc)
                    o_created += 1

        logger.debug(
            "DenStream warm-up initialized from %d points: %d p-mc, %d o-mc",
            n,
            p_created,
            o_created,
        )
        return (p_created, o_created)

    def partial_fit(
        self,
        embedding: Union[np.ndarray, Sequence[float]],
        timestamp: TimestampLike,
        post_id: Optional[str] = None,
    ) -> InsertResult:
        """Incrementally ingest a single post embedding into the DenStream engine.

        Executes Mechanisms 3, 4, 5, 6, and periodic 7 as points arrive in stream order.
        """
        p = self._prepare_vector(embedding)
        t = to_stream_time(timestamp, time_unit_seconds=self.config.time_unit_seconds)
        pid = None if post_id is None else str(post_id)

        self._total_processed += 1
        if self._current_time is None or t > self._current_time:
            self._current_time = t
        if self._last_pruning_time is None:
            self._last_pruning_time = self._current_time

        # Mechanism 4: Buffer until init_points reached
        if not self._initialized:
            self._init_buffer.append((p, t, pid))
            if len(self._init_buffer) >= self.config.init_points:
                self.initialize_from_buffer()
                assigned = self._find_mc_by_post_id(pid) if pid is not None else None
                return InsertResult(
                    post_id=pid,
                    stream_time=t,
                    action="buffered",
                    assigned_mc_id=assigned.mc_id if assigned else None,
                    assigned_mc_type=assigned.mc_type if assigned else None,
                    radius_after=assigned.radius if assigned else 0.0,
                    weight_after=assigned.weight if assigned else 0.0,
                )
            return InsertResult(post_id=pid, stream_time=t, action="buffered")

        # Mechanism 5: Online merging(p, t)
        lam = self.config.decay_lambda
        eps = self.config.epsilon
        bm = self.config.beta_mu

        action: InsertAction
        assigned_mc: MicroCluster
        promoted = False

        # Step 5a: Try nearest p-micro-cluster
        nearest_p = self._find_nearest_mc(p, self.p_micro_clusters)
        if nearest_p is not None and nearest_p.try_merge_radius(p, t, lam) <= eps:
            nearest_p.insert(p, t, post_id=pid, decay_lambda=lam)
            assigned_mc = nearest_p
            action = "merged_p"
        else:
            # Step 5b: Try nearest o-micro-cluster
            nearest_o = self._find_nearest_mc(p, self.o_micro_clusters)
            if nearest_o is not None and nearest_o.try_merge_radius(p, t, lam) <= eps:
                nearest_o.insert(p, t, post_id=pid, decay_lambda=lam)
                assigned_mc = nearest_o
                # Mechanism 6: Promotion check (w >= beta * mu)
                if nearest_o.weight >= bm:
                    self.o_micro_clusters.remove(nearest_o)
                    nearest_o.mc_type = "potential"
                    self.p_micro_clusters.append(nearest_o)
                    promoted = True
                    action = "promoted_to_p"
                else:
                    action = "merged_o"
            else:
                # Step 5c: Create new o-micro-cluster
                new_mc = MicroCluster(
                    mc_id=self._new_mc_id("mc"),
                    initial_point=p,
                    creation_time=t,
                    mc_type="outlier",
                    post_id=pid,
                    decay_lambda=lam,
                    time_unit_seconds=self.config.time_unit_seconds,
                )
                if new_mc.weight >= bm:
                    new_mc.mc_type = "potential"
                    self.p_micro_clusters.append(new_mc)
                    promoted = True
                    action = "promoted_to_p"
                else:
                    self.o_micro_clusters.append(new_mc)
                    action = "created_o"
                assigned_mc = new_mc

        # Mechanism 7: Periodic pruning when stream clock advances by >= T_p
        pruned_p = 0
        pruned_o = 0
        if (
            self._last_pruning_time is not None
            and math.isfinite(self._pruning_period)
            and (self._current_time - self._last_pruning_time) >= self._pruning_period
        ):
            pruned_p, pruned_o = self.prune(self._current_time)
            self._last_pruning_time = self._current_time

        return InsertResult(
            post_id=pid,
            stream_time=t,
            action=action,
            assigned_mc_id=assigned_mc.mc_id,
            assigned_mc_type=assigned_mc.mc_type,
            promoted=promoted,
            pruned_p=pruned_p,
            pruned_o=pruned_o,
            radius_after=assigned_mc.radius,
            weight_after=assigned_mc.weight,
        )

    def process_stream(
        self,
        embeddings: Sequence[Union[np.ndarray, Sequence[float]]],
        timestamps: Sequence[TimestampLike],
        post_ids: Optional[Sequence[str]] = None,
    ) -> list[InsertResult]:
        """Process a sequence of posts incrementally one-by-one in stream order."""
        n = len(embeddings)
        if len(timestamps) != n:
            raise ValueError(
                f"Length mismatch: {n} embeddings vs {len(timestamps)} timestamps"
            )
        if post_ids is not None and len(post_ids) != n:
            raise ValueError(
                f"Length mismatch: {n} embeddings vs {len(post_ids)} post_ids"
            )

        results: list[InsertResult] = []
        for idx in range(n):
            pid = None if post_ids is None else str(post_ids[idx])
            results.append(self.partial_fit(embeddings[idx], timestamps[idx], post_id=pid))
        return results

    def partial_fit_post(self, post: EmbeddedPost) -> InsertResult:
        """Incrementally ingest a canonical ``src.schemas.EmbeddedPost``."""
        return self.partial_fit(
            embedding=post.embedding,
            timestamp=post.timestamp,
            post_id=post.post_id,
        )

    def process_embedded_posts(self, posts: Sequence[EmbeddedPost]) -> list[InsertResult]:
        """Process a chronological sequence of ``EmbeddedPost`` records incrementally."""
        return [self.partial_fit_post(post) for post in posts]

    def prune(self, current_time: Optional[TimestampLike] = None) -> tuple[int, int]:
        """Mechanism 7: Prune decayed p-micro-clusters and stale o-micro-clusters.

        - Every p-micro-cluster is decayed to ``t_c``; if ``weight < beta * mu``, it is pruned.
        - Every o-micro-cluster is decayed to ``t_c``; if its age ``>= grace_period`` and
          ``weight < xi(t_c, creation_time)``, it is pruned.

        Returns ``(num_p_pruned, num_o_pruned)``.
        """
        if current_time is None:
            if self._current_time is None:
                return (0, 0)
            t_c = self._current_time
        else:
            t_c = to_stream_time(current_time, time_unit_seconds=self.config.time_unit_seconds)
            if self._current_time is None or t_c > self._current_time:
                self._current_time = t_c

        lam = self.config.decay_lambda
        bm = self.config.beta_mu

        # 1. Prune p-micro-clusters with decayed weight < beta * mu
        kept_p: list[MicroCluster] = []
        pruned_p = 0
        for mc in self.p_micro_clusters:
            mc.decay(t_c, decay_lambda=lam)
            if mc.weight < bm:
                pruned_p += 1
            else:
                kept_p.append(mc)
        self.p_micro_clusters = kept_p

        # 2. Prune stale o-micro-clusters using xi(t_c, t_0)
        grace = (
            self._pruning_period
            if self.config.o_mc_grace_period is None
            else float(self.config.o_mc_grace_period)
        )
        kept_o: list[MicroCluster] = []
        pruned_o = 0
        for mc in self.o_micro_clusters:
            mc.decay(t_c, decay_lambda=lam)
            age = t_c - mc.creation_time
            if age >= grace:
                xi = self.compute_xi(t_c, mc.creation_time)
                if mc.weight < xi:
                    pruned_o += 1
                    continue
            kept_o.append(mc)
        self.o_micro_clusters = kept_o

        self._last_pruning_time = t_c
        if pruned_p or pruned_o:
            logger.debug(
                "DenStream pruned at t=%.2f: %d p-mc, %d o-mc (remaining: %d p, %d o)",
                t_c,
                pruned_p,
                pruned_o,
                len(self.p_micro_clusters),
                len(self.o_micro_clusters),
            )
        return (pruned_p, pruned_o)

    def macro_cluster(
        self,
        current_time: Optional[TimestampLike] = None,
        *,
        flush_init_buffer: bool = True,
    ) -> list[EphemeralMacroCluster]:
        """Mechanism 8: Run offline DBSCAN-style macro-clustering over p-micro-clusters.

        Returns ephemeral macro-clusters (NOT persistent topics). Outlier micro-clusters
        are excluded.
        """
        if not self._initialized and flush_init_buffer and self._init_buffer:
            self.initialize_from_buffer()

        if current_time is None:
            t_c = 0.0 if self._current_time is None else self._current_time
        else:
            t_c = to_stream_time(current_time, time_unit_seconds=self.config.time_unit_seconds)

        pass_id = self._macro_pass_seq
        self._macro_pass_seq += 1

        return run_macro_clustering(
            p_micro_clusters=self.p_micro_clusters,
            current_time=t_c,
            epsilon=self.config.epsilon,
            mu=self.config.mu,
            decay_lambda=self.config.decay_lambda,
            macro_epsilon_factor=self.config.macro_epsilon_factor,
            distance_metric=self.config.distance_metric,
            macro_min_weight=self.config.macro_min_weight,
            macro_min_p_clusters=self.config.macro_min_p_clusters,
            strict_core_mc=self.config.strict_core_mc,
            normalize_centers=self.config.normalize_inputs,
            pass_id=pass_id,
        )

    def macro_cluster_schemas(
        self,
        current_time: Optional[TimestampLike] = None,
        *,
        flush_init_buffer: bool = True,
    ) -> list[MacroCluster]:
        """Run offline macro-clustering and return canonical ``src.schemas.MacroCluster`` list."""
        ephemerals = self.macro_cluster(
            current_time=current_time, flush_init_buffer=flush_init_buffer
        )
        return [
            mc.to_schema(time_unit_seconds=self.config.time_unit_seconds)
            for mc in ephemerals
        ]

    def export_micro_cluster_states(self) -> list[MicroClusterState]:
        """Export all p- and o-micro-clusters as canonical ``MicroClusterState`` records."""
        return [mc.to_schema() for mc in self.get_all_micro_clusters()]

    def load_micro_cluster_states(
        self,
        states: Sequence[MicroClusterState],
        *,
        mark_initialized: bool = True,
    ) -> None:
        """Restore micro-clusters from canonical ``MicroClusterState`` records (e.g. PostgreSQL)."""
        self.p_micro_clusters = []
        self.o_micro_clusters = []
        max_time: Optional[float] = self._current_time
        for st in states:
            mc = MicroCluster.from_schema(
                st,
                decay_lambda=self.config.decay_lambda,
                time_unit_seconds=self.config.time_unit_seconds,
            )
            if mc.mc_type == "potential":
                self.p_micro_clusters.append(mc)
            else:
                self.o_micro_clusters.append(mc)
            if max_time is None or mc.last_updated > max_time:
                max_time = mc.last_updated

        if max_time is not None:
            self._current_time = max_time
            if self._last_pruning_time is None:
                self._last_pruning_time = max_time
        if mark_initialized and (self.p_micro_clusters or self.o_micro_clusters):
            self._initialized = True
        self._next_mc_seq = max(
            self._next_mc_seq,
            len(self.p_micro_clusters) + len(self.o_micro_clusters),
        )

    def _find_mc_by_post_id(self, post_id: str) -> Optional[MicroCluster]:
        for mc in self.p_micro_clusters:
            if post_id in mc.post_ids:
                return mc
        for mc in self.o_micro_clusters:
            if post_id in mc.post_ids:
                return mc
        return None

    def get_all_micro_clusters(self) -> list[MicroCluster]:
        """Return all active p-micro-clusters followed by o-micro-clusters."""
        return list(self.p_micro_clusters) + list(self.o_micro_clusters)

    def stats(self) -> dict[str, Any]:
        """Return diagnostic summary statistics for monitoring and logging."""
        return {
            "initialized": self._initialized,
            "buffered_points": len(self._init_buffer),
            "total_processed": self._total_processed,
            "num_p_micro_clusters": len(self.p_micro_clusters),
            "num_o_micro_clusters": len(self.o_micro_clusters),
            "current_time": self._current_time,
            "last_pruning_time": self._last_pruning_time,
            "pruning_period": self._pruning_period,
            "macro_passes": self._macro_pass_seq,
        }

    def get_state(self) -> dict[str, Any]:
        """Serialize complete DenStream engine state for exact crash/restart recovery."""
        return {
            "version": 1,
            "config": self.config.to_dict(),
            "initialized": self._initialized,
            "next_mc_seq": self._next_mc_seq,
            "macro_pass_seq": self._macro_pass_seq,
            "total_processed": self._total_processed,
            "current_time": self._current_time,
            "last_pruning_time": self._last_pruning_time,
            "p_micro_clusters": [mc.to_dict() for mc in self.p_micro_clusters],
            "o_micro_clusters": [mc.to_dict() for mc in self.o_micro_clusters],
            "init_buffer": [
                {"embedding": vec.tolist(), "stream_time": t, "post_id": pid}
                for vec, t, pid in self._init_buffer
            ],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore DenStream engine state in place from a ``get_state()`` payload."""
        self.config = DenStreamConfig.from_dict(state["config"])
        self._initialized = bool(state["initialized"])
        self._next_mc_seq = int(state["next_mc_seq"])
        self._macro_pass_seq = int(state["macro_pass_seq"])
        self._total_processed = int(state["total_processed"])
        self._current_time = (
            None if state.get("current_time") is None else float(state["current_time"])
        )
        self._last_pruning_time = (
            None if state.get("last_pruning_time") is None else float(state["last_pruning_time"])
        )
        self._pruning_period = self._compute_pruning_period()

        self.p_micro_clusters = [
            MicroCluster.from_dict(item) for item in state.get("p_micro_clusters", [])
        ]
        self.o_micro_clusters = [
            MicroCluster.from_dict(item) for item in state.get("o_micro_clusters", [])
        ]
        self._init_buffer = [
            (
                np.asarray(item["embedding"], dtype=np.float64),
                float(item["stream_time"]),
                item.get("post_id"),
            )
            for item in state.get("init_buffer", [])
        ]

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "DenStream":
        """Construct a restored ``DenStream`` instance from a ``get_state()`` payload."""
        engine = cls(DenStreamConfig.from_dict(state["config"]))
        engine.load_state(state)
        return engine
