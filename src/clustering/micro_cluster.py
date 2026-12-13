"""Micro-cluster data structure and exact exponential decay math for DenStream.

Maintains Cao et al. (2006) damped Cluster Feature (CF) statistics:
- CF1: weighted linear sum of embeddings (float64 vector of length dim)
- CF2: weighted component-wise squared sum of embeddings (float64 vector of length dim)
- weight (w): exponentially decayed count of points
- creation_time / last_updated: stream-clock timestamps (configurable unit, default hours)

All internal statistics are accumulated in float64 to prevent catastrophic cancellation
when computing radii on 384-dimensional L2-normalized SBERT embeddings.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np

from src.schemas import MicroClusterState, MicroClusterType as SchemaMicroClusterType

MicroClusterType = Literal["potential", "outlier"]
TimestampLike = Union[int, float, datetime, str]

_VARIANCE_EPS = 1e-12


def stream_time_to_datetime(stream_time: float, time_unit_seconds: float = 3600.0) -> datetime:
    """Convert a stream clock value back into a UTC ``datetime``."""
    return datetime.fromtimestamp(float(stream_time) * float(time_unit_seconds), tz=timezone.utc)


def to_stream_time(timestamp: TimestampLike, time_unit_seconds: float = 3600.0) -> float:
    """Convert a timestamp into a numeric stream clock value in configured time units.

    Numeric inputs (int/float) are treated as already expressed in stream time units.
    ISO-8601 strings and ``datetime`` objects are converted to UTC epoch seconds and
    divided by ``time_unit_seconds`` (default 3600.0 = hours).
    """
    if time_unit_seconds <= 0:
        raise ValueError(f"time_unit_seconds must be positive, got {time_unit_seconds}")

    if isinstance(timestamp, (int, float, np.number)):
        value = float(timestamp)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite numeric timestamp: {timestamp}")
        return value

    if isinstance(timestamp, str):
        ts_str = timestamp.strip()
        if ts_str.endswith("Z"):
            ts_str = ts_str[:-1] + "+00:00"
        dt = datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() / time_unit_seconds

    if isinstance(timestamp, datetime):
        dt = timestamp
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() / time_unit_seconds

    raise TypeError(f"Unsupported timestamp type: {type(timestamp).__name__}")


def normalize_vector(vec: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """Return a float64 L2-normalized copy of ``vec`` (preserving zero vector safely)."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or Inf values")
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        return arr / norm
    return arr.copy()


def _as_float64_vector(vec: Union[np.ndarray, Sequence[float]], dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if dim is not None and arr.shape[0] != dim:
        raise ValueError(f"Expected vector of dimension {dim}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains NaN or Inf values")
    return arr


class MicroCluster:
    """Damped DenStream micro-cluster (potential or outlier).

    Mathematical properties preserved:
    - Exponential decay factor: ``f(dt) = 2 ** (-lambda * dt)`` for ``dt = max(0, t - last_updated)``.
    - Center: ``c = CF1 / w`` (invariant under pure temporal decay).
    - Radius (weighted RMS Euclidean distance to center):
      ``r = sqrt(max(0, sum(CF2) / w - ||CF1 / w||_2^2))`` (invariant under pure temporal decay).
    """

    def __init__(
        self,
        mc_id: str,
        initial_point: Optional[Union[np.ndarray, Sequence[float]]] = None,
        creation_time: float = 0.0,
        mc_type: MicroClusterType = "outlier",
        post_id: Optional[str] = None,
        decay_lambda: float = 0.01,
        time_unit_seconds: float = 3600.0,
        *,
        dim: Optional[int] = None,
        cf1: Optional[Union[np.ndarray, Sequence[float]]] = None,
        cf2: Optional[Union[np.ndarray, Sequence[float], float]] = None,
        weight: Optional[float] = None,
        last_updated: Optional[float] = None,
        post_ids: Optional[list[str]] = None,
        associated_topic_id: Optional[str] = None,
        point_count: Optional[int] = None,
    ) -> None:
        if mc_type not in ("potential", "outlier"):
            raise ValueError(f"Invalid mc_type '{mc_type}'; expected 'potential' or 'outlier'")
        if decay_lambda < 0.0:
            raise ValueError(f"decay_lambda must be >= 0, got {decay_lambda}")

        self.mc_id: str = str(mc_id)
        self.mc_type: MicroClusterType = mc_type
        self.decay_lambda: float = float(decay_lambda)
        self.time_unit_seconds: float = float(time_unit_seconds)
        self.creation_time: float = float(creation_time)
        self.last_updated: float = float(creation_time if last_updated is None else last_updated)
        self.associated_topic_id: Optional[str] = associated_topic_id

        if initial_point is not None:
            p = _as_float64_vector(initial_point, dim=dim)
            self.dim: int = int(p.shape[0])
            self.cf1: np.ndarray = p.copy()
            self.cf2: np.ndarray = p * p
            self._cf2_scalar: float = float(np.dot(p, p))
            self.weight: float = 1.0 if weight is None else float(weight)
            self.post_ids: list[str] = list(post_ids) if post_ids is not None else []
            if post_id is not None and post_id not in self.post_ids:
                self.post_ids.append(str(post_id))
            self.point_count: int = 1 if point_count is None else int(point_count)
        else:
            if cf1 is None or weight is None:
                raise ValueError("Provide either initial_point or explicit (cf1, cf2, weight)")
            cf1_arr = _as_float64_vector(cf1, dim=dim)
            self.dim = int(cf1_arr.shape[0])
            self.cf1 = cf1_arr.copy()
            self.weight = float(weight)
            if self.weight <= 0.0:
                raise ValueError(f"MicroCluster weight must be positive, got {self.weight}")

            if cf2 is None:
                # Fallback if reconstructed from unit vectors without explicit cf2
                self.cf2 = (self.cf1 * self.cf1) / self.weight
                self._cf2_scalar = float(np.sum(self.cf2))
            elif isinstance(cf2, (int, float, np.number)):
                # Compatibility with scalar CF2 storage in relational databases
                self._cf2_scalar = float(cf2)
                self.cf2 = np.full(self.dim, self._cf2_scalar / self.dim, dtype=np.float64)
            else:
                cf2_arr = _as_float64_vector(cf2, dim=self.dim)
                self.cf2 = cf2_arr.copy()
                self._cf2_scalar = float(np.sum(self.cf2))

            self.post_ids = [str(pid) for pid in (post_ids or [])]
            self.point_count = (
                len(self.post_ids) if point_count is None and self.post_ids else int(point_count or 1)
            )

    @property
    def cf2_scalar(self) -> float:
        """Scalar weighted sum of squared L2 norms: ``sum_i w_i ||p_i||_2^2``."""
        return self._cf2_scalar

    @property
    def center(self) -> np.ndarray:
        """Current cluster center ``CF1 / w`` in float64."""
        if self.weight <= 0.0:
            return np.zeros(self.dim, dtype=np.float64)
        return self.cf1 / self.weight

    @property
    def unit_center(self) -> np.ndarray:
        """L2-normalized center for cosine similarity comparisons."""
        return normalize_vector(self.center)

    @property
    def radius(self) -> float:
        """Exact weighted RMS Euclidean radius around the center."""
        return self._compute_radius(self.weight, self.cf1, self._cf2_scalar)

    @staticmethod
    def _compute_radius(weight: float, cf1: np.ndarray, cf2_scalar: float) -> float:
        if weight <= 0.0:
            return 0.0
        center_norm_sq = float(np.dot(cf1, cf1)) / (weight * weight)
        mean_sq_norm = cf2_scalar / weight
        variance = mean_sq_norm - center_norm_sq
        if variance <= _VARIANCE_EPS:
            return 0.0
        return math.sqrt(variance)

    def decay_factor(self, current_time: float, decay_lambda: Optional[float] = None) -> float:
        """Compute ``2 ** (-lambda * max(0, current_time - last_updated))``."""
        lam = self.decay_lambda if decay_lambda is None else float(decay_lambda)
        dt = float(current_time) - self.last_updated
        if dt <= 0.0 or lam <= 0.0:
            return 1.0
        # Guard underflow smoothly for very large dt
        exponent = -lam * dt
        if exponent < -1022.0:
            return 0.0
        return math.pow(2.0, exponent)

    def decayed_weight(self, current_time: float, decay_lambda: Optional[float] = None) -> float:
        """Return weight evaluated at ``current_time`` without mutating state."""
        return self.weight * self.decay_factor(current_time, decay_lambda=decay_lambda)

    def decay(self, current_time: float, decay_lambda: Optional[float] = None) -> float:
        """Apply exact exponential temporal decay in place up to ``current_time``.

        Returns the decay factor applied. Center and radius remain mathematically
        invariant under pure decay (when factor > 0).
        """
        t = float(current_time)
        if t <= self.last_updated:
            return 1.0
        factor = self.decay_factor(t, decay_lambda=decay_lambda)
        if factor != 1.0:
            self.weight *= factor
            self.cf1 *= factor
            self.cf2 *= factor
            self._cf2_scalar *= factor
        self.last_updated = t
        return factor

    def try_merge_radius(
        self,
        point: Union[np.ndarray, Sequence[float]],
        timestamp: float,
        decay_lambda: Optional[float] = None,
    ) -> float:
        """Compute the exact radius if ``point`` at ``timestamp`` were merged in.

        Does NOT mutate the micro-cluster. Accounts for exponential decay of the
        existing micro-cluster from ``self.last_updated`` to ``timestamp``.
        """
        p = _as_float64_vector(point, dim=self.dim)
        factor = self.decay_factor(float(timestamp), decay_lambda=decay_lambda)
        new_weight = self.weight * factor + 1.0
        new_cf1 = self.cf1 * factor + p
        new_cf2_scalar = self._cf2_scalar * factor + float(np.dot(p, p))
        return self._compute_radius(new_weight, new_cf1, new_cf2_scalar)

    def insert(
        self,
        point: Union[np.ndarray, Sequence[float]],
        timestamp: float,
        post_id: Optional[str] = None,
        decay_lambda: Optional[float] = None,
    ) -> float:
        """Decay micro-cluster to ``timestamp`` and incrementally absorb ``point``.

        Returns the updated radius after insertion.
        """
        p = _as_float64_vector(point, dim=self.dim)
        t = float(timestamp)
        self.decay(t, decay_lambda=decay_lambda)
        self.weight += 1.0
        self.cf1 += p
        self.cf2 += p * p
        self._cf2_scalar += float(np.dot(p, p))
        if t > self.last_updated:
            self.last_updated = t
        if post_id is not None:
            pid = str(post_id)
            if pid not in self.post_ids:
                self.post_ids.append(pid)
        self.point_count += 1
        return self.radius

    def distance_to(
        self,
        point: Union[np.ndarray, Sequence[float]],
        metric: str = "euclidean",
    ) -> float:
        """Distance between ``point`` and this micro-cluster's center."""
        p = _as_float64_vector(point, dim=self.dim)
        c = self.center
        if metric in ("euclidean", "euclidean_l2_normalized"):
            return float(np.linalg.norm(p - c))
        if metric == "cosine":
            p_norm = float(np.linalg.norm(p))
            c_norm = float(np.linalg.norm(c))
            if p_norm == 0.0 or c_norm == 0.0:
                return 1.0
            cos_sim = float(np.dot(p, c)) / (p_norm * c_norm)
            cos_sim = max(-1.0, min(1.0, cos_sim))
            return 1.0 - cos_sim
        raise ValueError(f"Unsupported distance metric '{metric}'; expected 'euclidean' or 'cosine'")

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete micro-cluster state for JSON / PostgreSQL restart recovery."""
        return {
            "mc_id": self.mc_id,
            "mc_type": self.mc_type,
            "dim": self.dim,
            "cf1": self.cf1.tolist(),
            "cf2": self.cf2.tolist(),
            "cf2_scalar": self._cf2_scalar,
            "weight": self.weight,
            "center": self.center.tolist(),
            "radius": self.radius,
            "creation_time": self.creation_time,
            "last_updated": self.last_updated,
            "post_ids": list(self.post_ids),
            "point_count": self.point_count,
            "associated_topic_id": self.associated_topic_id,
            "decay_lambda": self.decay_lambda,
            "time_unit_seconds": self.time_unit_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MicroCluster":
        """Restore a ``MicroCluster`` with exact statistics from serialized state."""
        cf2_payload: Union[list[float], float, None] = data.get("cf2")
        if cf2_payload is None and "cf2_scalar" in data:
            cf2_payload = float(data["cf2_scalar"])

        mc = cls(
            mc_id=str(data["mc_id"]),
            mc_type=data["mc_type"],
            creation_time=float(data["creation_time"]),
            last_updated=float(data["last_updated"]),
            decay_lambda=float(data.get("decay_lambda", 0.01)),
            time_unit_seconds=float(data.get("time_unit_seconds", 3600.0)),
            dim=int(data["dim"]) if "dim" in data else None,
            cf1=data["cf1"],
            cf2=cf2_payload,
            weight=float(data["weight"]),
            post_ids=list(data.get("post_ids", [])),
            associated_topic_id=data.get("associated_topic_id"),
            point_count=data.get("point_count"),
        )
        # Preserve exact cf2_scalar if explicitly persisted alongside vector cf2
        if "cf2_scalar" in data and data["cf2_scalar"] is not None:
            mc._cf2_scalar = float(data["cf2_scalar"])
        return mc

    def to_schema(self) -> MicroClusterState:
        """Convert to canonical ``src.schemas.MicroClusterState`` for DB persistence."""
        return MicroClusterState(
            micro_cluster_id=self.mc_id,
            micro_cluster_type=SchemaMicroClusterType(self.mc_type),
            cf1=self.cf1.tolist(),
            cf2=self._cf2_scalar,
            cf2_vec=self.cf2.tolist(),
            weight=self.weight,
            center=self.center.tolist(),
            radius=self.radius,
            creation_time=stream_time_to_datetime(self.creation_time, self.time_unit_seconds),
            last_updated=stream_time_to_datetime(self.last_updated, self.time_unit_seconds),
            associated_topic_id=self.associated_topic_id,
            post_ids=list(self.post_ids),
            metadata={
                "point_count": self.point_count,
                "decay_lambda": self.decay_lambda,
                "time_unit_seconds": self.time_unit_seconds,
                "creation_stream_time": self.creation_time,
                "last_updated_stream_time": self.last_updated,
            },
        )

    @classmethod
    def from_schema(
        cls,
        state: MicroClusterState,
        *,
        decay_lambda: Optional[float] = None,
        time_unit_seconds: Optional[float] = None,
    ) -> "MicroCluster":
        """Restore a ``MicroCluster`` from a canonical ``MicroClusterState``."""
        meta = state.metadata or {}
        t_unit = float(
            time_unit_seconds
            if time_unit_seconds is not None
            else meta.get("time_unit_seconds", 3600.0)
        )
        lam = float(
            decay_lambda if decay_lambda is not None else meta.get("decay_lambda", 0.01)
        )
        c_time = float(
            meta.get(
                "creation_stream_time",
                to_stream_time(state.creation_time, time_unit_seconds=t_unit),
            )
        )
        u_time = float(
            meta.get(
                "last_updated_stream_time",
                to_stream_time(state.last_updated, time_unit_seconds=t_unit),
            )
        )
        mc = cls(
            mc_id=state.micro_cluster_id,
            mc_type=state.micro_cluster_type.value,
            creation_time=c_time,
            last_updated=u_time,
            decay_lambda=lam,
            time_unit_seconds=t_unit,
            cf1=state.cf1,
            cf2=state.cf2_vec if state.cf2_vec is not None else state.cf2,
            weight=state.weight,
            post_ids=list(state.post_ids),
            associated_topic_id=state.associated_topic_id,
            point_count=meta.get("point_count"),
        )
        mc._cf2_scalar = float(state.cf2)
        return mc

    def __repr__(self) -> str:
        return (
            f"MicroCluster(id={self.mc_id!r}, type={self.mc_type!r}, "
            f"w={self.weight:.3f}, r={self.radius:.4f}, posts={len(self.post_ids)})"
        )
