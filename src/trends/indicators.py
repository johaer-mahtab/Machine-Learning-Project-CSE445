"""Temporal trend indicators for persistent topic time series.

Implements all four required temporal analysis methods from
``.agent/05-trend-detection.md``:

1. Rolling averages (short-term + long-term baseline)
2. Smoothed growth rates (window-over-window and short-vs-baseline with
   pseudocount denominator smoothing)
3. Per-topic baseline-normalized Z-scores (strictly causal, Poisson-aware
   variance floor so high-volume flat topics are not falsely flagged)
4. Change-point detection (two-sided CUSUM + sliding-window mean/variance shift)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import numpy as np


@dataclass
class IndicatorConfig:
    """Configurable parameters for all four temporal analysis methods."""

    short_window: int = 3
    long_window: int = 12
    growth_pseudocount: float = 1.0
    zscore_window: int = 12
    zscore_min_baseline: int = 2
    zscore_min_std: float = 1.0
    use_poisson_std_floor: bool = True
    cusum_drift: float = 0.5
    cusum_threshold: float = 4.0
    cp_sliding_window: int = 3
    cp_window_shift_threshold: float = 2.5
    recent_cp_horizon: int = 3

    def __post_init__(self) -> None:
        if self.short_window < 1:
            raise ValueError("short_window must be >= 1")
        if self.long_window < self.short_window:
            raise ValueError("long_window must be >= short_window")
        if self.growth_pseudocount <= 0:
            raise ValueError("growth_pseudocount must be > 0")
        if self.zscore_window < 2:
            raise ValueError("zscore_window must be >= 2")
        if self.zscore_min_baseline < 1:
            raise ValueError("zscore_min_baseline must be >= 1")
        if self.zscore_min_std <= 0:
            raise ValueError("zscore_min_std must be > 0")
        if self.cusum_threshold <= 0:
            raise ValueError("cusum_threshold must be > 0")
        if self.cp_sliding_window < 2:
            raise ValueError("cp_sliding_window must be >= 2")


@dataclass(frozen=True)
class ChangePointEvent:
    """Detected structural shift in a topic's activity series."""

    window_index: int
    direction: Literal["up", "down"]
    method: Literal["cusum", "sliding_window", "both"]
    magnitude: float
    cusum_value: float = 0.0
    window_shift_score: float = 0.0
    variance_ratio: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_index": self.window_index,
            "direction": self.direction,
            "method": self.method,
            "magnitude": self.magnitude,
            "cusum_value": self.cusum_value,
            "window_shift_score": self.window_shift_score,
            "variance_ratio": self.variance_ratio,
        }


@dataclass
class TopicIndicators:
    """Full chronological indicator series and latest summary values."""

    counts: list[float]
    short_rolling_avg: list[float]
    long_rolling_avg: list[float]
    rolling_ratio: list[float]
    wow_growth_rate: list[float]
    baseline_growth_rate: list[float]
    baseline_mean: list[float]
    baseline_std: list[float]
    z_scores: list[float]
    cusum_pos: list[float]
    cusum_neg: list[float]
    window_shift_scores: list[float]
    variance_ratios: list[float]
    change_points: list[ChangePointEvent] = field(default_factory=list)

    # Latest / recent summary values
    latest_short_avg: float = 0.0
    latest_long_avg: float = 0.0
    latest_rolling_ratio: float = 1.0
    latest_wow_growth_rate: float = 0.0
    latest_baseline_growth_rate: float = 0.0
    latest_z_score: float = 0.0
    max_recent_z_score: float = 0.0
    min_recent_z_score: float = 0.0
    latest_cusum_pos: float = 0.0
    latest_cusum_neg: float = 0.0
    latest_window_shift: float = 0.0
    recent_upward_change_point: bool = False
    recent_downward_change_point: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "latest_short_avg": self.latest_short_avg,
            "latest_long_avg": self.latest_long_avg,
            "latest_rolling_ratio": self.latest_rolling_ratio,
            "latest_wow_growth_rate": self.latest_wow_growth_rate,
            "latest_baseline_growth_rate": self.latest_baseline_growth_rate,
            "latest_z_score": self.latest_z_score,
            "max_recent_z_score": self.max_recent_z_score,
            "min_recent_z_score": self.min_recent_z_score,
            "latest_cusum_pos": self.latest_cusum_pos,
            "latest_cusum_neg": self.latest_cusum_neg,
            "latest_window_shift": self.latest_window_shift,
            "recent_upward_change_point": self.recent_upward_change_point,
            "recent_downward_change_point": self.recent_downward_change_point,
            "num_change_points": len(self.change_points),
        }


def compute_rolling_averages(
    values: Sequence[float | int],
    *,
    short_window: int = 3,
    long_window: int = 12,
    pseudocount: float = 1.0,
) -> tuple[list[float], list[float], list[float]]:
    """Compute causal short-term and long-term rolling averages and their ratio."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [], [], []

    short_avg: list[float] = []
    long_avg: list[float] = []
    ratios: list[float] = []

    for t in range(n):
        s_start = max(0, t - short_window + 1)
        l_start = max(0, t - long_window + 1)
        s_val = float(np.mean(arr[s_start : t + 1]))
        l_val = float(np.mean(arr[l_start : t + 1]))
        short_avg.append(s_val)
        long_avg.append(l_val)
        ratios.append((s_val + pseudocount) / (l_val + pseudocount))

    return short_avg, long_avg, ratios


def compute_growth_rates(
    values: Sequence[float | int],
    *,
    short_window: int = 3,
    long_window: int = 12,
    pseudocount: float = 1.0,
) -> tuple[list[float], list[float]]:
    """Compute smoothed window-over-window and short-vs-prior-baseline growth rates.

    Uses ``pseudocount`` in the denominator to prevent division-by-zero and
    avoid unstable spikes from near-zero baselines (e.g. 0 -> 1 post).
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [], []

    wow: list[float] = [0.0]
    for t in range(1, n):
        wow.append(float((arr[t] - arr[t - 1]) / (arr[t - 1] + pseudocount)))

    baseline_growth: list[float] = [0.0]
    for t in range(1, n):
        # Strictly causal split: recent window ending at t vs preceding baseline
        recent_len = min(short_window, max(1, (t + 1) // 2))
        recent_start = t - recent_len + 1
        prior_start = max(0, recent_start - long_window)
        recent_mean = float(np.mean(arr[recent_start : t + 1]))
        prior_mean = float(np.mean(arr[prior_start:recent_start]))
        baseline_growth.append((recent_mean - prior_mean) / (prior_mean + pseudocount))

    return wow, baseline_growth


def compute_z_scores(
    values: Sequence[float | int],
    *,
    baseline_window: int = 12,
    min_baseline: int = 2,
    min_std: float = 1.0,
    use_poisson_std_floor: bool = True,
) -> tuple[list[float], list[float], list[float]]:
    """Compute strictly causal, per-topic baseline-normalized Z-scores.

    For each time step ``t``, the baseline mean and standard deviation are
    computed exclusively from ``values[max(0, t - baseline_window) : t]``.
    When ``use_poisson_std_floor`` is enabled, the effective standard deviation
    is floored at ``max(raw_std, min_std, sqrt(max(baseline_mean, 0)))``,
    preventing tiny relative fluctuations on high-volume flat topics from
    yielding spurious large Z-scores while keeping niche surges highly visible.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [], [], []

    means: list[float] = []
    stds: list[float] = []
    z_scores: list[float] = []

    for t in range(n):
        if t < min_baseline:
            mean_val = float(np.mean(arr[: t + 1]))
            std_val = float(max(min_std, math.sqrt(max(mean_val, 0.0)))) if use_poisson_std_floor else float(min_std)
            means.append(mean_val)
            stds.append(std_val)
            z_scores.append(0.0)
            continue

        start = max(0, t - baseline_window)
        history = arr[start:t]
        mean_val = float(np.mean(history))
        raw_std = float(np.std(history, ddof=0))
        floor_std = float(min_std)
        if use_poisson_std_floor:
            floor_std = max(floor_std, math.sqrt(max(mean_val, 0.0)))
        eff_std = max(raw_std, floor_std)
        z = float((arr[t] - mean_val) / eff_std)

        means.append(mean_val)
        stds.append(eff_std)
        z_scores.append(z)

    return z_scores, means, stds


def detect_change_points(
    values: Sequence[float | int],
    z_scores: Sequence[float],
    *,
    cusum_drift: float = 0.5,
    cusum_threshold: float = 4.0,
    sliding_window: int = 3,
    window_shift_threshold: float = 2.5,
    min_std: float = 1.0,
    use_poisson_std_floor: bool = True,
) -> tuple[list[float], list[float], list[float], list[float], list[ChangePointEvent]]:
    """Detect structural shifts via two-sided CUSUM and sliding-window mean/variance shift."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [], [], [], [], []

    cusum_pos: list[float] = []
    cusum_neg: list[float] = []
    window_shifts: list[float] = []
    var_ratios: list[float] = []
    events: list[ChangePointEvent] = []

    s_pos = 0.0
    s_neg = 0.0

    for t in range(n):
        z_t = float(z_scores[t]) if t < len(z_scores) else 0.0
        # Clamp extreme single-point residual slightly? No, preserve full magnitude
        # while strictly tracking positive and negative cumulative departures.
        s_pos = max(0.0, s_pos + (z_t - cusum_drift))
        s_neg = max(0.0, s_neg + (-z_t - cusum_drift))
        cusum_pos.append(s_pos)
        cusum_neg.append(s_neg)

        # Sliding-window mean & variance shift (strictly causal)
        w = min(sliding_window, (t + 1) // 2)
        if w >= 2:
            recent = arr[t - w + 1 : t + 1]
            prior = arr[t - 2 * w + 1 : t - w + 1]
            mean_r = float(np.mean(recent))
            mean_p = float(np.mean(prior))
            var_r = float(np.var(recent, ddof=0))
            var_p = float(np.var(prior, ddof=0))

            pooled_se = math.sqrt((var_r + var_p) / w)
            min_se = min_std / math.sqrt(w)
            if use_poisson_std_floor:
                min_se = max(min_se, math.sqrt(max(mean_p, 0.0) / w))
            eff_se = max(pooled_se, min_se)
            shift_score = (mean_r - mean_p) / eff_se
            v_ratio = (var_r + 1.0) / (var_p + 1.0)
        else:
            shift_score = 0.0
            v_ratio = 1.0

        window_shifts.append(shift_score)
        var_ratios.append(v_ratio)

        cusum_up = s_pos >= cusum_threshold
        cusum_down = s_neg >= cusum_threshold
        win_up = shift_score >= window_shift_threshold
        win_down = shift_score <= -window_shift_threshold

        if cusum_up or win_up:
            method: Literal["cusum", "sliding_window", "both"] = (
                "both" if (cusum_up and win_up) else ("cusum" if cusum_up else "sliding_window")
            )
            events.append(
                ChangePointEvent(
                    window_index=t,
                    direction="up",
                    method=method,
                    magnitude=max(s_pos, shift_score),
                    cusum_value=s_pos,
                    window_shift_score=shift_score,
                    variance_ratio=v_ratio,
                )
            )
        elif cusum_down or win_down:
            method = (
                "both" if (cusum_down and win_down) else ("cusum" if cusum_down else "sliding_window")
            )
            events.append(
                ChangePointEvent(
                    window_index=t,
                    direction="down",
                    method=method,
                    magnitude=max(s_neg, abs(shift_score)),
                    cusum_value=s_neg,
                    window_shift_score=shift_score,
                    variance_ratio=v_ratio,
                )
            )

    return cusum_pos, cusum_neg, window_shifts, var_ratios, events


def compute_all_indicators(
    counts: Sequence[float | int],
    config: IndicatorConfig | None = None,
) -> TopicIndicators:
    """Compute all 4 temporal indicators for a topic's per-window activity counts."""
    cfg = config or IndicatorConfig()
    vals = [float(x) for x in counts]
    n = len(vals)
    if n == 0:
        return TopicIndicators(
            counts=[],
            short_rolling_avg=[],
            long_rolling_avg=[],
            rolling_ratio=[],
            wow_growth_rate=[],
            baseline_growth_rate=[],
            baseline_mean=[],
            baseline_std=[],
            z_scores=[],
            cusum_pos=[],
            cusum_neg=[],
            window_shift_scores=[],
            variance_ratios=[],
            change_points=[],
        )

    short_avg, long_avg, ratios = compute_rolling_averages(
        vals,
        short_window=cfg.short_window,
        long_window=cfg.long_window,
        pseudocount=cfg.growth_pseudocount,
    )
    wow_growth, base_growth = compute_growth_rates(
        vals,
        short_window=cfg.short_window,
        long_window=cfg.long_window,
        pseudocount=cfg.growth_pseudocount,
    )
    z_scores, base_mean, base_std = compute_z_scores(
        vals,
        baseline_window=cfg.zscore_window,
        min_baseline=cfg.zscore_min_baseline,
        min_std=cfg.zscore_min_std,
        use_poisson_std_floor=cfg.use_poisson_std_floor,
    )
    cusum_pos, cusum_neg, win_shifts, var_ratios, cp_events = detect_change_points(
        vals,
        z_scores,
        cusum_drift=cfg.cusum_drift,
        cusum_threshold=cfg.cusum_threshold,
        sliding_window=cfg.cp_sliding_window,
        window_shift_threshold=cfg.cp_window_shift_threshold,
        min_std=cfg.zscore_min_std,
        use_poisson_std_floor=cfg.use_poisson_std_floor,
    )

    recent_start = max(0, n - cfg.recent_cp_horizon)
    recent_z = z_scores[recent_start:]
    recent_up = any(
        ev.direction == "up" and ev.window_index >= recent_start for ev in cp_events
    )
    recent_down = any(
        ev.direction == "down" and ev.window_index >= recent_start for ev in cp_events
    )

    return TopicIndicators(
        counts=vals,
        short_rolling_avg=short_avg,
        long_rolling_avg=long_avg,
        rolling_ratio=ratios,
        wow_growth_rate=wow_growth,
        baseline_growth_rate=base_growth,
        baseline_mean=base_mean,
        baseline_std=base_std,
        z_scores=z_scores,
        cusum_pos=cusum_pos,
        cusum_neg=cusum_neg,
        window_shift_scores=win_shifts,
        variance_ratios=var_ratios,
        change_points=cp_events,
        latest_short_avg=short_avg[-1],
        latest_long_avg=long_avg[-1],
        latest_rolling_ratio=ratios[-1],
        latest_wow_growth_rate=wow_growth[-1],
        latest_baseline_growth_rate=base_growth[-1],
        latest_z_score=z_scores[-1],
        max_recent_z_score=max(recent_z) if recent_z else 0.0,
        min_recent_z_score=min(recent_z) if recent_z else 0.0,
        latest_cusum_pos=cusum_pos[-1],
        latest_cusum_neg=cusum_neg[-1],
        latest_window_shift=win_shifts[-1],
        recent_upward_change_point=recent_up,
        recent_downward_change_point=recent_down,
    )
