"""Five-state trend classifier for persistent topics.

Classifies each persistent topic into one of five states:
``emerging``, ``trending``, ``stable``, ``declining``, or ``dormant``.

Key methodological guarantees (``.agent/05-trend-detection.md``):
- Operates strictly independently of DenStream.
- Normalizes growth and Z-scores against each topic's own historical baseline
  (high total volume alone NEVER triggers ``trending``).
- Rejects outlier-only micro-clusters and isolated single-window spikes.
- Explicitly distinguishes newly discovered ``emerging`` topics
  (``is_newly_discovered=True``) from established or previously dormant
  reactivated ``trending`` topics (``is_reactivated=True``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from src.config import TrendsConfig
from src.schemas import TopicActivityWindow, TopicStatus, TrendClassification
from src.trends.aggregator import TopicTimeSeries
from src.trends.indicators import (
    IndicatorConfig,
    TopicIndicators,
    compute_all_indicators,
)


class TrendState(str, Enum):
    """Five mandated topic lifecycle / trend states."""

    EMERGING = "emerging"
    TRENDING = "trending"
    STABLE = "stable"
    DECLINING = "declining"
    DORMANT = "dormant"


STATE_TRANSITION_RULES: dict[str, dict[str, Any]] = {
    "outlier_guard": {
        "priority": 0,
        "condition": "is_outlier_only=True OR is_persistent=False (when require_persistent_topic=True)",
        "target_state": "dormant (if inactive) else stable",
        "rationale": "An outlier micro-cluster alone must never qualify as Emerging or Trending.",
    },
    "dormant": {
        "priority": 1,
        "condition": "Last `dormant_inactivity_windows` consecutive windows all have post_count <= `dormant_max_posts` (or total_posts == 0).",
        "target_state": TrendState.DORMANT.value,
        "valid_predecessors": ["emerging", "trending", "stable", "declining", "dormant"],
    },
    "emerging": {
        "priority": 2,
        "condition": (
            "Newly discovered persistent topic (`is_newly_discovered=True`, `is_reactivated=False`, "
            "age <= `emerging_max_age_windows`), total_posts >= `min_total_posts`, "
            ">= `min_consecutive_windows` consecutive trailing active windows with count >= `min_window_posts`, "
            "non-collapsing latest count, and sustained growth >= `emerging_min_growth_rate`."
        ),
        "target_state": TrendState.EMERGING.value,
        "valid_predecessors": [None, "emerging"],
    },
    "trending": {
        "priority": 3,
        "condition": (
            "Existing or reactivated topic (`is_newly_discovered=False`), total_posts >= `min_total_posts`, "
            "and EITHER (a) reactivated after >= `reactivation_dormant_gap_windows` dormant windows with "
            ">= `min_consecutive_windows` consecutive active windows and sustained volume, OR "
            "(b) >= `trending_min_sustained_windows` consecutive windows elevated above topic's own prior "
            "baseline with short_avg > long_avg, baseline_growth >= `trending_growth_threshold`, and "
            "(latest_z >= `trending_zscore_threshold` OR (max_recent_z >= `trending_zscore_threshold` AND upward change-point))."
        ),
        "target_state": TrendState.TRENDING.value,
        "valid_predecessors": ["emerging", "trending", "stable", "declining", "dormant"],
    },
    "declining": {
        "priority": 4,
        "condition": (
            "Established non-dormant topic with >= `declining_min_consecutive_windows` trailing windows "
            "strictly below prior baseline mean, short_avg < long_avg, baseline_growth <= `declining_growth_threshold`, "
            "and (z-score <= `declining_zscore_threshold` OR downward change-point)."
        ),
        "target_state": TrendState.DECLINING.value,
        "valid_predecessors": ["emerging", "trending", "stable", "declining"],
    },
    "stable": {
        "priority": 5,
        "condition": "Active persistent topic within normal historical variance that does not satisfy Dormant, Emerging, Trending, or Declining.",
        "target_state": TrendState.STABLE.value,
        "valid_predecessors": ["emerging", "trending", "stable", "declining", "dormant"],
    },
}


@dataclass
class TrendClassifierConfig:
    """Configurable thresholds for the 5-state trend classifier."""

    # Volume & persistence anti-noise guards
    min_total_posts: int = 5
    min_window_posts: int = 2
    min_consecutive_windows: int = 2
    require_persistent_topic: bool = True

    # Emerging thresholds (newly discovered topics only)
    emerging_max_age_windows: int = 6
    emerging_min_growth_rate: float = 0.20
    emerging_min_retention_ratio: float = 0.75

    # Trending thresholds (established & reactivated topics)
    trending_zscore_threshold: float = 2.0
    trending_growth_threshold: float = 0.50
    trending_min_sustained_windows: int = 2
    trending_reactivation_min_recent_posts: int = 5

    # Declining thresholds
    declining_zscore_threshold: float = -1.5
    declining_growth_threshold: float = -0.30
    declining_min_consecutive_windows: int = 2

    # Dormant & reactivation thresholds
    dormant_inactivity_windows: int = 4
    dormant_max_posts: int = 0
    reactivation_dormant_gap_windows: int = 3

    # Temporal indicator parameters
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)

    def __post_init__(self) -> None:
        if self.min_total_posts < 1:
            raise ValueError("min_total_posts must be >= 1")
        if self.min_window_posts < 1:
            raise ValueError("min_window_posts must be >= 1")
        if self.min_consecutive_windows < 2:
            raise ValueError(
                "min_consecutive_windows must be >= 2 to prevent single-window spikes"
            )
        if self.trending_min_sustained_windows < 2:
            raise ValueError(
                "trending_min_sustained_windows must be >= 2 to reject isolated bursts"
            )
        if self.dormant_inactivity_windows < 1:
            raise ValueError("dormant_inactivity_windows must be >= 1")
        if self.reactivation_dormant_gap_windows < 1:
            raise ValueError("reactivation_dormant_gap_windows must be >= 1")

    @classmethod
    def from_app_config(cls, trends_cfg: TrendsConfig) -> "TrendClassifierConfig":
        """Build a classifier config aligned with ``src.config.TrendsConfig``."""
        ind_cfg = IndicatorConfig(
            short_window=trends_cfg.short_rolling_windows,
            long_window=max(trends_cfg.long_rolling_windows, trends_cfg.short_rolling_windows),
            growth_pseudocount=trends_cfg.growth_pseudocount,
            zscore_window=max(trends_cfg.long_rolling_windows, 2),
            cusum_drift=trends_cfg.cusum_drift,
            cusum_threshold=trends_cfg.cusum_threshold,
        )
        return cls(
            min_total_posts=max(1, min(trends_cfg.min_volume_emerging, trends_cfg.min_volume_trending)),
            min_consecutive_windows=max(2, trends_cfg.min_consecutive_windows),
            emerging_max_age_windows=trends_cfg.emerging_max_age_windows,
            emerging_min_growth_rate=trends_cfg.emerging_growth_threshold,
            trending_zscore_threshold=trends_cfg.trending_z_score_threshold,
            trending_growth_threshold=trends_cfg.trending_growth_threshold,
            trending_reactivation_min_recent_posts=trends_cfg.min_volume_trending,
            declining_zscore_threshold=trends_cfg.declining_z_score_threshold,
            declining_growth_threshold=trends_cfg.declining_growth_threshold,
            dormant_inactivity_windows=trends_cfg.dormant_inactivity_windows,
            reactivation_dormant_gap_windows=max(1, trends_cfg.dormant_inactivity_windows),
            indicators=ind_cfg,
        )


@dataclass
class TrendClassificationResult:
    """Structured output of classifying one persistent topic at a point in time."""

    topic_id: str
    state: TrendState
    evaluated_at: datetime | None
    is_newly_discovered: bool
    is_reactivated: bool
    is_outlier_filtered: bool
    total_posts: int
    latest_window_count: int
    consecutive_active_windows: int
    trailing_inactive_windows: int
    indicators: TopicIndicators
    triggered_rules: list[str] = field(default_factory=list)
    reason: str = ""
    previous_state: TrendState | None = None
    window_size_hours: float = 24.0

    @property
    def status(self) -> str:
        """String status alias (matches schema ``status`` / ``trend_state``)."""
        return self.state.value

    def to_schema(self) -> TrendClassification:
        """Convert to canonical ``src.schemas.TrendClassification`` Pydantic model."""
        cp_score = max(
            self.indicators.latest_cusum_pos,
            self.indicators.latest_cusum_neg,
            abs(self.indicators.latest_window_shift),
        )
        cp_detected = bool(
            self.indicators.recent_upward_change_point
            or self.indicators.recent_downward_change_point
        )
        return TrendClassification(
            topic_id=self.topic_id,
            status=TopicStatus(self.state.value),
            previous_status=(
                TopicStatus(self.previous_state.value)
                if self.previous_state is not None
                else None
            ),
            evaluated_at=self.evaluated_at or datetime.now(timezone.utc),
            window_size_hours=self.window_size_hours,
            post_count_window=self.latest_window_count,
            total_post_count=self.total_posts,
            rolling_average=self.indicators.latest_short_avg,
            baseline_average=self.indicators.latest_long_avg,
            growth_rate=self.indicators.latest_baseline_growth_rate,
            z_score=self.indicators.latest_z_score,
            change_point_detected=cp_detected,
            change_point_score=cp_score,
            consecutive_active_windows=self.consecutive_active_windows,
            is_newly_discovered=self.is_newly_discovered,
            is_reactivated=self.is_reactivated,
            reason=self.reason,
            metadata={
                "is_outlier_filtered": self.is_outlier_filtered,
                "trailing_inactive_windows": self.trailing_inactive_windows,
                "triggered_rules": list(self.triggered_rules),
                "wow_growth_rate": self.indicators.latest_wow_growth_rate,
                "cusum_pos": self.indicators.latest_cusum_pos,
                "cusum_neg": self.indicators.latest_cusum_neg,
                "window_shift_score": self.indicators.latest_window_shift,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "state": self.state.value,
            "evaluated_at": self.evaluated_at.isoformat() if self.evaluated_at else None,
            "is_newly_discovered": self.is_newly_discovered,
            "is_reactivated": self.is_reactivated,
            "is_outlier_filtered": self.is_outlier_filtered,
            "total_posts": self.total_posts,
            "latest_window_count": self.latest_window_count,
            "consecutive_active_windows": self.consecutive_active_windows,
            "trailing_inactive_windows": self.trailing_inactive_windows,
            "previous_state": self.previous_state.value if self.previous_state else None,
            "triggered_rules": list(self.triggered_rules),
            "reason": self.reason,
            "indicators": self.indicators.to_summary_dict(),
        }


def _count_trailing_inactive(counts: Sequence[int], max_posts: int) -> int:
    n = 0
    for c in reversed(counts):
        if c <= max_posts:
            n += 1
        else:
            break
    return n


def _count_trailing_active(counts: Sequence[int], min_posts: int) -> int:
    n = 0
    for c in reversed(counts):
        if c >= min_posts:
            n += 1
        else:
            break
    return n


def _detect_prior_dormancy_reactivation(
    counts: Sequence[int],
    *,
    dormant_max_posts: int,
    gap_windows: int,
    min_active_posts: int,
) -> tuple[bool, int]:
    """Detect whether a topic had an earlier active life, a dormant gap, and resumed.

    Returns ``(is_reactivated, recent_active_run_sum)``.
    """
    n = len(counts)
    if n < gap_windows + 2:
        return False, 0

    # Walk backwards over the current active tail (count > dormant_max_posts)
    idx = n - 1
    if counts[idx] <= dormant_max_posts:
        return False, 0

    recent_sum = 0
    while idx >= 0 and counts[idx] > dormant_max_posts:
        recent_sum += int(counts[idx])
        idx -= 1

    # Now measure the immediately preceding inactive gap
    gap = 0
    while idx >= 0 and counts[idx] <= dormant_max_posts:
        gap += 1
        idx -= 1

    if gap < gap_windows:
        return False, 0

    # Confirm there was genuine prior activity before the dormant gap
    prior_active = any(c >= min_active_posts or c > dormant_max_posts for c in counts[: idx + 1])
    if not prior_active:
        return False, 0

    return True, recent_sum


def _coerce_state(state: TrendState | str | None) -> TrendState | None:
    if state is None:
        return None
    if isinstance(state, TrendState):
        return state
    return TrendState(str(state).strip().lower())


class TrendClassifier:
    """Rule-based, baseline-normalized 5-state trend classifier.

    Parameters
    ----------
    config:
        Optional ``TrendClassifierConfig``. Uses sensible documented defaults
        when omitted.
    """

    def __init__(self, config: TrendClassifierConfig | None = None) -> None:
        self.config: TrendClassifierConfig = config or TrendClassifierConfig()

    def classify(
        self,
        series: TopicTimeSeries,
        *,
        previous_state: TrendState | str | None = None,
        is_persistent: bool | None = None,
        is_outlier_only: bool | None = None,
    ) -> TrendClassificationResult:
        """Classify a single persistent topic's time series into a ``TrendState``."""
        cfg = self.config
        prev = _coerce_state(previous_state)
        counts = series.counts
        evaluated_at = series.windows[-1].window_end if series.windows else None
        indicators = compute_all_indicators(counts, cfg.indicators)

        effective_persistent = (
            series.is_persistent if is_persistent is None else bool(is_persistent)
        )
        effective_outlier = (
            series.is_outlier_only if is_outlier_only is None else bool(is_outlier_only)
        )

        trailing_inactive = _count_trailing_inactive(counts, cfg.dormant_max_posts)
        trailing_active = _count_trailing_active(counts, cfg.min_window_posts)
        latest_count = counts[-1] if counts else 0

        # Priority 0: Outlier micro-cluster guard
        if cfg.require_persistent_topic and (effective_outlier or not effective_persistent):
            state = (
                TrendState.DORMANT
                if (not counts or series.total_posts == 0 or trailing_inactive >= cfg.dormant_inactivity_windows)
                else TrendState.STABLE
            )
            return TrendClassificationResult(
                topic_id=series.topic_id,
                state=state,
                evaluated_at=evaluated_at,
                is_newly_discovered=False,
                is_reactivated=False,
                is_outlier_filtered=True,
                total_posts=series.total_posts,
                latest_window_count=latest_count,
                consecutive_active_windows=trailing_active,
                trailing_inactive_windows=trailing_inactive,
                indicators=indicators,
                triggered_rules=["outlier_micro_cluster_rejected"],
                reason=(
                    "Topic is flagged as outlier-only or non-persistent; "
                    "cannot qualify as Emerging or Trending."
                ),
                previous_state=prev,
                window_size_hours=series.window_hours,
            )

        # Priority 1: Dormancy check
        if not counts or series.total_posts == 0 or trailing_inactive >= cfg.dormant_inactivity_windows:
            return TrendClassificationResult(
                topic_id=series.topic_id,
                state=TrendState.DORMANT,
                evaluated_at=evaluated_at,
                is_newly_discovered=False,
                is_reactivated=False,
                is_outlier_filtered=False,
                total_posts=series.total_posts,
                latest_window_count=latest_count,
                consecutive_active_windows=trailing_active,
                trailing_inactive_windows=trailing_inactive,
                indicators=indicators,
                triggered_rules=["dormant_inactivity_timeout"],
                reason=(
                    f"Inactive for {trailing_inactive} consecutive windows "
                    f"(threshold={cfg.dormant_inactivity_windows})."
                ),
                previous_state=prev,
                window_size_hours=series.window_hours,
            )

        # Determine newly-discovered vs reactivated vs established identity
        history_reactivated, recent_run_sum = _detect_prior_dormancy_reactivation(
            counts,
            dormant_max_posts=cfg.dormant_max_posts,
            gap_windows=cfg.reactivation_dormant_gap_windows,
            min_active_posts=cfg.min_window_posts,
        )
        is_reactivated = history_reactivated or (
            prev == TrendState.DORMANT and latest_count > cfg.dormant_max_posts
        )
        if is_reactivated and recent_run_sum == 0:
            recent_run_sum = sum(counts[-max(1, trailing_active) :])

        established_prev_states = {
            TrendState.TRENDING,
            TrendState.DECLINING,
            TrendState.DORMANT,
        }
        is_newly_discovered = (
            not is_reactivated
            and len(counts) <= cfg.emerging_max_age_windows
            and prev not in established_prev_states
        )

        # Priority 2: Emerging (strictly for newly discovered topics)
        if is_newly_discovered:
            rules: list[str] = []
            has_volume = series.total_posts >= cfg.min_total_posts
            has_persistence = trailing_active >= cfg.min_consecutive_windows
            if has_volume and has_persistence and len(counts) >= 2:
                prev_count = counts[-2]
                non_collapsing = latest_count >= cfg.emerging_min_retention_ratio * prev_count
                sustained_growth = (
                    indicators.latest_baseline_growth_rate >= cfg.emerging_min_growth_rate
                    and latest_count > counts[0]
                )
                if non_collapsing and sustained_growth:
                    rules.extend(
                        [
                            "newly_discovered",
                            "min_volume_met",
                            "consecutive_windows_met",
                            "sustained_accumulation",
                        ]
                    )
                    return TrendClassificationResult(
                        topic_id=series.topic_id,
                        state=TrendState.EMERGING,
                        evaluated_at=evaluated_at,
                        is_newly_discovered=True,
                        is_reactivated=False,
                        is_outlier_filtered=False,
                        total_posts=series.total_posts,
                        latest_window_count=latest_count,
                        consecutive_active_windows=trailing_active,
                        trailing_inactive_windows=trailing_inactive,
                        indicators=indicators,
                        triggered_rules=rules,
                        reason=(
                            f"Newly discovered topic (age={len(counts)}w) with sustained "
                            f"accumulation ({series.total_posts} posts across "
                            f"{trailing_active} consecutive active windows, "
                            f"baseline_growth={indicators.latest_baseline_growth_rate:.2f})."
                        ),
                        previous_state=prev,
                    )

            return TrendClassificationResult(
                topic_id=series.topic_id,
                state=TrendState.STABLE,
                evaluated_at=evaluated_at,
                is_newly_discovered=True,
                is_reactivated=False,
                is_outlier_filtered=False,
                total_posts=series.total_posts,
                latest_window_count=latest_count,
                consecutive_active_windows=trailing_active,
                trailing_inactive_windows=trailing_inactive,
                indicators=indicators,
                triggered_rules=["new_topic_awaiting_sustained_growth"],
                reason=(
                    f"Newly discovered topic did not meet sustained emerging guards "
                    f"(total={series.total_posts}/{cfg.min_total_posts}, "
                    f"consecutive_active={trailing_active}/{cfg.min_consecutive_windows})."
                ),
                previous_state=prev,
                window_size_hours=series.window_hours,
            )

        # Priority 3: Trending (established OR reactivated topics only)
        if series.total_posts >= cfg.min_total_posts:
            # Path 3A: Reactivated after prior dormancy with sustained renewed activity
            if (
                is_reactivated
                and trailing_active >= cfg.min_consecutive_windows
                and recent_run_sum >= cfg.trending_reactivation_min_recent_posts
            ):
                return TrendClassificationResult(
                    topic_id=series.topic_id,
                    state=TrendState.TRENDING,
                    evaluated_at=evaluated_at,
                    is_newly_discovered=False,
                    is_reactivated=True,
                    is_outlier_filtered=False,
                    total_posts=series.total_posts,
                    latest_window_count=latest_count,
                    consecutive_active_windows=trailing_active,
                    trailing_inactive_windows=trailing_inactive,
                    indicators=indicators,
                    triggered_rules=[
                        "dormant_reactivation",
                        "consecutive_windows_met",
                        "renewed_growth_trending",
                    ],
                    reason=(
                        f"Previously dormant topic reactivated with {recent_run_sum} posts "
                        f"over {trailing_active} consecutive active windows "
                        f"(classified as Trending, not Emerging)."
                    ),
                    previous_state=prev,
                )

            # Path 3B: Established topic with sustained baseline-normalized surge
            k = cfg.trending_min_sustained_windows
            n = len(counts)
            if (
                trailing_active >= k
                and n >= k + cfg.indicators.zscore_min_baseline
            ):
                prior_start = max(0, n - k - cfg.indicators.long_window)
                prior_slice = counts[prior_start : n - k]
                prior_mean = float(np.mean(prior_slice))
                prior_raw_std = float(np.std(prior_slice, ddof=0))
                prior_floor = float(cfg.indicators.zscore_min_std)
                if cfg.indicators.use_poisson_std_floor:
                    prior_floor = max(prior_floor, float(np.sqrt(max(prior_mean, 0.0))))
                prior_eff_std = max(prior_raw_std, prior_floor)
                recent_slice = counts[n - k :]

                sustained_elevation = all(
                    c >= cfg.min_window_posts and c >= prior_mean + prior_eff_std
                    for c in recent_slice
                )
                rolling_up = indicators.latest_short_avg > indicators.latest_long_avg
                growth_met = (
                    indicators.latest_baseline_growth_rate >= cfg.trending_growth_threshold
                )
                stat_signal = (
                    indicators.latest_z_score >= cfg.trending_zscore_threshold
                    or (
                        indicators.max_recent_z_score >= cfg.trending_zscore_threshold
                        and indicators.recent_upward_change_point
                    )
                )

                if sustained_elevation and rolling_up and growth_met and stat_signal:
                    rules = [
                        "sustained_elevation",
                        "rolling_avg_above_baseline",
                        "baseline_growth_exceeded",
                    ]
                    if indicators.latest_z_score >= cfg.trending_zscore_threshold:
                        rules.append("zscore_threshold_exceeded")
                    if indicators.recent_upward_change_point:
                        rules.append("upward_change_point")
                    if is_reactivated:
                        rules.append("dormant_reactivation")

                    return TrendClassificationResult(
                        topic_id=series.topic_id,
                        state=TrendState.TRENDING,
                        evaluated_at=evaluated_at,
                        is_newly_discovered=False,
                        is_reactivated=is_reactivated,
                        is_outlier_filtered=False,
                        total_posts=series.total_posts,
                        latest_window_count=latest_count,
                        consecutive_active_windows=trailing_active,
                        trailing_inactive_windows=trailing_inactive,
                        indicators=indicators,
                        triggered_rules=rules,
                        reason=(
                            f"Sustained baseline-normalized growth over {k} windows "
                            f"(prior_mean={prior_mean:.2f}, z={indicators.latest_z_score:.2f}, "
                            f"max_recent_z={indicators.max_recent_z_score:.2f}, "
                            f"baseline_growth={indicators.latest_baseline_growth_rate:.2f})."
                        ),
                        previous_state=prev,
                    )

        # Priority 4: Declining
        k_dec = cfg.declining_min_consecutive_windows
        n = len(counts)
        if n >= k_dec + cfg.indicators.zscore_min_baseline:
            prior_start = max(0, n - k_dec - cfg.indicators.long_window)
            prior_slice = counts[prior_start : n - k_dec]
            prior_mean = float(np.mean(prior_slice))
            recent_slice = counts[n - k_dec :]

            if prior_mean > 0:
                sustained_drop = all(c < prior_mean for c in recent_slice)
                rolling_down = indicators.latest_short_avg < indicators.latest_long_avg
                growth_drop = (
                    indicators.latest_baseline_growth_rate <= cfg.declining_growth_threshold
                )
                stat_drop = (
                    indicators.latest_z_score <= cfg.declining_zscore_threshold
                    or indicators.min_recent_z_score <= cfg.declining_zscore_threshold
                    or indicators.recent_downward_change_point
                )
                if sustained_drop and rolling_down and growth_drop and stat_drop:
                    rules = [
                        "sustained_drop_below_baseline",
                        "rolling_avg_below_baseline",
                        "negative_baseline_growth",
                    ]
                    if indicators.min_recent_z_score <= cfg.declining_zscore_threshold:
                        rules.append("negative_zscore_exceeded")
                    if indicators.recent_downward_change_point:
                        rules.append("downward_change_point")

                    return TrendClassificationResult(
                        topic_id=series.topic_id,
                        state=TrendState.DECLINING,
                        evaluated_at=evaluated_at,
                        is_newly_discovered=False,
                        is_reactivated=is_reactivated,
                        is_outlier_filtered=False,
                        total_posts=series.total_posts,
                        latest_window_count=latest_count,
                        consecutive_active_windows=trailing_active,
                        trailing_inactive_windows=trailing_inactive,
                        indicators=indicators,
                        triggered_rules=rules,
                        reason=(
                            f"Sustained decline below prior baseline ({prior_mean:.2f}) "
                            f"over {k_dec} windows (z={indicators.latest_z_score:.2f}, "
                            f"baseline_growth={indicators.latest_baseline_growth_rate:.2f})."
                        ),
                        previous_state=prev,
                    )

        # Priority 5: Stable (default for active topics within normal variance)
        return TrendClassificationResult(
            topic_id=series.topic_id,
            state=TrendState.STABLE,
            evaluated_at=evaluated_at,
            is_newly_discovered=False,
            is_reactivated=is_reactivated,
            is_outlier_filtered=False,
            total_posts=series.total_posts,
            latest_window_count=latest_count,
            consecutive_active_windows=trailing_active,
            trailing_inactive_windows=trailing_inactive,
            indicators=indicators,
            triggered_rules=["within_normal_variance"],
            reason=(
                f"Activity within normal historical variance "
                f"(z={indicators.latest_z_score:.2f}, "
                f"baseline_growth={indicators.latest_baseline_growth_rate:.2f})."
            ),
            previous_state=prev,
        )

    def classify_many(
        self,
        series_map: Mapping[str, TopicTimeSeries],
        *,
        previous_states: Mapping[str, TrendState | str] | None = None,
    ) -> dict[str, TrendClassificationResult]:
        """Classify a collection of persistent topics independently."""
        prev_map = previous_states or {}
        return {
            topic_id: self.classify(series, previous_state=prev_map.get(topic_id))
            for topic_id, series in series_map.items()
        }

    def classify_chronological_history(
        self,
        series: TopicTimeSeries,
    ) -> list[TrendClassificationResult]:
        """Step chronologically window-by-window through a topic's history.

        At each window ``t``, only windows ``0..t`` are visible (strictly
        causal, zero future leakage), passing the state at ``t-1`` as
        ``previous_state`` to ``t``.
        """
        results: list[TrendClassificationResult] = []
        prev_state: TrendState | None = None
        for idx in range(len(series.windows)):
            prefix_windows = series.windows[: idx + 1]
            sub_series = TopicTimeSeries(
                topic_id=series.topic_id,
                window_hours=series.window_hours,
                first_seen=series.first_seen,
                last_seen=prefix_windows[-1].last_seen or series.first_seen,
                total_posts=prefix_windows[-1].cumulative_count,
                windows=prefix_windows,
                cumulative_platform_distribution=series.cumulative_platform_distribution,
                is_persistent=series.is_persistent,
                is_outlier_only=series.is_outlier_only,
            )
            res = self.classify(sub_series, previous_state=prev_state)
            results.append(res)
            prev_state = res.state
        return results

    def build_activity_windows(
        self,
        series: TopicTimeSeries,
    ) -> list[TopicActivityWindow]:
        """Build canonical ``src.schemas.TopicActivityWindow`` rows for persistence/API.

        Evaluates chronological states window-by-window (strictly causal) and
        combines each ``AggregatedWindow`` with its causal indicators and
        assigned ``TopicStatus``.
        """
        if not series.windows:
            return []
        history = self.classify_chronological_history(series)
        indicators = compute_all_indicators(series.counts, self.config.indicators)
        cp_by_idx = {ev.window_index: ev for ev in indicators.change_points}

        rows: list[TopicActivityWindow] = []
        for idx, (win, cls_res) in enumerate(zip(series.windows, history)):
            cp_ev = cp_by_idx.get(idx)
            cp_score = (
                cp_ev.magnitude
                if cp_ev is not None
                else max(
                    indicators.cusum_pos[idx],
                    indicators.cusum_neg[idx],
                    abs(indicators.window_shift_scores[idx]),
                )
            )
            rows.append(
                TopicActivityWindow(
                    topic_id=win.topic_id,
                    time_window=win.window_start,
                    window_size_hours=win.window_hours,
                    post_count=win.post_count,
                    cumulative_post_count=win.cumulative_count,
                    arrival_rate=win.arrival_rate,
                    volume_delta=float(win.volume_delta),
                    growth_rate=indicators.baseline_growth_rate[idx],
                    rolling_average=indicators.short_rolling_avg[idx],
                    long_rolling_average=indicators.long_rolling_avg[idx],
                    z_score=indicators.z_scores[idx],
                    change_point_score=float(cp_score),
                    change_point_detected=cp_ev is not None,
                    trend_status=TopicStatus(cls_res.state.value),
                    platform_distribution=dict(win.platform_distribution),
                )
            )
        return rows
