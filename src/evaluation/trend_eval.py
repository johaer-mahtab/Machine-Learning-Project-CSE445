"""Strictly chronological evaluation harness for Emerging Trend Detection.

Covers Section 2 of ``.agent/08-evaluation-testing.md``:
- NEVER uses random splits on time-dependent data; always evaluates in strict
  chronological window-by-window order (zero future leakage).
- Measures:
  1. Planted / known emerging & trending topic identification (recall, precision, F1)
  2. Detection delay (windows from onset to first Emerging/Trending detection)
  3. False positive rate on noise, spikes, outlier micro-clusters, and flat huge topics
  4. Sudden surge responsiveness (z-score & change-point detection rates)
  5. Temporary spike vs. sustained growth discrimination
  6. Newly-discovered Emerging vs. dormant-reactivated Trending accuracy
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np

from src.trends.aggregator import TopicActivityAggregator, TopicTimeSeries
from src.trends.classifier import (
    TrendClassificationResult,
    TrendClassifier,
    TrendClassifierConfig,
    TrendState,
)

ScenarioCategory = Literal[
    "emerging",
    "trending_surge",
    "reactivated_trending",
    "temporary_spike",
    "flat_high_volume",
    "stable_normal",
    "declining",
    "dormant",
    "outlier_noise",
]


@dataclass(frozen=True)
class ChronologicalBenchmarkTopic:
    """A single labeled chronological topic scenario for trend evaluation."""

    topic_id: str
    category: ScenarioCategory
    counts: tuple[int, ...]
    onset_window: int | None = None
    expected_final_state: TrendState = TrendState.STABLE
    is_persistent: bool = True
    is_outlier_only: bool = False
    is_sudden_surge: bool = False
    window_hours: float = 6.0
    description: str = ""

    def to_time_series(self, start_time: datetime | None = None) -> TopicTimeSeries:
        return TopicActivityAggregator.from_window_counts(
            self.topic_id,
            self.counts,
            window=self.window_hours,
            start_time=start_time or datetime(2026, 10, 1, tzinfo=timezone.utc),
            is_persistent=self.is_persistent,
            is_outlier_only=self.is_outlier_only,
        )


@dataclass
class PerTopicEvalRecord:
    """Chronological evaluation outcome for one benchmark topic."""

    topic_id: str
    category: ScenarioCategory
    expected_final_state: str
    predicted_final_state: str
    state_history: list[str]
    onset_window: int | None
    first_detection_window: int | None
    detection_delay_windows: int | None
    ever_flagged_positive: bool
    false_positive: bool
    peak_z_score: float
    upward_change_point_triggered: bool
    final_is_newly_discovered: bool
    final_is_reactivated: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "category": self.category,
            "expected_final_state": self.expected_final_state,
            "predicted_final_state": self.predicted_final_state,
            "state_history": list(self.state_history),
            "onset_window": self.onset_window,
            "first_detection_window": self.first_detection_window,
            "detection_delay_windows": self.detection_delay_windows,
            "ever_flagged_positive": self.ever_flagged_positive,
            "false_positive": self.false_positive,
            "peak_z_score": round(self.peak_z_score, 4),
            "upward_change_point_triggered": self.upward_change_point_triggered,
            "final_is_newly_discovered": self.final_is_newly_discovered,
            "final_is_reactivated": self.final_is_reactivated,
            "passed": self.passed,
        }


@dataclass
class TrendEvalResult:
    """Aggregate chronological benchmark evaluation report."""

    evaluation_mode: str = "strictly_chronological_causal"
    total_scenarios: int = 0
    emerging_recall: float = 0.0
    trending_recall: float = 0.0
    overall_positive_recall: float = 0.0
    overall_positive_precision: float = 0.0
    overall_positive_f1: float = 0.0
    mean_detection_delay_windows: float | None = None
    median_detection_delay_windows: float | None = None
    max_detection_delay_windows: int | None = None
    false_positive_rate: float = 0.0
    false_positive_count: int = 0
    negative_scenario_count: int = 0
    surge_responsiveness_rate: float = 0.0
    surge_change_point_rate: float = 0.0
    mean_surge_peak_z_score: float | None = None
    temporary_spike_rejection_rate: float = 0.0
    sustained_growth_acceptance_rate: float = 0.0
    spike_vs_sustained_f1: float = 0.0
    reactivation_distinction_accuracy: float = 0.0
    outlier_rejection_rate: float = 0.0
    high_volume_flat_rejection_rate: float = 0.0
    scenario_pass_rate: float = 0.0
    per_topic: list[PerTopicEvalRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def _r(val: float | None) -> float | None:
            return None if val is None else round(float(val), 4)

        return {
            "evaluation_mode": self.evaluation_mode,
            "total_scenarios": self.total_scenarios,
            "emerging_recall": _r(self.emerging_recall),
            "trending_recall": _r(self.trending_recall),
            "overall_positive_recall": _r(self.overall_positive_recall),
            "overall_positive_precision": _r(self.overall_positive_precision),
            "overall_positive_f1": _r(self.overall_positive_f1),
            "mean_detection_delay_windows": _r(self.mean_detection_delay_windows),
            "median_detection_delay_windows": _r(self.median_detection_delay_windows),
            "max_detection_delay_windows": self.max_detection_delay_windows,
            "false_positive_rate": _r(self.false_positive_rate),
            "false_positive_count": self.false_positive_count,
            "negative_scenario_count": self.negative_scenario_count,
            "surge_responsiveness_rate": _r(self.surge_responsiveness_rate),
            "surge_change_point_rate": _r(self.surge_change_point_rate),
            "mean_surge_peak_z_score": _r(self.mean_surge_peak_z_score),
            "temporary_spike_rejection_rate": _r(self.temporary_spike_rejection_rate),
            "sustained_growth_acceptance_rate": _r(self.sustained_growth_acceptance_rate),
            "spike_vs_sustained_f1": _r(self.spike_vs_sustained_f1),
            "reactivation_distinction_accuracy": _r(self.reactivation_distinction_accuracy),
            "outlier_rejection_rate": _r(self.outlier_rejection_rate),
            "high_volume_flat_rejection_rate": _r(self.high_volume_flat_rejection_rate),
            "scenario_pass_rate": _r(self.scenario_pass_rate),
            "per_topic": [r.to_dict() for r in self.per_topic],
        }


def build_standard_chronological_benchmark(
    seed: int = 42,
) -> list[ChronologicalBenchmarkTopic]:
    """Build a deterministic, seeded chronological benchmark suite.

    Covers planted emerging topics, sustained surges (niche + large),
    temporary 1-window spikes, flat high-volume topics, stable topics with
    realistic count noise, declining topics, dormant topics, dormant
    reactivations, and outlier micro-cluster bursts.
    """
    rng = np.random.default_rng(seed)

    def _noisy_flat(base: int, length: int, scale: float = 1.0) -> list[int]:
        noise = rng.normal(0.0, scale, size=length)
        return [max(1, int(round(base + n))) for n in noise]

    scenarios: list[ChronologicalBenchmarkTopic] = [
        # --- Planted Emerging Topics (newly discovered, sustained accumulation) ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_emerging_fast",
            category="emerging",
            counts=(3, 6, 11, 16),
            onset_window=0,
            expected_final_state=TrendState.EMERGING,
            description="Newly discovered topic ramping rapidly over 4 windows.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_emerging_moderate",
            category="emerging",
            counts=(2, 4, 6),
            onset_window=0,
            expected_final_state=TrendState.EMERGING,
            description="Newly discovered niche topic with steady sustained accumulation.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_emerging_gradual",
            category="emerging",
            counts=(3, 4, 6, 9, 12),
            onset_window=0,
            expected_final_state=TrendState.EMERGING,
            description="Newly discovered topic growing steadily across 5 windows.",
        ),
        # --- Planted Trending Surges (established topics, sudden + sustained growth) ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_trending_niche_jump",
            category="trending_surge",
            counts=tuple(_noisy_flat(5, 7, 0.6) + [35, 42, 46]),
            onset_window=7,
            expected_final_state=TrendState.TRENDING,
            is_sudden_surge=True,
            description="Niche topic jumping from ~5 to ~40 posts/window (baseline normalization).",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_trending_step_surge",
            category="trending_surge",
            counts=tuple(_noisy_flat(12, 8, 1.0) + [45, 52, 58]),
            onset_window=8,
            expected_final_state=TrendState.TRENDING,
            is_sudden_surge=True,
            description="Established topic experiencing a sudden 4x step surge.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_trending_high_baseline_surge",
            category="trending_surge",
            counts=tuple(_noisy_flat(60, 7, 3.0) + [150, 175, 190]),
            onset_window=7,
            expected_final_state=TrendState.TRENDING,
            is_sudden_surge=True,
            description="Large established topic surging 3x above its own high baseline.",
        ),
        # --- Dormant -> Reactivated Trending (MUST be Trending, NEVER Emerging) ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_reactivated_1",
            category="reactivated_trending",
            counts=(10, 12, 9, 0, 0, 0, 0, 8, 14),
            onset_window=7,
            expected_final_state=TrendState.TRENDING,
            is_sudden_surge=True,
            description="Previously active topic dormant for 4 windows then resurging.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_reactivated_2",
            category="reactivated_trending",
            counts=(15, 18, 14, 0, 0, 0, 0, 0, 12, 20, 24),
            onset_window=8,
            expected_final_state=TrendState.TRENDING,
            is_sudden_surge=True,
            description="Dormant topic reactivated with sustained multi-window growth.",
        ),
        # --- Temporary 1-Window Spikes (MUST NOT trigger Emerging/Trending) ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_spike_established_1",
            category="temporary_spike",
            counts=(5, 5, 6, 4, 5, 5, 5, 55, 5, 5),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Single-window viral spike that immediately reverts to baseline.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_spike_established_2",
            category="temporary_spike",
            counts=(10, 11, 9, 10, 10, 11, 10, 80, 9),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Brief 8x spike lasting only one window.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_spike_new_burst",
            category="temporary_spike",
            counts=(20, 0),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Isolated single-window burst on a brand-new topic with no follow-up.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_spike_spam_blip",
            category="temporary_spike",
            counts=(2, 2, 2, 2, 2, 2, 2, 30, 1, 2),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Low-volume topic hit by a one-window spam blip.",
        ),
        # --- High-Volume Flat Topics (MUST stay Stable, NEVER Trending) ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_flat_huge_200",
            category="flat_high_volume",
            counts=tuple(_noisy_flat(200, 10, 4.0)),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Huge popular topic steady around 200 posts/window.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_flat_huge_500",
            category="flat_high_volume",
            counts=tuple(_noisy_flat(500, 10, 8.0)),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Mega topic steady around 500 posts/window.",
        ),
        # --- Normal Stable Topics ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_stable_small",
            category="stable_normal",
            counts=tuple(_noisy_flat(8, 10, 0.8)),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Normal steady topic around 8 posts/window.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_stable_medium",
            category="stable_normal",
            counts=tuple(_noisy_flat(25, 10, 1.5)),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            description="Normal steady topic around 25 posts/window.",
        ),
        # --- Outlier Micro-Cluster Noise (MUST NEVER trigger Emerging/Trending) ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_outlier_mc_1",
            category="outlier_noise",
            counts=(4, 9, 15),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            is_persistent=False,
            is_outlier_only=True,
            description="Unpromoted outlier micro-cluster must never be Emerging/Trending.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_outlier_mc_2",
            category="outlier_noise",
            counts=(2, 2, 2, 2, 2, 2, 2, 25, 30),
            onset_window=None,
            expected_final_state=TrendState.STABLE,
            is_persistent=False,
            is_outlier_only=True,
            description="Non-persistent outlier cluster surging must still be rejected.",
        ),
        # --- Declining & Dormant Topics ---
        ChronologicalBenchmarkTopic(
            topic_id="bench_declining_1",
            category="declining",
            counts=(35, 34, 36, 33, 35, 32, 14, 9, 6),
            onset_window=None,
            expected_final_state=TrendState.DECLINING,
            description="Established topic experiencing sustained decline.",
        ),
        ChronologicalBenchmarkTopic(
            topic_id="bench_dormant_1",
            category="dormant",
            counts=(15, 18, 12, 5, 0, 0, 0, 0),
            onset_window=None,
            expected_final_state=TrendState.DORMANT,
            description="Previously active topic with 4 consecutive zero-activity windows.",
        ),
    ]
    return scenarios


def evaluate_trend_detection_chronological(
    scenarios: Sequence[ChronologicalBenchmarkTopic] | None = None,
    classifier: TrendClassifier | None = None,
    *,
    seed: int = 42,
) -> TrendEvalResult:
    """Run strictly chronological causal evaluation across all benchmark scenarios."""
    bench = (
        list(scenarios)
        if scenarios is not None
        else build_standard_chronological_benchmark(seed=seed)
    )
    clf = classifier or TrendClassifier(TrendClassifierConfig())

    positive_categories = {"emerging", "trending_surge", "reactivated_trending"}
    negative_categories = {
        "temporary_spike",
        "flat_high_volume",
        "stable_normal",
        "declining",
        "dormant",
        "outlier_noise",
    }

    records: list[PerTopicEvalRecord] = []
    delays: list[int] = []

    tp_pos = 0
    fn_pos = 0
    fp_neg = 0
    tn_neg = 0

    em_total = em_hit = 0
    tr_total = tr_hit = 0
    surge_total = surge_hit = surge_cp_hit = 0
    surge_peak_zs: list[float] = []
    spike_total = spike_rejected = 0
    sustained_total = sustained_accepted = 0
    react_total = react_exact = 0
    outlier_total = outlier_rejected = 0
    flat_huge_total = flat_huge_rejected = 0

    for sc in bench:
        ts = sc.to_time_series()
        # Strictly chronological causal step-through (no future leakage)
        history: list[TrendClassificationResult] = clf.classify_chronological_history(ts)
        states = [h.state for h in history]
        final_res = history[-1]

        peak_z = max((h.indicators.latest_z_score for h in history), default=0.0)
        up_cp = any(h.indicators.recent_upward_change_point for h in history)

        # Positive alert means Emerging or Trending
        positive_indices = [
            i
            for i, st in enumerate(states)
            if st in {TrendState.EMERGING, TrendState.TRENDING}
        ]
        ever_positive = len(positive_indices) > 0

        # Detection window at or after onset_window
        first_det: int | None = None
        delay: int | None = None
        if sc.onset_window is not None:
            for idx in positive_indices:
                if idx >= sc.onset_window:
                    first_det = idx
                    delay = idx - sc.onset_window
                    break

        is_fp = (sc.category in negative_categories) and ever_positive

        if sc.category in positive_categories:
            detected_correctly = (
                final_res.state == sc.expected_final_state and first_det is not None
            )
            if sc.category == "reactivated_trending":
                detected_correctly = (
                    detected_correctly
                    and final_res.is_reactivated
                    and not final_res.is_newly_discovered
                )
            if sc.category == "emerging":
                detected_correctly = (
                    detected_correctly
                    and final_res.is_newly_discovered
                    and not final_res.is_reactivated
                )

            if detected_correctly:
                tp_pos += 1
                if delay is not None:
                    delays.append(delay)
            else:
                fn_pos += 1
            passed = detected_correctly
        else:
            if is_fp:
                fp_neg += 1
            else:
                tn_neg += 1
            passed = (not is_fp) and (final_res.state == sc.expected_final_state)

        # Category-specific metrics
        if sc.category == "emerging":
            em_total += 1
            if passed:
                em_hit += 1
            sustained_total += 1
            if ever_positive and final_res.state == TrendState.EMERGING:
                sustained_accepted += 1
        elif sc.category in {"trending_surge", "reactivated_trending"}:
            tr_total += 1
            if passed:
                tr_hit += 1
            sustained_total += 1
            if ever_positive and final_res.state == TrendState.TRENDING:
                sustained_accepted += 1

        if sc.is_sudden_surge:
            surge_total += 1
            surge_peak_zs.append(peak_z)
            if first_det is not None:
                surge_hit += 1
            if up_cp:
                surge_cp_hit += 1

        if sc.category == "temporary_spike":
            spike_total += 1
            if not ever_positive:
                spike_rejected += 1

        if sc.category == "reactivated_trending":
            react_total += 1
            if (
                final_res.state == TrendState.TRENDING
                and final_res.is_reactivated
                and not final_res.is_newly_discovered
            ):
                react_exact += 1

        if sc.category == "outlier_noise":
            outlier_total += 1
            if not ever_positive:
                outlier_rejected += 1

        if sc.category == "flat_high_volume":
            flat_huge_total += 1
            if not ever_positive and final_res.state == TrendState.STABLE:
                flat_huge_rejected += 1

        records.append(
            PerTopicEvalRecord(
                topic_id=sc.topic_id,
                category=sc.category,
                expected_final_state=sc.expected_final_state.value,
                predicted_final_state=final_res.state.value,
                state_history=[s.value for s in states],
                onset_window=sc.onset_window,
                first_detection_window=first_det,
                detection_delay_windows=delay,
                ever_flagged_positive=ever_positive,
                false_positive=is_fp,
                peak_z_score=peak_z,
                upward_change_point_triggered=up_cp,
                final_is_newly_discovered=final_res.is_newly_discovered,
                final_is_reactivated=final_res.is_reactivated,
                passed=passed,
            )
        )

    pos_recall = tp_pos / max(1, tp_pos + fn_pos)
    pos_precision = tp_pos / max(1, tp_pos + fp_neg)
    pos_f1 = (
        (2.0 * pos_precision * pos_recall / (pos_precision + pos_recall))
        if (pos_precision + pos_recall) > 0
        else 0.0
    )
    neg_total = fp_neg + tn_neg
    fpr = fp_neg / max(1, neg_total)

    spike_fp = spike_total - spike_rejected
    svs_prec = sustained_accepted / max(1, sustained_accepted + spike_fp)
    svs_rec = sustained_accepted / max(1, sustained_total)
    svs_f1 = (
        (2.0 * svs_prec * svs_rec / (svs_prec + svs_rec))
        if (svs_prec + svs_rec) > 0
        else 0.0
    )

    return TrendEvalResult(
        total_scenarios=len(bench),
        emerging_recall=em_hit / max(1, em_total),
        trending_recall=tr_hit / max(1, tr_total),
        overall_positive_recall=pos_recall,
        overall_positive_precision=pos_precision,
        overall_positive_f1=pos_f1,
        mean_detection_delay_windows=float(np.mean(delays)) if delays else None,
        median_detection_delay_windows=float(np.median(delays)) if delays else None,
        max_detection_delay_windows=int(max(delays)) if delays else None,
        false_positive_rate=fpr,
        false_positive_count=fp_neg,
        negative_scenario_count=neg_total,
        surge_responsiveness_rate=surge_hit / max(1, surge_total),
        surge_change_point_rate=surge_cp_hit / max(1, surge_total),
        mean_surge_peak_z_score=float(np.mean(surge_peak_zs)) if surge_peak_zs else None,
        temporary_spike_rejection_rate=spike_rejected / max(1, spike_total),
        sustained_growth_acceptance_rate=sustained_accepted / max(1, sustained_total),
        spike_vs_sustained_f1=svs_f1,
        reactivation_distinction_accuracy=react_exact / max(1, react_total),
        outlier_rejection_rate=outlier_rejected / max(1, outlier_total),
        high_volume_flat_rejection_rate=flat_huge_rejected / max(1, flat_huge_total),
        scenario_pass_rate=sum(1 for r in records if r.passed) / max(1, len(records)),
        per_topic=records,
    )


def evaluate_real_stream_trends(
    records: Iterable[Mapping[str, Any]],
    *,
    window: str | float = "6h",
    classifier: TrendClassifier | None = None,
) -> dict[str, Any]:
    """Run strictly chronological aggregation & trend classification on a real stream.

    Enforces chronological ordering by timestamp (never random splits) and
    summarizes state distribution, change-points, and per-topic trend outcomes.
    """
    agg = TopicActivityAggregator(window=window)
    series_map = agg.aggregate(records)
    clf = classifier or TrendClassifier(TrendClassifierConfig())

    state_counts: dict[str, int] = {st.value: 0 for st in TrendState}
    topics_summary: list[dict[str, Any]] = []
    cp_topics = 0

    for tid, series in sorted(series_map.items()):
        history = clf.classify_chronological_history(series)
        final = history[-1]
        state_counts[final.state.value] += 1
        if final.indicators.change_points:
            cp_topics += 1
        topics_summary.append(
            {
                "topic_id": tid,
                "total_posts": series.total_posts,
                "num_windows": series.num_windows,
                "final_state": final.state.value,
                "is_newly_discovered": final.is_newly_discovered,
                "is_reactivated": final.is_reactivated,
                "latest_z_score": round(final.indicators.latest_z_score, 4),
                "latest_growth_rate": round(final.indicators.latest_baseline_growth_rate, 4),
                "num_change_points": len(final.indicators.change_points),
                "state_trajectory": [h.state.value for h in history],
                "reason": final.reason,
            }
        )

    return {
        "evaluation_mode": "strictly_chronological_real_stream",
        "window_hours": agg.window_hours,
        "total_topics": len(series_map),
        "state_distribution": state_counts,
        "topics_with_change_points": cp_topics,
        "topics": topics_summary,
    }
