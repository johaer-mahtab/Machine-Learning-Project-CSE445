"""Comprehensive tests for the Emerging Trend Detection module (src/trends/).

Covers:
- Configurable window aggregation (1h, 6h, daily), zero-gap filling, platform
  distribution, arrival rates, deltas, deduplication, and EmbeddedPost schema support
- All 4 temporal indicators: rolling averages, smoothed growth rates,
  baseline-normalized causal Z-scores, and change-point detection (CUSUM +
  sliding-window mean/variance shift)
- All 5 trend states: emerging, trending, stable, declining, dormant
- Baseline normalization (niche jump vs flat huge topic)
- Single-window spike rejection & outlier micro-cluster guard
- Newly discovered Emerging vs dormant-reactivated Trending distinction
- Schema interoperability with src/schemas.py and src/config.py
- Strict independence from src/clustering (DenStream)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import load_config
from src.schemas import (
    EmbeddedPost,
    TopicActivityWindow,
    TopicStatus,
    TrendClassification,
)
from src.trends import (
    IndicatorConfig,
    STATE_TRANSITION_RULES,
    TopicActivityAggregator,
    TopicPostEvent,
    TrendClassifier,
    TrendClassifierConfig,
    TrendState,
    compute_all_indicators,
    compute_growth_rates,
    compute_rolling_averages,
    compute_z_scores,
    detect_change_points,
    parse_window_hours,
)


class TestWindowParsingAndAggregator:
    def test_parse_window_specs(self) -> None:
        assert parse_window_hours("1h") == 1.0
        assert parse_window_hours("hourly") == 1.0
        assert parse_window_hours("6h") == 6.0
        assert parse_window_hours("24h") == 24.0
        assert parse_window_hours("daily") == 24.0
        assert parse_window_hours("1d") == 24.0
        assert parse_window_hours(timedelta(hours=12)) == 12.0
        assert parse_window_hours(0.5) == 0.5
        with pytest.raises(ValueError):
            parse_window_hours("0h")
        with pytest.raises(ValueError):
            parse_window_hours("invalid")

    def test_aggregate_metrics_and_gap_filling(self) -> None:
        base = datetime(2026, 10, 18, 0, 0, tzinfo=timezone.utc)
        records = [
            {"topic_id": "t1", "timestamp": base + timedelta(minutes=10), "platform": "reddit", "post_id": "p1"},
            {"topic_id": "t1", "timestamp": base + timedelta(minutes=25), "platform": "youtube", "post_id": "p2"},
            # Duplicate post_id in same topic should be ignored
            {"topic_id": "t1", "timestamp": base + timedelta(minutes=25), "platform": "youtube", "post_id": "p2"},
            # Skip window 1 (01:00..02:00 -> 0 posts), add 4 posts in window 2
            {"topic_id": "t1", "timestamp": base + timedelta(hours=2, minutes=5), "platform": "reddit", "post_id": "p3"},
            {"topic_id": "t1", "timestamp": base + timedelta(hours=2, minutes=15), "platform": "reddit", "post_id": "p4"},
            {"topic_id": "t1", "timestamp": base + timedelta(hours=2, minutes=30), "platform": "x", "post_id": "p5"},
            {"topic_id": "t1", "timestamp": base + timedelta(hours=2, minutes=45), "platform": "reddit", "post_id": "p6"},
            # Noise / unassigned / outlier records should be skipped
            {"topic_id": None, "timestamp": base + timedelta(hours=1), "platform": "reddit", "post_id": "n1"},
            {"topic_id": -1, "timestamp": base + timedelta(hours=1), "platform": "reddit", "post_id": "n2"},
            {"topic_id": "outlier_t", "timestamp": base + timedelta(hours=1), "platform": "reddit", "post_id": "o1", "is_outlier_only": True},
        ]
        agg = TopicActivityAggregator(window="1h")
        result = agg.aggregate(records, reference_time=base + timedelta(hours=3, minutes=5))

        assert list(result.keys()) == ["t1"]
        ts = result["t1"]
        assert ts.total_posts == 6
        assert ts.first_seen == base + timedelta(minutes=10)
        assert ts.last_seen == base + timedelta(hours=2, minutes=45)
        assert ts.counts == [2, 0, 4, 0]
        assert [w.cumulative_count for w in ts.windows] == [2, 2, 6, 6]
        assert [w.volume_delta for w in ts.windows] == [0, -2, 4, -4]
        assert ts.windows[0].arrival_rate == pytest.approx(2.0)
        assert ts.windows[0].platform_distribution == {"reddit": 1, "youtube": 1}
        assert ts.windows[0].platform_shares == {"reddit": 0.5, "youtube": 0.5}
        assert ts.windows[2].platform_distribution == {"reddit": 3, "x": 1}
        assert ts.cumulative_platform_distribution == {"reddit": 4, "x": 1, "youtube": 1}

    def test_aggregate_embedded_post_schema_objects(self) -> None:
        base = datetime(2026, 10, 18, 0, 0, tzinfo=timezone.utc)
        posts = [
            EmbeddedPost(
                post_id=f"reddit:{i}",
                timestamp=base + timedelta(hours=6 * (i // 2)),
                embedding=[0.0] * 384,
                platform="reddit",
                persistent_topic_id="topic-space",
            )
            for i in range(6)
        ]
        agg = TopicActivityAggregator(window="6h")
        series_map = agg.aggregate(posts)
        assert "topic-space" in series_map
        ts = series_map["topic-space"]
        assert ts.counts == [2, 2, 2]
        assert ts.windows[0].arrival_rate == pytest.approx(2.0 / 6.0)


class TestTemporalIndicators:
    def test_rolling_averages(self) -> None:
        short_avg, long_avg, ratio = compute_rolling_averages(
            [10, 10, 10, 10, 30, 30], short_window=2, long_window=6, pseudocount=1.0
        )
        assert short_avg[-1] == pytest.approx(30.0)
        assert long_avg[-1] == pytest.approx(100.0 / 6.0)
        assert ratio[-1] > 1.5

    def test_smoothed_growth_rates_handle_zero_baseline(self) -> None:
        wow, base_growth = compute_growth_rates(
            [0, 0, 1, 5, 10], short_window=2, long_window=4, pseudocount=1.0
        )
        assert wow[0] == 0.0
        assert wow[1] == 0.0
        # 0 -> 1 with pseudocount=1 gives (1-0)/(0+1)=1.0, finite & bounded
        assert wow[2] == pytest.approx(1.0)
        assert wow[3] == pytest.approx((5 - 1) / (1 + 1))
        assert base_growth[-1] > 2.0

    def test_z_score_baseline_normalization_niche_vs_huge_flat(self) -> None:
        niche_jump = [5, 5, 4, 6, 5, 5, 40]
        huge_flat = [200, 198, 202, 200, 199, 201, 203]

        z_niche, _, _ = compute_z_scores(niche_jump)
        z_huge, _, _ = compute_z_scores(huge_flat)

        # Niche jump 5 -> 40 must produce a very large Z-score
        assert z_niche[-1] > 10.0
        # Huge topic fluctuating 200 -> 203 must stay near zero
        assert abs(z_huge[-1]) < 0.5

    def test_change_point_detection_cusum_and_sliding_window(self) -> None:
        surge_series = [4, 5, 5, 4, 5, 6, 25, 30, 32]
        ind_up = compute_all_indicators(surge_series)
        assert ind_up.recent_upward_change_point is True
        assert any(
            ev.direction == "up" and ev.method in {"cusum", "sliding_window", "both"}
            for ev in ind_up.change_points
        )
        assert ind_up.latest_cusum_pos > 4.0
        assert ind_up.latest_window_shift > 2.5

        drop_series = [30, 32, 29, 31, 30, 28, 8, 6, 5]
        ind_down = compute_all_indicators(drop_series)
        assert ind_down.recent_downward_change_point is True
        assert any(ev.direction == "down" for ev in ind_down.change_points)
        assert ind_down.latest_cusum_neg > 4.0
        assert ind_down.latest_window_shift < -2.5

        # Strictly flat series should produce zero change-points
        flat_ind = compute_all_indicators([20, 20, 20, 20, 20, 20, 20, 20])
        assert flat_ind.change_points == []


class TestFiveStateClassifier:
    def setup_method(self) -> None:
        self.classifier = TrendClassifier(TrendClassifierConfig())

    def test_all_five_states(self) -> None:
        # 1. Emerging: newly discovered topic with sustained accumulation
        emerging_series = TopicActivityAggregator.from_window_counts(
            "t_emerging", [3, 5, 8], window="6h"
        )
        res_em = self.classifier.classify(emerging_series)
        assert res_em.state == TrendState.EMERGING
        assert res_em.is_newly_discovered is True
        assert res_em.is_reactivated is False

        # 2. Trending: established topic experiencing sustained baseline-normalized surge
        trending_series = TopicActivityAggregator.from_window_counts(
            "t_trending", [5, 5, 4, 6, 5, 5, 5, 25, 35], window="6h"
        )
        res_tr = self.classifier.classify(trending_series)
        assert res_tr.state == TrendState.TRENDING
        assert res_tr.is_newly_discovered is False
        assert res_tr.is_reactivated is False

        # 3. Stable: consistent activity within normal variance
        stable_series = TopicActivityAggregator.from_window_counts(
            "t_stable", [15, 14, 16, 15, 16, 14, 15, 15, 16], window="6h"
        )
        res_st = self.classifier.classify(stable_series)
        assert res_st.state == TrendState.STABLE

        # 4. Declining: sustained decrease below prior baseline
        declining_series = TopicActivityAggregator.from_window_counts(
            "t_declining", [30, 32, 29, 31, 30, 28, 12, 8, 5], window="6h"
        )
        res_dec = self.classifier.classify(declining_series)
        assert res_dec.state == TrendState.DECLINING

        # 5. Dormant: sustained inactivity timeout
        dormant_series = TopicActivityAggregator.from_window_counts(
            "t_dormant", [12, 15, 10, 4, 0, 0, 0, 0], window="6h"
        )
        res_dor = self.classifier.classify(dormant_series)
        assert res_dor.state == TrendState.DORMANT

    def test_baseline_normalization_niche_jump_vs_flat_huge_topic(self) -> None:
        # Huge topic at 200 posts/window must NEVER be Trending just for volume
        huge_flat = TopicActivityAggregator.from_window_counts(
            "t_huge_flat", [200, 198, 202, 200, 199, 201, 200, 202, 200], window="1h"
        )
        res_huge = self.classifier.classify(huge_flat)
        assert res_huge.state == TrendState.STABLE
        assert res_huge.total_posts > 1500

        # Niche topic jumping 5 -> 40 posts/window MUST be Trending
        niche_surge = TopicActivityAggregator.from_window_counts(
            "t_niche_surge", [5, 5, 4, 6, 5, 5, 5, 35, 42], window="1h"
        )
        res_niche = self.classifier.classify(niche_surge)
        assert res_niche.state == TrendState.TRENDING
        assert res_niche.total_posts < res_huge.total_posts

    def test_single_window_spike_rejected(self) -> None:
        # Established topic with isolated single-window spike
        spike_active = TopicActivityAggregator.from_window_counts(
            "t_spike_now", [5, 5, 5, 5, 5, 5, 5, 60], window="1h"
        )
        res_now = self.classifier.classify(spike_active)
        assert res_now.state == TrendState.STABLE

        # After spike subsides
        spike_after = TopicActivityAggregator.from_window_counts(
            "t_spike_after", [5, 5, 5, 5, 5, 5, 5, 60, 5], window="1h"
        )
        res_after = self.classifier.classify(spike_after)
        assert res_after.state == TrendState.STABLE

        # Newly discovered single-window burst must NOT become Emerging
        new_burst = TopicActivityAggregator.from_window_counts(
            "t_new_burst", [25], window="1h"
        )
        assert self.classifier.classify(new_burst).state == TrendState.STABLE

        new_burst_died = TopicActivityAggregator.from_window_counts(
            "t_new_burst_died", [25, 0], window="1h"
        )
        assert self.classifier.classify(new_burst_died).state == TrendState.STABLE

    def test_outlier_micro_cluster_never_qualifies(self) -> None:
        # Even with growing counts, an outlier-only micro-cluster is rejected
        outlier_series = TopicActivityAggregator.from_window_counts(
            "o_mc_1",
            [4, 8, 15],
            window="1h",
            is_persistent=False,
            is_outlier_only=True,
        )
        res = self.classifier.classify(outlier_series)
        assert res.state not in {TrendState.EMERGING, TrendState.TRENDING}
        assert res.is_outlier_filtered is True
        assert "outlier_micro_cluster_rejected" in res.triggered_rules

    def test_newly_discovered_emerging_vs_dormant_reactivated_trending(self) -> None:
        # Case A: Brand-new topic accumulating steadily -> Emerging
        brand_new = TopicActivityAggregator.from_window_counts(
            "t_new", [3, 6, 10], window="6h"
        )
        res_new = self.classifier.classify(brand_new)
        assert res_new.state == TrendState.EMERGING
        assert res_new.is_newly_discovered is True
        assert res_new.is_reactivated is False

        # Case B: Topic active earlier -> dormant gap -> renewed sustained growth
        # MUST be classified as Trending with is_reactivated=True (NEVER Emerging)
        reactivated = TopicActivityAggregator.from_window_counts(
            "t_reactivated", [10, 12, 11, 0, 0, 0, 0, 8, 14], window="6h"
        )
        res_react = self.classifier.classify(reactivated)
        assert res_react.state == TrendState.TRENDING
        assert res_react.is_reactivated is True
        assert res_react.is_newly_discovered is False
        assert "dormant_reactivation" in res_react.triggered_rules

        # Chronological stepping also transitions newly discovered: STABLE (w0) -> EMERGING (w1+)
        new_history = self.classifier.classify_chronological_history(brand_new)
        assert new_history[0].state == TrendState.STABLE
        assert new_history[1].state == TrendState.EMERGING
        assert new_history[2].state == TrendState.EMERGING
        assert new_history[2].is_newly_discovered is True
        assert new_history[2].is_reactivated is False

        # Chronological stepping also preserves the Dormant -> Trending reactivation
        history = self.classifier.classify_chronological_history(reactivated)
        assert history[6].state == TrendState.DORMANT
        assert history[-1].state == TrendState.TRENDING
        assert history[-1].is_reactivated is True
        assert history[-1].is_newly_discovered is False

    def test_schema_and_config_interoperability(self) -> None:
        app_cfg = load_config()
        cls_cfg = TrendClassifierConfig.from_app_config(app_cfg.trends)
        clf = TrendClassifier(cls_cfg)

        series = TopicActivityAggregator.from_window_counts(
            "topic-42", [5, 5, 5, 5, 5, 5, 25, 35], window="24h"
        )
        res = clf.classify(series)
        schema_cls = res.to_schema()
        assert isinstance(schema_cls, TrendClassification)
        assert schema_cls.topic_id == "topic-42"
        assert schema_cls.status == TopicStatus.TRENDING
        assert schema_cls.is_newly_discovered is False

        windows = clf.build_activity_windows(series)
        assert len(windows) == len(series.windows)
        assert all(isinstance(w, TopicActivityWindow) for w in windows)
        assert windows[-1].trend_status == TopicStatus.TRENDING
        assert "emerging" in STATE_TRANSITION_RULES
        assert "trending" in STATE_TRANSITION_RULES

    def test_trend_module_independent_of_denstream(self) -> None:
        trends_dir = Path(__file__).resolve().parent.parent / "src" / "trends"
        for py_file in trends_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "src.clustering" not in content
            assert "from clustering" not in content
            assert "import denstream" not in content.lower()
