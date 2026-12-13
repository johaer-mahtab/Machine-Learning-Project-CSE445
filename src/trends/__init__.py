"""Emerging Trend Detection module.

Independent of any clustering algorithm (e.g., DenStream). Provides:
- Configurable time-window topic activity aggregation (``aggregator.py``)
- Four temporal indicators: rolling averages, smoothed growth rates,
  baseline-normalized Z-scores, and change-point detection (``indicators.py``)
- Five-state trend classification with anti-noise and reactivation rules
  (``classifier.py``)
"""

from src.trends.aggregator import (
    AggregatedWindow,
    TopicActivityAggregator,
    TopicPostEvent,
    TopicTimeSeries,
    floor_to_window,
    parse_utc_timestamp,
    parse_window_hours,
)
from src.trends.classifier import (
    STATE_TRANSITION_RULES,
    TrendClassificationResult,
    TrendClassifier,
    TrendClassifierConfig,
    TrendState,
)
from src.trends.indicators import (
    ChangePointEvent,
    IndicatorConfig,
    TopicIndicators,
    compute_all_indicators,
    compute_growth_rates,
    compute_rolling_averages,
    compute_z_scores,
    detect_change_points,
)

__all__ = [
    "AggregatedWindow",
    "ChangePointEvent",
    "IndicatorConfig",
    "STATE_TRANSITION_RULES",
    "TopicActivityAggregator",
    "TopicIndicators",
    "TopicPostEvent",
    "TopicTimeSeries",
    "TrendClassificationResult",
    "TrendClassifier",
    "TrendClassifierConfig",
    "TrendState",
    "compute_all_indicators",
    "compute_growth_rates",
    "compute_rolling_averages",
    "compute_z_scores",
    "detect_change_points",
    "floor_to_window",
    "parse_utc_timestamp",
    "parse_window_hours",
]
