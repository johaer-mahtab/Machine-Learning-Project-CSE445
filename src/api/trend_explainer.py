"""Deterministic, strictly data-grounded trend explanation builders.

Every metric, annotation, and summary sentence emitted by this module is
derived exclusively from persisted ``PersistentTopic``, ``TrendClassification``,
and ``TopicActivityWindow`` records. No probabilistic confidence scores or
unbacked estimates are ever fabricated.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

from src.schemas import PersistentTopic, TopicActivityWindow, TopicStatus, TrendClassification

EVIDENCE_BASIS_TEXT = (
    "Deterministic rule-based statistical classifier (no probabilistic confidence score computed)."
)

CLASSIFICATION_DEFINITIONS: dict[str, str] = {
    "emerging": (
        "A newly discovered persistent topic showing sustained early post accumulation "
        "across consecutive active windows without collapsing."
    ),
    "trending": (
        "An established topic experiencing sustained volume significantly above its own "
        "historical baseline and elevated Z-score deviation."
    ),
    "reactivated_trending": (
        "A previously dormant topic that has resumed sustained activity after an extended "
        "period of inactivity."
    ),
    "stable": (
        "An active persistent topic whose recent volume remains within normal variance "
        "around its historical baseline."
    ),
    "declining": (
        "An active established topic showing a sustained drop in volume below its "
        "historical baseline across consecutive windows."
    ),
    "dormant": (
        "A retained topic that has had zero or negligible post activity across consecutive "
        "trailing windows."
    ),
}

TRIGGERED_RULE_LABELS: dict[str, str] = {
    "outlier_micro_cluster_rejected": "Outlier-Only Micro-Cluster Guard",
    "dormant_inactivity_timeout": "Dormancy Inactivity Threshold Reached",
    "newly_discovered": "Newly Discovered Topic",
    "min_volume_met": "Minimum Volume Threshold Met",
    "consecutive_windows_met": "Consecutive Active Windows Met",
    "sustained_accumulation": "Sustained Early Accumulation",
    "new_topic_awaiting_sustained_growth": "New Topic Awaiting Sustained Growth",
    "dormant_reactivation": "Reactivated After Dormant Period",
    "renewed_growth_trending": "Renewed Sustained Activity",
    "sustained_elevation": "Sustained Elevation Above Baseline",
    "rolling_avg_above_baseline": "Short Rolling Average Above Baseline",
    "baseline_growth_exceeded": "Baseline Growth Threshold Exceeded",
    "zscore_threshold_exceeded": "Positive Z-Score Threshold Exceeded",
    "upward_change_point": "Upward Change-Point Detected",
    "sustained_drop_below_baseline": "Sustained Drop Below Prior Baseline",
    "rolling_avg_below_baseline": "Short Rolling Average Below Baseline",
    "negative_baseline_growth": "Negative Baseline Growth Threshold Met",
    "negative_zscore_exceeded": "Negative Z-Score Threshold Exceeded",
    "downward_change_point": "Downward Change-Point Detected",
    "within_normal_variance": "Activity Within Normal Historical Variance",
}

_ANNOTATION_ORDER: dict[str, int] = {
    "first_detected": 0,
    "status_change": 1,
    "change_point": 2,
    "peak": 3,
}


def _status_str(status: TopicStatus | str) -> str:
    return status.value if isinstance(status, TopicStatus) else str(status)


def _format_short_date(iso_str: str | None) -> str:
    if not iso_str:
        return "unknown date"
    try:
        raw = iso_str[:-1] + "+00:00" if iso_str.endswith("Z") else iso_str
        return datetime.fromisoformat(raw).strftime("%Y-%m-%d")
    except ValueError:
        return iso_str[:10]


def _round_opt(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def compute_trailing_inactive_windows(
    trend: TrendClassification,
    windows: Sequence[TopicActivityWindow],
) -> int | None:
    """Return trailing inactive window count from trend metadata or sorted windows."""
    meta = trend.metadata if isinstance(trend.metadata, dict) else {}
    if meta.get("trailing_inactive_windows") is not None:
        try:
            return int(meta["trailing_inactive_windows"])
        except (TypeError, ValueError):
            pass
    if not windows:
        return None
    sorted_windows = sorted(windows, key=lambda w: w.time_window)
    count = 0
    for w in reversed(sorted_windows):
        if int(w.post_count) <= 0:
            count += 1
        else:
            break
    return count


def _map_triggered_rules(raw_rules: Any) -> list[dict[str, str]]:
    if not isinstance(raw_rules, list):
        return []
    mapped: list[dict[str, str]] = []
    for item in raw_rules:
        code = str(item).strip()
        if not code:
            continue
        label = TRIGGERED_RULE_LABELS.get(code) or code.replace("_", " ").title()
        mapped.append({"code": code, "label": label})
    return mapped


def _extract_annotations(sorted_windows: Sequence[TopicActivityWindow]) -> list[dict[str, Any]]:
    if not sorted_windows:
        return []

    annotations: list[dict[str, Any]] = []

    first_w = sorted_windows[0]
    annotations.append(
        {
            "type": "first_detected",
            "label": "First detected",
            "time_window": first_w.time_window.isoformat(),
            "post_count": int(first_w.post_count),
            "status": _status_str(first_w.trend_status),
        }
    )

    peak_w = max(sorted_windows, key=lambda w: int(w.post_count))
    if int(peak_w.post_count) > 0:
        annotations.append(
            {
                "type": "peak",
                "label": f"Peak ({int(peak_w.post_count)} posts)",
                "time_window": peak_w.time_window.isoformat(),
                "post_count": int(peak_w.post_count),
                "status": _status_str(peak_w.trend_status),
            }
        )

    for idx, w in enumerate(sorted_windows):
        cur_status = _status_str(w.trend_status)
        if idx > 0:
            prev_status = _status_str(sorted_windows[idx - 1].trend_status)
            if cur_status != prev_status:
                annotations.append(
                    {
                        "type": "status_change",
                        "label": f"{prev_status.title()} -> {cur_status.title()}",
                        "time_window": w.time_window.isoformat(),
                        "post_count": int(w.post_count),
                        "status": cur_status,
                    }
                )
        if w.change_point_detected:
            annotations.append(
                {
                    "type": "change_point",
                    "label": f"Change-point (score {float(w.change_point_score):.2f})",
                    "time_window": w.time_window.isoformat(),
                    "post_count": int(w.post_count),
                    "status": cur_status,
                }
            )

    annotations.sort(
        key=lambda item: (item["time_window"], _ANNOTATION_ORDER.get(item["type"], 99))
    )
    return annotations


def _build_summary(
    status_val: str,
    evidence: dict[str, Any],
) -> str:
    cur_vol = evidence["current_window_volume"]
    total_posts = evidence["total_post_count"]
    rolling_avg = evidence["rolling_average"]
    baseline_avg = evidence["baseline_average"]
    growth_pct = evidence["growth_rate"] * 100.0
    z_score = evidence["z_score"]
    consec_active = evidence["consecutive_active_windows"]
    arr_rate = evidence["latest_arrival_rate"]
    cp_detected = evidence["change_point_detected"]
    duration_windows = evidence["current_status_duration_windows"]
    total_windows = evidence["total_windows_observed"]
    trailing_inactive = evidence["trailing_inactive_windows"]

    if status_val == TopicStatus.EMERGING.value:
        first_date = _format_short_date(evidence["first_seen"])
        base = (
            f"First detected on {first_date}, this newly discovered topic recorded "
            f"{cur_vol} posts in the latest window ({total_posts} total) across "
            f"{consec_active} consecutive active windows, with a {growth_pct:+.1f}% "
            f"growth rate relative to baseline"
        )
        if arr_rate is not None:
            return f"{base} and an arrival rate of {arr_rate:.2f} posts/hr."
        return f"{base}."

    if status_val == TopicStatus.TRENDING.value and evidence["is_reactivated"]:
        direction = "above" if growth_pct >= 0 else "below"
        return (
            f"Previously dormant, this topic reactivated with {cur_vol} posts in the "
            f"latest window ({total_posts} total) across {consec_active} consecutive "
            f"active windows; its short rolling average ({rolling_avg:.2f} posts/window) "
            f"is {abs(growth_pct):.1f}% {direction} its historical baseline "
            f"({baseline_avg:.2f}) with a Z-score of {z_score:+.2f}."
        )

    if status_val == TopicStatus.TRENDING.value:
        cp_note = " An upward structural change-point was detected." if cp_detected else ""
        return (
            f"Activity is {growth_pct:+.1f}% above historical baseline, with a short "
            f"rolling average of {rolling_avg:.2f} posts/window compared to the "
            f"{baseline_avg:.2f} baseline (Z-score {z_score:+.2f}, {cur_vol} posts in "
            f"the latest window).{cp_note}"
        )

    if status_val == TopicStatus.DECLINING.value:
        dur_note = (
            f" across {duration_windows} consecutive declining windows."
            if duration_windows > 0
            else "."
        )
        return (
            f"Activity shows a {abs(growth_pct):.1f}% decrease below historical baseline, "
            f"with the short rolling average ({rolling_avg:.2f} posts/window) below the "
            f"{baseline_avg:.2f} baseline (Z-score {z_score:+.2f}){dur_note}"
        )

    if status_val == TopicStatus.DORMANT.value:
        last_active = _format_short_date(
            evidence["last_active_window"] or evidence["last_seen"]
        )
        if trailing_inactive is not None:
            return (
                f"No recent activity detected across the last {trailing_inactive} "
                f"consecutive windows. Last active on {last_active}, with {total_posts} "
                f"total historical posts recorded."
            )
        return (
            f"No recent activity detected in the latest evaluation window. Last active "
            f"on {last_active}, with {total_posts} total historical posts recorded."
        )

    # Stable
    window_note = (
        f" across {total_windows} observed windows" if total_windows > 0 else ""
    )
    return (
        f"Discussion volume remains within normal historical variance: the short rolling "
        f"average is {rolling_avg:.2f} posts/window versus a {baseline_avg:.2f} baseline "
        f"(Z-score {z_score:+.2f}, {total_posts} total posts{window_note})."
    )


def build_trend_explanation(
    topic: PersistentTopic,
    trend: TrendClassification,
    windows: Sequence[TopicActivityWindow],
) -> dict[str, Any]:
    """Build a deterministic, strictly data-grounded trend explanation payload."""
    sorted_windows = sorted(windows, key=lambda w: w.time_window)
    status_val = _status_str(trend.status)
    meta = trend.metadata if isinstance(trend.metadata, dict) else {}

    def_key = (
        "reactivated_trending"
        if (status_val == TopicStatus.TRENDING.value and trend.is_reactivated)
        else status_val
    )
    classification_definition = CLASSIFICATION_DEFINITIONS.get(
        def_key,
        CLASSIFICATION_DEFINITIONS["stable"],
    )

    trailing_run: list[TopicActivityWindow] = []
    for w in reversed(sorted_windows):
        if _status_str(w.trend_status) == status_val:
            trailing_run.append(w)
        else:
            break

    current_status_duration_windows = len(trailing_run)
    if trailing_run:
        classification_since = trailing_run[-1].time_window.isoformat()
    else:
        classification_since = trend.evaluated_at.isoformat() if trend.evaluated_at else None

    n_win = len(sorted_windows)
    previous_window_volume = int(sorted_windows[-2].post_count) if n_win >= 2 else None

    if n_win >= 2:
        k = min(3, n_win // 2)
        recent_period_volume: int | None = int(
            sum(int(w.post_count) for w in sorted_windows[-k:])
        )
        previous_period_volume: int | None = int(
            sum(int(w.post_count) for w in sorted_windows[-2 * k : -k])
        )
        period_window_count: int | None = k
    else:
        recent_period_volume = None
        previous_period_volume = None
        period_window_count = None

    if meta.get("wow_growth_rate") is not None:
        wow_growth_rate = _round_opt(meta.get("wow_growth_rate"), 4)
    elif n_win >= 2:
        prev_c = float(sorted_windows[-2].post_count)
        cur_c = float(sorted_windows[-1].post_count)
        wow_growth_rate = round((cur_c - prev_c) / (prev_c + 1.0), 4)
    else:
        wow_growth_rate = None

    latest_arrival_rate = (
        round(float(sorted_windows[-1].arrival_rate), 4) if sorted_windows else None
    )
    active_rates = [float(w.arrival_rate) for w in sorted_windows if int(w.post_count) > 0]
    avg_active_arrival_rate = (
        round(sum(active_rates) / len(active_rates), 4) if active_rates else None
    )

    trailing_inactive_windows = compute_trailing_inactive_windows(trend, sorted_windows)
    active_windows = [w for w in sorted_windows if int(w.post_count) > 0]
    last_active_window = active_windows[-1].time_window.isoformat() if active_windows else None

    evidence: dict[str, Any] = {
        "current_window_volume": int(trend.post_count_window),
        "previous_window_volume": previous_window_volume,
        "total_post_count": int(trend.total_post_count or topic.post_count),
        "recent_period_volume": recent_period_volume,
        "previous_period_volume": previous_period_volume,
        "period_window_count": period_window_count,
        "growth_rate": round(float(trend.growth_rate), 4),
        "wow_growth_rate": wow_growth_rate,
        "latest_arrival_rate": latest_arrival_rate,
        "avg_active_arrival_rate": avg_active_arrival_rate,
        "rolling_average": round(float(trend.rolling_average), 4),
        "baseline_average": round(float(trend.baseline_average), 4),
        "z_score": round(float(trend.z_score), 4),
        "change_point_detected": bool(trend.change_point_detected),
        "change_point_score": round(float(trend.change_point_score), 4),
        "cusum_pos": _round_opt(meta.get("cusum_pos"), 4),
        "cusum_neg": _round_opt(meta.get("cusum_neg"), 4),
        "window_shift_score": _round_opt(meta.get("window_shift_score"), 4),
        "consecutive_active_windows": int(trend.consecutive_active_windows),
        "trailing_inactive_windows": trailing_inactive_windows,
        "current_status_duration_windows": current_status_duration_windows,
        "total_windows_observed": n_win,
        "window_size_hours": float(trend.window_size_hours),
        "first_seen": topic.first_seen.isoformat(),
        "last_seen": topic.last_seen.isoformat(),
        "last_active_window": last_active_window,
        "is_newly_discovered": bool(trend.is_newly_discovered),
        "is_reactivated": bool(trend.is_reactivated),
    }

    triggered_rules = _map_triggered_rules(meta.get("triggered_rules", []))
    annotations = _extract_annotations(sorted_windows)
    summary = _build_summary(status_val, evidence)

    return {
        "confidence_computed": False,
        "evidence_basis": EVIDENCE_BASIS_TEXT,
        "classification_definition": classification_definition,
        "classification_since": classification_since,
        "evidence": evidence,
        "triggered_rules": triggered_rules,
        "summary": summary,
        "raw_reason": trend.reason,
        "annotations": annotations,
    }


def _extract_window_count(window: TopicActivityWindow | dict[str, Any]) -> int:
    if isinstance(window, dict):
        return int(window.get("post_count", 0))
    return int(window.post_count)


def _extract_window_time(window: TopicActivityWindow | dict[str, Any]) -> str:
    if isinstance(window, dict):
        return str(window.get("time_window") or "")
    return window.time_window.isoformat()


def compute_window_range_summary(
    filtered_windows: Sequence[TopicActivityWindow | dict[str, Any]],
) -> dict[str, Any]:
    """Compute strictly factual summary stats over a filtered window sequence."""
    n = len(filtered_windows)
    if n == 0:
        return {
            "window_count": 0,
            "total_posts_in_range": 0,
            "avg_posts_per_window": None,
            "latest_window_posts": None,
            "prior_window_posts": None,
            "period_change_pct": None,
        }

    ordered = sorted(filtered_windows, key=_extract_window_time)
    counts = [_extract_window_count(w) for w in ordered]
    total_posts = sum(counts)
    avg_posts = round(total_posts / n, 2)
    latest_posts = counts[-1]
    prior_posts = counts[-2] if n >= 2 else None

    period_change_pct: float | None = None
    if n >= 2:
        k = min(3, n // 2)
        recent_sum = sum(counts[-k:])
        prior_sum = sum(counts[-2 * k : -k])
        if prior_sum > 0:
            period_change_pct = round(((recent_sum - prior_sum) / prior_sum) * 100.0, 2)
        elif recent_sum == 0:
            period_change_pct = 0.0

    return {
        "window_count": n,
        "total_posts_in_range": total_posts,
        "avg_posts_per_window": avg_posts,
        "latest_window_posts": latest_posts,
        "prior_window_posts": prior_posts,
        "period_change_pct": period_change_pct,
    }
