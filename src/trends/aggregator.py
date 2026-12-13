"""Temporal activity aggregation for persistent topics.

This module operates strictly independently of any clustering algorithm
(e.g., DenStream). It consumes persistent topic post records and aggregates
them into configurable contiguous UTC time windows (hourly, 6-hour, daily,
or custom intervals).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
import re
from typing import Any, Iterable, Mapping, Sequence


_WINDOW_SPEC_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([mhdw]?)\s*$", re.IGNORECASE)


def parse_window_hours(window: float | int | str | timedelta) -> float:
    """Parse a configurable window specification into hours.

    Supported formats:
    - Numeric (int/float): interpreted as hours (must be > 0).
    - ``timedelta``: converted to hours.
    - String: e.g. ``"30m"``, ``"1h"``, ``"6h"``, ``"24h"``, ``"1d"``, ``"1w"``,
      or named aliases ``"hourly"``, ``"daily"``, ``"weekly"``.
    """
    if isinstance(window, timedelta):
        hours = window.total_seconds() / 3600.0
        if hours <= 0:
            raise ValueError(f"Window duration must be positive, got {window}")
        return hours

    if isinstance(window, (int, float)) and not isinstance(window, bool):
        hours = float(window)
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError(f"Window hours must be finite and positive, got {window}")
        return hours

    if isinstance(window, str):
        key = window.strip().lower()
        aliases = {
            "hourly": 1.0,
            "hour": 1.0,
            "6hourly": 6.0,
            "6-hour": 6.0,
            "6_hour": 6.0,
            "daily": 24.0,
            "day": 24.0,
            "weekly": 168.0,
            "week": 168.0,
        }
        if key in aliases:
            return aliases[key]
        match = _WINDOW_SPEC_PATTERN.match(key)
        if not match:
            raise ValueError(f"Unsupported window specification: {window!r}")
        value = float(match.group(1))
        unit = match.group(2).lower() or "h"
        scale = {"m": 1.0 / 60.0, "h": 1.0, "d": 24.0, "w": 168.0}[unit]
        hours = value * scale
        if hours <= 0:
            raise ValueError(f"Window duration must be positive, got {window!r}")
        return hours

    raise TypeError(f"Unsupported window type: {type(window).__name__}")


def parse_utc_timestamp(ts: datetime | str | int | float) -> datetime:
    """Normalize a timestamp to timezone-aware UTC ``datetime``."""
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)

    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
        if not math.isfinite(float(ts)):
            raise ValueError(f"Non-finite numeric timestamp: {ts}")
        return datetime.fromtimestamp(float(ts), tz=timezone.utc)

    if isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            raise ValueError("Empty timestamp string")
        if raw.endswith("Z") or raw.endswith("z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    raise TypeError(f"Unsupported timestamp type: {type(ts).__name__}")


def floor_to_window(ts: datetime, window_hours: float) -> datetime:
    """Align a UTC timestamp to the start of its epoch-aligned time window."""
    utc_ts = parse_utc_timestamp(ts)
    step_seconds = window_hours * 3600.0
    epoch_seconds = utc_ts.timestamp()
    bucket_index = math.floor(epoch_seconds / step_seconds)
    return datetime.fromtimestamp(bucket_index * step_seconds, tz=timezone.utc)


def _is_valid_topic_id(topic_id: Any) -> bool:
    """Return True if topic_id represents an assigned persistent topic (not noise)."""
    if topic_id is None:
        return False
    if isinstance(topic_id, bool):
        return False
    if isinstance(topic_id, int):
        return topic_id >= 0
    if isinstance(topic_id, str):
        stripped = topic_id.strip()
        if not stripped or stripped in {"-1", "noise", "unassigned", "none", "null"}:
            return False
        return True
    return True


@dataclass(frozen=True)
class TopicPostEvent:
    """Normalized minimal event linking a post to a persistent topic."""

    topic_id: str
    timestamp: datetime
    platform: str = "unknown"
    post_id: str | None = None
    is_outlier_only: bool = False
    is_persistent: bool = True


@dataclass
class AggregatedWindow:
    """Per-topic metrics for a single contiguous time window."""

    topic_id: str
    window_start: datetime
    window_end: datetime
    window_hours: float
    post_count: int
    cumulative_count: int
    arrival_rate: float
    platform_distribution: dict[str, int] = field(default_factory=dict)
    platform_shares: dict[str, float] = field(default_factory=dict)
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    volume_delta: int = 0
    relative_delta: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize window metrics to a JSON-friendly dictionary."""
        return {
            "topic_id": self.topic_id,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "window_hours": self.window_hours,
            "post_count": self.post_count,
            "cumulative_count": self.cumulative_count,
            "arrival_rate": self.arrival_rate,
            "platform_distribution": dict(self.platform_distribution),
            "platform_shares": dict(self.platform_shares),
            "first_seen": self.first_seen.isoformat() if self.first_seen else None,
            "last_seen": self.last_seen.isoformat() if self.last_seen else None,
            "volume_delta": self.volume_delta,
            "relative_delta": self.relative_delta,
        }


@dataclass
class TopicTimeSeries:
    """Chronological sequence of aggregated windows for one persistent topic."""

    topic_id: str
    window_hours: float
    first_seen: datetime
    last_seen: datetime
    total_posts: int
    windows: list[AggregatedWindow] = field(default_factory=list)
    cumulative_platform_distribution: dict[str, int] = field(default_factory=dict)
    is_persistent: bool = True
    is_outlier_only: bool = False

    @property
    def counts(self) -> list[int]:
        """Return per-window post counts in chronological order."""
        return [w.post_count for w in self.windows]

    @property
    def arrival_rates(self) -> list[float]:
        """Return per-window arrival rates (posts/hour) in chronological order."""
        return [w.arrival_rate for w in self.windows]

    @property
    def volume_deltas(self) -> list[int]:
        """Return window-over-window volume deltas in chronological order."""
        return [w.volume_delta for w in self.windows]

    @property
    def num_windows(self) -> int:
        """Number of contiguous windows from topic birth to reference end."""
        return len(self.windows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "window_hours": self.window_hours,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "total_posts": self.total_posts,
            "cumulative_platform_distribution": dict(self.cumulative_platform_distribution),
            "is_persistent": self.is_persistent,
            "is_outlier_only": self.is_outlier_only,
            "windows": [w.to_dict() for w in self.windows],
        }


def _extract_event(record: TopicPostEvent | Mapping[str, Any] | Any) -> TopicPostEvent | None:
    """Coerce a dict, dataclass, or schema object into a TopicPostEvent."""
    if isinstance(record, TopicPostEvent):
        if not _is_valid_topic_id(record.topic_id):
            return None
        return TopicPostEvent(
            topic_id=str(record.topic_id),
            timestamp=parse_utc_timestamp(record.timestamp),
            platform=str(record.platform or "unknown"),
            post_id=None if record.post_id is None else str(record.post_id),
            is_outlier_only=bool(record.is_outlier_only),
            is_persistent=bool(record.is_persistent),
        )

    if isinstance(record, Mapping):
        topic_id = record.get("topic_id")
        if topic_id is None:
            topic_id = record.get("persistent_topic_id")
        if not _is_valid_topic_id(topic_id):
            return None
        ts_raw = record.get("timestamp")
        if ts_raw is None:
            return None
        platform = record.get("platform") or record.get("source") or "unknown"
        post_id = record.get("post_id")
        is_outlier_only = bool(record.get("is_outlier_only", False))
        is_persistent = bool(record.get("is_persistent", not is_outlier_only))
        return TopicPostEvent(
            topic_id=str(topic_id),
            timestamp=parse_utc_timestamp(ts_raw),
            platform=str(platform),
            post_id=None if post_id is None else str(post_id),
            is_outlier_only=is_outlier_only,
            is_persistent=is_persistent,
        )

    # Generic attribute-based extraction (compatible with Pydantic/dataclass schemas,
    # including src.schemas.EmbeddedPost which uses `persistent_topic_id`)
    topic_id = getattr(record, "topic_id", None)
    if topic_id is None:
        topic_id = getattr(record, "persistent_topic_id", None)
    if not _is_valid_topic_id(topic_id):
        return None
    ts_raw = getattr(record, "timestamp", None)
    if ts_raw is None:
        return None
    platform = getattr(record, "platform", None) or "unknown"
    post_id = getattr(record, "post_id", None)
    is_outlier_only = bool(getattr(record, "is_outlier_only", False))
    is_persistent = bool(getattr(record, "is_persistent", not is_outlier_only))
    return TopicPostEvent(
        topic_id=str(topic_id),
        timestamp=parse_utc_timestamp(ts_raw),
        platform=str(platform),
        post_id=None if post_id is None else str(post_id),
        is_outlier_only=is_outlier_only,
        is_persistent=is_persistent,
    )


class TopicActivityAggregator:
    """Aggregates persistent topic posts into configurable time-window series.

    Parameters
    ----------
    window:
        Window size as hours (float/int), ``timedelta``, or string
        (``"1h"``, ``"6h"``, ``"24h"``, ``"daily"``, etc.).
    pseudocount:
        Smoothing denominator added when computing ``relative_delta`` between
        consecutive windows.
    ignore_outliers:
        If True (default), skip events explicitly flagged ``is_outlier_only=True``
        so outlier micro-clusters are not promoted into persistent topic series.
    """

    def __init__(
        self,
        window: float | int | str | timedelta = "6h",
        *,
        pseudocount: float = 1.0,
        ignore_outliers: bool = True,
    ) -> None:
        self.window_hours: float = parse_window_hours(window)
        if pseudocount <= 0:
            raise ValueError("pseudocount must be positive")
        self.pseudocount: float = float(pseudocount)
        self.ignore_outliers: bool = ignore_outliers

    def aggregate(
        self,
        records: Iterable[TopicPostEvent | Mapping[str, Any] | Any],
        *,
        reference_time: datetime | str | None = None,
        window: float | int | str | timedelta | None = None,
        deduplicate_post_ids: bool = True,
    ) -> dict[str, TopicTimeSeries]:
        """Aggregate records into per-topic contiguous chronological time series.

        Parameters
        ----------
        records:
            Iterable of post-topic assignments. Records with missing/invalid
            timestamps or unassigned/noise topic IDs (``None``, ``-1``, etc.)
            are skipped safely.
        reference_time:
            Optional global end timestamp for window alignment. Defaults to the
            latest valid post timestamp across all records so inactive topics
            accumulate trailing zero-count windows up to the current stream head.
        window:
            Optional per-call override of the configured window duration.
        deduplicate_post_ids:
            If True, deduplicate identical ``(topic_id, post_id)`` pairs when
            ``post_id`` is provided.
        """
        window_hours = (
            parse_window_hours(window) if window is not None else self.window_hours
        )
        step = timedelta(hours=window_hours)

        events_by_topic: dict[str, list[TopicPostEvent]] = defaultdict(list)
        seen_keys: set[tuple[str, str]] = set()
        global_max_ts: datetime | None = None

        for raw in records:
            try:
                event = _extract_event(raw)
            except (TypeError, ValueError):
                continue
            if event is None:
                continue
            if self.ignore_outliers and (event.is_outlier_only or not event.is_persistent):
                continue
            if deduplicate_post_ids and event.post_id is not None:
                key = (event.topic_id, event.post_id)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
            events_by_topic[event.topic_id].append(event)
            if global_max_ts is None or event.timestamp > global_max_ts:
                global_max_ts = event.timestamp

        if not events_by_topic:
            return {}

        if reference_time is not None:
            ref_ts = parse_utc_timestamp(reference_time)
            if global_max_ts is not None and ref_ts < global_max_ts:
                ref_ts = global_max_ts
        else:
            assert global_max_ts is not None
            ref_ts = global_max_ts

        ref_bucket_start = floor_to_window(ref_ts, window_hours)

        series_map: dict[str, TopicTimeSeries] = {}
        for topic_id in sorted(events_by_topic.keys()):
            topic_events = sorted(events_by_topic[topic_id], key=lambda e: e.timestamp)
            first_seen = topic_events[0].timestamp
            last_seen = topic_events[-1].timestamp
            first_bucket = floor_to_window(first_seen, window_hours)

            bucket_counts: dict[datetime, int] = defaultdict(int)
            bucket_platforms: dict[datetime, Counter[str]] = defaultdict(Counter)
            bucket_last_ts: dict[datetime, datetime] = {}
            cumulative_platforms: Counter[str] = Counter()

            for ev in topic_events:
                b_start = floor_to_window(ev.timestamp, window_hours)
                bucket_counts[b_start] += 1
                bucket_platforms[b_start][ev.platform] += 1
                cumulative_platforms[ev.platform] += 1
                if b_start not in bucket_last_ts or ev.timestamp > bucket_last_ts[b_start]:
                    bucket_last_ts[b_start] = ev.timestamp

            windows: list[AggregatedWindow] = []
            cursor = first_bucket
            cumulative = 0
            running_last_seen = first_seen
            prev_count: int | None = None

            while cursor <= ref_bucket_start:
                w_end = cursor + step
                count = bucket_counts.get(cursor, 0)
                cumulative += count
                if cursor in bucket_last_ts:
                    running_last_seen = bucket_last_ts[cursor]

                p_dist = dict(sorted(bucket_platforms.get(cursor, Counter()).items()))
                if count > 0:
                    p_shares = {k: v / count for k, v in p_dist.items()}
                else:
                    p_shares = {}

                if prev_count is None:
                    delta = 0
                    rel_delta = 0.0
                else:
                    delta = count - prev_count
                    rel_delta = delta / (prev_count + self.pseudocount)

                windows.append(
                    AggregatedWindow(
                        topic_id=topic_id,
                        window_start=cursor,
                        window_end=w_end,
                        window_hours=window_hours,
                        post_count=count,
                        cumulative_count=cumulative,
                        arrival_rate=count / window_hours,
                        platform_distribution=p_dist,
                        platform_shares=p_shares,
                        first_seen=first_seen,
                        last_seen=running_last_seen,
                        volume_delta=delta,
                        relative_delta=rel_delta,
                    )
                )
                prev_count = count
                cursor = w_end

            is_persistent = any(ev.is_persistent for ev in topic_events)
            is_outlier_only = all(ev.is_outlier_only for ev in topic_events)

            series_map[topic_id] = TopicTimeSeries(
                topic_id=topic_id,
                window_hours=window_hours,
                first_seen=first_seen,
                last_seen=last_seen,
                total_posts=cumulative,
                windows=windows,
                cumulative_platform_distribution=dict(sorted(cumulative_platforms.items())),
                is_persistent=is_persistent,
                is_outlier_only=is_outlier_only,
            )

        return series_map

    @staticmethod
    def from_window_counts(
        topic_id: str,
        counts: Sequence[int],
        *,
        window: float | int | str | timedelta = "1h",
        start_time: datetime | None = None,
        platform: str = "reddit",
        is_persistent: bool = True,
        is_outlier_only: bool = False,
        pseudocount: float = 1.0,
    ) -> TopicTimeSeries:
        """Construct a ``TopicTimeSeries`` directly from ordered per-window counts.

        Useful for deterministic chronological evaluation, unit testing, and
        replaying pre-aggregated database activity windows.
        """
        if not counts:
            raise ValueError("counts must be non-empty")
        window_hours = parse_window_hours(window)
        step = timedelta(hours=window_hours)
        base_start = (
            parse_utc_timestamp(start_time)
            if start_time is not None
            else datetime(2026, 1, 1, tzinfo=timezone.utc)
        )

        # Locate first and last non-zero windows for first_seen / last_seen
        non_zero_indices = [i for i, c in enumerate(counts) if c > 0]
        if non_zero_indices:
            first_seen = base_start + step * non_zero_indices[0]
            last_seen = base_start + step * non_zero_indices[-1]
        else:
            first_seen = base_start
            last_seen = base_start

        windows: list[AggregatedWindow] = []
        cumulative = 0
        running_last_seen = first_seen
        prev_count: int | None = None

        for i, raw_count in enumerate(counts):
            count = int(raw_count)
            if count < 0:
                raise ValueError(f"Window post count cannot be negative: {count}")
            w_start = base_start + step * i
            w_end = w_start + step
            cumulative += count
            if count > 0:
                running_last_seen = w_start
            p_dist = {platform: count} if count > 0 else {}
            p_shares = {platform: 1.0} if count > 0 else {}

            if prev_count is None:
                delta = 0
                rel_delta = 0.0
            else:
                delta = count - prev_count
                rel_delta = delta / (prev_count + pseudocount)

            windows.append(
                AggregatedWindow(
                    topic_id=str(topic_id),
                    window_start=w_start,
                    window_end=w_end,
                    window_hours=window_hours,
                    post_count=count,
                    cumulative_count=cumulative,
                    arrival_rate=count / window_hours,
                    platform_distribution=p_dist,
                    platform_shares=p_shares,
                    first_seen=first_seen,
                    last_seen=running_last_seen,
                    volume_delta=delta,
                    relative_delta=rel_delta,
                )
            )
            prev_count = count

        cum_platforms = {platform: cumulative} if cumulative > 0 else {}
        return TopicTimeSeries(
            topic_id=str(topic_id),
            window_hours=window_hours,
            first_seen=first_seen,
            last_seen=last_seen,
            total_posts=cumulative,
            windows=windows,
            cumulative_platform_distribution=cum_platforms,
            is_persistent=is_persistent,
            is_outlier_only=is_outlier_only,
        )
