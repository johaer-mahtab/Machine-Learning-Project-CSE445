"""Data provider abstractions backing the FastAPI endpoints and dashboard.

Supports:
1. PostgreSQL + pgvector repository (when configured and reachable).
2. JSON pipeline snapshot (`artifacts/pipeline_output.json`) with automatic reload on update.
3. In-memory snapshots for deterministic unit/API tests.

Also loads optional evaluation metrics from `artifacts/evaluation_report.json`.
"""

from __future__ import annotations

import json
import logging
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

from src.config import AppConfig
from src.schemas import (
    PersistentTopic,
    TopicActivityWindow,
    TopicEvolutionEvent,
    TopicStatus,
    TrendClassification,
)

logger = logging.getLogger(__name__)


def _parse_dt(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string or datetime into a UTC-aware datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        # Handle plain YYYY-MM-DD date filters cleanly
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            dt = datetime.fromisoformat(raw + "T00:00:00+00:00")
            return dt.astimezone(timezone.utc)
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return None


def _normalize_post_dict(raw: Any) -> dict[str, Any]:
    """Normalize a post record (Pydantic model or dict) into a plain dict."""
    if hasattr(raw, "model_dump"):
        data = raw.model_dump(mode="json")
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        data = dict(getattr(raw, "__dict__", {}))

    ts = _parse_dt(data.get("timestamp"))
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    return {
        "post_id": str(data.get("post_id", "")),
        "source_id": str(data.get("source_id", "")),
        "platform": str(data.get("platform") or "reddit").lower(),
        "raw_text": str(data.get("raw_text") or data.get("text") or ""),
        "clean_text": str(data.get("clean_text") or data.get("raw_text") or data.get("text") or ""),
        "timestamp": ts.isoformat() if ts is not None else None,
        "_ts_dt": ts,
        "persistent_topic_id": data.get("persistent_topic_id") or data.get("topic_id"),
        "metadata": meta,
    }


def _load_json_file(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None or not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            return loaded
    except Exception as exc:  # pragma: no cover - defensive IO guard
        logger.warning("Failed to load JSON file %s: %s", path, exc)
    return None


class DataProvider(Protocol):
    """Protocol implemented by PostgreSQL, JSON snapshot, and in-memory providers."""

    def source_info(self) -> dict[str, Any]: ...

    def get_topics(self) -> list[PersistentTopic]: ...

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]: ...

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[dict[str, Any]]: ...

    def get_activity_windows(
        self,
        topic_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[TopicActivityWindow]: ...

    def get_trends(self) -> dict[str, TrendClassification]: ...

    def get_evolution_events(
        self,
        topic_id: Optional[str] = None,
    ) -> list[TopicEvolutionEvent]: ...

    def get_evaluation_report(self) -> Optional[dict[str, Any]]: ...

    def get_pipeline_metadata(self) -> dict[str, Any]: ...

    def get_micro_clusters(self) -> dict[str, Any]: ...

    def get_embeddings_data(self) -> Optional[dict[str, Any]]: ...

    def get_topic_keywords_artifact(self) -> Optional[dict[str, Any]]: ...


class InMemoryDataProvider:
    """In-memory data provider ideal for FastAPI TestClient suites and unit demos."""

    def __init__(
        self,
        topics: Optional[list[PersistentTopic | dict[str, Any]]] = None,
        posts: Optional[list[dict[str, Any]]] = None,
        activity_windows: Optional[list[TopicActivityWindow | dict[str, Any]]] = None,
        trends: Optional[list[TrendClassification | dict[str, Any]] | dict[str, TrendClassification | dict[str, Any]]] = None,
        evolution_events: Optional[list[TopicEvolutionEvent | dict[str, Any]]] = None,
        evaluation_report: Optional[dict[str, Any]] = None,
        source_name: str = "memory",
        pipeline_metadata: Optional[dict[str, Any]] = None,
        micro_clusters_data: Optional[dict[str, Any]] = None,
        embeddings_data: Optional[dict[str, Any]] = None,
        topic_keywords_data: Optional[dict[str, Any]] = None,
    ) -> None:
        self._source_name = source_name
        self._topics: list[PersistentTopic] = [
            t if isinstance(t, PersistentTopic) else PersistentTopic.model_validate(t)
            for t in (topics or [])
        ]
        self._topics_by_id: dict[str, PersistentTopic] = {t.topic_id: t for t in self._topics}
        self._posts: list[dict[str, Any]] = [_normalize_post_dict(p) for p in (posts or [])]
        self._activity: list[TopicActivityWindow] = [
            w if isinstance(w, TopicActivityWindow) else TopicActivityWindow.model_validate(w)
            for w in (activity_windows or [])
        ]
        self._activity.sort(key=lambda w: (w.topic_id, w.time_window))

        self._trends: dict[str, TrendClassification] = {}
        if isinstance(trends, dict):
            for tid, tc in trends.items():
                obj = tc if isinstance(tc, TrendClassification) else TrendClassification.model_validate(tc)
                self._trends[tid] = obj
        elif isinstance(trends, list):
            for tc in trends:
                obj = tc if isinstance(tc, TrendClassification) else TrendClassification.model_validate(tc)
                self._trends[obj.topic_id] = obj

        self._evolution: list[TopicEvolutionEvent] = [
            e if isinstance(e, TopicEvolutionEvent) else TopicEvolutionEvent.model_validate(e)
            for e in (evolution_events or [])
        ]
        self._evolution.sort(key=lambda e: e.timestamp)
        self._evaluation_report = evaluation_report
        self._pipeline_metadata: dict[str, Any] = dict(pipeline_metadata) if pipeline_metadata else {}
        self._micro_clusters_data: Optional[dict[str, Any]] = (
            dict(micro_clusters_data) if micro_clusters_data else None
        )
        self._embeddings_data: Optional[dict[str, Any]] = embeddings_data
        self._topic_keywords_data: Optional[dict[str, Any]] = (
            dict(topic_keywords_data) if topic_keywords_data else None
        )

    def source_info(self) -> dict[str, Any]:
        return {
            "source": self._source_name,
            "database_connected": False,
        }

    def get_topics(self) -> list[PersistentTopic]:
        return list(self._topics)

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]:
        return self._topics_by_id.get(topic_id)

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        plat_norm = platform.strip().lower() if platform else None
        results: list[dict[str, Any]] = []
        for post in self._posts:
            if topic_id is not None and post.get("persistent_topic_id") != topic_id:
                continue
            if plat_norm and post.get("platform", "").lower() != plat_norm:
                continue
            ts = post.get("_ts_dt")
            if start_date is not None and ts is not None and ts < start_date:
                continue
            if end_date is not None and ts is not None and ts > end_date:
                continue
            results.append({k: v for k, v in post.items() if k != "_ts_dt"})
        return results

    def get_activity_windows(
        self,
        topic_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[TopicActivityWindow]:
        out: list[TopicActivityWindow] = []
        for w in self._activity:
            if topic_id is not None and w.topic_id != topic_id:
                continue
            if start_date is not None and w.time_window < start_date:
                continue
            if end_date is not None and w.time_window > end_date:
                continue
            out.append(w)
        return out

    def get_trends(self) -> dict[str, TrendClassification]:
        return dict(self._trends)

    def get_evolution_events(
        self,
        topic_id: Optional[str] = None,
    ) -> list[TopicEvolutionEvent]:
        if topic_id is None:
            return list(self._evolution)
        return [
            e
            for e in self._evolution
            if e.previous_topic_id == topic_id or e.current_topic_id == topic_id
        ]

    def get_evaluation_report(self) -> Optional[dict[str, Any]]:
        return self._evaluation_report

    def get_pipeline_metadata(self) -> dict[str, Any]:
        return dict(self._pipeline_metadata)

    def get_micro_clusters(self) -> dict[str, Any]:
        if self._micro_clusters_data is not None:
            return dict(self._micro_clusters_data)
        return {
            "available": False,
            "source": self._source_name,
            "p_micro_clusters": [],
            "o_micro_clusters": [],
            "current_time": None,
            "last_pruning_time": None,
            "config": None,
            "total_processed": None,
        }

    def get_embeddings_data(self) -> Optional[dict[str, Any]]:
        return self._embeddings_data

    def get_topic_keywords_artifact(self) -> Optional[dict[str, Any]]:
        return self._topic_keywords_data


class JsonSnapshotDataProvider:
    """Loads pipeline outputs from `artifacts/pipeline_output.json` with mtime caching."""

    def __init__(
        self,
        snapshot_path: Path | str,
        evaluation_report_path: Optional[Path | str] = None,
        checkpoint_path: Optional[Path | str] = None,
        embeddings_path: Optional[Path | str] = None,
        topic_keywords_path: Optional[Path | str] = None,
        embed_summary_path: Optional[Path | str] = None,
        calibration_report_path: Optional[Path | str] = None,
    ) -> None:
        self._snapshot_path = Path(snapshot_path)
        base_dir = self._snapshot_path.parent
        self._eval_path = Path(evaluation_report_path) if evaluation_report_path else None
        self._checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path else base_dir / "pipeline_checkpoint.json"
        )
        self._embeddings_path = (
            Path(embeddings_path) if embeddings_path else base_dir / "posts_embeddings.npz"
        )
        self._keywords_path = (
            Path(topic_keywords_path) if topic_keywords_path else base_dir / "topic_keywords.json"
        )
        self._embed_summary_path = (
            Path(embed_summary_path) if embed_summary_path else base_dir / "embed_summary.json"
        )
        self._calibration_path = (
            Path(calibration_report_path)
            if calibration_report_path
            else base_dir / "denstream_calibration_report.json"
        )

        self._cached_mtime: Optional[float] = None
        self._snapshot_meta: dict[str, Any] = {}
        self._checkpoint_cache: tuple[Optional[float], Optional[dict[str, Any]]] = (None, None)
        self._embeddings_cache: tuple[Optional[float], Optional[dict[str, Any]]] = (None, None)
        self._keywords_cache: tuple[Optional[float], Optional[dict[str, Any]]] = (None, None)
        self._inner: InMemoryDataProvider = InMemoryDataProvider(source_name="empty")
        self._reload_if_needed()

    def _reload_if_needed(self) -> None:
        if not self._snapshot_path.exists():
            if self._cached_mtime is not None:
                self._cached_mtime = None
                self._snapshot_meta = {}
                self._inner = InMemoryDataProvider(source_name="empty")
            return
        try:
            mtime = self._snapshot_path.stat().st_mtime
        except OSError:
            return
        if self._cached_mtime == mtime:
            return

        payload = _load_json_file(self._snapshot_path)
        if not payload:
            return
        eval_report = _load_json_file(self._eval_path)
        self._snapshot_meta = {
            "generated_at": payload.get("generated_at"),
            "started_at": payload.get("started_at"),
            "database_backend": payload.get("database_backend"),
            "denstream_stats": payload.get("denstream_stats"),
        }
        self._inner = InMemoryDataProvider(
            topics=payload.get("topics", []),
            posts=payload.get("posts", []),
            activity_windows=payload.get("activity_windows", []),
            trends=payload.get("trends", []),
            evolution_events=payload.get("evolution_events", []),
            evaluation_report=eval_report,
            source_name="json_snapshot",
        )
        self._cached_mtime = mtime

    def _load_checkpoint_cached(self) -> Optional[dict[str, Any]]:
        if not self._checkpoint_path.exists():
            self._checkpoint_cache = (None, None)
            return None
        try:
            mtime = self._checkpoint_path.stat().st_mtime
        except OSError:
            return None
        if self._checkpoint_cache[0] == mtime and self._checkpoint_cache[1] is not None:
            return self._checkpoint_cache[1]
        loaded = _load_json_file(self._checkpoint_path)
        self._checkpoint_cache = (mtime, loaded)
        return loaded

    def source_info(self) -> dict[str, Any]:
        self._reload_if_needed()
        info = self._inner.source_info()
        info["snapshot_path"] = str(self._snapshot_path)
        info["snapshot_exists"] = self._snapshot_path.exists()
        return info

    def get_topics(self) -> list[PersistentTopic]:
        self._reload_if_needed()
        return self._inner.get_topics()

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]:
        self._reload_if_needed()
        return self._inner.get_topic(topic_id)

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        self._reload_if_needed()
        return self._inner.get_posts(
            topic_id=topic_id,
            platform=platform,
            start_date=start_date,
            end_date=end_date,
        )

    def get_activity_windows(
        self,
        topic_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[TopicActivityWindow]:
        self._reload_if_needed()
        return self._inner.get_activity_windows(
            topic_id=topic_id,
            start_date=start_date,
            end_date=end_date,
        )

    def get_trends(self) -> dict[str, TrendClassification]:
        self._reload_if_needed()
        return self._inner.get_trends()

    def get_evolution_events(
        self,
        topic_id: Optional[str] = None,
    ) -> list[TopicEvolutionEvent]:
        self._reload_if_needed()
        return self._inner.get_evolution_events(topic_id=topic_id)

    def get_evaluation_report(self) -> Optional[dict[str, Any]]:
        # Always check latest evaluation report file on disk if provided
        if self._eval_path is not None:
            loaded = _load_json_file(self._eval_path)
            if loaded is not None:
                return loaded
        return self._inner.get_evaluation_report()

    def get_pipeline_metadata(self) -> dict[str, Any]:
        self._reload_if_needed()
        cp = self._load_checkpoint_cached()
        embed_summary = _load_json_file(self._embed_summary_path)
        cal_report = _load_json_file(self._calibration_path)
        tracker_state = cp.get("tracker_state") if isinstance(cp, dict) else None
        return {
            "generated_at": self._snapshot_meta.get("generated_at"),
            "started_at": self._snapshot_meta.get("started_at"),
            "database_backend": self._snapshot_meta.get("database_backend"),
            "denstream_stats": self._snapshot_meta.get("denstream_stats"),
            "embed_summary": embed_summary,
            "calibration_report": cal_report,
            "checkpoint_available": cp is not None,
            "checkpoint_saved_at": cp.get("saved_at") if isinstance(cp, dict) else None,
            "tracker_pass_count": tracker_state.get("pass_count") if isinstance(tracker_state, dict) else None,
            "tracker_config": tracker_state.get("config") if isinstance(tracker_state, dict) else None,
        }

    def get_micro_clusters(self) -> dict[str, Any]:
        cp = self._load_checkpoint_cached()
        ds_state = cp.get("denstream_state") if isinstance(cp, dict) else None
        if not isinstance(ds_state, dict):
            return {
                "available": False,
                "source": "checkpoint_missing",
                "p_micro_clusters": [],
                "o_micro_clusters": [],
                "current_time": None,
                "last_pruning_time": None,
                "config": None,
                "total_processed": None,
            }
        return {
            "available": True,
            "source": "pipeline_checkpoint",
            "p_micro_clusters": list(ds_state.get("p_micro_clusters") or []),
            "o_micro_clusters": list(ds_state.get("o_micro_clusters") or []),
            "current_time": ds_state.get("current_time"),
            "last_pruning_time": ds_state.get("last_pruning_time"),
            "config": ds_state.get("config"),
            "total_processed": ds_state.get("total_processed"),
            "macro_pass_seq": ds_state.get("macro_pass_seq"),
        }

    def get_embeddings_data(self) -> Optional[dict[str, Any]]:
        if not self._embeddings_path.exists():
            self._embeddings_cache = (None, None)
            return None
        try:
            mtime = self._embeddings_path.stat().st_mtime
        except OSError:
            return None
        if self._embeddings_cache[0] == mtime and self._embeddings_cache[1] is not None:
            return self._embeddings_cache[1]

        try:
            with np.load(self._embeddings_path, allow_pickle=True) as npz:
                post_ids = [str(x) for x in npz["post_ids"].tolist()] if "post_ids" in npz.files else []
                embeddings = (
                    np.asarray(npz["embeddings"], dtype=np.float32)
                    if "embeddings" in npz.files
                    else np.empty((0, 0), dtype=np.float32)
                )
                timestamps = (
                    [str(x) for x in npz["timestamps"].tolist()]
                    if "timestamps" in npz.files
                    else []
                )
                subreddits = (
                    [str(x) for x in npz["subreddits"].tolist()]
                    if "subreddits" in npz.files
                    else []
                )
            data = {
                "post_ids": post_ids,
                "embeddings": embeddings,
                "timestamps": timestamps,
                "subreddits": subreddits,
                "path": str(self._embeddings_path),
                "mtime": mtime,
            }
            self._embeddings_cache = (mtime, data)
            return data
        except Exception as exc:
            logger.warning("Failed loading embeddings from %s: %s", self._embeddings_path, exc)
            return None

    def get_topic_keywords_artifact(self) -> Optional[dict[str, Any]]:
        if not self._keywords_path.exists():
            self._keywords_cache = (None, None)
            return None
        try:
            mtime = self._keywords_path.stat().st_mtime
        except OSError:
            return None
        if self._keywords_cache[0] == mtime and self._keywords_cache[1] is not None:
            return self._keywords_cache[1]
        loaded = _load_json_file(self._keywords_path)
        self._keywords_cache = (mtime, loaded)
        return loaded


class RepositoryDataProvider:
    """Adapter around PostgreSQL `TopicRepository` (duck-typed for clean decoupling).

    Reads topics, posts, activity windows, and evolution events directly from
    PostgreSQL + pgvector, while enriching with trend metadata stored in
    `topics.metadata['trend_classification']` or optional JSON snapshot fallback.
    """

    def __init__(
        self,
        repository: Any,
        evaluation_report_path: Optional[Path | str] = None,
        availability_cache_ttl: float = 30.0,
    ) -> None:
        self._repo = repository
        self._eval_path = Path(evaluation_report_path) if evaluation_report_path else None
        self._availability_cache_ttl = float(availability_cache_ttl)
        self._avail_checked_at: float = 0.0
        self._avail_cached: Optional[bool] = None

    def is_available(self) -> bool:
        now = time.monotonic()
        if (
            self._avail_cached is not None
            and (now - self._avail_checked_at) < self._availability_cache_ttl
        ):
            return self._avail_cached

        available = False
        try:
            if hasattr(self._repo, "manager") and hasattr(self._repo.manager, "is_available"):
                cfg = getattr(self._repo.manager, "config", None)
                if cfg is not None and not getattr(cfg, "url", None):
                    try:
                        with socket.create_connection((cfg.host, int(cfg.port)), timeout=0.35):
                            pass
                    except OSError:
                        self._avail_cached = False
                        self._avail_checked_at = now
                        return False
                ok, _ = self._repo.manager.is_available()
                available = bool(ok)
            elif hasattr(self._repo, "ping"):
                available = bool(self._repo.ping())
            else:
                _ = self.get_topics()
                available = True
        except Exception as exc:
            logger.debug("Repository unavailable: %s", exc)
            available = False

        self._avail_cached = available
        self._avail_checked_at = now
        return available

    def source_info(self) -> dict[str, Any]:
        connected = self.is_available()
        is_pg = hasattr(self._repo, "manager")
        return {
            "source": ("postgres" if is_pg else "repository") if connected else "postgres_unavailable",
            "database_connected": connected and is_pg,
        }

    def get_topics(self) -> list[PersistentTopic]:
        if hasattr(self._repo, "list_topics"):
            raw = self._repo.list_topics()
        elif hasattr(self._repo, "get_topics"):
            raw = self._repo.get_topics()
        elif hasattr(self._repo, "load_topics"):
            raw = self._repo.load_topics()
        else:
            return []
        return [
            t if isinstance(t, PersistentTopic) else PersistentTopic.model_validate(t)
            for t in raw
        ]

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]:
        if hasattr(self._repo, "get_topic"):
            item = self._repo.get_topic(topic_id)
            if item is None:
                return None
            return item if isinstance(item, PersistentTopic) else PersistentTopic.model_validate(item)
        for t in self.get_topics():
            if t.topic_id == topic_id:
                return t
        return None

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        raw_posts: list[Any] = []
        if hasattr(self._repo, "get_posts"):
            try:
                raw_posts = self._repo.get_posts(
                    topic_id=topic_id,
                    platform=platform,
                    limit=10000,
                )
            except TypeError:
                raw_posts = self._repo.get_posts()
        elif topic_id is not None and hasattr(self._repo, "get_posts_by_topic"):
            raw_posts = self._repo.get_posts_by_topic(topic_id)
        elif hasattr(self._repo, "list_posts"):
            raw_posts = self._repo.list_posts(topic_id=topic_id, platform=platform)
        normalized = [_normalize_post_dict(p) for p in raw_posts]
        plat_norm = platform.strip().lower() if platform else None
        out: list[dict[str, Any]] = []
        for post in normalized:
            if topic_id is not None and post.get("persistent_topic_id") != topic_id:
                continue
            if plat_norm and post.get("platform", "").lower() != plat_norm:
                continue
            ts = post.get("_ts_dt")
            if start_date is not None and ts is not None and ts < start_date:
                continue
            if end_date is not None and ts is not None and ts > end_date:
                continue
            out.append({k: v for k, v in post.items() if k != "_ts_dt"})
        return out

    def get_activity_windows(
        self,
        topic_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[TopicActivityWindow]:
        raw: list[Any] = []
        if hasattr(self._repo, "get_topic_activity"):
            if topic_id is not None:
                raw = self._repo.get_topic_activity(topic_id)
            else:
                for t in self.get_topics():
                    raw.extend(self._repo.get_topic_activity(t.topic_id))
        elif hasattr(self._repo, "list_topic_activity"):
            raw = self._repo.list_topic_activity(topic_id=topic_id)
        elif hasattr(self._repo, "get_activity_windows"):
            raw = self._repo.get_activity_windows(topic_id=topic_id)

        windows = [
            w if isinstance(w, TopicActivityWindow) else TopicActivityWindow.model_validate(w)
            for w in raw
        ]
        out: list[TopicActivityWindow] = []
        for w in windows:
            if topic_id is not None and w.topic_id != topic_id:
                continue
            if start_date is not None and w.time_window < start_date:
                continue
            if end_date is not None and w.time_window > end_date:
                continue
            out.append(w)
        out.sort(key=lambda w: (w.topic_id, w.time_window))
        return out

    def get_trends(self) -> dict[str, TrendClassification]:
        trends: dict[str, TrendClassification] = {}
        for topic in self.get_topics():
            tc_raw = topic.metadata.get("trend_classification") if isinstance(topic.metadata, dict) else None
            if isinstance(tc_raw, TrendClassification):
                trends[topic.topic_id] = tc_raw
            elif isinstance(tc_raw, dict):
                try:
                    trends[topic.topic_id] = TrendClassification.model_validate(tc_raw)
                except Exception:
                    pass
        return trends

    def get_evolution_events(
        self,
        topic_id: Optional[str] = None,
    ) -> list[TopicEvolutionEvent]:
        raw: list[Any] = []
        if hasattr(self._repo, "get_evolution_events"):
            raw = self._repo.get_evolution_events(topic_id=topic_id)
        elif hasattr(self._repo, "list_evolution_events"):
            raw = self._repo.list_evolution_events(topic_id=topic_id)
        events = [
            e if isinstance(e, TopicEvolutionEvent) else TopicEvolutionEvent.model_validate(e)
            for e in raw
        ]
        if topic_id is not None:
            events = [
                e
                for e in events
                if e.previous_topic_id == topic_id or e.current_topic_id == topic_id
            ]
        events.sort(key=lambda e: e.timestamp)
        return events

    def get_evaluation_report(self) -> Optional[dict[str, Any]]:
        return _load_json_file(self._eval_path)

    def get_pipeline_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "generated_at": None,
            "started_at": None,
            "database_backend": "postgres",
            "denstream_stats": None,
            "embed_summary": None,
            "calibration_report": None,
            "checkpoint_available": False,
            "checkpoint_saved_at": None,
            "tracker_pass_count": None,
            "tracker_config": None,
        }
        try:
            if hasattr(self._repo, "load_state"):
                wm = self._repo.load_state("pipeline_watermark")
                tr = self._repo.load_state("tracker_state")
                ds = self._repo.load_state("denstream_state")
                if wm or tr or ds:
                    meta["checkpoint_available"] = True
                if isinstance(wm, dict):
                    meta["checkpoint_saved_at"] = wm.get("saved_at")
                if isinstance(tr, dict):
                    meta["tracker_pass_count"] = tr.get("pass_count")
                    meta["tracker_config"] = tr.get("config")
                if isinstance(ds, dict):
                    meta["denstream_stats"] = {
                        "initialized": ds.get("initialized"),
                        "total_processed": ds.get("total_processed"),
                        "num_p_micro_clusters": len(ds.get("p_micro_clusters") or []),
                        "num_o_micro_clusters": len(ds.get("o_micro_clusters") or []),
                        "current_time": ds.get("current_time"),
                        "last_pruning_time": ds.get("last_pruning_time"),
                        "macro_passes": ds.get("macro_pass_seq"),
                    }
        except Exception as exc:
            logger.debug("Repository pipeline metadata lookup failed: %s", exc)
        return meta

    def get_micro_clusters(self) -> dict[str, Any]:
        try:
            if hasattr(self._repo, "load_state"):
                ds = self._repo.load_state("denstream_state")
                if isinstance(ds, dict) and (ds.get("p_micro_clusters") or ds.get("o_micro_clusters")):
                    return {
                        "available": True,
                        "source": "repository_state",
                        "p_micro_clusters": list(ds.get("p_micro_clusters") or []),
                        "o_micro_clusters": list(ds.get("o_micro_clusters") or []),
                        "current_time": ds.get("current_time"),
                        "last_pruning_time": ds.get("last_pruning_time"),
                        "config": ds.get("config"),
                        "total_processed": ds.get("total_processed"),
                        "macro_pass_seq": ds.get("macro_pass_seq"),
                    }
            if hasattr(self._repo, "load_micro_clusters"):
                mcs = self._repo.load_micro_clusters()
                if mcs:
                    p_list = []
                    o_list = []
                    for mc in mcs:
                        item = {
                            "mc_id": mc.micro_cluster_id,
                            "mc_type": mc.micro_cluster_type.value
                            if hasattr(mc.micro_cluster_type, "value")
                            else str(mc.micro_cluster_type),
                            "dim": len(mc.center or mc.cf1),
                            "weight": float(mc.weight),
                            "center": list(mc.center),
                            "radius": float(mc.radius),
                            "creation_time": mc.creation_time.timestamp() / 3600.0,
                            "last_updated": mc.last_updated.timestamp() / 3600.0,
                            "post_ids": list(mc.post_ids),
                            "point_count": len(mc.post_ids),
                            "associated_topic_id": mc.associated_topic_id,
                            "decay_lambda": mc.metadata.get("decay_lambda"),
                            "time_unit_seconds": 3600.0,
                        }
                        if item["mc_type"] == "potential":
                            p_list.append(item)
                        else:
                            o_list.append(item)
                    return {
                        "available": True,
                        "source": "repository_table",
                        "p_micro_clusters": p_list,
                        "o_micro_clusters": o_list,
                        "current_time": None,
                        "last_pruning_time": None,
                        "config": None,
                        "total_processed": None,
                    }
        except Exception as exc:
            logger.debug("Repository micro-cluster lookup failed: %s", exc)
        return {
            "available": False,
            "source": "repository_empty",
            "p_micro_clusters": [],
            "o_micro_clusters": [],
            "current_time": None,
            "last_pruning_time": None,
            "config": None,
            "total_processed": None,
        }

    def get_embeddings_data(self) -> Optional[dict[str, Any]]:
        try:
            posts = self.get_posts()
            valid = [p for p in posts if p.get("embedding")]
            if not valid:
                return None
            return {
                "post_ids": [str(p["post_id"]) for p in valid],
                "embeddings": np.asarray([p["embedding"] for p in valid], dtype=np.float32),
                "timestamps": [str(p.get("timestamp") or "") for p in valid],
                "subreddits": [
                    str((p.get("metadata") or {}).get("subreddit", "")) for p in valid
                ],
                "path": "database",
                "mtime": 0.0,
            }
        except Exception:
            return None

    def get_topic_keywords_artifact(self) -> Optional[dict[str, Any]]:
        return None


class CompositeDataProvider:
    """Uses PostgreSQL repository when live & populated; otherwise falls back to JSON snapshot."""

    def __init__(
        self,
        primary: Optional[RepositoryDataProvider],
        fallback: JsonSnapshotDataProvider,
    ) -> None:
        self._primary = primary
        self._fallback = fallback

    def _active(self) -> tuple[DataProvider, bool]:
        if self._primary is not None:
            try:
                if self._primary.is_available():
                    topics = self._primary.get_topics()
                    if topics:
                        return self._primary, True
            except Exception as exc:
                logger.debug("Falling back to JSON snapshot provider: %s", exc)
        return self._fallback, False

    def source_info(self) -> dict[str, Any]:
        provider, using_db = self._active()
        info = provider.source_info()
        info["database_connected"] = using_db
        return info

    def get_topics(self) -> list[PersistentTopic]:
        provider, _ = self._active()
        return provider.get_topics()

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]:
        provider, _ = self._active()
        return provider.get_topic(topic_id)

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        provider, _ = self._active()
        return provider.get_posts(
            topic_id=topic_id,
            platform=platform,
            start_date=start_date,
            end_date=end_date,
        )

    def get_activity_windows(
        self,
        topic_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[TopicActivityWindow]:
        provider, _ = self._active()
        return provider.get_activity_windows(
            topic_id=topic_id,
            start_date=start_date,
            end_date=end_date,
        )

    def get_trends(self) -> dict[str, TrendClassification]:
        provider, _ = self._active()
        trends = provider.get_trends()
        if not trends and provider is self._primary:
            return self._fallback.get_trends()
        return trends

    def get_evolution_events(
        self,
        topic_id: Optional[str] = None,
    ) -> list[TopicEvolutionEvent]:
        provider, _ = self._active()
        return provider.get_evolution_events(topic_id=topic_id)

    def get_evaluation_report(self) -> Optional[dict[str, Any]]:
        report = self._fallback.get_evaluation_report()
        if report is not None:
            return report
        if self._primary is not None:
            return self._primary.get_evaluation_report()
        return None

    def get_pipeline_metadata(self) -> dict[str, Any]:
        fb_meta = self._fallback.get_pipeline_metadata()
        provider, using_db = self._active()
        if using_db:
            db_meta = provider.get_pipeline_metadata()
            merged = dict(fb_meta)
            for k, v in db_meta.items():
                if v is not None and v is not False:
                    merged[k] = v
            return merged
        return fb_meta

    def get_micro_clusters(self) -> dict[str, Any]:
        provider, using_db = self._active()
        if using_db:
            mc = provider.get_micro_clusters()
            if mc.get("available"):
                return mc
        return self._fallback.get_micro_clusters()

    def get_embeddings_data(self) -> Optional[dict[str, Any]]:
        fb_emb = self._fallback.get_embeddings_data()
        if fb_emb is not None:
            return fb_emb
        provider, using_db = self._active()
        if using_db:
            return provider.get_embeddings_data()
        return None

    def get_topic_keywords_artifact(self) -> Optional[dict[str, Any]]:
        fb_kw = self._fallback.get_topic_keywords_artifact()
        if fb_kw is not None:
            return fb_kw
        provider, using_db = self._active()
        if using_db:
            return provider.get_topic_keywords_artifact()
        return None


def derive_trend_classification(
    topic: PersistentTopic,
    explicit_trend: Optional[TrendClassification],
    activity_windows: list[TopicActivityWindow],
) -> TrendClassification:
    """Return explicit TrendClassification or synthesize one safely from topic + activity."""
    if explicit_trend is not None:
        return explicit_trend

    meta = topic.metadata if isinstance(topic.metadata, dict) else {}
    latest = activity_windows[-1] if activity_windows else None
    is_reactivated = bool(meta.get("is_reactivated", False))
    is_newly_discovered = bool(
        meta.get(
            "is_newly_discovered",
            topic.current_status == TopicStatus.EMERGING and not is_reactivated,
        )
    )
    return TrendClassification(
        topic_id=topic.topic_id,
        status=topic.current_status,
        previous_status=meta.get("previous_status"),
        evaluated_at=latest.time_window if latest else topic.last_seen,
        window_size_hours=latest.window_size_hours if latest else 24.0,
        post_count_window=latest.post_count if latest else topic.post_count,
        total_post_count=topic.post_count,
        rolling_average=latest.rolling_average if latest else 0.0,
        baseline_average=latest.long_rolling_average if latest else 0.0,
        growth_rate=latest.growth_rate if latest else 0.0,
        z_score=latest.z_score if latest else 0.0,
        change_point_detected=latest.change_point_detected if latest else False,
        change_point_score=latest.change_point_score if latest else 0.0,
        consecutive_active_windows=sum(1 for w in activity_windows if w.post_count > 0),
        is_newly_discovered=is_newly_discovered,
        is_reactivated=is_reactivated,
        reason=str(meta.get("trend_reason") or "Derived from persisted topic status"),
    )


def create_data_provider(
    config: AppConfig,
    snapshot_path: Optional[Path | str] = None,
    evaluation_report_path: Optional[Path | str] = None,
    repository: Optional[Any] = None,
) -> DataProvider:
    """Create the default CompositeDataProvider from AppConfig + optional repository."""
    artifacts_dir = Path(config.project.artifacts_dir)
    resolved_snapshot = Path(snapshot_path) if snapshot_path else artifacts_dir / "pipeline_output.json"
    resolved_eval = (
        Path(evaluation_report_path)
        if evaluation_report_path
        else artifacts_dir / "evaluation_report.json"
    )
    fallback = JsonSnapshotDataProvider(
        snapshot_path=resolved_snapshot,
        evaluation_report_path=resolved_eval,
        checkpoint_path=artifacts_dir / "pipeline_checkpoint.json",
        embeddings_path=Path(config.embeddings.cache_path),
        topic_keywords_path=artifacts_dir / "topic_keywords.json",
        embed_summary_path=artifacts_dir / "embed_summary.json",
        calibration_report_path=artifacts_dir / "denstream_calibration_report.json",
    )

    repo_provider: Optional[RepositoryDataProvider] = None
    if repository is not None:
        repo_provider = RepositoryDataProvider(
            repository=repository,
            evaluation_report_path=resolved_eval,
        )
    else:
        # Attempt lazy optional connection to PostgreSQL repository if installed
        try:
            from src.db.connection import DatabaseManager
            from src.db.repository import PostgresRepository

            manager = DatabaseManager(config.database)
            repo = PostgresRepository(manager)
            repo_provider = RepositoryDataProvider(
                repository=repo,
                evaluation_report_path=resolved_eval,
            )
        except Exception as exc:
            logger.debug("PostgreSQL repository not initialized at API startup: %s", exc)

    return CompositeDataProvider(primary=repo_provider, fallback=fallback)
