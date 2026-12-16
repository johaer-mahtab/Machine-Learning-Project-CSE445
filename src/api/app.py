"""FastAPI application exposing Topic Discovery, Emerging Trends, Evolution, and Dashboard UI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.api.data_provider import (
    DataProvider,
    _parse_dt,
    create_data_provider,
    derive_trend_classification,
)
from src.api.trend_explainer import (
    build_trend_explanation,
    compute_trailing_inactive_windows,
    compute_window_range_summary,
)
from src.clustering.micro_cluster import stream_time_to_datetime
from src.config import AppConfig, load_config
from src.schemas import (
    EvolutionRelationship,
    PersistentTopic,
    TopicActivityWindow,
    TopicStatus,
    TrendClassification,
)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


def _parse_date_param(value: Optional[str], *, end_of_day: bool = False) -> Optional[datetime]:
    """Parse an ISO-8601 date or datetime query parameter into UTC."""
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            suffix = "T23:59:59.999999+00:00" if end_of_day else "T00:00:00+00:00"
            return datetime.fromisoformat(raw + suffix).astimezone(timezone.utc)
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid ISO-8601 date/datetime parameter '{value}': {exc}",
        ) from exc


def _compute_lifecycle_badge(trend: TrendClassification) -> tuple[str, str]:
    """Return (badge_code, human_label) clearly distinguishing Emerging vs Reactivated Trending."""
    status_val = trend.status.value if isinstance(trend.status, TopicStatus) else str(trend.status)
    if trend.is_reactivated:
        return "reactivated_trending", "Reactivated · Trending"
    if status_val == TopicStatus.EMERGING.value and trend.is_newly_discovered:
        return "newly_discovered_emerging", "New · Emerging"
    if status_val == TopicStatus.EMERGING.value:
        return "newly_discovered_emerging", "New · Emerging"
    if status_val == TopicStatus.TRENDING.value:
        return "trending", "Trending"
    if status_val == TopicStatus.DECLINING.value:
        return "declining", "Declining"
    if status_val == TopicStatus.DORMANT.value:
        return "dormant", "Dormant"
    return "stable", "Stable"


def _select_representative_posts(
    topic: PersistentTopic,
    topic_posts: list[dict[str, Any]],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Select representative posts prioritizing KeyBERT/LLM representative_post_ids."""
    if not topic_posts:
        return []
    rep_ids: list[str] = []
    if isinstance(topic.metadata, dict):
        raw_ids = topic.metadata.get("representative_post_ids")
        if isinstance(raw_ids, list):
            rep_ids = [str(pid) for pid in raw_ids]

    by_id = {str(p.get("post_id", "")): p for p in topic_posts}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for pid in rep_ids:
        post = by_id.get(pid)
        if post is not None and pid not in seen:
            selected.append(post)
            seen.add(pid)
            if len(selected) >= limit:
                break

    if len(selected) < limit:
        # Fill remaining slots sorted by engagement (if present) then most recent timestamp
        remaining = [p for p in topic_posts if str(p.get("post_id", "")) not in seen]

        def _sort_key(post: dict[str, Any]) -> tuple[float, str]:
            meta = post.get("metadata") if isinstance(post.get("metadata"), dict) else {}
            eng = meta.get("engagement", 0)
            try:
                eng_f = float(eng) if eng is not None else 0.0
            except (TypeError, ValueError):
                eng_f = 0.0
            return (eng_f, str(post.get("timestamp") or ""))

        remaining.sort(key=_sort_key, reverse=True)
        for post in remaining:
            selected.append(post)
            if len(selected) >= limit:
                break

    return [
        {
            "post_id": p.get("post_id", ""),
            "source_id": p.get("source_id", ""),
            "platform": p.get("platform", "reddit"),
            "timestamp": p.get("timestamp"),
            "raw_text": p.get("raw_text", ""),
            "clean_text": p.get("clean_text", ""),
            "post_url": _extract_post_url(p.get("metadata")),
            "metadata": p.get("metadata", {}),
        }
        for p in selected
    ]


def _extract_post_url(metadata: Any) -> Optional[str]:
    if not isinstance(metadata, dict):
        return None
    for key in ("post_url", "url", "permalink", "link"):
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            if raw.startswith("/r/"):
                return f"https://www.reddit.com{raw}"
            return raw
    return None


def _extract_engagement(metadata: Any) -> Optional[int | float]:
    if not isinstance(metadata, dict):
        return None
    val = metadata.get("engagement")
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return int(num) if num.is_integer() else round(num, 4)


def _collect_available_platforms(
    all_topics: list[PersistentTopic],
    all_posts: list[dict[str, Any]],
) -> list[str]:
    platforms: set[str] = set()
    for post in all_posts:
        plat = post.get("platform")
        if plat:
            platforms.add(str(plat).lower())
    for topic in all_topics:
        for plat in (topic.platform_distribution or {}).keys():
            if plat:
                platforms.add(str(plat).lower())
    return sorted(platforms)


def _compute_dataset_timestamp_bounds(
    all_topics: list[PersistentTopic],
    all_posts: list[dict[str, Any]],
    all_windows: list[TopicActivityWindow],
) -> tuple[Optional[datetime], Optional[datetime]]:
    all_dts: list[datetime] = [w.time_window for w in all_windows]
    for post in all_posts:
        dt = _parse_dt(post.get("timestamp"))
        if dt is not None:
            all_dts.append(dt)
    for topic in all_topics:
        all_dts.append(topic.first_seen)
        all_dts.append(topic.last_seen)
    if not all_dts:
        return None, None
    return min(all_dts), max(all_dts)


def _serialize_evolution_events(
    events: list[Any],
    all_topics_map: dict[str, str],
) -> list[dict[str, Any]]:
    return [
        {
            "event_id": e.event_id,
            "previous_topic_id": e.previous_topic_id,
            "previous_topic_name": all_topics_map.get(e.previous_topic_id, e.previous_topic_id),
            "current_topic_id": e.current_topic_id,
            "current_topic_name": all_topics_map.get(e.current_topic_id, e.current_topic_id),
            "relationship_type": (
                e.relationship_type.value
                if isinstance(e.relationship_type, EvolutionRelationship)
                else str(e.relationship_type)
            ),
            "similarity_score": round(float(e.similarity_score), 4),
            "cosine_similarity": (
                round(float(e.cosine_similarity), 4) if e.cosine_similarity is not None else None
            ),
            "keyword_overlap": (
                round(float(e.keyword_overlap), 4) if e.keyword_overlap is not None else None
            ),
            "composition_overlap": (
                round(float(e.composition_overlap), 4)
                if e.composition_overlap is not None
                else None
            ),
            "timestamp": e.timestamp.isoformat(),
            "metadata": e.metadata,
        }
        for e in events
    ]


def _cosine_sim_lists(vec_a: list[float], vec_b: list[float]) -> Optional[float]:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return None
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a, b) / (na * nb))


def _compute_related_topics(
    target: PersistentTopic,
    all_topics: list[PersistentTopic],
    trends_map: dict[str, TrendClassification],
    windows_by_topic: dict[str, list[TopicActivityWindow]],
    evolution_events: list[Any],
    limit: int = 5,
) -> list[dict[str, Any]]:
    linked_ids: set[str] = set()
    for ev in evolution_events:
        if ev.previous_topic_id == target.topic_id and ev.current_topic_id != target.topic_id:
            linked_ids.add(ev.current_topic_id)
        if ev.current_topic_id == target.topic_id and ev.previous_topic_id != target.topic_id:
            linked_ids.add(ev.previous_topic_id)

    target_kw = {k.lower() for k in (target.keywords or []) if k}
    candidates: list[tuple[float, dict[str, Any]]] = []
    for other in all_topics:
        if other.topic_id == target.topic_id:
            continue
        cos = _cosine_sim_lists(target.representative_embedding, other.representative_embedding)
        other_kw = {k.lower() for k in (other.keywords or []) if k}
        shared_kw = sorted(target_kw & other_kw)
        union_kw = target_kw | other_kw
        kw_jaccard = (len(shared_kw) / len(union_kw)) if union_kw else 0.0
        score = cos if cos is not None else kw_jaccard

        trend = derive_trend_classification(
            other, trends_map.get(other.topic_id), windows_by_topic.get(other.topic_id, [])
        )
        badge_code, badge_label = _compute_lifecycle_badge(trend)
        status_val = trend.status.value if isinstance(trend.status, TopicStatus) else str(trend.status)
        candidates.append(
            (
                float(score),
                {
                    "topic_id": other.topic_id,
                    "topic_name": other.topic_name or other.topic_id,
                    "description": other.description,
                    "current_status": status_val,
                    "lifecycle_badge": badge_code,
                    "lifecycle_label": badge_label,
                    "post_count": int(other.post_count),
                    "cosine_similarity": round(float(cos), 4) if cos is not None else None,
                    "shared_keywords": shared_kw[:5],
                    "has_evolution_link": other.topic_id in linked_ids,
                },
            )
        )

    candidates.sort(key=lambda pair: (pair[0], pair[1]["post_count"]), reverse=True)
    return [item for _, item in candidates[:limit]]


def _detect_available_projection_methods() -> list[str]:
    methods = ["pca", "tsne"]
    try:
        importlib.import_module("umap")
        methods.append("umap")
    except ImportError:
        pass
    return methods


def _serialize_trend(trend: TrendClassification) -> dict[str, Any]:
    badge_code, badge_label = _compute_lifecycle_badge(trend)
    status_val = trend.status.value if isinstance(trend.status, TopicStatus) else str(trend.status)
    prev_val = (
        trend.previous_status.value
        if isinstance(trend.previous_status, TopicStatus)
        else trend.previous_status
    )
    return {
        "topic_id": trend.topic_id,
        "status": status_val,
        "previous_status": prev_val,
        "evaluated_at": trend.evaluated_at.isoformat(),
        "window_size_hours": trend.window_size_hours,
        "post_count_window": trend.post_count_window,
        "total_post_count": trend.total_post_count,
        "rolling_average": round(float(trend.rolling_average), 4),
        "baseline_average": round(float(trend.baseline_average), 4),
        "growth_rate": round(float(trend.growth_rate), 4),
        "z_score": round(float(trend.z_score), 4),
        "change_point_detected": bool(trend.change_point_detected),
        "change_point_score": round(float(trend.change_point_score), 4),
        "consecutive_active_windows": int(trend.consecutive_active_windows),
        "is_newly_discovered": bool(trend.is_newly_discovered),
        "is_reactivated": bool(trend.is_reactivated),
        "lifecycle_badge": badge_code,
        "lifecycle_label": badge_label,
        "reason": trend.reason,
        "metadata": trend.metadata,
    }


def _serialize_activity_window(
    window: TopicActivityWindow,
    platform: Optional[str] = None,
) -> dict[str, Any]:
    plat_dist = {k.lower(): int(v) for k, v in (window.platform_distribution or {}).items()}
    post_count = window.post_count
    if platform:
        post_count = plat_dist.get(platform.lower(), 0)
    status_val = (
        window.trend_status.value
        if isinstance(window.trend_status, TopicStatus)
        else str(window.trend_status)
    )
    return {
        "topic_id": window.topic_id,
        "time_window": window.time_window.isoformat(),
        "window_size_hours": window.window_size_hours,
        "post_count": int(post_count),
        "cumulative_post_count": int(window.cumulative_post_count),
        "arrival_rate": round(float(window.arrival_rate), 4),
        "volume_delta": round(float(window.volume_delta), 4),
        "growth_rate": round(float(window.growth_rate), 4),
        "rolling_average": round(float(window.rolling_average), 4),
        "long_rolling_average": round(float(window.long_rolling_average), 4),
        "z_score": round(float(window.z_score), 4),
        "change_point_score": round(float(window.change_point_score), 4),
        "change_point_detected": bool(window.change_point_detected),
        "trend_status": status_val,
        "platform_distribution": plat_dist,
    }


def _topic_matches_filters(
    topic: PersistentTopic,
    trend: TrendClassification,
    topic_posts: list[dict[str, Any]],
    *,
    q: Optional[str] = None,
    status: Optional[str] = None,
    platform: Optional[str] = None,
    start_dt: Optional[datetime] = None,
    end_dt: Optional[datetime] = None,
) -> bool:
    if status:
        requested = {s.strip().lower() for s in status.split(",") if s.strip()}
        cur_status = trend.status.value if isinstance(trend.status, TopicStatus) else str(trend.status).lower()
        badge_code, _ = _compute_lifecycle_badge(trend)
        matched_status = False
        if cur_status in requested or badge_code in requested:
            matched_status = True
        if "reactivated" in requested and trend.is_reactivated:
            matched_status = True
        if "newly_discovered" in requested and trend.is_newly_discovered:
            matched_status = True
        if not matched_status:
            return False

    if platform:
        plat_norm = platform.strip().lower()
        dist_keys = {k.lower(): v for k, v in (topic.platform_distribution or {}).items()}
        has_in_dist = dist_keys.get(plat_norm, 0) > 0
        has_in_posts = any(str(p.get("platform", "")).lower() == plat_norm for p in topic_posts)
        if not (has_in_dist or has_in_posts):
            return False

    if start_dt is not None and topic.last_seen < start_dt:
        return False
    if end_dt is not None and topic.first_seen > end_dt:
        return False

    if q:
        needle = q.strip().lower()
        if needle:
            haystack_parts = [
                topic.topic_id,
                topic.topic_name,
                topic.description,
                topic.main_subject,
                " ".join(topic.subtopics),
                " ".join(topic.keywords),
                " ".join(str(p.get("raw_text", ""))[:300] for p in topic_posts[:5]),
            ]
            haystack = " ".join(haystack_parts).lower()
            if needle not in haystack:
                return False

    return True


def create_app(
    config: Optional[AppConfig] = None,
    data_provider: Optional[DataProvider] = None,
    snapshot_path: Optional[Path | str] = None,
    evaluation_report_path: Optional[Path | str] = None,
    repository: Optional[Any] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injected data provider."""
    cfg = config or load_config()
    provider = data_provider or create_data_provider(
        cfg,
        snapshot_path=snapshot_path,
        evaluation_report_path=evaluation_report_path,
        repository=repository,
    )

    fastapi_app = FastAPI(
        title="Dynamic Social Media Topic Clustering & Emerging Trend Detection",
        description=(
            "REST API and Interactive Visualization Dashboard for SBERT + DenStream "
            "dynamic topic discovery, persistent topic evolution, KeyBERT + LLM labeling, "
            "and independent temporal emerging trend detection."
        ),
        version="0.1.0",
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @fastapi_app.middleware("http")
    async def add_dashboard_no_cache_headers(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    fastapi_app.state.config = cfg
    fastapi_app.state.provider = provider
    fastapi_app.state.projection_cache = {}

    if DASHBOARD_DIR.exists():
        fastapi_app.mount(
            "/static",
            StaticFiles(directory=str(DASHBOARD_DIR)),
            name="dashboard-static",
        )

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_dashboard() -> Any:
        index_path = DASHBOARD_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path), media_type="text/html; charset=utf-8")
        return HTMLResponse(
            "<h1>Topic Clustering & Emerging Trend Dashboard</h1>"
            "<p>Dashboard assets not found at src/dashboard/index.html.</p>",
            status_code=200,
        )

    @fastapi_app.get("/api/health")
    def get_health() -> dict[str, Any]:
        info = provider.source_info()
        topics = provider.get_topics()
        posts = provider.get_posts()
        events = provider.get_evolution_events()
        return {
            "status": "ok",
            "source": info.get("source", "unknown"),
            "database_connected": bool(info.get("database_connected", False)),
            "topic_count": len(topics),
            "post_count": len(posts),
            "evolution_event_count": len(events),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @fastapi_app.get("/api/topics")
    def list_topics(
        q: Optional[str] = Query(default=None, description="Keyword/topic search query"),
        status: Optional[str] = Query(
            default=None,
            description=(
                "Filter by lifecycle status (emerging, trending, stable, declining, dormant, "
                "newly_discovered, reactivated; comma-separated supported)"
            ),
        ),
        platform: Optional[str] = Query(default=None, description="Filter by source platform"),
        start_date: Optional[str] = Query(default=None, description="Filter topics active on/after ISO date"),
        end_date: Optional[str] = Query(default=None, description="Filter topics active on/before ISO date"),
        sort_by: str = Query(
            default="post_count",
            description="Sort field: post_count, growth_rate, z_score, last_seen, first_seen, topic_name",
        ),
        order: str = Query(default="desc", description="Sort order: asc or desc"),
    ) -> dict[str, Any]:
        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)

        all_topics = provider.get_topics()
        trends_map = provider.get_trends()
        all_posts = provider.get_posts()
        all_windows = provider.get_activity_windows()

        posts_by_topic: dict[str, list[dict[str, Any]]] = {}
        available_platforms: set[str] = set()
        for post in all_posts:
            plat = str(post.get("platform") or "reddit").lower()
            available_platforms.add(plat)
            tid = post.get("persistent_topic_id")
            if tid:
                posts_by_topic.setdefault(str(tid), []).append(post)

        for topic in all_topics:
            for plat in (topic.platform_distribution or {}).keys():
                available_platforms.add(plat.lower())

        windows_by_topic: dict[str, list[TopicActivityWindow]] = {}
        for w in all_windows:
            windows_by_topic.setdefault(w.topic_id, []).append(w)

        results: list[dict[str, Any]] = []
        for topic in all_topics:
            t_windows = windows_by_topic.get(topic.topic_id, [])
            trend = derive_trend_classification(topic, trends_map.get(topic.topic_id), t_windows)
            t_posts = posts_by_topic.get(topic.topic_id, [])

            if not _topic_matches_filters(
                topic,
                trend,
                t_posts,
                q=q,
                status=status,
                platform=platform,
                start_dt=start_dt,
                end_dt=end_dt,
            ):
                continue

            filtered_posts = provider.get_posts(
                topic_id=topic.topic_id,
                platform=platform,
                start_date=start_dt,
                end_date=end_dt,
            )
            rep_posts = _select_representative_posts(topic, filtered_posts or t_posts, limit=3)
            badge_code, badge_label = _compute_lifecycle_badge(trend)
            trend_dict = _serialize_trend(trend)

            display_post_count = (
                int(topic.platform_distribution.get(platform.lower(), len(filtered_posts)))
                if platform
                else int(topic.post_count or len(t_posts))
            )
            sorted_windows = sorted(t_windows, key=lambda x: x.time_window)
            sparkline = [
                {
                    "time_window": w.time_window.isoformat(),
                    "post_count": int(
                        (w.platform_distribution or {}).get(platform.lower(), 0)
                        if platform
                        else w.post_count
                    ),
                }
                for w in sorted_windows
            ]
            latest_arrival_rate = (
                round(float(sorted_windows[-1].arrival_rate), 4) if sorted_windows else None
            )
            trailing_inactive_windows = compute_trailing_inactive_windows(trend, sorted_windows)

            results.append(
                {
                    "topic_id": topic.topic_id,
                    "topic_name": topic.topic_name or topic.topic_id,
                    "description": topic.description,
                    "main_subject": topic.main_subject,
                    "subtopics": list(topic.subtopics),
                    "keywords": list(topic.keywords),
                    "first_seen": topic.first_seen.isoformat(),
                    "last_seen": topic.last_seen.isoformat(),
                    "current_status": trend_dict["status"],
                    "post_count": display_post_count,
                    "total_post_count": int(topic.post_count or len(t_posts)),
                    "current_window_volume": int(trend_dict["post_count_window"]),
                    "growth_rate": trend_dict["growth_rate"],
                    "latest_arrival_rate": latest_arrival_rate,
                    "trailing_inactive_windows": trailing_inactive_windows,
                    "activity_sparkline": sparkline,
                    "platform_distribution": {
                        k.lower(): int(v) for k, v in (topic.platform_distribution or {}).items()
                    },
                    "is_newly_discovered": trend_dict["is_newly_discovered"],
                    "is_reactivated": trend_dict["is_reactivated"],
                    "lifecycle_badge": badge_code,
                    "lifecycle_label": badge_label,
                    "trend_summary": trend_dict,
                    "representative_posts": rep_posts,
                }
            )

        reverse = order.strip().lower() != "asc"

        def _topic_sort_key(item: dict[str, Any]) -> Any:
            if sort_by == "growth_rate":
                return item["trend_summary"]["growth_rate"]
            if sort_by == "z_score":
                return item["trend_summary"]["z_score"]
            if sort_by == "last_seen":
                return item["last_seen"]
            if sort_by == "first_seen":
                return item["first_seen"]
            if sort_by == "topic_name":
                return item["topic_name"].lower()
            return item["post_count"]

        results.sort(key=_topic_sort_key, reverse=reverse)

        return {
            "total": len(results),
            "filters": {
                "q": q,
                "status": status,
                "platform": platform,
                "start_date": start_date,
                "end_date": end_date,
                "sort_by": sort_by,
                "order": "desc" if reverse else "asc",
            },
            "available_platforms": sorted(available_platforms),
            "topics": results,
        }

    @fastapi_app.get("/api/topics/{topic_id}")
    def get_topic_detail(
        topic_id: str,
        platform: Optional[str] = Query(default=None, description="Optional platform filter"),
        start_date: Optional[str] = Query(default=None, description="Optional activity/post start date"),
        end_date: Optional[str] = Query(default=None, description="Optional activity/post end date"),
    ) -> dict[str, Any]:
        topic = provider.get_topic(topic_id)
        if topic is None:
            raise HTTPException(status_code=404, detail=f"Topic '{topic_id}' not found")

        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)

        all_topics_map = {t.topic_id: (t.topic_name or t.topic_id) for t in provider.get_topics()}
        windows = provider.get_activity_windows(
            topic_id=topic_id,
            start_date=start_dt,
            end_date=end_dt,
        )
        all_topic_windows = provider.get_activity_windows(topic_id=topic_id)
        trends_map = provider.get_trends()
        trend = derive_trend_classification(topic, trends_map.get(topic_id), all_topic_windows)
        trend_dict = _serialize_trend(trend)
        trend_explanation = build_trend_explanation(topic, trend, all_topic_windows)
        badge_code, badge_label = _compute_lifecycle_badge(trend)

        all_topic_posts = provider.get_posts(topic_id=topic_id)
        posts = provider.get_posts(
            topic_id=topic_id,
            platform=platform,
            start_date=start_dt,
            end_date=end_dt,
        )
        rep_posts = _select_representative_posts(topic, posts, limit=8)

        events = provider.get_evolution_events(topic_id=topic_id)
        serialized_events = _serialize_evolution_events(events, all_topics_map)

        incoming = [ev for ev in serialized_events if ev["current_topic_id"] == topic_id]
        outgoing = [ev for ev in serialized_events if ev["previous_topic_id"] == topic_id]

        all_topics_list = provider.get_topics()
        all_windows = provider.get_activity_windows()
        windows_by_topic: dict[str, list[TopicActivityWindow]] = {}
        for w in all_windows:
            windows_by_topic.setdefault(w.topic_id, []).append(w)
        related_topics = _compute_related_topics(
            topic,
            all_topics_list,
            trends_map,
            windows_by_topic,
            events,
            limit=5,
        )

        return {
            "topic_id": topic.topic_id,
            "topic_name": topic.topic_name or topic.topic_id,
            "description": topic.description,
            "main_subject": topic.main_subject,
            "subtopics": list(topic.subtopics),
            "keywords": list(topic.keywords),
            "embedding_dim": len(topic.representative_embedding),
            "first_seen": topic.first_seen.isoformat(),
            "last_seen": topic.last_seen.isoformat(),
            "current_status": trend_dict["status"],
            "post_count": int(topic.post_count or len(posts)),
            "total_assigned_posts": len(all_topic_posts),
            "micro_cluster_ids": list(topic.micro_cluster_ids),
            "platform_distribution": {
                k.lower(): int(v) for k, v in (topic.platform_distribution or {}).items()
            },
            "is_newly_discovered": trend_dict["is_newly_discovered"],
            "is_reactivated": trend_dict["is_reactivated"],
            "lifecycle_badge": badge_code,
            "lifecycle_label": badge_label,
            "trend": trend_dict,
            "trend_explanation": trend_explanation,
            "representative_posts": rep_posts,
            "activity_history": [_serialize_activity_window(w, platform=platform) for w in windows],
            "related_topics": related_topics,
            "evolution_lineage": {
                "incoming": incoming,
                "outgoing": outgoing,
                "all_events": serialized_events,
            },
            "metadata": topic.metadata,
        }

    @fastapi_app.get("/api/topics/{topic_id}/posts")
    def get_topic_posts(
        topic_id: str,
        q: Optional[str] = Query(default=None, description="Search post text, subreddit, or source_id"),
        platform: Optional[str] = Query(default=None, description="Optional platform filter"),
        start_date: Optional[str] = Query(default=None, description="Optional post start date"),
        end_date: Optional[str] = Query(default=None, description="Optional post end date"),
        sort_by: str = Query(default="timestamp", description="Sort field: timestamp or engagement"),
        order: str = Query(default="desc", description="Sort order: desc or asc"),
        page: int = Query(default=1, ge=1, description="1-based page number"),
        page_size: int = Query(default=20, ge=1, le=100, description="Items per page (1-100)"),
    ) -> dict[str, Any]:
        topic = provider.get_topic(topic_id)
        if topic is None:
            raise HTTPException(status_code=404, detail=f"Topic '{topic_id}' not found")

        sort_norm = sort_by.strip().lower()
        if sort_norm not in {"timestamp", "engagement"}:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid sort_by '{sort_by}'. Expected 'timestamp' or 'engagement'.",
            )
        order_norm = order.strip().lower()
        if order_norm not in {"asc", "desc"}:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid order '{order}'. Expected 'asc' or 'desc'.",
            )

        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)

        all_topic_posts = provider.get_posts(topic_id=topic_id)
        available_platforms_set = {
            str(p.get("platform") or "reddit").lower() for p in all_topic_posts
        }
        if not available_platforms_set and topic.platform_distribution:
            available_platforms_set = {k.lower() for k in topic.platform_distribution.keys()}

        filtered_raw = provider.get_posts(
            topic_id=topic_id,
            platform=platform,
            start_date=start_dt,
            end_date=end_dt,
        )

        rep_ids: set[str] = set()
        if isinstance(topic.metadata, dict):
            raw_ids = topic.metadata.get("representative_post_ids")
            if isinstance(raw_ids, list):
                rep_ids = {str(pid) for pid in raw_ids}

        needle = q.strip().lower() if q else ""
        serialized: list[dict[str, Any]] = []
        for p in filtered_raw:
            meta = p.get("metadata") if isinstance(p.get("metadata"), dict) else {}
            subreddit = meta.get("subreddit")
            raw_text = str(p.get("raw_text", ""))
            clean_text = str(p.get("clean_text", ""))
            source_id = str(p.get("source_id", ""))
            post_id = str(p.get("post_id", ""))

            if needle:
                haystack = " ".join(
                    [raw_text, clean_text, str(subreddit or ""), source_id]
                ).lower()
                if needle not in haystack:
                    continue

            serialized.append(
                {
                    "post_id": post_id,
                    "source_id": source_id,
                    "platform": str(p.get("platform") or "reddit").lower(),
                    "subreddit": subreddit if subreddit else None,
                    "timestamp": p.get("timestamp"),
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "post_url": _extract_post_url(meta),
                    "engagement": _extract_engagement(meta),
                    "is_representative": (post_id in rep_ids or source_id in rep_ids),
                    "metadata": meta,
                }
            )

        reverse = order_norm != "asc"
        if sort_norm == "engagement":
            if reverse:
                serialized.sort(
                    key=lambda item: (
                        item["engagement"] is not None,
                        float(item["engagement"]) if item["engagement"] is not None else 0.0,
                        item["timestamp"] or "",
                    ),
                    reverse=True,
                )
            else:
                serialized.sort(
                    key=lambda item: (
                        item["engagement"] is None,
                        float(item["engagement"]) if item["engagement"] is not None else 0.0,
                        item["timestamp"] or "",
                    ),
                )
        else:
            if reverse:
                serialized.sort(
                    key=lambda item: (
                        item["timestamp"] is not None,
                        item["timestamp"] or "",
                        item["post_id"],
                    ),
                    reverse=True,
                )
            else:
                serialized.sort(
                    key=lambda item: (
                        item["timestamp"] is None,
                        item["timestamp"] or "",
                        item["post_id"],
                    ),
                )

        total = len(serialized)
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        start_idx = (page - 1) * page_size
        paged_posts = serialized[start_idx : start_idx + page_size]

        return {
            "topic_id": topic.topic_id,
            "topic_name": topic.topic_name or topic.topic_id,
            "total": total,
            "total_unfiltered": len(all_topic_posts),
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "available_platforms": sorted(available_platforms_set),
            "posts": paged_posts,
        }

    @fastapi_app.get("/api/trends")
    def get_trends(
        q: Optional[str] = Query(default=None, description="Optional keyword/topic filter"),
        platform: Optional[str] = Query(default=None, description="Optional platform filter"),
        start_date: Optional[str] = Query(default=None, description="Optional window start date"),
        end_date: Optional[str] = Query(default=None, description="Optional window end date"),
    ) -> dict[str, Any]:
        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)

        all_topics = provider.get_topics()
        trends_map = provider.get_trends()
        all_posts = provider.get_posts()
        all_windows = provider.get_activity_windows()
        available_platforms = _collect_available_platforms(all_topics, all_posts)
        dataset_min, dataset_max = _compute_dataset_timestamp_bounds(
            all_topics, all_posts, all_windows
        )

        posts_by_topic: dict[str, list[dict[str, Any]]] = {}
        for post in all_posts:
            tid = post.get("persistent_topic_id")
            if tid:
                posts_by_topic.setdefault(str(tid), []).append(post)

        windows_by_topic: dict[str, list[TopicActivityWindow]] = {}
        for w in all_windows:
            windows_by_topic.setdefault(w.topic_id, []).append(w)

        groups: dict[str, list[dict[str, Any]]] = {
            TopicStatus.EMERGING.value: [],
            TopicStatus.TRENDING.value: [],
            TopicStatus.STABLE.value: [],
            TopicStatus.DECLINING.value: [],
            TopicStatus.DORMANT.value: [],
        }
        newly_discovered_emerging: list[dict[str, Any]] = []
        reactivated_trending: list[dict[str, Any]] = []

        for topic in all_topics:
            full_windows = sorted(
                windows_by_topic.get(topic.topic_id, []), key=lambda w: w.time_window
            )
            trend = derive_trend_classification(topic, trends_map.get(topic.topic_id), full_windows)
            t_posts = posts_by_topic.get(topic.topic_id, [])

            if not _topic_matches_filters(
                topic,
                trend,
                t_posts,
                q=q,
                platform=platform,
                start_dt=start_dt,
                end_dt=end_dt,
            ):
                continue

            filtered_windows = [
                w
                for w in full_windows
                if (start_dt is None or w.time_window >= start_dt)
                and (end_dt is None or w.time_window <= end_dt)
            ]

            trend_dict = _serialize_trend(trend)
            activity_series = [
                _serialize_activity_window(w, platform=platform) for w in filtered_windows
            ]
            explanation = build_trend_explanation(topic, trend, full_windows)
            window_summary = compute_window_range_summary(activity_series)

            item = {
                **trend_dict,
                "topic_name": topic.topic_name or topic.topic_id,
                "description": topic.description,
                "main_subject": topic.main_subject,
                "keywords": list(topic.keywords),
                "post_count": int(topic.post_count or len(t_posts)),
                "first_seen": topic.first_seen.isoformat(),
                "last_seen": topic.last_seen.isoformat(),
                "platform_distribution": {
                    k.lower(): int(v) for k, v in (topic.platform_distribution or {}).items()
                },
                "activity_series": activity_series,
                "explanation": explanation,
                "window_summary": window_summary,
            }

            status_key = trend_dict["status"]
            groups.setdefault(status_key, []).append(item)

            if status_key == TopicStatus.EMERGING.value and trend_dict["is_newly_discovered"]:
                newly_discovered_emerging.append(item)
            if trend_dict["is_reactivated"]:
                reactivated_trending.append(item)

        # Sort each group by growth_rate & z_score descending so most active trends surface first
        for items in groups.values():
            items.sort(key=lambda x: (x["growth_rate"], x["z_score"], x["post_count"]), reverse=True)
        newly_discovered_emerging.sort(key=lambda x: (x["growth_rate"], x["post_count"]), reverse=True)
        reactivated_trending.sort(key=lambda x: (x["growth_rate"], x["z_score"]), reverse=True)

        counts = {k: len(v) for k, v in groups.items()}
        counts["newly_discovered_emerging"] = len(newly_discovered_emerging)
        counts["reactivated_trending"] = len(reactivated_trending)
        total_topics = sum(len(v) for v in groups.values())

        return {
            "total_topics": total_topics,
            "counts": counts,
            "groups": groups,
            "newly_discovered_emerging": newly_discovered_emerging,
            "reactivated_trending": reactivated_trending,
            "dataset_min_timestamp": dataset_min.isoformat() if dataset_min else None,
            "dataset_max_timestamp": dataset_max.isoformat() if dataset_max else None,
            "available_platforms": available_platforms,
            "filters": {
                "q": q,
                "platform": platform,
                "start_date": start_date,
                "end_date": end_date,
            },
        }

    @fastapi_app.get("/api/trends/{topic_id}")
    def get_trend_detail(
        topic_id: str,
        platform: Optional[str] = Query(default=None, description="Optional platform filter"),
        start_date: Optional[str] = Query(default=None, description="Optional window start date"),
        end_date: Optional[str] = Query(default=None, description="Optional window end date"),
    ) -> dict[str, Any]:
        topic = provider.get_topic(topic_id)
        if topic is None:
            raise HTTPException(status_code=404, detail=f"Topic '{topic_id}' not found")

        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)

        all_topics = provider.get_topics()
        all_topics_map = {t.topic_id: (t.topic_name or t.topic_id) for t in all_topics}
        all_posts = provider.get_posts()
        all_windows = provider.get_activity_windows()
        trends_map = provider.get_trends()

        available_platforms = _collect_available_platforms(all_topics, all_posts)
        dataset_min, dataset_max = _compute_dataset_timestamp_bounds(
            all_topics, all_posts, all_windows
        )

        windows_by_topic: dict[str, list[TopicActivityWindow]] = {}
        for w in all_windows:
            windows_by_topic.setdefault(w.topic_id, []).append(w)

        full_windows = sorted(
            windows_by_topic.get(topic_id, []), key=lambda w: w.time_window
        )
        filtered_windows = [
            w
            for w in full_windows
            if (start_dt is None or w.time_window >= start_dt)
            and (end_dt is None or w.time_window <= end_dt)
        ]

        trend = derive_trend_classification(topic, trends_map.get(topic_id), full_windows)
        trend_dict = _serialize_trend(trend)
        activity_series = [
            _serialize_activity_window(w, platform=platform) for w in filtered_windows
        ]
        explanation = build_trend_explanation(topic, trend, full_windows)
        window_summary = compute_window_range_summary(activity_series)

        events = provider.get_evolution_events(topic_id=topic_id)
        serialized_events = _serialize_evolution_events(events, all_topics_map)
        incoming = [ev for ev in serialized_events if ev["current_topic_id"] == topic_id]
        outgoing = [ev for ev in serialized_events if ev["previous_topic_id"] == topic_id]

        related_topics = _compute_related_topics(
            topic,
            all_topics,
            trends_map,
            windows_by_topic,
            events,
            limit=5,
        )
        topic_posts = [
            p for p in all_posts if p.get("persistent_topic_id") == topic_id
        ]

        return {
            **trend_dict,
            "topic_name": topic.topic_name or topic.topic_id,
            "description": topic.description,
            "main_subject": topic.main_subject,
            "subtopics": list(topic.subtopics),
            "keywords": list(topic.keywords),
            "post_count": int(topic.post_count or len(topic_posts)),
            "first_seen": topic.first_seen.isoformat(),
            "last_seen": topic.last_seen.isoformat(),
            "platform_distribution": {
                k.lower(): int(v) for k, v in (topic.platform_distribution or {}).items()
            },
            "activity_series": activity_series,
            "explanation": explanation,
            "window_summary": window_summary,
            "related_topics": related_topics,
            "evolution_lineage": {
                "incoming": incoming,
                "outgoing": outgoing,
                "all_events": serialized_events,
            },
            "dataset_min_timestamp": dataset_min.isoformat() if dataset_min else None,
            "dataset_max_timestamp": dataset_max.isoformat() if dataset_max else None,
            "available_platforms": available_platforms,
        }

    @fastapi_app.get("/api/evolution")
    def get_evolution(
        topic_id: Optional[str] = Query(default=None, description="Optional topic ID to focus lineage"),
        relationship_type: Optional[str] = Query(
            default=None,
            description="Filter edges by relationship: continuation, split, merge",
        ),
        start_date: Optional[str] = Query(default=None, description="Optional event start date"),
        end_date: Optional[str] = Query(default=None, description="Optional event end date"),
    ) -> dict[str, Any]:
        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)

        topics = provider.get_topics()
        trends_map = provider.get_trends()
        windows_all = provider.get_activity_windows()
        windows_by_topic: dict[str, list[TopicActivityWindow]] = {}
        for w in windows_all:
            windows_by_topic.setdefault(w.topic_id, []).append(w)

        topics_by_id = {t.topic_id: t for t in topics}
        events = provider.get_evolution_events(topic_id=topic_id)

        rel_filter = relationship_type.strip().lower() if relationship_type else None
        filtered_events = []
        for ev in events:
            rel_val = (
                ev.relationship_type.value
                if isinstance(ev.relationship_type, EvolutionRelationship)
                else str(ev.relationship_type).lower()
            )
            if rel_filter and rel_val != rel_filter:
                continue
            if start_dt is not None and ev.timestamp < start_dt:
                continue
            if end_dt is not None and ev.timestamp > end_dt:
                continue
            filtered_events.append((ev, rel_val))

        referenced_ids: set[str] = set()
        for ev, _ in filtered_events:
            referenced_ids.add(ev.previous_topic_id)
            referenced_ids.add(ev.current_topic_id)
        if topic_id:
            referenced_ids.add(topic_id)

        # Include all topics when unfiltered, or referenced subgraph when filtered by topic_id
        node_topic_ids = (
            referenced_ids if topic_id else (set(topics_by_id.keys()) | referenced_ids)
        )

        nodes: list[dict[str, Any]] = []
        for tid in sorted(node_topic_ids):
            topic = topics_by_id.get(tid)
            if topic is not None:
                trend = derive_trend_classification(
                    topic, trends_map.get(tid), windows_by_topic.get(tid, [])
                )
                badge_code, badge_label = _compute_lifecycle_badge(trend)
                status_val = (
                    trend.status.value if isinstance(trend.status, TopicStatus) else str(trend.status)
                )
                nodes.append(
                    {
                        "topic_id": tid,
                        "topic_name": topic.topic_name or tid,
                        "current_status": status_val,
                        "is_newly_discovered": bool(trend.is_newly_discovered),
                        "is_reactivated": bool(trend.is_reactivated),
                        "lifecycle_badge": badge_code,
                        "lifecycle_label": badge_label,
                        "post_count": int(topic.post_count),
                        "first_seen": topic.first_seen.isoformat(),
                        "last_seen": topic.last_seen.isoformat(),
                        "keywords": list(topic.keywords),
                        "platform_distribution": {
                            k.lower(): int(v) for k, v in (topic.platform_distribution or {}).items()
                        },
                    }
                )
            else:
                nodes.append(
                    {
                        "topic_id": tid,
                        "topic_name": tid,
                        "current_status": TopicStatus.DORMANT.value,
                        "is_newly_discovered": False,
                        "is_reactivated": False,
                        "lifecycle_badge": "dormant",
                        "lifecycle_label": "Dormant",
                        "post_count": 0,
                        "first_seen": None,
                        "last_seen": None,
                        "keywords": [],
                        "platform_distribution": {},
                    }
                )

        name_lookup = {n["topic_id"]: n["topic_name"] for n in nodes}
        edges: list[dict[str, Any]] = []
        rel_counts = {"continuation": 0, "split": 0, "merge": 0}
        for ev, rel_val in filtered_events:
            if rel_val in rel_counts:
                rel_counts[rel_val] += 1
            edges.append(
                {
                    "event_id": ev.event_id,
                    "previous_topic_id": ev.previous_topic_id,
                    "previous_topic_name": name_lookup.get(ev.previous_topic_id, ev.previous_topic_id),
                    "current_topic_id": ev.current_topic_id,
                    "current_topic_name": name_lookup.get(ev.current_topic_id, ev.current_topic_id),
                    "relationship_type": rel_val,
                    "similarity_score": round(float(ev.similarity_score), 4),
                    "cosine_similarity": (
                        round(float(ev.cosine_similarity), 4)
                        if ev.cosine_similarity is not None
                        else None
                    ),
                    "keyword_overlap": (
                        round(float(ev.keyword_overlap), 4)
                        if ev.keyword_overlap is not None
                        else None
                    ),
                    "composition_overlap": (
                        round(float(ev.composition_overlap), 4)
                        if ev.composition_overlap is not None
                        else None
                    ),
                    "timestamp": ev.timestamp.isoformat(),
                    "metadata": ev.metadata,
                }
            )

        return {
            "summary": {
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "continuations": rel_counts["continuation"],
                "splits": rel_counts["split"],
                "merges": rel_counts["merge"],
            },
            "nodes": nodes,
            "edges": edges,
        }

    @fastapi_app.get("/api/metrics/overview")
    def get_metrics_overview() -> dict[str, Any]:
        info = provider.source_info()
        topics = provider.get_topics()
        posts = provider.get_posts()
        windows = provider.get_activity_windows()
        events = provider.get_evolution_events()
        trends_map = provider.get_trends()
        eval_report = provider.get_evaluation_report()

        windows_by_topic: dict[str, list[TopicActivityWindow]] = {}
        for w in windows:
            windows_by_topic.setdefault(w.topic_id, []).append(w)

        status_counts: dict[str, int] = {s.value: 0 for s in TopicStatus}
        newly_discovered_count = 0
        reactivated_count = 0
        change_point_topics = 0
        platform_distribution: dict[str, int] = {}

        timestamps: list[str] = []
        for topic in topics:
            trend = derive_trend_classification(
                topic, trends_map.get(topic.topic_id), windows_by_topic.get(topic.topic_id, [])
            )
            st = trend.status.value if isinstance(trend.status, TopicStatus) else str(trend.status)
            status_counts[st] = status_counts.get(st, 0) + 1
            if st == TopicStatus.EMERGING.value and trend.is_newly_discovered:
                newly_discovered_count += 1
            if trend.is_reactivated:
                reactivated_count += 1
            if trend.change_point_detected:
                change_point_topics += 1
            timestamps.append(topic.first_seen.isoformat())
            timestamps.append(topic.last_seen.isoformat())

        if posts:
            for p in posts:
                plat = str(p.get("platform") or "reddit").lower()
                platform_distribution[plat] = platform_distribution.get(plat, 0) + 1
                if p.get("timestamp"):
                    timestamps.append(str(p["timestamp"]))
        else:
            for topic in topics:
                for plat, cnt in (topic.platform_distribution or {}).items():
                    key = plat.lower()
                    platform_distribution[key] = platform_distribution.get(key, 0) + int(cnt)

        timestamps_sorted = sorted(t for t in timestamps if t)
        date_range = {
            "min_timestamp": timestamps_sorted[0] if timestamps_sorted else None,
            "max_timestamp": timestamps_sorted[-1] if timestamps_sorted else None,
        }

        return {
            "summary": {
                "data_source": info.get("source", "unknown"),
                "database_connected": bool(info.get("database_connected", False)),
                "total_topics": len(topics),
                "total_posts": len(posts) if posts else sum(t.post_count for t in topics),
                "total_activity_windows": len(windows),
                "total_evolution_events": len(events),
                "status_counts": status_counts,
                "newly_discovered_count": newly_discovered_count,
                "reactivated_count": reactivated_count,
                "change_point_topics": change_point_topics,
                "platform_distribution": platform_distribution,
                "date_range": date_range,
            },
            "evaluation_available": eval_report is not None,
            "evaluation": eval_report,
        }

    @fastapi_app.get("/api/activity/overall")
    def get_overall_activity(
        start_date: Optional[str] = Query(default=None, description="Start ISO date/datetime"),
        end_date: Optional[str] = Query(default=None, description="End ISO date/datetime"),
        platform: Optional[str] = Query(default=None, description="Filter by platform"),
        granularity: str = Query(default="auto", description="Bucket granularity: auto, hour, day"),
    ) -> dict[str, Any]:
        start_dt = _parse_date_param(start_date, end_of_day=False)
        end_dt = _parse_date_param(end_date, end_of_day=True)
        gran_norm = granularity.strip().lower()
        if gran_norm not in {"auto", "hour", "day"}:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid granularity '{granularity}'. Expected auto, hour, or day.",
            )

        all_posts = provider.get_posts()
        all_dts = [
            dt for dt in (_parse_dt(p.get("timestamp")) for p in all_posts) if dt is not None
        ]
        if not all_dts:
            all_windows = provider.get_activity_windows()
            all_dts = [w.time_window for w in all_windows]

        dataset_min = min(all_dts) if all_dts else None
        dataset_max = max(all_dts) if all_dts else None

        filtered_posts = provider.get_posts(
            platform=platform,
            start_date=start_dt,
            end_date=end_dt,
        )
        post_items: list[tuple[datetime, dict[str, Any]]] = []
        for p in filtered_posts:
            dt = _parse_dt(p.get("timestamp"))
            if dt is not None:
                post_items.append((dt, p))

        # Determine effective span for auto granularity
        eff_min = start_dt or (min(dt for dt, _ in post_items) if post_items else dataset_min)
        eff_max = end_dt or (max(dt for dt, _ in post_items) if post_items else dataset_max)
        if gran_norm == "auto":
            if eff_min and eff_max and (eff_max - eff_min).total_seconds() <= 72 * 3600:
                resolved_gran = "hour"
            else:
                resolved_gran = "day"
        else:
            resolved_gran = gran_norm

        def _floor_dt(dt: datetime) -> datetime:
            if resolved_gran == "hour":
                return dt.replace(minute=0, second=0, microsecond=0)
            return dt.replace(hour=0, minute=0, second=0, microsecond=0)

        buckets_map: dict[datetime, dict[str, Any]] = {}
        if post_items:
            for dt, p in post_items:
                b_dt = _floor_dt(dt)
                entry = buckets_map.setdefault(
                    b_dt,
                    {
                        "bucket": b_dt.isoformat(),
                        "post_count": 0,
                        "assigned_count": 0,
                        "unassigned_count": 0,
                        "_topics": set(),
                        "platform_distribution": {},
                    },
                )
                entry["post_count"] += 1
                tid = p.get("persistent_topic_id")
                if tid:
                    entry["assigned_count"] += 1
                    entry["_topics"].add(str(tid))
                else:
                    entry["unassigned_count"] += 1
                plat = str(p.get("platform") or "reddit").lower()
                entry["platform_distribution"][plat] = entry["platform_distribution"].get(plat, 0) + 1
            total_posts = len(post_items)
        else:
            # Fallback to activity windows if no post records are present
            windows = provider.get_activity_windows(start_date=start_dt, end_date=end_dt)
            plat_norm = platform.strip().lower() if platform else None
            total_posts = 0
            for w in windows:
                cnt = (
                    int((w.platform_distribution or {}).get(plat_norm, 0))
                    if plat_norm
                    else int(w.post_count)
                )
                if cnt <= 0:
                    continue
                b_dt = _floor_dt(w.time_window)
                entry = buckets_map.setdefault(
                    b_dt,
                    {
                        "bucket": b_dt.isoformat(),
                        "post_count": 0,
                        "assigned_count": 0,
                        "unassigned_count": 0,
                        "_topics": set(),
                        "platform_distribution": {},
                    },
                )
                entry["post_count"] += cnt
                entry["assigned_count"] += cnt
                entry["_topics"].add(w.topic_id)
                for pl, pcnt in (w.platform_distribution or {}).items():
                    if plat_norm and pl.lower() != plat_norm:
                        continue
                    entry["platform_distribution"][pl.lower()] = (
                        entry["platform_distribution"].get(pl.lower(), 0) + int(pcnt)
                    )
                total_posts += cnt

        # Fill zero gaps when daily span is moderate (<= 90 days) or hourly (<= 72 hours)
        if buckets_map and eff_min and eff_max:
            step = timedelta(hours=1) if resolved_gran == "hour" else timedelta(days=1)
            cur = _floor_dt(eff_min)
            end_b = _floor_dt(eff_max)
            max_steps = 180
            steps = 0
            while cur <= end_b and steps < max_steps:
                buckets_map.setdefault(
                    cur,
                    {
                        "bucket": cur.isoformat(),
                        "post_count": 0,
                        "assigned_count": 0,
                        "unassigned_count": 0,
                        "_topics": set(),
                        "platform_distribution": {},
                    },
                )
                cur = cur + step
                steps += 1

        serialized_buckets: list[dict[str, Any]] = []
        for b_dt in sorted(buckets_map.keys()):
            raw = buckets_map[b_dt]
            serialized_buckets.append(
                {
                    "bucket": raw["bucket"],
                    "post_count": raw["post_count"],
                    "assigned_count": raw["assigned_count"],
                    "unassigned_count": raw["unassigned_count"],
                    "active_topics": len(raw["_topics"]),
                    "platform_distribution": raw["platform_distribution"],
                }
            )

        return {
            "granularity": resolved_gran,
            "total_posts": total_posts,
            "dataset_min_timestamp": dataset_min.isoformat() if dataset_min else None,
            "dataset_max_timestamp": dataset_max.isoformat() if dataset_max else None,
            "filtered_start": eff_min.isoformat() if eff_min else None,
            "filtered_end": eff_max.isoformat() if eff_max else None,
            "buckets": serialized_buckets,
        }

    @fastapi_app.get("/api/technical/pipeline")
    def get_technical_pipeline() -> dict[str, Any]:
        info = provider.source_info()
        meta = provider.get_pipeline_metadata()
        topics = provider.get_topics()
        posts = provider.get_posts()
        windows = provider.get_activity_windows()
        events = provider.get_evolution_events()
        trends_map = provider.get_trends()
        mc_data = provider.get_micro_clusters()
        emb_summary = meta.get("embed_summary") if isinstance(meta.get("embed_summary"), dict) else {}
        ds_stats = meta.get("denstream_stats") if isinstance(meta.get("denstream_stats"), dict) else {}
        cal_report = (
            meta.get("calibration_report") if isinstance(meta.get("calibration_report"), dict) else {}
        )
        kw_art = provider.get_topic_keywords_artifact()

        assigned_count = sum(1 for p in posts if p.get("persistent_topic_id"))
        platforms = sorted({str(p.get("platform") or "reddit").lower() for p in posts})
        imputed_count = sum(1 for p in posts if p.get("timestamp_imputed"))
        label_providers = sorted(
            {
                str((t.metadata or {}).get("label_provider", "unknown"))
                for t in topics
                if isinstance(t.metadata, dict)
            }
        )
        rel_counts = {"continuation": 0, "split": 0, "merge": 0}
        for ev in events:
            rk = (
                ev.relationship_type.value
                if isinstance(ev.relationship_type, EvolutionRelationship)
                else str(ev.relationship_type).lower()
            )
            if rk in rel_counts:
                rel_counts[rk] += 1

        status_counts: dict[str, int] = {s.value: 0 for s in TopicStatus}
        cp_count = 0
        for t in topics:
            tr = derive_trend_classification(
                t, trends_map.get(t.topic_id), [w for w in windows if w.topic_id == t.topic_id]
            )
            st = tr.status.value if isinstance(tr.status, TopicStatus) else str(tr.status)
            status_counts[st] = status_counts.get(st, 0) + 1
            if tr.change_point_detected:
                cp_count += 1

        emb_data = provider.get_embeddings_data()
        emb_count = len(emb_data["post_ids"]) if emb_data else emb_summary.get("num_posts", 0)
        p_mc_count = (
            len(mc_data.get("p_micro_clusters") or [])
            if mc_data.get("available")
            else ds_stats.get("num_p_micro_clusters", 0)
        )
        o_mc_count = (
            len(mc_data.get("o_micro_clusters") or [])
            if mc_data.get("available")
            else ds_stats.get("num_o_micro_clusters", 0)
        )

        stages = [
            {
                "id": "data_collection",
                "order": 1,
                "name": "Data Collection",
                "short_name": "Collection",
                "purpose": "Ingest social media discussion records with source IDs, timestamps, platform tags, and community metadata.",
                "input_description": f"Configured source dataset ({cfg.project.data_path})",
                "output_description": "Normalized PostRecord stream sorted for preprocessing",
                "status": "completed" if posts else "unavailable",
                "metrics": {
                    "total_posts_loaded": len(posts),
                    "platforms": platforms,
                    "data_source": info.get("source", "unknown"),
                },
                "parameters": {
                    "data_path": cfg.project.data_path,
                    "default_platform": cfg.preprocessing.default_platform,
                },
                "execution_info": {
                    "started_at": meta.get("started_at"),
                    "database_backend": meta.get("database_backend") or info.get("source"),
                },
            },
            {
                "id": "preprocessing",
                "order": 2,
                "name": "Preprocessing",
                "short_name": "Preprocess",
                "purpose": "Clean raw text, strip URLs, normalize whitespace, deduplicate posts, and enforce UTC timestamps.",
                "input_description": "Raw PostRecord items",
                "output_description": "Chronologically sorted PreprocessedPost stream",
                "status": "completed" if posts else "unavailable",
                "metrics": {
                    "preprocessed_posts": len(posts),
                    "timestamps_imputed": imputed_count,
                },
                "parameters": {
                    "missing_timestamp_policy": cfg.preprocessing.missing_timestamp_policy,
                    "deduplicate_exact": cfg.preprocessing.deduplicate_exact,
                    "deduplicate_normalized": cfg.preprocessing.deduplicate_normalized,
                    "strip_urls": cfg.preprocessing.strip_urls,
                    "preserve_hashtags": cfg.preprocessing.preserve_hashtags,
                },
                "execution_info": {
                    "min_text_length": cfg.preprocessing.min_text_length,
                    "max_text_length": cfg.preprocessing.max_text_length,
                },
            },
            {
                "id": "sentence_embeddings",
                "order": 3,
                "name": "Sentence Embeddings",
                "short_name": "Embeddings",
                "purpose": "Encode each cleaned post into a normalized 384-dimensional semantic vector using SBERT.",
                "input_description": "PreprocessedPost clean_text sequences",
                "output_description": f"{cfg.embeddings.dimension}-dim L2-normalized embedding matrix",
                "status": "completed" if (emb_data is not None or emb_summary) else "unavailable",
                "metrics": {
                    "embedded_posts": emb_count,
                    "embedding_dim": emb_summary.get("embedding_dim", cfg.embeddings.dimension),
                    "normalized": emb_summary.get("normalized", cfg.embeddings.normalize_embeddings),
                    "l2_norm_mean": emb_summary.get("l2_norm_mean"),
                },
                "parameters": {
                    "model_name": cfg.embeddings.model_name,
                    "dimension": cfg.embeddings.dimension,
                    "normalize_embeddings": cfg.embeddings.normalize_embeddings,
                    "batch_size": cfg.embeddings.batch_size,
                },
                "execution_info": {
                    "device": emb_summary.get("device", cfg.embeddings.device),
                    "gpu_name": emb_summary.get("gpu_name"),
                    "elapsed_seconds": emb_summary.get("elapsed_seconds"),
                    "cache_path": cfg.embeddings.cache_path,
                },
            },
            {
                "id": "denstream",
                "order": 4,
                "name": "DenStream",
                "short_name": "DenStream",
                "purpose": "Maintain damped potential & outlier micro-clusters in streaming order and run periodic DBSCAN macro-clustering.",
                "input_description": "Chronological EmbeddedPost stream",
                "output_description": "Potential/outlier micro-clusters and periodic MacroCluster passes",
                "status": "completed" if (mc_data.get("available") or ds_stats) else "unavailable",
                "metrics": {
                    "potential_micro_clusters": p_mc_count,
                    "outlier_micro_clusters": o_mc_count,
                    "macro_passes": ds_stats.get("macro_passes"),
                    "total_processed": ds_stats.get("total_processed", len(posts)),
                    "assigned_posts": assigned_count,
                    "unassigned_noise_posts": max(0, len(posts) - assigned_count),
                },
                "parameters": (
                    mc_data.get("config")
                    if isinstance(mc_data.get("config"), dict)
                    else {
                        "epsilon": cfg.denstream.epsilon,
                        "beta": cfg.denstream.beta,
                        "mu": cfg.denstream.mu,
                        "decay_lambda": cfg.denstream.lambda_decay,
                        "macro_epsilon_factor": cfg.denstream.macro_eps_multiplier,
                        "macro_min_weight": cfg.denstream.macro_min_weight,
                    }
                ),
                "execution_info": {
                    "checkpoint_available": bool(meta.get("checkpoint_available")),
                    "checkpoint_saved_at": meta.get("checkpoint_saved_at"),
                    "calibration_available": bool(cal_report),
                },
            },
            {
                "id": "topic_identification",
                "order": 5,
                "name": "Topic Identification",
                "short_name": "Labeling",
                "purpose": "Extract MMR-diversified KeyBERT keywords and synthesize human-readable topic titles and descriptions.",
                "input_description": "Persistent topic post clusters and centroids",
                "output_description": "Topic names, descriptions, subjects, subtopics, and ranked keywords",
                "status": "completed" if topics else "unavailable",
                "metrics": {
                    "labeled_topics": len(topics),
                    "keybert_artifact_topics": len((kw_art or {}).get("topics") or []),
                    "label_providers": label_providers,
                },
                "parameters": {
                    "keybert_ngram_range": [cfg.labeling.keybert.ngram_min, cfg.labeling.keybert.ngram_max],
                    "keybert_top_n": cfg.labeling.keybert.top_n,
                    "keybert_use_mmr": cfg.labeling.keybert.use_mmr,
                    "keybert_diversity": cfg.labeling.keybert.diversity,
                    "llm_provider": cfg.labeling.llm.provider,
                    "llm_model": cfg.labeling.llm.model,
                },
                "execution_info": {
                    "keywords_artifact_loaded": kw_art is not None,
                    "keywords_elapsed_seconds": (kw_art or {}).get("elapsed_seconds"),
                },
            },
            {
                "id": "topic_identity_tracking",
                "order": 6,
                "name": "Topic Identity Tracking",
                "short_name": "Tracking",
                "purpose": "Match macro-clusters across passes using centroid, keyword, composition, and temporal signals to preserve persistent IDs.",
                "input_description": "Ephemeral MacroClusters from each DenStream pass",
                "output_description": "PersistentTopic entities and continuation/split/merge evolution edges",
                "status": "completed" if topics else "unavailable",
                "metrics": {
                    "persistent_topics": len(topics),
                    "total_evolution_events": len(events),
                    "continuations": rel_counts["continuation"],
                    "splits": rel_counts["split"],
                    "merges": rel_counts["merge"],
                    "tracker_passes": meta.get("tracker_pass_count"),
                },
                "parameters": (
                    meta.get("tracker_config")
                    if isinstance(meta.get("tracker_config"), dict)
                    else {
                        "continuation_threshold": cfg.tracking.continuation_threshold,
                        "split_merge_threshold": cfg.tracking.split_merge_threshold,
                        "dormant_reactivation_threshold": cfg.tracking.dormant_reactivation_threshold,
                        "centroid_weight": cfg.tracking.centroid_weight,
                        "keyword_weight": cfg.tracking.keyword_weight,
                        "composition_weight": cfg.tracking.composition_weight,
                        "temporal_weight": cfg.tracking.temporal_weight,
                    }
                ),
                "execution_info": {
                    "max_temporal_gap_hours": cfg.tracking.max_temporal_gap_hours,
                },
            },
            {
                "id": "temporal_analysis",
                "order": 7,
                "name": "Temporal Analysis",
                "short_name": "Temporal",
                "purpose": "Aggregate post volume into fixed time windows and compute rolling averages, growth rates, Z-scores, and CUSUM scores.",
                "input_description": "Topic-assigned post timestamps (independent of DenStream decay)",
                "output_description": "TopicActivityWindow time-series per persistent topic",
                "status": "completed" if windows else "unavailable",
                "metrics": {
                    "activity_windows": len(windows),
                    "topics_with_windows": len({w.topic_id for w in windows}),
                    "window_size_hours": cfg.trends.window_size_hours,
                },
                "parameters": {
                    "window_size_hours": cfg.trends.window_size_hours,
                    "short_rolling_windows": cfg.trends.short_rolling_windows,
                    "long_rolling_windows": cfg.trends.long_rolling_windows,
                    "growth_pseudocount": cfg.trends.growth_pseudocount,
                },
                "execution_info": {
                    "cusum_threshold": cfg.trends.cusum_threshold,
                    "cusum_drift": cfg.trends.cusum_drift,
                },
            },
            {
                "id": "trend_classification",
                "order": 8,
                "name": "Trend Classification",
                "short_name": "Classification",
                "purpose": "Classify each persistent topic into Emerging, Trending, Stable, Declining, or Dormant with explainable evidence.",
                "input_description": "Per-topic TopicActivityWindow sequences and tracker lifecycle flags",
                "output_description": "TrendClassification records with triggered rules and change-point flags",
                "status": "completed" if topics else "unavailable",
                "metrics": {
                    "classified_topics": len(topics),
                    "status_counts": status_counts,
                    "change_point_topics": cp_count,
                },
                "parameters": {
                    "emerging_growth_threshold": cfg.trends.emerging_growth_threshold,
                    "trending_growth_threshold": cfg.trends.trending_growth_threshold,
                    "trending_z_score_threshold": cfg.trends.trending_z_score_threshold,
                    "declining_growth_threshold": cfg.trends.declining_growth_threshold,
                    "dormant_inactivity_windows": cfg.trends.dormant_inactivity_windows,
                },
                "execution_info": {
                    "snapshot_generated_at": meta.get("generated_at"),
                },
            },
        ]

        return {
            "generated_at": meta.get("generated_at"),
            "started_at": meta.get("started_at"),
            "database_backend": meta.get("database_backend") or info.get("source"),
            "checkpoint_available": bool(meta.get("checkpoint_available")),
            "checkpoint_saved_at": meta.get("checkpoint_saved_at"),
            "stages": stages,
        }

    @fastapi_app.get("/api/technical/clustering")
    def get_technical_clustering() -> dict[str, Any]:
        mc_data = provider.get_micro_clusters()
        topics = provider.get_topics()
        posts = provider.get_posts()
        meta = provider.get_pipeline_metadata()
        ds_stats = meta.get("denstream_stats") if isinstance(meta.get("denstream_stats"), dict) else {}
        cal_report = (
            meta.get("calibration_report") if isinstance(meta.get("calibration_report"), dict) else None
        )

        # Map micro_cluster_id -> (topic_id, topic_name) from PersistentTopic.micro_cluster_ids
        mc_to_topic: dict[str, tuple[str, str]] = {}
        for t in topics:
            for mcid in t.micro_cluster_ids or []:
                mc_to_topic[str(mcid)] = (t.topic_id, t.topic_name or t.topic_id)

        ds_cfg = mc_data.get("config") if isinstance(mc_data.get("config"), dict) else {}
        epsilon = float(ds_cfg.get("epsilon", cfg.denstream.epsilon))
        beta = float(ds_cfg.get("beta", cfg.denstream.beta))
        mu = float(ds_cfg.get("mu", cfg.denstream.mu))
        decay_lambda = float(ds_cfg.get("decay_lambda", cfg.denstream.lambda_decay))
        macro_eps_factor = float(
            ds_cfg.get("macro_epsilon_factor", cfg.denstream.macro_eps_multiplier)
        )
        macro_min_weight = float(ds_cfg.get("macro_min_weight", cfg.denstream.macro_min_weight))
        init_points = int(ds_cfg.get("init_points", cfg.denstream.init_buffer_size))
        time_unit_seconds = float(ds_cfg.get("time_unit_seconds", 3600.0))
        distance_metric = str(ds_cfg.get("distance_metric", cfg.denstream.distance_metric))

        current_time = mc_data.get("current_time")
        if current_time is None and ds_stats:
            current_time = ds_stats.get("current_time")
        last_pruning = mc_data.get("last_pruning_time")
        if last_pruning is None and ds_stats:
            last_pruning = ds_stats.get("last_pruning_time")

        def _safe_iso(stream_t: Any) -> Optional[str]:
            if stream_t is None:
                return None
            try:
                return stream_time_to_datetime(float(stream_t), time_unit_seconds).isoformat()
            except Exception:
                return None

        p_raw = mc_data.get("p_micro_clusters") or []
        o_raw = mc_data.get("o_micro_clusters") or []
        serialized_mcs: list[dict[str, Any]] = []

        for raw_mc in [*p_raw, *o_raw]:
            mc_id = str(raw_mc.get("mc_id", ""))
            mc_type = str(raw_mc.get("mc_type", "potential"))
            weight = float(raw_mc.get("weight", 0.0))
            lam = float(raw_mc.get("decay_lambda") or decay_lambda)
            t_unit = float(raw_mc.get("time_unit_seconds") or time_unit_seconds)
            last_upd = raw_mc.get("last_updated")
            created_t = raw_mc.get("creation_time")

            elapsed = 0.0
            decay_factor = 1.0
            if current_time is not None and last_upd is not None:
                elapsed = max(0.0, float(current_time) - float(last_upd))
                decay_factor = math.pow(2.0, -lam * elapsed)
            decayed_weight = weight * decay_factor

            center = raw_mc.get("center") or []
            center_arr = np.asarray(center, dtype=np.float64) if center else np.empty(0)
            center_norm = float(np.linalg.norm(center_arr)) if center_arr.size else 0.0
            center_preview = [round(float(x), 4) for x in center[:12]]

            assoc_tid = raw_mc.get("associated_topic_id")
            assoc_tname = None
            if assoc_tid:
                for t in topics:
                    if t.topic_id == assoc_tid:
                        assoc_tname = t.topic_name or t.topic_id
                        break
            elif mc_id in mc_to_topic:
                assoc_tid, assoc_tname = mc_to_topic[mc_id]

            mc_post_ids = [str(pid) for pid in (raw_mc.get("post_ids") or [])]
            point_count = int(raw_mc.get("point_count") or len(mc_post_ids))

            serialized_mcs.append(
                {
                    "mc_id": mc_id,
                    "mc_type": mc_type,
                    "weight": round(weight, 4),
                    "decayed_weight": round(decayed_weight, 4),
                    "decay_factor": round(decay_factor, 4),
                    "decay_lambda": lam,
                    "radius": round(float(raw_mc.get("radius", 0.0)), 4),
                    "point_count": point_count,
                    "post_count": len(mc_post_ids),
                    "post_ids": mc_post_ids,
                    "associated_topic_id": assoc_tid,
                    "associated_topic_name": assoc_tname,
                    "creation_time": created_t,
                    "last_updated": last_upd,
                    "creation_time_iso": _safe_iso(created_t),
                    "last_updated_iso": _safe_iso(last_upd),
                    "elapsed_hours": round(elapsed * (t_unit / 3600.0), 2),
                    "center_dim": len(center),
                    "center_norm": round(center_norm, 4),
                    "center_preview": center_preview,
                }
            )

        assigned_posts = sum(1 for p in posts if p.get("persistent_topic_id"))
        total_posts = len(posts)
        noise_points = max(0, total_posts - assigned_posts)
        avg_cluster_size = (
            round(sum(t.post_count for t in topics) / len(topics), 2) if topics else 0.0
        )

        # Count finalized macro-clusters from last pass if known, else persistent topics
        finalized_macro_count = len(
            {
                (t.metadata or {}).get("last_macro_cluster_id")
                for t in topics
                if isinstance(t.metadata, dict) and (t.metadata or {}).get("last_macro_cluster_id")
            }
        ) or len(topics)

        parameters = [
            {
                "key": "epsilon",
                "label": "epsilon (ε)",
                "value": epsilon,
                "description": "Maximum micro-cluster radius threshold when absorbing an incoming point.",
            },
            {
                "key": "beta",
                "label": "beta (β)",
                "value": beta,
                "description": "Outlier threshold ratio; a micro-cluster becomes potential when weight >= β · μ.",
            },
            {
                "key": "mu",
                "label": "mu (μ)",
                "value": mu,
                "description": "Minimum weight threshold for core density relative to β.",
            },
            {
                "key": "lambda_decay",
                "label": "lambda (λ)",
                "value": decay_lambda,
                "description": "Exponential temporal decay rate f(Δt) = 2^(-λ·Δt) per stream time unit.",
            },
            {
                "key": "beta_mu_threshold",
                "label": "β · μ promotion threshold",
                "value": round(beta * mu, 4),
                "description": "Minimum decayed weight required to promote an o-micro-cluster to a p-micro-cluster.",
            },
            {
                "key": "macro_eps_multiplier",
                "label": "Macro epsilon multiplier",
                "value": macro_eps_factor,
                "description": "Multiplier applied to ε during offline DBSCAN macro-clustering over p-micro-clusters.",
            },
            {
                "key": "macro_min_weight",
                "label": "Macro min weight",
                "value": macro_min_weight,
                "description": "Minimum aggregated weight required to form a macro-cluster.",
            },
            {
                "key": "init_buffer_size",
                "label": "Init buffer size",
                "value": init_points,
                "description": "Number of initial points buffered to seed DenStream micro-clusters.",
            },
            {
                "key": "distance_metric",
                "label": "Distance metric",
                "value": distance_metric,
                "description": "Vector distance metric used for micro-cluster assignment and macro-clustering.",
            },
            {
                "key": "time_unit",
                "label": "Time unit",
                "value": cfg.denstream.time_unit,
                "description": "Stream clock unit used for exponential decay calculation.",
            },
        ]

        return {
            "available": bool(mc_data.get("available")),
            "source": mc_data.get("source"),
            "read_only": True,
            "parameter_source": "checkpoint" if ds_cfg else "config/default.yaml",
            "stats": {
                "potential_micro_clusters": (
                    len(p_raw) if mc_data.get("available") else ds_stats.get("num_p_micro_clusters", 0)
                ),
                "outlier_micro_clusters": (
                    len(o_raw) if mc_data.get("available") else ds_stats.get("num_o_micro_clusters", 0)
                ),
                "finalized_macro_clusters": finalized_macro_count,
                "persistent_topics": len(topics),
                "assigned_posts": assigned_posts,
                "noise_points": noise_points,
                "total_posts": total_posts,
                "average_cluster_size": avg_cluster_size,
                "macro_passes": ds_stats.get("macro_passes") or mc_data.get("macro_pass_seq"),
                "current_stream_time": current_time,
                "current_stream_time_iso": _safe_iso(current_time),
                "last_pruning_time_iso": _safe_iso(last_pruning),
                "pruning_period": ds_stats.get("pruning_period"),
                "time_unit": cfg.denstream.time_unit,
            },
            "parameters": parameters,
            "micro_clusters": serialized_mcs,
            "calibration_available": cal_report is not None,
            "calibration_summary": (
                {
                    "final_metrics": cal_report.get("final_metrics"),
                    "chronological_passes": cal_report.get("chronological_passes"),
                }
                if cal_report
                else None
            ),
        }

    @fastapi_app.get("/api/technical/embeddings")
    def get_technical_embeddings(
        method: str = Query(default="pca", description="Projection method: pca, tsne, or umap"),
    ) -> dict[str, Any]:
        req_method = method.strip().lower()
        available_methods = _detect_available_projection_methods()
        if req_method not in {"pca", "tsne", "umap"}:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported projection method '{method}'. Choose from: {', '.join(available_methods)}.",
            )
        if req_method not in available_methods:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Projection method '{req_method}' is not installed in this environment. "
                    f"Available methods: {', '.join(available_methods)}."
                ),
            )

        emb_data = provider.get_embeddings_data()
        if emb_data is None or len(emb_data.get("post_ids") or []) == 0:
            return {
                "available": False,
                "reason": "Post embeddings cache is not available in the current data source.",
                "available_methods": available_methods,
                "points": [],
                "centroids": [],
            }

        emb_matrix = np.asarray(emb_data["embeddings"], dtype=np.float32)
        if emb_matrix.ndim != 2 or emb_matrix.shape[0] < 2:
            return {
                "available": False,
                "reason": "At least 2 post embeddings are required to compute a 2D projection.",
                "available_methods": available_methods,
                "points": [],
                "centroids": [],
            }

        emb_post_ids: list[str] = emb_data["post_ids"]
        emb_timestamps: list[str] = emb_data.get("timestamps") or []
        emb_subreddits: list[str] = emb_data.get("subreddits") or []

        posts = provider.get_posts()
        topics = provider.get_topics()
        meta = provider.get_pipeline_metadata()
        embed_summary = meta.get("embed_summary") if isinstance(meta.get("embed_summary"), dict) else {}

        # Match NPZ IDs against both post_id and source_id
        posts_by_any_id: dict[str, dict[str, Any]] = {}
        for p in posts:
            if p.get("post_id"):
                posts_by_any_id[str(p["post_id"])] = p
            if p.get("source_id"):
                posts_by_any_id[str(p["source_id"])] = p
        topic_name_map = {t.topic_id: (t.topic_name or t.topic_id) for t in topics}

        # Collect valid topic centroids matching embedding dimension
        emb_dim = int(emb_matrix.shape[1])
        valid_centroids: list[tuple[PersistentTopic, np.ndarray]] = []
        for t in topics:
            if t.representative_embedding and len(t.representative_embedding) == emb_dim:
                valid_centroids.append(
                    (t, np.asarray(t.representative_embedding, dtype=np.float32))
                )

        cache_key = (
            req_method,
            emb_data.get("mtime"),
            int(emb_matrix.shape[0]),
            len(valid_centroids),
        )
        cached_proj = fastapi_app.state.projection_cache.get(cache_key)
        explained_variance_ratio: Optional[list[float]] = None

        if cached_proj is not None:
            pts_2d, cent_2d, explained_variance_ratio = cached_proj
        else:
            n_pts = int(emb_matrix.shape[0])
            if req_method == "pca":
                from sklearn.decomposition import PCA

                pca = PCA(n_components=2, random_state=42)
                pts_2d = pca.fit_transform(emb_matrix)
                cent_2d = (
                    pca.transform(np.vstack([c for _, c in valid_centroids]))
                    if valid_centroids
                    else np.empty((0, 2), dtype=np.float32)
                )
                explained_variance_ratio = [
                    round(float(x), 4) for x in pca.explained_variance_ratio_.tolist()
                ]
            elif req_method == "tsne":
                from sklearn.manifold import TSNE

                combined = (
                    np.vstack([emb_matrix, np.vstack([c for _, c in valid_centroids])])
                    if valid_centroids
                    else emb_matrix
                )
                perp = float(min(30, max(2, (combined.shape[0] - 1) // 3)))
                tsne = TSNE(
                    n_components=2,
                    random_state=42,
                    init="pca",
                    learning_rate="auto",
                    perplexity=perp,
                )
                projected = tsne.fit_transform(combined)
                pts_2d = projected[:n_pts]
                cent_2d = projected[n_pts:] if valid_centroids else np.empty((0, 2), dtype=np.float32)
            else:  # umap
                umap_mod = importlib.import_module("umap")
                combined = (
                    np.vstack([emb_matrix, np.vstack([c for _, c in valid_centroids])])
                    if valid_centroids
                    else emb_matrix
                )
                reducer = umap_mod.UMAP(n_components=2, random_state=42)
                projected = reducer.fit_transform(combined)
                pts_2d = projected[:n_pts]
                cent_2d = projected[n_pts:] if valid_centroids else np.empty((0, 2), dtype=np.float32)

            fastapi_app.state.projection_cache[cache_key] = (
                pts_2d,
                cent_2d,
                explained_variance_ratio,
            )

        points: list[dict[str, Any]] = []
        assigned_points = 0
        for idx, raw_pid in enumerate(emb_post_ids):
            matched_post = posts_by_any_id.get(raw_pid) or posts_by_any_id.get(f"reddit:{raw_pid}")
            tid = matched_post.get("persistent_topic_id") if matched_post else None
            if tid:
                assigned_points += 1
            p_meta = (
                matched_post.get("metadata")
                if matched_post and isinstance(matched_post.get("metadata"), dict)
                else {}
            )
            sub = p_meta.get("subreddit") or (
                emb_subreddits[idx] if idx < len(emb_subreddits) else ""
            )
            raw_text = matched_post.get("raw_text", "") if matched_post else ""
            points.append(
                {
                    "post_id": matched_post["post_id"] if matched_post else raw_pid,
                    "source_id": raw_pid,
                    "x": round(float(pts_2d[idx, 0]), 4),
                    "y": round(float(pts_2d[idx, 1]), 4),
                    "topic_id": tid,
                    "topic_name": topic_name_map.get(tid) if tid else None,
                    "is_outlier": tid is None,
                    "platform": matched_post.get("platform", "reddit") if matched_post else "reddit",
                    "subreddit": sub,
                    "timestamp": (
                        matched_post.get("timestamp")
                        if matched_post
                        else (emb_timestamps[idx] if idx < len(emb_timestamps) else None)
                    ),
                    "text_snippet": raw_text[:180],
                }
            )

        centroids: list[dict[str, Any]] = []
        for c_idx, (topic, _) in enumerate(valid_centroids):
            centroids.append(
                {
                    "topic_id": topic.topic_id,
                    "topic_name": topic.topic_name or topic.topic_id,
                    "x": round(float(cent_2d[c_idx, 0]), 4),
                    "y": round(float(cent_2d[c_idx, 1]), 4),
                    "post_count": int(topic.post_count),
                    "current_status": (
                        topic.current_status.value
                        if isinstance(topic.current_status, TopicStatus)
                        else str(topic.current_status)
                    ),
                }
            )

        return {
            "available": True,
            "method": req_method,
            "available_methods": available_methods,
            "model_name": embed_summary.get("model_name", cfg.embeddings.model_name),
            "embedding_dim": emb_dim,
            "total_points": len(points),
            "assigned_points": assigned_points,
            "outlier_points": len(points) - assigned_points,
            "explained_variance_ratio": explained_variance_ratio,
            "projection_note": (
                f"2D {req_method.upper()} projection of {emb_dim}-dimensional SBERT embeddings. "
                "Distances and clusters in 2D are an approximation of the original embedding space."
            ),
            "points": points,
            "centroids": centroids,
        }

    @fastapi_app.get("/api/technical/topic-identification")
    def get_technical_topic_identification(
        topic_id: Optional[str] = Query(default=None, description="Optional topic ID to filter"),
    ) -> dict[str, Any]:
        topics = provider.get_topics()
        if topic_id:
            topics = [t for t in topics if t.topic_id == topic_id]
            if not topics:
                raise HTTPException(status_code=404, detail=f"Topic '{topic_id}' not found")

        all_posts = provider.get_posts()
        posts_by_topic: dict[str, list[dict[str, Any]]] = {}
        for p in all_posts:
            tid = p.get("persistent_topic_id")
            if tid:
                posts_by_topic.setdefault(str(tid), []).append(p)

        kw_art = provider.get_topic_keywords_artifact()
        kw_by_id: dict[str, dict[str, Any]] = {}
        if isinstance(kw_art, dict) and isinstance(kw_art.get("topics"), list):
            for entry in kw_art["topics"]:
                if isinstance(entry, dict) and entry.get("topic_id"):
                    kw_by_id[str(entry["topic_id"])] = entry

        emb_data = provider.get_embeddings_data()
        emb_lookup: dict[str, np.ndarray] = {}
        if emb_data is not None and len(emb_data.get("post_ids") or []) > 0:
            mat = emb_data["embeddings"]
            for idx, raw_id in enumerate(emb_data["post_ids"]):
                emb_lookup[raw_id] = mat[idx]
                emb_lookup[f"reddit:{raw_id}"] = mat[idx]

        eval_report = provider.get_evaluation_report()
        dataset_clustering_metrics = None
        if isinstance(eval_report, dict):
            dataset_clustering_metrics = eval_report.get("comparative_clustering") or eval_report.get(
                "clustering"
            )

        items: list[dict[str, Any]] = []
        for topic in topics:
            meta = topic.metadata if isinstance(topic.metadata, dict) else {}
            t_posts = posts_by_topic.get(topic.topic_id, [])
            rep_posts = _select_representative_posts(topic, t_posts, limit=6)

            centroid_vec = topic.representative_embedding or []
            centroid_arr = np.asarray(centroid_vec, dtype=np.float64) if centroid_vec else np.empty(0)
            c_norm = float(np.linalg.norm(centroid_arr)) if centroid_arr.size else 0.0

            rep_serialized: list[dict[str, Any]] = []
            for rp in rep_posts:
                pid = str(rp.get("post_id", ""))
                sid = str(rp.get("source_id", ""))
                p_vec = emb_lookup.get(pid)
                if p_vec is None and sid:
                    p_vec = emb_lookup.get(sid)
                cos_to_c: Optional[float] = None
                if p_vec is not None and centroid_arr.size == p_vec.size and c_norm > 0.0:
                    pn = float(np.linalg.norm(p_vec))
                    if pn > 0.0:
                        cos_to_c = round(float(np.dot(p_vec, centroid_arr) / (pn * c_norm)), 4)
                p_meta = rp.get("metadata") if isinstance(rp.get("metadata"), dict) else {}
                rep_serialized.append(
                    {
                        "post_id": pid,
                        "platform": rp.get("platform", "reddit"),
                        "subreddit": p_meta.get("subreddit"),
                        "timestamp": rp.get("timestamp"),
                        "raw_text": rp.get("raw_text", ""),
                        "cosine_to_centroid": cos_to_c,
                    }
                )

            kw_entry = kw_by_id.get(topic.topic_id)
            kw_scores: Optional[list[dict[str, Any]]] = None
            if kw_entry and isinstance(kw_entry.get("keyword_scores"), list):
                kw_scores = []
                for pair in kw_entry["keyword_scores"]:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        kw_scores.append(
                            {"keyword": str(pair[0]), "score": round(float(pair[1]), 4)}
                        )

            provider_name = str(meta.get("label_provider") or "unknown")
            model_name = str(meta.get("label_model") or "")
            items.append(
                {
                    "topic_id": topic.topic_id,
                    "topic_name": topic.topic_name or topic.topic_id,
                    "description": topic.description,
                    "main_subject": topic.main_subject,
                    "subtopics": list(topic.subtopics),
                    "cluster_info": {
                        "last_macro_cluster_id": meta.get("last_macro_cluster_id"),
                        "micro_cluster_ids": list(topic.micro_cluster_ids),
                        "num_p_micro_clusters": meta.get(
                            "num_p_micro_clusters", len(topic.micro_cluster_ids)
                        ),
                        "avg_mc_radius": (
                            round(float(meta["avg_mc_radius"]), 4)
                            if meta.get("avg_mc_radius") is not None
                            else None
                        ),
                        "macro_epsilon": meta.get("macro_epsilon"),
                        "post_count": int(topic.post_count),
                        "pass_id": meta.get("pass_id"),
                    },
                    "keybert": {
                        "keywords": list(topic.keywords),
                        "keyword_scores": kw_scores,
                        "scores_available": bool(kw_scores),
                        "config": {
                            "ngram_range": (kw_art or {}).get(
                                "ngram_range",
                                [cfg.labeling.keybert.ngram_min, cfg.labeling.keybert.ngram_max],
                            ),
                            "use_mmr": (kw_art or {}).get("use_mmr", cfg.labeling.keybert.use_mmr),
                            "mmr_diversity": (kw_art or {}).get(
                                "mmr_diversity", cfg.labeling.keybert.diversity
                            ),
                        },
                    },
                    "llm_labeling": {
                        "provider": provider_name,
                        "model": model_name,
                        "trigger_reason": str(meta.get("label_trigger_reason") or "unknown"),
                        "cached": bool(meta.get("label_cached", False)),
                        "is_fallback": provider_name.lower() == "fallback",
                        "note": (
                            "Generated via deterministic grounded KeyBERT synthesizer (LLM fallback)."
                            if provider_name.lower() == "fallback"
                            else f"Generated via {provider_name} ({model_name})."
                        ),
                    },
                    "representative_posts": rep_serialized,
                    "centroid_summary": {
                        "dimension": int(centroid_arr.size),
                        "l2_norm": round(c_norm, 4) if centroid_arr.size else None,
                        "min": round(float(centroid_arr.min()), 4) if centroid_arr.size else None,
                        "max": round(float(centroid_arr.max()), 4) if centroid_arr.size else None,
                        "mean": round(float(centroid_arr.mean()), 4) if centroid_arr.size else None,
                        "std": round(float(centroid_arr.std()), 4) if centroid_arr.size else None,
                        "preview_values": [round(float(x), 4) for x in centroid_vec[:24]],
                    },
                    "validation": {
                        "per_topic_confidence_computed": False,
                        "note": (
                            "Per-topic semantic confidence or coherence scores are not computed by the "
                            "labeling stage; dataset-level clustering validation is shown below when available."
                        ),
                        "dataset_clustering_metrics": dataset_clustering_metrics,
                    },
                }
            )

        return {
            "total": len(items),
            "topics": items,
        }

    @fastapi_app.get("/api/technical/config")
    def get_technical_config() -> dict[str, Any]:
        meta = provider.get_pipeline_metadata()
        mc_data = provider.get_micro_clusters()
        active_ds = mc_data.get("config") if isinstance(mc_data.get("config"), dict) else None
        active_tr = (
            meta.get("tracker_config") if isinstance(meta.get("tracker_config"), dict) else None
        )

        sections = {
            "denstream": {
                "title": "DenStream Clustering",
                "parameters": [
                    {"key": "epsilon", "value": cfg.denstream.epsilon, "description": "Micro-cluster absorption radius threshold"},
                    {"key": "beta", "value": cfg.denstream.beta, "description": "Outlier threshold ratio (potential if weight >= β·μ)"},
                    {"key": "mu", "value": cfg.denstream.mu, "description": "Core density weight factor"},
                    {"key": "lambda_decay", "value": cfg.denstream.lambda_decay, "description": "Exponential decay rate per time unit"},
                    {"key": "time_unit", "value": cfg.denstream.time_unit, "description": "Stream clock unit"},
                    {"key": "init_buffer_size", "value": cfg.denstream.init_buffer_size, "description": "Warm-up points before initial clustering"},
                    {"key": "pruning_interval", "value": cfg.denstream.pruning_interval, "description": "Configured pruning interval (auto T_p if calibrated)"},
                    {"key": "macro_cluster_interval", "value": cfg.denstream.macro_cluster_interval, "description": "Streamed posts between offline macro passes"},
                    {"key": "macro_eps_multiplier", "value": cfg.denstream.macro_eps_multiplier, "description": "DBSCAN radius multiplier over p-MCs"},
                    {"key": "macro_min_weight", "value": cfg.denstream.macro_min_weight, "description": "Minimum weight for macro-cluster density"},
                    {"key": "distance_metric", "value": cfg.denstream.distance_metric, "description": "Distance metric on normalized vectors"},
                ],
            },
            "embeddings": {
                "title": "Sentence Embeddings",
                "parameters": [
                    {"key": "model_name", "value": cfg.embeddings.model_name, "description": "Pretrained SBERT encoder model"},
                    {"key": "dimension", "value": cfg.embeddings.dimension, "description": "Vector dimensionality"},
                    {"key": "batch_size", "value": cfg.embeddings.batch_size, "description": "Encoding batch size"},
                    {"key": "normalize_embeddings", "value": cfg.embeddings.normalize_embeddings, "description": "L2-normalize output embeddings"},
                    {"key": "device", "value": cfg.embeddings.device, "description": "Inference device selection"},
                    {"key": "cache_path", "value": cfg.embeddings.cache_path, "description": "NPZ embedding cache file path"},
                ],
            },
            "tracking": {
                "title": "Topic Identity Tracking",
                "parameters": [
                    {"key": "continuation_threshold", "value": cfg.tracking.continuation_threshold, "description": "Minimum composite score for 1-to-1 topic continuation"},
                    {"key": "split_merge_threshold", "value": cfg.tracking.split_merge_threshold, "description": "Threshold for recording split or merge lineage edges"},
                    {"key": "dormant_reactivation_threshold", "value": cfg.tracking.dormant_reactivation_threshold, "description": "Semantic score required to reactivate a dormant topic"},
                    {"key": "centroid_weight", "value": cfg.tracking.centroid_weight, "description": "Weight of cosine similarity in composite match score"},
                    {"key": "keyword_weight", "value": cfg.tracking.keyword_weight, "description": "Weight of keyword token overlap"},
                    {"key": "composition_weight", "value": cfg.tracking.composition_weight, "description": "Weight of shared post / micro-cluster composition"},
                    {"key": "temporal_weight", "value": cfg.tracking.temporal_weight, "description": "Weight of temporal recency continuity"},
                    {"key": "max_temporal_gap_hours", "value": cfg.tracking.max_temporal_gap_hours, "description": "Temporal continuity decay horizon in hours"},
                    {"key": "min_new_topic_posts", "value": cfg.tracking.min_new_topic_posts, "description": "Minimum posts to register a new persistent topic"},
                ],
            },
            "labeling": {
                "title": "Topic Identification (KeyBERT + LLM)",
                "parameters": [
                    {"key": "keybert.ngram_range", "value": f"{cfg.labeling.keybert.ngram_min}-{cfg.labeling.keybert.ngram_max}", "description": "Candidate n-gram phrase range"},
                    {"key": "keybert.top_n", "value": cfg.labeling.keybert.top_n, "description": "Top keywords extracted per topic"},
                    {"key": "keybert.use_mmr", "value": cfg.labeling.keybert.use_mmr, "description": "Maximal Marginal Relevance diversification"},
                    {"key": "keybert.diversity", "value": cfg.labeling.keybert.diversity, "description": "MMR diversity factor"},
                    {"key": "llm.provider", "value": cfg.labeling.llm.provider, "description": "Configured LLM provider (falls back to grounded synthesizer if no key)"},
                    {"key": "llm.model", "value": cfg.labeling.llm.model, "description": "Target LLM model identifier"},
                    {"key": "llm.api_key_configured", "value": bool(cfg.labeling.llm.api_key), "description": "Whether an LLM API key is set in environment"},
                    {"key": "llm.centroid_drift_threshold", "value": cfg.labeling.llm.centroid_drift_threshold, "description": "Cosine drift triggering topic relabeling"},
                ],
            },
            "trends": {
                "title": "Temporal Trend Detection",
                "parameters": [
                    {"key": "window_size_hours", "value": cfg.trends.window_size_hours, "description": "Aggregation window duration in hours"},
                    {"key": "short_rolling_windows", "value": cfg.trends.short_rolling_windows, "description": "Short rolling average window count"},
                    {"key": "long_rolling_windows", "value": cfg.trends.long_rolling_windows, "description": "Long baseline rolling average window count"},
                    {"key": "growth_pseudocount", "value": cfg.trends.growth_pseudocount, "description": "Laplace smoothing pseudocount for growth rate"},
                    {"key": "min_volume_emerging", "value": cfg.trends.min_volume_emerging, "description": "Minimum recent volume for Emerging status"},
                    {"key": "min_volume_trending", "value": cfg.trends.min_volume_trending, "description": "Minimum recent volume for Trending status"},
                    {"key": "trending_growth_threshold", "value": cfg.trends.trending_growth_threshold, "description": "Growth rate threshold for Trending"},
                    {"key": "trending_z_score_threshold", "value": cfg.trends.trending_z_score_threshold, "description": "Z-score threshold for Trending"},
                    {"key": "declining_growth_threshold", "value": cfg.trends.declining_growth_threshold, "description": "Negative growth threshold for Declining"},
                    {"key": "dormant_inactivity_windows", "value": cfg.trends.dormant_inactivity_windows, "description": "Trailing zero-post windows before Dormant"},
                    {"key": "cusum_threshold", "value": cfg.trends.cusum_threshold, "description": "CUSUM threshold h for change-point detection"},
                    {"key": "cusum_drift", "value": cfg.trends.cusum_drift, "description": "CUSUM slack/drift parameter k"},
                ],
            },
            "preprocessing": {
                "title": "Ingestion & Preprocessing",
                "parameters": [
                    {"key": "default_platform", "value": cfg.preprocessing.default_platform, "description": "Fallback platform name"},
                    {"key": "missing_timestamp_policy", "value": cfg.preprocessing.missing_timestamp_policy, "description": "Strategy for missing timestamps"},
                    {"key": "deduplicate_exact", "value": cfg.preprocessing.deduplicate_exact, "description": "Drop exact text duplicates"},
                    {"key": "deduplicate_normalized", "value": cfg.preprocessing.deduplicate_normalized, "description": "Drop normalized text duplicates"},
                    {"key": "strip_urls", "value": cfg.preprocessing.strip_urls, "description": "Remove URLs from clean_text"},
                ],
            },
            "database": {
                "title": "Persistence & API",
                "parameters": [
                    {"key": "host", "value": cfg.database.host, "description": "PostgreSQL host"},
                    {"key": "port", "value": cfg.database.port, "description": "PostgreSQL port"},
                    {"key": "name", "value": cfg.database.name, "description": "Database name"},
                    {"key": "vector_index_type", "value": cfg.database.vector_index_type, "description": "pgvector index algorithm"},
                    {"key": "password_configured", "value": bool(cfg.database.password or cfg.database.url), "description": "Whether DB credentials are set via env"},
                    {"key": "api.host", "value": cfg.api.host, "description": "FastAPI bind host"},
                    {"key": "api.port", "value": cfg.api.port, "description": "FastAPI bind port"},
                ],
            },
        }

        return {
            "read_only": True,
            "note": "Configuration reflects config/default.yaml (plus runtime checkpoint parameters if present). Backend parameters are read-only from the UI.",
            "active_checkpoint_denstream": active_ds,
            "active_checkpoint_tracking": active_tr,
            "sections": sections,
        }

    return fastapi_app


# Default ASGI application instance for `uvicorn src.api.app:app`
app = create_app()
