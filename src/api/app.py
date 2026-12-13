"""FastAPI application exposing Topic Discovery, Emerging Trends, Evolution, and Dashboard UI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.api.data_provider import (
    DataProvider,
    create_data_provider,
    derive_trend_classification,
)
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
            "metadata": p.get("metadata", {}),
        }
        for p in selected
    ]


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

    fastapi_app.state.config = cfg
    fastapi_app.state.provider = provider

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
        badge_code, badge_label = _compute_lifecycle_badge(trend)

        posts = provider.get_posts(
            topic_id=topic_id,
            platform=platform,
            start_date=start_dt,
            end_date=end_dt,
        )
        rep_posts = _select_representative_posts(topic, posts, limit=8)

        events = provider.get_evolution_events(topic_id=topic_id)
        serialized_events = [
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

        incoming = [ev for ev in serialized_events if ev["current_topic_id"] == topic_id]
        outgoing = [ev for ev in serialized_events if ev["previous_topic_id"] == topic_id]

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
            "micro_cluster_ids": list(topic.micro_cluster_ids),
            "platform_distribution": {
                k.lower(): int(v) for k, v in (topic.platform_distribution or {}).items()
            },
            "is_newly_discovered": trend_dict["is_newly_discovered"],
            "is_reactivated": trend_dict["is_reactivated"],
            "lifecycle_badge": badge_code,
            "lifecycle_label": badge_label,
            "trend": trend_dict,
            "representative_posts": rep_posts,
            "activity_history": [_serialize_activity_window(w, platform=platform) for w in windows],
            "evolution_lineage": {
                "incoming": incoming,
                "outgoing": outgoing,
                "all_events": serialized_events,
            },
            "metadata": topic.metadata,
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
            full_windows = windows_by_topic.get(topic.topic_id, [])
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
                "activity_series": [
                    _serialize_activity_window(w, platform=platform) for w in filtered_windows
                ],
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

        return {
            "counts": counts,
            "groups": groups,
            "newly_discovered_emerging": newly_discovered_emerging,
            "reactivated_trending": reactivated_trending,
            "filters": {
                "q": q,
                "platform": platform,
                "start_date": start_date,
                "end_date": end_date,
            },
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

    return fastapi_app


# Default ASGI application instance for `uvicorn src.api.app:app`
app = create_app()
