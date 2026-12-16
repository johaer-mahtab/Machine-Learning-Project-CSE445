"""Comprehensive FastAPI and Dashboard tests using FastAPI TestClient."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.data_provider import InMemoryDataProvider, JsonSnapshotDataProvider
from src.schemas import (
    EvolutionRelationship,
    PersistentTopic,
    TopicActivityWindow,
    TopicEvolutionEvent,
    TopicStatus,
    TrendClassification,
)


def _utc(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 10, day, hour, 0, 0, tzinfo=timezone.utc)


def _build_sample_provider() -> InMemoryDataProvider:
    vec = [0.0] * 384
    vec[0] = 1.0

    topics = [
        PersistentTopic(
            topic_id="topic_space_emerging",
            topic_name="Starship Orbital Refueling Breakthrough",
            description="Newly emerging discussion around orbital propellant transfer tests.",
            main_subject="Spaceflight Engineering",
            subtopics=["Propellant Transfer", "Launch Telemetry"],
            representative_embedding=vec,
            keywords=["starship", "orbital refueling", "propellant transfer", "telemetry"],
            first_seen=_utc(18),
            last_seen=_utc(21),
            current_status=TopicStatus.EMERGING,
            post_count=18,
            post_ids=["reddit:101", "youtube:102"],
            micro_cluster_ids=["mc_1"],
            platform_distribution={"reddit": 12, "youtube": 6},
            metadata={"representative_post_ids": ["reddit:101", "youtube:102"]},
        ),
        PersistentTopic(
            topic_id="topic_gaming_reactivated",
            topic_name="Retro Handheld Emulation Resurgence",
            description="Established retro gaming topic surging again after dormant period.",
            main_subject="Video Gaming Hardware",
            subtopics=["FPGA Consoles", "CRT Shaders"],
            representative_embedding=vec,
            keywords=["retro handheld", "fpga", "emulation", "crt shader"],
            first_seen=_utc(1),
            last_seen=_utc(21),
            current_status=TopicStatus.TRENDING,
            post_count=45,
            post_ids=["reddit:201", "x:202"],
            micro_cluster_ids=["mc_2", "mc_3"],
            platform_distribution={"reddit": 30, "x": 15},
            metadata={"representative_post_ids": ["reddit:201", "x:202"]},
        ),
        PersistentTopic(
            topic_id="topic_movies_declining",
            topic_name="Autumn Box Office Openers",
            description="Discussion volume tapering off after opening weekend.",
            main_subject="Cinema & Box Office",
            subtopics=["Weekend Gross", "Audience Reviews"],
            representative_embedding=vec,
            keywords=["box office", "opening weekend", "imax"],
            first_seen=_utc(2),
            last_seen=_utc(19),
            current_status=TopicStatus.DECLINING,
            post_count=26,
            post_ids=["reddit:301"],
            micro_cluster_ids=["mc_4"],
            platform_distribution={"reddit": 26},
            metadata={"representative_post_ids": ["reddit:301"]},
        ),
        PersistentTopic(
            topic_id="topic_science_stable",
            topic_name="Fusion Plasma Confinement Updates",
            description="Steady baseline scientific coverage of tokamak milestones.",
            main_subject="Physics & Energy",
            subtopics=["Tokamak", "Superconducting Magnets"],
            representative_embedding=vec,
            keywords=["fusion plasma", "tokamak", "magnetic confinement"],
            first_seen=_utc(3),
            last_seen=_utc(20),
            current_status=TopicStatus.STABLE,
            post_count=31,
            post_ids=["reddit:401"],
            micro_cluster_ids=["mc_5"],
            platform_distribution={"reddit": 21, "youtube": 10},
            metadata={"representative_post_ids": ["reddit:401"]},
        ),
        PersistentTopic(
            topic_id="topic_sports_dormant",
            topic_name="Preseason Draft Trade Rumors",
            description="Inactive preseason discussion retained for reactivation tracking.",
            main_subject="Professional Sports",
            subtopics=["Draft Picks"],
            representative_embedding=vec,
            keywords=["draft pick", "trade rumor", "salary cap"],
            first_seen=_utc(1),
            last_seen=_utc(9),
            current_status=TopicStatus.DORMANT,
            post_count=14,
            post_ids=["x:501"],
            micro_cluster_ids=["mc_6"],
            platform_distribution={"x": 14},
            metadata={"representative_post_ids": ["x:501"]},
        ),
    ]

    posts = [
        {
            "post_id": "reddit:101",
            "source_id": "101",
            "platform": "reddit",
            "raw_text": "Starship orbital refueling test telemetry looks extraordinary!",
            "clean_text": "Starship orbital refueling test telemetry looks extraordinary!",
            "timestamp": _utc(20, 14).isoformat(),
            "persistent_topic_id": "topic_space_emerging",
            "metadata": {"subreddit": "space", "engagement": 540},
        },
        {
            "post_id": "youtube:102",
            "source_id": "102",
            "platform": "youtube",
            "raw_text": "Full breakdown of orbital propellant transfer milestones.",
            "clean_text": "Full breakdown of orbital propellant transfer milestones.",
            "timestamp": _utc(21, 9).isoformat(),
            "persistent_topic_id": "topic_space_emerging",
            "metadata": {"engagement": 310},
        },
        {
            "post_id": "reddit:201",
            "source_id": "201",
            "platform": "reddit",
            "raw_text": "New FPGA retro handheld reignites emulation community discussion.",
            "clean_text": "New FPGA retro handheld reignites emulation community discussion.",
            "timestamp": _utc(21, 10).isoformat(),
            "persistent_topic_id": "topic_gaming_reactivated",
            "metadata": {"subreddit": "gaming", "engagement": 890},
        },
        {
            "post_id": "x:202",
            "source_id": "202",
            "platform": "x",
            "raw_text": "CRT shader comparison on the latest handheld release.",
            "clean_text": "CRT shader comparison on the latest handheld release.",
            "timestamp": _utc(20, 16).isoformat(),
            "persistent_topic_id": "topic_gaming_reactivated",
            "metadata": {"engagement": 120},
        },
        {
            "post_id": "reddit:301",
            "source_id": "301",
            "platform": "reddit",
            "raw_text": "Second weekend box office drops sharply for autumn releases.",
            "clean_text": "Second weekend box office drops sharply for autumn releases.",
            "timestamp": _utc(19, 11).isoformat(),
            "persistent_topic_id": "topic_movies_declining",
            "metadata": {"subreddit": "movies", "engagement": 210},
        },
        {
            "post_id": "reddit:401",
            "source_id": "401",
            "platform": "reddit",
            "raw_text": "Tokamak plasma confinement achieves stable steady-state run.",
            "clean_text": "Tokamak plasma confinement achieves stable steady-state run.",
            "timestamp": _utc(20, 8).isoformat(),
            "persistent_topic_id": "topic_science_stable",
            "metadata": {"subreddit": "science", "engagement": 405},
        },
        {
            "post_id": "x:501",
            "source_id": "501",
            "platform": "x",
            "raw_text": "Draft pick trade rumor chatter before preseason deadline.",
            "clean_text": "Draft pick trade rumor chatter before preseason deadline.",
            "timestamp": _utc(8, 15).isoformat(),
            "persistent_topic_id": "topic_sports_dormant",
            "metadata": {"engagement": 75},
        },
    ]

    trends = [
        TrendClassification(
            topic_id="topic_space_emerging",
            status=TopicStatus.EMERGING,
            previous_status=None,
            evaluated_at=_utc(21),
            post_count_window=9,
            total_post_count=18,
            rolling_average=6.0,
            baseline_average=2.0,
            growth_rate=1.25,
            z_score=2.3,
            change_point_detected=True,
            change_point_score=3.1,
            consecutive_active_windows=3,
            is_newly_discovered=True,
            is_reactivated=False,
            reason="Newly discovered topic with sustained early growth across 3 windows.",
        ),
        TrendClassification(
            topic_id="topic_gaming_reactivated",
            status=TopicStatus.TRENDING,
            previous_status=TopicStatus.DORMANT,
            evaluated_at=_utc(21),
            post_count_window=14,
            total_post_count=45,
            rolling_average=10.5,
            baseline_average=3.0,
            growth_rate=1.8,
            z_score=2.9,
            change_point_detected=True,
            change_point_score=4.2,
            consecutive_active_windows=4,
            is_newly_discovered=False,
            is_reactivated=True,
            reason="Previously dormant topic reactivated with sharp discussion surge.",
        ),
        TrendClassification(
            topic_id="topic_movies_declining",
            status=TopicStatus.DECLINING,
            previous_status=TopicStatus.STABLE,
            evaluated_at=_utc(21),
            post_count_window=2,
            total_post_count=26,
            rolling_average=3.0,
            baseline_average=6.5,
            growth_rate=-0.52,
            z_score=-1.4,
            change_point_detected=False,
            change_point_score=0.4,
            consecutive_active_windows=2,
            is_newly_discovered=False,
            is_reactivated=False,
            reason="Sustained drop below rolling baseline.",
        ),
        TrendClassification(
            topic_id="topic_science_stable",
            status=TopicStatus.STABLE,
            previous_status=TopicStatus.STABLE,
            evaluated_at=_utc(21),
            post_count_window=5,
            total_post_count=31,
            rolling_average=5.1,
            baseline_average=5.0,
            growth_rate=0.04,
            z_score=0.1,
            change_point_detected=False,
            change_point_score=0.2,
            consecutive_active_windows=6,
            is_newly_discovered=False,
            is_reactivated=False,
            reason="Consistent discussion volume near baseline.",
        ),
        TrendClassification(
            topic_id="topic_sports_dormant",
            status=TopicStatus.DORMANT,
            previous_status=TopicStatus.DECLINING,
            evaluated_at=_utc(21),
            post_count_window=0,
            total_post_count=14,
            rolling_average=0.0,
            baseline_average=2.5,
            growth_rate=-1.0,
            z_score=-1.9,
            change_point_detected=False,
            change_point_score=0.0,
            consecutive_active_windows=0,
            is_newly_discovered=False,
            is_reactivated=False,
            reason="Zero posts across last 5 consecutive windows.",
        ),
    ]

    activity_windows = [
        TopicActivityWindow(
            topic_id="topic_space_emerging",
            time_window=_utc(18),
            post_count=3,
            cumulative_post_count=3,
            arrival_rate=0.125,
            volume_delta=3.0,
            growth_rate=0.5,
            rolling_average=3.0,
            long_rolling_average=2.0,
            z_score=0.8,
            change_point_score=0.7,
            change_point_detected=False,
            trend_status=TopicStatus.EMERGING,
            platform_distribution={"reddit": 2, "youtube": 1},
        ),
        TopicActivityWindow(
            topic_id="topic_space_emerging",
            time_window=_utc(19),
            post_count=6,
            cumulative_post_count=9,
            arrival_rate=0.25,
            volume_delta=3.0,
            growth_rate=0.75,
            rolling_average=4.5,
            long_rolling_average=2.5,
            z_score=1.4,
            change_point_score=1.8,
            change_point_detected=False,
            trend_status=TopicStatus.EMERGING,
            platform_distribution={"reddit": 4, "youtube": 2},
        ),
        TopicActivityWindow(
            topic_id="topic_space_emerging",
            time_window=_utc(20),
            post_count=9,
            cumulative_post_count=18,
            arrival_rate=0.375,
            volume_delta=3.0,
            growth_rate=1.25,
            rolling_average=6.0,
            long_rolling_average=3.0,
            z_score=2.3,
            change_point_score=3.1,
            change_point_detected=True,
            trend_status=TopicStatus.EMERGING,
            platform_distribution={"reddit": 6, "youtube": 3},
        ),
        TopicActivityWindow(
            topic_id="topic_gaming_reactivated",
            time_window=_utc(19),
            post_count=4,
            cumulative_post_count=31,
            arrival_rate=0.167,
            volume_delta=4.0,
            growth_rate=0.9,
            rolling_average=4.0,
            long_rolling_average=3.0,
            z_score=1.1,
            change_point_score=1.5,
            change_point_detected=False,
            trend_status=TopicStatus.TRENDING,
            platform_distribution={"reddit": 3, "x": 1},
        ),
        TopicActivityWindow(
            topic_id="topic_gaming_reactivated",
            time_window=_utc(20),
            post_count=14,
            cumulative_post_count=45,
            arrival_rate=0.583,
            volume_delta=10.0,
            growth_rate=1.8,
            rolling_average=10.5,
            long_rolling_average=3.0,
            z_score=2.9,
            change_point_score=4.2,
            change_point_detected=True,
            trend_status=TopicStatus.TRENDING,
            platform_distribution={"reddit": 9, "x": 5},
        ),
    ]

    evolution_events = [
        TopicEvolutionEvent(
            event_id=1,
            previous_topic_id="topic_gaming_reactivated",
            current_topic_id="topic_gaming_reactivated",
            relationship_type=EvolutionRelationship.CONTINUATION,
            similarity_score=0.89,
            cosine_similarity=0.92,
            keyword_overlap=0.75,
            composition_overlap=0.81,
            timestamp=_utc(19),
        ),
        TopicEvolutionEvent(
            event_id=2,
            previous_topic_id="topic_science_stable",
            current_topic_id="topic_space_emerging",
            relationship_type=EvolutionRelationship.SPLIT,
            similarity_score=0.64,
            cosine_similarity=0.68,
            keyword_overlap=0.40,
            composition_overlap=0.55,
            timestamp=_utc(18),
        ),
        TopicEvolutionEvent(
            event_id=3,
            previous_topic_id="topic_movies_declining",
            current_topic_id="topic_gaming_reactivated",
            relationship_type=EvolutionRelationship.MERGE,
            similarity_score=0.61,
            cosine_similarity=0.63,
            keyword_overlap=0.35,
            composition_overlap=0.50,
            timestamp=_utc(20),
        ),
    ]

    eval_report = {
        "clustering": {
            "silhouette_score": 0.412,
            "nmi": 0.785,
            "ari": 0.731,
            "num_clusters": 5,
        },
        "trends": {
            "precision": 0.88,
            "recall": 0.84,
            "f1": 0.86,
        },
    }

    return InMemoryDataProvider(
        topics=topics,
        posts=posts,
        activity_windows=activity_windows,
        trends=trends,
        evolution_events=evolution_events,
        evaluation_report=eval_report,
    )


@pytest.fixture
def client() -> TestClient:
    app = create_app(data_provider=_build_sample_provider())
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["source"] == "memory"
    assert body["topic_count"] == 5
    assert body["post_count"] == 7
    assert body["evolution_event_count"] == 3


def test_list_topics_and_filters(client: TestClient) -> None:
    # Unfiltered
    resp = client.get("/api/topics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 5
    assert set(data["available_platforms"]) == {"reddit", "x", "youtube"}
    # Default sorted by post_count desc -> gaming_reactivated (45) first
    assert data["topics"][0]["topic_id"] == "topic_gaming_reactivated"
    assert data["topics"][0]["lifecycle_badge"] == "reactivated_trending"
    assert data["topics"][0]["is_reactivated"] is True

    # Search query `q` matching keyword
    q_resp = client.get("/api/topics", params={"q": "propellant"})
    assert q_resp.status_code == 200
    assert q_resp.json()["total"] == 1
    assert q_resp.json()["topics"][0]["topic_id"] == "topic_space_emerging"

    # Status filter: newly_discovered vs reactivated
    new_resp = client.get("/api/topics", params={"status": "newly_discovered"})
    assert new_resp.status_code == 200
    assert [t["topic_id"] for t in new_resp.json()["topics"]] == ["topic_space_emerging"]

    react_resp = client.get("/api/topics", params={"status": "reactivated"})
    assert react_resp.status_code == 200
    assert [t["topic_id"] for t in react_resp.json()["topics"]] == ["topic_gaming_reactivated"]

    # Platform filter
    yt_resp = client.get("/api/topics", params={"platform": "youtube"})
    assert yt_resp.status_code == 200
    yt_ids = {t["topic_id"] for t in yt_resp.json()["topics"]}
    assert yt_ids == {"topic_space_emerging", "topic_science_stable"}

    # Date-range filter (dormant topic ended on Oct 9)
    date_resp = client.get(
        "/api/topics",
        params={"start_date": "2026-10-15", "end_date": "2026-10-22"},
    )
    assert date_resp.status_code == 200
    date_ids = {t["topic_id"] for t in date_resp.json()["topics"]}
    assert "topic_sports_dormant" not in date_ids
    assert "topic_space_emerging" in date_ids

    # Invalid date returns 422
    bad_resp = client.get("/api/topics", params={"start_date": "not-a-date"})
    assert bad_resp.status_code == 422


def test_topic_detail_endpoint(client: TestClient) -> None:
    resp = client.get("/api/topics/topic_space_emerging")
    assert resp.status_code == 200
    body = resp.json()
    assert body["topic_id"] == "topic_space_emerging"
    assert body["topic_name"] == "Starship Orbital Refueling Breakthrough"
    assert body["main_subject"] == "Spaceflight Engineering"
    assert "Propellant Transfer" in body["subtopics"]
    assert "starship" in body["keywords"]
    assert body["is_newly_discovered"] is True
    assert body["is_reactivated"] is False
    assert body["lifecycle_badge"] == "newly_discovered_emerging"
    assert len(body["representative_posts"]) == 2
    assert body["representative_posts"][0]["platform"] == "reddit"
    assert body["representative_posts"][0]["timestamp"] is not None
    assert len(body["activity_history"]) == 3
    assert len(body["evolution_lineage"]["incoming"]) == 1
    assert body["evolution_lineage"]["incoming"][0]["relationship_type"] == "split"

    # Platform-filtered topic detail
    plat_resp = client.get("/api/topics/topic_space_emerging", params={"platform": "youtube"})
    assert plat_resp.status_code == 200
    plat_body = plat_resp.json()
    assert all(p["platform"] == "youtube" for p in plat_body["representative_posts"])
    assert plat_body["activity_history"][0]["post_count"] == 1

    # 404 on missing topic
    missing = client.get("/api/topics/nonexistent_topic")
    assert missing.status_code == 404


def test_trends_endpoint_grouping_and_distinction(client: TestClient) -> None:
    resp = client.get("/api/trends")
    assert resp.status_code == 200
    body = resp.json()
    groups = body["groups"]
    assert set(groups.keys()) == {"emerging", "trending", "stable", "declining", "dormant"}
    assert body["counts"]["emerging"] == 1
    assert body["counts"]["trending"] == 1
    assert body["counts"]["declining"] == 1
    assert body["counts"]["stable"] == 1
    assert body["counts"]["dormant"] == 1
    assert body["counts"]["newly_discovered_emerging"] == 1
    assert body["counts"]["reactivated_trending"] == 1

    # Verify Emerging vs Reactivated Trending distinction fields & indicators
    emerging_item = body["newly_discovered_emerging"][0]
    assert emerging_item["topic_id"] == "topic_space_emerging"
    assert emerging_item["is_newly_discovered"] is True
    assert emerging_item["is_reactivated"] is False
    assert emerging_item["lifecycle_badge"] == "newly_discovered_emerging"
    assert emerging_item["change_point_detected"] is True
    assert emerging_item["growth_rate"] == 1.25
    assert emerging_item["z_score"] == 2.3
    assert emerging_item["rolling_average"] == 6.0
    assert len(emerging_item["activity_series"]) == 3

    reactivated_item = body["reactivated_trending"][0]
    assert reactivated_item["topic_id"] == "topic_gaming_reactivated"
    assert reactivated_item["is_newly_discovered"] is False
    assert reactivated_item["is_reactivated"] is True
    assert reactivated_item["lifecycle_badge"] == "reactivated_trending"


def test_evolution_endpoint_and_filters(client: TestClient) -> None:
    resp = client.get("/api/evolution")
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_nodes"] == 5
    assert body["summary"]["total_edges"] == 3
    assert body["summary"]["continuations"] == 1
    assert body["summary"]["splits"] == 1
    assert body["summary"]["merges"] == 1

    split_resp = client.get("/api/evolution", params={"relationship_type": "split"})
    assert split_resp.status_code == 200
    split_body = split_resp.json()
    assert len(split_body["edges"]) == 1
    assert split_body["edges"][0]["previous_topic_id"] == "topic_science_stable"
    assert split_body["edges"][0]["current_topic_id"] == "topic_space_emerging"
    assert split_body["edges"][0]["similarity_score"] == 0.64


def test_metrics_overview_endpoint(client: TestClient) -> None:
    resp = client.get("/api/metrics/overview")
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_topics"] == 5
    assert body["summary"]["total_posts"] == 7
    assert body["summary"]["newly_discovered_count"] == 1
    assert body["summary"]["reactivated_count"] == 1
    assert body["summary"]["change_point_topics"] == 2
    assert body["evaluation_available"] is True
    assert body["evaluation"]["clustering"]["nmi"] == 0.785


def test_dashboard_html_and_static_serving(client: TestClient) -> None:
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    assert "no-store" in html_resp.headers.get("cache-control", "")
    html = html_resp.text
    assert "PulseStream" in html
    assert "Topics" in html
    assert "Trends" in html
    assert "Technical" in html
    assert "/static/js/api.js" in html
    assert "/static/js/charts.js" in html
    assert "/static/js/topics.js" in html
    assert "/static/js/trends.js" in html
    assert "/static/js/technical.js" in html
    assert "/static/app.js" in html

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "status-emerging" in css_resp.text
    assert "pipeline-flow" in css_resp.text

    api_js = client.get("/static/js/api.js")
    assert api_js.status_code == 200
    assert "/api/topics" in api_js.text
    assert "/api/trends" in api_js.text
    assert "/api/technical/pipeline" in api_js.text

    app_js = client.get("/static/app.js")
    assert app_js.status_code == 200
    assert "no-store" in app_js.headers.get("cache-control", "")


def test_json_snapshot_provider_loading(tmp_path: Path) -> None:
    snapshot_file = tmp_path / "pipeline_output.json"
    eval_file = tmp_path / "evaluation_report.json"

    mem = _build_sample_provider()
    payload = {
        "topics": [t.model_dump(mode="json") for t in mem.get_topics()],
        "posts": mem.get_posts(),
        "activity_windows": [w.model_dump(mode="json") for w in mem.get_activity_windows()],
        "trends": [tc.model_dump(mode="json") for tc in mem.get_trends().values()],
        "evolution_events": [e.model_dump(mode="json") for e in mem.get_evolution_events()],
    }
    snapshot_file.write_text(json.dumps(payload), encoding="utf-8")
    eval_file.write_text(json.dumps({"clustering": {"silhouette_score": 0.55}}), encoding="utf-8")

    provider = JsonSnapshotDataProvider(
        snapshot_path=snapshot_file,
        evaluation_report_path=eval_file,
    )
    app = create_app(data_provider=provider)
    tc = TestClient(app)

    assert tc.get("/api/health").json()["source"] == "json_snapshot"
    assert tc.get("/api/topics").json()["total"] == 5
    assert tc.get("/api/metrics/overview").json()["evaluation"]["clustering"]["silhouette_score"] == 0.55


def test_empty_state_and_repository_fallback(tmp_path: Path) -> None:
    # Missing snapshot file -> clean empty state across all endpoints
    empty_provider = JsonSnapshotDataProvider(
        snapshot_path=tmp_path / "does_not_exist.json",
        evaluation_report_path=tmp_path / "no_eval.json",
    )
    tc = TestClient(create_app(data_provider=empty_provider))
    assert tc.get("/api/health").json()["topic_count"] == 0
    assert tc.get("/api/topics").json()["topics"] == []
    assert tc.get("/api/trends").json()["counts"]["emerging"] == 0
    assert tc.get("/api/evolution").json()["summary"]["total_nodes"] == 0
    ov = tc.get("/api/metrics/overview").json()
    assert ov["evaluation_available"] is False
    assert ov["summary"]["total_topics"] == 0


def test_repository_data_provider_with_db_repository() -> None:
    from src.api.data_provider import RepositoryDataProvider
    from src.db.repository import InMemoryRepository

    mem = _build_sample_provider()
    repo = InMemoryRepository()
    for t in mem.get_topics():
        trend = mem.get_trends().get(t.topic_id)
        if trend:
            t.metadata["trend_classification"] = trend.model_dump(mode="json")
        repo.upsert_topic(t)
    repo.upsert_topic_activity(mem.get_activity_windows())
    repo.record_evolution_events(mem.get_evolution_events())

    tc = TestClient(create_app(data_provider=RepositoryDataProvider(repo)))
    assert tc.get("/api/topics").json()["total"] == 5
    assert tc.get("/api/trends").json()["counts"]["newly_discovered_emerging"] == 1
    assert tc.get("/api/trends").json()["counts"]["reactivated_trending"] == 1
    assert tc.get("/api/evolution").json()["summary"]["total_edges"] == 3


def test_topic_enrichments_and_overall_activity(client: TestClient) -> None:
    # /api/topics includes activity_sparkline, current_window_volume, growth_rate
    topics_body = client.get("/api/topics").json()
    space_topic = next(t for t in topics_body["topics"] if t["topic_id"] == "topic_space_emerging")
    assert len(space_topic["activity_sparkline"]) == 3
    assert space_topic["current_window_volume"] == 9
    assert space_topic["growth_rate"] == 1.25

    # /api/topics/{id} includes related_topics
    detail_body = client.get("/api/topics/topic_space_emerging").json()
    assert len(detail_body["related_topics"]) == 4
    assert detail_body["related_topics"][0]["topic_id"] != "topic_space_emerging"
    assert "cosine_similarity" in detail_body["related_topics"][0]

    # /api/activity/overall default & filtered
    act_all = client.get("/api/activity/overall")
    assert act_all.status_code == 200
    act_body = act_all.json()
    assert act_body["total_posts"] == 7
    assert act_body["granularity"] == "day"
    assert len(act_body["buckets"]) >= 1
    assert act_body["dataset_min_timestamp"] is not None
    assert act_body["dataset_max_timestamp"] is not None

    act_hour = client.get(
        "/api/activity/overall",
        params={"start_date": "2026-10-20", "end_date": "2026-10-21", "platform": "reddit"},
    )
    assert act_hour.status_code == 200
    assert act_hour.json()["granularity"] == "hour"
    assert act_hour.json()["total_posts"] == 3


def test_technical_endpoints_with_and_without_artifacts() -> None:
    import numpy as np

    base = _build_sample_provider()
    rng = np.random.default_rng(42)
    emb_mat = rng.normal(size=(7, 384)).astype(np.float32)
    emb_mat /= np.linalg.norm(emb_mat, axis=1, keepdims=True)
    posts = base.get_posts()

    rich_provider = InMemoryDataProvider(
        topics=base.get_topics(),
        posts=posts,
        activity_windows=base.get_activity_windows(),
        trends=base.get_trends(),
        evolution_events=base.get_evolution_events(),
        evaluation_report=base.get_evaluation_report(),
        pipeline_metadata={
            "generated_at": "2026-10-21T12:00:00+00:00",
            "started_at": "2026-10-21T11:59:00+00:00",
            "database_backend": "in_memory",
            "denstream_stats": {"macro_passes": 2, "total_processed": 7},
            "checkpoint_available": True,
        },
        micro_clusters_data={
            "available": True,
            "source": "memory_test",
            "current_time": 497960.0,
            "last_pruning_time": 497950.0,
            "config": {"epsilon": 0.74, "beta": 0.4, "mu": 5.0, "decay_lambda": 0.002},
            "p_micro_clusters": [
                {
                    "mc_id": "mc_1",
                    "mc_type": "potential",
                    "weight": 4.2,
                    "radius": 0.51,
                    "creation_time": 497900.0,
                    "last_updated": 497955.0,
                    "center": [0.1] * 384,
                    "post_ids": ["reddit:101", "youtube:102"],
                    "point_count": 2,
                    "decay_lambda": 0.002,
                    "time_unit_seconds": 3600.0,
                }
            ],
            "o_micro_clusters": [
                {
                    "mc_id": "mc_o1",
                    "mc_type": "outlier",
                    "weight": 1.1,
                    "radius": 0.2,
                    "creation_time": 497950.0,
                    "last_updated": 497958.0,
                    "center": [0.2] * 384,
                    "post_ids": ["x:501"],
                    "point_count": 1,
                    "decay_lambda": 0.002,
                    "time_unit_seconds": 3600.0,
                }
            ],
        },
        embeddings_data={
            "post_ids": [p["source_id"] for p in posts],
            "embeddings": emb_mat,
            "timestamps": [p["timestamp"] for p in posts],
            "subreddits": ["space", "", "gaming", "", "movies", "science", ""],
            "path": "memory",
            "mtime": 1.0,
        },
    )

    tc = TestClient(create_app(data_provider=rich_provider))

    # 1. Pipeline
    pipe = tc.get("/api/technical/pipeline")
    assert pipe.status_code == 200
    stages = pipe.json()["stages"]
    assert len(stages) == 8
    assert [s["name"] for s in stages] == [
        "Data Collection",
        "Preprocessing",
        "Sentence Embeddings",
        "DenStream",
        "Topic Identification",
        "Topic Identity Tracking",
        "Temporal Analysis",
        "Trend Classification",
    ]

    # 2. Clustering
    clust = tc.get("/api/technical/clustering")
    assert clust.status_code == 200
    cb = clust.json()
    assert cb["available"] is True
    assert cb["stats"]["potential_micro_clusters"] == 1
    assert cb["stats"]["outlier_micro_clusters"] == 1
    assert cb["micro_clusters"][0]["associated_topic_id"] == "topic_space_emerging"
    assert cb["micro_clusters"][0]["decayed_weight"] <= cb["micro_clusters"][0]["weight"]

    # 3. Embeddings (PCA and t-SNE)
    pca_res = tc.get("/api/technical/embeddings", params={"method": "pca"})
    assert pca_res.status_code == 200
    pb = pca_res.json()
    assert pb["available"] is True
    assert pb["total_points"] == 7
    assert pb["assigned_points"] == 7
    assert len(pb["centroids"]) == 5
    assert len(pb["explained_variance_ratio"]) == 2

    tsne_res = tc.get("/api/technical/embeddings", params={"method": "tsne"})
    assert tsne_res.status_code == 200
    assert tsne_res.json()["available"] is True

    # 4. Topic Identification
    ident = tc.get("/api/technical/topic-identification", params={"topic_id": "topic_space_emerging"})
    assert ident.status_code == 200
    ib = ident.json()["topics"][0]
    assert ib["cluster_info"]["micro_cluster_ids"] == ["mc_1"]
    assert ib["centroid_summary"]["dimension"] == 384
    assert ib["validation"]["per_topic_confidence_computed"] is False

    # 5. Config (secrets masked)
    cfg_res = tc.get("/api/technical/config")
    assert cfg_res.status_code == 200
    cfg_body = cfg_res.json()
    assert cfg_body["read_only"] is True
    assert "denstream" in cfg_body["sections"]
    assert "api_key" not in json.dumps(cfg_body["sections"]["labeling"]).replace("api_key_configured", "")

    # Unavailable state when embeddings & micro-clusters are absent
    empty_tc = TestClient(create_app(data_provider=base))
    assert empty_tc.get("/api/technical/clustering").json()["available"] is False
    assert empty_tc.get("/api/technical/embeddings").json()["available"] is False


def test_topic_posts_endpoint(client: TestClient) -> None:
    # Default listing (timestamp desc)
    resp = client.get("/api/topics/topic_space_emerging/posts")
    assert resp.status_code == 200
    body = resp.json()
    assert body["topic_id"] == "topic_space_emerging"
    assert body["topic_name"] == "Starship Orbital Refueling Breakthrough"
    assert body["total"] == 2
    assert body["total_unfiltered"] == 2
    assert body["page"] == 1
    assert body["page_size"] == 20
    assert body["total_pages"] == 1
    assert set(body["available_platforms"]) == {"reddit", "youtube"}
    assert body["posts"][0]["post_id"] == "youtube:102"  # Oct 21 > Oct 20
    assert body["posts"][0]["engagement"] == 310
    assert body["posts"][0]["is_representative"] is True
    assert body["posts"][1]["subreddit"] == "space"

    # Pagination
    p1 = client.get("/api/topics/topic_space_emerging/posts", params={"page": 1, "page_size": 1})
    assert p1.status_code == 200
    assert p1.json()["total"] == 2
    assert p1.json()["total_pages"] == 2
    assert len(p1.json()["posts"]) == 1
    assert p1.json()["posts"][0]["post_id"] == "youtube:102"

    p2 = client.get("/api/topics/topic_space_emerging/posts", params={"page": 2, "page_size": 1})
    assert p2.status_code == 200
    assert len(p2.json()["posts"]) == 1
    assert p2.json()["posts"][0]["post_id"] == "reddit:101"

    # Search q across text, subreddit, source_id
    q_sub = client.get("/api/topics/topic_space_emerging/posts", params={"q": "space"})
    assert q_sub.status_code == 200
    assert q_sub.json()["total"] == 1
    assert q_sub.json()["total_unfiltered"] == 2
    assert q_sub.json()["posts"][0]["post_id"] == "reddit:101"

    q_src = client.get("/api/topics/topic_space_emerging/posts", params={"q": "102"})
    assert q_src.status_code == 200
    assert q_src.json()["total"] == 1
    assert q_src.json()["posts"][0]["post_id"] == "youtube:102"

    # Platform filter
    plat = client.get("/api/topics/topic_space_emerging/posts", params={"platform": "youtube"})
    assert plat.status_code == 200
    assert plat.json()["total"] == 1
    assert plat.json()["posts"][0]["platform"] == "youtube"

    # Sort by engagement desc and asc
    eng_desc = client.get(
        "/api/topics/topic_space_emerging/posts",
        params={"sort_by": "engagement", "order": "desc"},
    )
    assert eng_desc.status_code == 200
    assert [p["engagement"] for p in eng_desc.json()["posts"]] == [540, 310]

    eng_asc = client.get(
        "/api/topics/topic_space_emerging/posts",
        params={"sort_by": "engagement", "order": "asc"},
    )
    assert eng_asc.status_code == 200
    assert [p["engagement"] for p in eng_asc.json()["posts"]] == [310, 540]

    # 404 on missing topic & 422 on invalid sort_by
    assert client.get("/api/topics/missing_topic/posts").status_code == 404
    assert (
        client.get("/api/topics/topic_space_emerging/posts", params={"sort_by": "invalid"}).status_code
        == 422
    )


def test_trend_detail_and_explanation_endpoint(client: TestClient) -> None:
    resp = client.get("/api/trends/topic_space_emerging")
    assert resp.status_code == 200
    body = resp.json()
    assert body["topic_id"] == "topic_space_emerging"
    assert body["status"] == "emerging"
    assert body["topic_name"] == "Starship Orbital Refueling Breakthrough"
    assert body["dataset_min_timestamp"] is not None
    assert body["dataset_max_timestamp"] is not None
    assert set(body["available_platforms"]) == {"reddit", "x", "youtube"}
    assert len(body["activity_series"]) == 3
    assert len(body["related_topics"]) == 4
    assert len(body["evolution_lineage"]["incoming"]) == 1

    exp = body["explanation"]
    assert exp["confidence_computed"] is False
    assert (
        exp["evidence_basis"]
        == "Deterministic rule-based statistical classifier (no probabilistic confidence score computed)."
    )
    assert exp["classification_definition"]
    assert exp["classification_since"] == "2026-10-18T12:00:00+00:00"
    assert exp["raw_reason"]
    assert "2026-10-18" in exp["summary"]

    ev = exp["evidence"]
    assert ev["current_window_volume"] == 9
    assert ev["previous_window_volume"] == 6
    assert ev["total_post_count"] == 18
    assert ev["period_window_count"] == 1
    assert ev["recent_period_volume"] == 9
    assert ev["previous_period_volume"] == 6
    assert ev["growth_rate"] == 1.25
    assert ev["wow_growth_rate"] == round((9 - 6) / (6 + 1.0), 4)
    assert ev["latest_arrival_rate"] == 0.375
    assert ev["avg_active_arrival_rate"] == 0.25
    assert ev["rolling_average"] == 6.0
    assert ev["baseline_average"] == 2.0
    assert ev["z_score"] == 2.3
    assert ev["current_status_duration_windows"] == 3
    assert ev["total_windows_observed"] == 3
    assert ev["last_active_window"] == "2026-10-20T12:00:00+00:00"

    ann_types = [a["type"] for a in exp["annotations"]]
    assert "first_detected" in ann_types
    assert "peak" in ann_types
    assert "change_point" in ann_types

    ws = body["window_summary"]
    assert ws["window_count"] == 3
    assert ws["total_posts_in_range"] == 18
    assert ws["avg_posts_per_window"] == 6.0
    assert ws["latest_window_posts"] == 9
    assert ws["prior_window_posts"] == 6
    assert ws["period_change_pct"] == 50.0

    # Date-filtered trend detail
    filtered = client.get(
        "/api/trends/topic_space_emerging",
        params={"start_date": "2026-10-19", "end_date": "2026-10-20"},
    )
    assert filtered.status_code == 200
    f_body = filtered.json()
    assert len(f_body["activity_series"]) == 2
    assert f_body["window_summary"]["window_count"] == 2
    assert f_body["window_summary"]["total_posts_in_range"] == 15

    # 404 on missing topic
    assert client.get("/api/trends/nonexistent_topic").status_code == 404


def test_trends_enrichment_and_time_filtering(client: TestClient) -> None:
    resp = client.get(
        "/api/trends",
        params={"start_date": "2026-10-19", "end_date": "2026-10-22"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_topics"] == 4  # dormant topic ended Oct 9
    assert body["dataset_min_timestamp"] is not None
    assert body["dataset_max_timestamp"] is not None
    assert set(body["available_platforms"]) == {"reddit", "x", "youtube"}

    em = body["groups"]["emerging"][0]
    assert len(em["activity_series"]) == 2
    assert em["window_summary"]["window_count"] == 2
    assert em["window_summary"]["total_posts_in_range"] == 15
    assert em["explanation"]["confidence_computed"] is False
    assert em["explanation"]["evidence"]["total_windows_observed"] == 3

    # /api/topics and /api/topics/{id} enrichments
    topics_body = client.get("/api/topics").json()
    space_item = next(t for t in topics_body["topics"] if t["topic_id"] == "topic_space_emerging")
    assert space_item["latest_arrival_rate"] == 0.375
    assert space_item["trailing_inactive_windows"] == 0

    detail_body = client.get("/api/topics/topic_space_emerging").json()
    assert detail_body["total_assigned_posts"] == 2
    assert detail_body["trend_explanation"]["confidence_computed"] is False


def test_trend_explainer_rule_mapping_and_status_changes() -> None:
    from src.api.trend_explainer import build_trend_explanation, compute_window_range_summary

    vec = [1.0] + [0.0] * 383
    topic = PersistentTopic(
        topic_id="t_demo",
        topic_name="Demo Topic",
        representative_embedding=vec,
        first_seen=_utc(1),
        last_seen=_utc(4),
        current_status=TopicStatus.DECLINING,
        post_count=20,
    )
    trend = TrendClassification(
        topic_id="t_demo",
        status=TopicStatus.DECLINING,
        previous_status=TopicStatus.STABLE,
        evaluated_at=_utc(4),
        post_count_window=1,
        total_post_count=20,
        rolling_average=1.5,
        baseline_average=6.0,
        growth_rate=-0.75,
        z_score=-1.9,
        change_point_detected=True,
        change_point_score=3.2,
        consecutive_active_windows=2,
        reason="Sustained drop below baseline.",
        metadata={
            "triggered_rules": ["sustained_drop_below_baseline", "downward_change_point"],
            "cusum_pos": 0.1,
            "cusum_neg": 3.2,
            "window_shift_score": -2.7,
            "trailing_inactive_windows": 0,
        },
    )
    windows = [
        TopicActivityWindow(
            topic_id="t_demo",
            time_window=_utc(1),
            post_count=7,
            arrival_rate=0.29,
            trend_status=TopicStatus.STABLE,
        ),
        TopicActivityWindow(
            topic_id="t_demo",
            time_window=_utc(2),
            post_count=8,
            arrival_rate=0.33,
            trend_status=TopicStatus.STABLE,
        ),
        TopicActivityWindow(
            topic_id="t_demo",
            time_window=_utc(3),
            post_count=2,
            arrival_rate=0.08,
            change_point_detected=True,
            change_point_score=3.0,
            trend_status=TopicStatus.DECLINING,
        ),
        TopicActivityWindow(
            topic_id="t_demo",
            time_window=_utc(4),
            post_count=1,
            arrival_rate=0.04,
            trend_status=TopicStatus.DECLINING,
        ),
    ]

    exp = build_trend_explanation(topic, trend, windows)
    assert exp["classification_since"] == _utc(3).isoformat()
    assert exp["evidence"]["current_status_duration_windows"] == 2
    assert exp["evidence"]["cusum_neg"] == 3.2
    assert exp["evidence"]["window_shift_score"] == -2.7
    assert [r["code"] for r in exp["triggered_rules"]] == [
        "sustained_drop_below_baseline",
        "downward_change_point",
    ]
    assert exp["triggered_rules"][0]["label"] == "Sustained Drop Below Prior Baseline"
    status_changes = [a for a in exp["annotations"] if a["type"] == "status_change"]
    assert len(status_changes) == 1
    assert status_changes[0]["time_window"] == _utc(3).isoformat()

    empty_ws = compute_window_range_summary([])
    assert empty_ws["window_count"] == 0
    assert empty_ws["period_change_pct"] is None




