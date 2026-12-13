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
    html = html_resp.text
    assert "Topic &amp; Trend Explorer" in html
    assert "Explore Topics" in html
    assert "Trend Pulse" in html
    assert "Topic Journey" in html
    assert "Research &amp; Model Insights" in html
    assert "Technical Details" in html
    assert "New &amp; Rising" in html
    assert "Back Again" in html
    assert "/static/app.js" in html

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "badge-newly_discovered_emerging" in css_resp.text
    assert "badge-reactivated_trending" in css_resp.text
    assert '[data-theme="dark"]' in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "/api/topics" in js_resp.text
    assert "/api/trends" in js_resp.text
    assert "/api/evolution" in js_resp.text
    assert "renderMiniSparkline" in js_resp.text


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


