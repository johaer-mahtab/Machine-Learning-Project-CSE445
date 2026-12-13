"""Tests for PostgreSQL + pgvector migrations, vector serialization, and repository persistence."""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.config import DatabaseConfig
from src.db import (
    DatabaseManager,
    InMemoryRepository,
    PostgresRepository,
    apply_migrations,
    format_vector,
    list_migration_files,
    parse_vector,
)
from src.schemas import (
    EmbeddedPost,
    EvolutionRelationship,
    MicroClusterState,
    MicroClusterType,
    PersistentTopic,
    PreprocessedPost,
    TopicActivityWindow,
    TopicEvolutionEvent,
    TopicStatus,
)

MIGRATION_001 = (
    Path(__file__).resolve().parent.parent / "src" / "db" / "migrations" / "001_init.sql"
)


def _unit_vec(seed: int, dim: int = 384) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


def test_migration_001_contains_all_required_tables_and_indexes():
    files = list_migration_files()
    assert any(f.name == "001_init.sql" for f in files)

    sql = MIGRATION_001.read_text(encoding="utf-8")
    sql_lower = sql.lower()

    # pgvector extension and 384-dim vectors
    assert "create extension if not exists vector;" in sql_lower
    assert "vector(384)" in sql_lower

    # All 5 required tables + pipeline_state
    for table in (
        "create table if not exists posts",
        "create table if not exists topics",
        "create table if not exists micro_clusters",
        "create table if not exists topic_activity",
        "create table if not exists topic_evolution",
        "create table if not exists pipeline_state",
    ):
        assert table in sql_lower, f"Missing table DDL: {table}"

    # Vector HNSW cosine indexes
    assert "using hnsw (embedding vector_cosine_ops)" in sql_lower
    assert "using hnsw (representative_embedding vector_cosine_ops)" in sql_lower

    # Required B-tree indexes & deduplication constraint
    for idx in (
        "idx_posts_timestamp",
        "idx_posts_platform",
        "idx_posts_persistent_topic_id",
        "idx_posts_content_hash_unique",
        "idx_topic_activity_topic_window",
        "idx_topic_evolution_prev_curr",
    ):
        assert idx in sql_lower, f"Missing index: {idx}"


def test_vector_format_and_parse_roundtrip():
    vec = _unit_vec(7)
    lit = format_vector(vec)
    assert lit is not None and lit.startswith("[") and lit.endswith("]")
    parsed = parse_vector(lit)
    assert len(parsed) == 384
    assert np.allclose(vec, parsed, atol=1e-6)
    assert format_vector([]) is None
    assert parse_vector(None) == []


class _FakeCursor:
    def __init__(self, applied_versions: set[str], executed: list[tuple[str, Any]]):
        self._applied = applied_versions
        self._executed = executed
        self._last_rows: list[dict[str, Any]] = []
        self.rowcount = 1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self._executed.append((sql, params))
        sql_s = sql.strip().lower()
        if sql_s.startswith("select version from schema_migrations"):
            self._last_rows = [{"version": v} for v in sorted(self._applied)]
        elif sql_s.startswith("insert into schema_migrations"):
            self._applied.add(params[0])
            self._last_rows = []
        elif "select post_id, embedding::text" in sql_s:
            self._last_rows = [
                {"post_id": "reddit:1", "embedding_text": format_vector(_unit_vec(1))}
            ]
        elif "select state_value from pipeline_state" in sql_s:
            self._last_rows = [{"state_value": {"offset": 42}}]
        else:
            self._last_rows = []

    def fetchall(self):
        return list(self._last_rows)

    def fetchone(self):
        return self._last_rows[0] if self._last_rows else None


class _FakeConn:
    def __init__(self):
        self.applied: set[str] = set()
        self.executed: list[tuple[str, Any]] = []

    def cursor(self):
        return _FakeCursor(self.applied, self.executed)


class _FakeDBManager:
    def __init__(self, conn: _FakeConn):
        self._conn = conn

    @contextmanager
    def connection(self, autocommit: bool = False):
        yield self._conn


def test_migration_runner_is_idempotent():
    conn = _FakeConn()
    first = apply_migrations(conn)
    assert first == ["001_init.sql"]
    second = apply_migrations(conn)
    assert second == []


def test_postgres_repository_parameterized_queries():
    conn = _FakeConn()
    repo = PostgresRepository(_FakeDBManager(conn))  # type: ignore[arg-type]

    now = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
    v1 = _unit_vec(1)

    post = PreprocessedPost(
        post_id="reddit:1",
        source_id="1",
        platform="reddit",
        raw_text="SpaceX launch #Space",
        clean_text="SpaceX launch #Space",
        timestamp=now,
        content_hash="abc123",
        hashtags=["#Space"],
        metadata={"subreddit": "space"},
    )
    assert repo.upsert_posts([post]) == 1

    emb = EmbeddedPost(post_id="reddit:1", timestamp=now, embedding=v1, platform="reddit")
    assert repo.upsert_embeddings([emb]) == 1

    cached = repo.get_cached_embeddings(["reddit:1"])
    assert "reddit:1" in cached and len(cached["reddit:1"]) == 384

    mc = MicroClusterState(
        micro_cluster_id="mc_1",
        micro_cluster_type=MicroClusterType.POTENTIAL,
        cf1=[x * 4.0 for x in v1],
        cf2=4.0,
        weight=4.0,
        center=v1,
        radius=0.12,
        creation_time=now,
        last_updated=now,
        post_ids=["reddit:1"],
    )
    assert repo.save_micro_clusters([mc], replace_all=True) == 1

    repo.save_state("stream_watermark", {"offset": 42})
    assert repo.load_state("stream_watermark") == {"offset": 42}

    # Confirm pgvector cast and ON CONFLICT upsert SQL were issued
    sql_joined = "\n".join(s.lower() for s, _ in conn.executed)
    assert "on conflict (post_id) do update" in sql_joined
    assert "::vector" in sql_joined
    assert "delete from micro_clusters;" in sql_joined


def test_in_memory_repository_full_persistence_and_restart_recovery(tmp_path: Path):
    snapshot = tmp_path / "repo_snapshot.json"
    repo = InMemoryRepository(snapshot_path=snapshot)

    t0 = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=1)
    v_space = _unit_vec(10)
    v_game = _unit_vec(20)

    # 1. Posts & embedding caching
    posts = [
        PreprocessedPost(
            post_id="reddit:1",
            source_id="1",
            platform="reddit",
            raw_text="JWST observes exoplanet atmosphere",
            clean_text="JWST observes exoplanet atmosphere",
            timestamp=t0,
            content_hash="h1",
            metadata={"subreddit": "space"},
        ),
        PreprocessedPost(
            post_id="reddit:2",
            source_id="2",
            platform="reddit",
            raw_text="New RPG boss fight strategy",
            clean_text="New RPG boss fight strategy",
            timestamp=t1,
            content_hash="h2",
            metadata={"subreddit": "gaming"},
        ),
    ]
    assert repo.upsert_posts(posts) == 2
    assert (
        repo.upsert_embeddings(
            [
                EmbeddedPost(post_id="reddit:1", timestamp=t0, embedding=v_space),
                EmbeddedPost(post_id="reddit:2", timestamp=t1, embedding=v_game),
            ]
        )
        == 2
    )
    cached = repo.get_cached_embeddings(["reddit:1", "reddit:2", "reddit:999"])
    assert set(cached.keys()) == {"reddit:1", "reddit:2"}

    # Cosine nearest neighbor search
    nearest = repo.find_similar_posts(v_space, limit=1)
    assert nearest[0]["post_id"] == "reddit:1"
    assert nearest[0]["similarity"] > 0.99

    # 2. Persistent topics & assignment
    topic_space = PersistentTopic(
        topic_id="topic_space",
        topic_name="Space Exploration",
        description="Astronomy and spaceflight discussions.",
        main_subject="Space",
        representative_embedding=v_space,
        keywords=["jwst", "exoplanet"],
        first_seen=t0,
        last_seen=t1,
        current_status=TopicStatus.EMERGING,
        post_count=1,
        platform_distribution={"reddit": 1},
    )
    repo.upsert_topic(topic_space)
    assert repo.assign_posts_to_topic(["reddit:1"], "topic_space") == 1

    sim_topics = repo.find_similar_topics(v_space, limit=1)
    assert sim_topics[0][0].topic_id == "topic_space"
    assert sim_topics[0][1] > 0.99

    # 3. Micro-cluster CF1/CF2/weight state
    mc = MicroClusterState(
        micro_cluster_id="pmc_0",
        micro_cluster_type=MicroClusterType.POTENTIAL,
        cf1=[x * 3.5 for x in v_space],
        cf2=3.5,
        weight=3.5,
        center=v_space,
        radius=0.05,
        associated_topic_id="topic_space",
        creation_time=t0,
        last_updated=t1,
        post_ids=["reddit:1"],
    )
    repo.save_micro_clusters([mc], replace_all=True)

    # 4. Topic activity & evolution lineage
    repo.upsert_topic_activity(
        [
            TopicActivityWindow(
                topic_id="topic_space",
                time_window=t0,
                window_size_hours=24.0,
                post_count=4,
                cumulative_post_count=4,
                growth_rate=0.6,
                rolling_average=3.0,
                z_score=1.8,
                trend_status=TopicStatus.EMERGING,
                platform_distribution={"reddit": 4},
            )
        ]
    )
    repo.record_evolution_events(
        [
            TopicEvolutionEvent(
                previous_topic_id="topic_space",
                current_topic_id="topic_space",
                relationship_type=EvolutionRelationship.CONTINUATION,
                similarity_score=0.94,
                timestamp=t1,
            )
        ]
    )
    repo.save_state("watermark", {"last_post_id": "reddit:2", "processed_count": 2})

    # 5. Simulate full process restart from persisted snapshot
    reloaded = InMemoryRepository(snapshot_path=snapshot)
    assert reloaded.load_state("watermark") == {"last_post_id": "reddit:2", "processed_count": 2}
    assert len(reloaded.get_cached_embeddings(["reddit:1", "reddit:2"])) == 2

    mcs = reloaded.load_micro_clusters(MicroClusterType.POTENTIAL)
    assert len(mcs) == 1
    assert np.allclose(mcs[0].cf1, mc.cf1, atol=1e-6)
    assert mcs[0].cf2 == pytest.approx(3.5)
    assert mcs[0].weight == pytest.approx(3.5)
    assert mcs[0].post_ids == ["reddit:1"]

    recovered_topic = reloaded.get_topic("topic_space")
    assert recovered_topic is not None and recovered_topic.topic_name == "Space Exploration"
    assert len(reloaded.get_topic_activity("topic_space")) == 1
    assert len(reloaded.get_evolution_events("topic_space")) == 1


@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"),
    reason="Set TEST_DATABASE_URL pointing to a live PostgreSQL+pgvector database to run live DB integration test.",
)
def test_live_postgres_pgvector_integration():
    cfg = DatabaseConfig(url=os.environ["TEST_DATABASE_URL"])
    mgr = DatabaseManager(cfg)
    ok, msg = mgr.is_available()
    assert ok, msg

    with mgr.connection() as conn:
        apply_migrations(conn)

    repo = PostgresRepository(mgr)
    now = datetime.now(timezone.utc)
    vec = _unit_vec(101)
    pid = "test:live_1"
    repo.upsert_posts(
        [
            PreprocessedPost(
                post_id=pid,
                source_id="live_1",
                platform="test",
                raw_text="Live pgvector integration test post",
                clean_text="Live pgvector integration test post",
                timestamp=now,
                content_hash="live_hash_1",
            )
        ]
    )
    repo.upsert_embeddings([EmbeddedPost(post_id=pid, timestamp=now, embedding=vec, platform="test")])
    cached = repo.get_cached_embeddings([pid])
    assert pid in cached and np.allclose(cached[pid], vec, atol=1e-5)
