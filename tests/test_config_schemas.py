"""Unit tests for configuration loading and canonical inter-module schemas."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from src.config import AppConfig, load_config
from src.schemas import (
    EmbeddedPost,
    EvolutionRelationship,
    MacroCluster,
    MicroClusterState,
    MicroClusterType,
    PersistentTopic,
    PostRecord,
    PreprocessedPost,
    TopicActivityWindow,
    TopicEvolutionEvent,
    TopicLabelResult,
    TopicStatus,
    TrendClassification,
)


def test_load_default_config(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DB_PASSWORD", "test_secret")
    monkeypatch.setenv("LLM_API_KEY", "sk-dummy")

    cfg = load_config()
    assert isinstance(cfg, AppConfig)
    assert cfg.embeddings.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.embeddings.dimension == 384
    assert cfg.denstream.epsilon == 0.74
    assert cfg.denstream.beta == 0.4
    assert cfg.denstream.mu == 5.0
    assert cfg.denstream.beta * cfg.denstream.mu > 1.0
    assert cfg.denstream.lambda_decay == 0.002
    assert cfg.denstream.init_buffer_size == 40
    assert cfg.denstream.macro_eps_multiplier == 1.32
    assert cfg.denstream.macro_min_weight == 4.0
    assert cfg.database.password == "test_secret"
    assert "test_secret" in cfg.database.dsn
    assert cfg.labeling.llm.api_key == "sk-dummy"


def test_all_canonical_schemas_roundtrip():
    now = datetime(2026, 10, 20, 12, 0, 0)  # naive -> normalized to UTC
    vec = np.ones(384, dtype=np.float32) / np.sqrt(384.0)

    raw = PostRecord(source_id="1", platform="reddit", raw_text="Hello #AI", timestamp=now)
    assert raw.timestamp is not None and raw.timestamp.tzinfo == timezone.utc

    pre = PreprocessedPost(
        post_id="reddit:1",
        source_id="1",
        platform="reddit",
        raw_text="Hello #AI",
        clean_text="Hello #AI",
        timestamp=now,
        hashtags=["#AI"],
    )
    assert pre.post_id == "reddit:1"

    emb = EmbeddedPost(post_id="reddit:1", timestamp=now, embedding=vec)
    assert len(emb.embedding) == 384
    assert isinstance(emb.embedding, list)

    mc = MicroClusterState(
        micro_cluster_id="mc_1",
        micro_cluster_type=MicroClusterType.POTENTIAL,
        cf1=vec * 3.0,
        cf2=3.0,
        weight=3.0,
        center=vec,
        radius=0.1,
        creation_time=now,
        last_updated=now,
        post_ids=["reddit:1"],
    )
    assert MicroClusterState.model_validate(mc.model_dump()).micro_cluster_id == "mc_1"

    macro = MacroCluster(
        macro_cluster_id="macro_0",
        micro_cluster_ids=["mc_1"],
        post_ids=["reddit:1"],
        centroid=vec,
        total_weight=3.0,
        post_count=1,
        created_at=now,
    )
    assert len(macro.centroid) == 384

    topic = PersistentTopic(
        topic_id="topic_001",
        topic_name="AI Coding Tools",
        representative_embedding=vec,
        keywords=["ai coding", "developer productivity"],
        first_seen=now,
        last_seen=now,
        current_status=TopicStatus.EMERGING,
        post_count=5,
    )
    assert topic.current_status == TopicStatus.EMERGING

    ev = TopicEvolutionEvent(
        previous_topic_id="topic_001",
        current_topic_id="topic_002",
        relationship_type=EvolutionRelationship.SPLIT,
        similarity_score=0.68,
        timestamp=now,
    )
    assert ev.relationship_type == EvolutionRelationship.SPLIT

    win = TopicActivityWindow(
        topic_id="topic_001",
        time_window=now,
        post_count=10,
        growth_rate=0.75,
        rolling_average=6.5,
        z_score=2.1,
        trend_status=TopicStatus.TRENDING,
    )
    assert win.trend_status == TopicStatus.TRENDING

    label = TopicLabelResult(
        topic_id="topic_001",
        topic_name="AI Coding Tools",
        description="Discussion of LLM coding assistants.",
        main_subject="Software Engineering",
        subtopics=["Code Generation"],
        keywords=["ai coding"],
        generated_at=now,
    )
    assert label.topic_name == "AI Coding Tools"

    tc = TrendClassification(
        topic_id="topic_001",
        status=TopicStatus.EMERGING,
        evaluated_at=now,
        is_newly_discovered=True,
        is_reactivated=False,
    )
    assert tc.is_newly_discovered is True
