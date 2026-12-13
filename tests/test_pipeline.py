"""End-to-end PipelineRunner, crash/restart recovery, API handoff, and CLI tests."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
from fastapi.testclient import TestClient

import main as cli_main
from src.api.app import create_app
from src.api.data_provider import JsonSnapshotDataProvider
from src.clustering import DenStreamConfig
from src.config import AppConfig
from src.db.repository import InMemoryRepository
from src.embeddings import EmbeddingConfig, SBERTEmbedder, l2_normalize
from src.labeling import KeyBERTExtractor, LLMTopicLabeler
from src.pipeline import PipelineRunner
from src.schemas import PostRecord, TopicStatus


class _DeterministicTopicEncoder:
    """Fast deterministic 384-dim encoder mapping topic keywords to separated unit clusters."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        rng = np.random.default_rng(1234)
        self._anchors = {
            "space": l2_normalize(rng.standard_normal(dim).astype(np.float32)),
            "gaming": l2_normalize(rng.standard_normal(dim).astype(np.float32)),
            "science": l2_normalize(rng.standard_normal(dim).astype(np.float32)),
        }

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vecs = []
        for s in sentences:
            low = s.lower()
            seed = abs(hash(low)) % (2**31)
            local_rng = np.random.default_rng(seed)
            noise = l2_normalize(local_rng.standard_normal(self.dim).astype(np.float32)) * 0.28
            if any(k in low for k in ("starship", "rocket", "orbital", "launch", "mars")):
                base = self._anchors["space"]
            elif any(k in low for k in ("handheld", "console", "rpg", "shader", "gaming")):
                base = self._anchors["gaming"]
            else:
                base = self._anchors["science"]
            vec = base + noise
            vecs.append(l2_normalize(vec) if normalize_embeddings else vec)
        return np.vstack(vecs).astype(np.float32)


def _make_synthetic_records(count_per_topic: int = 24) -> list[PostRecord]:
    base_time = datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)
    records: list[PostRecord] = []
    idx = 1

    # Topic A (space): steady across days 1..12
    for i in range(count_per_topic):
        records.append(
            PostRecord(
                source_id=str(idx),
                platform="reddit",
                raw_text=f"Starship orbital rocket launch telemetry update #{i} for Mars mission.",
                timestamp=base_time + timedelta(hours=i * 10),
                metadata={"subreddit": "space", "engagement": 100 + i * 5},
            )
        )
        idx += 1

    # Topic B (gaming): active early + surges late across platforms
    for i in range(count_per_topic):
        offset_h = i * 8 if i < 10 else 180 + (i - 10) * 3
        records.append(
            PostRecord(
                source_id=str(idx),
                platform="youtube" if i % 3 == 0 else "reddit",
                raw_text=f"Retro handheld gaming console RPG shader performance review #{i}.",
                timestamp=base_time + timedelta(hours=offset_h),
                metadata={"subreddit": "gaming", "engagement": 80 + i * 7},
            )
        )
        idx += 1

    # Topic C (science): newly emerges near end of stream
    for i in range(count_per_topic // 2):
        records.append(
            PostRecord(
                source_id=str(idx),
                platform="reddit",
                raw_text=f"Tokamak fusion plasma confinement magnet experiment milestone #{i}.",
                timestamp=base_time + timedelta(hours=200 + i * 4),
                metadata={"subreddit": "science", "engagement": 150 + i * 4},
            )
        )
        idx += 1

    records.sort(key=lambda r: r.timestamp or base_time)
    return records


def _build_test_runner(tmp_path: Path, encoder: _DeterministicTopicEncoder) -> PipelineRunner:
    cfg = AppConfig()
    cfg.project.artifacts_dir = str(tmp_path)
    cfg.embeddings.cache_path = str(tmp_path / "synthetic_embeddings.npz")
    cfg.labeling.llm.provider = "fallback"
    cfg.trends.window_size_hours = 24.0
    cfg.denstream.macro_cluster_interval = 20

    embedder = SBERTEmbedder(
        config=EmbeddingConfig(embedding_dim=384, normalize_embeddings=True),
        backend=encoder,
    )
    keybert = KeyBERTExtractor(
        config=cfg.labeling.keybert,
        embedder=embedder,
        use_keybert_library=False,
    )
    llm_labeler = LLMTopicLabeler(
        config=cfg.labeling.llm,
        cache_path=tmp_path / "label_cache.json",
    )
    ds_cfg = DenStreamConfig(
        epsilon=0.55,
        beta=0.5,
        mu=3.0,
        decay_lambda=0.002,
        dim=384,
        init_points=15,
        macro_epsilon_factor=1.6,
        macro_min_weight=3.0,
    )
    return PipelineRunner(
        config=cfg,
        repository=InMemoryRepository(snapshot_path=tmp_path / "repo_snapshot.json"),
        use_postgres=False,
        denstream_config=ds_cfg,
        embedder=embedder,
        keybert_extractor=keybert,
        llm_labeler=llm_labeler,
        snapshot_path=tmp_path / "pipeline_output.json",
        checkpoint_path=tmp_path / "pipeline_checkpoint.json",
        topic_keywords_path=tmp_path / "topic_keywords.json",
        label_cache_path=tmp_path / "label_cache.json",
    )


def test_end_to_end_pipeline_and_api_integration(tmp_path: Path) -> None:
    encoder = _DeterministicTopicEncoder()
    records = _make_synthetic_records(count_per_topic=20)
    runner = _build_test_runner(tmp_path, encoder)

    result = runner.run(records=records, resume=False, macro_cluster_interval=20)

    assert result.resumed_from_checkpoint is False
    assert result.total_input_posts == len(records)
    assert result.newly_streamed_posts == len(records)
    assert result.skipped_already_processed == 0
    assert result.macro_passes_executed >= 2
    assert len(result.topics) >= 2
    assert len(result.activity_windows) > 0
    assert result.snapshot_path is not None and result.snapshot_path.exists()
    assert result.checkpoint_path is not None and result.checkpoint_path.exists()

    # Every discovered topic should have KeyBERT keywords, LLM fallback name, and valid status
    for topic in result.topics:
        assert topic.topic_name
        assert topic.description
        assert len(topic.keywords) >= 1
        assert topic.current_status in set(TopicStatus)
        assert topic.topic_id in result.trends

    # Verify FastAPI serves the exported pipeline_output.json cleanly
    provider = JsonSnapshotDataProvider(snapshot_path=result.snapshot_path)
    tc = TestClient(create_app(data_provider=provider))
    health = tc.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["source"] == "json_snapshot"
    assert health["topic_count"] == len(result.topics)

    topics_resp = tc.get("/api/topics").json()
    assert topics_resp["total"] == len(result.topics)
    first_tid = topics_resp["topics"][0]["topic_id"]
    detail = tc.get(f"/api/topics/{first_tid}").json()
    assert detail["topic_id"] == first_tid
    assert len(detail["representative_posts"]) >= 1
    assert len(detail["activity_history"]) >= 1


def test_crash_and_restart_recovery_resumes_without_reclustering(tmp_path: Path) -> None:
    encoder = _DeterministicTopicEncoder()
    all_records = _make_synthetic_records(count_per_topic=24)
    split_idx = len(all_records) // 2
    batch_1 = all_records[:split_idx]

    # Phase 1: stream first half and checkpoint
    runner_1 = _build_test_runner(tmp_path, encoder)
    res_1 = runner_1.run(records=batch_1, resume=False, macro_cluster_interval=15)
    phase1_topic_ids = {t.topic_id for t in res_1.topics}
    assert res_1.newly_streamed_posts == len(batch_1)
    assert runner_1.denstream.total_processed == len(batch_1)
    assert len(phase1_topic_ids) >= 1

    # Phase 2: simulate restart with brand-new PipelineRunner fed the full stream (batch_1 + batch_2)
    runner_2 = _build_test_runner(tmp_path, encoder)
    res_2 = runner_2.run(records=all_records, resume=True, macro_cluster_interval=15)

    assert res_2.resumed_from_checkpoint is True
    assert res_2.skipped_already_processed == len(batch_1)
    assert res_2.newly_streamed_posts == len(all_records) - len(batch_1)
    # Exact total_processed proves batch_1 posts were NOT re-clustered from scratch
    assert runner_2.denstream.total_processed == len(all_records)
    # Persistent topic IDs from Phase 1 survive across restart
    phase2_topic_ids = {t.topic_id for t in res_2.topics}
    assert phase1_topic_ids.issubset(phase2_topic_ids)

    # Phase 3: idempotent re-run with no new posts skips everything cleanly
    runner_3 = _build_test_runner(tmp_path, encoder)
    res_3 = runner_3.run(records=all_records, resume=True)
    assert res_3.resumed_from_checkpoint is True
    assert res_3.skipped_already_processed == len(all_records)
    assert res_3.newly_streamed_posts == 0
    assert runner_3.denstream.total_processed == len(all_records)


def test_colab_topic_keywords_artifact_consumption(tmp_path: Path) -> None:
    encoder = _DeterministicTopicEncoder()
    records = _make_synthetic_records(count_per_topic=16)

    # Pre-create a Colab topic_keywords.json matching topic_0001
    kw_artifact = {
        "topics": [
            {
                "topic_id": "topic_0001",
                "post_count": 16,
                "keywords": ["colab starship telemetry", "orbital launch", "mars mission"],
                "keyword_scores": [
                    ["colab starship telemetry", 0.88],
                    ["orbital launch", 0.81],
                ],
                "representative_post_ids": ["reddit:1"],
                "representative_posts": [
                    {
                        "post_id": "reddit:1",
                        "text": "Starship orbital rocket launch telemetry update #0 for Mars mission.",
                        "similarity": 0.96,
                        "timestamp": "2026-10-01T00:00:00+00:00",
                        "platform": "reddit",
                        "subreddit": "space",
                    }
                ],
                "scoped_post_ids": [f"reddit:{i}" for i in range(1, 17)],
                "metadata": {"source": "colab_t4"},
            }
        ]
    }
    (tmp_path / "topic_keywords.json").write_text(json.dumps(kw_artifact), encoding="utf-8")

    runner = _build_test_runner(tmp_path, encoder)
    res = runner.run(records=records, resume=False, macro_cluster_interval=20)
    t1 = next((t for t in res.topics if t.topic_id == "topic_0001"), None)
    assert t1 is not None
    assert "colab starship telemetry" in t1.keywords


def test_cli_status_subcommand(capsys) -> None:
    rc = cli_main.main(["status", "--no-db"])
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["project"] == "cse445-dynamic-topic-trends"
    assert "artifacts" in parsed
    assert "database" in parsed
