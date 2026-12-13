"""Unit and artifact verification tests for src/embeddings/."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pytest

from src.config import EmbeddingsConfig as AppEmbeddingsConfig
from src.embeddings.colab_runner import ColabJobResult, ColabRunner, validate_ascii_script
from src.embeddings.sbert import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    EmbeddingCache,
    EmbeddingConfig,
    SBERTEmbedder,
    clean_text_for_embedding,
    l2_normalize,
)
from src.schemas import EmbeddedPost, PreprocessedPost


class _DeterministicMockEncoder:
    """Deterministic 384-dim encoder test double (no model download required)."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.dim = dim
        self.calls: List[List[str]] = []

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        texts = list(sentences)
        self.calls.append(texts)
        rows = []
        for text in texts:
            seed = abs(hash(text)) % (2**32 - 1)
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.dim).astype(np.float32)
            rows.append(vec)
        arr = np.vstack(rows) if rows else np.empty((0, self.dim), dtype=np.float32)
        if normalize_embeddings and len(rows) > 0:
            arr = l2_normalize(arr)
        return arr


def test_l2_normalize_unit_vectors_and_edge_cases() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(vec)
    assert normed.dtype == np.float32
    assert np.allclose(normed, np.array([0.6, 0.8], dtype=np.float32))
    assert np.isclose(np.linalg.norm(normed), 1.0)

    mat = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed_mat = l2_normalize(mat)
    assert np.isclose(np.linalg.norm(normed_mat[0]), 1.0)
    assert np.allclose(normed_mat[1], np.zeros(2, dtype=np.float32))

    empty = np.empty((0, 384), dtype=np.float32)
    assert l2_normalize(empty).shape == (0, 384)


def test_clean_text_preserves_semantic_signals() -> None:
    raw = "Breaking #AI news in /r/science! Check https://example.com/a?b=1   @OpenAI"
    cleaned = clean_text_for_embedding(raw)
    assert "#AI" in cleaned
    assert "/r/science" in cleaned
    assert "@OpenAI" in cleaned
    assert "https://example.com" not in cleaned
    assert "  " not in cleaned


def test_embedding_cache_npz_roundtrip_and_id_resolution(tmp_path: Path) -> None:
    cache = EmbeddingCache(embedding_dim=DEFAULT_EMBEDDING_DIM)
    rng = np.random.default_rng(42)
    v1 = l2_normalize(rng.standard_normal(DEFAULT_EMBEDDING_DIM))
    v2 = l2_normalize(rng.standard_normal(DEFAULT_EMBEDDING_DIM))

    cache.put("1", v1, timestamp="2026-10-20T11:15:04Z", subreddit="gaming")
    cache.put("2", v2, timestamp="", subreddit="movies")

    npz_path = tmp_path / "test_embeddings.npz"
    cache.save(npz_path)

    loaded = EmbeddingCache.load(npz_path, expected_dim=DEFAULT_EMBEDDING_DIM)
    assert len(loaded) == 2
    assert loaded.post_ids == ["1", "2"]
    assert np.allclose(loaded.get("1"), v1)
    assert np.allclose(loaded.get("reddit:1"), v1)
    assert np.allclose(loaded.get(2), v2)
    assert loaded.timestamps == ["2026-10-20T11:15:04Z", ""]
    assert loaded.subreddits == ["gaming", "movies"]

    ids, mat = loaded.get_matrix(["reddit:2", "1"])
    assert ids == ["reddit:2", "1"]
    assert mat.shape == (2, DEFAULT_EMBEDDING_DIM)
    assert np.allclose(mat[0], v2)
    assert np.allclose(mat[1], v1)


def test_embedding_cache_rejects_bad_dimensions_and_nan() -> None:
    cache = EmbeddingCache(embedding_dim=384)
    with pytest.raises(ValueError, match="dim mismatch"):
        cache.put("1", np.ones(128, dtype=np.float32))
    bad = np.ones(384, dtype=np.float32)
    bad[10] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        cache.put("1", bad)


def test_sbert_embedder_batch_incremental_and_caching(tmp_path: Path) -> None:
    encoder = _DeterministicMockEncoder(dim=384)
    app_cfg = AppEmbeddingsConfig(
        model_name=DEFAULT_MODEL_NAME,
        dimension=384,
        batch_size=16,
        normalize_embeddings=True,
        device="auto",
        cache_path=str(tmp_path / "cache.npz"),
    )
    embedder = SBERTEmbedder(config=app_cfg, backend=encoder)

    posts = [
        {"post_id": "reddit:1", "clean_text": "Mars rover discovers water ice", "timestamp": "2026-10-18T10:00:00Z", "subreddit": "space"},
        {"post_id": "reddit:2", "clean_text": "New RPG boss fight tips", "timestamp": "2026-10-18T11:00:00Z", "subreddit": "gaming"},
    ]
    records = embedder.embed_batch(posts, use_cache=True, persist_cache=True)
    assert len(records) == 2
    assert len(encoder.calls) == 1
    assert (tmp_path / "cache.npz").exists()
    for rec in records:
        assert rec.embedding.shape == (384,)
        assert rec.embedding.dtype == np.float32
        assert np.isclose(np.linalg.norm(rec.embedding), 1.0, atol=1e-5)

    # Re-embedding cached post_ids should hit cache and skip encoder
    cached_records = embedder.embed_batch(posts, use_cache=True)
    assert len(encoder.calls) == 1
    assert np.allclose(cached_records[0].embedding, records[0].embedding)

    # Incremental single-post streaming
    incoming = PreprocessedPost(
        post_id="reddit:3",
        source_id="3",
        platform="reddit",
        raw_text="James Webb telescope exoplanet atmosphere",
        clean_text="James Webb telescope exoplanet atmosphere",
        timestamp=datetime(2026, 10, 19, 12, 0, tzinfo=timezone.utc),
        metadata={"subreddit": "space"},
    )
    one = embedder.embed_one(incoming, use_cache=True)
    assert one.post_id == "reddit:3"
    assert len(encoder.calls) == 2
    assert np.isclose(np.linalg.norm(one.embedding), 1.0, atol=1e-5)

    # Schema conversion
    schemas = embedder.embed_to_schemas([incoming], use_cache=True)
    assert len(schemas) == 1
    assert isinstance(schemas[0], EmbeddedPost)
    assert schemas[0].post_id == "reddit:3"
    assert len(schemas[0].embedding) == 384


def test_colab_runner_ascii_validation_and_guaranteed_stop(tmp_path: Path) -> None:
    # Real script must be strictly ASCII
    validate_ascii_script(Path("scripts/colab_embed_posts.py"))

    # Non-ASCII script must fail validation
    bad_script = tmp_path / "bad_unicode.py"
    bad_script.write_text('print("hello \u2014 world")\n', encoding="utf-8")
    with pytest.raises(ValueError, match="ASCII-only"):
        validate_ascii_script(bad_script)

    # Simulated Colab CLI where remote exec exits 0 but prints a Python Traceback
    invoked: List[List[str]] = []

    def fake_run(cmd, capture_output=True, text=True, timeout=None, check=False):
        invoked.append(list(cmd))
        if "exec" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="Traceback (most recent call last):\nRuntimeError: boom", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    good_script = tmp_path / "ok.py"
    good_script.write_text("print('ok')\n", encoding="ascii")
    csv_file = tmp_path / "posts.csv"
    csv_file.write_text("post_id,text,timestamp,subreddit,engagement\n", encoding="ascii")

    runner = ColabRunner(colab_bin="colab", command_runner=fake_run)
    with pytest.raises(RuntimeError, match="Remote Colab script failed"):
        runner.run_embedding_job(
            session_name="test-session",
            posts_csv=csv_file,
            script_path=good_script,
            output_npz=tmp_path / "out.npz",
            output_summary=tmp_path / "summary.json",
        )

    # Ensure stop_session was STILL invoked despite failure
    assert any("stop" in cmd and "test-session" in cmd for cmd in invoked)


def test_colab_generated_embeddings_artifact() -> None:
    npz_path = Path("artifacts/posts_embeddings.npz")
    summary_path = Path("artifacts/embed_summary.json")
    if not npz_path.exists():
        pytest.skip("Colab embeddings artifact not yet downloaded")

    cache = EmbeddingCache.load(npz_path, expected_dim=384)
    assert len(cache) == 500
    ids, mat = cache.get_matrix()
    assert mat.shape == (500, 384)
    assert mat.dtype == np.float32
    assert np.all(np.isfinite(mat))
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert len(set(ids)) == 500
    assert cache.has("1")
    assert cache.has("reddit:1")
    assert cache.has("500")

    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["model_name"] == DEFAULT_MODEL_NAME
        assert summary["num_posts"] == 500
        assert summary["embedding_dim"] == 384
        assert summary["normalized"] is True
