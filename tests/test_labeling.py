"""Unit tests for topic-scoped KeyBERT extraction and configurable LLM labeling."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

from src.config import KeyBERTConfig, LLMConfig
from src.embeddings.colab_runner import validate_ascii_script
from src.embeddings.sbert import SBERTEmbedder, l2_normalize
from src.labeling.keybert_extractor import (
    KeyBERTExtractor,
    RepresentativePost,
    load_topic_keywords_artifact,
    select_representative_posts,
)
from src.labeling.llm_labeler import (
    LLMTopicLabeler,
    compute_centroid_drift,
    compute_keyword_turnover,
)
from src.schemas import TopicLabelResult


class _SemanticMockEncoder:
    """Bag-of-concept 384-dim encoder so related phrases have high cosine similarity."""

    CONCEPTS = {
        "space": (0, ["mars", "rover", "nasa", "exoplanet", "webb", "telescope", "orbit", "lunar", "rocket", "space"]),
        "gaming": (1, ["ps5", "ps2", "game", "games", "rpg", "steam", "console", "boss", "mod", "switch", "metroid"]),
        "science": (2, ["quantum", "fusion", "crispr", "genome", "particle", "superconductor", "enzyme", "clinical"]),
    }

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        rows = []
        for s in sentences:
            low = s.lower()
            vec = np.zeros(384, dtype=np.float32)
            # Assign strong domain axes + deterministic phrase perturbation for MMR diversity
            for axis, vocab in self.CONCEPTS.values():
                hits = sum(1 for tok in vocab if tok in low)
                if hits:
                    vec[axis * 16 : (axis + 1) * 16] = float(hits)
            # Add small token-level dimensions so distinct candidates are not identical
            for tok in low.split():
                idx = 64 + (abs(hash(tok)) % 300)
                vec[idx] += 0.35
            if np.linalg.norm(vec) == 0.0:
                vec[383] = 1.0
            rows.append(vec)
        arr = np.vstack(rows)
        return l2_normalize(arr) if normalize_embeddings else arr


class _FakeHTTPResponse:
    def __init__(self, payload: Dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Dict[str, Any]:
        return self._payload


def test_keybert_strict_topic_scoping_and_noise_filtering() -> None:
    embedder = SBERTEmbedder(backend=_SemanticMockEncoder())
    extractor = KeyBERTExtractor(
        embedder=embedder,
        config=KeyBERTConfig(ngram_min=1, ngram_max=3, top_n=6, use_mmr=True, diversity=0.5, representative_posts_count=2),
        use_keybert_library=False,
    )

    # Global pool includes a noisy, high-frequency unrelated topic ("quantum fusion")
    posts_by_id = {
        "reddit:1": {
            "post_id": "reddit:1",
            "clean_text": "NASA Mars rover discovers subsurface water ice near Jezero crater",
            "timestamp": "2026-10-18T10:00:00Z",
            "subreddit": "space",
        },
        "reddit:2": {
            "post_id": "reddit:2",
            "clean_text": "James Webb telescope captures exoplanet atmosphere data for NASA",
            "timestamp": "2026-10-18T11:00:00Z",
            "subreddit": "space",
        },
        "reddit:3": {
            "post_id": "reddit:3",
            "clean_text": "Mars rover drill sample reveals organic minerals today on reddit post",
            "timestamp": "2026-10-18T12:00:00Z",
            "subreddit": "space",
        },
        "reddit:4": {
            "post_id": "reddit:4",
            "clean_text": "Quantum fusion reactor plasma breakthrough superconductor physics",
            "timestamp": "2026-10-18T13:00:00Z",
            "subreddit": "science",
        },
        "reddit:5": {
            "post_id": "reddit:5",
            "clean_text": "Quantum fusion reactor achieves net energy gain in superconductor test",
            "timestamp": "2026-10-18T14:00:00Z",
            "subreddit": "science",
        },
    }

    res = extractor.extract_topic_representation(
        topic_id="topic-space-01",
        topic_post_ids=["reddit:1", "reddit:2", "reddit:3"],
        posts_by_id=posts_by_id,
    )

    assert res.topic_id == "topic-space-01"
    assert res.post_count == 3
    assert len(res.keywords) > 0
    assert len(res.keywords) <= 6

    # Strictly scoped: NO terms or representative posts from science topic may leak in!
    joined_kw = " ".join(res.keywords).lower()
    assert "quantum" not in joined_kw
    assert "fusion" not in joined_kw
    assert "superconductor" not in joined_kw
    # Boilerplate stopwords filtered out
    assert "reddit" not in res.keywords
    assert "post" not in res.keywords
    assert "today" not in res.keywords

    # Representative posts strictly from topic_post_ids
    assert len(res.representative_posts) == 2
    assert set(res.representative_post_ids).issubset({"reddit:1", "reddit:2", "reddit:3"})
    assert res.representative_posts[0].similarity >= res.representative_posts[1].similarity


def test_select_representative_posts_orders_by_centroid_similarity() -> None:
    centroid = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    embeddings = {
        "1": l2_normalize(np.array([0.2, 0.9, 0.0, 0.0], dtype=np.float32)),
        "2": l2_normalize(np.array([0.99, 0.1, 0.0, 0.0], dtype=np.float32)),
        "3": l2_normalize(np.array([0.7, 0.7, 0.0, 0.0], dtype=np.float32)),
        "4": l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),  # NOT in topic
    }
    posts = {pid: {"text": f"Post {pid}", "subreddit": "space"} for pid in embeddings}

    reps = select_representative_posts(["1", "2", "3"], posts, embeddings, centroid=centroid, top_k=2)
    assert [r.post_id for r in reps] == ["2", "3"]
    assert "4" not in [r.post_id for r in reps]


def test_colab_keybert_script_is_ascii_and_artifact_loader_works(tmp_path: Path) -> None:
    script = Path("scripts/colab_keybert.py")
    validate_ascii_script(script)
    py_compile.compile(str(script), doraise=True)

    artifact = tmp_path / "topic_keywords.json"
    artifact.write_text(
        json.dumps(
            {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                "num_topics": 1,
                "topics": [
                    {
                        "topic_id": "t1",
                        "post_count": 4,
                        "keywords": ["mars rover", "james webb telescope"],
                        "keyword_scores": [["mars rover", 0.72], ["james webb telescope", 0.68]],
                        "representative_post_ids": ["reddit:1"],
                        "representative_posts": [
                            {
                                "post_id": "reddit:1",
                                "text": "Mars rover update",
                                "similarity": 0.91,
                                "timestamp": "2026-10-18T10:00:00Z",
                                "platform": "reddit",
                                "subreddit": "space",
                            }
                        ],
                        "scoped_post_ids": ["reddit:1", "reddit:2"],
                        "metadata": {"subreddit_distribution": {"space": 4}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_topic_keywords_artifact(artifact)
    assert "t1" in loaded
    assert loaded["t1"].keywords == ["mars rover", "james webb telescope"]
    assert loaded["t1"].representative_post_ids == ["reddit:1"]


def test_llm_labeler_fallback_structured_output_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    labeler = LLMTopicLabeler(config=LLMConfig(provider="openai_compatible", api_key=""))
    reps = [
        RepresentativePost(
            post_id="reddit:1",
            text="ChatGPT and AI coding assistants boost software development productivity",
            similarity=0.92,
            subreddit="technology",
        )
    ]
    res = labeler.label_topic(
        topic_id="t-ai-dev",
        keywords=["ai coding assistants", "software development", "chatgpt", "programming productivity"],
        representative_posts=reps,
        metadata={"post_count": 12, "subreddit_distribution": {"programming": 12}},
    )

    assert isinstance(res, TopicLabelResult)
    assert res.provider == "fallback"
    assert res.trigger_reason == "new_topic"
    assert res.cached is False
    assert res.topic_name and res.topic_name.lower() not in {"technology", "general news"}
    assert "software development" in res.description.lower() or "ai coding assistants" in res.description.lower()
    assert res.main_subject
    assert len(res.subtopics) >= 1
    assert res.representative_post_ids == ["reddit:1"]


def test_llm_labeler_trigger_guard_caching_and_persistence(tmp_path: Path) -> None:
    call_count = 0

    def fake_post(url, headers=None, json=None, timeout=30):
        nonlocal call_count
        call_count += 1
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"topic_name": "Mars Rover Water Discovery", '
                                '"description": "Discussions about NASA Mars rover water ice findings.", '
                                '"main_subject": "Mars Exploration", '
                                '"subtopics": ["Jezero Crater", "Subsurface Ice"]}'
                            )
                        }
                    }
                ]
            }
        )

    cache_file = tmp_path / "label_cache.json"
    cfg = LLMConfig(
        provider="openai_compatible",
        model="gpt-4o-mini",
        api_key="test-key-from-fixture",
        centroid_drift_threshold=0.18,
        keyword_turnover_threshold=0.50,
        min_posts_for_relabel=5,
    )
    labeler = LLMTopicLabeler(config=cfg, http_post=fake_post, cache_path=cache_file)

    c1 = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    kw1 = ["mars rover", "water ice", "jezero crater", "nasa"]
    reps = [RepresentativePost(post_id="reddit:1", text="NASA Mars rover finds ice", similarity=0.95)]

    # 1) New topic -> invokes LLM
    r1 = labeler.label_topic("t1", kw1, reps, centroid=c1, metadata={"post_count": 6})
    assert call_count == 1
    assert r1.provider == "openai_compatible"
    assert r1.topic_name == "Mars Rover Water Discovery"
    assert r1.cached is False
    assert r1.trigger_reason == "new_topic"
    assert cache_file.exists()

    # 2) Stable topic (tiny drift, same keywords) -> retains cache, ZERO new LLM calls!
    c_stable = l2_normalize(np.array([0.99, 0.05, 0.0, 0.0], dtype=np.float32))
    assert compute_centroid_drift(c1, c_stable) < 0.05
    r2 = labeler.label_topic("t1", kw1, reps, centroid=c_stable, metadata={"post_count": 7})
    assert call_count == 1
    assert r2.cached is True
    assert r2.trigger_reason == "retained"
    assert r2.topic_name == r1.topic_name

    # 3) Substantial centroid drift -> invokes LLM!
    c_drifted = l2_normalize(np.array([0.4, 0.9, 0.0, 0.0], dtype=np.float32))
    assert compute_centroid_drift(c1, c_drifted) > 0.18
    r3 = labeler.label_topic("t1", kw1, reps, centroid=c_drifted, metadata={"post_count": 10})
    assert call_count == 2
    assert r3.cached is False
    assert r3.trigger_reason == "centroid_drift"

    # 4) Substantial keyword turnover -> invokes LLM!
    kw_shifted = ["james webb", "exoplanet atmosphere", "infrared spectrum", "galaxy formation"]
    assert compute_keyword_turnover(kw1, kw_shifted) >= 0.50
    r4 = labeler.label_topic("t1", kw_shifted, reps, centroid=c_drifted, metadata={"post_count": 12})
    assert call_count == 3
    assert r4.trigger_reason == "keyword_turnover"

    # 5) Split/merge evolution event -> invokes LLM even without drift
    r5 = labeler.label_topic(
        "t1", kw_shifted, reps, centroid=c_drifted, metadata={"post_count": 12}, evolution_event="split"
    )
    assert call_count == 4
    assert r5.trigger_reason == "evolution_split"

    # 6) Reload cache on a fresh labeler instance -> retains cached label
    reloaded = LLMTopicLabeler(config=cfg, http_post=fake_post, cache_path=cache_file)
    r6 = reloaded.label_topic("t1", kw_shifted, reps, centroid=c_drifted, metadata={"post_count": 13})
    assert call_count == 4
    assert r6.cached is True


def test_llm_labeler_rejects_vague_name_and_supports_gemini_and_ollama() -> None:
    captured_prompts: List[str] = []

    def fake_gemini_post(url, json=None, timeout=30):
        assert "generativelanguage.googleapis.com" in url
        captured_prompts.append(json["contents"][0]["parts"][0]["text"])
        return _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '```json\n{"topic_name": "Technology", '
                                        '"description": "PS5 homebrew unlocks native PS2 and PS3 disc emulation.", '
                                        '"main_subject": "PS5 Console Homebrew", '
                                        '"subtopics": ["PS2 Disc Support", "4K Upscaling"]}\n```'
                                    )
                                }
                            ]
                        }
                    }
                ]
            }
        )

    gemini_labeler = LLMTopicLabeler(
        config=LLMConfig(provider="gemini", model="gemini-2.0-flash", api_key="fake-gemini-key"),
        http_post=fake_gemini_post,
    )
    res = gemini_labeler.label_topic(
        topic_id="t-ps5",
        keywords=["ps5 homebrew", "ps2 disc support", "4k upscaling"],
        representative_posts=[
            RepresentativePost(post_id="reddit:22", text="PS5 hack delivers native PS2 disc support", similarity=0.94, subreddit="gaming")
        ],
        metadata={"post_count": 8, "subreddit_distribution": {"gaming": 8}},
    )
    assert res.provider == "gemini"
    # Vague "Technology" rejected and replaced with grounded specific name!
    assert res.topic_name.lower() != "technology"
    assert "ps5" in res.topic_name.lower() or "ps2" in res.topic_name.lower()
    assert "ps5 homebrew" in captured_prompts[0].lower()
    assert "PS5 hack delivers native PS2 disc support" in captured_prompts[0]

    # Ollama provider with simulated failure falls back cleanly
    def failing_post(url, **kwargs):
        raise ConnectionError("Ollama server offline")

    ollama_labeler = LLMTopicLabeler(
        config=LLMConfig(provider="ollama", model="llama3.2"),
        http_post=failing_post,
    )
    fallback_res = ollama_labeler.label_topic(
        topic_id="t-sports",
        keywords=["champions league", "penalty shootout", "goalkeeper"],
        representative_posts=["Incredible penalty shootout win in Champions League quarterfinal"],
        metadata={"post_count": 5, "subreddit_distribution": {"sports": 5}},
    )
    assert fallback_res.provider == "fallback"
    assert "Champions League" in fallback_res.topic_name


def test_colab_generated_topic_keywords_artifact() -> None:
    kw_path = Path("artifacts/topic_keywords.json")
    assign_path = Path("artifacts/topic_assignments.json")
    if not kw_path.exists():
        pytest.skip("Colab topic_keywords.json artifact not yet downloaded")

    raw = json.loads(kw_path.read_text(encoding="utf-8"))
    assert raw["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert raw["cuda_available"] is True
    assert "T4" in raw["gpu_name"]
    assert raw["use_mmr"] is True
    assert raw["num_topics"] == 12

    loaded = load_topic_keywords_artifact(kw_path)
    assert len(loaded) == 12

    if assign_path.exists():
        assign = json.loads(assign_path.read_text(encoding="utf-8"))
        assign_map = {t["topic_id"]: set(t["post_ids"]) for t in assign["topics"]}
        assert set(loaded.keys()) == set(assign_map.keys())
        for tid, kb_res in loaded.items():
            assert kb_res.post_count == len(assign_map[tid])
            assert len(kb_res.keywords) > 0
            assert len(kb_res.representative_post_ids) > 0
            # Strict scoping: every representative post belongs strictly to that topic
            assert set(kb_res.representative_post_ids).issubset(assign_map[tid])

    # Grounded labeler generates valid non-vague structured labels for all 12 real topics
    labeler = LLMTopicLabeler(config=LLMConfig(provider="fallback"))
    for tid, kb_res in loaded.items():
        lbl = labeler.label_from_keybert_result(kb_res)
        assert isinstance(lbl, TopicLabelResult)
        assert lbl.topic_id == tid
        assert lbl.topic_name
        assert lbl.description
        assert lbl.main_subject

