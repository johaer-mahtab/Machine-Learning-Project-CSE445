"""Unit and dataset tests for the preprocessing module."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.config import PreprocessingConfig
from src.preprocessing import (
    BaseDataSource,
    CSVLoader,
    PostDeduplicator,
    PreprocessingPipeline,
    clean_post_text,
    make_global_post_id,
    parse_timestamp,
)
from src.schemas import PostRecord

DATA_CSV = Path(__file__).resolve().parent.parent / "data" / "posts.csv"


class _DummyYouTubeSource(BaseDataSource):
    """Verify the extensible BaseDataSource adapter pattern."""

    @property
    def platform(self) -> str:
        return "youtube"

    def load(self):
        yield PostRecord(
            source_id="yt_100",
            platform=self.platform,
            raw_text="NASA Artemis II Launch #SpaceNews https://example.com/live",
            timestamp=datetime(2026, 10, 21, 14, 0, tzinfo=timezone.utc),
            metadata={"channel": "NASA"},
        )


def test_global_post_id_is_deterministic_and_idempotent():
    assert make_global_post_id("Reddit", "42") == "reddit:42"
    assert make_global_post_id("reddit", "reddit:42") == "reddit:42"
    assert make_global_post_id("youtube", "abc") == "youtube:abc"


def test_text_cleaning_preserves_raw_hashtags_and_entities():
    raw = "Breaking: OpenAI &amp; NASA launch #AI4Space mission! Check https://nasa.gov/artemis  "
    clean, hashtags = clean_post_text(raw)

    assert raw.startswith("Breaking: OpenAI &amp;")  # raw text untouched
    assert "OpenAI" in clean
    assert "NASA" in clean
    assert "#AI4Space" in clean
    assert "https://nasa.gov" not in clean
    assert hashtags == ["#AI4Space"]


def test_parse_timestamp_handles_valid_and_invalid_inputs():
    dt = parse_timestamp("2026-10-20T11:15:04.117Z")
    assert dt is not None
    assert dt.tzinfo == timezone.utc
    assert dt.year == 2026 and dt.month == 10 and dt.day == 20

    assert parse_timestamp("") is None
    assert parse_timestamp("NaN") is None
    assert parse_timestamp("not-a-timestamp") is None
    assert parse_timestamp(None) is None


def test_missing_and_invalid_timestamp_policies():
    records = [
        PostRecord(
            source_id="1",
            platform="reddit",
            raw_text="First valid post about SpaceX Starship",
            timestamp=datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc),
        ),
        PostRecord(
            source_id="2",
            platform="reddit",
            raw_text="Post with missing timestamp about Mars Rover",
            timestamp=None,
            raw_timestamp="",
        ),
        PostRecord(
            source_id="3",
            platform="reddit",
            raw_text="Post with invalid timestamp about JWST telescope",
            timestamp=None,
            raw_timestamp="invalid-date",
        ),
        PostRecord(
            source_id="4",
            platform="reddit",
            raw_text="Later valid post about Europa Clipper",
            timestamp=datetime(2026, 10, 3, 10, 0, tzinfo=timezone.utc),
        ),
    ]

    # impute_median keeps all 4 and sets timestamp_imputed=True on the 2 missing ones
    pipe_impute = PreprocessingPipeline(
        PreprocessingConfig(missing_timestamp_policy="impute_median")
    )
    out = pipe_impute.process(records)
    assert len(out) == 4
    assert pipe_impute.last_stats.imputed_timestamps == 2
    assert pipe_impute.last_stats.dropped_timestamps == 0
    imputed = [p for p in out if p.timestamp_imputed]
    assert len(imputed) == 2
    assert all(p.timestamp == datetime(2026, 10, 2, 10, 0, tzinfo=timezone.utc) for p in imputed)

    # drop policy drops the 2 missing ones cleanly without crashing
    pipe_drop = PreprocessingPipeline(
        PreprocessingConfig(missing_timestamp_policy="drop")
    )
    out_drop = pipe_drop.process(records)
    assert len(out_drop) == 2
    assert pipe_drop.last_stats.dropped_timestamps == 2


def test_deduplication_exact_normalized_and_id():
    ts = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
    records = [
        PostRecord(source_id="1", platform="reddit", raw_text="Hello World! #AI", timestamp=ts),
        # Duplicate post_id
        PostRecord(source_id="1", platform="reddit", raw_text="Different text same id", timestamp=ts),
        # Exact duplicate text with different source_id
        PostRecord(source_id="2", platform="reddit", raw_text="Hello World! #AI", timestamp=ts),
        # Normalized duplicate (casing + punctuation difference)
        PostRecord(source_id="3", platform="reddit", raw_text="hello world #ai!!!", timestamp=ts),
        # Distinct post
        PostRecord(source_id="4", platform="reddit", raw_text="Distinct gaming news update", timestamp=ts),
    ]

    pipe = PreprocessingPipeline()
    out = pipe.process(records)
    assert len(out) == 2
    assert [p.post_id for p in out] == ["reddit:1", "reddit:4"]
    assert pipe.last_stats.duplicates_removed == 3
    assert pipe.deduplicator.stats.id_duplicates == 1
    assert pipe.deduplicator.stats.exact_text_duplicates == 1
    assert pipe.deduplicator.stats.normalized_hash_duplicates == 1


def test_extensible_adapter_interface():
    src = _DummyYouTubeSource()
    pipe = PreprocessingPipeline()
    posts = pipe.process(src.load_all())
    assert len(posts) == 1
    assert posts[0].post_id == "youtube:yt_100"
    assert posts[0].platform == "youtube"
    assert posts[0].hashtags == ["#SpaceNews"]
    assert "https://example.com" not in posts[0].clean_text
    assert "https://example.com" in posts[0].raw_text


def test_real_posts_csv_end_to_end():
    assert DATA_CSV.exists(), f"Expected dataset at {DATA_CSV}"

    loader = CSVLoader(DATA_CSV, default_platform="reddit")
    raw_records = loader.load_all()
    assert len(raw_records) == 500
    assert all(r.platform == "reddit" for r in raw_records)

    pipe = PreprocessingPipeline(
        PreprocessingConfig(missing_timestamp_policy="impute_median")
    )
    processed = pipe.process(raw_records, sort_chronologically=True)

    # All 500 unique posts survive with median timestamp imputation for the 2 NaN rows
    assert len(processed) == 500
    assert pipe.last_stats.imputed_timestamps == 2
    assert pipe.last_stats.duplicates_removed == 0

    # Unique global IDs, preserved raw_text, non-empty clean_text, sorted UTC timestamps
    post_ids = [p.post_id for p in processed]
    assert len(set(post_ids)) == 500
    assert all(pid.startswith("reddit:") for pid in post_ids)
    assert all(p.raw_text and p.clean_text for p in processed)
    assert all(p.timestamp.tzinfo == timezone.utc for p in processed)
    assert processed == sorted(processed, key=lambda p: (p.timestamp, p.post_id))

    # Subreddit and engagement metadata preserved
    subreddits = {p.metadata.get("subreddit") for p in processed}
    assert subreddits == {"gaming", "movies", "science", "space", "sports"}
    assert all(isinstance(p.metadata.get("engagement"), int) for p in processed)
