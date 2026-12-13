"""Preprocessing package: extensible loaders, text cleaning, timestamp handling, deduplication."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.config import PreprocessingConfig
from src.preprocessing.cleaner import (
    clean_post_text,
    compute_content_hash,
    extract_hashtags,
    resolve_timestamps,
)
from src.preprocessing.deduplicator import DeduplicationStats, PostDeduplicator
from src.preprocessing.loader import (
    BaseDataSource,
    CSVLoader,
    make_global_post_id,
    parse_timestamp,
)
from src.schemas import PostRecord, PreprocessedPost


@dataclass
class PreprocessingStats:
    input_count: int = 0
    output_count: int = 0
    imputed_timestamps: int = 0
    dropped_timestamps: int = 0
    dropped_short_text: int = 0
    duplicates_removed: int = 0


class PreprocessingPipeline:
    """End-to-end preprocessing pipeline converting PostRecord -> PreprocessedPost."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()
        self.deduplicator = PostDeduplicator(
            deduplicate_exact=self.config.deduplicate_exact,
            deduplicate_normalized=self.config.deduplicate_normalized,
        )
        self.last_stats = PreprocessingStats()

    def process(
        self,
        records: Iterable[PostRecord],
        sort_chronologically: bool = True,
    ) -> list[PreprocessedPost]:
        """Clean, validate timestamps, filter short texts, and deduplicate records."""
        record_list = list(records)
        stats = PreprocessingStats(input_count=len(record_list))

        resolved, dropped_ts = resolve_timestamps(
            record_list,
            policy=self.config.missing_timestamp_policy,
        )
        stats.dropped_timestamps = dropped_ts

        cleaned_posts: list[PreprocessedPost] = []
        for rec, utc_ts, was_imputed in resolved:
            if was_imputed:
                stats.imputed_timestamps += 1

            clean_text, hashtags = clean_post_text(rec.raw_text, self.config)
            if len(clean_text) < self.config.min_text_length:
                stats.dropped_short_text += 1
                continue

            post_id = make_global_post_id(rec.platform, rec.source_id)
            content_hash = compute_content_hash(clean_text)

            metadata = dict(rec.metadata)
            if was_imputed:
                metadata["timestamp_imputed"] = True
                if rec.raw_timestamp is not None:
                    metadata["raw_timestamp"] = rec.raw_timestamp

            cleaned_posts.append(
                PreprocessedPost(
                    post_id=post_id,
                    source_id=rec.source_id,
                    platform=rec.platform,
                    raw_text=rec.raw_text,
                    clean_text=clean_text,
                    timestamp=utc_ts,
                    timestamp_imputed=was_imputed,
                    content_hash=content_hash,
                    hashtags=hashtags,
                    metadata=metadata,
                )
            )

        prev_dups = self.deduplicator.stats.duplicates_removed
        unique_posts = self.deduplicator.deduplicate(cleaned_posts)
        stats.duplicates_removed = self.deduplicator.stats.duplicates_removed - prev_dups

        if sort_chronologically:
            unique_posts.sort(key=lambda p: (p.timestamp, p.post_id))

        stats.output_count = len(unique_posts)
        self.last_stats = stats
        return unique_posts

    def process_csv(
        self,
        csv_path: str | Path,
        sort_chronologically: bool = True,
    ) -> list[PreprocessedPost]:
        """Convenience helper to load and preprocess a CSV dataset."""
        loader = CSVLoader(
            csv_path=csv_path,
            default_platform=self.config.default_platform,
        )
        return self.process(loader.load(), sort_chronologically=sort_chronologically)


__all__ = [
    "BaseDataSource",
    "CSVLoader",
    "DeduplicationStats",
    "PostDeduplicator",
    "PreprocessingPipeline",
    "PreprocessingStats",
    "clean_post_text",
    "compute_content_hash",
    "extract_hashtags",
    "make_global_post_id",
    "parse_timestamp",
    "resolve_timestamps",
]
