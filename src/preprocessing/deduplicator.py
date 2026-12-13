"""Stateful post deduplicator supporting exact ID, exact text, and normalized hashes."""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import PreprocessedPost


@dataclass
class DeduplicationStats:
    total_seen: int = 0
    kept: int = 0
    duplicates_removed: int = 0
    id_duplicates: int = 0
    exact_text_duplicates: int = 0
    normalized_hash_duplicates: int = 0


class PostDeduplicator:
    """Detect and filter duplicate posts incrementally across stream batches."""

    def __init__(
        self,
        deduplicate_exact: bool = True,
        deduplicate_normalized: bool = True,
    ) -> None:
        self.deduplicate_exact = deduplicate_exact
        self.deduplicate_normalized = deduplicate_normalized
        self._seen_ids: set[str] = set()
        self._seen_exact_texts: set[str] = set()
        self._seen_hashes: set[str] = set()
        self.stats = DeduplicationStats()

    def is_duplicate(self, post: PreprocessedPost) -> bool:
        """Check whether a post duplicates an already-seen post and update state."""
        self.stats.total_seen += 1

        if post.post_id in self._seen_ids:
            self.stats.duplicates_removed += 1
            self.stats.id_duplicates += 1
            return True

        if self.deduplicate_exact and post.raw_text in self._seen_exact_texts:
            self.stats.duplicates_removed += 1
            self.stats.exact_text_duplicates += 1
            return True

        if (
            self.deduplicate_normalized
            and post.content_hash
            and post.content_hash in self._seen_hashes
        ):
            self.stats.duplicates_removed += 1
            self.stats.normalized_hash_duplicates += 1
            return True

        self._seen_ids.add(post.post_id)
        if self.deduplicate_exact:
            self._seen_exact_texts.add(post.raw_text)
        if self.deduplicate_normalized and post.content_hash:
            self._seen_hashes.add(post.content_hash)
        self.stats.kept += 1
        return False

    def deduplicate(self, posts: list[PreprocessedPost]) -> list[PreprocessedPost]:
        """Return only non-duplicate posts preserving input order."""
        return [post for post in posts if not self.is_duplicate(post)]

    def reset(self) -> None:
        """Clear all seen keys and counters."""
        self._seen_ids.clear()
        self._seen_exact_texts.clear()
        self._seen_hashes.clear()
        self.stats = DeduplicationStats()


__all__ = ["DeduplicationStats", "PostDeduplicator"]
