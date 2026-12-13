"""Text normalization, entity/hashtag preservation, and timestamp resolution."""

from __future__ import annotations

import hashlib
import html
import logging
import re
import unicodedata
from datetime import datetime, timezone
from statistics import median
from typing import Optional

from src.config import PreprocessingConfig
from src.schemas import PostRecord

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"(?<!\w)(#[A-Za-z0-9_]+)")
_MENTION_RE = re.compile(r"(?<!\w)(@[A-Za-z0-9_]+)")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_NORM_PUNCT_RE = re.compile(r"[^\w\s#]")

_SMART_PUNCT_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def extract_hashtags(text: str) -> list[str]:
    """Extract unique hashtags in order of appearance."""
    seen: set[str] = set()
    tags: list[str] = []
    for match in _HASHTAG_RE.findall(text):
        key = match.lower()
        if key not in seen:
            seen.add(key)
            tags.append(match)
    return tags


def clean_post_text(
    raw_text: str,
    config: Optional[PreprocessingConfig] = None,
) -> tuple[str, list[str]]:
    """Clean post text while preserving hashtags, named entities, and semantic signals.

    Returns:
        (clean_text, extracted_hashtags)
    """
    cfg = config or PreprocessingConfig()
    text = raw_text or ""

    # Decode HTML entities and normalize Unicode compatibility forms
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_SMART_PUNCT_TABLE)
    text = _CONTROL_CHARS_RE.sub(" ", text)

    # Extract hashtags before any transformations
    hashtags = extract_hashtags(text)

    if cfg.strip_urls:
        text = _URL_RE.sub(" ", text)

    if not cfg.preserve_hashtags:
        text = _HASHTAG_RE.sub(" ", text)

    if not cfg.preserve_mentions:
        text = _MENTION_RE.sub(" ", text)

    # Collapse excessive whitespace while preserving sentence casing & named entities
    text = _WHITESPACE_RE.sub(" ", text).strip()

    if cfg.lowercase_clean_text:
        text = text.lower()

    if cfg.max_text_length > 0 and len(text) > cfg.max_text_length:
        text = text[: cfg.max_text_length].rstrip()

    return text, hashtags


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash over normalized text for deduplication."""
    normalized = text.lower()
    normalized = _NORM_PUNCT_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def resolve_timestamps(
    records: list[PostRecord],
    policy: str = "impute_median",
    fallback_now: Optional[datetime] = None,
) -> tuple[list[tuple[PostRecord, datetime, bool]], int]:
    """Validate and resolve missing or invalid timestamps gracefully.

    Policies:
        - `impute_median`: fill missing timestamps with the batch median UTC timestamp.
        - `impute_prev`: carry forward the last valid timestamp (or first valid/fallback).
        - `impute_now`: fill missing timestamps with current UTC time.
        - `drop`: discard records lacking a valid timestamp.

    Returns:
        (resolved_records, dropped_count) where each item is (record, utc_datetime, was_imputed).
    """
    now_utc = (fallback_now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    valid_epochs = [r.timestamp.timestamp() for r in records if r.timestamp is not None]

    median_dt = (
        datetime.fromtimestamp(median(valid_epochs), tz=timezone.utc)
        if valid_epochs
        else now_utc
    )
    first_valid_dt = (
        datetime.fromtimestamp(valid_epochs[0], tz=timezone.utc)
        if valid_epochs
        else now_utc
    )

    resolved: list[tuple[PostRecord, datetime, bool]] = []
    dropped = 0
    last_valid_dt = first_valid_dt

    for rec in records:
        if rec.timestamp is not None:
            ts = rec.timestamp.astimezone(timezone.utc)
            last_valid_dt = ts
            resolved.append((rec, ts, False))
            continue

        if policy == "drop":
            dropped += 1
            logger.warning(
                "Dropping post source_id=%s platform=%s due to missing/invalid timestamp (%r)",
                rec.source_id,
                rec.platform,
                rec.raw_timestamp,
            )
            continue

        if policy == "impute_prev":
            imputed_ts = last_valid_dt
        elif policy == "impute_now":
            imputed_ts = now_utc
        else:
            imputed_ts = median_dt

        logger.warning(
            "Imputed missing/invalid timestamp for source_id=%s platform=%s (raw=%r) using policy=%s -> %s",
            rec.source_id,
            rec.platform,
            rec.raw_timestamp,
            policy,
            imputed_ts.isoformat(),
        )
        resolved.append((rec, imputed_ts, True))

    return resolved, dropped


__all__ = [
    "extract_hashtags",
    "clean_post_text",
    "compute_content_hash",
    "resolve_timestamps",
]
