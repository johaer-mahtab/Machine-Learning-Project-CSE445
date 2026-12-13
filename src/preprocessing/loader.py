"""Extensible data source adapter interface and CSV dataset loader."""

from __future__ import annotations

import csv
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from src.schemas import PostRecord

logger = logging.getLogger(__name__)


def make_global_post_id(platform: str, source_id: str) -> str:
    """Create a deterministic, globally unique post_id across platforms."""
    plat = platform.strip().lower() or "unknown"
    src = str(source_id).strip()
    prefix = f"{plat}:"
    if src.lower().startswith(prefix):
        return f"{plat}:{src[len(prefix):]}"
    return f"{plat}:{src}"


def parse_timestamp(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 or common timestamp string into a UTC datetime.

    Returns None on missing, blank, NaN, or invalid timestamp strings without raising.
    """
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "null", "nat"}:
        return None

    # Handle trailing 'Z' explicitly for broad Python/ISO compatibility
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    # Fallback common formats
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d",
        "%m/%d/%Y %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    # Numeric Unix epoch seconds (or milliseconds)
    try:
        epoch = float(raw)
        if epoch > 1e12:
            epoch /= 1000.0
        if 946684800 <= epoch <= 4102444800:  # 2000-01-01 to 2100-01-01
            return datetime.fromtimestamp(epoch, tz=timezone.utc)
    except (ValueError, OSError, OverflowError):
        pass

    return None


class BaseDataSource(ABC):
    """Abstract adapter interface for social media post sources.

    Future live adapters (Reddit API, YouTube Data API, X API, etc.) implement
    this interface so downstream preprocessing, embeddings, and clustering remain
    completely decoupled from platform specifics.
    """

    @property
    @abstractmethod
    def platform(self) -> str:
        """Default platform identifier for records produced by this source."""

    @abstractmethod
    def load(self) -> Iterator[PostRecord]:
        """Yield raw PostRecord items from the source."""

    def load_all(self) -> list[PostRecord]:
        """Materialize all PostRecord items into a list."""
        return list(self.load())


class CSVLoader(BaseDataSource):
    """Dataset loader for CSV files such as `data/posts.csv`."""

    def __init__(
        self,
        csv_path: str | Path,
        default_platform: str = "reddit",
        id_column: str = "post_id",
        text_column: str = "text",
        timestamp_column: str = "timestamp",
        platform_column: str = "platform",
        encoding: str = "utf-8-sig",
    ) -> None:
        self.csv_path = Path(csv_path)
        self._default_platform = default_platform.strip().lower() or "reddit"
        self.id_column = id_column
        self.text_column = text_column
        self.timestamp_column = timestamp_column
        self.platform_column = platform_column
        self.encoding = encoding

    @property
    def platform(self) -> str:
        return self._default_platform

    def load(self) -> Iterator[PostRecord]:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV dataset not found: {self.csv_path}")

        core_cols = {
            self.id_column,
            self.text_column,
            self.timestamp_column,
            self.platform_column,
        }

        with self.csv_path.open("r", encoding=self.encoding, newline="") as fh:
            reader = csv.DictReader(fh)
            for row_idx, row in enumerate(reader, start=1):
                raw_id = (row.get(self.id_column) or "").strip()
                source_id = raw_id if raw_id else f"row_{row_idx}"
                raw_text = row.get(self.text_column)
                if raw_text is None:
                    raw_text = ""

                row_platform = (row.get(self.platform_column) or "").strip().lower()
                platform = row_platform if row_platform else self._default_platform

                raw_ts = row.get(self.timestamp_column)
                parsed_ts = parse_timestamp(raw_ts)

                metadata: dict[str, object] = {}
                for col, val in row.items():
                    if col is None or col in core_cols:
                        continue
                    if col == "engagement" and val is not None and str(val).strip() != "":
                        try:
                            metadata[col] = int(float(val))
                        except ValueError:
                            metadata[col] = val
                    else:
                        metadata[col] = val

                yield PostRecord(
                    source_id=source_id,
                    platform=platform,
                    raw_text=str(raw_text),
                    timestamp=parsed_ts,
                    raw_timestamp=str(raw_ts) if raw_ts not in (None, "") else None,
                    metadata=metadata,
                )


__all__ = [
    "BaseDataSource",
    "CSVLoader",
    "make_global_post_id",
    "parse_timestamp",
]
