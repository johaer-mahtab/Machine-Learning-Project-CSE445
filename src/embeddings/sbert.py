"""Sentence-BERT (SBERT) semantic embedding module with disk/npz caching.

Supports:
- Configurable SBERT model (default: ``sentence-transformers/all-MiniLM-L6-v2``, 384-dim).
- Batch embedding generation for historical datasets and evaluation backfills.
- Incremental single-post embedding for streaming ingestion.
- Strict 1-to-1 ``post_id`` traceability and L2-normalized float32 embeddings.
- Disk/NPZ cache loading and persistence compatible with Colab GPU artifacts.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from src.config import EmbeddingsConfig as AppEmbeddingsConfig
from src.schemas import EmbeddedPost

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class _EncoderBackend(Protocol):
    """Minimal protocol satisfied by SentenceTransformer and test doubles."""

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        ...


@dataclass
class EmbeddingConfig:
    """Configuration for SBERT embedding generation and caching."""

    model_name: str = DEFAULT_MODEL_NAME
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    batch_size: int = 64
    device: Optional[str] = None
    normalize_embeddings: bool = True
    cache_path: Optional[str] = None
    show_progress_bar: bool = False

    @classmethod
    def from_app_config(cls, cfg: AppEmbeddingsConfig) -> "EmbeddingConfig":
        """Build an EmbeddingConfig from src.config.EmbeddingsConfig."""
        device = None if not cfg.device or cfg.device == "auto" else cfg.device
        return cls(
            model_name=cfg.model_name,
            embedding_dim=cfg.dimension,
            batch_size=cfg.batch_size,
            device=device,
            normalize_embeddings=cfg.normalize_embeddings,
            cache_path=cfg.cache_path,
        )

    @classmethod
    def from_mapping(cls, data: Dict[str, Any]) -> "EmbeddingConfig":
        """Build an EmbeddingConfig from a dict or nested config section."""
        section = data.get("embeddings", data) if isinstance(data, dict) else {}
        raw_device = section.get("device")
        device = None if not raw_device or raw_device == "auto" else str(raw_device)
        return cls(
            model_name=str(section.get("model_name", DEFAULT_MODEL_NAME)),
            embedding_dim=int(section.get("embedding_dim", section.get("dimension", DEFAULT_EMBEDDING_DIM))),
            batch_size=int(section.get("batch_size", 64)),
            device=device,
            normalize_embeddings=bool(section.get("normalize_embeddings", True)),
            cache_path=section.get("cache_path"),
            show_progress_bar=bool(section.get("show_progress_bar", False)),
        )


@dataclass(frozen=True)
class EmbeddingRecord:
    """Single post embedding with exact 1-to-1 post_id traceability."""

    post_id: str
    embedding: np.ndarray
    timestamp: str = ""
    subreddit: str = ""
    model_name: str = DEFAULT_MODEL_NAME
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_embedded_post(self, platform: str = "reddit") -> EmbeddedPost:
        """Convert to canonical src.schemas.EmbeddedPost."""
        ts: datetime
        if self.timestamp:
            try:
                ts = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
            except ValueError:
                ts = datetime.now(timezone.utc)
        else:
            ts = datetime.now(timezone.utc)
        meta = dict(self.metadata)
        if self.subreddit and "subreddit" not in meta:
            meta["subreddit"] = self.subreddit
        return EmbeddedPost(
            post_id=self.post_id,
            timestamp=ts,
            embedding=self.embedding.astype(np.float32),
            model_name=self.model_name,
            platform=platform,
            metadata=meta,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "post_id": self.post_id,
            "timestamp": self.timestamp,
            "subreddit": self.subreddit,
            "model_name": self.model_name,
            "embedding": self.embedding.astype(np.float32).tolist(),
            "metadata": dict(self.metadata),
        }


def clean_text_for_embedding(text: Optional[str]) -> str:
    """Normalize text while preserving hashtags, subreddit tags, and entities."""
    if text is None:
        return ""
    cleaned = str(text)
    cleaned = _CTRL_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D or 2D array into float32 unit vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm > eps:
            return (arr / norm).astype(np.float32)
        return arr.astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def _canonical_post_id(post_id: Any) -> str:
    return str(post_id).strip()


def _extract_post_fields(post: Any) -> Tuple[str, str, str, str]:
    """Extract (post_id, text, timestamp, subreddit) from dict or dataclass/Pydantic object."""
    if isinstance(post, dict):
        pid = _canonical_post_id(post["post_id"])
        text = post.get("clean_text") or post.get("text") or post.get("raw_text") or ""
        ts = post.get("timestamp")
        subreddit = post.get("subreddit") or (post.get("metadata") or {}).get("subreddit", "")
    else:
        pid = _canonical_post_id(getattr(post, "post_id"))
        text = (
            getattr(post, "clean_text", None)
            or getattr(post, "text", None)
            or getattr(post, "raw_text", None)
            or ""
        )
        ts = getattr(post, "timestamp", None)
        subreddit = getattr(post, "subreddit", None)
        if not subreddit:
            meta = getattr(post, "metadata", None)
            if isinstance(meta, dict):
                subreddit = meta.get("subreddit", "")
    ts_str = "" if ts is None else str(ts)
    return pid, str(text), ts_str, "" if subreddit is None else str(subreddit)


class EmbeddingCache:
    """In-memory and NPZ-backed embedding store preserving 1-to-1 post_id alignment.

    NPZ format (``allow_pickle=False`` compatible):
    - ``post_ids``: 1D Unicode string array of shape ``(N,)``
    - ``embeddings``: 2D ``float32`` array of shape ``(N, embedding_dim)``
    - ``timestamps``: 1D Unicode string array of shape ``(N,)``
    - ``subreddits``: 1D Unicode string array of shape ``(N,)``
    """

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.embedding_dim = int(embedding_dim)
        self._order: List[str] = []
        self._vectors: Dict[str, np.ndarray] = {}
        self._timestamps: Dict[str, str] = {}
        self._subreddits: Dict[str, str] = {}
        self._suffix_index: Dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._order)

    def _resolve_key(self, post_id: Any) -> Optional[str]:
        pid = _canonical_post_id(post_id)
        if pid in self._vectors:
            return pid
        # Support resolving namespaced IDs like "reddit:42" <-> "42"
        if ":" in pid:
            suffix = pid.split(":")[-1]
            if suffix in self._vectors:
                return suffix
        elif pid in self._suffix_index:
            return self._suffix_index[pid]
        return None

    def has(self, post_id: Any) -> bool:
        return self._resolve_key(post_id) is not None

    def put(
        self,
        post_id: Any,
        embedding: np.ndarray,
        timestamp: str = "",
        subreddit: str = "",
    ) -> None:
        pid = _canonical_post_id(post_id)
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Embedding dim mismatch for post_id={pid}: "
                f"expected {self.embedding_dim}, got {vec.shape[0]}"
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Non-finite values in embedding for post_id={pid}")
        if pid not in self._vectors:
            self._order.append(pid)
        self._vectors[pid] = vec.copy()
        self._timestamps[pid] = "" if timestamp is None else str(timestamp)
        self._subreddits[pid] = "" if subreddit is None else str(subreddit)
        if ":" in pid:
            suffix = pid.split(":")[-1]
            self._suffix_index.setdefault(suffix, pid)

    def get(self, post_id: Any) -> Optional[np.ndarray]:
        key = self._resolve_key(post_id)
        if key is None:
            return None
        return self._vectors[key].copy()

    def get_record(self, post_id: Any, model_name: str = DEFAULT_MODEL_NAME) -> Optional[EmbeddingRecord]:
        key = self._resolve_key(post_id)
        if key is None:
            return None
        return EmbeddingRecord(
            post_id=_canonical_post_id(post_id),
            embedding=self._vectors[key].copy(),
            timestamp=self._timestamps.get(key, ""),
            subreddit=self._subreddits.get(key, ""),
            model_name=model_name,
        )

    def get_matrix(self, post_ids: Optional[Sequence[Any]] = None) -> Tuple[List[str], np.ndarray]:
        """Return aligned (post_ids, embeddings[N, D]) matrix."""
        ids = list(self._order) if post_ids is None else [_canonical_post_id(p) for p in post_ids]
        if not ids:
            return [], np.empty((0, self.embedding_dim), dtype=np.float32)
        rows = []
        for pid in ids:
            vec = self.get(pid)
            if vec is None:
                raise KeyError(f"post_id={pid!r} not found in EmbeddingCache")
            rows.append(vec)
        return ids, np.vstack(rows).astype(np.float32)

    @property
    def post_ids(self) -> List[str]:
        return list(self._order)

    @property
    def timestamps(self) -> List[str]:
        return [self._timestamps.get(pid, "") for pid in self._order]

    @property
    def subreddits(self) -> List[str]:
        return [self._subreddits.get(pid, "") for pid in self._order]

    def save(self, path: Union[str, Path]) -> Path:
        """Persist cache to an uncompressed NPZ file (allow_pickle=False safe)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._order:
            embeddings = np.vstack([self._vectors[pid] for pid in self._order]).astype(np.float32)
        else:
            embeddings = np.empty((0, self.embedding_dim), dtype=np.float32)
        np.savez(
            target,
            post_ids=np.asarray(self._order, dtype=np.str_),
            embeddings=embeddings,
            timestamps=np.asarray(self.timestamps, dtype=np.str_),
            subreddits=np.asarray(self.subreddits, dtype=np.str_),
        )
        return target

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        expected_dim: Optional[int] = DEFAULT_EMBEDDING_DIM,
    ) -> "EmbeddingCache":
        """Load embeddings from an NPZ file and verify shapes and alignment."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Embedding cache not found: {source}")
        with np.load(source, allow_pickle=False) as data:
            required = {"post_ids", "embeddings"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"NPZ archive {source} missing required keys: {sorted(missing)}")
            post_ids = data["post_ids"]
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            timestamps = data["timestamps"] if "timestamps" in data.files else [""] * len(post_ids)
            subreddits = data["subreddits"] if "subreddits" in data.files else [""] * len(post_ids)

        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {embeddings.shape}")
        if len(post_ids) != embeddings.shape[0]:
            raise ValueError(
                f"Alignment mismatch: {len(post_ids)} post_ids vs {embeddings.shape[0]} embeddings"
            )
        dim = int(embeddings.shape[1])
        if expected_dim is not None and dim != expected_dim:
            raise ValueError(f"Expected embedding dim {expected_dim}, got {dim}")

        cache = cls(embedding_dim=dim)
        for idx in range(len(post_ids)):
            cache.put(
                post_id=str(post_ids[idx]),
                embedding=embeddings[idx],
                timestamp=str(timestamps[idx]),
                subreddit=str(subreddits[idx]),
            )
        return cache


class SBERTEmbedder:
    """Configurable Sentence-BERT embedder with batch, incremental, and cache interfaces."""

    def __init__(
        self,
        config: Optional[Union[EmbeddingConfig, AppEmbeddingsConfig]] = None,
        cache: Optional[EmbeddingCache] = None,
        backend: Optional[_EncoderBackend] = None,
        model_loader: Optional[Callable[[str, Optional[str]], _EncoderBackend]] = None,
    ) -> None:
        if isinstance(config, AppEmbeddingsConfig):
            self.config = EmbeddingConfig.from_app_config(config)
        else:
            self.config = config or EmbeddingConfig()
        self._backend = backend
        self._model_loader = model_loader
        if cache is not None:
            self.cache = cache
        elif self.config.cache_path and Path(self.config.cache_path).exists():
            self.cache = EmbeddingCache.load(
                self.config.cache_path,
                expected_dim=self.config.embedding_dim,
            )
        else:
            self.cache = EmbeddingCache(embedding_dim=self.config.embedding_dim)

    @property
    def model_name(self) -> str:
        return self.config.model_name

    @property
    def embedding_dim(self) -> int:
        return self.config.embedding_dim

    def _resolve_device(self) -> str:
        if self.config.device and self.config.device != "auto":
            return self.config.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _get_backend(self) -> _EncoderBackend:
        if self._backend is None:
            device = self._resolve_device()
            if self._model_loader is not None:
                self._backend = self._model_loader(self.config.model_name, device)
            else:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "Loading SentenceTransformer model=%s on device=%s",
                    self.config.model_name,
                    device,
                )
                self._backend = SentenceTransformer(self.config.model_name, device=device)
        return self._backend

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
        clean: bool = False,
    ) -> np.ndarray:
        """Encode a sequence of texts into float32 (N, embedding_dim) vectors."""
        if not texts:
            return np.empty((0, self.config.embedding_dim), dtype=np.float32)

        prepared = [clean_text_for_embedding(t) if clean else str(t) for t in texts]
        backend = self._get_backend()
        raw = backend.encode(
            prepared,
            batch_size=batch_size or self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=self.config.show_progress_bar,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (len(prepared), self.config.embedding_dim):
            raise ValueError(
                f"Unexpected embedding shape {arr.shape}, "
                f"expected ({len(prepared)}, {self.config.embedding_dim})"
            )
        if self.config.normalize_embeddings:
            arr = l2_normalize(arr)
        return arr

    def embed_batch(
        self,
        posts: Sequence[Any],
        use_cache: bool = True,
        clean: bool = False,
        persist_cache: bool = False,
    ) -> List[EmbeddingRecord]:
        """Generate or retrieve embeddings for a batch of posts preserving 1-to-1 order."""
        extracted = [_extract_post_fields(post) for post in posts]
        if not extracted:
            return []

        missing_indices: List[int] = []
        missing_texts: List[str] = []
        vectors: List[Optional[np.ndarray]] = [None] * len(extracted)

        for idx, (pid, text, _ts, _sub) in enumerate(extracted):
            cached = self.cache.get(pid) if use_cache else None
            if cached is not None:
                vectors[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            computed = self.embed_texts(missing_texts, clean=clean)
            for out_idx, vec in zip(missing_indices, computed):
                pid, _text, ts, sub = extracted[out_idx]
                vectors[out_idx] = vec
                if use_cache:
                    self.cache.put(pid, vec, timestamp=ts, subreddit=sub)

        if persist_cache and self.config.cache_path:
            self.cache.save(self.config.cache_path)

        records: List[EmbeddingRecord] = []
        for (pid, _text, ts, sub), vec in zip(extracted, vectors):
            assert vec is not None
            records.append(
                EmbeddingRecord(
                    post_id=pid,
                    embedding=vec.astype(np.float32),
                    timestamp=ts,
                    subreddit=sub,
                    model_name=self.config.model_name,
                )
            )
        return records

    def embed_one(
        self,
        post: Any,
        use_cache: bool = True,
        clean: bool = False,
    ) -> EmbeddingRecord:
        """Incremental streaming interface for embedding a single arriving post."""
        return self.embed_batch([post], use_cache=use_cache, clean=clean)[0]

    def embed_to_schemas(
        self,
        posts: Sequence[Any],
        use_cache: bool = True,
        clean: bool = False,
        default_platform: str = "reddit",
    ) -> List[EmbeddedPost]:
        """Embed posts and return canonical src.schemas.EmbeddedPost objects."""
        records = self.embed_batch(posts, use_cache=use_cache, clean=clean)
        results: List[EmbeddedPost] = []
        for post, rec in zip(posts, records):
            platform = (
                post.get("platform", default_platform)
                if isinstance(post, dict)
                else getattr(post, "platform", default_platform)
            )
            results.append(rec.to_embedded_post(platform=platform or default_platform))
        return results

    def load_cache(self, path: Union[str, Path]) -> EmbeddingCache:
        """Load an NPZ cache from disk and attach it to this embedder."""
        self.cache = EmbeddingCache.load(path, expected_dim=self.config.embedding_dim)
        return self.cache

    def save_cache(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Save the active cache to disk."""
        target = path or self.config.cache_path
        if not target:
            raise ValueError("No cache_path configured or provided to save_cache()")
        return self.cache.save(target)
