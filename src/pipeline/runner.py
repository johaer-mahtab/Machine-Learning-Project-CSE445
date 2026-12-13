"""End-to-end 14-stage Topic Clustering & Emerging Trend Detection Pipeline Orchestrator.

Orchestrates:
1-2. Data ingestion & preprocessing (CSVLoader / BaseDataSource, cleaner, dedup, UTC timestamps)
3.   Semantic 384-dim SBERT embeddings (Colab NPZ cache -> DB cache -> SBERT encoder)
4-6. Incremental DenStream micro-clustering + periodic offline macro-clustering (chronological)
7.   Separate Persistent Topic Identity matching & evolution lineage tracking (split/merge/continuation)
8-9. Per-topic KeyBERT keyword extraction (Colab artifact or local SBERT MMR) + cached/triggered LLM labeling
10.  PostgreSQL + pgvector persistence (with clean offline repository + JSON snapshot fallback)
11-13. Independent temporal window aggregation, 4 indicators, and 5-state trend classification
14.  Snapshot export (`artifacts/pipeline_output.json`) & exact crash/restart recovery checkpoints
"""

from __future__ import annotations

import json
import logging
import socket
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from src.clustering import DenStream, DenStreamConfig
from src.config import AppConfig, load_config
from src.db.connection import DatabaseManager
from src.db.migrate import run_migrations
from src.db.repository import BaseRepository, InMemoryRepository, PostgresRepository
from src.embeddings import EmbeddingCache, EmbeddingConfig, SBERTEmbedder
from src.labeling import (
    KeyBERTExtractor,
    LLMTopicLabeler,
    TopicKeyBERTResult,
    load_topic_keywords_artifact,
    select_representative_posts,
)
from src.preprocessing import PreprocessingPipeline
from src.schemas import (
    EmbeddedPost,
    PersistentTopic,
    PostRecord,
    PreprocessedPost,
    TopicActivityWindow,
    TopicEvolutionEvent,
    TopicStatus,
    TrendClassification,
)
from src.tracking import TopicTracker, TrackerConfig
from src.trends import (
    TopicActivityAggregator,
    TopicPostEvent,
    TrendClassifier,
    TrendClassifierConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Structured summary returned after executing the end-to-end pipeline."""

    started_at: datetime
    completed_at: datetime
    resumed_from_checkpoint: bool
    database_backend: str
    total_input_posts: int
    newly_streamed_posts: int
    skipped_already_processed: int
    macro_passes_executed: int
    p_micro_clusters: int
    o_micro_clusters: int
    topics: list[PersistentTopic] = field(default_factory=list)
    trends: dict[str, TrendClassification] = field(default_factory=dict)
    activity_windows: list[TopicActivityWindow] = field(default_factory=list)
    evolution_events: list[TopicEvolutionEvent] = field(default_factory=list)
    snapshot_path: Optional[Path] = None
    checkpoint_path: Optional[Path] = None

    def summary_dict(self) -> dict[str, Any]:
        status_counts: dict[str, int] = {s.value: 0 for s in TopicStatus}
        newly_discovered = 0
        reactivated = 0
        for tid, tc in self.trends.items():
            st = tc.status.value if isinstance(tc.status, TopicStatus) else str(tc.status)
            status_counts[st] = status_counts.get(st, 0) + 1
            if st == TopicStatus.EMERGING.value and tc.is_newly_discovered:
                newly_discovered += 1
            if tc.is_reactivated:
                reactivated += 1
        return {
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "resumed_from_checkpoint": self.resumed_from_checkpoint,
            "database_backend": self.database_backend,
            "total_input_posts": self.total_input_posts,
            "newly_streamed_posts": self.newly_streamed_posts,
            "skipped_already_processed": self.skipped_already_processed,
            "macro_passes_executed": self.macro_passes_executed,
            "p_micro_clusters": self.p_micro_clusters,
            "o_micro_clusters": self.o_micro_clusters,
            "topic_count": len(self.topics),
            "activity_window_count": len(self.activity_windows),
            "evolution_event_count": len(self.evolution_events),
            "status_counts": status_counts,
            "newly_discovered_emerging_count": newly_discovered,
            "reactivated_trending_count": reactivated,
            "snapshot_path": str(self.snapshot_path) if self.snapshot_path else None,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
        }


def _load_calibration_report(config: AppConfig) -> Optional[dict[str, Any]]:
    cal_path = Path(config.project.artifacts_dir) / "denstream_calibration_report.json"
    if not cal_path.exists():
        return None
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _build_default_denstream_config(config: AppConfig) -> DenStreamConfig:
    """Build DenStreamConfig from AppConfig, using Cao et al. auto T_p when calibrated."""
    ds_cfg = DenStreamConfig.from_app_config(config.denstream, dim=config.embeddings.dimension)
    cal = _load_calibration_report(config)
    rec = cal.get("recommended_denstream_config") if isinstance(cal, dict) else None
    if isinstance(rec, dict):
        # Align pruning_interval with Cao et al. auto T_p formula (None) when using the
        # calibrated 384-dim parameters so discovered topics align 1-to-1 with Colab artifacts.
        if (
            abs(ds_cfg.epsilon - float(rec.get("epsilon", ds_cfg.epsilon))) < 1e-6
            and abs(ds_cfg.beta - float(rec.get("beta", ds_cfg.beta))) < 1e-6
            and abs(ds_cfg.mu - float(rec.get("mu", ds_cfg.mu))) < 1e-6
        ):
            ds_cfg.pruning_interval = None
            return ds_cfg

    if ds_cfg.beta_mu <= 1.0:
        if isinstance(rec, dict):
            return DenStreamConfig(
                epsilon=float(rec.get("epsilon", 0.74)),
                beta=float(rec.get("beta", 0.4)),
                mu=float(rec.get("mu", 5.0)),
                decay_lambda=float(rec.get("lambda_decay", 0.002)),
                dim=config.embeddings.dimension,
                time_unit_seconds=3600.0,
                init_points=int(rec.get("init_buffer_size", 40)),
                pruning_interval=None,
                macro_epsilon_factor=float(rec.get("macro_eps_multiplier", 1.32)),
                macro_min_weight=float(rec.get("macro_min_weight", 4.0)),
                distance_metric=str(rec.get("distance_metric", "euclidean_l2_normalized")),
                normalize_inputs=True,
            )

        adjusted_beta = min(1.0, max(ds_cfg.beta, round(1.5 / max(ds_cfg.mu, 1.0), 4)))
        if adjusted_beta * ds_cfg.mu <= 1.0:
            adjusted_beta = 0.5
        ds_cfg.beta = adjusted_beta
    return ds_cfg


def _build_default_tracker_config(config: AppConfig) -> TrackerConfig:
    """Build TrackerConfig from AppConfig, aligning with calibration report when available."""
    base = TrackerConfig.from_app_config(config.tracking)
    if config.denstream.beta * config.denstream.mu <= 1.0:
        cal = _load_calibration_report(config)
        rec = cal.get("recommended_tracking_config") if isinstance(cal, dict) else None
        if isinstance(rec, dict):
            return TrackerConfig(
                continuation_threshold=float(rec.get("continuation_threshold", base.continuation_threshold)),
                split_merge_threshold=float(rec.get("split_merge_threshold", base.split_merge_threshold)),
                dormant_reactivation_threshold=float(
                    rec.get("dormant_reactivation_threshold", base.dormant_reactivation_threshold)
                ),
                centroid_weight=float(rec.get("centroid_weight", base.centroid_weight)),
                keyword_weight=float(rec.get("keyword_weight", base.keyword_weight)),
                composition_weight=float(rec.get("composition_weight", base.composition_weight)),
                temporal_weight=float(rec.get("temporal_weight", base.temporal_weight)),
                max_temporal_gap_hours=float(rec.get("max_temporal_gap_hours", base.max_temporal_gap_hours)),
                dormant_inactivity_hours=float(
                    rec.get("dormant_inactivity_hours", base.dormant_inactivity_hours)
                ),
                min_new_topic_posts=int(rec.get("min_new_topic_posts", base.min_new_topic_posts)),
                min_cosine_floor=float(rec.get("min_cosine_floor", base.min_cosine_floor)),
                centroid_update_alpha=float(rec.get("centroid_update_alpha", base.centroid_update_alpha)),
            )
    return base


def _match_colab_keywords(
    topic: PersistentTopic,
    colab_keywords: dict[str, TopicKeyBERTResult],
    *,
    min_overlap: float = 0.45,
) -> Optional[TopicKeyBERTResult]:
    """Match a discovered PersistentTopic to a Colab KeyBERT artifact entry by ID or post overlap."""
    if not colab_keywords:
        return None
    if topic.topic_id in colab_keywords:
        return colab_keywords[topic.topic_id]

    # For archived merge parents, inherit keywords from merged child if present in Colab artifact
    merged_into = topic.metadata.get("merged_into") if isinstance(topic.metadata, dict) else None
    if merged_into and str(merged_into) in colab_keywords:
        return colab_keywords[str(merged_into)]

    topic_post_set = set(topic.post_ids)
    # Also include un-namespaced IDs (e.g., "42" for "reddit:42")
    topic_suffix_set = {pid.split(":")[-1] for pid in topic_post_set}
    if not topic_post_set:
        return None

    best_match: Optional[TopicKeyBERTResult] = None
    best_overlap = 0.0
    for kb in colab_keywords.values():
        scoped = set(kb.scoped_post_ids)
        if not scoped:
            continue
        scoped_suffix = {pid.split(":")[-1] for pid in scoped}
        inter = len(topic_post_set & scoped) or len(topic_suffix_set & scoped_suffix)
        union = len(topic_suffix_set | scoped_suffix)
        jaccard = inter / union if union > 0 else 0.0
        if jaccard > best_overlap:
            best_overlap = jaccard
            best_match = kb

    if best_match is not None and best_overlap >= min_overlap:
        return best_match
    return None


class PipelineRunner:
    """Orchestrates the full 14-stage dynamic topic clustering and trend detection workflow."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        *,
        repository: Optional[BaseRepository] = None,
        use_postgres: bool = True,
        denstream_config: Optional[DenStreamConfig] = None,
        tracker_config: Optional[TrackerConfig] = None,
        embedder: Optional[SBERTEmbedder] = None,
        keybert_extractor: Optional[KeyBERTExtractor] = None,
        llm_labeler: Optional[LLMTopicLabeler] = None,
        snapshot_path: Optional[str | Path] = None,
        checkpoint_path: Optional[str | Path] = None,
        topic_keywords_path: Optional[str | Path] = None,
        label_cache_path: Optional[str | Path] = None,
    ) -> None:
        self.config = config or load_config()
        artifacts_dir = Path(self.config.project.artifacts_dir)

        self.snapshot_path = Path(snapshot_path) if snapshot_path else artifacts_dir / "pipeline_output.json"
        self.checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path else artifacts_dir / "pipeline_checkpoint.json"
        )
        self.topic_keywords_path = (
            Path(topic_keywords_path)
            if topic_keywords_path
            else artifacts_dir / "topic_keywords.json"
        )
        self.label_cache_path = (
            Path(label_cache_path) if label_cache_path else artifacts_dir / "label_cache.json"
        )

        # Resolve persistence layer: PostgreSQL+pgvector if reachable, else InMemoryRepository
        self.database_backend = "in_memory"
        if repository is not None:
            self.repository = repository
            self.database_backend = (
                "postgres" if isinstance(repository, PostgresRepository) else "custom_repository"
            )
        elif use_postgres:
            self.repository, self.database_backend = self._init_repository(artifacts_dir)
        else:
            self.repository = InMemoryRepository()

        self.denstream_config = denstream_config or _build_default_denstream_config(self.config)
        self.tracker_config = tracker_config or _build_default_tracker_config(self.config)

        self.denstream = DenStream(self.denstream_config)
        self.tracker = TopicTracker(
            self.tracker_config,
            time_unit_seconds=self.denstream_config.time_unit_seconds,
        )
        self.preprocessor = PreprocessingPipeline(self.config.preprocessing)

        self._embedder = embedder
        self._keybert_extractor = keybert_extractor
        self.llm_labeler = llm_labeler or LLMTopicLabeler(
            config=self.config.labeling.llm,
            cache_path=self.label_cache_path,
        )

        # Watermarks & tracking state for incremental crash/restart recovery
        self.processed_post_ids: set[str] = set()
        self.post_topic_assignments: dict[str, str] = {}
        self.known_posts: dict[str, PreprocessedPost] = {}
        self.known_embeddings: dict[str, np.ndarray] = {}

    def _init_repository(self, artifacts_dir: Path) -> tuple[BaseRepository, str]:
        try:
            with socket.create_connection(
                (self.config.database.host, int(self.config.database.port)),
                timeout=1.5,
            ):
                pass
        except OSError as exc:
            logger.info(
                "PostgreSQL port %s:%s unreachable (%s); using offline repository",
                self.config.database.host,
                self.config.database.port,
                exc,
            )
            return InMemoryRepository(), "in_memory"

        manager = DatabaseManager(self.config.database)
        ok, msg = manager.is_available()
        if ok:
            try:
                run_migrations(manager)
                logger.info("Using PostgreSQL + pgvector persistence: %s", msg)
                return PostgresRepository(manager), "postgres"
            except Exception as exc:
                logger.warning(
                    "PostgreSQL migrations failed (%s); falling back to offline repository",
                    exc,
                )
        else:
            logger.info("PostgreSQL + pgvector unavailable (%s); using offline repository", msg)
        return InMemoryRepository(), "in_memory"

    def _get_embedder(self) -> SBERTEmbedder:
        if self._embedder is None:
            self._embedder = SBERTEmbedder(
                config=EmbeddingConfig.from_app_config(self.config.embeddings)
            )
        return self._embedder

    def _get_keybert(self) -> KeyBERTExtractor:
        if self._keybert_extractor is None:
            self._keybert_extractor = KeyBERTExtractor(
                config=self.config.labeling.keybert,
                embedder=self._get_embedder(),
            )
        return self._keybert_extractor

    # ------------------------------------------------------------------
    # Crash & Restart Recovery (Save / Load Checkpoint)
    # ------------------------------------------------------------------

    def save_checkpoint(self) -> Path:
        """Persist exact DenStream, TopicTracker, and watermark states for crash recovery."""
        payload = {
            "version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "processed_post_ids": sorted(self.processed_post_ids),
            "post_topic_assignments": dict(self.post_topic_assignments),
            "denstream_state": self.denstream.get_state(),
            "tracker_state": self.tracker.get_state(),
        }
        # Persist to DB state table + micro_clusters table
        try:
            self.repository.save_micro_clusters(
                self.denstream.export_micro_cluster_states(), replace_all=True
            )
            self.repository.save_state(
                "pipeline_watermark",
                {
                    "processed_post_ids": payload["processed_post_ids"],
                    "post_topic_assignments": payload["post_topic_assignments"],
                    "saved_at": payload["saved_at"],
                },
            )
            self.repository.save_state("denstream_state", payload["denstream_state"])
            self.repository.save_state("tracker_state", payload["tracker_state"])
        except Exception as exc:
            logger.warning("Failed persisting checkpoint to repository: %s", exc)

        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.checkpoint_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.checkpoint_path)
        return self.checkpoint_path

    def restore_checkpoint(self) -> bool:
        """Restore exact DenStream, TopicTracker, and processed watermarks if available."""
        payload: Optional[dict[str, Any]] = None

        # Prefer repository state when present
        try:
            wm = self.repository.load_state("pipeline_watermark")
            ds_state = self.repository.load_state("denstream_state")
            tr_state = self.repository.load_state("tracker_state")
            if wm and ds_state and tr_state:
                payload = {
                    "processed_post_ids": wm.get("processed_post_ids", []),
                    "post_topic_assignments": wm.get("post_topic_assignments", {}),
                    "denstream_state": ds_state,
                    "tracker_state": tr_state,
                }
        except Exception as exc:
            logger.debug("Repository checkpoint lookup failed: %s", exc)

        # Fallback to local JSON checkpoint file
        if payload is None and self.checkpoint_path.exists():
            try:
                payload = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed reading checkpoint %s: %s", self.checkpoint_path, exc)
                return False

        if not payload:
            return False

        self.denstream.load_state(payload["denstream_state"])
        self.tracker.load_state(payload["tracker_state"])
        self.processed_post_ids = set(str(pid) for pid in payload.get("processed_post_ids", []))
        self.post_topic_assignments = {
            str(k): str(v) for k, v in (payload.get("post_topic_assignments") or {}).items()
        }
        if self.label_cache_path.exists():
            try:
                self.llm_labeler.load_cache(self.label_cache_path)
            except Exception:
                pass
        logger.info(
            "Restored pipeline checkpoint: %d processed posts, %d p-mc, %d o-mc, %d persistent topics",
            len(self.processed_post_ids),
            len(self.denstream.p_micro_clusters),
            len(self.denstream.o_micro_clusters),
            len(self.tracker.topics),
        )
        return True

    # ------------------------------------------------------------------
    # Embedding Resolution (Colab NPZ -> DB Cache -> SBERT Encoder)
    # ------------------------------------------------------------------

    def _resolve_embeddings(
        self,
        posts: list[PreprocessedPost],
        embeddings_npz_path: Optional[str | Path] = None,
        prebuilt_embeddings: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, np.ndarray]:
        resolved: dict[str, np.ndarray] = {}

        if prebuilt_embeddings:
            for pid, vec in prebuilt_embeddings.items():
                resolved[str(pid)] = np.asarray(vec, dtype=np.float32).reshape(-1)

        # 1. Load Colab-generated NPZ cache
        npz_path = Path(embeddings_npz_path or self.config.embeddings.cache_path)
        if npz_path.exists():
            cache = EmbeddingCache.load(npz_path)
            for post in posts:
                if post.post_id in resolved:
                    continue
                vec = cache.get(post.post_id)
                if vec is None:
                    vec = cache.get(post.source_id)
                if vec is not None:
                    resolved[post.post_id] = vec

        # 2. Check DB/repository cached embeddings
        missing_ids = [p.post_id for p in posts if p.post_id not in resolved]
        if missing_ids:
            try:
                db_cached = self.repository.get_cached_embeddings(missing_ids)
                for pid, vec_list in db_cached.items():
                    if vec_list:
                        resolved[pid] = np.asarray(vec_list, dtype=np.float32)
            except Exception as exc:
                logger.debug("Repository embedding lookup skipped: %s", exc)

        # 3. Compute remaining embeddings via SBERTEmbedder (fallback for unseen live posts)
        still_missing = [p for p in posts if p.post_id not in resolved]
        if still_missing:
            logger.info("Encoding %d uncached posts via SBERTEmbedder", len(still_missing))
            embedder = self._get_embedder()
            records = embedder.embed_batch(still_missing, use_cache=True)
            for rec in records:
                resolved[rec.post_id] = rec.embedding

        return resolved

    # ------------------------------------------------------------------
    # Topic Labeling (KeyBERT + Triggered/Cached LLM)
    # ------------------------------------------------------------------

    def _label_topics(
        self,
        topics: list[PersistentTopic],
        posts_by_id: dict[str, PreprocessedPost],
        embeddings_by_id: dict[str, np.ndarray],
        evolution_by_topic: dict[str, str],
    ) -> None:
        colab_keywords: dict[str, TopicKeyBERTResult] = {}
        if self.topic_keywords_path.exists():
            try:
                colab_keywords = load_topic_keywords_artifact(self.topic_keywords_path)
                logger.info(
                    "Loaded %d topic KeyBERT representations from %s",
                    len(colab_keywords),
                    self.topic_keywords_path,
                )
            except Exception as exc:
                logger.warning("Could not load %s: %s", self.topic_keywords_path, exc)

        for topic in topics:
            kb_result = _match_colab_keywords(topic, colab_keywords, min_overlap=0.35)

            if kb_result is None and topic.post_ids:
                # If Colab KeyBERT artifacts were loaded and no local KeyBERT extractor was
                # injected, avoid triggering heavy HuggingFace model downloads for unmatched
                # archived/ancestral topics — compute centroid-closest representative posts
                # and relaxed overlap/term fallback instead.
                if colab_keywords and self._keybert_extractor is None:
                    relaxed = _match_colab_keywords(topic, colab_keywords, min_overlap=0.10)
                    rep_posts = select_representative_posts(
                        topic_post_ids=topic.post_ids,
                        posts_by_id=posts_by_id,
                        embeddings_by_id=embeddings_by_id,
                        centroid=np.asarray(topic.representative_embedding, dtype=np.float32),
                        top_k=self.config.labeling.keybert.representative_posts_count,
                    )
                    inherited_kw = list(relaxed.keywords) if relaxed else list(topic.keywords)
                    kb_result = TopicKeyBERTResult(
                        topic_id=topic.topic_id,
                        post_count=len(topic.post_ids),
                        keywords=inherited_kw,
                        keyword_scores=list(relaxed.keyword_scores) if relaxed else [],
                        representative_posts=rep_posts,
                        representative_post_ids=[rp.post_id for rp in rep_posts],
                        scoped_post_ids=list(topic.post_ids),
                        metadata={
                            "platform_distribution": dict(topic.platform_distribution),
                            "subreddit_distribution": dict(
                                topic.metadata.get("subreddit_distribution", {})
                            ),
                        },
                    )
                else:
                    # Extract per-topic keywords strictly scoped to this topic's posts
                    try:
                        kb = self._get_keybert()
                        kb_result = kb.extract_topic_representation(
                            topic_id=topic.topic_id,
                            topic_post_ids=topic.post_ids,
                            posts_by_id=posts_by_id,
                            embeddings_by_id=embeddings_by_id,
                            centroid=np.asarray(topic.representative_embedding, dtype=np.float32),
                        )
                    except Exception as exc:
                        logger.warning(
                            "KeyBERT extraction failed for %s (%s); using centroid representative posts + token fallback",
                            topic.topic_id,
                            exc,
                        )
                        rep_posts = select_representative_posts(
                            topic_post_ids=topic.post_ids,
                            posts_by_id=posts_by_id,
                            embeddings_by_id=embeddings_by_id,
                            centroid=np.asarray(topic.representative_embedding, dtype=np.float32),
                            top_k=self.config.labeling.keybert.representative_posts_count,
                        )
                        kb_result = TopicKeyBERTResult(
                            topic_id=topic.topic_id,
                            post_count=len(topic.post_ids),
                            keywords=list(topic.keywords),
                            keyword_scores=[],
                            representative_posts=rep_posts,
                            representative_post_ids=[rp.post_id for rp in rep_posts],
                            scoped_post_ids=list(topic.post_ids),
                            metadata={"platform_distribution": dict(topic.platform_distribution)},
                        )

            if kb_result is None:
                continue

            # Ensure kb_result.topic_id matches this topic_id when inherited from merged child
            if kb_result.topic_id != topic.topic_id:
                rep_posts = select_representative_posts(
                    topic_post_ids=topic.post_ids,
                    posts_by_id=posts_by_id,
                    embeddings_by_id=embeddings_by_id,
                    centroid=np.asarray(topic.representative_embedding, dtype=np.float32),
                    top_k=self.config.labeling.keybert.representative_posts_count,
                )
                kb_result = TopicKeyBERTResult(
                    topic_id=topic.topic_id,
                    post_count=len(topic.post_ids),
                    keywords=list(kb_result.keywords),
                    keyword_scores=list(kb_result.keyword_scores),
                    representative_posts=rep_posts,
                    representative_post_ids=[rp.post_id for rp in rep_posts],
                    scoped_post_ids=list(topic.post_ids),
                    metadata={
                        "platform_distribution": dict(topic.platform_distribution),
                        "subreddit_distribution": dict(
                            topic.metadata.get("subreddit_distribution", {})
                        ),
                    },
                )

            # Ensure representative posts resolve cleanly to our canonical post IDs
            if not kb_result.representative_posts and topic.post_ids:
                rep_posts = select_representative_posts(
                    topic_post_ids=topic.post_ids,
                    posts_by_id=posts_by_id,
                    embeddings_by_id=embeddings_by_id,
                    centroid=np.asarray(topic.representative_embedding, dtype=np.float32),
                    top_k=self.config.labeling.keybert.representative_posts_count,
                )
                kb_result.representative_posts = rep_posts
                kb_result.representative_post_ids = [rp.post_id for rp in rep_posts]

            label_res = self.llm_labeler.label_from_keybert_result(
                kb_result=kb_result,
                centroid=topic.representative_embedding,
                evolution_event=evolution_by_topic.get(topic.topic_id),
            )

            topic.topic_name = label_res.topic_name
            topic.description = label_res.description
            topic.main_subject = label_res.main_subject
            topic.subtopics = list(label_res.subtopics)
            topic.keywords = list(label_res.keywords) or list(kb_result.keywords)

            # Canonicalize representative post IDs to match posts_by_id keys
            canonical_rep_ids: list[str] = []
            for rpid in label_res.representative_post_ids or kb_result.representative_post_ids:
                if rpid in posts_by_id:
                    canonical_rep_ids.append(rpid)
                elif f"reddit:{rpid}" in posts_by_id:
                    canonical_rep_ids.append(f"reddit:{rpid}")
                else:
                    canonical_rep_ids.append(rpid)
            topic.metadata["representative_post_ids"] = canonical_rep_ids
            topic.metadata["label_provider"] = label_res.provider
            topic.metadata["label_model"] = label_res.model_name
            topic.metadata["label_trigger_reason"] = label_res.trigger_reason
            topic.metadata["label_cached"] = label_res.cached

    # ------------------------------------------------------------------
    # Full End-to-End Execution
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        csv_path: Optional[str | Path] = None,
        records: Optional[Iterable[PostRecord]] = None,
        preprocessed_posts: Optional[Sequence[PreprocessedPost]] = None,
        embeddings_npz_path: Optional[str | Path] = None,
        prebuilt_embeddings: Optional[dict[str, np.ndarray]] = None,
        resume: bool = True,
        macro_cluster_interval: Optional[int] = None,
    ) -> PipelineResult:
        """Execute the full 14-stage pipeline chronologically with crash/restart recovery."""
        started_at = datetime.now(timezone.utc)
        resumed = False
        if resume:
            resumed = self.restore_checkpoint()

        # Stages 1-2: Ingestion & Preprocessing
        if preprocessed_posts is not None:
            all_posts = sorted(preprocessed_posts, key=lambda p: (p.timestamp, p.post_id))
        elif records is not None:
            all_posts = self.preprocessor.process(records, sort_chronologically=True)
        else:
            source_csv = Path(csv_path or self.config.project.data_path)
            all_posts = self.preprocessor.process_csv(source_csv, sort_chronologically=True)

        for p in all_posts:
            self.known_posts[p.post_id] = p

        # Filter to only unseen posts when resuming from a prior checkpoint
        new_posts = [p for p in all_posts if p.post_id not in self.processed_post_ids]
        skipped_count = len(all_posts) - len(new_posts)

        if new_posts:
            self.repository.upsert_posts(new_posts)

        # Stage 3: Semantic 384-dim SBERT embeddings
        resolved_embeddings = self._resolve_embeddings(
            all_posts,
            embeddings_npz_path=embeddings_npz_path,
            prebuilt_embeddings=prebuilt_embeddings,
        )
        self.known_embeddings.update(resolved_embeddings)

        new_embedded: list[EmbeddedPost] = []
        for post in new_posts:
            vec = self.known_embeddings[post.post_id]
            new_embedded.append(
                EmbeddedPost(
                    post_id=post.post_id,
                    timestamp=post.timestamp,
                    embedding=vec,
                    model_name=self.config.embeddings.model_name,
                    platform=post.platform,
                    metadata=dict(post.metadata),
                )
            )
        if new_embedded:
            self.repository.upsert_embeddings(new_embedded)

        # Stages 4-7: Incremental DenStream streaming + Periodic Macro-Clustering + Persistent Tracking
        interval = max(
            1,
            int(
                macro_cluster_interval
                if macro_cluster_interval is not None
                else self.config.denstream.macro_cluster_interval
            ),
        )
        macro_passes = 0
        evolution_by_topic: dict[str, str] = {}
        new_evolution_events: list[TopicEvolutionEvent] = []

        def _run_macro_and_track(pass_ts: datetime) -> None:
            nonlocal macro_passes
            macro_clusters = self.denstream.macro_cluster_schemas(
                current_time=pass_ts, flush_init_buffer=True
            )
            macro_passes += 1
            if not macro_clusters:
                return
            pass_result = self.tracker.update(macro_clusters, current_time=pass_ts)
            if pass_result.all_events:
                new_evolution_events.extend(pass_result.all_events)
                for ev in pass_result.all_events:
                    if ev.relationship_type.value in {"split", "merge"}:
                        evolution_by_topic[ev.current_topic_id] = ev.relationship_type.value

            # Update post -> persistent_topic_id assignments from active macro-clusters
            for mc in macro_clusters:
                tid = pass_result.macro_to_topic.get(mc.macro_cluster_id)
                if not tid:
                    continue
                for pid in mc.post_ids:
                    self.post_topic_assignments[str(pid)] = tid

        for idx, ep in enumerate(new_embedded, start=1):
            self.denstream.partial_fit_post(ep)
            self.processed_post_ids.add(ep.post_id)

            is_interval = (idx % interval == 0)
            is_last = (idx == len(new_embedded))
            if is_interval or is_last:
                _run_macro_and_track(ep.timestamp)
                self.save_checkpoint()

        # If resumed with 0 new posts and no topics tracked yet, run one macro pass
        if not new_embedded and not self.tracker.topics and self.denstream.p_micro_clusters:
            ref_ts = all_posts[-1].timestamp if all_posts else datetime.now(timezone.utc)
            _run_macro_and_track(ref_ts)

        # Sync each PersistentTopic's post_ids, platform_distribution, first_seen, last_seen
        all_topics = self.tracker.get_all_topics()
        posts_by_topic: dict[str, list[PreprocessedPost]] = {t.topic_id: [] for t in all_topics}
        for pid, tid in self.post_topic_assignments.items():
            post_obj = self.known_posts.get(pid)
            if post_obj is not None and tid in posts_by_topic:
                posts_by_topic[tid].append(post_obj)

        for topic in all_topics:
            assigned_posts = posts_by_topic.get(topic.topic_id, [])
            if assigned_posts:
                assigned_posts.sort(key=lambda p: (p.timestamp, p.post_id))
                topic.post_ids = [p.post_id for p in assigned_posts]
                topic.post_count = len(assigned_posts)
                topic.first_seen = min(topic.first_seen, assigned_posts[0].timestamp)
                topic.last_seen = max(topic.last_seen, assigned_posts[-1].timestamp)
                plat_counts = Counter(p.platform.lower() for p in assigned_posts)
                topic.platform_distribution = dict(sorted(plat_counts.items()))
                sub_counts = Counter(
                    str(p.metadata.get("subreddit", "")).strip()
                    for p in assigned_posts
                    if p.metadata.get("subreddit")
                )
                if sub_counts:
                    topic.metadata["subreddit_distribution"] = dict(sub_counts.most_common())

        # Stages 8-9: Per-topic KeyBERT + Triggered/Cached LLM Topic Labeling
        self._label_topics(
            topics=all_topics,
            posts_by_id=self.known_posts,
            embeddings_by_id=self.known_embeddings,
            evolution_by_topic=evolution_by_topic,
        )

        # Stages 11-13: Independent Temporal Trend Detection (strictly decoupled from DenStream)
        trend_events: list[TopicPostEvent] = []
        for topic in all_topics:
            for pid in topic.post_ids:
                p_obj = self.known_posts.get(pid)
                if p_obj is None:
                    continue
                trend_events.append(
                    TopicPostEvent(
                        topic_id=topic.topic_id,
                        timestamp=p_obj.timestamp,
                        platform=p_obj.platform,
                        post_id=p_obj.post_id,
                        is_outlier_only=False,
                        is_persistent=True,
                    )
                )

        aggregator = TopicActivityAggregator(
            window=self.config.trends.window_size_hours,
            pseudocount=self.config.trends.growth_pseudocount,
            ignore_outliers=True,
        )
        ref_time = all_posts[-1].timestamp if all_posts else datetime.now(timezone.utc)
        series_map = aggregator.aggregate(trend_events, reference_time=ref_time)

        classifier = TrendClassifier(TrendClassifierConfig.from_app_config(self.config.trends))
        all_activity_windows: list[TopicActivityWindow] = []
        trends_map: dict[str, TrendClassification] = {}

        for topic in all_topics:
            series = series_map.get(topic.topic_id)
            if series is None or not series.windows:
                tc = TrendClassification(
                    topic_id=topic.topic_id,
                    status=topic.current_status,
                    evaluated_at=topic.last_seen,
                    window_size_hours=self.config.trends.window_size_hours,
                    post_count_window=0,
                    total_post_count=topic.post_count,
                    is_newly_discovered=bool(topic.metadata.get("is_newly_discovered", False)),
                    is_reactivated=bool(topic.metadata.get("is_reactivated", False)),
                    reason="No timestamped activity windows available.",
                )
                trends_map[topic.topic_id] = tc
                continue

            windows = classifier.build_activity_windows(series)
            all_activity_windows.extend(windows)

            history = classifier.classify_chronological_history(series)
            latest_res = history[-1]
            tc = latest_res.to_schema()

            # Preserve dormant reactivation signal from TopicTracker as well
            tracker_reactivated = bool(topic.metadata.get("is_reactivated", False))
            if tracker_reactivated and not tc.is_reactivated:
                tc = tc.model_copy(
                    update={
                        "is_reactivated": True,
                        "is_newly_discovered": False,
                        "status": (
                            TopicStatus.TRENDING
                            if tc.status == TopicStatus.EMERGING
                            else tc.status
                        ),
                    }
                )

            trends_map[topic.topic_id] = tc
            topic.current_status = tc.status
            topic.metadata["is_newly_discovered"] = tc.is_newly_discovered
            topic.metadata["is_reactivated"] = tc.is_reactivated
            topic.metadata["trend_reason"] = tc.reason
            topic.metadata["trend_classification"] = tc.model_dump(mode="json")

        # Stage 10: Persist topics, post assignments, micro-clusters, activity windows, evolution events
        if all_topics:
            self.repository.upsert_topics(all_topics)
            for topic in all_topics:
                if topic.post_ids:
                    self.repository.assign_posts_to_topic(topic.post_ids, topic.topic_id)
        if all_activity_windows:
            self.repository.upsert_topic_activity(all_activity_windows)
        if new_evolution_events:
            self.repository.record_evolution_events(new_evolution_events)

        self.save_checkpoint()

        # Stage 14: Export complete JSON snapshot for FastAPI & Visualization Dashboard
        completed_at = datetime.now(timezone.utc)
        self._export_dashboard_snapshot(
            topics=all_topics,
            posts=list(self.known_posts.values()),
            activity_windows=all_activity_windows,
            trends=trends_map,
            evolution_events=self.tracker.evolution_history,
            started_at=started_at,
            completed_at=completed_at,
        )

        return PipelineResult(
            started_at=started_at,
            completed_at=completed_at,
            resumed_from_checkpoint=resumed,
            database_backend=self.database_backend,
            total_input_posts=len(all_posts),
            newly_streamed_posts=len(new_embedded),
            skipped_already_processed=skipped_count,
            macro_passes_executed=macro_passes,
            p_micro_clusters=len(self.denstream.p_micro_clusters),
            o_micro_clusters=len(self.denstream.o_micro_clusters),
            topics=all_topics,
            trends=trends_map,
            activity_windows=all_activity_windows,
            evolution_events=list(self.tracker.evolution_history),
            snapshot_path=self.snapshot_path,
            checkpoint_path=self.checkpoint_path,
        )

    def _export_dashboard_snapshot(
        self,
        *,
        topics: list[PersistentTopic],
        posts: list[PreprocessedPost],
        activity_windows: list[TopicActivityWindow],
        trends: dict[str, TrendClassification],
        evolution_events: list[TopicEvolutionEvent],
        started_at: datetime,
        completed_at: datetime,
    ) -> Path:
        posts_serialized = []
        for p in sorted(posts, key=lambda x: (x.timestamp, x.post_id)):
            posts_serialized.append(
                {
                    "post_id": p.post_id,
                    "source_id": p.source_id,
                    "platform": p.platform,
                    "raw_text": p.raw_text,
                    "clean_text": p.clean_text,
                    "timestamp": p.timestamp.isoformat(),
                    "timestamp_imputed": p.timestamp_imputed,
                    "persistent_topic_id": self.post_topic_assignments.get(p.post_id),
                    "metadata": dict(p.metadata),
                }
            )

        payload = {
            "generated_at": completed_at.isoformat(),
            "started_at": started_at.isoformat(),
            "database_backend": self.database_backend,
            "denstream_stats": self.denstream.stats(),
            "topics": [t.model_dump(mode="json") for t in topics],
            "posts": posts_serialized,
            "activity_windows": [w.model_dump(mode="json") for w in activity_windows],
            "trends": [tc.model_dump(mode="json") for tc in trends.values()],
            "evolution_events": [ev.model_dump(mode="json") for ev in evolution_events],
        }
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.snapshot_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.snapshot_path)
        logger.info("Exported dashboard snapshot to %s (%d topics)", self.snapshot_path, len(topics))
        return self.snapshot_path
