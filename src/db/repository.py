"""Repository layer for PostgreSQL + pgvector persistence and crash recovery.

Provides:
- `PostgresRepository`: Production repository using PostgreSQL + `pgvector`
  (`VECTOR(384)`, HNSW cosine `<=>` queries, JSONB metadata, exact DenStream
  CF1/CF2/weight state persistence, and incremental upserts).
- `InMemoryRepository`: Identical interface backed by in-memory dicts + optional
  JSON snapshot persistence for unit tests and offline environments where the
  PostgreSQL + pgvector service has not been started yet.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from psycopg.types.json import Jsonb

from src.config import DatabaseConfig, load_config
from src.db.connection import DatabaseManager
from src.schemas import (
    EmbeddedPost,
    EvolutionRelationship,
    MicroClusterState,
    MicroClusterType,
    PersistentTopic,
    PreprocessedPost,
    TopicActivityWindow,
    TopicEvolutionEvent,
    TopicStatus,
)

logger = logging.getLogger(__name__)


def format_vector(vec: Optional[Sequence[float]]) -> Optional[str]:
    """Serialize a float sequence into pgvector literal syntax `'[x1,x2,...]'`."""
    if vec is None or len(vec) == 0:
        return None
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


def parse_vector(value: Any) -> list[float]:
    """Parse a pgvector literal string or Python sequence into `list[float]`."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            inner = stripped[1:-1].strip()
            if not inner:
                return []
            return [float(tok) for tok in inner.split(",")]
        return []
    if hasattr(value, "tolist"):
        return [float(x) for x in value.tolist()]
    return [float(x) for x in value]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class BaseRepository(ABC):
    """Canonical persistence interface consumed by pipeline, tracking, trends, and API."""

    @abstractmethod
    def upsert_posts(self, posts: list[PreprocessedPost]) -> int: ...

    @abstractmethod
    def upsert_embeddings(self, embedded_posts: list[EmbeddedPost]) -> int: ...

    @abstractmethod
    def get_cached_embeddings(self, post_ids: list[str]) -> dict[str, list[float]]: ...

    @abstractmethod
    def assign_posts_to_topic(self, post_ids: list[str], topic_id: str) -> int: ...

    @abstractmethod
    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def find_similar_posts(
        self,
        query_embedding: Sequence[float],
        limit: int = 10,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def upsert_topic(self, topic: PersistentTopic) -> None: ...

    def upsert_topics(self, topics: list[PersistentTopic]) -> int:
        for topic in topics:
            self.upsert_topic(topic)
        return len(topics)

    @abstractmethod
    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]: ...

    @abstractmethod
    def list_topics(
        self, status: Optional[TopicStatus] = None
    ) -> list[PersistentTopic]: ...

    @abstractmethod
    def find_similar_topics(
        self,
        query_embedding: Sequence[float],
        limit: int = 5,
    ) -> list[tuple[PersistentTopic, float]]: ...

    @abstractmethod
    def save_micro_clusters(
        self,
        micro_clusters: list[MicroClusterState],
        replace_all: bool = False,
    ) -> int: ...

    @abstractmethod
    def load_micro_clusters(
        self, mc_type: Optional[MicroClusterType] = None
    ) -> list[MicroClusterState]: ...

    @abstractmethod
    def upsert_topic_activity(self, windows: list[TopicActivityWindow]) -> int: ...

    @abstractmethod
    def get_topic_activity(
        self,
        topic_id: str,
        window_size_hours: Optional[float] = None,
    ) -> list[TopicActivityWindow]: ...

    @abstractmethod
    def record_evolution_events(self, events: list[TopicEvolutionEvent]) -> int: ...

    @abstractmethod
    def get_evolution_events(
        self, topic_id: Optional[str] = None
    ) -> list[TopicEvolutionEvent]: ...

    @abstractmethod
    def save_state(self, key: str, value: dict[str, Any]) -> None: ...

    @abstractmethod
    def load_state(self, key: str) -> Optional[dict[str, Any]]: ...


class PostgresRepository(BaseRepository):
    """Production PostgreSQL + pgvector repository."""

    def __init__(self, manager: DatabaseManager) -> None:
        self.manager = manager

    def upsert_posts(self, posts: list[PreprocessedPost]) -> int:
        if not posts:
            return 0
        sql = """
        INSERT INTO posts (
            post_id, source_id, text, clean_text, platform,
            timestamp, timestamp_imputed, content_hash, metadata, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
        ON CONFLICT (post_id) DO UPDATE SET
            text = EXCLUDED.text,
            clean_text = EXCLUDED.clean_text,
            platform = EXCLUDED.platform,
            timestamp = EXCLUDED.timestamp,
            timestamp_imputed = EXCLUDED.timestamp_imputed,
            content_hash = EXCLUDED.content_hash,
            metadata = EXCLUDED.metadata,
            updated_at = NOW();
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                for p in posts:
                    meta = dict(p.metadata)
                    if p.hashtags:
                        meta["hashtags"] = p.hashtags
                    cur.execute(
                        sql,
                        (
                            p.post_id,
                            p.source_id,
                            p.raw_text,
                            p.clean_text,
                            p.platform,
                            p.timestamp,
                            p.timestamp_imputed,
                            p.content_hash,
                            Jsonb(meta),
                        ),
                    )
        return len(posts)

    def upsert_embeddings(self, embedded_posts: list[EmbeddedPost]) -> int:
        if not embedded_posts:
            return 0
        sql = """
        INSERT INTO posts (
            post_id, text, platform, timestamp, embedding,
            embedding_model, persistent_topic_id, metadata, updated_at
        )
        VALUES (%s, '', %s, %s, %s::vector, %s, %s, %s, NOW())
        ON CONFLICT (post_id) DO UPDATE SET
            embedding = EXCLUDED.embedding,
            embedding_model = EXCLUDED.embedding_model,
            persistent_topic_id = COALESCE(EXCLUDED.persistent_topic_id, posts.persistent_topic_id),
            updated_at = NOW();
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                for ep in embedded_posts:
                    cur.execute(
                        sql,
                        (
                            ep.post_id,
                            ep.platform,
                            ep.timestamp,
                            format_vector(ep.embedding),
                            ep.model_name,
                            ep.persistent_topic_id,
                            Jsonb(ep.metadata),
                        ),
                    )
        return len(embedded_posts)

    def get_cached_embeddings(self, post_ids: list[str]) -> dict[str, list[float]]:
        if not post_ids:
            return {}
        sql = """
        SELECT post_id, embedding::text AS embedding_text
        FROM posts
        WHERE post_id = ANY(%s) AND embedding IS NOT NULL;
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (post_ids,))
                rows = cur.fetchall() or []
        return {r["post_id"]: parse_vector(r["embedding_text"]) for r in rows}

    def assign_posts_to_topic(self, post_ids: list[str], topic_id: str) -> int:
        if not post_ids:
            return 0
        sql = """
        UPDATE posts
        SET persistent_topic_id = %s, updated_at = NOW()
        WHERE post_id = ANY(%s);
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (topic_id, post_ids))
                return cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(post_ids)

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if topic_id is not None:
            clauses.append("persistent_topic_id = %s")
            params.append(topic_id)
        if platform is not None:
            clauses.append("platform = %s")
            params.append(platform)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
        SELECT post_id, source_id, text, clean_text, platform, timestamp,
               timestamp_imputed, content_hash, embedding::text AS embedding_text,
               embedding_model, persistent_topic_id, metadata
        FROM posts
        {where_sql}
        ORDER BY timestamp ASC
        LIMIT %s;
        """
        params.append(limit)
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall() or []
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["embedding"] = parse_vector(item.pop("embedding_text", None))
            results.append(item)
        return results

    def find_similar_posts(
        self,
        query_embedding: Sequence[float],
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        vec_lit = format_vector(query_embedding)
        sql = """
        SELECT post_id, text, clean_text, platform, timestamp,
               persistent_topic_id, metadata,
               1.0 - (embedding <=> %s::vector) AS similarity
        FROM posts
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (vec_lit, vec_lit, limit))
                return [dict(r) for r in (cur.fetchall() or [])]

    def upsert_topic(self, topic: PersistentTopic) -> None:
        sql = """
        INSERT INTO topics (
            topic_id, topic_name, description, main_subject, subtopics,
            representative_embedding, keywords, first_seen, last_seen,
            current_status, post_count, platform_distribution, metadata, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s, %s, %s, NOW())
        ON CONFLICT (topic_id) DO UPDATE SET
            topic_name = EXCLUDED.topic_name,
            description = EXCLUDED.description,
            main_subject = EXCLUDED.main_subject,
            subtopics = EXCLUDED.subtopics,
            representative_embedding = EXCLUDED.representative_embedding,
            keywords = EXCLUDED.keywords,
            first_seen = LEAST(topics.first_seen, EXCLUDED.first_seen),
            last_seen = GREATEST(topics.last_seen, EXCLUDED.last_seen),
            current_status = EXCLUDED.current_status,
            post_count = EXCLUDED.post_count,
            platform_distribution = EXCLUDED.platform_distribution,
            metadata = EXCLUDED.metadata,
            updated_at = NOW();
        """
        meta = dict(topic.metadata)
        if topic.micro_cluster_ids:
            meta["micro_cluster_ids"] = topic.micro_cluster_ids
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        topic.topic_id,
                        topic.topic_name,
                        topic.description,
                        topic.main_subject,
                        Jsonb(topic.subtopics),
                        format_vector(topic.representative_embedding),
                        topic.keywords,
                        topic.first_seen,
                        topic.last_seen,
                        str(topic.current_status),
                        topic.post_count,
                        Jsonb(topic.platform_distribution),
                        Jsonb(meta),
                    ),
                )

    @staticmethod
    def _row_to_topic(row: dict[str, Any]) -> PersistentTopic:
        meta = dict(row.get("metadata") or {})
        mc_ids = list(meta.get("micro_cluster_ids", []))
        return PersistentTopic(
            topic_id=row["topic_id"],
            topic_name=row.get("topic_name", ""),
            description=row.get("description", ""),
            main_subject=row.get("main_subject", ""),
            subtopics=list(row.get("subtopics") or []),
            representative_embedding=parse_vector(row.get("rep_emb_text")),
            keywords=list(row.get("keywords") or []),
            first_seen=row["first_seen"],
            last_seen=row["last_seen"],
            current_status=TopicStatus(row["current_status"]),
            post_count=int(row.get("post_count", 0)),
            micro_cluster_ids=mc_ids,
            platform_distribution=dict(row.get("platform_distribution") or {}),
            metadata=meta,
        )

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]:
        sql = """
        SELECT topic_id, topic_name, description, main_subject, subtopics,
               representative_embedding::text AS rep_emb_text, keywords,
               first_seen, last_seen, current_status, post_count,
               platform_distribution, metadata
        FROM topics
        WHERE topic_id = %s;
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (topic_id,))
                row = cur.fetchone()
        return self._row_to_topic(row) if row else None

    def list_topics(
        self, status: Optional[TopicStatus] = None
    ) -> list[PersistentTopic]:
        if status is not None:
            sql = """
            SELECT topic_id, topic_name, description, main_subject, subtopics,
                   representative_embedding::text AS rep_emb_text, keywords,
                   first_seen, last_seen, current_status, post_count,
                   platform_distribution, metadata
            FROM topics
            WHERE current_status = %s
            ORDER BY last_seen DESC;
            """
            params: tuple[Any, ...] = (str(status),)
        else:
            sql = """
            SELECT topic_id, topic_name, description, main_subject, subtopics,
                   representative_embedding::text AS rep_emb_text, keywords,
                   first_seen, last_seen, current_status, post_count,
                   platform_distribution, metadata
            FROM topics
            ORDER BY last_seen DESC;
            """
            params = ()
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() or []
        return [self._row_to_topic(r) for r in rows]

    def find_similar_topics(
        self,
        query_embedding: Sequence[float],
        limit: int = 5,
    ) -> list[tuple[PersistentTopic, float]]:
        vec_lit = format_vector(query_embedding)
        sql = """
        SELECT topic_id, topic_name, description, main_subject, subtopics,
               representative_embedding::text AS rep_emb_text, keywords,
               first_seen, last_seen, current_status, post_count,
               platform_distribution, metadata,
               1.0 - (representative_embedding <=> %s::vector) AS similarity
        FROM topics
        WHERE representative_embedding IS NOT NULL
        ORDER BY representative_embedding <=> %s::vector
        LIMIT %s;
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (vec_lit, vec_lit, limit))
                rows = cur.fetchall() or []
        return [(self._row_to_topic(r), float(r["similarity"])) for r in rows]

    def save_micro_clusters(
        self,
        micro_clusters: list[MicroClusterState],
        replace_all: bool = False,
    ) -> int:
        sql = """
        INSERT INTO micro_clusters (
            micro_cluster_id, micro_cluster_type, cf1, cf2, cf2_vec,
            weight, center, radius, associated_topic_id,
            creation_time, last_updated, post_ids, metadata
        )
        VALUES (%s, %s, %s::vector, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (micro_cluster_id) DO UPDATE SET
            micro_cluster_type = EXCLUDED.micro_cluster_type,
            cf1 = EXCLUDED.cf1,
            cf2 = EXCLUDED.cf2,
            cf2_vec = EXCLUDED.cf2_vec,
            weight = EXCLUDED.weight,
            center = EXCLUDED.center,
            radius = EXCLUDED.radius,
            associated_topic_id = EXCLUDED.associated_topic_id,
            last_updated = EXCLUDED.last_updated,
            post_ids = EXCLUDED.post_ids,
            metadata = EXCLUDED.metadata;
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                if replace_all:
                    cur.execute("DELETE FROM micro_clusters;")
                for mc in micro_clusters:
                    center = mc.center if mc.center else (
                        [x / mc.weight for x in mc.cf1] if mc.weight > 0 else mc.cf1
                    )
                    cur.execute(
                        sql,
                        (
                            mc.micro_cluster_id,
                            str(mc.micro_cluster_type),
                            format_vector(mc.cf1),
                            float(mc.cf2),
                            mc.cf2_vec,
                            float(mc.weight),
                            format_vector(center),
                            float(mc.radius),
                            mc.associated_topic_id,
                            mc.creation_time,
                            mc.last_updated,
                            mc.post_ids,
                            Jsonb(mc.metadata),
                        ),
                    )
        return len(micro_clusters)

    def load_micro_clusters(
        self, mc_type: Optional[MicroClusterType] = None
    ) -> list[MicroClusterState]:
        if mc_type is not None:
            sql = """
            SELECT micro_cluster_id, micro_cluster_type, cf1::text AS cf1_text,
                   cf2, cf2_vec, weight, center::text AS center_text, radius,
                   associated_topic_id, creation_time, last_updated, post_ids, metadata
            FROM micro_clusters
            WHERE micro_cluster_type = %s
            ORDER BY creation_time ASC;
            """
            params: tuple[Any, ...] = (str(mc_type),)
        else:
            sql = """
            SELECT micro_cluster_id, micro_cluster_type, cf1::text AS cf1_text,
                   cf2, cf2_vec, weight, center::text AS center_text, radius,
                   associated_topic_id, creation_time, last_updated, post_ids, metadata
            FROM micro_clusters
            ORDER BY creation_time ASC;
            """
            params = ()
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() or []
        return [
            MicroClusterState(
                micro_cluster_id=r["micro_cluster_id"],
                micro_cluster_type=MicroClusterType(r["micro_cluster_type"]),
                cf1=parse_vector(r["cf1_text"]),
                cf2=float(r["cf2"]),
                cf2_vec=list(r["cf2_vec"]) if r.get("cf2_vec") is not None else None,
                weight=float(r["weight"]),
                center=parse_vector(r["center_text"]),
                radius=float(r["radius"]),
                associated_topic_id=r.get("associated_topic_id"),
                creation_time=r["creation_time"],
                last_updated=r["last_updated"],
                post_ids=list(r.get("post_ids") or []),
                metadata=dict(r.get("metadata") or {}),
            )
            for r in rows
        ]

    def upsert_topic_activity(self, windows: list[TopicActivityWindow]) -> int:
        if not windows:
            return 0
        sql = """
        INSERT INTO topic_activity (
            topic_id, time_window, window_size_hours, post_count,
            cumulative_post_count, arrival_rate, volume_delta, growth_rate,
            rolling_average, long_rolling_average, z_score,
            change_point_score, change_point_detected, trend_status,
            platform_distribution
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (topic_id, time_window, window_size_hours) DO UPDATE SET
            post_count = EXCLUDED.post_count,
            cumulative_post_count = EXCLUDED.cumulative_post_count,
            arrival_rate = EXCLUDED.arrival_rate,
            volume_delta = EXCLUDED.volume_delta,
            growth_rate = EXCLUDED.growth_rate,
            rolling_average = EXCLUDED.rolling_average,
            long_rolling_average = EXCLUDED.long_rolling_average,
            z_score = EXCLUDED.z_score,
            change_point_score = EXCLUDED.change_point_score,
            change_point_detected = EXCLUDED.change_point_detected,
            trend_status = EXCLUDED.trend_status,
            platform_distribution = EXCLUDED.platform_distribution;
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                for w in windows:
                    cur.execute(
                        sql,
                        (
                            w.topic_id,
                            w.time_window,
                            float(w.window_size_hours),
                            int(w.post_count),
                            int(w.cumulative_post_count),
                            float(w.arrival_rate),
                            float(w.volume_delta),
                            float(w.growth_rate),
                            float(w.rolling_average),
                            float(w.long_rolling_average),
                            float(w.z_score),
                            float(w.change_point_score),
                            bool(w.change_point_detected),
                            str(w.trend_status),
                            Jsonb(w.platform_distribution),
                        ),
                    )
        return len(windows)

    def get_topic_activity(
        self,
        topic_id: str,
        window_size_hours: Optional[float] = None,
    ) -> list[TopicActivityWindow]:
        if window_size_hours is not None:
            sql = """
            SELECT topic_id, time_window, window_size_hours, post_count,
                   cumulative_post_count, arrival_rate, volume_delta, growth_rate,
                   rolling_average, long_rolling_average, z_score,
                   change_point_score, change_point_detected, trend_status,
                   platform_distribution
            FROM topic_activity
            WHERE topic_id = %s AND window_size_hours = %s
            ORDER BY time_window ASC;
            """
            params: tuple[Any, ...] = (topic_id, float(window_size_hours))
        else:
            sql = """
            SELECT topic_id, time_window, window_size_hours, post_count,
                   cumulative_post_count, arrival_rate, volume_delta, growth_rate,
                   rolling_average, long_rolling_average, z_score,
                   change_point_score, change_point_detected, trend_status,
                   platform_distribution
            FROM topic_activity
            WHERE topic_id = %s
            ORDER BY time_window ASC;
            """
            params = (topic_id,)
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() or []
        return [
            TopicActivityWindow(
                topic_id=r["topic_id"],
                time_window=r["time_window"],
                window_size_hours=float(r["window_size_hours"]),
                post_count=int(r["post_count"]),
                cumulative_post_count=int(r["cumulative_post_count"]),
                arrival_rate=float(r["arrival_rate"]),
                volume_delta=float(r["volume_delta"]),
                growth_rate=float(r["growth_rate"]),
                rolling_average=float(r["rolling_average"]),
                long_rolling_average=float(r["long_rolling_average"]),
                z_score=float(r["z_score"]),
                change_point_score=float(r["change_point_score"]),
                change_point_detected=bool(r["change_point_detected"]),
                trend_status=TopicStatus(r["trend_status"]),
                platform_distribution=dict(r.get("platform_distribution") or {}),
            )
            for r in rows
        ]

    def record_evolution_events(self, events: list[TopicEvolutionEvent]) -> int:
        if not events:
            return 0
        sql = """
        INSERT INTO topic_evolution (
            previous_topic_id, current_topic_id, relationship_type,
            similarity_score, cosine_similarity, keyword_overlap,
            composition_overlap, timestamp, metadata
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                for ev in events:
                    cur.execute(
                        sql,
                        (
                            ev.previous_topic_id,
                            ev.current_topic_id,
                            str(ev.relationship_type),
                            float(ev.similarity_score),
                            ev.cosine_similarity,
                            ev.keyword_overlap,
                            ev.composition_overlap,
                            ev.timestamp,
                            Jsonb(ev.metadata),
                        ),
                    )
        return len(events)

    def get_evolution_events(
        self, topic_id: Optional[str] = None
    ) -> list[TopicEvolutionEvent]:
        if topic_id is not None:
            sql = """
            SELECT event_id, previous_topic_id, current_topic_id, relationship_type,
                   similarity_score, cosine_similarity, keyword_overlap,
                   composition_overlap, timestamp, metadata
            FROM topic_evolution
            WHERE previous_topic_id = %s OR current_topic_id = %s
            ORDER BY timestamp ASC, event_id ASC;
            """
            params: tuple[Any, ...] = (topic_id, topic_id)
        else:
            sql = """
            SELECT event_id, previous_topic_id, current_topic_id, relationship_type,
                   similarity_score, cosine_similarity, keyword_overlap,
                   composition_overlap, timestamp, metadata
            FROM topic_evolution
            ORDER BY timestamp ASC, event_id ASC;
            """
            params = ()
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() or []
        return [
            TopicEvolutionEvent(
                event_id=int(r["event_id"]),
                previous_topic_id=r["previous_topic_id"],
                current_topic_id=r["current_topic_id"],
                relationship_type=EvolutionRelationship(r["relationship_type"]),
                similarity_score=float(r["similarity_score"]),
                cosine_similarity=r.get("cosine_similarity"),
                keyword_overlap=r.get("keyword_overlap"),
                composition_overlap=r.get("composition_overlap"),
                timestamp=r["timestamp"],
                metadata=dict(r.get("metadata") or {}),
            )
            for r in rows
        ]

    def save_state(self, key: str, value: dict[str, Any]) -> None:
        sql = """
        INSERT INTO pipeline_state (state_key, state_value, updated_at)
        VALUES (%s, %s, NOW())
        ON CONFLICT (state_key) DO UPDATE SET
            state_value = EXCLUDED.state_value,
            updated_at = NOW();
        """
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (key, Jsonb(value)))

    def load_state(self, key: str) -> Optional[dict[str, Any]]:
        sql = "SELECT state_value FROM pipeline_state WHERE state_key = %s;"
        with self.manager.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (key,))
                row = cur.fetchone()
        return dict(row["state_value"]) if row else None


class InMemoryRepository(BaseRepository):
    """In-memory repository with JSON snapshot persistence for tests & offline fallback."""

    def __init__(self, snapshot_path: Optional[str | Path] = None) -> None:
        self.snapshot_path = Path(snapshot_path) if snapshot_path else None
        self._posts: dict[str, dict[str, Any]] = {}
        self._topics: dict[str, PersistentTopic] = {}
        self._micro_clusters: dict[str, MicroClusterState] = {}
        self._activity: dict[tuple[str, str, float], TopicActivityWindow] = {}
        self._evolution: list[TopicEvolutionEvent] = []
        self._state: dict[str, dict[str, Any]] = {}
        self._next_event_id = 1

        if self.snapshot_path and self.snapshot_path.exists():
            self.load_snapshot(self.snapshot_path)

    def _autosave(self) -> None:
        if self.snapshot_path:
            self.save_snapshot(self.snapshot_path)

    def save_snapshot(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "posts": {
                pid: {
                    **row,
                    "timestamp": row["timestamp"].isoformat()
                    if isinstance(row.get("timestamp"), datetime)
                    else row.get("timestamp"),
                }
                for pid, row in self._posts.items()
            },
            "topics": {
                tid: t.model_dump(mode="json") for tid, t in self._topics.items()
            },
            "micro_clusters": {
                mcid: mc.model_dump(mode="json")
                for mcid, mc in self._micro_clusters.items()
            },
            "activity": [w.model_dump(mode="json") for w in self._activity.values()],
            "evolution": [ev.model_dump(mode="json") for ev in self._evolution],
            "state": self._state,
            "next_event_id": self._next_event_id,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_snapshot(self, path: str | Path) -> None:
        target = Path(path)
        payload = json.loads(target.read_text(encoding="utf-8"))
        self._posts = {}
        for pid, row in payload.get("posts", {}).items():
            item = dict(row)
            if isinstance(item.get("timestamp"), str):
                item["timestamp"] = datetime.fromisoformat(item["timestamp"]).astimezone(
                    timezone.utc
                )
            self._posts[pid] = item
        self._topics = {
            tid: PersistentTopic.model_validate(data)
            for tid, data in payload.get("topics", {}).items()
        }
        self._micro_clusters = {
            mcid: MicroClusterState.model_validate(data)
            for mcid, data in payload.get("micro_clusters", {}).items()
        }
        self._activity = {}
        for data in payload.get("activity", []):
            w = TopicActivityWindow.model_validate(data)
            self._activity[(w.topic_id, w.time_window.isoformat(), w.window_size_hours)] = w
        self._evolution = [
            TopicEvolutionEvent.model_validate(data)
            for data in payload.get("evolution", [])
        ]
        self._state = dict(payload.get("state", {}))
        self._next_event_id = int(payload.get("next_event_id", len(self._evolution) + 1))

    def upsert_posts(self, posts: list[PreprocessedPost]) -> int:
        for p in posts:
            existing = self._posts.get(p.post_id, {})
            meta = dict(p.metadata)
            if p.hashtags:
                meta["hashtags"] = p.hashtags
            self._posts[p.post_id] = {
                "post_id": p.post_id,
                "source_id": p.source_id,
                "text": p.raw_text,
                "clean_text": p.clean_text,
                "platform": p.platform,
                "timestamp": p.timestamp,
                "timestamp_imputed": p.timestamp_imputed,
                "content_hash": p.content_hash,
                "embedding": existing.get("embedding"),
                "embedding_model": existing.get("embedding_model", ""),
                "persistent_topic_id": existing.get("persistent_topic_id"),
                "metadata": meta,
            }
        self._autosave()
        return len(posts)

    def upsert_embeddings(self, embedded_posts: list[EmbeddedPost]) -> int:
        for ep in embedded_posts:
            row = self._posts.setdefault(
                ep.post_id,
                {
                    "post_id": ep.post_id,
                    "source_id": "",
                    "text": "",
                    "clean_text": "",
                    "platform": ep.platform,
                    "timestamp": ep.timestamp,
                    "timestamp_imputed": False,
                    "content_hash": "",
                    "persistent_topic_id": ep.persistent_topic_id,
                    "metadata": dict(ep.metadata),
                },
            )
            row["embedding"] = list(ep.embedding)
            row["embedding_model"] = ep.model_name
            if ep.persistent_topic_id is not None:
                row["persistent_topic_id"] = ep.persistent_topic_id
        self._autosave()
        return len(embedded_posts)

    def get_cached_embeddings(self, post_ids: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for pid in post_ids:
            row = self._posts.get(pid)
            if row and row.get("embedding"):
                out[pid] = list(row["embedding"])
        return out

    def assign_posts_to_topic(self, post_ids: list[str], topic_id: str) -> int:
        updated = 0
        for pid in post_ids:
            if pid in self._posts:
                self._posts[pid]["persistent_topic_id"] = topic_id
                updated += 1
        self._autosave()
        return updated

    def get_posts(
        self,
        topic_id: Optional[str] = None,
        platform: Optional[str] = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        rows = list(self._posts.values())
        if topic_id is not None:
            rows = [r for r in rows if r.get("persistent_topic_id") == topic_id]
        if platform is not None:
            rows = [r for r in rows if r.get("platform") == platform]
        rows.sort(key=lambda r: r["timestamp"])
        return [dict(r) for r in rows[:limit]]

    def find_similar_posts(
        self,
        query_embedding: Sequence[float],
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for row in self._posts.values():
            emb = row.get("embedding")
            if not emb:
                continue
            item = dict(row)
            item["similarity"] = _cosine_similarity(query_embedding, emb)
            scored.append(item)
        scored.sort(key=lambda r: r["similarity"], reverse=True)
        return scored[:limit]

    def upsert_topic(self, topic: PersistentTopic) -> None:
        existing = self._topics.get(topic.topic_id)
        if existing is not None:
            merged = topic.model_copy(
                update={
                    "first_seen": min(existing.first_seen, topic.first_seen),
                    "last_seen": max(existing.last_seen, topic.last_seen),
                }
            )
            self._topics[topic.topic_id] = merged
        else:
            self._topics[topic.topic_id] = topic.model_copy(deep=True)
        self._autosave()

    def get_topic(self, topic_id: str) -> Optional[PersistentTopic]:
        t = self._topics.get(topic_id)
        return t.model_copy(deep=True) if t else None

    def list_topics(
        self, status: Optional[TopicStatus] = None
    ) -> list[PersistentTopic]:
        topics = list(self._topics.values())
        if status is not None:
            topics = [t for t in topics if t.current_status == status]
        topics.sort(key=lambda t: t.last_seen, reverse=True)
        return [t.model_copy(deep=True) for t in topics]

    def find_similar_topics(
        self,
        query_embedding: Sequence[float],
        limit: int = 5,
    ) -> list[tuple[PersistentTopic, float]]:
        scored: list[tuple[PersistentTopic, float]] = []
        for topic in self._topics.values():
            if not topic.representative_embedding:
                continue
            sim = _cosine_similarity(query_embedding, topic.representative_embedding)
            scored.append((topic.model_copy(deep=True), sim))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def save_micro_clusters(
        self,
        micro_clusters: list[MicroClusterState],
        replace_all: bool = False,
    ) -> int:
        if replace_all:
            self._micro_clusters.clear()
        for mc in micro_clusters:
            self._micro_clusters[mc.micro_cluster_id] = mc.model_copy(deep=True)
        self._autosave()
        return len(micro_clusters)

    def load_micro_clusters(
        self, mc_type: Optional[MicroClusterType] = None
    ) -> list[MicroClusterState]:
        items = list(self._micro_clusters.values())
        if mc_type is not None:
            items = [mc for mc in items if mc.micro_cluster_type == mc_type]
        items.sort(key=lambda mc: mc.creation_time)
        return [mc.model_copy(deep=True) for mc in items]

    def upsert_topic_activity(self, windows: list[TopicActivityWindow]) -> int:
        for w in windows:
            key = (w.topic_id, w.time_window.isoformat(), float(w.window_size_hours))
            self._activity[key] = w.model_copy(deep=True)
        self._autosave()
        return len(windows)

    def get_topic_activity(
        self,
        topic_id: str,
        window_size_hours: Optional[float] = None,
    ) -> list[TopicActivityWindow]:
        out = [
            w.model_copy(deep=True)
            for w in self._activity.values()
            if w.topic_id == topic_id
            and (window_size_hours is None or w.window_size_hours == float(window_size_hours))
        ]
        out.sort(key=lambda w: w.time_window)
        return out

    def record_evolution_events(self, events: list[TopicEvolutionEvent]) -> int:
        for ev in events:
            stored = ev.model_copy(
                update={"event_id": ev.event_id or self._next_event_id}
            )
            self._next_event_id = max(self._next_event_id + 1, (stored.event_id or 0) + 1)
            self._evolution.append(stored)
        self._autosave()
        return len(events)

    def get_evolution_events(
        self, topic_id: Optional[str] = None
    ) -> list[TopicEvolutionEvent]:
        events = self._evolution
        if topic_id is not None:
            events = [
                ev
                for ev in events
                if ev.previous_topic_id == topic_id or ev.current_topic_id == topic_id
            ]
        return [ev.model_copy(deep=True) for ev in events]

    def save_state(self, key: str, value: dict[str, Any]) -> None:
        self._state[key] = json.loads(json.dumps(value))
        self._autosave()

    def load_state(self, key: str) -> Optional[dict[str, Any]]:
        val = self._state.get(key)
        return json.loads(json.dumps(val)) if val is not None else None


def create_repository(
    config: Optional[DatabaseConfig] = None,
    allow_fallback: bool = True,
    snapshot_path: Optional[str | Path] = None,
) -> BaseRepository:
    """Create a PostgresRepository if PostgreSQL+pgvector is reachable, else fallback."""
    db_cfg = config or load_config().database
    manager = DatabaseManager(db_cfg)
    ok, msg = manager.is_available()
    if ok:
        logger.info("Using PostgresRepository: %s", msg)
        return PostgresRepository(manager)
    if not allow_fallback:
        raise RuntimeError(msg)
    logger.warning("Falling back to InMemoryRepository (%s)", msg)
    return InMemoryRepository(snapshot_path=snapshot_path)


__all__ = [
    "BaseRepository",
    "PostgresRepository",
    "InMemoryRepository",
    "create_repository",
    "format_vector",
    "parse_vector",
]
