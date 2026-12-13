-- Migration 001: Initial PostgreSQL + pgvector schema for
-- Dynamic Social Media Topic Clustering & Emerging Trend Detection.
-- Implements all 5 required entities (posts, topics, micro_clusters,
-- topic_activity, topic_evolution) plus pipeline_state for crash recovery.

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Persistent Topics
CREATE TABLE IF NOT EXISTS topics (
    topic_id                TEXT PRIMARY KEY,
    topic_name              TEXT NOT NULL DEFAULT '',
    description             TEXT NOT NULL DEFAULT '',
    main_subject            TEXT NOT NULL DEFAULT '',
    subtopics               JSONB NOT NULL DEFAULT '[]'::jsonb,
    representative_embedding VECTOR(384),
    keywords                TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    first_seen              TIMESTAMPTZ NOT NULL,
    last_seen               TIMESTAMPTZ NOT NULL,
    current_status          TEXT NOT NULL DEFAULT 'emerging'
                            CHECK (current_status IN ('emerging', 'trending', 'stable', 'declining', 'dormant')),
    post_count              INTEGER NOT NULL DEFAULT 0 CHECK (post_count >= 0),
    platform_distribution   JSONB NOT NULL DEFAULT '{}'::jsonb,
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Social Media Posts (1-to-1 with 384-dim SBERT embedding)
CREATE TABLE IF NOT EXISTS posts (
    post_id                 TEXT PRIMARY KEY,
    source_id               TEXT NOT NULL DEFAULT '',
    text                    TEXT NOT NULL,
    clean_text              TEXT NOT NULL DEFAULT '',
    platform                TEXT NOT NULL,
    timestamp               TIMESTAMPTZ NOT NULL,
    timestamp_imputed       BOOLEAN NOT NULL DEFAULT FALSE,
    content_hash            TEXT NOT NULL DEFAULT '',
    embedding               VECTOR(384),
    embedding_model         TEXT NOT NULL DEFAULT 'sentence-transformers/all-MiniLM-L6-v2',
    persistent_topic_id     TEXT REFERENCES topics(topic_id) ON DELETE SET NULL,
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. DenStream Micro-Clusters (exact CF1 / CF2 / weight state for restart recovery)
CREATE TABLE IF NOT EXISTS micro_clusters (
    micro_cluster_id        TEXT PRIMARY KEY,
    micro_cluster_type      TEXT NOT NULL
                            CHECK (micro_cluster_type IN ('potential', 'outlier')),
    cf1                     VECTOR(384) NOT NULL,
    cf2                     DOUBLE PRECISION NOT NULL,
    cf2_vec                 DOUBLE PRECISION[],
    weight                  DOUBLE PRECISION NOT NULL CHECK (weight >= 0.0),
    center                  VECTOR(384) NOT NULL,
    radius                  DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (radius >= 0.0),
    associated_topic_id     TEXT REFERENCES topics(topic_id) ON DELETE SET NULL,
    creation_time           TIMESTAMPTZ NOT NULL,
    last_updated            TIMESTAMPTZ NOT NULL,
    post_ids                TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- 4. Topic Activity (configurable time-window metrics and trend indicators)
CREATE TABLE IF NOT EXISTS topic_activity (
    topic_id                TEXT NOT NULL REFERENCES topics(topic_id) ON DELETE CASCADE,
    time_window             TIMESTAMPTZ NOT NULL,
    window_size_hours       DOUBLE PRECISION NOT NULL DEFAULT 24.0 CHECK (window_size_hours > 0.0),
    post_count              INTEGER NOT NULL DEFAULT 0 CHECK (post_count >= 0),
    cumulative_post_count   INTEGER NOT NULL DEFAULT 0 CHECK (cumulative_post_count >= 0),
    arrival_rate            DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    volume_delta            DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    growth_rate             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rolling_average         DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    long_rolling_average    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    z_score                 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    change_point_score      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    change_point_detected   BOOLEAN NOT NULL DEFAULT FALSE,
    trend_status            TEXT NOT NULL DEFAULT 'stable'
                            CHECK (trend_status IN ('emerging', 'trending', 'stable', 'declining', 'dormant')),
    platform_distribution   JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (topic_id, time_window, window_size_hours)
);

-- 5. Topic Evolution (persistent lineage: continuation, split, merge)
CREATE TABLE IF NOT EXISTS topic_evolution (
    event_id                BIGSERIAL PRIMARY KEY,
    previous_topic_id       TEXT NOT NULL REFERENCES topics(topic_id) ON DELETE CASCADE,
    current_topic_id        TEXT NOT NULL REFERENCES topics(topic_id) ON DELETE CASCADE,
    relationship_type       TEXT NOT NULL
                            CHECK (relationship_type IN ('continuation', 'split', 'merge')),
    similarity_score        DOUBLE PRECISION NOT NULL,
    cosine_similarity       DOUBLE PRECISION,
    keyword_overlap         DOUBLE PRECISION,
    composition_overlap     DOUBLE PRECISION,
    timestamp               TIMESTAMPTZ NOT NULL,
    metadata                JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- 6. Pipeline Watermarks & Crash-Recovery State
CREATE TABLE IF NOT EXISTS pipeline_state (
    state_key               TEXT PRIMARY KEY,
    state_value             JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =========================================================================
-- Vector Indexes (pgvector HNSW with cosine distance operator)
-- =========================================================================
CREATE INDEX IF NOT EXISTS idx_posts_embedding_hnsw
    ON posts USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_topics_representative_embedding_hnsw
    ON topics USING hnsw (representative_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_micro_clusters_center_hnsw
    ON micro_clusters USING hnsw (center vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- =========================================================================
-- Relational B-Tree Indexes & Deduplication Constraints
-- =========================================================================
CREATE INDEX IF NOT EXISTS idx_posts_timestamp
    ON posts (timestamp);

CREATE INDEX IF NOT EXISTS idx_posts_platform
    ON posts (platform);

CREATE INDEX IF NOT EXISTS idx_posts_persistent_topic_id
    ON posts (persistent_topic_id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_posts_content_hash_unique
    ON posts (content_hash)
    WHERE content_hash <> '';

CREATE INDEX IF NOT EXISTS idx_topics_current_status
    ON topics (current_status);

CREATE INDEX IF NOT EXISTS idx_topics_last_seen
    ON topics (last_seen);

CREATE INDEX IF NOT EXISTS idx_micro_clusters_type
    ON micro_clusters (micro_cluster_type);

CREATE INDEX IF NOT EXISTS idx_micro_clusters_topic_id
    ON micro_clusters (associated_topic_id);

CREATE INDEX IF NOT EXISTS idx_topic_activity_topic_window
    ON topic_activity (topic_id, time_window);

CREATE INDEX IF NOT EXISTS idx_topic_evolution_prev_curr
    ON topic_evolution (previous_topic_id, current_topic_id);

CREATE INDEX IF NOT EXISTS idx_topic_evolution_timestamp
    ON topic_evolution (timestamp);
