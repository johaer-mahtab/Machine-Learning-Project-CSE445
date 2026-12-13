# Database Architecture (PostgreSQL + pgvector)

Covers **Section 5 (Database Architecture)** of the specification.

---

## 1. Storage Engine Policy

- **Primary Database:** **PostgreSQL** with the **`pgvector`** extension.
- **Single-Database Rule:** Avoid introducing multiple databases (e.g., separate vector DBs, MongoDB, or Neo4j) unless there is a demonstrated technical necessity.
- Keep topic metadata, persistent topic identities, micro-cluster state, and historical activity relationally accessible.
- Avoid duplicating large 384-dimensional embedding vectors unnecessarily across tables.
- Support **database migrations** (e.g., Alembic or SQL migration scripts) and **incremental persistence / recovery** after application restarts.

---

## 2. Required Data Entities & Schemas

### `Posts`
- `post_id` (Primary Key; unique across platforms)
- `text` (original post text; optionally store normalized/cleaned text alongside or in metadata/column without losing original text)
- `platform` (source platform identifier, e.g., `reddit`, `youtube`, `x`)
- `timestamp` (UTC timestamp of post creation/ingestion)
- `embedding` (`VECTOR(384)` via `pgvector`, nullable only prior to embedding stage or indexed after generation)
- `persistent_topic_id` (Foreign Key -> `Topics.topic_id`, nullable for noise/unassigned posts)
- `metadata` (`JSONB` for subreddit, engagement, author/source IDs, cleaning flags, etc.)

### `Topics`
- `topic_id` (Primary Key; persistent topic identity)
- `topic_name` (human-readable LLM label)
- `description` (short LLM description; main subject / subtopics in structured columns or metadata)
- `representative_embedding` (`VECTOR(384)` centroid / representative vector)
- `keywords` (KeyBERT-extracted keywords/phrases, e.g., `TEXT[]` or `JSONB`)
- `first_seen` (timestamp of earliest associated post/appearance)
- `last_seen` (timestamp of most recent activity)
- `current_status` (`emerging`, `trending`, `stable`, `declining`, `dormant`)
- `post_count` (total associated post count)

### `Micro-clusters`
- `micro_cluster_id` (Primary Key)
- `micro_cluster_type` (`potential` or `outlier`)
- **DenStream statistics** (linear sum $CF^1$ / center, squared sum $CF^2$ / radius, decayed weight $w$, or structured vector/numeric columns required for exact restart recovery)
- `associated_topic_id` (Foreign Key -> `Topics.topic_id`, nullable for outlier or unmapped micro-clusters)
- `creation_time` (timestamp when micro-cluster was initialized)
- `last_updated` (timestamp of last update/decay)

### `Topic Activity`
- `topic_id` (Foreign Key -> `Topics.topic_id`)
- `time_window` (window start timestamp / interval bucket; composite key with `topic_id` and window granularity)
- `post_count` (posts in that window)
- `growth_rate` (calculated growth metric)
- `rolling_average` (smoothed activity value)
- `z_score` (standardized activity anomaly score)
- `trend_status` (classified state for that window)

### `Topic Evolution`
- `previous_topic_id` (Foreign Key -> `Topics.topic_id`)
- `current_topic_id` (Foreign Key -> `Topics.topic_id`)
- `relationship_type` (`continuation`, `split`, or `merge`)
- `similarity_score` (cosine / composite matching score)
- `timestamp` (when the transition/event was recorded)

---

## 3. Indexing & Performance Guidelines

- Create appropriate **`pgvector` indexes** (e.g., HNSW or IVFFlat with cosine operator `vector_cosine_ops`) on `Posts.embedding` and `Topics.representative_embedding`.
- Create B-tree indexes on `Posts(timestamp)`, `Posts(platform)`, `Posts(persistent_topic_id)`, `Topic Activity(topic_id, time_window)`, and `Topic Evolution(previous_topic_id, current_topic_id)`.
- Deduplicate incoming posts using a unique source/content key or constraint before generating embeddings.
