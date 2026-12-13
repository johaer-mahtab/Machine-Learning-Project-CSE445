# Ingestion, Preprocessing & Semantic Embeddings

Covers **Section 2A (Data Collection and Preprocessing)** and **Section 2B (Semantic Embedding Generation)** of the specification.

---

## 1. Data Collection and Preprocessing (2A)

### Supported Sources & Compliance
- Collect public social media posts from multiple platforms.
- Potential sources:
  - Reddit
  - YouTube
  - X (subject to API access)
  - Other platforms with accessible public data and permitted APIs.
- **Compliance Constraint:** Use platform APIs or permitted public datasets only. **Never** bypass authentication, access controls, or platform restrictions.
- **Existing Seed Data:** `raw_data/` currently contains Reddit CSV files (`reddit_posts_gaming.csv`, `reddit_posts_movies.csv`, `reddit_posts_science.csv`, `reddit_posts_space.csv`, `reddit_posts_sports.csv`) and `combined_raw_data.csv` with schema `post_id,text,timestamp,subreddit,engagement`. Note that multi-platform support still requires explicit `platform` metadata and extensible platform adapters.

### Functional Requirements
- **Preserve Raw Text:** Store the original, unmodified post text alongside cleaned/normalized text.
- **Timestamps:** Record timestamps accurately and handle missing or invalid timestamps gracefully (log, impute/flag, or reject according to configured policy without crashing the stream).
- **Platform Metadata:** Record source platform information (`platform`) and platform-specific metadata (e.g., subreddit, engagement, author/channel metadata if public/permitted).
- **Unique Identification:** Assign a globally unique `post_id` across platforms.
- **Deduplication:** Detect and remove duplicate posts before embedding/clustering.
- **Text Cleaning:** Perform appropriate cleaning/normalization while **preserving meaningful semantic signals** such as hashtags and relevant named entities.
- **Extensible Ingestion Layer:** Design platform collectors behind a common interface/adapter pattern so additional platforms can be integrated independently without altering downstream modules.

---

## 2. Semantic Embedding Generation (2B)

### Model & Library
- **Library:** Sentence-BERT via `sentence-transformers`.
- **Initial Model:** `sentence-transformers/all-MiniLM-L6-v2` (produces **384-dimensional** embeddings).
- **Configurability:** Keep the embedding model name, batch size, device, and normalization settings in configuration files so alternative models can be evaluated later.

### Functional Requirements
- Convert every preprocessed post into a 384-dimensional semantic embedding.
- Support **batch embedding generation** (for historical backfills and evaluation datasets).
- Support **incremental / streaming processing** for newly arriving posts.
- **Cache / Persist Embeddings:** Store generated embeddings in PostgreSQL (`pgvector`) or cache layer to avoid unnecessary recomputation on restarts or re-clustering experiments.
- **Traceability:** Preserve the exact 1-to-1 relationship between each embedding vector and its original post (`post_id`).

### Hard Constraint
- **Do not** replace semantic embeddings with TF-IDF or bag-of-words representations for the primary clustering pipeline.

---

## 3. Module Interfaces

- **Ingestion Output -> Preprocessing:** Raw post records (`source_id`, `platform`, `raw_text`, `timestamp`, `metadata`).
- **Preprocessing Output -> Embedding & Persistence:** Normalized post objects with unique `post_id`, `raw_text`, `clean_text`, `platform`, validated `timestamp`, `metadata`.
- **Embedding Output -> DenStream & Persistence:** `(post_id, timestamp, embedding[384])` plus persistence confirmation.
