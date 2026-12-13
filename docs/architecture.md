# Dynamic Social Media Topic Clustering & Emerging Trend Detection — Architecture Specification

This document fulfills the **6-item Mandatory Pre-Implementation Checklist** defined in [09-engineering-and-workflow.md](../.agent/09-engineering-and-workflow.md) and establishes the canonical architecture, mathematical design choices, and inter-module contracts for the project.

---

## 1. Existing Workspace Inspection

Observed repository state prior to implementation:

- **Dataset (`data/posts.csv`):** 500 Reddit posts across 5 balanced subreddits (`gaming`: 100, `movies`: 100, `science`: 100, `space`: 100, `sports`: 100) with columns `post_id,text,timestamp,subreddit,engagement`.
  - Observed timestamp range: `2026-09-15T16:14:09.782Z` to `2026-10-22T10:43:00.201Z` (~36.8 days).
  - Observed data quality edge cases: **2 rows have missing (`NaN`) timestamps**, 0 null texts, 0 exact duplicate texts. Preprocessing must handle missing/invalid timestamps gracefully without dropping or crashing the stream unless configured to drop.
  - Per project direction, live social media scraping/collection is skipped for the primary dataset; however, the ingestion layer implements an extensible `BaseDataSource` adapter interface so live Reddit/YouTube/X adapters can plug in without modifying downstream modules.
- **Seed raw files (`raw_data/`):** Individual subreddit CSVs (`reddit_posts_*.csv`).
- **Support utilities (`support/`):** Legacy CSV combiner and browser console extraction scripts.
- **Entrypoint & metadata:** `main.py` (placeholder), `README.md`, `requirements.txt` (previously empty), `agent.md`, and `.agent/01..09*.md` specification files.
- **Runtime environment:** Python 3.13, `pydantic` v2, `PyYAML`, `psycopg` v3 / `psycopg2`, `SQLAlchemy`, `scikit-learn`, `scipy`, `sentence-transformers`, `fastapi`, `uvicorn`, `pytest`, and Google Colab CLI (`colab`) for GPU-accelerated SBERT/KeyBERT execution.

---

## 2. Proposed Directory Structure

```text
Machine-Learning-Project-CSE445/
├── config/
│   └── default.yaml                # All model, DenStream, tracking, labeling, trend, DB, API settings
├── data/
│   └── posts.csv                   # 500-post Reddit dataset
├── docs/
│   ├── architecture.md             # This document (6-item pre-implementation analysis & contracts)
│   └── evaluation_results.md       # Generated evaluation & comparative experiment report
├── scripts/
│   ├── colab_embed_posts.py        # ASCII-only Colab T4 GPU SBERT embedding runner
│   └── colab_keybert.py            # ASCII-only Colab T4 GPU KeyBERT runner
├── artifacts/
│   ├── posts_embeddings.npz        # Cached 384-dim SBERT embeddings from Colab T4
│   ├── embed_summary.json          # Embedding verification metadata
│   ├── topic_assignments.json      # Discovered topic assignments for remote KeyBERT
│   ├── topic_keywords.json         # Extracted KeyBERT keywords per topic
│   └── evaluation_report.json      # Structured clustering & trend evaluation metrics
├── src/
│   ├── __init__.py
│   ├── config.py                   # YAML + environment-variable configuration loader
│   ├── schemas.py                  # Canonical Pydantic v2 inter-module data contracts
│   ├── preprocessing/              # Extensible loader, text cleaner, deduplicator, timestamp handler
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   ├── cleaner.py
│   │   └── deduplicator.py
│   ├── embeddings/                 # SBERT embedding wrapper, cache, Colab runner helper
│   ├── clustering/                 # True incremental DenStream (micro-clusters + offline macro-clustering)
│   ├── tracking/                   # Persistent topic identity matcher & evolution lineage tracker
│   ├── labeling/                   # Per-topic KeyBERT extractor & configurable LLM labeler
│   ├── trends/                     # Independent temporal aggregator, 4 indicators, 5-state classifier
│   ├── db/                         # PostgreSQL + pgvector migrations, pool/connection, repository
│   │   ├── __init__.py
│   │   ├── connection.py
│   │   ├── migrate.py
│   │   ├── repository.py
│   │   └── migrations/
│   │       └── 001_init.sql
│   ├── evaluation/                 # Clustering metrics, chronological trend harness, OPTICS/HDBSCAN baselines
│   ├── pipeline/                   # End-to-end streaming orchestrator with restart recovery
│   ├── api/                        # FastAPI backend exposing topics, trends, evolution, posts
│   └── dashboard/                  # Interactive Topic Discovery & Emerging Trend dashboard
├── tests/
│   ├── test_preprocessing.py
│   ├── test_db.py
│   ├── test_embeddings.py
│   ├── test_denstream.py
│   ├── test_tracking.py
│   ├── test_labeling.py
│   ├── test_trends.py
│   ├── test_evaluation.py
│   └── test_pipeline_api.py
├── docker-compose.yml              # Reproducible PostgreSQL + pgvector container
├── .env.example                    # Secret/environment variable template (no real secrets)
├── pyproject.toml
├── requirements.txt
└── main.py
```

---

## 3. Sequential Implementation Milestones

| Milestone | Scope | Key Verification Gate |
| :--- | :--- | :--- |
| **M1 — Foundation & Contracts** | `docs/architecture.md`, `config/default.yaml`, `.env.example`, `requirements.txt`, `pyproject.toml`, `src/config.py`, `src/schemas.py` | Config & schema validation tests; all modules aligned on canonical contracts |
| **M2 — Preprocessing & Ingestion Adapter** | `src/preprocessing/` (`BaseDataSource`, `CSVLoader`, cleaner, deduplicator, timestamp policy) | `pytest tests/test_preprocessing.py` on synthetic edge cases + real 500-row `data/posts.csv` |
| **M3 — PostgreSQL + pgvector Persistence** | `docker-compose.yml`, `src/db/migrations/001_init.sql`, `migrate.py`, `connection.py`, `repository.py` | `pytest tests/test_db.py` verifying 5 tables, `VECTOR(384)`, cosine & B-tree indexes, restart recovery |
| **M4 — Semantic Embeddings (Colab T4)** | `src/embeddings/`, `scripts/colab_embed_posts.py`, `artifacts/posts_embeddings.npz` | Verified `(500, 384)` float32 unit-norm vectors generated on Colab T4 GPU + unit tests |
| **M5 — DenStream & Persistent Topic Tracking** | `src/clustering/` (all 8 DenStream mechanisms) & `src/tracking/` (multi-signal matching, splits/merges) | `pytest tests/test_denstream.py tests/test_tracking.py` + calibration on real SBERT embeddings |
| **M6 — Topic Labeling (KeyBERT + LLM)** | `src/labeling/` (per-topic KeyBERT + cached/triggered configurable LLM labeler) + Colab KeyBERT run | `pytest tests/test_labeling.py` + `artifacts/topic_keywords.json` |
| **M7 — Emerging Trend Detection & Evaluation** | `src/trends/` (aggregator, 4 indicators, 5-state classifier) & `src/evaluation/` (chronological eval + OPTICS/HDBSCAN baselines) | `pytest tests/test_trends.py tests/test_evaluation.py` + `docs/evaluation_results.md` |
| **M8 — End-to-End Pipeline, API & Dashboard** | `src/pipeline/`, `src/api/`, `src/dashboard/` | Full pipeline replay, restart recovery test, API & UI verification |

---

## 4. Technical Uncertainties & High-Dimensional DenStream Analysis

### 4.1 DenStream in 384-Dimensional SBERT Space

Standard DenStream was introduced on low-dimensional Euclidean streams (typically $d \le 20$). Applying it directly to **384-dimensional** `all-MiniLM-L6-v2` embeddings introduces four concrete mathematical challenges that our design explicitly addresses:

1. **Distance Concentration & Metric Choice (Cosine vs. Euclidean on Unit Sphere):**
   - In 384 dimensions, raw unnormalized Euclidean distances concentrate tightly around their mean, reducing contrast between near and far neighbors.
   - By **L2-normalizing** every SBERT embedding ($\|x\|_2 = 1$), Euclidean distance becomes an exact monotonic transformation of cosine distance:
     $$\|u - v\|_2 = \sqrt{2(1 - \cos(u, v))} \in [0, 2]$$
   - Reference mapping on the unit hypersphere:
     - $\cos(u, v) = 0.80 \iff \|u - v\|_2 \approx 0.632$
     - $\cos(u, v) = 0.70 \iff \|u - v\|_2 \approx 0.775$
     - $\cos(u, v) = 0.60 \iff \|u - v\|_2 \approx 0.894$
     - $\cos(u, v) = 0.50 \iff \|u - v\|_2 = 1.000$
   - Therefore, Euclidean radius checks on L2-normalized vectors preserve exact DenStream CF-vector additivity while operating in cosine geometry.

2. **Micro-Cluster Center, $CF^2$, and Radius Behavior on Unit Vectors:**
   - A micro-cluster maintains decayed weight $w$, linear sum $CF^1 = \sum_i 2^{-\lambda(t - t_i)} x_i \in \mathbb{R}^{384}$, and squared norm sum $CF^2 = \sum_i 2^{-\lambda(t - t_i)} \|x_i\|_2^2 \in \mathbb{R}_{\ge 0}$ (or element-wise squared sum whose sum equals scalar $CF^2$).
   - Center: $c = CF^1 / w$. Note that $\|c\|_2 \le 1$ by convexity (strictly $< 1$ whenever points differ).
   - RMS Radius:
     $$r = \sqrt{\max\!\left(0,\; \frac{CF^2}{w} - \|c\|_2^2\right)}$$
   - Because $\|x_i\|_2^2 = 1$ for unit vectors, $CF^2 / w = 1$ identically, so $r = \sqrt{\max(0, 1 - \|c\|_2^2)}$ — which is directly bounded in $[0, 1]$! Even two moderately related posts ($\cos = 0.5$) have $r = \sqrt{1 - 0.75} = 0.50$, and a coherent topic with average pairwise cosine $\approx 0.45$ has $r \approx 0.74$.
   - Clamping the radicand with `max(0.0, ...)` is mandatory to eliminate `NaN` from IEEE-754 floating-point drift on single-point micro-clusters where $CF^2/w - \|c\|_2^2 \approx -10^{-7}$.
   - **Implication for $\epsilon$:** Unlike low-dimensional benchmarks where $\epsilon \in [0.05, 0.2]$, 384-dim unit-normalized SBERT micro-clusters require $\epsilon \in [0.55, 0.85]$ (default starting point `0.75`, to be empirically verified and calibrated on `data/posts.csv` SBERT embeddings in Milestone 5).

3. **Temporal Decay $\lambda$ and Stream Clock Units ($\Delta t$):**
   - Decay factor is $f(\Delta t) = 2^{-\lambda \Delta t}$ where $\Delta t = (t_{\text{now}} - t_{\text{last}})$ is measured in **hours** from actual post timestamps (not arrival index ticks), ensuring real-time bursty vs. slow streams behave accurately.
   - Half-life is $t_{1/2} = 1 / \lambda$ hours. For our 36.8-day (~883-hour) dataset, setting $\lambda = 0.005\text{ h}^{-1}$ yields $t_{1/2} = 200\text{ hours}$ (~8.3 days), allowing topics active over a week to retain core density while stale topics decay below $\beta \cdot \mu$ over ~2–3 weeks.
   - Outlier lifespan pruning follows Cao et al.'s DenStream formula $\xi(t, t_0) = \frac{2^{-\lambda(t - t_0 + T_p)} - 1}{2^{-\lambda T_p} - 1}$ with $T_p = \lceil \frac{1}{\lambda} \log_2 \frac{\beta \mu}{\beta \mu - 1} \rceil$ (with safe guard when $\beta\mu \le 1$).

4. **Cluster-Matching & Identity Stability Across Passes:**
   - Because offline macro-clustering runs periodically over evolving p-micro-clusters, ephemeral macro-cluster IDs can permute, split, or merge.
   - Relying solely on centroid cosine similarity is fragile for borderline cases (e.g., $\cos \in [0.55, 0.75]$) or broad subreddits.
   - Mitigation: `src/tracking/` combines **4 signals** — centroid cosine similarity, KeyBERT keyword overlap, shared post/p-micro-cluster composition overlap, and temporal continuity — with separate `continuation_threshold`, `split_merge_threshold`, and `dormant_reactivation_threshold` values in `config/default.yaml`.

5. **Trend Detection Independence & Noise Guards:**
   - Outlier micro-clusters can fluctuate wildly due to single viral threads or spam. Trend detection operates strictly on `PersistentTopic` time windows, requires minimum post volume + consecutive active windows, normalizes growth/z-scores against each topic's own baseline, and distinguishes newly discovered `emerging` topics from reactivated `trending` topics.

---

## 5. Required APIs, Dependencies, and External Services

| Layer | Technology / Service | Configuration & Notes |
| :--- | :--- | :--- |
| **Core Python Runtime** | Python 3.11+ (`pydantic>=2.0`, `PyYAML`, `python-dotenv`, `numpy`, `pandas`, `scipy`, `scikit-learn`) | Deterministic seeds configured in `config/default.yaml` |
| **Semantic Embeddings & Keywords** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim), `keybert` | Heavy inference executed on Google Colab T4 GPU via `colab` CLI; local cache in `artifacts/` |
| **LLM Topic Labeling** | Configurable provider: OpenAI-compatible HTTP API, Gemini API, Ollama local runtime, or grounded deterministic fallback | API keys loaded strictly from `.env` (`LLM_API_KEY`, `GEMINI_API_KEY`, etc.); never hardcoded |
| **Database & Vector Store** | **PostgreSQL 16/18 + `pgvector`** (`psycopg[binary]`, `pgvector`) | Single database; reproducible via `docker-compose.yml` (`pgvector/pgvector:pg16`) or local Postgres with `pgvector` |
| **API & Dashboard** | `fastapi`, `uvicorn`, dashboard frontend (Streamlit or FastAPI + modern web UI) | Reads persisted topics, activity windows, evolution events, and posts |
| **Testing** | `pytest` | Unit + integration tests per module |

---

## 6. Inter-Module Communication & Data Contracts

All modules exchange strongly typed Pydantic v2 models defined in [src/schemas.py](../src/schemas.py). Every model supports JSON/dict serialization (`model_dump()` / `model_validate()`) and accepts NumPy vectors transparently.

```text
[Ingestion: BaseDataSource / CSVLoader]
        │  PostRecord (source_id, platform, raw_text, timestamp?, metadata)
        ▼
[Preprocessing: Cleaner + Deduplicator + TimestampHandler]
        │  PreprocessedPost (post_id, source_id, platform, raw_text, clean_text,
        │                    timestamp [UTC], timestamp_imputed, content_hash, hashtags, metadata)
        ▼
[Embeddings: SBERT / Colab Cache]  ◄──────────►  [PostgreSQL + pgvector: posts table]
        │  EmbeddedPost (post_id, timestamp, embedding[384], model_name, platform, metadata)
        ▼
[Dynamic Clustering: DenStream]    ◄──────────►  [PostgreSQL: micro_clusters table]
        │  MicroClusterState (micro_cluster_id, micro_cluster_type, cf1[384], cf2,
        │                     weight, center[384], radius, creation_time, last_updated, post_ids)
        │  MacroCluster (macro_cluster_id [ephemeral], micro_cluster_ids, post_ids,
        │                centroid[384], total_weight, post_count, created_at)
        ▼
[Topic Identity & Evolution: TopicTracker]  ◄──► [PostgreSQL: topics, topic_evolution tables]
        │  PersistentTopic (topic_id, topic_name, description, representative_embedding[384],
        │                   keywords, first_seen, last_seen, current_status, post_count, ...)
        │  TopicEvolutionEvent (previous_topic_id, current_topic_id,
        │                       relationship_type [continuation|split|merge], similarity_score, timestamp)
        ▼
[Topic Representation & Labeling: KeyBERT + LLM]
        │  TopicLabelResult (topic_id, topic_name, description, main_subject, subtopics,
        │                    keywords, representative_post_ids, provider, trigger_reason, cached)
        ▼
[Emerging Trend Detection (Independent of DenStream)] ◄──► [PostgreSQL: topic_activity table]
        │  TopicActivityWindow (topic_id, time_window, window_size_hours, post_count,
        │                       cumulative_post_count, arrival_rate, growth_rate,
        │                       rolling_average, z_score, change_point_score, trend_status, ...)
        │  TrendClassification (topic_id, status [emerging|trending|stable|declining|dormant],
        │                       is_newly_discovered, is_reactivated, indicators..., reason)
        ▼
[FastAPI & Visualization Dashboard]
```

### Key Contract Invariants

1. **Global Post Identity:** `PreprocessedPost.post_id` is deterministic and globally unique across platforms (`"{platform}:{source_id}"`, e.g., `"reddit:1"`).
2. **Raw Text Preservation:** `raw_text` is never overwritten by `clean_text`; both are persisted.
3. **1-to-1 Embedding Traceability:** `EmbeddedPost.post_id` maps 1-to-1 to `posts.post_id` with a 384-dimensional float32 L2-normalized vector.
4. **Ephemeral vs. Persistent IDs:** `MacroCluster.macro_cluster_id` is ephemeral per clustering pass; only `PersistentTopic.topic_id` is persisted across time and consumed by Trend Detection, Labeling, and the Dashboard.
5. **Exact DenStream Restart Recovery:** `MicroClusterState` stores `cf1`, `cf2` (plus optional element-wise `cf2_vec`), `weight`, `creation_time`, `last_updated`, `micro_cluster_type`, and `post_ids`, allowing exact reconstruction of DenStream state from PostgreSQL without re-clustering from scratch.
6. **Trend Independence:** `src/trends/` consumes only `PersistentTopic` metadata and timestamped `(post_id, topic_id, platform, timestamp)` records — never DenStream internals or outlier micro-clusters.
