# Dynamic Social Media Topic Clustering & Emerging Trend Detection

**CSE445 Machine Learning Project**

| Name | ID |
| :--- | :--- |
| Johaer Mahtab Prodhan | 241 3537 642 |
| Abidjan Hossain Iqra | 232 2440 642 |

This project takes timestamped social media posts as a chronological stream, groups similar discussions into topics without needing to know how many topics exist beforehand, tracks how those topics change over time, and highlights which ones are newly emerging or trending. Everything is presented in an interactive web dashboard.

---

## Why We Built This

Traditional clustering methods (such as K-Means or standard batch clustering) assume all data is available upfront and that the number of topics is fixed. On social media, conversations shift continuously: new stories break, older discussions fade away, and two separate threads may merge or split over time.

To handle this naturally, our system processes posts in time order as a stream, lets older discussions gradually lose weight, keeps persistent IDs for topics across updates, and separates trend detection from clustering so volume spikes can be measured cleanly over time.

---

## How the System Works

```
Posts -> Sentence-BERT Embeddings -> DenStream Clustering -> Topic Tracking & Labeling -> Trend Detection -> Dashboard
```

1. **Clean & Prepare Posts:** Loads timestamped posts (currently a 500-post Reddit dataset spanning `gaming`, `movies`, `science`, `space`, and `sports`), cleans noisy text while keeping helpful signals such as hashtags, and removes duplicates.
2. **Capture Meaning (Sentence-BERT):** Converts each post into a semantic vector (`all-MiniLM-L6-v2`) so posts about the same subject group together even when they use different words.
3. **Discover Topics Over Time (DenStream):** Clusters posts incrementally as they arrive. Older posts decay over time, letting new topics form and inactive ones fade without choosing a fixed cluster count in advance.
4. **Track Evolution & Generate Labels:** Matches topics across clustering passes to record when a topic continues, splits, merges, or reappears after going quiet. KeyBERT extracts representative keywords, and an LLM (or a built-in grounded fallback) generates readable titles and short descriptions.
5. **Detect Trends & Visualize:** A separate time-series module monitors post volume per topic over time and classifies each topic as `emerging`, `trending`, `stable`, `declining`, or `dormant`—explicitly separating brand-new emerging topics from older topics that are trending again.

---

## What the Dashboard Shows

- **Topic Explorer:** Readable topic titles, short summaries, extracted keywords, post counts, platform tags, and representative example posts.
- **Emerging & Trending Monitor:** Time-series activity charts that clearly distinguish newly discovered (`NEW · Emerging`) topics from older reactivated (`REACTIVATED · Trending`) ones.
- **Topic Evolution Map:** Visual lineage graph showing when topics continue, split, or merge over time.
- **Interactive Filtering:** Real-time search, status/platform/date filters, and a slide-over detail drawer to inspect any topic closely.

---

## Evaluation Summary

- **Clustering comparison:** Benchmarked incremental DenStream against batch baselines (OPTICS and HDBSCAN) on the 500-post dataset.
- **Parameter sensitivity:** Tested how DenStream's main parameters (`epsilon`, `beta`, `mu`, `decay_lambda`) affect cluster count, noise ratio, and topic coherence.
- **Trend detection tests:** Evaluated on 20 chronological scenarios (new topics, sudden surges, one-off spikes, flat high-volume topics, and reactivated dormant topics) to verify accurate trend classification without false alarms from brief noise spikes.

For full tables and methodology, see [docs/evaluation_results.md](docs/evaluation_results.md) and [docs/architecture.md](docs/architecture.md).

---

## Repository Overview

| Path | Purpose |
| :--- | :--- |
| `data/` | Input dataset (`posts.csv`, 500 timestamped posts across 5 subreddits) |
| `src/` | Core modules: preprocessing, embeddings, DenStream clustering, topic tracking, labeling, trend detection, database, evaluation, pipeline, API, and dashboard |
| `scripts/` | Helper scripts for running Sentence-BERT and KeyBERT on Google Colab T4 GPU |
| `config/` | Default pipeline, clustering, labeling, and trend hyperparameters (`default.yaml`) |
| `artifacts/` | Cached embeddings, model checkpoints, pipeline output snapshots, and evaluation reports |
| `docs/` | Detailed architecture notes (`architecture.md`) and experiment results (`evaluation_results.md`) |
| `tests/` | Automated unit and end-to-end tests (`pytest`) |
| `main.py` | Command-line entry point to check status, run the pipeline, evaluate, and launch the dashboard |

---

## Getting Started & Technical Reference

### 1. Quick Start (Local Setup)

**Prerequisites:**
- Python **3.11+** (tested on Python 3.13)
- Optional: Docker Desktop (for PostgreSQL + `pgvector`)
- Optional: Google Colab CLI (`colab`) for GPU-accelerated Sentence-BERT embedding and KeyBERT extraction

> **Note:** Docker and PostgreSQL are **optional**. If PostgreSQL is not running locally, the pipeline and dashboard automatically fall back to an in-memory store backed by atomic JSON snapshots (`artifacts/pipeline_output.json` and `artifacts/pipeline_checkpoint.json`).

**Install dependencies:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Configure environment variables:**
Copy `.env.example` to `.env` and adjust any credentials you want to use (never commit `.env`):
```powershell
Copy-Item .env.example .env
```
Key variables loaded via `src/config.py`:
- `DATABASE_URL` or `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`
- `LLM_PROVIDER` (`openai_compatible` | `gemini` | `ollama` | `fallback`)
- `LLM_MODEL`, `LLM_API_BASE`, `LLM_API_KEY` (or `GEMINI_API_KEY` / `OLLAMA_API_BASE`)
- `LOG_LEVEL` (`INFO`, `DEBUG`, etc.)

---

### 2. Running the Pipeline & Dashboard

All workflows are run through `main.py`:

```powershell
# Check system, database, and cached artifact status
python main.py status

# Run the pipeline from scratch on data/posts.csv + cached embeddings
python main.py run-pipeline --fresh

# Resume incrementally from the saved checkpoint (skips already-processed posts)
python main.py run-pipeline

# Start the FastAPI backend and web dashboard
python main.py serve --host 127.0.0.1 --port 8000
```

Once the server is running, open `http://127.0.0.1:8000/` in your browser.

---

### 3. Evaluation & Automated Tests

**Run comparative experiments and trend benchmarks:**
```powershell
# Evaluate on data/posts.csv + Colab SBERT embeddings
python main.py evaluate

# Fast deterministic synthetic smoke evaluation
python main.py evaluate --synthetic --seed 42
```

Generated evaluation outputs:
- `artifacts/evaluation_report.json` — Structured metrics (automatically loaded by the dashboard)
- [docs/evaluation_results.md](docs/evaluation_results.md) — Full comparative tables (DenStream vs. OPTICS & HDBSCAN, 17-config parameter sweep, 20-scenario chronological trend benchmark)
- `artifacts/human_eval_rubric.json` — Exported topic interpretability rubric with centroid-closest representative posts

**Run the automated test suite:**
```powershell
pytest -v
```
Tests cover config/schemas (`test_config_schemas.py`), preprocessing (`test_preprocessing.py`), PostgreSQL + `pgvector` persistence (`test_db.py`), embeddings (`test_embeddings.py`), DenStream mechanisms (`test_denstream.py`), topic tracking (`test_tracking.py`), KeyBERT & LLM labeling (`test_labeling.py`), trend detection (`test_trends.py`), evaluation harnesses (`test_evaluation.py`), FastAPI & dashboard (`test_api.py`), and end-to-end pipeline crash/restart recovery (`test_pipeline.py`).

---

### 4. Optional Setup: PostgreSQL + `pgvector`

Start the `pgvector/pgvector:pg16` container defined in `docker-compose.yml` and apply the SQL migrations (`src/db/migrations/001_init.sql`):
```powershell
docker compose up -d
python -m src.db.migrate
```
This creates the `posts`, `topics`, `micro_clusters`, `topic_activity`, `topic_evolution`, and `pipeline_state` tables with `VECTOR(384)` HNSW cosine and B-tree indexes.

---

### 5. Optional Setup: Google Colab T4 GPU Workflow (SBERT & KeyBERT)

Heavy transformer inference can be offloaded to Google Colab T4 GPU using the scripts in `scripts/` (also automated by `src/embeddings/colab_runner.py`). Pre-generated artifacts for `data/posts.csv` are already cached in `artifacts/`.

1. **Generate 384-dim SBERT embeddings** (`artifacts/posts_embeddings.npz` + `artifacts/embed_summary.json`):
   ```powershell
   colab new -s cse445-ml --gpu T4
   colab install -s cse445-ml sentence-transformers
   colab upload -s cse445-ml data/posts.csv /content/posts.csv
   colab exec -s cse445-ml -f scripts/colab_embed_posts.py --timeout 300
   colab download -s cse445-ml /content/posts_embeddings.npz artifacts/posts_embeddings.npz
   colab download -s cse445-ml /content/embed_summary.json artifacts/embed_summary.json
   colab stop -s cse445-ml
   ```
2. **Generate per-topic KeyBERT keywords & representative posts** (`artifacts/topic_keywords.json`):
   ```powershell
   colab new -s cse445-ml --gpu T4
   colab install -s cse445-ml sentence-transformers keybert
   colab upload -s cse445-ml data/posts.csv /content/posts.csv
   colab upload -s cse445-ml artifacts/topic_assignments.json /content/topic_assignments.json
   colab upload -s cse445-ml artifacts/posts_embeddings.npz /content/posts_embeddings.npz
   colab exec -s cse445-ml -f scripts/colab_keybert.py --timeout 300
   colab download -s cse445-ml /content/topic_keywords.json artifacts/topic_keywords.json
   colab stop -s cse445-ml
   ```

---

### 6. Configuration & Tech Stack Summary

All hyperparameters, model settings, database settings, and API options live in [`config/default.yaml`](config/default.yaml).

Calibrated DenStream defaults used for `data/posts.csv` (see `artifacts/denstream_calibration_report.json`):
- `epsilon = 0.74`, `beta = 0.4`, `mu = 5.0` ($\beta\mu = 2.0 > 1.0$)
- `decay_lambda = 0.002` ($\text{hours}^{-1}$), `init_buffer_size = 40`
- `macro_eps_multiplier = 1.32`, `macro_min_weight = 4.0`, `macro_cluster_interval = 100`

#### Modules & Tech Stack

| Layer | Technology / Approach | Module |
| :--- | :--- | :--- |
| **Ingestion & Preprocessing** | `BaseDataSource` / `CSVLoader`, text cleaning preserving hashtags/entities, deduplication, UTC timestamps | `src/preprocessing/` |
| **Semantic Embeddings** | Sentence-BERT (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim, L2-normalized) with `.npz` caching | `src/embeddings/`, `scripts/colab_embed_posts.py` |
| **Stream Clustering** | Incremental DenStream (`p-micro-clusters`, `o-micro-clusters`, exponential decay, DBSCAN macro-clustering) | `src/clustering/` |
| **Topic Identity & Evolution** | Multi-signal matching (cosine similarity, keyword/post overlap, temporal continuity) for `continuation`, `split`, `merge`, `new_topic`, `dormant` | `src/tracking/` |
| **Topic Labeling** | KeyBERT keyphrases (n-grams 1–3, MMR diversity) + configurable LLM (`openai_compatible`, `gemini`, `ollama`, or fallback) | `src/labeling/`, `scripts/colab_keybert.py` |
| **Trend Detection** | Windowed volume aggregation, rolling averages, growth rates, causal Z-scores, and CUSUM change-point detection | `src/trends/` |
| **Storage** | PostgreSQL + `pgvector` (`VECTOR(384)` HNSW index) with automatic in-memory JSON snapshot fallback | `src/db/`, `docker-compose.yml` |
| **Evaluation** | Cosine silhouette, Davies-Bouldin, intra-cluster coherence, OPTICS/HDBSCAN baselines, sensitivity sweeps, chronological trend tests | `src/evaluation/` |
| **Pipeline, API & UI** | `PipelineRunner` with checkpoint recovery, FastAPI REST API, and self-contained HTML/CSS/SVG dashboard | `src/pipeline/`, `src/api/`, `src/dashboard/`, `main.py` |

#### REST API Endpoints

- `GET /` — Interactive Topic Discovery & Emerging Trend Visualization Dashboard
- `GET /api/health` — Backend health, active storage backend, and entity counts
- `GET /api/topics` — Filterable topics (`q`, `status`, `platform`, `start_date`, `end_date`, `sort_by`, `order`)
- `GET /api/topics/{topic_id}` — Full topic details (title, keywords, representative posts, activity history, evolution lineage)
- `GET /api/trends` — Topics grouped by `emerging`, `trending`, `declining`, `stable`, and `dormant` with temporal indicators
- `GET /api/evolution` — Full topic evolution graph (`nodes` and `continuation`/`split`/`merge` `edges`)
- `GET /api/metrics/overview` — Pipeline summary metrics and evaluation report data
