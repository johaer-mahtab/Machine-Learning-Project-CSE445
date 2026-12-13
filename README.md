# Dynamic Social Media Topic Clustering & Emerging Trend Detection

A reproducible, modular machine learning system that discovers semantically coherent topics from streaming social media posts using **Sentence-BERT + incremental DenStream**, maintains persistent topic identities and evolution lineage across clustering passes, extracts topic-scoped **KeyBERT** keyphrases and **LLM** labels, persists vectors and metadata in **PostgreSQL + `pgvector`**, and performs independent temporal **Emerging Trend Detection** exposed via a **FastAPI** backend and **Interactive Visualization Dashboard**.

| Name | ID |
| :--- | :--- |
| Johaer Mahtab Prodhan | 241 3537 642 |
| Abidjan Hossain Iqra | 232 2440 642 |

---

## 1. Core Architecture & Technology Stack

| Layer | Mandated Technology / Algorithm | Module |
| :--- | :--- | :--- |
| **Ingestion & Preprocessing** | Extensible `BaseDataSource` / `CSVLoader`, text cleaning preserving hashtags/entities, exact & normalized deduplication, UTC timestamp resolution | `src/preprocessing/` |
| **Semantic Embeddings** | Sentence-BERT (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim, L2-normalized) executed on Google Colab T4 GPU with local `.npz` caching | `src/embeddings/`, `scripts/colab_embed_posts.py` |
| **Dynamic Stream Clustering** | Faithful incremental **DenStream** (p-micro-clusters, o-micro-clusters, $2^{-\lambda \Delta t}$ decay, warm-up init, radius-bounded merging, $\beta\mu$ promotion, $\xi(t,t_0)$ pruning, offline p-mc DBSCAN macro-clustering) | `src/clustering/` |
| **Persistent Identity & Evolution** | Multi-signal topic matcher (cosine similarity, keyword overlap, composition overlap, temporal continuity) tracking `continuation`, `split`, `merge`, `new_topic`, and `dormant` reactivation | `src/tracking/` |
| **Topic Representation & Labeling** | Per-topic **KeyBERT** (n-grams 1–3, MMR diversity, centroid representative posts) + configurable **LLM** provider (OpenAI-compatible, Gemini, Ollama, or grounded fallback) with trigger guards & caching | `src/labeling/`, `scripts/colab_keybert.py` |
| **Emerging Trend Detection** | Strictly independent temporal module: configurable window aggregation, rolling averages, smoothed growth rates, causal baseline Z-scores, CUSUM/window-shift change-points, and 5-state classification (`emerging`, `trending`, `stable`, `declining`, `dormant`) | `src/trends/` |
| **Persistence & Vector Store** | **PostgreSQL + `pgvector`** (`VECTOR(384)`, HNSW cosine indexes, versioned SQL migrations, exact CF1/CF2 restart recovery) + offline snapshot fallback | `src/db/`, `docker-compose.yml` |
| **Evaluation & Baselines** | Cosine silhouette, Davies-Bouldin, intra-cluster coherence, DenStream vs. OPTICS & HDBSCAN comparative experiments, sensitivity sweeps, strictly chronological trend evaluation | `src/evaluation/` |
| **Orchestrator, API & Dashboard** | 14-stage `PipelineRunner` with crash/restart recovery, FastAPI REST API, and self-contained interactive HTML/CSS/SVG Dashboard | `src/pipeline/`, `src/api/`, `src/dashboard/`, `main.py` |

See [docs/architecture.md](docs/architecture.md) for the complete architectural design, 384-dimensional DenStream mathematical analysis, and inter-module Pydantic v2 data contracts (`src/schemas.py`).

---

## 2. Installation & Environment Setup

### Prerequisites
- Python **3.11+** (tested on Python 3.13)
- Docker Desktop (for `pgvector/pgvector:pg16` container) or local PostgreSQL with the `pgvector` extension installed
- Optional: Google Colab CLI (`colab`) for GPU-accelerated SBERT embedding & KeyBERT extraction

### Install Python Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure Secrets & Environment Variables
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
```powershell
Copy-Item .env.example .env
```
Key environment variables (all loaded automatically via `src/config.py`):
- `DATABASE_URL` or `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`
- `LLM_PROVIDER` (`openai_compatible` | `gemini` | `ollama` | `fallback`)
- `LLM_MODEL`, `LLM_API_BASE`, `LLM_API_KEY` (or `GEMINI_API_KEY` / `OLLAMA_API_BASE`)
- `LOG_LEVEL` (`INFO`, `DEBUG`, etc.)

---

## 3. PostgreSQL + `pgvector` Setup

Start the reproducible PostgreSQL + `pgvector` container defined in `docker-compose.yml`:
```powershell
docker compose up -d
```

Apply versioned SQL migrations (`src/db/migrations/001_init.sql` creating `posts`, `topics`, `micro_clusters`, `topic_activity`, `topic_evolution`, and `pipeline_state` with `VECTOR(384)` HNSW cosine and B-tree indexes):
```powershell
python -m src.db.migrate
```

> **Offline / No-Docker Fallback:** If PostgreSQL + `pgvector` is not running locally, `PipelineRunner` and the FastAPI backend automatically fall back to `InMemoryRepository` + atomic JSON snapshots (`artifacts/pipeline_output.json`, `artifacts/pipeline_checkpoint.json`), preserving full functionality and crash/restart recovery.

---

## 4. Google Colab T4 GPU Workflow (SBERT & KeyBERT)

Heavy transformer inference is offloaded to Google Colab T4 GPU via ASCII-only scripts in `scripts/` (also automated by `src/embeddings/colab_runner.py`):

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

## 5. Configuration (`config/default.yaml`)

All model names, DenStream hyperparameters, multi-signal topic matching weights, KeyBERT/LLM trigger thresholds, temporal trend detection parameters, database pool/index settings, and API host/port live in [`config/default.yaml`](config/default.yaml).

Calibrated 384-dim SBERT DenStream defaults validated on `data/posts.csv` (see `artifacts/denstream_calibration_report.json`):
- `epsilon = 0.74`, `beta = 0.4`, `mu = 5.0` ($\beta\mu = 2.0 > 1.0$)
- `decay_lambda = 0.002` (hours$^{-1}$), `init_buffer_size = 40`
- `macro_eps_multiplier = 1.32`, `macro_min_weight = 4.0`, `macro_cluster_interval = 100`

---

## 6. CLI Execution & Visualization Dashboard

All workflows are accessible through `main.py`:

### Check System, DB, and Artifact Status
```powershell
python main.py status
```

### Run the Full 14-Stage End-to-End Pipeline
```powershell
# Fresh chronological run on data/posts.csv + Colab artifacts
python main.py run-pipeline --fresh

# Incremental resume from saved checkpoint (skips already-processed posts)
python main.py run-pipeline
```
Outputs persisted to PostgreSQL (when connected) and exported to `artifacts/pipeline_output.json` + `artifacts/pipeline_checkpoint.json`.

### Launch the FastAPI Backend & Interactive Dashboard
```powershell
python main.py serve --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/` in your browser.

#### REST API Endpoints
- `GET /` — Interactive Topic Discovery & Emerging Trend Visualization Dashboard
- `GET /api/health` — Backend health, active storage source, and entity counts
- `GET /api/topics` — Filterable topics (`q`, `status`, `platform`, `start_date`, `end_date`, `sort_by`, `order`)
- `GET /api/topics/{topic_id}` — Full topic detail (LLM label, KeyBERT keywords, representative posts w/ platform & timestamp, activity history, evolution lineage)
- `GET /api/trends` — Topics grouped by `emerging`, `trending`, `declining`, `stable`, `dormant`, with explicit separation of `newly_discovered_emerging` vs `reactivated_trending` and temporal indicators (`rolling_average`, `growth_rate`, `z_score`, `change_point_detected`)
- `GET /api/evolution` — Full topic evolution graph (`nodes` + `continuation`/`split`/`merge` `edges` with similarity scores & timestamps)
- `GET /api/metrics/overview` — Pipeline summary metrics + `artifacts/evaluation_report.json`

#### Dashboard Highlights
- **Topic Discovery Dashboard:** Card/table views with LLM topic names & descriptions, KeyBERT keyword chips, post counts, platform pills, representative posts with platform & UTC timestamps, and `first_seen`/`last_seen` metadata.
- **Emerging Trend Dashboard:** Dedicated sections for Emerging, Trending, Declining, Stable, and Dormant topics; interactive SVG time-series charts with post volume, rolling average, baseline average, and CUSUM change-point markers; **explicit visual distinction** between **`NEW · Emerging`** (newly discovered topics) and **`REACTIVATED · Trending`** (established/dormant topics with renewed growth).
- **Topic Evolution Lineage:** Interactive SVG graph displaying `continuation`, `split`, and `merge` transitions plus a filterable events ledger.
- **Interactive Controls:** Real-time search, status/lifecycle filter, platform filter, date-range filter, and a slide-over **Topic Detail Drill-Down Drawer**.

---

## 7. Evaluation & Testing

### Run Quantitative Evaluation & Comparative Experiments
```powershell
# Real dataset (data/posts.csv + Colab SBERT embeddings)
python main.py evaluate

# Fast deterministic synthetic smoke evaluation
python main.py evaluate --synthetic --seed 42
```
Generated reports:
- `artifacts/evaluation_report.json` — Structured metrics (consumed automatically by the Dashboard)
- `docs/evaluation_results.md` — Full comparative evaluation report (DenStream vs. OPTICS & HDBSCAN, 17-config sensitivity sweep, 20-scenario strictly chronological trend benchmark)
- `artifacts/human_eval_rubric.json` — Exported topic interpretability rubric with centroid-closest representative posts

### Run Automated Test Suite
```powershell
pytest -v
```
Tests cover config/schemas (`test_config_schemas.py`), preprocessing (`test_preprocessing.py`), PostgreSQL+pgvector persistence (`test_db.py`), SBERT embeddings (`test_embeddings.py`), all 8 DenStream mechanisms (`test_denstream.py`), persistent topic tracking (`test_tracking.py`), KeyBERT & LLM labeling (`test_labeling.py`), independent trend detection (`test_trends.py`), evaluation harnesses (`test_evaluation.py`), FastAPI & Dashboard (`test_api.py`), and end-to-end pipeline + crash/restart recovery (`test_pipeline.py`).
