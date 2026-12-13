# Dynamic Social Media Topic Clustering & Emerging Trend Detection

Main agent entry point and context router for this repository. Read this file first, then load only the task-specific specification files from `.agent/` listed in the routing table below.

---

## 1. Project Objective

Build a reproducible, modular system that:

1. **Dynamic Topic Clustering:** Collects public social media posts and discovers/maintains groups of semantically related posts as new posts arrive in a stream.
2. **Emerging Trend Detection:** Tracks discovered topics over time and classifies them as **emerging**, **trending**, **stable**, **declining**, or **dormant** by monitoring how discussions evolve.

**Final Objective:** Deliver a functioning, reproducible system that discovers semantically meaningful topics from incoming social media posts, maintains evolving topic clusters, and identifies emerging trends through temporal analysis.

---

## 2. Core Technology Stack & Algorithm-Lock Policy

| Component | Mandated Technology / Algorithm |
| :--- | :--- |
| **Semantic Embeddings** | Sentence-BERT via `sentence-transformers` (initial model: `sentence-transformers/all-MiniLM-L6-v2`, 384-dim) |
| **Dynamic Stream Clustering** | **DenStream** (p-micro-clusters, o-micro-clusters, temporal decay, offline macro-clustering) |
| **Keyword Extraction** | **KeyBERT** (semantic similarity on topic-specific posts) |
| **Topic Labeling** | Configurable **LLM** provider (triggered only on new topics or substantial composition shifts) |
| **Persistence & Vector Store** | **PostgreSQL** with **pgvector** extension (single database unless technical necessity is proven) |

> **Algorithm-Lock Rule:** Do **not** substitute the selected core algorithms (SBERT embeddings, DenStream, KeyBERT, LLM labeling, PostgreSQL + `pgvector`) with alternative approaches without explicitly documenting the technical reason and requesting approval first.

---

## 3. Always-On Methodological Constraints

Every agent working on this repository must obey these seven constraints:

1. **Do not** confuse micro-clusters with final human-readable topics.
2. **Do not** confuse topic discovery with trend detection.
3. **Do not** assume DenStream automatically provides persistent topic identities.
4. **Do not** assume an outlier micro-cluster is necessarily an emerging topic.
5. **Do not** use an LLM as a substitute for the actual clustering algorithm.
6. **Do not** use keyword frequency alone as the semantic topic-labeling mechanism.
7. **Do not** claim the system detects trends without implementing and evaluating temporal analysis.

---

## 4. End-to-End System Workflow (14 Stages)

1. Collect public social media posts.
2. Preprocess and normalize post text.
3. Generate 384-dim SBERT embeddings.
4. Send incoming embeddings to DenStream.
5. Update existing micro-clusters or initialize new outlier micro-clusters.
6. Identify meaningful topic groups through DenStream's offline macro-clustering.
7. Match discovered clusters with previously identified persistent topics.
8. Generate representative keywords using KeyBERT.
9. Generate or update topic labels using an LLM when necessary.
10. Persist post embeddings, topic representations, and metadata in PostgreSQL (`pgvector`).
11. Aggregate topic activity over configurable time windows.
12. Calculate temporal indicators (rolling averages, growth rates, z-scores, change-points) and identify trends.
13. Update topic statuses and historical evolution records.
14. Expose the resulting topics, trends, and evolution history to the visualization layer.

Design the pipeline so ingestion, embedding generation, clustering, identity tracking, labeling, and trend analysis operate as independently testable modules.

---

## 5. Current Repository Snapshot

Observed workspace state prior to implementation:

- `main.py` — placeholder entry script (`print("Hello world!")`).
- `requirements.txt` — currently empty.
- `README.md` — project title, brief description, and team table.
- `raw_data/` — seed Reddit CSV datasets:
  - `reddit_posts_gaming.csv`, `reddit_posts_movies.csv`, `reddit_posts_science.csv`, `reddit_posts_space.csv`, `reddit_posts_sports.csv`
  - `combined_raw_data.csv` (500 rows; columns: `post_id,text,timestamp,subreddit,engagement`)
- `support/` — helper scripts:
  - `combine_all_raw_csv_data.py` (combines `raw_data/*.csv` with sequential `post_id`)
  - `post_extraction_console_script.js`
  - `utils.py` (currently empty)
- `data/posts.csv` — currently empty.
- `others/` — `presentation.pptx`, `report.pdf`.

---

## 6. Context Routing Table (`.agent/`)

Load only the specification files needed for your active task:

| Context File | Covers | When to Read |
| :--- | :--- | :--- |
| [01-ingestion-and-embeddings.md](.agent/01-ingestion-and-embeddings.md) | Multi-platform collection, preprocessing, SBERT embeddings | Working on data ingestion, text cleaning, deduplication, or embedding generation/caching |
| [02-clustering-denstream.md](.agent/02-clustering-denstream.md) | DenStream mechanisms, parameters, high-dim handling | Implementing, tuning, or auditing stream micro-clustering and offline macro-clustering |
| [03-topic-representation-labeling.md](.agent/03-topic-representation-labeling.md) | KeyBERT extraction & configurable LLM topic labeling | Extracting keywords/representative posts or generating/updating human-readable topic labels |
| [04-topic-identity-evolution.md](.agent/04-topic-identity-evolution.md) | Persistent topic IDs, cluster matching, splits/merges | Matching macro-clusters across runs and tracking topic lineage |
| [05-trend-detection.md](.agent/05-trend-detection.md) | Temporal windows, rolling stats, z-scores, change-points, 5 states | Implementing temporal monitoring, trend metrics, or topic status classification |
| [06-database-architecture.md](.agent/06-database-architecture.md) | PostgreSQL + `pgvector` schema, indexes, persistence | Designing schemas, migrations, vector indexes, or restart recovery |
| [07-visualization-dashboard.md](.agent/07-visualization-dashboard.md) | Topic Discovery & Emerging Trend dashboards, filters | Building API endpoints or UI views for topics, trends, and evolution graphs |
| [08-evaluation-testing.md](.agent/08-evaluation-testing.md) | Clustering metrics, chronological trend eval, baselines | Writing evaluation harnesses, comparative experiments (OPTICS/HDBSCAN), or ablation studies |
| [09-engineering-and-workflow.md](.agent/09-engineering-and-workflow.md) | Modular architecture, configs, secrets, pre-code checklist, milestones | **Always read before writing any implementation code** or planning a milestone |

---

## 7. Pre-Implementation Rule

Before writing any implementation code, you **must** read [09-engineering-and-workflow.md](.agent/09-engineering-and-workflow.md) and complete its 6-step pre-implementation analysis (inspect workspace, propose directory structure, define milestones, document high-dimensional DenStream uncertainties, identify APIs/dependencies, and map inter-module contracts), then implement incrementally milestone by milestone.
