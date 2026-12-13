# Engineering Standards, Pre-Implementation Checklist & Milestone Workflow

Covers **Section 6 (Workflow)**, **Section 9 (Engineering Requirements)**, and **Section 10 (Implementation Instructions)** of the specification.

---

## 1. Modular Architecture & Engineering Standards (Sections 6 & 9)

### Layer Separation
Separate the codebase into independently testable modules with clear interfaces:
1. **Data Collection** (platform-specific adapters + permitted dataset loaders)
2. **Preprocessing & Deduplication**
3. **Embedding Generation & Caching** (`sentence-transformers`)
4. **Dynamic Stream Clustering** (`DenStream` micro-clusters + macro-clustering)
5. **Topic Identity & Evolution Tracking** (matching, splits, merges)
6. **Topic Representation & Labeling** (`KeyBERT` + configurable `LLM`)
7. **Trend Detection** (window aggregation, rolling avg, growth rate, z-score, change-point, 5-state classification)
8. **Persistence & Migrations** (`PostgreSQL` + `pgvector`)
9. **API & Visualization Dashboard**

### Engineering Requirements
- **Configuration files** for model names, DenStream parameters (`epsilon`, `beta`, `mu`, `lambda`), matching/trend thresholds, time windows, and database settings.
- **Secrets management:** Never hardcode API keys or database credentials; load all secrets from environment variables (e.g., `.env.example` template only).
- **Logging & error handling:** Structured logging across all pipeline stages; resilient handling of malformed posts, API rate limits, and transient LLM/DB errors.
- **Reproducible experiments:** Deterministic seeds, versioned configs, and chronological evaluation scripts.
- **LLM cost control:** Avoid unnecessary LLM calls; cache labels and trigger only on new topics or substantial composition changes.
- **Incremental processing & crash recovery:** Persist offsets/watermarks, embeddings, micro-cluster states, and persistent topics so restarts resume cleanly without re-clustering from scratch.
- **Database migrations:** Schema changes managed via versioned migration scripts.
- **Documentation:** Provide clear docs for installation, configuration, execution, and evaluation.

---

## 2. Mandatory Pre-Implementation Checklist (Section 10)

**Before writing any implementation code**, complete and present the following 6 items:

1. **Inspect existing project directory:** Identify existing files, dependencies, and infrastructure (see snapshot in [../agent.md](../agent.md)).
2. **Propose directory structure:** Lay out the modular package, config, migration, test, evaluation, API, and dashboard layout.
3. **Break project into implementation milestones:** Define small, sequential, testable milestones.
4. **Identify technical uncertainties:** Specifically analyze DenStream's behavior on 384-dimensional SBERT embeddings (distance concentration, radius scaling, cosine vs. L2 normalization, $\lambda$ time-unit calibration) and cluster-matching stability.
5. **Identify required APIs, dependencies, and external services:** Python packages, PostgreSQL + `pgvector`, social platform APIs/credentials, LLM provider API/local runtime.
6. **Explain inter-module communication:** Document data contracts/schemas passed between ingestion, preprocessing, embeddings, DenStream, identity tracking, KeyBERT/LLM, trend detection, DB, and UI.

---

## 3. Incremental Milestone Execution Protocol (Section 10)

- **Do not** generate the entire project as one large, untested code dump.
- Implement strictly **one milestone at a time**.
- For **every** milestone:
  1. Implement the scoped module(s).
  2. Run relevant automated tests.
  3. Verify outputs on sample/seed data (e.g., `raw_data/combined_raw_data.csv`) or DB integration checks.
  4. Document implementation decisions, parameter choices, and any trade-offs.
  5. Report **completed work** and **remaining tasks** before moving to the next milestone.
