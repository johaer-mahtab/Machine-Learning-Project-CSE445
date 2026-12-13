# Evaluation, Testing & Comparative Experiments

Covers **Section 8 (Evaluation and Testing)** of the specification.

---

## 1. Clustering Evaluation

Evaluate clustering quality quantitatively and qualitatively—**do not** rely exclusively on internal clustering metrics:
- **Silhouette score** (computed where applicable, e.g., on assigned non-noise posts using cosine distance).
- **Davies-Bouldin index**.
- **Cluster size distribution** (check for degenerate mega-clusters or excessive micro-fragmentation).
- **Noise / outlier proportion** (posts remaining in o-micro-clusters or unassigned).
- **Semantic coherence** of discovered topics (e.g., coherence metrics / intra-cluster cosine similarity).
- **Human assessment** of representative posts and LLM-generated topic labels (documented evaluation protocol/rubric).

---

## 2. Trend Detection Evaluation

Evaluate trend detection strictly on **chronological** streams/splits—**never** randomly split time-dependent social media data:
- **Known emerging topic identification:** Verify whether known/planted or ground-truth emerging topics in chronological benchmarks are detected.
- **Detection delay:** Measure elapsed time/windows between topic onset and `Emerging` / `Trending` detection.
- **False positive rate:** Measure how often noise, spam, or single-post fluctuations are falsely flagged as `Emerging` or `Trending`.
- **Sudden activity increases:** Verify responsiveness to genuine surges (z-score + change-point detection).
- **Temporary spikes vs. sustained growth:** Verify that brief one-window spikes are **not** misclassified as sustained emerging/trending topics.

---

## 3. Comparative Experiments

Run reproducible comparative experiments (seeded/logged) evaluating:
1. **DenStream vs. OPTICS or HDBSCAN** on equivalent 384-dimensional embedding datasets (comparing clustering quality, coherence, runtime/incremental suitability, and outlier behavior).
2. **DenStream parameter sensitivity** across different configurations of `epsilon`, `beta`, `mu`, and `lambda`.
3. **Alternative embedding models** (if computationally feasible via the configurable embedding interface).

> **Algorithm-Lock Reminder:** The primary implementation **must remain DenStream** unless experimental evidence and explicit approval justify a change.

---

## 4. Automated Test Expectations (Section 9)

- Include automated unit and integration tests for critical algorithms and data-flow components:
  - Preprocessing, deduplication, and invalid/missing timestamp handling.
  - Embedding shape/dimension (384-dim) and caching/persistence mapping.
  - DenStream p/o-micro-cluster insertion, temporal decay, promotion, pruning, and macro-clustering.
  - Cluster-to-persistent-topic matching, splits, and merges.
  - Temporal aggregation, rolling average, growth rate, z-score, change-point detection, and 5-state classification.
  - Database persistence and restart recovery.
