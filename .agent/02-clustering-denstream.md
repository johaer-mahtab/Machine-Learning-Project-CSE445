# Dynamic Clustering: DenStream

Covers **Section 2C (Dynamic Clustering: DenStream)** of the specification.

---

## 1. Core Requirement

Use **DenStream** as the primary dynamic clustering algorithm operating on incoming 384-dimensional post embeddings as a data stream.

**Algorithm Integrity Rules:**
- Preserve DenStream's actual density-based streaming mechanisms.
- **Do not** implement a batch clustering algorithm (e.g., running k-means or HDBSCAN over batches) and label it DenStream.
- Ensure the implementation processes posts **incrementally** one-by-one (or micro-batched sequentially in true stream order) and supports state persistence/recovery across restarts.
- Do **not** substitute DenStream with another clustering algorithm unless comparative experimental evidence and explicit approval justify a change.

---

## 2. Required DenStream Mechanisms

All eight fundamental DenStream mechanisms must be implemented and verifiable:

1. **Potential Micro-Clusters (p-micro-clusters):** Maintain dense core micro-clusters summarizing active regions of embedding space.
2. **Outlier Micro-Clusters (o-micro-clusters):** Maintain candidate/sparse micro-clusters for points that do not fit any p-micro-cluster.
3. **Temporal Weight Decay:** Decay micro-cluster weights over time using exponential decay parameterized by $\lambda$ ($2^{-\lambda \Delta t}$).
4. **Micro-Cluster Initialization:** Initialize initial micro-clusters cleanly from an initial buffer or stream warm-up phase.
5. **Online Insertion and Updating:** Incrementally merge each incoming embedding into its nearest p-micro-cluster (if updated radius $\le \epsilon$), else nearest o-micro-cluster (if updated radius $\le \epsilon$), else create a new o-micro-cluster.
6. **Promotion:** Promote an o-micro-cluster to a p-micro-cluster when its decayed weight reaches or exceeds $\beta \cdot \mu$.
7. **Pruning:** Periodically prune outdated or insufficiently dense p-micro-clusters (weight $< \beta \cdot \mu$) and stale o-micro-clusters that fail to grow within their expected lifespan.
8. **Periodic Offline Macro-Clustering:** Run density-based macro-clustering (e.g., DBSCAN-style reachability over p-micro-cluster centers/radii) periodically or on demand to extract meaningful topic groups from current p-micro-clusters.

---

## 3. Parameters & High-Dimensional Embedding Considerations

### Parameters to Document & Configure
Expose all core DenStream parameters in configuration files and document their mathematical role and empirical effect:
- **`epsilon` ($\epsilon$):** Maximum micro-cluster radius / neighborhood threshold.
- **`beta` ($\beta$):** Outlier threshold fraction ($0 < \beta \le 1$) controlling promotion/demotion relative to $\mu$.
- **`mu` ($\mu$):** Minimum weight threshold for a core/potential micro-cluster.
- **`lambda` ($\lambda$):** Temporal decay factor controlling how quickly past posts lose weight.
- **Pruning / Macro-clustering intervals & time units:** Explicitly define the stream clock unit $\Delta t$ (e.g., hours or seconds based on post timestamps vs. arrival ticks).

### Adapting DenStream for 384-Dimensional SBERT Embeddings
- **Curse of Dimensionality:** Euclidean distances in 384-dim space concentrate and scale differently than in low-dimensional benchmarks.
- **Distance Metric & Normalization:** Document the chosen distance metric (e.g., cosine distance or Euclidean distance on L2-normalized embeddings, where $\|u - v\|_2 = \sqrt{2(1 - \cos(u, v))}$).
- **Radius & Statistics:** Verify how micro-cluster center ($CF^1 / w$), squared sum ($CF^2$), and radius formulas behave on unit-normalized or high-dimensional embeddings, and document any adaptations required.

---

## 4. Auditing External Implementations

If considering an existing DenStream implementation (e.g., `river`, `scikit-multiflow`, or community packages), you **must** inspect and document before adopting:
1. Mathematical correctness against the DenStream specification (p/o-micro-clusters, decay, promotion, pruning, macro-clustering).
2. Maintenance status and Python/dependency compatibility.
3. Suitability for 384-dimensional semantic embeddings and custom distance metrics / timestamp-driven decay.
4. Ability to serialize/persist micro-cluster state (`CF^1`, `CF^2`, weights, creation/update timestamps) into PostgreSQL.

---

## 5. Boundary Reminders

- Micro-clusters $\neq$ final human-readable topics (macro-clustering + identity matching + labeling are separate downstream steps).
- An o-micro-cluster alone $\neq$ an emerging trend.
- DenStream macro-cluster IDs are ephemeral per clustering pass; persistent topic IDs are managed by [04-topic-identity-evolution.md](04-topic-identity-evolution.md).
