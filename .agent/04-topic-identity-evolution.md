# Topic Identity & Cluster Evolution Tracking

Covers **Section 3 (Topic Identity and Cluster Evolution Tracking)** of the specification.

---

## 1. Purpose & Separation from DenStream

- This component is **separate from DenStream** and is essential for temporal trend analysis.
- Ephemeral cluster IDs produced during successive offline macro-clustering runs **must not** automatically be treated as persistent topic identities.
- Without persistent identity matching, trend detection cannot accurately track a topic's continuity, growth, or decline over time.

---

## 2. Cluster-Matching Requirements

1. **Representative Embeddings:** Maintain a representative embedding (centroid) for every persistent topic.
2. **Computation Source:** Calculate representative embeddings from the embeddings of associated posts or appropriate DenStream p-micro-cluster statistics (e.g., weighted center average).
3. **Similarity Comparison:** Compare newly discovered macro-clusters against previously identified persistent topics using **cosine similarity**.
4. **Matching Existing Topics:** Match sufficiently similar clusters to their existing `persistent_topic_id`.
5. **Creating New Topics:** Assign a new `persistent_topic_id` to unmatched clusters that meet validity criteria.
6. **Split & Merge Detection:** Detect potential **topic splits** (one prior topic maps to multiple new clusters) and **topic merges** (multiple prior topics map to one new cluster).
7. **Lineage Tracking:** Record relationships between previous and current topic identities (`continuation`, `split`, `merge`) with similarity scores and timestamps in the `Topic Evolution` table.
8. **Preserve Topic History:** Never overwrite historical activity or prior identity lineage when topics split, merge, or drift.

---

## 3. Multi-Signal Matching Constraint

- **Do not** assume cosine similarity alone is sufficient for every matching decision (especially for borderline similarity cases, broad topics, or splits/merges).
- Incorporate additional signals where useful:
  - Representative **KeyBERT keywords** overlap (e.g., Jaccard or semantic keyword similarity).
  - Existing **topic labels** and descriptions.
  - **Cluster composition** (shared post IDs or overlapping p-micro-clusters across consecutive macro-clustering passes).
  - **Temporal continuity** (how recently the prior topic was active).

---

## 4. Configuration & Documentation

- Expose matching thresholds in configuration files (e.g., `continuation_threshold`, `split_merge_threshold`, `dormant_reactivation_threshold`, keyword-overlap weight).
- Document all thresholds, tie-breaking / many-to-many matching rules, and how matching precision/recall is evaluated.
- Ensure the system distinguishes a **newly discovered topic** from an **established (or previously dormant) topic** experiencing renewed activity.
