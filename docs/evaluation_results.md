# Evaluation & Comparative Experiments Report

- **Dataset:** `data/posts.csv + artifacts/posts_embeddings.npz` (500 posts, 384-dim L2-normalized embeddings)
- **Seed:** `42`
- **Generated (UTC):** `2026-12-13T20:02:11.979431+00:00`
- **Primary Algorithm (Algorithm-Lock Policy):** **DenStream**

> DenStream remains the primary streaming clustering algorithm; OPTICS and HDBSCAN are evaluated strictly as batch comparative baselines.

---

## 1. Comparative Clustering Experiments (DenStream vs. OPTICS & HDBSCAN)

| Algorithm | Primary | Incremental Stream | Clusters (K) | Assigned | Noise % | Silhouette (Cosine) | Davies-Bouldin | Intra-Coherence (Weighted) | Inter-Cluster Dist | Ref ARI | Ref NMI | Runtime (s) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DenStream** | Yes | Yes | 12 | 111/500 | 77.8% | 0.1970 | 2.0711 | 0.3546 | 0.8830 | 0.5268 | 0.7044 | 0.6538 |
| **OPTICS** | No | No (Batch) | 16 | 107/500 | 78.6% | 0.2185 | 1.8951 | 0.3891 | 0.8907 | 0.3512 | 0.6623 | 3.7424 |
| **HDBSCAN** | No | No (Batch) | 9 | 161/500 | 67.8% | 0.1341 | 2.4167 | 0.2619 | 0.8661 | 0.5163 | 0.7207 | 0.0198 |

### Algorithm Suitability & Structural Notes

- **DenStream** (`p-mc=106`, `o-mc=95`, `T_p=500.0`): K=12, min/median/max size=5/5.0/28, largest share=25.2%, size entropy=3.274.
- **OPTICS**: K=16, min/median/max size=4/5.0/12, largest share=11.2%, size entropy=3.870.
- **HDBSCAN**: K=9, min/median/max size=5/11.0/74, largest share=46.0%, size entropy=2.542.

---

## 2. DenStream Parameter Sensitivity Analysis

One-at-a-time sensitivity sweep over `epsilon`, `beta`, `mu`, and `lambda` (`decay_lambda`) on identical chronologically ordered 384-dim embeddings:

| Swept Param | Value | p-MC | o-MC | Clusters (K) | Noise % | Silhouette (Cosine) | Davies-Bouldin | Coherence (Weighted) | Ref NMI | Runtime (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `epsilon` | 0.65 | 46 | 278 | 3 | 95.4% | 0.4491 | 1.3585 | 0.4613 | 1.0000 | 1.4586 |
| `epsilon` | 0.72 | 106 | 95 | 12 | 77.8% | 0.1970 | 2.0711 | 0.3546 | 0.7044 | 1.2163 |
| `epsilon` | 0.76 | 121 | 18 | 13 | 72.6% | 0.1030 | 2.6395 | 0.2818 | 0.6314 | 1.0429 |
| `epsilon` | 0.8 | 113 | 1 | 11 | 50.2% | 0.0702 | 3.0387 | 0.1916 | 0.5895 | 0.7506 |
| `epsilon` | 0.84 | 91 | 1 | 17 | 33.6% | 0.0460 | 3.0045 | 0.1749 | 0.4902 | 0.5457 |
| `beta` | 0.35 | 187 | 1 | 9 | 89.4% | 0.2424 | 1.7898 | 0.3953 | 0.6612 | 1.4050 |
| `beta` | 0.45 | 148 | 35 | 12 | 82.2% | 0.1984 | 2.0112 | 0.3705 | 0.6910 | 0.9712 |
| `beta` | 0.5 | 106 | 95 | 12 | 77.8% | 0.1970 | 2.0711 | 0.3546 | 0.7044 | 0.7950 |
| `beta` | 0.65 | 91 | 90 | 9 | 84.4% | 0.1967 | 2.0731 | 0.3369 | 0.8546 | 0.6797 |
| `mu` | 2.5 | 198 | 1 | 31 | 74.0% | 0.1115 | 1.8891 | 0.3225 | 0.5338 | 0.8036 |
| `mu` | 3.0 | 163 | 18 | 26 | 73.6% | 0.1562 | 1.9680 | 0.3660 | 0.5923 | 0.7356 |
| `mu` | 4.0 | 106 | 95 | 12 | 77.8% | 0.1970 | 2.0711 | 0.3546 | 0.7044 | 0.7957 |
| `mu` | 5.0 | 91 | 86 | 7 | 87.0% | 0.1946 | 2.1814 | 0.3581 | 0.5930 | 0.8840 |
| `decay_lambda` | 0.001 | 117 | 81 | 10 | 83.4% | 0.1807 | 2.2191 | 0.3601 | 0.6685 | 0.8852 |
| `decay_lambda` | 0.002 | 106 | 95 | 12 | 77.8% | 0.1970 | 2.0711 | 0.3546 | 0.7044 | 0.7335 |
| `decay_lambda` | 0.005 | 74 | 66 | 5 | 89.2% | 0.2537 | 2.0490 | 0.3687 | 0.8014 | 0.5866 |
| `decay_lambda` | 0.02 | 7 | 24 | 1 | 98.2% | N/A | N/A | 0.4124 | 1.0000 | 0.3331 |

---

## 3. Strictly Chronological Trend Detection Evaluation

- **Evaluation Mode:** `strictly_chronological_causal` (zero random splitting; causal window-by-window stepping)
- **Total Scenarios:** `20`

| Metric | Result |
| :--- | ---: |
| Overall Scenario Pass Rate | 100.0% |
| Known Emerging Topic Recall | 100.0% |
| Known Trending Surge Recall | 100.0% |
| Overall Positive Precision / Recall / F1 | 1.000 / 1.000 / 1.000 |
| Mean / Median / Max Detection Delay (windows) | 1.00 / 1.00 / 1 |
| False Positive Rate (Noise, Spikes, Flat Topics) | 0.0% (0/12) |
| Sudden Surge Responsiveness Rate | 100.0% |
| Sudden Surge Change-Point Trigger Rate | 80.0% (mean peak Z=7.78) |
| Temporary 1-Window Spike Rejection Rate | 100.0% |
| Temporary Spike vs. Sustained Growth F1 | 1.000 |
| Dormant Reactivation Distinction Accuracy (`Trending`, not `Emerging`) | 100.0% |
| Outlier Micro-Cluster Rejection Rate | 100.0% |
| High-Volume Flat Topic Rejection Rate | 100.0% |

---

## 4. Stream Chronological Trend Analysis

- **Window Size:** `6.0h` | **Evaluated Topics:** `12` | **Topics with Change-Points:** `3`
- **State Distribution:** `{"emerging": 0, "trending": 0, "stable": 2, "declining": 0, "dormant": 10}`

---

## 5. Qualitative Human Assessment Protocol

- **Rubric Criteria (5 dimensions, 1-5 Likert scale):** `semantic_coherence, topic_distinctness, label_faithfulness, keyword_relevance, noise_isolation`
- **Topics Exported for Human Review:** `12`
- **Rubric Artifact:** `artifacts/human_eval_rubric.json`
