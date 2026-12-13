# Emerging Trend Detection

Covers **Section 4 (Emerging Trend Detection)** of the specification.

---

## 1. Independence & Core Responsibility

- The trend detection component **must operate independently of the clustering algorithm**.
- Its responsibility is to analyze how persistent topics evolve over time—not to discover clusters.
- **Do not** confuse topic discovery with trend detection, and **do not** claim the system detects trends without implementing and evaluating temporal analysis.

---

## 2. Temporal Activity Monitoring (4A)

For every persistent topic (`topic_id`), maintain time-series metrics:
- **Number of associated posts** (cumulative and per time window).
- **Post arrival rate** (posts per unit time).
- **Historical discussion volume** across prior windows.
- **Platform distribution** (post counts/shares across Reddit, YouTube, X, etc.).
- **First appearance** (`first_seen`).
- **Last activity** (`last_seen`).
- **Changes in discussion volume** (window-over-window deltas).

Aggregate topic activity into **configurable time windows** (e.g., hourly, 6-hour, or daily intervals) stored in `Topic Activity`.

---

## 3. Trend Analysis Techniques (4B)

Implement all four temporal analysis methods:

1. **Rolling Averages:** Smooth short-term fluctuations in discussion volume (configurable window lengths, e.g., short vs. long baseline windows).
2. **Growth Rates:** Measure how quickly topic activity increases or decreases relative to preceding periods (with smoothing/pseudocount handling for low-volume denominators).
3. **Z-Scores:** Identify statistically unusual increases (or drops) in current activity relative to each topic's own historical baseline mean and standard deviation.
4. **Change-Point Detection:** Identify significant structural shifts in a topic's activity pattern (e.g., CUSUM, PELT, or sliding-window mean/variance shift).

### Baseline Popularity Normalization Constraint
- Ensure trend detection accounts for topics with different baseline popularity (a niche topic jumping from 5 to 40 posts/hour vs. a huge topic staying flat at 200 posts/hour).
- **Do not** classify a topic as `Trending` merely because it has a high total post count.

---

## 4. Trend Classification (4C)

Classify every persistent topic into one of five states:

| State | Definition |
| :--- | :--- |
| **Emerging** | A **newly discovered** topic showing sustained accumulation of discussion (not a single isolated burst). |
| **Trending** | An **existing** topic experiencing significant, sustained growth in activity relative to its baseline. |
| **Stable** | A topic maintaining relatively consistent activity within normal historical variance. |
| **Declining** | A topic experiencing sustained decreases in activity. |
| **Dormant** | A topic with little or no recent activity for a configured inactivity period. |

### Classification & Noise Rules
- Use **configurable thresholds** (minimum post volume, consecutive active windows, growth rate, z-score, change-point trigger, inactivity timeout) and **document the exact classification logic / state-transition rules**.
- **Outlier Micro-Cluster Rule:** An outlier micro-cluster alone **must not** automatically qualify as an emerging trend. Require sufficient post volume, sustained growth across time, persistence across windows, and noise filtering.
- **Renewed Growth Distinction:** Explicitly distinguish a newly discovered `Emerging` topic from an established or previously `Dormant` topic experiencing renewed growth (`Trending` / reactivated).
