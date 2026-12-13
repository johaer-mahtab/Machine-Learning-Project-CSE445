# Visualization & User Interface

Covers **Section 7 (Visualization and User Interface)** of the specification.

---

## 1. Dashboard Overview

Build a dashboard exposing the system's two primary capabilities: **Topic Discovery** and **Emerging Trend Detection**, backed by the API/persistence layer.

---

## 2. Topic Discovery Dashboard

Must display:
- **Discovered topics** list/overview.
- **Topic names and descriptions** (LLM-generated labels + main subject/subtopics).
- **Representative keywords** (KeyBERT phrases).
- **Number of associated posts** (`post_count`).
- **Representative posts** (actual posts closest to the topic core, with source platform & timestamp).
- **Topic creation time** (`first_seen`) and recent activity (`last_seen`).
- **Current topic status** (`Emerging`, `Trending`, `Stable`, `Declining`, `Dormant`).

---

## 3. Emerging Trend Dashboard

Must display:
- Dedicated views/sections for:
  - **Emerging** topics
  - **Trending** topics
  - **Declining** topics
  - **Stable** and **Dormant** topics
- **Topic activity over time** (time-series volume charts).
- **Growth rates** (and supporting indicators such as rolling average, z-score, change-points).
- **Historical discussion volume** across configurable windows.
- **Topic evolution and relationships** (visualizing `continuation`, `split`, and `merge` lineage from `Topic Evolution`).

---

## 4. Required Interactive Features & UX Constraints

- **Search and filtering:** Keyword/topic search and status filtering.
- **Platform filtering:** Filter topics and activity timelines by platform (e.g., Reddit, YouTube, X).
- **Date-range filtering:** Inspect activity within user-selected time windows.
- **Topic detail view:** Drill down into representative posts, platform breakdown, keywords, time-series metrics, and evolution history.
- **Historical activity charts:** Interactive time-series charts with rolling average / change-point context.

### Mandatory Visual Distinction
- The dashboard **must** clearly distinguish between a **newly discovered topic** (`Emerging`) and an **established topic experiencing renewed growth** (`Trending` / reactivated after prior history or dormancy).
