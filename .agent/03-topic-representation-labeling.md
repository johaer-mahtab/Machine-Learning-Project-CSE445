# Topic Representation & Labeling (KeyBERT + LLM)

Covers **Section 2D (Topic Representation and Keyword Extraction: KeyBERT)** and **Section 2E (Topic Identification and Labeling: LLM)** of the specification.

---

## 1. Keyword Extraction & Representative Posts: KeyBERT (2D)

### Requirements
- Use **KeyBERT** to extract representative keywords and keyphrases for each discovered topic.
- **Multiword Phrases:** Prefer multiword phrases (n-grams, e.g., 1–3 words) when they better represent the topic.
- **Semantic Similarity:** Rank candidate keywords/phrases by semantic similarity (using embeddings, matching/sharing the SBERT backbone) rather than relying exclusively on term frequency.
- **Diversity & Noise Reduction:** Apply MMR / MaxSum or equivalent deduplication/filtering to avoid redundant variants and overly generic stopwords/domain boilerplate.
- **Representative Posts:** Select representative posts for each topic (e.g., posts closest to the topic's representative embedding / centroid or core micro-cluster centers).
- **Persistence:** Store extracted keywords alongside the topic in PostgreSQL.

### Critical Scope Constraint
- KeyBERT **must** operate strictly on the actual text belonging to the relevant topic (aggregated posts of that topic/cluster), **never** on arbitrary samples from the entire dataset.

---

## 2. Topic Identification & Labeling: LLM (2E)

### Role & Inputs
Use an LLM solely to generate human-readable topic labels and summaries—**never** as a substitute for clustering.

**Inputs to the LLM:**
1. Representative posts from the topic.
2. KeyBERT-extracted keywords and phrases.
3. Relevant topic metadata (e.g., post count, platform distribution, existing label if re-evaluating).

**Expected Structured Output:**
- **Concise topic name** (e.g., `"AI-assisted Software Development"`).
- **Short topic description** (1–3 sentences grounded in the posts).
- **Main subject** being discussed.
- **Optional subtopics**, where appropriate.

**Specification Example:**
- Input keywords: `ChatGPT`, `AI coding assistants`, `Software development`, `Programming productivity`
- Generated topic name: `"AI-assisted Software Development"`

### Quality & Grounding Rules
- Labels must accurately represent the underlying discussion.
- Avoid overly broad or vague labels (e.g., `"General News"`, `"Technology"`).
- **Do not** hallucinate or invent topics unsupported by the provided representative posts and keywords.
- **Do not** use keyword frequency alone as the semantic topic-labeling mechanism.

### Triggering, Caching & Cost-Control Rules
- **Never** invoke the LLM for every incoming post.
- Invoke the LLM **only when**:
  1. A new meaningful topic is established, **or**
  2. An existing topic's composition changes substantially (e.g., centroid drift, significant keyword turnover, or split/merge event beyond a configurable threshold).
- **Label Retention:** Retain previously assigned labels when the topic remains semantically consistent.
- **Configurable Provider:** Keep the LLM provider, model name, prompt template, temperature, and API base configurable; read API keys strictly from environment variables.
