"""Remote Colab GPU script: run topic-scoped KeyBERT keyword extraction.

Strictly ASCII-only so Windows colab-cli (cp1252) can read and execute it safely.
Inputs on Colab VM:
  - /content/posts.csv
  - /content/topic_assignments.json
  - /content/posts_embeddings.npz (optional; speeds up centroid/representative posts)
Outputs on Colab VM:
  - /content/topic_keywords.json
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INPUT_CSV = Path("/content/posts.csv")
INPUT_TOPICS = Path("/content/topic_assignments.json")
INPUT_NPZ = Path("/content/posts_embeddings.npz")
OUTPUT_JSON = Path("/content/topic_keywords.json")

NGRAM_RANGE = (1, 3)
TOP_N = 8
MMR_DIVERSITY = 0.5
REP_POSTS_COUNT = 5

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
NUMERIC_RE = re.compile(r"^\d+([.,]\d+)?$")
TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9\-']*$")

BOILERPLATE_STOPWORDS = frozenset(
    {
        "reddit", "subreddit", "post", "posts", "thread", "threads",
        "comment", "comments", "upvote", "downvote", "karma", "mod", "mods",
        "http", "https", "www", "com", "org", "net", "amp", "deleted", "removed",
        "edit", "tldr", "eli5", "ama", "anyone", "someone", "everyone", "people",
        "thing", "things", "really", "just", "like", "know", "think", "want",
        "need", "make", "makes", "good", "great", "best", "better", "new",
        "today", "time", "year", "years", "day", "days", "week", "question",
        "questions", "help", "looking", "feel", "feels", "does", "did",
        "don", "didn", "doesn", "isn", "aren", "wasn", "weren", "won",
        "wouldn", "couldn", "shouldn", "ve", "ll", "re", "got", "getting",
        "going", "say", "said", "way", "lot", "actually", "probably", "maybe",
    }
)
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | BOILERPLATE_STOPWORDS


def clean_text(value):
    if pd.isna(value):
        return ""
    text = str(value)
    text = CTRL_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def l2_norm_rows(mat):
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / n).astype(np.float32) if n > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe).astype(np.float32)


def is_valid_phrase(phrase):
    tokens = phrase.strip().lower().split()
    if not tokens:
        return False
    meaningful = [
        tok for tok in tokens
        if tok not in STOPWORDS and not NUMERIC_RE.match(tok) and len(tok) >= 2
    ]
    if not meaningful:
        return False
    if tokens[0] in STOPWORDS or tokens[-1] in STOPWORDS:
        return False
    if any(not TOKEN_RE.match(tok) for tok in tokens):
        return False
    return True


def dedup_phrases(scored, top_n):
    kept = []
    kept_sets = []
    for phrase, score in scored:
        toks = set(phrase.lower().split())
        redundant = False
        for existing in kept_sets:
            if toks == existing or (len(toks) == 1 and toks.issubset(existing)):
                redundant = True
                break
        if not redundant:
            kept.append((phrase, float(score)))
            kept_sets.append(toks)
        if len(kept) >= top_n:
            break
    return kept


def normalize_pid(pid):
    s = str(pid).strip()
    return s.split(":")[-1] if ":" in s else s


def parse_topic_assignments(raw):
    """Support list of topic dicts, {'topics': [...]}, or {'topic_id': [post_ids]}."""
    entries = []
    if isinstance(raw, dict):
        if "topics" in raw and isinstance(raw["topics"], list):
            raw_list = raw["topics"]
        elif "topics" in raw and isinstance(raw["topics"], dict):
            raw_list = [
                {"topic_id": tid, **(val if isinstance(val, dict) else {"post_ids": val})}
                for tid, val in raw["topics"].items()
            ]
        else:
            raw_list = [
                {"topic_id": tid, **(val if isinstance(val, dict) else {"post_ids": val})}
                for tid, val in raw.items()
                if isinstance(val, (list, dict))
            ]
    elif isinstance(raw, list):
        raw_list = raw
    else:
        raise ValueError("Unsupported topic_assignments.json format")

    for item in raw_list:
        tid = str(item.get("topic_id", item.get("id", "")))
        pids = item.get("post_ids", [])
        centroid = item.get("centroid") or item.get("representative_embedding")
        if tid and isinstance(pids, list):
            entries.append({"topic_id": tid, "post_ids": [str(p) for p in pids], "centroid": centroid})
    return entries


def main():
    start = time.perf_counter()
    print("PyTorch version:", torch.__version__, flush=True)
    cuda_available = torch.cuda.is_available()
    print("CUDA available:", cuda_available, flush=True)
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    print("Device:", gpu_name, flush=True)
    device = "cuda" if cuda_available else "cpu"

    if not INPUT_CSV.exists():
        raise FileNotFoundError("Missing posts CSV: " + str(INPUT_CSV))
    if not INPUT_TOPICS.exists():
        raise FileNotFoundError("Missing topic assignments JSON: " + str(INPUT_TOPICS))

    df = pd.read_csv(INPUT_CSV)
    posts_by_raw_id = {}
    for _, row in df.iterrows():
        raw_id = str(row["post_id"]).strip()
        posts_by_raw_id[raw_id] = {
            "raw_id": raw_id,
            "text": clean_text(row["text"]),
            "timestamp": "" if pd.isna(row["timestamp"]) else str(row["timestamp"]).strip(),
            "subreddit": "" if pd.isna(row["subreddit"]) else str(row["subreddit"]).strip(),
            "platform": "reddit",
        }

    embeddings_by_raw_id = {}
    if INPUT_NPZ.exists():
        with np.load(INPUT_NPZ, allow_pickle=False) as npz:
            pids = npz["post_ids"]
            embs = np.asarray(npz["embeddings"], dtype=np.float32)
            for idx in range(len(pids)):
                embeddings_by_raw_id[normalize_pid(pids[idx])] = embs[idx]
        print("Loaded precomputed embeddings:", len(embeddings_by_raw_id), flush=True)

    raw_topics = json.loads(INPUT_TOPICS.read_text(encoding="utf-8"))
    topic_entries = parse_topic_assignments(raw_topics)
    print("Topics to extract keywords for:", len(topic_entries), flush=True)

    print("Loading shared SBERT backbone + KeyBERT on", device, flush=True)
    sbert_model = SentenceTransformer(MODEL_NAME, device=device)
    kb_model = KeyBERT(model=sbert_model)

    results = []
    for entry in topic_entries:
        tid = entry["topic_id"]
        orig_pids = entry["post_ids"]

        # Strictly scope to posts belonging to THIS topic only
        scoped_posts = []
        scoped_orig_ids = []
        scoped_vecs = []
        seen = set()
        subreddit_dist = {}

        for pid in orig_pids:
            norm_id = normalize_pid(pid)
            if norm_id in seen or norm_id not in posts_by_raw_id:
                continue
            seen.add(norm_id)
            pinfo = posts_by_raw_id[norm_id]
            scoped_posts.append(pinfo)
            scoped_orig_ids.append(pid)
            sr = pinfo["subreddit"]
            if sr:
                subreddit_dist[sr] = subreddit_dist.get(sr, 0) + 1
            if norm_id in embeddings_by_raw_id:
                scoped_vecs.append(embeddings_by_raw_id[norm_id])
            else:
                scoped_vecs.append(None)

        if not scoped_posts:
            results.append(
                {
                    "topic_id": tid,
                    "post_count": 0,
                    "keywords": [],
                    "keyword_scores": [],
                    "representative_post_ids": [],
                    "representative_posts": [],
                    "scoped_post_ids": [],
                    "metadata": {"subreddit_distribution": {}, "platform_distribution": {}},
                }
            )
            continue

        texts = [p["text"] for p in scoped_posts]
        # Compute any missing post embeddings with the shared SBERT model
        missing_idx = [i for i, v in enumerate(scoped_vecs) if v is None]
        if missing_idx:
            computed = sbert_model.encode(
                [texts[i] for i in missing_idx],
                batch_size=64,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for idx_pos, vec in zip(missing_idx, computed):
                scoped_vecs[idx_pos] = np.asarray(vec, dtype=np.float32)

        vec_mat = l2_norm_rows(np.vstack(scoped_vecs))
        if entry.get("centroid") is not None:
            centroid = l2_norm_rows(np.asarray(entry["centroid"], dtype=np.float32).reshape(-1))
        else:
            centroid = l2_norm_rows(np.mean(vec_mat, axis=0))

        # Representative posts closest to centroid
        sims = (vec_mat @ centroid).reshape(-1)
        rep_order = np.argsort(-sims)[: min(REP_POSTS_COUNT, len(scoped_posts))]
        rep_posts = []
        for r_idx in rep_order:
            ri = int(r_idx)
            pinfo = scoped_posts[ri]
            rep_posts.append(
                {
                    "post_id": scoped_orig_ids[ri],
                    "text": pinfo["text"],
                    "similarity": round(float(sims[ri]), 6),
                    "timestamp": pinfo["timestamp"],
                    "platform": pinfo["platform"],
                    "subreddit": pinfo["subreddit"],
                }
            )

        # Topic-scoped KeyBERT candidate extraction + MMR
        cleaned_lower = [t.lower() for t in texts if t.strip()]
        candidates = []
        if cleaned_lower:
            vec = CountVectorizer(
                ngram_range=NGRAM_RANGE,
                stop_words=list(STOPWORDS),
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-']{1,}\b",
                max_features=300,
            )
            try:
                vec.fit(cleaned_lower)
                candidates = [c for c in vec.get_feature_names_out() if is_valid_phrase(c)]
            except ValueError:
                candidates = []

        keyword_scores = []
        if candidates:
            aggregated_doc = " . ".join(texts)
            raw_kw = kb_model.extract_keywords(
                aggregated_doc,
                candidates=candidates,
                keyphrase_ngram_range=NGRAM_RANGE,
                stop_words=list(STOPWORDS),
                use_mmr=True,
                diversity=MMR_DIVERSITY,
                top_n=min(TOP_N * 2, len(candidates)),
            )
            filtered_kw = [(str(k), float(s)) for k, s in raw_kw if is_valid_phrase(str(k))]
            keyword_scores = dedup_phrases(filtered_kw, top_n=TOP_N)

        results.append(
            {
                "topic_id": tid,
                "post_count": len(scoped_posts),
                "keywords": [k for k, _ in keyword_scores],
                "keyword_scores": [[k, round(s, 6)] for k, s in keyword_scores],
                "representative_post_ids": [rp["post_id"] for rp in rep_posts],
                "representative_posts": rep_posts,
                "scoped_post_ids": scoped_orig_ids,
                "metadata": {
                    "subreddit_distribution": subreddit_dist,
                    "platform_distribution": {"reddit": len(scoped_posts)},
                },
            }
        )
        print(
            "Topic %s (%d posts) -> keywords: %s"
            % (tid, len(scoped_posts), ", ".join(k for k, _ in keyword_scores[:5])),
            flush=True,
        )

    elapsed = round(time.perf_counter() - start, 3)
    output_payload = {
        "model_name": MODEL_NAME,
        "device": device,
        "gpu_name": gpu_name,
        "cuda_available": bool(cuda_available),
        "ngram_range": list(NGRAM_RANGE),
        "use_mmr": True,
        "mmr_diversity": MMR_DIVERSITY,
        "num_topics": len(results),
        "elapsed_seconds": elapsed,
        "topics": results,
    }
    OUTPUT_JSON.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print("Saved KeyBERT output:", OUTPUT_JSON, "| elapsed: %.3fs" % elapsed, flush=True)


if __name__ == "__main__":
    main()
