"""Remote Colab GPU script: generate 384-dim L2-normalized SBERT embeddings.

Strictly ASCII-only so Windows colab-cli (cp1252) can read and execute it safely.
Inputs on Colab VM:
  - /content/posts.csv
Outputs on Colab VM:
  - /content/posts_embeddings.npz (post_ids, embeddings, timestamps, subreddits)
  - /content/embed_summary.json
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INPUT_CSV = Path("/content/posts.csv")
OUTPUT_NPZ = Path("/content/posts_embeddings.npz")
OUTPUT_SUMMARY = Path("/content/embed_summary.json")
BATCH_SIZE = 64

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(value):
    if pd.isna(value):
        return ""
    text = str(value)
    text = CTRL_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def main():
    start = time.perf_counter()

    print("PyTorch version:", torch.__version__, flush=True)
    cuda_available = torch.cuda.is_available()
    print("CUDA available:", cuda_available, flush=True)
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    print("Device:", gpu_name, flush=True)
    device = "cuda" if cuda_available else "cpu"

    if not INPUT_CSV.exists():
        raise FileNotFoundError("Missing input dataset: " + str(INPUT_CSV))

    df = pd.read_csv(INPUT_CSV)
    required_cols = ["post_id", "text", "timestamp", "subreddit"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError("Missing required column in posts.csv: " + col)

    post_ids = [str(pid).strip() for pid in df["post_id"].tolist()]
    if len(post_ids) != len(set(post_ids)):
        raise ValueError("Duplicate post_id values detected in posts.csv")

    cleaned_texts = [clean_text(t) for t in df["text"].tolist()]
    timestamps = ["" if pd.isna(ts) else str(ts).strip() for ts in df["timestamp"].tolist()]
    subreddits = ["" if pd.isna(sr) else str(sr).strip() for sr in df["subreddit"].tolist()]
    missing_ts_count = sum(1 for ts in timestamps if ts == "")

    print("Loaded rows:", len(post_ids), "| missing timestamps:", missing_ts_count, flush=True)
    print("Loading SBERT model:", MODEL_NAME, "on", device, flush=True)

    model = SentenceTransformer(MODEL_NAME, device=device)
    embeddings = model.encode(
        cleaned_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape != (len(post_ids), 384):
        raise ValueError("Unexpected embedding shape: " + str(embeddings.shape))
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Non-finite values found in generated embeddings")

    norms = np.linalg.norm(embeddings, axis=1)
    norm_min = float(norms.min())
    norm_max = float(norms.max())
    norm_mean = float(norms.mean())

    print("Embeddings shape:", embeddings.shape, "| dtype:", embeddings.dtype, flush=True)
    print(
        "L2 norms -> min: %.6f | max: %.6f | mean: %.6f" % (norm_min, norm_max, norm_mean),
        flush=True,
    )

    np.savez(
        OUTPUT_NPZ,
        post_ids=np.asarray(post_ids, dtype=np.str_),
        embeddings=embeddings,
        timestamps=np.asarray(timestamps, dtype=np.str_),
        subreddits=np.asarray(subreddits, dtype=np.str_),
    )

    subreddit_counts = {}
    for sr in subreddits:
        subreddit_counts[sr] = subreddit_counts.get(sr, 0) + 1

    elapsed = round(time.perf_counter() - start, 3)
    summary = {
        "model_name": MODEL_NAME,
        "device": device,
        "gpu_name": gpu_name,
        "cuda_available": bool(cuda_available),
        "num_posts": int(len(post_ids)),
        "embedding_dim": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "normalized": True,
        "l2_norm_min": norm_min,
        "l2_norm_max": norm_max,
        "l2_norm_mean": norm_mean,
        "missing_timestamps": int(missing_ts_count),
        "subreddit_counts": subreddit_counts,
        "npz_keys": ["post_ids", "embeddings", "timestamps", "subreddits"],
        "elapsed_seconds": elapsed,
    }
    OUTPUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="ascii")

    print("Saved NPZ:", OUTPUT_NPZ, "| bytes:", OUTPUT_NPZ.stat().st_size, flush=True)
    print("Saved summary:", OUTPUT_SUMMARY, flush=True)
    print("Completed in %.3fs" % elapsed, flush=True)


if __name__ == "__main__":
    main()
