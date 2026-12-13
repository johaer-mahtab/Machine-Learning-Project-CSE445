"""CLI runner for reproducible evaluation and comparative experiments.

Usage
-----
Run on real ``data/posts.csv`` + Colab-generated ``artifacts/posts_embeddings.npz``::

    python -m src.evaluation.run_experiments

Run on deterministic synthetic 384-dim embeddings (offline/CI smoke mode)::

    python -m src.evaluation.run_experiments --synthetic --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.clustering import DenStreamConfig
from src.evaluation.experiments import (
    generate_evaluation_markdown,
    generate_synthetic_stream_dataset,
    run_full_evaluation_suite,
)


def load_real_dataset(
    csv_path: str | Path = "data/posts.csv",
    npz_path: str | Path = "artifacts/posts_embeddings.npz",
) -> dict[str, Any]:
    """Load real posts CSV and Colab SBERT embeddings NPZ aligned by post_id."""
    csv_p = Path(csv_path)
    npz_p = Path(npz_path)
    if not npz_p.exists():
        raise FileNotFoundError(
            f"Embeddings NPZ not found at {npz_p}. Generate it via Colab CLI first "
            f"or pass --synthetic."
        )

    data = np.load(npz_p, allow_pickle=False)
    post_ids = [str(x) for x in data["post_ids"].tolist()]
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    timestamps = [str(x) for x in data["timestamps"].tolist()]
    subreddits = (
        [str(x) for x in data["subreddits"].tolist()]
        if "subreddits" in data
        else None
    )

    text_by_id: dict[str, str] = {}
    if csv_p.exists():
        with csv_p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                pid = str(row.get("post_id", "")).strip()
                text_by_id[pid] = str(row.get("text", ""))
                text_by_id[f"reddit:{pid}"] = str(row.get("text", ""))

    texts = [text_by_id.get(pid, "") for pid in post_ids]
    return {
        "embeddings": embeddings,
        "timestamps": timestamps,
        "post_ids": post_ids,
        "reference_labels": subreddits,
        "texts": texts,
        "platforms": ["reddit"] * len(post_ids),
    }


def save_evaluation_outputs(
    report: dict[str, Any],
    *,
    json_path: str | Path = "artifacts/evaluation_report.json",
    md_path: str | Path = "docs/evaluation_results.md",
) -> tuple[Path, Path]:
    """Persist structured JSON and Markdown evaluation reports to disk."""
    jp = Path(json_path)
    mp = Path(md_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)

    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = generate_evaluation_markdown(report)
    mp.write_text(md_text, encoding="utf-8")
    return jp, mp


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Run CSE445 evaluation & comparative clustering/trend experiments."
    )
    parser.add_argument(
        "--csv",
        default="data/posts.csv",
        help="Path to posts CSV dataset.",
    )
    parser.add_argument(
        "--embeddings",
        default="artifacts/posts_embeddings.npz",
        help="Path to SBERT embeddings NPZ archive.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic 384-dim dataset instead of real NPZ.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--epsilon", type=float, default=0.72, help="DenStream base epsilon."
    )
    parser.add_argument("--beta", type=float, default=0.5, help="DenStream base beta.")
    parser.add_argument("--mu", type=float, default=4.0, help="DenStream base mu.")
    parser.add_argument(
        "--decay-lambda",
        type=float,
        default=0.002,
        help="DenStream exponential decay lambda (per hour).",
    )
    parser.add_argument(
        "--macro-eps-factor",
        type=float,
        default=1.25,
        help="DenStream offline macro-clustering epsilon multiplier.",
    )
    parser.add_argument(
        "--init-points",
        type=int,
        default=40,
        help="DenStream warm-up buffer size.",
    )
    parser.add_argument(
        "--trend-window",
        default="6h",
        help="Time window specification for stream trend evaluation.",
    )
    parser.add_argument(
        "--out-json",
        default="artifacts/evaluation_report.json",
        help="Output path for JSON evaluation report.",
    )
    parser.add_argument(
        "--out-md",
        default="docs/evaluation_results.md",
        help="Output path for Markdown evaluation report.",
    )
    parser.add_argument(
        "--out-rubric-json",
        default="artifacts/human_eval_rubric.json",
        help="Output path for human-assessment rubric JSON.",
    )
    args = parser.parse_args(argv)

    if args.synthetic:
        ds = generate_synthetic_stream_dataset(seed=args.seed)
        dataset_name = f"synthetic_384d_seed{args.seed}"
        ds_cfg = DenStreamConfig(
            epsilon=0.58,
            beta=0.5,
            mu=4.0,
            decay_lambda=0.01,
            dim=int(ds["embeddings"].shape[1]),
            init_points=25,
            macro_epsilon_factor=1.6,
        )
    else:
        ds = load_real_dataset(csv_path=args.csv, npz_path=args.embeddings)
        dataset_name = f"{args.csv} + {args.embeddings}"
        ds_cfg = DenStreamConfig(
            epsilon=args.epsilon,
            beta=args.beta,
            mu=args.mu,
            decay_lambda=args.decay_lambda,
            dim=int(ds["embeddings"].shape[1]),
            init_points=args.init_points,
            macro_epsilon_factor=args.macro_eps_factor,
        )

    real_sweep = (
        None
        if args.synthetic
        else {
            "epsilon": [0.65, 0.72, 0.76, 0.80, 0.84],
            "beta": [0.35, 0.45, 0.50, 0.65],
            "mu": [2.5, 3.0, 4.0, 5.0],
            "decay_lambda": [0.001, 0.002, 0.005, 0.02],
        }
    )
    optics_params = (
        None
        if args.synthetic
        else {"min_samples": 4, "xi": 0.02, "min_cluster_size": 4, "metric": "cosine"}
    )
    hdbscan_params = (
        None
        if args.synthetic
        else {"min_cluster_size": 5, "min_samples": 3, "metric": "cosine"}
    )

    report = run_full_evaluation_suite(
        ds["embeddings"],
        ds["timestamps"],
        ds["post_ids"],
        dataset_name=dataset_name,
        seed=args.seed,
        denstream_config=ds_cfg,
        optics_params=optics_params,
        hdbscan_params=hdbscan_params,
        param_sweep=real_sweep,
        reference_labels=ds.get("reference_labels"),
        texts=ds.get("texts"),
        platforms=ds.get("platforms"),
        trend_window=args.trend_window,
        rubric_json_path=args.out_rubric_json,
    )
    jp, mp = save_evaluation_outputs(
        report, json_path=args.out_json, md_path=args.out_md
    )
    print(f"Saved JSON report to {jp}")
    print(f"Saved Markdown report to {mp}")
    return report


if __name__ == "__main__":
    main()
