"""CLI entry point for Dynamic Social Media Topic Clustering & Emerging Trend Detection.

Subcommands
-----------
- ``run-pipeline``: Execute the full 14-stage chronological pipeline with crash/restart recovery.
- ``serve``:        Launch the FastAPI REST API + Interactive Visualization Dashboard via Uvicorn.
- ``evaluate``:     Run clustering quality, chronological trend, and comparative baseline experiments.
- ``status``:       Inspect configuration, PostgreSQL+pgvector connectivity, artifacts, and topics.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import uvicorn

from src.api.app import create_app
from src.clustering import DenStreamConfig
from src.config import configure_logging, load_config
from src.db.connection import DatabaseManager
from src.evaluation.run_experiments import main as run_experiments_main
from src.pipeline import PipelineRunner


def _cmd_run_pipeline(args: argparse.Namespace) -> int:
    cfg = load_config(config_path=args.config)
    configure_logging(args.log_level or cfg.project.log_level)

    if args.window_hours is not None:
        cfg.trends.window_size_hours = float(args.window_hours)
    if args.llm_provider:
        cfg.labeling.llm.provider = str(args.llm_provider)

    ds_cfg: Optional[DenStreamConfig] = None
    if any(
        val is not None
        for val in (
            args.epsilon,
            args.beta,
            args.mu,
            args.decay_lambda,
            args.macro_eps_factor,
            args.init_points,
        )
    ):
        base = DenStreamConfig.from_app_config(cfg.denstream, dim=cfg.embeddings.dimension)
        if args.epsilon is not None:
            base.epsilon = float(args.epsilon)
        if args.beta is not None:
            base.beta = float(args.beta)
        if args.mu is not None:
            base.mu = float(args.mu)
        if args.decay_lambda is not None:
            base.decay_lambda = float(args.decay_lambda)
        if args.macro_eps_factor is not None:
            base.macro_epsilon_factor = float(args.macro_eps_factor)
        if args.init_points is not None:
            base.init_points = int(args.init_points)
        ds_cfg = base

    runner = PipelineRunner(
        config=cfg,
        use_postgres=not args.no_db,
        denstream_config=ds_cfg,
        snapshot_path=args.snapshot,
        checkpoint_path=args.checkpoint,
        topic_keywords_path=args.keywords,
    )
    result = runner.run(
        csv_path=args.data,
        embeddings_npz_path=args.embeddings,
        resume=not args.fresh,
        macro_cluster_interval=args.macro_interval,
    )
    print(json.dumps(result.summary_dict(), indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config(config_path=args.config)
    configure_logging(args.log_level or cfg.project.log_level)

    host = args.host or cfg.api.host
    port = int(args.port or cfg.api.port)

    fastapi_app = create_app(
        config=cfg,
        snapshot_path=args.snapshot,
        evaluation_report_path=args.eval_report,
    )
    print(f"Serving Topic Clustering & Emerging Trend Dashboard at http://{host}:{port}/")
    uvicorn.run(fastapi_app, host=host, port=port, log_level=(args.log_level or cfg.project.log_level).lower())
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    eval_argv: list[str] = []
    if args.synthetic:
        eval_argv.append("--synthetic")
    if args.csv:
        eval_argv.extend(["--csv", args.csv])
    if args.embeddings:
        eval_argv.extend(["--embeddings", args.embeddings])
    if args.seed is not None:
        eval_argv.extend(["--seed", str(args.seed)])
    if args.epsilon is not None:
        eval_argv.extend(["--epsilon", str(args.epsilon)])
    if args.beta is not None:
        eval_argv.extend(["--beta", str(args.beta)])
    if args.mu is not None:
        eval_argv.extend(["--mu", str(args.mu)])
    if args.decay_lambda is not None:
        eval_argv.extend(["--decay-lambda", str(args.decay_lambda)])
    if args.macro_eps_factor is not None:
        eval_argv.extend(["--macro-eps-factor", str(args.macro_eps_factor)])
    if args.trend_window:
        eval_argv.extend(["--trend-window", args.trend_window])
    if args.out_json:
        eval_argv.extend(["--out-json", args.out_json])
    if args.out_md:
        eval_argv.extend(["--out-md", args.out_md])

    run_experiments_main(eval_argv)
    return 0


def _check_database_status(cfg: Any, skip_db: bool = False) -> tuple[bool, str]:
    if skip_db:
        return False, "Skipped (--no-db)"
    try:
        with socket.create_connection((cfg.database.host, int(cfg.database.port)), timeout=1.5):
            pass
    except OSError as exc:
        return False, f"PostgreSQL unreachable at {cfg.database.host}:{cfg.database.port} ({exc})"
    return DatabaseManager(cfg.database).is_available()


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(config_path=args.config)
    artifacts_dir = Path(cfg.project.artifacts_dir)

    db_ok, db_msg = _check_database_status(cfg, skip_db=bool(getattr(args, "no_db", False)))

    artifact_files = {
        "posts_csv": Path(cfg.project.data_path),
        "posts_embeddings_npz": Path(cfg.embeddings.cache_path),
        "topic_assignments_json": artifacts_dir / "topic_assignments.json",
        "topic_keywords_json": artifacts_dir / "topic_keywords.json",
        "pipeline_output_json": artifacts_dir / "pipeline_output.json",
        "pipeline_checkpoint_json": artifacts_dir / "pipeline_checkpoint.json",
        "evaluation_report_json": artifacts_dir / "evaluation_report.json",
    }

    artifacts_status: dict[str, Any] = {}
    for name, path in artifact_files.items():
        artifacts_status[name] = {
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
        }

    snapshot_summary: Optional[dict[str, Any]] = None
    snap_path = artifact_files["pipeline_output_json"]
    if snap_path.exists():
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            status_counts: dict[str, int] = {}
            for t in snap.get("topics", []):
                st = str(t.get("current_status", "unknown"))
                status_counts[st] = status_counts.get(st, 0) + 1
            snapshot_summary = {
                "generated_at": snap.get("generated_at"),
                "database_backend": snap.get("database_backend"),
                "topic_count": len(snap.get("topics", [])),
                "post_count": len(snap.get("posts", [])),
                "activity_window_count": len(snap.get("activity_windows", [])),
                "evolution_event_count": len(snap.get("evolution_events", [])),
                "status_counts": status_counts,
            }
        except Exception as exc:
            snapshot_summary = {"error": str(exc)}

    report = {
        "project": cfg.project.name,
        "embedding_model": cfg.embeddings.model_name,
        "llm_provider": cfg.labeling.llm.provider,
        "database": {
            "host": cfg.database.host,
            "port": cfg.database.port,
            "name": cfg.database.name,
            "pgvector_ready": db_ok,
            "message": db_msg,
        },
        "artifacts": artifacts_status,
        "latest_pipeline_snapshot": snapshot_summary,
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Dynamic Social Media Topic Clustering & Emerging Trend Detection CLI",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML configuration file (defaults to config/default.yaml).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override logging level (DEBUG, INFO, WARNING, ERROR).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # run-pipeline
    p_run = subparsers.add_parser(
        "run-pipeline",
        help="Execute the full 14-stage chronological streaming pipeline.",
    )
    p_run.add_argument("--data", default=None, help="Path to posts CSV (default from config).")
    p_run.add_argument("--embeddings", default=None, help="Path to SBERT embeddings NPZ cache.")
    p_run.add_argument("--keywords", default=None, help="Path to Colab topic_keywords.json.")
    p_run.add_argument("--snapshot", default=None, help="Output JSON snapshot path.")
    p_run.add_argument("--checkpoint", default=None, help="Crash-recovery checkpoint JSON path.")
    p_run.add_argument(
        "--fresh",
        action="store_true",
        help="Start fresh instead of resuming from an existing checkpoint.",
    )
    p_run.add_argument(
        "--no-db",
        action="store_true",
        help="Skip PostgreSQL connection and run with offline repository + JSON snapshot.",
    )
    p_run.add_argument("--epsilon", type=float, default=None, help="Override DenStream epsilon.")
    p_run.add_argument("--beta", type=float, default=None, help="Override DenStream beta.")
    p_run.add_argument("--mu", type=float, default=None, help="Override DenStream mu.")
    p_run.add_argument(
        "--decay-lambda", type=float, default=None, help="Override DenStream decay lambda."
    )
    p_run.add_argument(
        "--macro-eps-factor",
        type=float,
        default=None,
        help="Override DenStream macro-clustering epsilon multiplier.",
    )
    p_run.add_argument(
        "--init-points", type=int, default=None, help="Override DenStream warm-up buffer size."
    )
    p_run.add_argument(
        "--macro-interval",
        type=int,
        default=None,
        help="Run macro-clustering & topic tracking every N streamed posts.",
    )
    p_run.add_argument(
        "--window-hours",
        type=float,
        default=None,
        help="Override trend aggregation window size in hours.",
    )
    p_run.add_argument(
        "--llm-provider",
        default=None,
        help="Override LLM labeling provider (openai_compatible, gemini, ollama, fallback).",
    )
    p_run.set_defaults(func=_cmd_run_pipeline)

    # serve
    p_serve = subparsers.add_parser(
        "serve",
        help="Start FastAPI REST API and Interactive Visualization Dashboard.",
    )
    p_serve.add_argument("--host", default=None, help="Bind host (default from config).")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default from config).")
    p_serve.add_argument("--snapshot", default=None, help="Path to pipeline_output.json snapshot.")
    p_serve.add_argument(
        "--eval-report", default=None, help="Path to evaluation_report.json metrics file."
    )
    p_serve.set_defaults(func=_cmd_serve)

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Run clustering, chronological trend, and OPTICS/HDBSCAN comparative evaluation.",
    )
    p_eval.add_argument("--synthetic", action="store_true", help="Run on synthetic 384-dim stream.")
    p_eval.add_argument("--csv", default=None, help="Path to posts CSV.")
    p_eval.add_argument("--embeddings", default=None, help="Path to SBERT embeddings NPZ.")
    p_eval.add_argument("--seed", type=int, default=None, help="Deterministic random seed.")
    p_eval.add_argument("--epsilon", type=float, default=None, help="DenStream base epsilon.")
    p_eval.add_argument("--beta", type=float, default=None, help="DenStream base beta.")
    p_eval.add_argument("--mu", type=float, default=None, help="DenStream base mu.")
    p_eval.add_argument("--decay-lambda", type=float, default=None, help="DenStream decay lambda.")
    p_eval.add_argument(
        "--macro-eps-factor", type=float, default=None, help="DenStream macro epsilon multiplier."
    )
    p_eval.add_argument("--trend-window", default=None, help="Trend evaluation time window (e.g. 6h).")
    p_eval.add_argument("--out-json", default=None, help="Output JSON report path.")
    p_eval.add_argument("--out-md", default=None, help="Output Markdown report path.")
    p_eval.set_defaults(func=_cmd_evaluate)

    # status
    p_status = subparsers.add_parser(
        "status",
        help="Inspect PostgreSQL+pgvector status, generated artifacts, and latest pipeline snapshot.",
    )
    p_status.add_argument(
        "--no-db",
        action="store_true",
        help="Skip PostgreSQL connectivity check.",
    )
    p_status.set_defaults(func=_cmd_status)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
