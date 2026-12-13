"""Evaluation & Comparative Experiments module.

Provides:
- Clustering quality metrics & human-assessment rubric export
  (``clustering_eval.py``)
- Strictly chronological trend detection evaluation harness (``trend_eval.py``)
- Reproducible comparative experiments (DenStream vs. OPTICS & HDBSCAN) and
  DenStream hyperparameter sensitivity sweeps (``experiments.py``,
  ``run_experiments.py``)
"""

from src.evaluation.clustering_eval import (
    ClusterSizeStats,
    ClusteringEvalResult,
    HUMAN_RUBRIC_CRITERIA,
    compute_intra_cluster_coherence,
    evaluate_clustering,
    export_human_assessment_rubric,
)
from src.evaluation.experiments import (
    AlgorithmRunResult,
    SensitivityEntry,
    generate_evaluation_markdown,
    generate_synthetic_stream_dataset,
    run_denstream_experiment,
    run_denstream_sensitivity_sweep,
    run_full_evaluation_suite,
    run_hdbscan_experiment,
    run_optics_experiment,
)
from src.evaluation.trend_eval import (
    ChronologicalBenchmarkTopic,
    PerTopicEvalRecord,
    TrendEvalResult,
    build_standard_chronological_benchmark,
    evaluate_real_stream_trends,
    evaluate_trend_detection_chronological,
)

__all__ = [
    "AlgorithmRunResult",
    "ChronologicalBenchmarkTopic",
    "ClusterSizeStats",
    "ClusteringEvalResult",
    "HUMAN_RUBRIC_CRITERIA",
    "PerTopicEvalRecord",
    "SensitivityEntry",
    "TrendEvalResult",
    "build_standard_chronological_benchmark",
    "compute_intra_cluster_coherence",
    "evaluate_clustering",
    "evaluate_real_stream_trends",
    "evaluate_trend_detection_chronological",
    "export_human_assessment_rubric",
    "generate_evaluation_markdown",
    "generate_synthetic_stream_dataset",
    "run_denstream_experiment",
    "run_denstream_sensitivity_sweep",
    "run_full_evaluation_suite",
    "run_hdbscan_experiment",
    "run_optics_experiment",
]
