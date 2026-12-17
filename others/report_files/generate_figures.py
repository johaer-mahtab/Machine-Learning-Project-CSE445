"""Reproducible publication-quality figure generator for the CSE445 IEEE report.

Reads verified project data and artifacts directly from the repository:
- data/posts.csv
- artifacts/posts_embeddings.npz
- artifacts/evaluation_report.json
- artifacts/denstream_calibration_report.json
- artifacts/pipeline_output.json

Outputs 6 vector PDF figures into others/report_files/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.manifold import TSNE
from scipy.stats import gaussian_kde

# Resolve repository root relative to this script
REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DATA_DIR = REPO_ROOT / "data"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global IEEE publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Colorblind-safe Okabe-Ito / IEEE palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "dark": "#222222",
    "slate": "#555555",
    "light_bg": "#F7F9FB",
}


def _draw_box(ax, x, y, w, h, title, subtitle="", fc="#EFF4FA", ec="#1D4E89", lw=1.0, title_size=7.0, sub_size=5.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#111111", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#333333", zorder=4, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#111111", zorder=4)


def _draw_arrow(ax, p1, p2, color="#333333", lw=1.0, style="-|>", ls="-", rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style, mutation_scale=8.5,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=2,
    )
    ax.add_patch(arr)


def make_fig1_architecture() -> None:
    """14-stage pipeline architecture with strict trend-decoupling boundary."""
    fig, ax = plt.subplots(figsize=(7.1, 2.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    # Top row: Core streaming discovery & labeling path (y = 2.15..3.35)
    # 1. Ingestion & Preprocessing
    _draw_box(ax, 0.10, 2.25, 1.48, 1.05,
              "1. Ingestion &\nPreprocessing",
              "CSVLoader, Cleaner,\nSHA-256 Dedup, UTC",
              fc="#EBF3FB", ec="#0072B2", title_size=6.8, sub_size=5.5)

    # 2. SBERT Embeddings
    _draw_box(ax, 1.82, 2.25, 1.45, 1.05,
              "2. SBERT Encoder\n(Colab T4 GPU)",
              "all-MiniLM-L6-v2\n384-D, L2-Norm",
              fc="#EBF3FB", ec="#0072B2", title_size=6.8, sub_size=5.5)

    # 3. Incremental DenStream
    _draw_box(ax, 3.51, 2.25, 1.68, 1.05,
              "3. Incremental\nDenStream",
              "p-MC / o-MC, 2^-lambda*dt\nUnit-Center DBSCAN",
              fc="#E6F5F0", ec="#009E73", title_size=6.8, sub_size=5.5)

    # 4. Persistent Topic Tracker
    _draw_box(ax, 5.43, 2.25, 1.65, 1.05,
              "4. Topic Identity\n& Evolution",
              "4-Signal Matcher:\nCont./Split/Merge/React.",
              fc="#E6F5F0", ec="#009E73", title_size=6.8, sub_size=5.5)

    # 5. KeyBERT + LLM Labeling
    _draw_box(ax, 7.32, 2.25, 1.42, 1.05,
              "5. Topic Labeling",
              "KeyBERT (MMR 1-3g)\n+ Triggered LLM/Cache",
              fc="#FFF4E6", ec="#D55E00", title_size=6.8, sub_size=5.5)

    # 6. Serving / Dashboard (Right column spanning)
    _draw_box(ax, 8.95, 0.25, 0.95, 3.05,
              "FastAPI\nREST API\n&\nInteractive\nDashboard",
              "Explore &\nTechnical\nViews",
              fc="#F3EBF7", ec="#882255", title_size=6.6, sub_size=5.4)

    # Arrows across top row
    _draw_arrow(ax, (1.58, 2.78), (1.82, 2.78), color="#0072B2")
    _draw_arrow(ax, (3.27, 2.78), (3.51, 2.78), color="#0072B2")
    _draw_arrow(ax, (5.19, 2.78), (5.43, 2.78), color="#009E73")
    _draw_arrow(ax, (7.08, 2.78), (7.32, 2.78), color="#009E73")
    _draw_arrow(ax, (8.74, 2.78), (8.95, 2.78), color="#D55E00")

    # Persistence bus (bottom-left, x=0.10..4.05)
    _draw_box(ax, 0.10, 0.22, 3.95, 1.04,
              "PostgreSQL 16 + pgvector (VECTOR(384), HNSW)\n+ Atomic JSON Fallback",
              "posts | topics | micro_clusters (CF1/CF2)\ntopic_activity | topic_evolution | pipeline_state",
              fc="#F2F4F7", ec="#444444", title_size=6.1, sub_size=5.2)

    # Decoupled Trend Detection Box (bottom-right-center, x=4.32..8.74)
    decouple_rect = FancyBboxPatch(
        (4.32, 0.16), 4.42, 1.52,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor="#FFFBF2", edgecolor="#B85000", linewidth=1.1, linestyle="--", zorder=1,
    )
    ax.add_patch(decouple_rect)
    ax.text(6.53, 1.54, "Independent Trend Engine (No DenStream / o-MCs)",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color="#9E4200", zorder=4)

    _draw_box(ax, 4.44, 0.28, 1.28, 1.06,
              "Window\nAggregator",
              "24h UTC Buckets\nPost Counts",
              fc="#FFFFFF", ec="#D55E00", lw=0.85, title_size=6.3, sub_size=5.2)
    _draw_box(ax, 5.88, 0.28, 1.38, 1.06,
              "4 Temporal\nIndicators",
              "Roll Avg, Growth,\nPoisson-Z, CUSUM",
              fc="#FFFFFF", ec="#D55E00", lw=0.85, title_size=6.3, sub_size=5.2)
    _draw_box(ax, 7.42, 0.28, 1.20, 1.06,
              "5-State\nClassifier",
              "Emerging / Trending\nStable/Decl./Dorm.",
              fc="#FFFFFF", ec="#D55E00", lw=0.85, title_size=6.3, sub_size=5.2)

    _draw_arrow(ax, (5.72, 0.81), (5.88, 0.81), color="#B85000")
    _draw_arrow(ax, (7.26, 0.81), (7.42, 0.81), color="#B85000")
    _draw_arrow(ax, (8.62, 0.81), (8.95, 0.81), color="#882255")

    # Vertical / persistence connections
    # Embeddings -> DB
    _draw_arrow(ax, (2.54, 2.25), (2.54, 1.26), color="#555555", style="<->", lw=0.9)
    # DenStream -> DB (CF1/CF2)
    _draw_arrow(ax, (3.85, 2.25), (3.85, 1.26), color="#555555", style="<->", lw=0.9)
    ax.text(3.30, 1.78, "CF1/CF2\nRecovery", ha="center", va="center", fontsize=5.2, color="#444444")
    # Tracker -> Trend Aggregator (terminates cleanly at top border of decoupled box)
    _draw_arrow(ax, (6.05, 2.25), (5.08, 1.68), color="#009E73", lw=1.0)
    ax.text(6.08, 1.96, "PersistentTopic +\nTimestamped Posts", ha="left", va="center",
            fontsize=5.2, color="#00664B")
    # DB <-> API
    _draw_arrow(ax, (4.05, 0.25), (8.95, 0.25), color="#555555", style="<->", lw=0.8, ls=":", rad=0.06)

    fig.savefig(FIG_DIR / "fig1_architecture.pdf")
    plt.close(fig)


def make_fig2_embedding_geometry() -> None:
    """Pairwise cosine similarity separation & 2D t-SNE projection of 384-D embeddings."""
    npz = np.load(ARTIFACTS_DIR / "posts_embeddings.npz", allow_pickle=True)
    emb = npz["embeddings"].astype(np.float64)
    subs = npz["subreddits"].astype(str)

    # Normalize defensively
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norms > 1e-12, norms, 1.0)

    sim = emb @ emb.T
    triu = np.triu(np.ones((len(emb), len(emb)), dtype=bool), k=1)
    same_mask = (subs[:, None] == subs[None, :]) & triu
    diff_mask = (subs[:, None] != subs[None, :]) & triu
    same_cos = sim[same_mask]
    diff_cos = sim[diff_mask]

    # t-SNE projection with cosine metric
    tsne = TSNE(n_components=2, perplexity=30, metric="cosine", init="pca", random_state=42)
    coords = tsne.fit_transform(emb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Cosine similarity distributions
    xs = np.linspace(-0.22, 0.85, 350)
    kde_same = gaussian_kde(same_cos)
    kde_diff = gaussian_kde(diff_cos)

    ax1.hist(diff_cos, bins=45, density=True, alpha=0.25, color=PALETTE["slate"], edgecolor="none")
    ax1.hist(same_cos, bins=45, density=True, alpha=0.28, color=PALETTE["blue"], edgecolor="none")
    ax1.plot(xs, kde_diff(xs), color=PALETTE["slate"], lw=1.4, label=f"Cross-subreddit ($\\mu={diff_cos.mean():.3f}$)")
    ax1.plot(xs, kde_same(xs), color=PALETTE["blue"], lw=1.6, label=f"Intra-subreddit ($\\mu={same_cos.mean():.3f}$)")

    ax1.axvline(diff_cos.mean(), color=PALETTE["slate"], ls=":", lw=1.0)
    ax1.axvline(same_cos.mean(), color=PALETTE["blue"], ls=":", lw=1.0)

    # Chordal radius eps=0.74 => cos = 1 - eps^2 / 2 = 0.7262
    cos_eps = 1.0 - (0.74 ** 2) / 2.0
    ax1.axvline(cos_eps, color=PALETTE["orange"], ls="--", lw=1.2)
    ax1.text(cos_eps - 0.02, 10.8, "$\\varepsilon=0.74$\n($\\cos\\approx 0.726$)",
             ha="right", va="top", fontsize=6.4, color=PALETTE["orange"], fontweight="bold")

    ax1.annotate("4.0$\\times$ mean\nseparation", xy=(0.135, 4.2), xytext=(0.30, 7.6),
                 arrowprops=dict(arrowstyle="->", color="#222222", lw=0.8),
                 fontsize=6.6, fontweight="bold", color="#222222")

    ax1.set_xlim(-0.22, 0.82)
    ax1.set_ylim(0, 12.2)
    ax1.set_xlabel("Pairwise Cosine Similarity $\\cos(\\mathbf{u}, \\mathbf{v})$")
    ax1.set_ylabel("Probability Density")
    ax1.set_title("(a) Intra- vs. Cross-Subreddit Similarity")
    ax1.grid(True, ls="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): t-SNE colored by subreddit
    sub_order = ["gaming", "movies", "science", "space", "sports"]
    sub_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"], PALETTE["amber"]]
    sub_markers = ["o", "s", "^", "D", "v"]
    for sub, col, mk in zip(sub_order, sub_colors, sub_markers):
        idx = subs == sub
        ax2.scatter(coords[idx, 0], coords[idx, 1], s=14, alpha=0.78, color=col,
                    marker=mk, edgecolors="white", linewidths=0.25, label=f"r/{sub}")

    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    ax2.set_title("(b) t-SNE of 384-D SBERT Post Embeddings ($N=500$)")
    ax2.grid(True, ls="--")
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, markerscale=1.1, handletextpad=0.3, columnspacing=0.7)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig2_embedding_geometry.pdf")
    plt.close(fig)


def make_fig3_comparative_clustering() -> None:
    """DenStream vs OPTICS vs HDBSCAN comparative metrics & balance."""
    with open(ARTIFACTS_DIR / "evaluation_report.json", "r", encoding="utf-8") as f:
        er = json.load(f)
    comp = er["comparative_clustering"]

    algos = [c["algorithm"] for c in comp]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"]]

    metrics_spec = [
        ("Ref NMI", [c["metrics"]["reference_nmi"] for c in comp]),
        ("Ref ARI", [c["metrics"]["reference_ari"] for c in comp]),
        ("Weighted\nCoherence", [c["metrics"]["intra_cluster_coherence_weighted"] for c in comp]),
        ("Cosine\nSilhouette", [c["metrics"]["silhouette_cosine"] for c in comp]),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 3.15), gridspec_kw={"height_ratios": [1.35, 1.0]})

    x = np.arange(len(metrics_spec))
    width = 0.26
    for i, (algo, col) in enumerate(zip(algos, colors)):
        vals = [m[1][i] for m in metrics_spec]
        bars = ax1.bar(x + (i - 1) * width, vals, width, label=f"{algo}" + (" (Primary)" if i == 0 else " (Batch)"),
                       color=col, edgecolor="#222222", linewidth=0.45, alpha=0.92)
        for b, v in zip(bars, vals):
            y_off = 0.012 if i != 1 else 0.022
            ax1.text(b.get_x() + b.get_width() / 2, v + y_off, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=5.1, color="#111111")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics_spec])
    ax1.set_ylim(0, 0.96)
    ax1.set_ylabel("Score (Higher is Better)")
    ax1.set_title("(a) Semantic Quality & Reference Alignment")
    ax1.grid(True, axis="y", ls="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Structural balance (Largest cluster share % vs Runtime ms)
    shares = [c["metrics"]["size_distribution"]["largest_cluster_share"] * 100.0 for c in comp]
    runtimes = [c["runtime_seconds"] for c in comp]
    y_pos = np.arange(len(algos))
    bars2 = ax2.barh(y_pos, shares, height=0.52, color=colors, edgecolor="#222222", linewidth=0.45, alpha=0.90)
    for b, sh, rt, c_obj in zip(bars2, shares, runtimes, comp):
        k = c_obj["metrics"]["num_clusters"]
        ax2.text(sh + 1.2, b.get_y() + b.get_height() / 2,
                 f"{sh:.1f}%  (K={k}, {rt:.3f}s)",
                 va="center", ha="left", fontsize=6.2, color="#111111")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(algos)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 68)
    ax2.set_xlabel("Largest Cluster Share (%) & Runtime")
    ax2.set_title("(b) Cluster Size Balance & Execution Latency")
    ax2.grid(True, axis="x", ls="--")

    fig.tight_layout(h_pad=1.0)
    fig.savefig(FIG_DIR / "fig3_comparative_clustering.pdf")
    plt.close(fig)


def make_fig4_sensitivity_sweep() -> None:
    """2x2 DenStream hyperparameter sensitivity sweep from evaluation_report.json."""
    with open(ARTIFACTS_DIR / "evaluation_report.json", "r", encoding="utf-8") as f:
        er = json.load(f)
    sweep = er["denstream_sensitivity"]

    params = [
        ("epsilon", "(a) Micro-Cluster Radius $\\varepsilon$", 0.72, False),
        ("beta", "(b) Outlier Fraction $\\beta$", 0.50, False),
        ("mu", "(c) Core Weight Threshold $\\mu$", 4.0, False),
        ("decay_lambda", "(d) Decay Rate $\\lambda$ (h$^{-1}$)", 0.002, True),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 2.95))
    axes = axes.ravel()

    for idx, (pname, title, base_val, is_log) in enumerate(params):
        ax = axes[idx]
        rows = sorted([r for r in sweep if r["swept_param"] == pname], key=lambda r: r["param_value"])
        xs = [r["param_value"] for r in rows]
        sil = [r["metrics"]["silhouette_cosine"] if r["metrics"]["silhouette_cosine"] is not None else np.nan for r in rows]
        coh = [r["metrics"]["intra_cluster_coherence_weighted"] for r in rows]
        nmi = [r["metrics"]["reference_nmi"] for r in rows]
        noise = [r["metrics"]["noise_proportion"] * 100.0 for r in rows]

        l1, = ax.plot(xs, nmi, marker="o", ms=3.8, color=PALETTE["blue"], label="Ref NMI")
        l2, = ax.plot(xs, coh, marker="s", ms=3.5, color=PALETTE["green"], label="Coherence")
        l3, = ax.plot(xs, sil, marker="^", ms=3.8, color=PALETTE["purple"], label="Silhouette")
        ax.axvline(base_val, color="#555555", ls="--", lw=0.9)

        ax2 = ax.twinx()
        l4, = ax2.plot(xs, noise, marker="D", ms=3.3, ls="-.", color=PALETTE["orange"], label="Noise %")
        ax2.set_ylim(25, 105)
        ax2.tick_params(axis="y", labelsize=6.8, colors=PALETTE["orange"])
        if idx in (1, 3):
            ax2.set_ylabel("Noise (%)", color=PALETTE["orange"], fontsize=7.5)
        else:
            ax2.set_yticklabels([])

        if is_log:
            ax.set_xscale("log")
        ax.set_ylim(0.0, 1.08)
        if idx in (0, 2):
            ax.set_ylabel("Metric Score", fontsize=7.5)
        ax.set_title(title)
        ax.grid(True, ls="--")

        if idx == 0:
            lines = [l1, l2, l3, l4]
            labels = [l.get_label() for l in lines]
            ax.legend(lines, labels, loc="lower left", ncol=2, frameon=True, framealpha=0.92,
                      fontsize=6.1, handlelength=1.6, columnspacing=0.6)

    fig.tight_layout(h_pad=0.9, w_pad=1.0)
    fig.savefig(FIG_DIR / "fig4_sensitivity_sweep.pdf")
    plt.close(fig)


def make_fig5_streaming_evolution() -> None:
    """Chronological DenStream state growth & Pass-5 merge lineage."""
    with open(ARTIFACTS_DIR / "denstream_calibration_report.json", "r", encoding="utf-8") as f:
        cal = json.load(f)
    passes = cal["chronological_passes"]

    posts = [p["processed_posts"] for p in passes]
    pmc = [p["p_micro_clusters"] for p in passes]
    omc = [p["o_micro_clusters"] for p in passes]
    mac = [p["macro_clusters"] for p in passes]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 2.75), gridspec_kw={"height_ratios": [1.28, 0.95]})

    ax1.plot(posts, pmc, marker="o", ms=4.2, color=PALETTE["blue"], label="p-micro-clusters")
    ax1.plot(posts, omc, marker="s", ms=4.0, color=PALETTE["orange"], label="o-micro-clusters")
    ax1.set_ylabel("Micro-Cluster Count")
    ax1.set_xticks(posts)
    ax1.set_ylim(0, 132)
    ax1.grid(True, ls="--")

    ax1b = ax1.twinx()
    l_mac, = ax1b.plot(posts, mac, marker="^", ms=4.5, ls="--", color=PALETTE["green"], label="Macro-clusters ($K$)")
    ax1b.set_ylabel("Macro-Clusters ($K$)", color=PALETTE["green"])
    ax1b.set_ylim(0, 15)
    ax1b.tick_params(axis="y", colors=PALETTE["green"], labelsize=7.0)

    h1, lbl1 = ax1.get_legend_handles_labels()
    h2, lbl2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, lbl1 + lbl2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax1.set_xlabel("Chronologically Processed Posts")
    ax1.set_title("(a) Streaming Micro/Macro-Cluster Growth")

    # Panel (b): Evolution event schematic (24 continuations + Pass-5 Alzheimer's merge)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 2.4)
    ax2.axis("off")
    ax2.set_title("(b) Observed Topic Evolution Lineage (26 Events)")

    _draw_box(ax2, 0.15, 1.28, 3.15, 0.82, "topic_0008 (Pass 4)",
              "Brain/Alzheimer's (n=10)", fc="#EBF3FB", ec=PALETTE["blue"], title_size=6.0, sub_size=5.1)
    _draw_box(ax2, 0.15, 0.16, 3.15, 0.82, "topic_0011 (Pass 4)",
              "Midlife Brain/AD (n=11)", fc="#EBF3FB", ec=PALETTE["blue"], title_size=6.0, sub_size=5.1)
    _draw_box(ax2, 5.10, 0.72, 4.75, 0.86, "topic_0013 (Pass 5 Merge)",
              "Unified Brain/AD (n=23, 100% sci.)", fc="#E6F5F0", ec=PALETTE["green"], title_size=6.0, sub_size=5.1)

    _draw_arrow(ax2, (3.30, 1.69), (5.10, 1.28), color=PALETTE["orange"], lw=1.2)
    _draw_arrow(ax2, (3.30, 0.57), (5.10, 1.04), color=PALETTE["orange"], lw=1.2)
    ax2.text(4.22, 1.84, "$S=0.702$", fontsize=5.6, fontweight="bold", color=PALETTE["orange"], ha="center")
    ax2.text(4.22, 0.34, "$S=0.848$", fontsize=5.6, fontweight="bold", color=PALETTE["orange"], ha="center")
    ax2.text(5.0, 2.24, "24 Continuation Events  +  2 Merge Events  (0 Splits)",
             ha="center", va="center", fontsize=6.0, color="#333333", style="italic")

    fig.tight_layout(h_pad=0.8)
    fig.savefig(FIG_DIR / "fig5_streaming_evolution.pdf")
    plt.close(fig)


def make_fig6_trend_dynamics() -> None:
    """Real-stream causal trend indicators & change-points on topic_0004 and topic_0010."""
    with open(ARTIFACTS_DIR / "pipeline_output.json", "r", encoding="utf-8") as f:
        po = json.load(f)

    panels = [
        ("topic_0004", "(a) Topic 0004: Film & Game Trailers ($n=60$, max $Z=7.37$)"),
        ("topic_0010", "(b) Topic 0010: Lunar & Mars Missions ($n=23$, 100% space)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.22))

    for ax, (tid, title) in zip(axes, panels):
        ws = sorted([w for w in po["activity_windows"] if w["topic_id"] == tid], key=lambda w: w["time_window"])
        idx = np.arange(len(ws))
        counts = np.array([w["post_count"] for w in ws], dtype=float)
        r_short = np.array([w["rolling_average"] for w in ws], dtype=float)
        r_long = np.array([w["long_rolling_average"] for w in ws], dtype=float)
        zs = np.array([w["z_score"] for w in ws], dtype=float)
        cps = [i for i, w in enumerate(ws) if w.get("change_point_detected")]
        dates = [w["time_window"][5:10] for w in ws]

        ax.bar(idx, counts, width=0.72, color=PALETTE["sky"], alpha=0.55, edgecolor=PALETTE["blue"], linewidth=0.4, label="Post count")
        l1, = ax.plot(idx, r_short, color=PALETTE["blue"], lw=1.35, label="Short rolling avg")
        l2, = ax.plot(idx, r_long, color=PALETTE["green"], lw=1.2, ls="--", label="Long baseline avg")

        ax2 = ax.twinx()
        l3, = ax2.plot(idx, zs, color=PALETTE["orange"], lw=1.15, alpha=0.9, label="Baseline $Z$-score")
        ax2.axhline(1.5, color=PALETTE["orange"], ls=":", lw=0.7, alpha=0.65)
        if cps:
            ax2.scatter(cps, zs[cps], marker="^", s=24, color="#B2182B", zorder=5, label="Change-point")

        tick_step = max(1, len(idx) // 6)
        ax.set_xticks(idx[::tick_step])
        ax.set_xticklabels([dates[i] for i in idx[::tick_step]], rotation=22, ha="right")
        ax.set_xlabel("24h UTC Window (MM-DD)")
        ax.set_ylabel("Posts / Window")
        ax2.set_ylabel("Baseline $Z$-Score", color=PALETTE["orange"])
        ax2.tick_params(axis="y", colors=PALETTE["orange"], labelsize=6.8)
        ax.set_title(title)
        ax.grid(True, ls="--")

        if tid == "topic_0004":
            h1, lbl1 = ax.get_legend_handles_labels()
            h2, lbl2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, lbl1 + lbl2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig6_trend_dynamics.pdf")
    plt.close(fig)


def main() -> None:
    make_fig1_architecture()
    make_fig2_embedding_geometry()
    make_fig3_comparative_clustering()
    make_fig4_sensitivity_sweep()
    make_fig5_streaming_evolution()
    make_fig6_trend_dynamics()
    generated = sorted(p.name for p in FIG_DIR.glob("*.pdf"))
    print(f"Generated {len(generated)} figures in {FIG_DIR}: {generated}")


if __name__ == "__main__":
    main()
