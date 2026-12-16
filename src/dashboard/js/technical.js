/* PulseStream Intelligence — Interface B: Technical Analysis Mode */
(function (global) {
  "use strict";

  const {
    escapeHtml,
    formatDate,
    formatShortDate,
    formatDateTime,
    formatPct,
    formatNum,
    formatRate,
    statusMeta,
    renderStatusBadge,
    renderGrowthPill,
    ApiClient,
  } = global.PS;

  const {
    getTopicColor,
    renderTopicHistoryChart,
    renderEmbeddingScatter,
    renderEvolutionGraph,
    renderVectorStrip,
  } = global.PSCharts;

  const ANNOTATION_TYPE_META = {
    first_detected: { label: "First Detected", className: "ann-first" },
    change_point: { label: "Change-Point", className: "ann-cp" },
    status_change: { label: "Classification Change", className: "ann-status" },
    peak: { label: "Peak Volume", className: "ann-peak" },
  };

  const techState = {
    selectedStageId: "denstream",
    embMethod: "pca",
    embSelectedTopicId: null,
    embShowOutliers: true,
    mcFilterType: "all",
    mcSearch: "",
    mcSortBy: "decayed_weight",
    mcOrder: "desc",
    mcPage: 1,
    mcPageSize: 12,
    selectedMcId: null,
    identSelectedTopicId: null,
    evoRelFilter: "",
    evoSelectedTopicId: null,
    evoPage: 1,
    evoPageSize: 10,
    trendSelectedTopicId: null,
    trendSortBy: "z_score",
    trendOrder: "desc",
    trendRangePreset: "all",
    trendShowRollingAvg: true,
    trendShowBaseline: true,
    trendShowAnnotations: true,
    trendSelectedAnnotationIdx: null,
    trendDatasetMaxTimestamp: null,
    trendLastDetail: null,
    trendFetchSeq: 0,
    configQuery: "",
  };

  function renderKvGrid(obj) {
    const entries = Object.entries(obj || {});
    if (!entries.length) return `<p style="font-size:12.5px;color:var(--text-muted);">No entries recorded.</p>`;
    return `<div class="kv-grid">${entries
      .map(([k, v]) => {
        let display = v;
        if (v === null || v === undefined) display = "--";
        else if (Array.isArray(v)) display = v.join(", ") || "[]";
        else if (typeof v === "object") display = JSON.stringify(v);
        else if (typeof v === "number" && !Number.isInteger(v)) display = Number(v).toFixed(4);
        return `
          <div class="kv-box">
            <div class="kv-label">${escapeHtml(k)}</div>
            <div class="kv-val">${escapeHtml(String(display))}</div>
          </div>
        `;
      })
      .join("")}</div>`;
  }

  // ============================================================
  // 1. Pipeline Overview (8 Interactive Stages)
  // ============================================================
  async function renderPipeline(container) {
    const data = await ApiClient.getTechnicalPipeline();
    const stages = data.stages || [];
    if (!stages.some((s) => s.id === techState.selectedStageId) && stages.length) {
      techState.selectedStageId = stages[0].id;
    }
    const activeStage = stages.find((s) => s.id === techState.selectedStageId) || stages[0];

    const previewMetric = (s) => {
      const m = s.metrics || {};
      if (s.id === "data_collection") return `${m.total_posts_loaded ?? 0} posts`;
      if (s.id === "preprocessing") return `${m.preprocessed_posts ?? 0} cleaned`;
      if (s.id === "sentence_embeddings") return `${m.embedded_posts ?? 0} × ${m.embedding_dim || 384}d`;
      if (s.id === "denstream") return `${m.potential_micro_clusters ?? 0} p-MC / ${m.outlier_micro_clusters ?? 0} o-MC`;
      if (s.id === "topic_identification") return `${m.labeled_topics ?? 0} labeled`;
      if (s.id === "topic_identity_tracking") return `${m.total_evolution_events ?? 0} events`;
      if (s.id === "temporal_analysis") return `${m.activity_windows ?? 0} windows`;
      if (s.id === "trend_classification") return `${m.classified_topics ?? 0} classified`;
      return s.status;
    };

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">ML Processing Pipeline</h2>
          <p class="section-desc">End-to-end streaming architecture from raw social ingestion to temporal trend classification. Click any stage to inspect contracts, metrics, and parameters.</p>
        </div>
        <span class="source-chip mono">Backend: ${escapeHtml(data.database_backend || "unknown")}</span>
      </div>

      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">8-Stage Execution Flow</h3>
            <p class="card-subtitle">
              Snapshot generated ${data.generated_at ? formatDateTime(data.generated_at) : "--"} ·
              Checkpoint: ${data.checkpoint_available ? `Saved (${formatDateTime(data.checkpoint_saved_at)})` : "Unavailable"}
            </p>
          </div>
        </div>

        <div class="pipeline-flow">
          ${stages
            .map(
              (s) => `
                <button
                  class="pipeline-stage-node ${s.id === activeStage.id ? "active" : ""}"
                  data-stage-id="${escapeHtml(s.id)}"
                  type="button"
                >
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;">
                    <span class="stage-step-num">0${s.order}</span>
                    <span class="status-badge ${s.status === "completed" ? "status-emerging" : "status-dormant"}" style="font-size:10px;padding:1px 6px;">
                      ${escapeHtml(s.status)}
                    </span>
                  </div>
                  <div class="stage-name">${escapeHtml(s.name)}</div>
                  <div class="stage-metric-preview">${escapeHtml(previewMetric(s))}</div>
                </button>
              `
            )
            .join("")}
        </div>
      </section>

      ${
        activeStage
          ? `<section class="card" id="tech-stage-detail">
               <div class="card-header">
                 <div>
                   <span class="mono" style="font-size:11.5px;color:var(--tech-accent);font-weight:600;">STAGE 0${activeStage.order} · ${escapeHtml(activeStage.id.toUpperCase())}</span>
                   <h3 class="card-title" style="font-size:18px;margin-top:2px;">${escapeHtml(activeStage.name)}</h3>
                   <p class="card-subtitle" style="font-size:13.5px;color:var(--text-secondary);">${escapeHtml(activeStage.purpose)}</p>
                 </div>
                 <span class="status-badge ${activeStage.status === "completed" ? "status-emerging" : "status-dormant"}">${escapeHtml(activeStage.status)}</span>
               </div>

               <div class="two-col-grid" style="margin-bottom:16px;">
                 <div class="kv-box">
                   <div class="kv-label">Stage Input</div>
                   <div style="margin-top:4px;font-size:13px;font-weight:500;">${escapeHtml(activeStage.input_description)}</div>
                 </div>
                 <div class="kv-box">
                   <div class="kv-label">Stage Output</div>
                   <div style="margin-top:4px;font-size:13px;font-weight:500;">${escapeHtml(activeStage.output_description)}</div>
                 </div>
               </div>

               <h4 style="margin:0 0 8px;font-size:12.5px;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-muted);">Observed Metrics</h4>
               ${renderKvGrid(activeStage.metrics)}

               <h4 style="margin:16px 0 8px;font-size:12.5px;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-muted);">Configured Parameters</h4>
               ${renderKvGrid(activeStage.parameters)}

               <h4 style="margin:16px 0 8px;font-size:12.5px;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-muted);">Execution Info</h4>
               ${renderKvGrid(activeStage.execution_info)}
             </section>`
          : ""
      }
    `;

    container.querySelectorAll("[data-stage-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        techState.selectedStageId = btn.getAttribute("data-stage-id");
        renderPipeline(container);
      });
    });
  }

  // ============================================================
  // 2. Clustering Analysis (DenStream + 2D Embeddings + MCs)
  // ============================================================
  async function renderClustering(container) {
    const [clust, emb, overview] = await Promise.all([
      ApiClient.getTechnicalClustering(),
      ApiClient.getTechnicalEmbeddings(techState.embMethod),
      ApiClient.getOverviewMetrics(),
    ]);

    const stats = clust.stats || {};
    const evalReport = overview.evaluation || null;

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">DenStream Clustering &amp; Embedding Space</h2>
          <p class="section-desc">Inspect damped potential/outlier micro-clusters, 2D embedding projections, noise points, and configured hyperparameters.</p>
        </div>
        <span class="source-chip mono">Source: ${escapeHtml(clust.parameter_source || "config")}</span>
      </div>

      <!-- Cluster Statistics -->
      <div class="kpi-grid-5">
        <div class="kpi-card">
          <span class="kpi-label">Potential Micro-Clusters</span>
          <span class="kpi-value mono">${stats.potential_micro_clusters ?? 0}</span>
          <span class="kpi-foot">Core p-MCs (w &ge; &beta;&middot;&mu;)</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Outlier Micro-Clusters</span>
          <span class="kpi-value mono">${stats.outlier_micro_clusters ?? 0}</span>
          <span class="kpi-foot">Pending / low-weight o-MCs</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Finalized Macro-Clusters</span>
          <span class="kpi-value mono">${stats.finalized_macro_clusters ?? 0}</span>
          <span class="kpi-foot">${stats.persistent_topics ?? 0} persistent topics</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Noise / Unassigned Posts</span>
          <span class="kpi-value mono">${stats.noise_points ?? 0}</span>
          <span class="kpi-foot">${stats.assigned_posts ?? 0} assigned of ${stats.total_posts ?? 0}</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Average Cluster Size</span>
          <span class="kpi-value mono">${stats.average_cluster_size ?? 0}</span>
          <span class="kpi-foot">Posts per persistent topic</span>
        </div>
      </div>

      <!-- 2D Embedding Visualization -->
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">2D Embedding Projection</h3>
            <p class="card-subtitle">
              ${
                emb.available
                  ? `${emb.total_points} posts (${emb.assigned_points} clustered, ${emb.outlier_points} outliers) · ${emb.embedding_dim}-dim ${escapeHtml(emb.model_name)}`
                  : "Embedding cache unavailable."
              }
            </p>
          </div>
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <label style="font-size:12.5px;display:inline-flex;align-items:center;gap:5px;color:var(--text-secondary);">
              <input id="cl-show-outliers" type="checkbox" ${techState.embShowOutliers ? "checked" : ""} /> Show outliers
            </label>
            <div class="segmented" role="group" aria-label="Projection method">
              ${["pca", "tsne", "umap"]
                .map((m) => {
                  const avail = (emb.available_methods || ["pca", "tsne"]).includes(m);
                  return `<button class="seg-btn ${techState.embMethod === m ? "active" : ""}" data-emb-method="${m}" type="button" ${
                    avail ? "" : 'disabled title="umap-learn is not installed in this environment"'
                  }>${m.toUpperCase()}</button>`;
                })
                .join("")}
            </div>
          </div>
        </div>

        <div class="notice-banner info" style="margin-bottom:12px;">
          <span>
            <strong>2D Projection Note:</strong> ${escapeHtml(
              emb.projection_note ||
                "This plot is a 2D dimensionality-reduced projection of high-dimensional SBERT embeddings, not the original 384-D space."
            )}
            ${
              emb.explained_variance_ratio
                ? ` Explained variance: PC1 ${(emb.explained_variance_ratio[0] * 100).toFixed(1)}%, PC2 ${(
                    emb.explained_variance_ratio[1] * 100
                  ).toFixed(1)}%.`
                : ""
            }
          </span>
        </div>

        <div class="detail-split">
          <div>
            <div id="cl-scatter-wrap" class="svg-chart-wrap"></div>
            <div class="chart-legend">
              <span class="legend-item"><i class="legend-dot" style="background:#2563eb;"></i>Clustered Post</span>
              <span class="legend-item"><i class="legend-dot" style="background:#94a3b8;"></i>Outlier / Unassigned</span>
              <span class="legend-item"><span class="mono" style="font-weight:700;">&#9670;</span>Topic Centroid</span>
            </div>
          </div>
          <div class="card" style="padding:14px;background:#fcfcfd;" id="cl-cluster-inspector"></div>
        </div>
      </section>

      <!-- Micro-cluster Inspection -->
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">DenStream Micro-Cluster Inspection</h3>
            <p class="card-subtitle">
              ${
                clust.available
                  ? `Stream clock: ${formatDateTime(stats.current_stream_time_iso)} · Last pruning: ${
                      stats.last_pruning_time_iso ? formatDateTime(stats.last_pruning_time_iso) : "--"
                    }`
                  : "Micro-cluster checkpoint state is unavailable in the current provider."
              }
            </p>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <input id="mc-search" type="search" value="${escapeHtml(techState.mcSearch)}" placeholder="Filter MC ID, topic, or post ID..." style="width:220px;" />
            <div class="segmented">
              <button class="seg-btn ${techState.mcFilterType === "all" ? "active" : ""}" data-mc-type="all" type="button">All</button>
              <button class="seg-btn ${techState.mcFilterType === "potential" ? "active" : ""}" data-mc-type="potential" type="button">Potential</button>
              <button class="seg-btn ${techState.mcFilterType === "outlier" ? "active" : ""}" data-mc-type="outlier" type="button">Outlier</button>
            </div>
          </div>
        </div>

        <div id="mc-table-region"></div>
        <div id="mc-detail-region" style="margin-top:14px;"></div>
      </section>

      <!-- DenStream Parameters & Evaluation Benchmarks -->
      <div class="two-col-grid">
        <section class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">DenStream Configuration</h3>
              <p class="card-subtitle">Read-only parameters from ${escapeHtml(clust.parameter_source || "config/default.yaml")}.</p>
            </div>
            <span class="status-badge status-dormant">Read-only</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px;">
            ${(clust.parameters || [])
              .map(
                (p) => `
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:8px 0;border-bottom:1px solid var(--surface-subtle);">
                    <div>
                      <div style="font-weight:650;font-size:13px;">${escapeHtml(p.label)}</div>
                      <div style="font-size:12px;color:var(--text-muted);">${escapeHtml(p.description)}</div>
                    </div>
                    <code class="mono" style="font-weight:600;background:var(--surface-subtle);padding:2px 8px;border-radius:5px;">${escapeHtml(String(p.value))}</code>
                  </div>
                `
              )
              .join("")}
          </div>
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Clustering Evaluation Benchmarks</h3>
              <p class="card-subtitle">Metrics from evaluation_report.json when available.</p>
            </div>
          </div>
          ${renderEvaluationSummary(evalReport, clust.calibration_summary)}
        </section>
      </div>
    `;

    const scatterWrap = container.querySelector("#cl-scatter-wrap");
    renderEmbeddingScatter(emb, scatterWrap, {
      selectedTopicId: techState.embSelectedTopicId,
      showOutliers: techState.embShowOutliers,
      onSelectTopic: (tid) => {
        techState.embSelectedTopicId = techState.embSelectedTopicId === tid ? null : tid;
        renderEmbeddingScatter(emb, scatterWrap, {
          selectedTopicId: techState.embSelectedTopicId,
          showOutliers: techState.embShowOutliers,
          onSelectTopic: (id) => {
            techState.embSelectedTopicId = techState.embSelectedTopicId === id ? null : id;
            renderClustering(container);
          },
        });
        renderClusterInspector(container.querySelector("#cl-cluster-inspector"), emb);
      },
    });
    renderClusterInspector(container.querySelector("#cl-cluster-inspector"), emb);
    renderMicroClusterTable(container, clust);

    container.querySelectorAll("[data-emb-method]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const m = btn.getAttribute("data-emb-method");
        if (m && !btn.disabled) {
          techState.embMethod = m;
          renderClustering(container);
        }
      });
    });

    const outlierCb = container.querySelector("#cl-show-outliers");
    if (outlierCb) {
      outlierCb.addEventListener("change", () => {
        techState.embShowOutliers = outlierCb.checked;
        renderClustering(container);
      });
    }

    container.querySelectorAll("[data-mc-type]").forEach((btn) => {
      btn.addEventListener("click", () => {
        techState.mcFilterType = btn.getAttribute("data-mc-type");
        techState.mcPage = 1;
        renderMicroClusterTable(container, clust);
        container.querySelectorAll("[data-mc-type]").forEach((b) =>
          b.classList.toggle("active", b.getAttribute("data-mc-type") === techState.mcFilterType)
        );
      });
    });

    const mcSearchInput = container.querySelector("#mc-search");
    if (mcSearchInput) {
      mcSearchInput.addEventListener("input", () => {
        techState.mcSearch = mcSearchInput.value.trim().toLowerCase();
        techState.mcPage = 1;
        renderMicroClusterTable(container, clust);
      });
    }
  }

  function renderClusterInspector(panel, emb) {
    if (!panel) return;
    const centroids = (emb && emb.centroids) || [];
    const points = (emb && emb.points) || [];
    const selId = techState.embSelectedTopicId;

    if (!emb || !emb.available) {
      panel.innerHTML = `<p style="font-size:12.5px;color:var(--text-muted);">No embeddings loaded to inspect.</p>`;
      return;
    }

    const topicIndex = new Map(centroids.map((c, idx) => [c.topic_id, idx]));

    if (!selId) {
      panel.innerHTML = `
        <h4 style="margin:0 0 8px;font-size:13.5px;">Cluster Legend (${centroids.length} topics)</h4>
        <p style="margin:0 0 10px;font-size:12px;color:var(--text-muted);">Click a cluster below or a point/centroid on the plot to isolate and inspect its posts.</p>
        <div style="display:flex;flex-direction:column;gap:4px;max-height:340px;overflow-y:auto;">
          ${centroids
            .map((c) => {
              const col = getTopicColor(c.topic_id, topicIndex);
              return `
                <button class="selector-row" data-pick-cluster="${escapeHtml(c.topic_id)}" type="button" style="flex-direction:row;align-items:center;justify-content:space-between;padding:6px 8px;">
                  <span style="display:flex;align-items:center;gap:7px;min-width:0;">
                    <span class="legend-dot" style="background:${col};flex-shrink:0;"></span>
                    <span style="font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(c.topic_name)}</span>
                  </span>
                  <span class="mono" style="font-size:11px;color:var(--text-muted);">${c.post_count}</span>
                </button>
              `;
            })
            .join("")}
        </div>
      `;
    } else {
      const cent = centroids.find((c) => c.topic_id === selId);
      const memberPts = points.filter((p) => p.topic_id === selId);
      panel.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">
          <strong style="font-size:13px;">${escapeHtml((cent && cent.topic_name) || selId)}</strong>
          <button id="cl-clear-sel" class="btn btn-sm" type="button">All</button>
        </div>
        <div class="mono" style="font-size:11.5px;color:var(--text-muted);margin-bottom:10px;">
          ${escapeHtml(selId)} · ${memberPts.length} projected posts
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;max-height:330px;overflow-y:auto;">
          ${memberPts
            .slice(0, 15)
            .map(
              (p) => `
                <div style="padding:8px;border:1px solid var(--border);border-radius:6px;background:#ffffff;font-size:12px;">
                  <div class="mono" style="font-size:10.5px;color:var(--text-muted);margin-bottom:3px;">${escapeHtml(p.post_id)}${p.subreddit ? ` · r/${escapeHtml(p.subreddit)}` : ""}</div>
                  <div>${escapeHtml(p.text_snippet || "")}</div>
                </div>
              `
            )
            .join("")}
        </div>
      `;
    }

    panel.querySelectorAll("[data-pick-cluster]").forEach((btn) => {
      btn.addEventListener("click", () => {
        techState.embSelectedTopicId = btn.getAttribute("data-pick-cluster");
        renderClustering(panel.closest(".workspace-main") || document.getElementById("workspace-main"));
      });
    });
    const clr = panel.querySelector("#cl-clear-sel");
    if (clr) {
      clr.addEventListener("click", () => {
        techState.embSelectedTopicId = null;
        renderClustering(panel.closest(".workspace-main") || document.getElementById("workspace-main"));
      });
    }
  }

  function renderMicroClusterTable(container, clust) {
    const region = container.querySelector("#mc-table-region");
    const detailEl = container.querySelector("#mc-detail-region");
    if (!region) return;

    if (!clust.available) {
      region.innerHTML = `<div class="empty-panel"><h3>Micro-cluster state unavailable</h3><p>Checkpoint micro-clusters are not present in this snapshot/database.</p></div>`;
      return;
    }

    let rows = [...(clust.micro_clusters || [])];
    if (techState.mcFilterType !== "all") {
      rows = rows.filter((m) => m.mc_type === techState.mcFilterType);
    }
    if (techState.mcSearch) {
      const q = techState.mcSearch;
      rows = rows.filter(
        (m) =>
          m.mc_id.toLowerCase().includes(q) ||
          (m.associated_topic_name || "").toLowerCase().includes(q) ||
          (m.associated_topic_id || "").toLowerCase().includes(q) ||
          (m.post_ids || []).some((pid) => pid.toLowerCase().includes(q))
      );
    }

    const dir = techState.mcOrder === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      const k = techState.mcSortBy;
      const va = a[k] ?? 0;
      const vb = b[k] ?? 0;
      if (typeof va === "string") return va.localeCompare(String(vb)) * dir;
      return (Number(va) - Number(vb)) * dir;
    });

    const totalPages = Math.max(1, Math.ceil(rows.length / techState.mcPageSize));
    if (techState.mcPage > totalPages) techState.mcPage = totalPages;
    const start = (techState.mcPage - 1) * techState.mcPageSize;
    const slice = rows.slice(start, start + techState.mcPageSize);

    region.innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th class="sortable" data-mc-sort="mc_id">MC ID</th>
              <th class="sortable" data-mc-sort="mc_type">Status</th>
              <th class="sortable" data-mc-sort="weight">Stored Weight</th>
              <th class="sortable" data-mc-sort="decayed_weight">Decayed Weight</th>
              <th class="sortable" data-mc-sort="radius">Radius</th>
              <th class="sortable" data-mc-sort="post_count">Posts</th>
              <th>Assigned Topic</th>
              <th class="sortable" data-mc-sort="last_updated">Last Updated</th>
              <th>Decay Factor</th>
            </tr>
          </thead>
          <tbody>
            ${
              slice.length
                ? slice
                    .map(
                      (mc) => `
                        <tr class="clickable-row ${techState.selectedMcId === mc.mc_id ? "selected-row" : ""}" data-mc-id="${escapeHtml(mc.mc_id)}">
                          <td class="mono" style="font-weight:600;">${escapeHtml(mc.mc_id)}</td>
                          <td>
                            <span class="status-badge ${mc.mc_type === "potential" ? "status-emerging" : "status-reactivated"}">
                              ${escapeHtml(mc.mc_type)}
                            </span>
                          </td>
                          <td class="mono">${formatNum(mc.weight, 3)}</td>
                          <td class="mono" style="font-weight:600;">${formatNum(mc.decayed_weight, 3)}</td>
                          <td class="mono">${formatNum(mc.radius, 4)}</td>
                          <td class="mono">${mc.post_count}</td>
                          <td style="font-size:12.5px;">
                            ${
                              mc.associated_topic_name
                                ? `${escapeHtml(mc.associated_topic_name.slice(0, 32))}${mc.associated_topic_name.length > 32 ? "…" : ""}`
                                : `<span style="color:var(--text-muted);">Unassigned</span>`
                            }
                          </td>
                          <td style="font-size:12px;white-space:nowrap;">${mc.last_updated_iso ? formatDateTime(mc.last_updated_iso) : "--"}</td>
                          <td class="mono" title="2^(-${mc.decay_lambda} * ${mc.elapsed_hours}h)">${formatNum(mc.decay_factor, 4)}</td>
                        </tr>
                      `
                    )
                    .join("")
                : `<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:20px;">No micro-clusters match filter.</td></tr>`
            }
          </tbody>
        </table>
        <div class="pagination-bar">
          <span>Showing ${rows.length ? start + 1 : 0}–${Math.min(start + techState.mcPageSize, rows.length)} of ${rows.length} micro-clusters</span>
          <div style="display:flex;gap:6px;">
            <button id="mc-prev" class="btn btn-sm" type="button" ${techState.mcPage <= 1 ? "disabled" : ""}>Previous</button>
            <button id="mc-next" class="btn btn-sm" type="button" ${techState.mcPage >= totalPages ? "disabled" : ""}>Next</button>
          </div>
        </div>
      </div>
    `;

    region.querySelectorAll("th[data-mc-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.getAttribute("data-mc-sort");
        if (techState.mcSortBy === k) techState.mcOrder = techState.mcOrder === "asc" ? "desc" : "asc";
        else {
          techState.mcSortBy = k;
          techState.mcOrder = "desc";
        }
        renderMicroClusterTable(container, clust);
      });
    });

    region.querySelectorAll("tr[data-mc-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const id = tr.getAttribute("data-mc-id");
        techState.selectedMcId = techState.selectedMcId === id ? null : id;
        renderMicroClusterTable(container, clust);
      });
    });

    const prev = region.querySelector("#mc-prev");
    const next = region.querySelector("#mc-next");
    if (prev) prev.addEventListener("click", () => { techState.mcPage--; renderMicroClusterTable(container, clust); });
    if (next) next.addEventListener("click", () => { techState.mcPage++; renderMicroClusterTable(container, clust); });

    const selMc = (clust.micro_clusters || []).find((m) => m.mc_id === techState.selectedMcId);
    if (detailEl) {
      if (!selMc) {
        detailEl.innerHTML = "";
      } else {
        detailEl.innerHTML = `
          <div class="card" style="background:#fcfcfd;">
            <div class="card-header">
              <div>
                <h4 class="card-title mono">Micro-Cluster Inspector: ${escapeHtml(selMc.mc_id)} (${escapeHtml(selMc.mc_type)})</h4>
                <p class="card-subtitle">Created ${selMc.creation_time_iso ? formatDateTime(selMc.creation_time_iso) : "--"} · Elapsed Δt = ${selMc.elapsed_hours}h · Decay 2^(-${selMc.decay_lambda}×${selMc.elapsed_hours}) = ${formatNum(selMc.decay_factor, 4)}</p>
              </div>
              <button id="mc-close-insp" class="btn btn-sm" type="button">Close</button>
            </div>
            <div class="kv-grid" style="margin-bottom:12px;">
              <div class="kv-box"><div class="kv-label">Center Dim / Norm</div><div class="kv-val">${selMc.center_dim}d · ||c||=${selMc.center_norm}</div></div>
              <div class="kv-box"><div class="kv-label">Stored → Decayed Weight</div><div class="kv-val">${selMc.weight} → ${selMc.decayed_weight}</div></div>
              <div class="kv-box"><div class="kv-label">Radius</div><div class="kv-val">${selMc.radius}</div></div>
              <div class="kv-box"><div class="kv-label">Associated Post IDs</div><div class="kv-val" style="font-size:12px;">${escapeHtml((selMc.post_ids || []).join(", ") || "None")}</div></div>
            </div>
            <div style="font-size:12px;color:var(--text-muted);">Center Vector Preview (first 24 / 12 dims): <span class="mono">${escapeHtml(JSON.stringify(selMc.center_preview))}</span></div>
            ${renderVectorStrip(selMc.center_preview)}
          </div>
        `;
        const cls = detailEl.querySelector("#mc-close-insp");
        if (cls) cls.addEventListener("click", () => { techState.selectedMcId = null; renderMicroClusterTable(container, clust); });
      }
    }
  }

  function renderEvaluationSummary(evalReport, calSummary) {
    if (!evalReport && !calSummary) {
      return `<div class="empty-panel"><p>No evaluation_report.json or calibration summary found.</p></div>`;
    }
    const comp = evalReport && (evalReport.comparative_clustering || evalReport.clustering);
    const fm = calSummary && calSummary.final_metrics;
    let html = "";
    if (fm) {
      html += `<h4 style="margin:0 0 8px;font-size:12px;text-transform:uppercase;color:var(--text-muted);">DenStream Calibration Run</h4>`;
      html += renderKvGrid({
        coverage: fm.coverage,
        noise_proportion: fm.noise_proportion,
        subreddit_purity: fm.weighted_subreddit_purity,
        cosine_silhouette: fm.cosine_silhouette,
        restart_exact_match: fm.midstream_restart_exact_match,
      });
    }
    if (comp) {
      html += `<h4 style="margin:14px 0 8px;font-size:12px;text-transform:uppercase;color:var(--text-muted);">Comparative Clustering Evaluation</h4>`;
      const rows = Array.isArray(comp) ? comp : Array.isArray(comp.methods) ? comp.methods : null;
      if (rows) {
        html += `<div class="table-wrap"><table class="data-table"><thead><tr><th>Algorithm</th><th>Clusters</th><th>Silhouette</th><th>Coherence</th><th>Noise</th><th>Runtime</th></tr></thead><tbody>`;
        rows.forEach((entry) => {
          const m = entry.metrics || entry;
          const name = entry.algorithm || entry.method || entry.name || "--";
          const sil = m.silhouette_cosine ?? m.silhouette_score ?? m.silhouette;
          const coh = m.intra_cluster_coherence_weighted ?? m.intra_cluster_coherence_mean;
          const noise = m.noise_proportion;
          const rt = entry.runtime_seconds;
          html += `<tr>
            <td style="font-weight:600;">${escapeHtml(name)}${entry.is_primary ? ` <span class="status-badge status-emerging" style="font-size:10px;padding:1px 6px;">Primary</span>` : ""}</td>
            <td class="mono">${m.num_clusters ?? "--"}</td>
            <td class="mono">${sil != null ? formatNum(sil, 3) : "--"}</td>
            <td class="mono">${coh != null ? formatNum(coh, 3) : "--"}</td>
            <td class="mono">${noise != null ? formatPct(noise, 1) : "--"}</td>
            <td class="mono">${rt != null ? `${formatNum(rt, 2)}s` : "--"}</td>
          </tr>`;
        });
        html += `</tbody></table></div>`;
      } else {
        html += renderKvGrid(comp);
      }
    }
    return html || `<p style="font-size:13px;color:var(--text-muted);">Evaluation report loaded.</p>`;
  }

  // ============================================================
  // 3. Topic Identification Analysis (Cluster -> Label Bridge)
  // ============================================================
  async function renderTopicIdentification(container) {
    const data = await ApiClient.getTechnicalTopicIdentification();
    const items = data.topics || [];
    if (!items.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No identified topics available</h3></div>`;
      return;
    }
    if (!items.some((t) => t.topic_id === techState.identSelectedTopicId)) {
      techState.identSelectedTopicId = items[0].topic_id;
    }
    const sel = items.find((t) => t.topic_id === techState.identSelectedTopicId) || items[0];

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Topic Identification &amp; Cluster Grounding</h2>
          <p class="section-desc">Inspect how raw algorithmic macro-clusters are converted via KeyBERT + LLM synthesis into human-readable topics.</p>
        </div>
      </div>

      <div class="master-detail-grid">
        <section class="card" style="padding:12px;">
          <div style="font-size:12px;font-weight:600;color:var(--text-muted);padding:4px 8px 8px;">SELECT CLUSTER / TOPIC (${items.length})</div>
          <div class="topic-selector-list">
            ${items
              .map(
                (t) => `
                  <button class="selector-row ${t.topic_id === sel.topic_id ? "active" : ""}" data-ident-tid="${escapeHtml(t.topic_id)}" type="button">
                    <div style="display:flex;justify-content:space-between;gap:6px;font-size:11px;" class="mono">
                      <span style="color:var(--tech-accent);">${escapeHtml(t.cluster_info.last_macro_cluster_id || t.topic_id)}</span>
                      <span style="color:var(--text-muted);">${t.cluster_info.post_count} posts</span>
                    </div>
                    <div style="font-size:13px;font-weight:600;color:var(--text);">${escapeHtml(t.topic_name)}</div>
                  </button>
                `
              )
              .join("")}
          </div>
        </section>

        <div style="display:flex;flex-direction:column;gap:16px;">
          <!-- Distinction: Algorithmic Cluster vs Human Label -->
          <div class="two-col-grid">
            <section class="card">
              <div class="card-header">
                <div>
                  <span class="mono" style="font-size:11px;color:var(--text-muted);">STEP 1 · ALGORITHMIC CLUSTER</span>
                  <h3 class="card-title">${escapeHtml(sel.cluster_info.last_macro_cluster_id || "Macro-Cluster")} &rarr; ${escapeHtml(sel.topic_id)}</h3>
                </div>
              </div>
              ${renderKvGrid({
                last_macro_cluster: sel.cluster_info.last_macro_cluster_id || "--",
                p_micro_clusters: (sel.cluster_info.micro_cluster_ids || []).length,
                avg_mc_radius: sel.cluster_info.avg_mc_radius,
                macro_epsilon: sel.cluster_info.macro_epsilon,
                assigned_posts: sel.cluster_info.post_count,
              })}
              <div style="margin-top:10px;font-size:12px;color:var(--text-muted);">
                Member p-MCs: <span class="mono">${escapeHtml((sel.cluster_info.micro_cluster_ids || []).join(", ") || "None")}</span>
              </div>
            </section>

            <section class="card">
              <div class="card-header">
                <div>
                  <span class="mono" style="font-size:11px;color:var(--tech-accent);">STEP 2 · HUMAN-READABLE LABEL</span>
                  <h3 class="card-title">${escapeHtml(sel.topic_name)}</h3>
                </div>
                <span class="status-badge ${sel.llm_labeling.is_fallback ? "status-stable" : "status-emerging"}">${escapeHtml(sel.llm_labeling.provider)}</span>
              </div>
              <p style="margin:0 0 10px;font-size:13px;color:var(--text-secondary);">${escapeHtml(sel.description)}</p>
              <div style="font-size:12px;color:var(--text-muted);display:flex;flex-direction:column;gap:4px;">
                <span><strong>Subject:</strong> ${escapeHtml(sel.main_subject || "--")}</span>
                <span><strong>Model:</strong> <code class="mono">${escapeHtml(sel.llm_labeling.model || "--")}</code> · Trigger: <code class="mono">${escapeHtml(sel.llm_labeling.trigger_reason)}</code> · Cached: ${sel.llm_labeling.cached ? "Yes" : "No"}</span>
                <span>${escapeHtml(sel.llm_labeling.note)}</span>
              </div>
            </section>
          </div>

          <!-- KeyBERT Keywords & Centroid Vector -->
          <div class="two-col-grid">
            <section class="card">
              <div class="card-header">
                <div>
                  <h3 class="card-title">KeyBERT Extracted Keywords</h3>
                  <p class="card-subtitle">MMR=${sel.keybert.config.use_mmr ? "on" : "off"} (diversity=${sel.keybert.config.mmr_diversity}), n-grams ${JSON.stringify(sel.keybert.config.ngram_range)}</p>
                </div>
              </div>
              ${
                sel.keybert.scores_available
                  ? `<div style="display:flex;flex-direction:column;gap:8px;">
                       ${sel.keybert.keyword_scores
                         .map(
                           (kw) => `
                             <div class="score-bar-row">
                               <span style="font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(kw.keyword)}</span>
                               <div class="score-bar-track"><div class="score-bar-fill" style="width:${Math.min(100, Math.max(4, kw.score * 100)).toFixed(0)}%;"></div></div>
                               <span class="mono" style="text-align:right;font-size:12px;">${formatNum(kw.score, 4)}</span>
                             </div>
                           `
                         )
                         .join("")}
                     </div>`
                  : `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                       ${(sel.keybert.keywords || []).map((k) => `<span class="keyword-tag">${escapeHtml(k)}</span>`).join("")}
                     </div>
                     <p style="margin:0;font-size:12px;color:var(--text-muted);">Per-keyword c-TF-IDF/cosine relevance scores are not recorded for this topic in topic_keywords.json.</p>`
              }
            </section>

            <section class="card">
              <div class="card-header">
                <div>
                  <h3 class="card-title">Representative Topic Centroid</h3>
                  <p class="card-subtitle">${sel.centroid_summary.dimension}-dimensional embedding summary &amp; validation</p>
                </div>
              </div>
              ${renderKvGrid({
                dimension: sel.centroid_summary.dimension,
                l2_norm: sel.centroid_summary.l2_norm,
                mean: sel.centroid_summary.mean,
                std: sel.centroid_summary.std,
              })}
              <div style="margin-top:10px;font-size:11.5px;color:var(--text-muted);">First 24 embedding dimensions (green = positive, red = negative):</div>
              ${renderVectorStrip(sel.centroid_summary.preview_values)}
              <div class="notice-banner warn" style="margin-top:12px;">
                <span><strong>Confidence / Validation:</strong> ${escapeHtml(sel.validation.note)}</span>
              </div>
            </section>
          </div>

          <!-- Representative Posts with Cosine Similarity to Centroid -->
          <section class="card">
            <div class="card-header">
              <div>
                <h3 class="card-title">Representative Posts Used for Labeling</h3>
                <p class="card-subtitle">Posts closest to the topic centroid with exact embedding cosine similarity.</p>
              </div>
            </div>
            <div class="post-list">
              ${(sel.representative_posts || [])
                .map(
                  (rp) => `
                    <div class="post-item">
                      <div class="post-item-head">
                        <div>
                          <span class="mono" style="font-weight:600;">${escapeHtml(rp.post_id)}</span>
                          <span class="platform-pill">${escapeHtml(rp.platform)}</span>
                          ${rp.subreddit ? `<span class="platform-pill">r/${escapeHtml(rp.subreddit)}</span>` : ""}
                        </div>
                        <div class="mono">
                          ${rp.cosine_to_centroid != null ? `cos(p, μ) = <strong>${formatNum(rp.cosine_to_centroid, 4)}</strong>` : "cos unavailable"}
                        </div>
                      </div>
                      <p class="post-item-text">${escapeHtml(rp.raw_text)}</p>
                    </div>
                  `
                )
                .join("")}
            </div>
          </section>
        </div>
      </div>
    `;

    container.querySelectorAll("[data-ident-tid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        techState.identSelectedTopicId = btn.getAttribute("data-ident-tid");
        renderTopicIdentification(container);
      });
    });
  }

  // ============================================================
  // 4. Topic Evolution (Identity Tracking Graph + Matching Log)
  // ============================================================
  async function renderEvolution(container) {
    const [evo, topicsRes] = await Promise.all([
      ApiClient.getEvolution({
        relationship_type: techState.evoRelFilter,
        topic_id: techState.evoSelectedTopicId,
      }),
      ApiClient.getTopics(),
    ]);

    const summary = evo.summary || {};
    const edges = evo.edges || [];
    const topics = topicsRes.topics || [];
    const topicMetaMap = new Map(topics.map((t) => [t.topic_id, t]));

    const totalPages = Math.max(1, Math.ceil(edges.length / techState.evoPageSize));
    if (techState.evoPage > totalPages) techState.evoPage = totalPages;
    const start = (techState.evoPage - 1) * techState.evoPageSize;
    const pageEdges = edges.slice(start, start + techState.evoPageSize);

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Topic Identity Tracking &amp; Evolution</h2>
          <p class="section-desc">Multi-signal cluster-to-topic matching across processing passes: continuations, emergence, dormancy, splits, and merges.</p>
        </div>
      </div>

      <div class="kpi-grid-5">
        <div class="kpi-card"><span class="kpi-label">Persistent Topics</span><span class="kpi-value mono">${summary.total_nodes ?? 0}</span><span class="kpi-foot">Tracked identities</span></div>
        <div class="kpi-card"><span class="kpi-label">Total Transitions</span><span class="kpi-value mono">${summary.total_edges ?? 0}</span><span class="kpi-foot">Recorded matching decisions</span></div>
        <div class="kpi-card"><span class="kpi-label">Continuations</span><span class="kpi-value mono" style="color:var(--stable);">${summary.continuations ?? 0}</span><span class="kpi-foot">1-to-1 cluster persistence</span></div>
        <div class="kpi-card"><span class="kpi-label">Splits</span><span class="kpi-value mono" style="color:var(--reactivated);">${summary.splits ?? 0}</span><span class="kpi-foot">Topic divergence</span></div>
        <div class="kpi-card"><span class="kpi-label">Merges</span><span class="kpi-value mono" style="color:#7c3aed;">${summary.merges ?? 0}</span><span class="kpi-foot">Cluster consolidation</span></div>
      </div>

      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Topic Lineage Timeline Graph</h3>
            <p class="card-subtitle">Each horizontal track spans first_seen to last_seen; dots and curves mark pass-to-pass matching decisions. Click a track to focus.</p>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <select id="evo-topic-filter" aria-label="Focus topic">
              <option value="">All Topics</option>
              ${topics
                .map(
                  (t) =>
                    `<option value="${escapeHtml(t.topic_id)}" ${techState.evoSelectedTopicId === t.topic_id ? "selected" : ""}>${escapeHtml(
                      `${t.topic_id}: ${t.topic_name.slice(0, 36)}`
                    )}</option>`
                )
                .join("")}
            </select>
            <div class="segmented">
              ${["", "continuation", "split", "merge"]
                .map(
                  (rel) =>
                    `<button class="seg-btn ${techState.evoRelFilter === rel ? "active" : ""}" data-evo-rel="${rel}" type="button">${
                      rel ? rel.charAt(0).toUpperCase() + rel.slice(1) : "All"
                    }</button>`
                )
                .join("")}
            </div>
          </div>
        </div>
        <div id="evo-graph-wrap" class="svg-chart-wrap"></div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Cluster-to-Topic Matching Log</h3>
            <p class="card-subtitle">Exact similarity signals and matching decisions per pass.</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Persistent Topic</th>
                <th>Previous Topic</th>
                <th>Target Cluster</th>
                <th>Decision</th>
                <th>Composite Score</th>
                <th>Signal Breakdown</th>
              </tr>
            </thead>
            <tbody>
              ${
                pageEdges.length
                  ? pageEdges
                      .map((e) => {
                        const meta = e.metadata || {};
                        const curTopic = topicMetaMap.get(e.current_topic_id);
                        const macroId = meta.macro_cluster_id || (curTopic && curTopic.metadata && curTopic.metadata.last_macro_cluster_id) || "--";
                        return `
                          <tr>
                            <td style="white-space:nowrap;font-size:12px;">${formatDateTime(e.timestamp)}</td>
                            <td>
                              <div class="mono" style="font-weight:600;font-size:12px;">${escapeHtml(e.current_topic_id)}</div>
                              <div style="font-size:12px;color:var(--text-secondary);">${escapeHtml(e.current_topic_name)}</div>
                            </td>
                            <td class="mono" style="font-size:12px;">${escapeHtml(e.previous_topic_id)}</td>
                            <td class="mono" style="font-size:12px;">${escapeHtml(macroId)}</td>
                            <td><span class="status-badge ${e.relationship_type === "continuation" ? "status-stable" : e.relationship_type === "split" ? "status-reactivated" : "status-trending"}">${escapeHtml(e.relationship_type)}</span></td>
                            <td class="mono" style="font-weight:600;">${formatNum(e.similarity_score, 4)}</td>
                            <td class="mono" style="font-size:11.5px;color:var(--text-secondary);">
                              cos=${e.cosine_similarity != null ? formatNum(e.cosine_similarity, 3) : "--"} ·
                              comp=${e.composition_overlap != null ? formatNum(e.composition_overlap, 2) : "--"} ·
                              kw=${e.keyword_overlap != null ? formatNum(e.keyword_overlap, 2) : "--"}
                              ${meta.temporal_continuity != null ? `· temp=${formatNum(meta.temporal_continuity, 2)}` : ""}
                            </td>
                          </tr>
                        `;
                      })
                      .join("")
                  : `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:20px;">No evolution events match current filters.</td></tr>`
              }
            </tbody>
          </table>
          <div class="pagination-bar">
            <span>Showing ${edges.length ? start + 1 : 0}–${Math.min(start + techState.evoPageSize, edges.length)} of ${edges.length} transitions</span>
            <div style="display:flex;gap:6px;">
              <button id="evo-prev" class="btn btn-sm" type="button" ${techState.evoPage <= 1 ? "disabled" : ""}>Previous</button>
              <button id="evo-next" class="btn btn-sm" type="button" ${techState.evoPage >= totalPages ? "disabled" : ""}>Next</button>
            </div>
          </div>
        </div>
      </section>
    `;

    renderEvolutionGraph(evo, container.querySelector("#evo-graph-wrap"), {
      selectedTopicId: techState.evoSelectedTopicId,
      onSelectTopic: (tid) => {
        techState.evoSelectedTopicId = techState.evoSelectedTopicId === tid ? null : tid;
        techState.evoPage = 1;
        renderEvolution(container);
      },
    });

    const tSel = container.querySelector("#evo-topic-filter");
    if (tSel) {
      tSel.addEventListener("change", () => {
        techState.evoSelectedTopicId = tSel.value || null;
        techState.evoPage = 1;
        renderEvolution(container);
      });
    }
    container.querySelectorAll("[data-evo-rel]").forEach((btn) => {
      btn.addEventListener("click", () => {
        techState.evoRelFilter = btn.getAttribute("data-evo-rel");
        techState.evoPage = 1;
        renderEvolution(container);
      });
    });
    const prev = container.querySelector("#evo-prev");
    const next = container.querySelector("#evo-next");
    if (prev) prev.addEventListener("click", () => { techState.evoPage--; renderEvolution(container); });
    if (next) next.addEventListener("click", () => { techState.evoPage++; renderEvolution(container); });
  }

  // ============================================================
  // 5. Trend Detection Analysis
  // ============================================================
  function fmtNumOrDash(val, digits = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return formatNum(val, digits);
  }

  function fmtPctOrDash(val, digits = 0) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return formatPct(val, digits);
  }

  function fmtRateOrDash(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    if (typeof formatRate === "function") return formatRate(val);
    return `${Number(val).toFixed(2)}/hr`;
  }

  function fmtPeriodChange(pctVal) {
    if (pctVal === null || pctVal === undefined || Number.isNaN(Number(pctVal))) return "";
    const num = Number(pctVal);
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(0)}%`;
  }

  function computeTrendRangeDates(maxIso, preset) {
    if (!maxIso || !preset || preset === "all") {
      return { start_date: "", end_date: "" };
    }
    const endDt = new Date(maxIso);
    if (Number.isNaN(endDt.getTime())) {
      return { start_date: "", end_date: "" };
    }
    const hoursMap = { "7d": 24 * 7, "30d": 24 * 30 };
    const hours = hoursMap[preset];
    if (!hours) return { start_date: "", end_date: "" };
    const startDt = new Date(endDt.getTime() - hours * 3600 * 1000);
    return {
      start_date: startDt.toISOString(),
      end_date: endDt.toISOString(),
    };
  }

  function renderInlineTrendError(targetEl, err, onRetry) {
    if (!targetEl) return;
    targetEl.innerHTML = `
      <div class="empty-panel">
        <h3>Could not load trend data</h3>
        <p>${escapeHtml(err && err.message ? err.message : "Unexpected error fetching data.")}</p>
        <button type="button" class="btn btn-primary btn-sm ta-inline-retry">Retry</button>
      </div>
    `;
    const btn = targetEl.querySelector(".ta-inline-retry");
    if (btn && typeof onRetry === "function") btn.addEventListener("click", onRetry);
  }

  async function fetchTechTrendDetail(topicId) {
    if (techState.trendRangePreset !== "all" && !techState.trendDatasetMaxTimestamp) {
      const probe = await ApiClient.getTrendDetail(topicId, {});
      if (probe && probe.dataset_max_timestamp) {
        techState.trendDatasetMaxTimestamp = probe.dataset_max_timestamp;
      } else {
        techState.trendLastDetail = probe;
        return probe;
      }
    }

    const range = computeTrendRangeDates(techState.trendDatasetMaxTimestamp, techState.trendRangePreset);
    const rangeParams = {};
    if (range.start_date) rangeParams.start_date = range.start_date;
    if (range.end_date) rangeParams.end_date = range.end_date;

    const detail = await ApiClient.getTrendDetail(topicId, rangeParams);
    if (detail && detail.dataset_max_timestamp) {
      techState.trendDatasetMaxTimestamp = detail.dataset_max_timestamp;
    }
    techState.trendLastDetail = detail;
    return detail;
  }

  function renderEvidenceCards(detail, ev) {
    const curVol = ev.current_window_volume ?? detail.post_count_window;
    const winHrs = ev.window_size_hours ?? detail.window_size_hours;
    const totalPosts = ev.total_post_count ?? detail.total_post_count ?? detail.post_count;

    const prevVol = ev.previous_window_volume;
    const hasPeriodPair = ev.recent_period_volume != null && ev.previous_period_volume != null;
    const prevSub = hasPeriodPair
      ? `Prior window · Recent ${ev.period_window_count || ""}w: ${ev.recent_period_volume} vs ${ev.previous_period_volume}`
      : "Prior observed window";

    const growthVal = ev.growth_rate ?? detail.growth_rate;
    const wowSub =
      ev.wow_growth_rate != null
        ? `vs baseline · WoW: ${fmtPctOrDash(ev.wow_growth_rate, 1)}`
        : "vs historical baseline";

    const latestRate = ev.latest_arrival_rate;
    const avgRateSub =
      ev.avg_active_arrival_rate != null
        ? `Latest window · Avg active: ${fmtRateOrDash(ev.avg_active_arrival_rate)}`
        : "Latest window";

    const rollAvg = ev.rolling_average ?? detail.rolling_average;
    const baseAvg = ev.baseline_average ?? detail.baseline_average;

    const zScore = ev.z_score ?? detail.z_score;
    const cpDetected = Boolean(
      ev.change_point_detected != null ? ev.change_point_detected : detail.change_point_detected
    );
    const cpScore = ev.change_point_score ?? detail.change_point_score;
    const cpStatus = cpDetected ? "Detected" : "None";
    const cpExtra = cpScore != null ? ` · CUSUM: ${fmtNumOrDash(cpScore, 2)}` : "";

    const isDormant = detail.status === "dormant";
    const consecActive = ev.consecutive_active_windows ?? detail.consecutive_active_windows;
    let persistenceVal = "—";
    if (isDormant && ev.trailing_inactive_windows != null) {
      persistenceVal = `${ev.trailing_inactive_windows} inactive`;
    } else if (consecActive != null) {
      persistenceVal = `${consecActive} active`;
    } else if (ev.trailing_inactive_windows != null) {
      persistenceVal = `${ev.trailing_inactive_windows} inactive`;
    }
    const durText =
      ev.current_status_duration_windows != null
        ? `${ev.current_status_duration_windows}w in state`
        : "—";
    const obsText =
      ev.total_windows_observed != null ? `${ev.total_windows_observed}w observed` : "—";

    const items = [
      {
        label: "Current Window Volume",
        value: curVol != null ? `${curVol} posts` : "—",
        sub: `${winHrs != null ? `${winHrs}h window` : "Window"} · Total: ${totalPosts != null ? totalPosts : "—"}`,
      },
      {
        label: "Previous-Period Volume",
        value: prevVol != null ? `${prevVol} posts` : "—",
        sub: prevSub,
      },
      {
        label: "Volume Change",
        value: fmtPctOrDash(growthVal, 1),
        sub: wowSub,
      },
      {
        label: "Post Arrival Rate",
        value: fmtRateOrDash(latestRate),
        sub: avgRateSub,
      },
      {
        label: "Short Rolling Average",
        value: fmtNumOrDash(rollAvg, 2),
        sub: "posts / window",
      },
      {
        label: "Historical Baseline",
        value: fmtNumOrDash(baseAvg, 2),
        sub: "posts / window",
      },
      {
        label: "Z-Score & CUSUM",
        value: zScore != null ? `${fmtNumOrDash(zScore, 2)} σ` : "—",
        sub: `Change-point: ${cpStatus}${cpExtra}`,
      },
      {
        label: "Persistence & Duration",
        value: persistenceVal,
        sub: `${durText} · ${obsText}`,
      },
    ];

    return `
      <div class="evidence-grid">
        ${items
          .map(
            (it) => `
              <div class="evidence-card">
                <div class="evidence-label">${escapeHtml(it.label)}</div>
                <div class="evidence-value tabular">${escapeHtml(it.value)}</div>
                <div class="evidence-sub">${escapeHtml(it.sub)}</div>
              </div>
            `
          )
          .join("")}
      </div>
    `;
  }

  function renderAnnotationChips(annotations) {
    if (!annotations || !annotations.length) {
      return `<div class="annotation-empty">No chronological event markers recorded in this range.</div>`;
    }

    return `
      <div class="annotation-timeline" role="group" aria-label="Activity event annotations">
        ${annotations
          .map((ann, idx) => {
            const meta = ANNOTATION_TYPE_META[ann.type] || {
              label: ann.type || "Event",
              className: "ann-default",
            };
            const isSel = techState.trendSelectedAnnotationIdx === idx;
            const dotColor =
              ann.type === "first_detected"
                ? "var(--emerging)"
                : ann.type === "change_point"
                ? "var(--declining)"
                : ann.type === "status_change"
                ? "var(--reactivated)"
                : "var(--trending)";
            return `
              <button
                type="button"
                class="annotation-chip ${meta.className} ${isSel ? "active" : ""}"
                data-ta-ann-idx="${idx}"
                aria-pressed="${isSel ? "true" : "false"}"
                style="${isSel ? "border-color:var(--accent);background:var(--accent-soft);color:var(--text);" : ""}"
              >
                <span class="annotation-chip-dot" style="background:${dotColor};" aria-hidden="true"></span>
                <strong>${escapeHtml(meta.label)}</strong>
                <span>${escapeHtml(formatShortDate(ann.time_window))}</span>
                <span class="mono tabular" style="color:var(--text-muted);">${escapeHtml(String(ann.post_count ?? 0))} posts</span>
              </button>
            `;
          })
          .join("")}
      </div>
    `;
  }

  function renderSelectedAnnotationBanner(annotations) {
    if (
      techState.trendSelectedAnnotationIdx === null ||
      !annotations ||
      !annotations[techState.trendSelectedAnnotationIdx]
    ) {
      return "";
    }
    const ann = annotations[techState.trendSelectedAnnotationIdx];
    const meta = ANNOTATION_TYPE_META[ann.type] || { label: ann.type || "Event" };
    const stLabel = ann.status ? statusMeta(ann.status).label : "—";
    return `
      <div style="margin-top:10px;padding:9px 12px;border-radius:var(--radius-sm);border:1px solid var(--accent-border);background:var(--accent-soft);font-size:12.5px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
        <span>
          <strong>${escapeHtml(meta.label)}:</strong>
          ${escapeHtml(ann.label || "")}
        </span>
        <span class="mono" style="color:var(--text-secondary);font-size:11.5px;">
          ${escapeHtml(formatDateTime(ann.time_window))} &middot; ${escapeHtml(String(ann.post_count ?? 0))} posts &middot; State: ${escapeHtml(stLabel)}
        </span>
      </div>
    `;
  }

  function renderWindowLogTable(windows, selectedWindowIso) {
    if (!windows || !windows.length) {
      return `<p class="empty-inline">No activity windows available in the selected range.</p>`;
    }

    const rows = [...windows].reverse();
    return `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Window</th>
              <th>Posts</th>
              <th>Arrival Rate</th>
              <th>Rolling Avg</th>
              <th>Baseline</th>
              <th>Growth</th>
              <th>Z-Score</th>
              <th>CUSUM</th>
              <th>Window Status</th>
            </tr>
          </thead>
          <tbody>
            ${rows
              .map((w) => {
                const isHighlighted = selectedWindowIso && w.time_window === selectedWindowIso;
                return `
                  <tr class="${isHighlighted ? "selected-row" : ""}">
                    <td class="mono" style="white-space:nowrap;font-size:12px;">${escapeHtml(formatDateTime(w.time_window))}</td>
                    <td class="mono tabular" style="font-weight:600;">${escapeHtml(String(w.post_count ?? 0))}</td>
                    <td class="mono tabular">${escapeHtml(fmtRateOrDash(w.arrival_rate))}</td>
                    <td class="mono tabular">${escapeHtml(fmtNumOrDash(w.rolling_average, 2))}</td>
                    <td class="mono tabular">${escapeHtml(fmtNumOrDash(w.long_rolling_average, 2))}</td>
                    <td class="mono tabular">${escapeHtml(fmtPctOrDash(w.growth_rate, 1))}</td>
                    <td class="mono tabular">${escapeHtml(fmtNumOrDash(w.z_score, 2))}</td>
                    <td class="mono tabular">${escapeHtml(fmtNumOrDash(w.change_point_score, 2))}</td>
                    <td>
                      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                        ${renderStatusBadge(w.trend_status || "stable")}
                        ${
                          w.change_point_detected
                            ? `<span class="status-badge status-declining" style="font-size:10px;padding:1px 6px;">Change-Point</span>`
                            : ""
                        }
                      </div>
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  function renderTechChartAndLogSection(container, detail) {
    const explanation = detail.explanation || {};
    const ev = explanation.evidence || {};
    const activitySeries = detail.activity_series || detail.activity_history || [];
    const annotations = explanation.annotations || [];
    const ws = detail.window_summary || {};

    const rangeSummaryParts = [];
    if (ws.window_count != null) rangeSummaryParts.push(`${ws.window_count} windows`);
    if (ws.total_posts_in_range != null) rangeSummaryParts.push(`${ws.total_posts_in_range} posts in range`);
    if (ws.avg_posts_per_window != null) {
      rangeSummaryParts.push(`avg ${fmtNumOrDash(ws.avg_posts_per_window, 1)}/window`);
    }
    if (ws.period_change_pct != null) {
      rangeSummaryParts.push(`period change ${fmtPeriodChange(ws.period_change_pct)}`);
    }

    const subtitleEl = container.querySelector("#ta-range-summary");
    if (subtitleEl) {
      subtitleEl.textContent = rangeSummaryParts.join(" · ") || "Activity windows in range";
    }

    const chartEl = container.querySelector("#ta-explanation-chart");
    if (chartEl) {
      const chartsApi = global.PSCharts || {};
      if (typeof chartsApi.renderTrendExplanationChart === "function") {
        chartsApi.renderTrendExplanationChart(activitySeries, chartEl, {
          annotations,
          baselineAverage: ev.baseline_average ?? detail.baseline_average,
          showRollingAvg: techState.trendShowRollingAvg,
          showBaseline: techState.trendShowBaseline,
          showAnnotations: techState.trendShowAnnotations,
          windowSizeHours: ev.window_size_hours || detail.window_size_hours,
        });
      } else if (typeof renderTopicHistoryChart === "function") {
        renderTopicHistoryChart(activitySeries, chartEl, { mode: "technical" });
      }
    }

    const annWrap = container.querySelector("#ta-annotations-wrap");
    if (annWrap) {
      annWrap.innerHTML =
        renderAnnotationChips(annotations) + renderSelectedAnnotationBanner(annotations);
      annWrap.querySelectorAll("[data-ta-ann-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-ta-ann-idx"));
          techState.trendSelectedAnnotationIdx =
            techState.trendSelectedAnnotationIdx === idx ? null : idx;
          renderTechChartAndLogSection(container, detail);
        });
      });
    }

    const selectedAnn =
      techState.trendSelectedAnnotationIdx !== null
        ? annotations[techState.trendSelectedAnnotationIdx]
        : null;

    const logCountEl = container.querySelector("#ta-log-count");
    if (logCountEl) {
      logCountEl.textContent = `Window-by-Window Statistical Log (${activitySeries.length} windows)`;
    }
    const logWrap = container.querySelector("#ta-window-log-table");
    if (logWrap) {
      logWrap.innerHTML = renderWindowLogTable(
        activitySeries,
        selectedAnn ? selectedAnn.time_window : null
      );
    }

    container.querySelectorAll("[data-ta-range]").forEach((btn) => {
      const code = btn.getAttribute("data-ta-range");
      const active = techState.trendRangePreset === code;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function renderCrossTopicTable(container, topics) {
    const wrap = container.querySelector("#ta-cross-topic-table");
    if (!wrap) return;

    const sortedTopics = [...topics].sort((a, b) => {
      const ta = a.trend_summary || {};
      const tb = b.trend_summary || {};
      const dir = techState.trendOrder === "asc" ? 1 : -1;
      const getVal = (t, ts) => {
        if (techState.trendSortBy === "topic_name") return t.topic_name;
        if (techState.trendSortBy === "post_count_window") return ts.post_count_window || 0;
        if (techState.trendSortBy === "baseline_average") return ts.baseline_average || 0;
        if (techState.trendSortBy === "growth_rate") return ts.growth_rate || 0;
        if (techState.trendSortBy === "z_score") return ts.z_score || 0;
        if (techState.trendSortBy === "change_point_score") return ts.change_point_score || 0;
        return t.post_count || 0;
      };
      const va = getVal(a, ta);
      const vb = getVal(b, tb);
      if (typeof va === "string") return va.localeCompare(String(vb)) * dir;
      return (Number(va) - Number(vb)) * dir;
    });

    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th class="sortable" data-tr-sort="topic_name">Topic</th>
            <th>Status</th>
            <th class="sortable" data-tr-sort="post_count_window">Recent Vol</th>
            <th class="sortable" data-tr-sort="baseline_average">Baseline</th>
            <th class="sortable" data-tr-sort="growth_rate">Growth</th>
            <th class="sortable" data-tr-sort="z_score">Z-Score</th>
            <th class="sortable" data-tr-sort="change_point_score">CUSUM</th>
            <th>Change-Point</th>
          </tr>
        </thead>
        <tbody>
          ${sortedTopics
            .map((t) => {
              const ts = t.trend_summary || {};
              return `
                <tr class="clickable-row ${t.topic_id === techState.trendSelectedTopicId ? "selected-row" : ""}" data-tr-tid="${escapeHtml(t.topic_id)}">
                  <td>
                    <div style="font-weight:600;">${escapeHtml(t.topic_name)}</div>
                    <div class="mono" style="font-size:11px;color:var(--text-muted);">${escapeHtml(t.topic_id)}</div>
                  </td>
                  <td>${renderStatusBadge(t)}</td>
                  <td class="mono">${ts.post_count_window ?? 0}</td>
                  <td class="mono">${formatNum(ts.baseline_average, 2)}</td>
                  <td class="mono">${formatPct(ts.growth_rate, 1)}</td>
                  <td class="mono">${formatNum(ts.z_score, 2)}</td>
                  <td class="mono">${formatNum(ts.change_point_score, 2)}</td>
                  <td>${ts.change_point_detected ? `<span class="status-badge status-declining">Yes</span>` : `<span style="color:var(--text-muted);">No</span>`}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;

    wrap.querySelectorAll("[data-tr-tid]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const nextId = tr.getAttribute("data-tr-tid");
        if (!nextId) return;
        techState.trendSelectedTopicId = nextId;
        techState.trendSelectedAnnotationIdx = null;
        renderTrendAnalysis(container);
      });
    });

    wrap.querySelectorAll("th[data-tr-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.getAttribute("data-tr-sort");
        if (techState.trendSortBy === k) techState.trendOrder = techState.trendOrder === "asc" ? "desc" : "asc";
        else {
          techState.trendSortBy = k;
          techState.trendOrder = k === "topic_name" ? "asc" : "desc";
        }
        renderCrossTopicTable(container, topics);
      });
    });
  }

  async function renderTrendAnalysis(container, initialTopicId) {
    const seq = ++techState.trendFetchSeq;
    const topicsRes = await ApiClient.getTopics({ sort_by: "post_count", order: "desc" });
    if (seq !== techState.trendFetchSeq) return;

    const topics = topicsRes.topics || [];
    if (!topics.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No topics available for temporal trend analysis</h3></div>`;
      return;
    }

    if (initialTopicId && topics.some((t) => t.topic_id === initialTopicId)) {
      if (techState.trendSelectedTopicId !== initialTopicId) {
        techState.trendSelectedTopicId = initialTopicId;
        techState.trendRangePreset = "all";
        techState.trendSelectedAnnotationIdx = null;
      }
    } else if (!topics.some((t) => t.topic_id === techState.trendSelectedTopicId)) {
      techState.trendSelectedTopicId = topics[0].topic_id;
      techState.trendSelectedAnnotationIdx = null;
    }

    const detail = await fetchTechTrendDetail(techState.trendSelectedTopicId);
    if (seq !== techState.trendFetchSeq) return;

    const explanation = detail.explanation || {};
    const ev = explanation.evidence || {};
    const triggeredRules =
      explanation.triggered_rules || (detail.metadata && detail.metadata.triggered_rules) || [];
    const hasTransition =
      detail.previous_status && detail.previous_status !== detail.status;
    const cpDetected = Boolean(
      ev.change_point_detected != null ? ev.change_point_detected : detail.change_point_detected
    );

    const ruleChipsHtml = triggeredRules.length
      ? triggeredRules
          .map((r) => {
            const code = typeof r === "string" ? r : r.code || "";
            const label = typeof r === "string" ? r : r.label || code;
            return `<span class="rule-chip" title="${escapeHtml(code)}">${escapeHtml(label)}</span>`;
          })
          .join("")
      : `<span class="rule-chip rule-chip-muted">Baseline classifier threshold evaluation</span>`;

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Temporal Trend Detection Analysis</h2>
          <p class="section-desc">Inspect rolling baselines, smoothed growth rates, Z-scores, CUSUM change-points, triggered rules, and window-by-window statistical logs.</p>
        </div>
        <select id="ta-topic-select" aria-label="Select topic to inspect">
          ${topics
            .map(
              (t) =>
                `<option value="${escapeHtml(t.topic_id)}" ${
                  t.topic_id === techState.trendSelectedTopicId ? "selected" : ""
                }>${escapeHtml(`${t.topic_id}: ${t.topic_name}`)}</option>`
            )
            .join("")}
        </select>
      </div>

      <!-- A. Classification Header & Deterministic Basis -->
      <section class="trend-hero">
        <div class="trend-hero-top">
          <div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
              <span class="mono" style="font-size:11.5px;color:var(--tech-accent);font-weight:600;">${escapeHtml(detail.topic_id)}</span>
              ${renderStatusBadge(detail)}
              ${renderGrowthPill(detail.growth_rate)}
              ${
                hasTransition
                  ? `<span class="rule-chip">${escapeHtml(
                      statusMeta(detail.previous_status).label
                    )} &rarr; ${escapeHtml(statusMeta(detail.status).label)}</span>`
                  : ""
              }
              <span class="rule-chip" style="${cpDetected ? "border-color:var(--declining-border);color:var(--declining);background:var(--declining-bg);" : ""}">
                Change-point: ${cpDetected ? "Detected" : "None"}
              </span>
            </div>
            <h3 class="topic-hero-title" style="margin:0;">${escapeHtml(detail.topic_name || detail.topic_id)}</h3>
          </div>
        </div>

        ${
          explanation.classification_definition
            ? `<p class="trend-definition">${escapeHtml(explanation.classification_definition)}</p>`
            : ""
        }

        <div class="trend-hero-meta">
          <span>Evaluated: <strong>${escapeHtml(formatDateTime(detail.evaluated_at))}</strong></span>
          <span>Held since: <strong>${
            explanation.classification_since
              ? escapeHtml(formatDate(explanation.classification_since))
              : "—"
          }</strong></span>
          <span>First detected: <strong>${escapeHtml(formatDate(detail.first_seen))}</strong></span>
        </div>

        <div style="display:flex;flex-direction:column;gap:8px;padding-top:8px;border-top:1px solid var(--border);">
          <div style="font-size:12px;color:var(--text-secondary);">
            <strong>Evidence basis:</strong>
            <span>${escapeHtml(
              explanation.evidence_basis ||
                "Deterministic rule-based statistical classifier (no probabilistic confidence score computed)."
            )}</span>
          </div>
          <div class="rule-chips" aria-label="Triggered classification rules">
            ${ruleChipsHtml}
          </div>
        </div>
      </section>

      <!-- B. Classification Reasoning & Raw Trace -->
      <section class="reasoning-callout" aria-label="Statistical classification reasoning and raw trace">
        <div style="font-size:13px;font-weight:700;color:var(--text);">Statistical Classification Trace</div>
        <p class="reasoning-summary">
          ${escapeHtml(explanation.summary || detail.reason || "No statistical summary available.")}
        </p>
        <details class="raw-trace-details">
          <summary>Raw classifier trace</summary>
          <pre class="raw-trace-code">${escapeHtml(
            explanation.raw_reason || detail.reason || "No raw trace recorded."
          )}</pre>
        </details>
      </section>

      <!-- C. 8-Card Statistical Evidence Grid -->
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Statistical Evidence</h3>
            <p class="card-subtitle">Observed metrics computed from this topic's activity windows and historical baseline.</p>
          </div>
        </div>
        ${renderEvidenceCards(detail, ev)}
      </section>

      <!-- D. Annotated Threshold & Change-Point Chart + Window Log -->
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Activity Timeline, Thresholds &amp; Change-Points</h3>
            <p class="card-subtitle" id="ta-range-summary"></p>
          </div>
        </div>

        <div class="chart-controls-row">
          <div class="segmented" role="group" aria-label="Chart time range">
            ${[
              { code: "all", label: "All" },
              { code: "30d", label: "30d" },
              { code: "7d", label: "7d" },
            ]
              .map(
                (r) => `
                  <button
                    type="button"
                    class="seg-btn ${techState.trendRangePreset === r.code ? "active" : ""}"
                    data-ta-range="${escapeHtml(r.code)}"
                    aria-pressed="${techState.trendRangePreset === r.code ? "true" : "false"}"
                  >${escapeHtml(r.label)}</button>
                `
              )
              .join("")}
          </div>

          <div class="chart-toggles">
            <label class="chart-toggle-label">
              <input id="ta-toggle-rolling" type="checkbox" ${techState.trendShowRollingAvg ? "checked" : ""} />
              <span>Rolling Avg</span>
            </label>
            <label class="chart-toggle-label">
              <input id="ta-toggle-baseline" type="checkbox" ${techState.trendShowBaseline ? "checked" : ""} />
              <span>Historical Baseline</span>
            </label>
            <label class="chart-toggle-label">
              <input id="ta-toggle-annotations" type="checkbox" ${techState.trendShowAnnotations ? "checked" : ""} />
              <span>Event Annotations</span>
            </label>
          </div>
        </div>

        <div id="ta-explanation-chart" class="svg-chart-wrap"></div>
        <div class="chart-legend">
          <span class="legend-item"><span class="legend-swatch" style="background:var(--accent);opacity:0.35;height:10px;"></span>Window Post Count</span>
          <span class="legend-item"><span class="legend-swatch" style="background:var(--accent);"></span>Short Rolling Average</span>
          <span class="legend-item"><span class="legend-swatch" style="background:var(--text-muted);border-top:2px dashed var(--text-muted);height:0;"></span>Historical Baseline</span>
        </div>

        <div id="ta-annotations-wrap"></div>

        <details class="window-log-details">
          <summary id="ta-log-count" class="window-log-summary">Window-by-Window Statistical Log</summary>
          <div id="ta-window-log-table"></div>
        </details>
      </section>

      <!-- E. All-Topics Comparison Table -->
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Cross-Topic Temporal Metrics</h3>
            <p class="card-subtitle">Click any row to load its technical statistical evidence above.</p>
          </div>
        </div>
        <div id="ta-cross-topic-table" class="table-wrap"></div>
      </section>
    `;

    renderTechChartAndLogSection(container, detail);
    renderCrossTopicTable(container, topics);

    const sel = container.querySelector("#ta-topic-select");
    if (sel) {
      sel.addEventListener("change", () => {
        techState.trendSelectedTopicId = sel.value;
        techState.trendSelectedAnnotationIdx = null;
        renderTrendAnalysis(container);
      });
    }

    container.querySelectorAll("[data-ta-range]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const nextRange = btn.getAttribute("data-ta-range") || "all";
        if (nextRange === techState.trendRangePreset) return;
        techState.trendRangePreset = nextRange;
        techState.trendSelectedAnnotationIdx = null;
        const fSeq = ++techState.trendFetchSeq;
        try {
          const nextDetail = await fetchTechTrendDetail(techState.trendSelectedTopicId);
          if (fSeq !== techState.trendFetchSeq) return;
          renderTechChartAndLogSection(container, nextDetail);
        } catch (err) {
          if (fSeq !== techState.trendFetchSeq) return;
          renderInlineTrendError(container.querySelector("#ta-explanation-chart"), err, () =>
            renderTrendAnalysis(container)
          );
        }
      });
    });

    const rollCb = container.querySelector("#ta-toggle-rolling");
    if (rollCb) {
      rollCb.addEventListener("change", () => {
        techState.trendShowRollingAvg = rollCb.checked;
        if (techState.trendLastDetail) renderTechChartAndLogSection(container, techState.trendLastDetail);
      });
    }

    const baseCb = container.querySelector("#ta-toggle-baseline");
    if (baseCb) {
      baseCb.addEventListener("change", () => {
        techState.trendShowBaseline = baseCb.checked;
        if (techState.trendLastDetail) renderTechChartAndLogSection(container, techState.trendLastDetail);
      });
    }

    const annCb = container.querySelector("#ta-toggle-annotations");
    if (annCb) {
      annCb.addEventListener("change", () => {
        techState.trendShowAnnotations = annCb.checked;
        if (techState.trendLastDetail) renderTechChartAndLogSection(container, techState.trendLastDetail);
      });
    }
  }

  // ============================================================
  // 6. Configuration (Read-Only Parameter Reference)
  // ============================================================
  async function renderConfiguration(container) {
    const cfgData = await ApiClient.getTechnicalConfig();
    const sections = cfgData.sections || {};
    const q = techState.configQuery.toLowerCase();

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">System Configuration</h2>
          <p class="section-desc">Actual runtime parameters across all pipeline modules. Secrets are masked and parameters are read-only.</p>
        </div>
        <div class="search-box" style="max-width:280px;">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          <input id="cfg-search" type="search" value="${escapeHtml(techState.configQuery)}" placeholder="Filter parameter name..." />
        </div>
      </div>

      <div class="notice-banner warn">
        <span>${escapeHtml(cfgData.note || "Read-only configuration view.")}</span>
      </div>

      <div class="two-col-grid">
        ${Object.entries(sections)
          .map(([, sec]) => {
            const params = (sec.parameters || []).filter(
              (p) =>
                !q ||
                p.key.toLowerCase().includes(q) ||
                p.description.toLowerCase().includes(q) ||
                sec.title.toLowerCase().includes(q)
            );
            if (!params.length) return "";
            return `
              <section class="card">
                <div class="card-header">
                  <h3 class="card-title">${escapeHtml(sec.title)}</h3>
                  <span class="status-badge status-dormant">Read-only</span>
                </div>
                <div style="display:flex;flex-direction:column;gap:8px;">
                  ${params
                    .map(
                      (p) => `
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:7px 0;border-bottom:1px solid var(--surface-subtle);">
                          <div>
                            <div class="mono" style="font-size:12.5px;font-weight:600;">${escapeHtml(p.key)}</div>
                            <div style="font-size:12px;color:var(--text-muted);">${escapeHtml(p.description)}</div>
                          </div>
                          <code class="mono" style="font-size:12px;font-weight:600;background:var(--surface-subtle);padding:2px 8px;border-radius:5px;max-width:200px;word-break:break-all;">${escapeHtml(
                            p.value === null || p.value === undefined ? "null" : String(p.value)
                          )}</code>
                        </div>
                      `
                    )
                    .join("")}
                </div>
              </section>
            `;
          })
          .join("")}
      </div>
    `;

    const inp = container.querySelector("#cfg-search");
    if (inp) {
      inp.addEventListener("input", () => {
        techState.configQuery = inp.value.trim();
        renderConfiguration(container);
      });
    }
  }

  global.PSTechnical = {
    renderPipeline,
    renderClustering,
    renderTopicIdentification,
    renderEvolution,
    renderTrendAnalysis,
    renderConfiguration,
  };
})(window);
