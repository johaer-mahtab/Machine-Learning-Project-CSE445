/* Dynamic Social Media Topic Clustering & Emerging Trend Detection Dashboard
 * Self-contained vanilla JS + responsive SVG visualizations (zero Node build step).
 */

(function () {
  "use strict";

  const state = {
    activeTab: "discovery",
    viewMode: "cards",
    filters: {
      q: "",
      status: "",
      platform: "",
      start_date: "",
      end_date: "",
      sort_by: "post_count",
      relationship_type: "",
    },
    topicsResponse: null,
    trendsResponse: null,
    evolutionResponse: null,
    overviewResponse: null,
    selectedTrendTopicId: null,
  };

  // --- DOM Helpers ---
  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDateShort(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
    return d.toISOString().slice(0, 10);
  }

  function formatDateTime(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toISOString().replace("T", " ").slice(0, 16) + " UTC";
  }

  function formatPct(rate) {
    const num = Number(rate || 0) * 100;
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(1)}%`;
  }

  function formatNum(val, digits = 2) {
    return Number(val || 0).toFixed(digits);
  }

  function renderLifecycleBadge(badgeCode, label) {
    const code = badgeCode || "stable";
    let icon = "";
    if (code === "newly_discovered_emerging") icon = "&#9733; ";
    else if (code === "reactivated_trending") icon = "&#8635; ";
    else if (code === "trending") icon = "&#9650; ";
    else if (code === "declining") icon = "&#9660; ";
    return `<span class="badge badge-${escapeHtml(code)}">${icon}${escapeHtml(label || code)}</span>`;
  }

  function buildQueryParams(extra = {}) {
    const params = new URLSearchParams();
    const merged = { ...state.filters, ...extra };
    if (merged.q) params.set("q", merged.q);
    if (merged.status) params.set("status", merged.status);
    if (merged.platform) params.set("platform", merged.platform);
    if (merged.start_date) params.set("start_date", merged.start_date);
    if (merged.end_date) params.set("end_date", merged.end_date);
    if (merged.sort_by) params.set("sort_by", merged.sort_by);
    if (merged.relationship_type) params.set("relationship_type", merged.relationship_type);
    const qs = params.toString();
    return qs ? `?${qs}` : "";
  }

  async function fetchJson(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} for ${url}`);
    }
    return resp.json();
  }

  // --- Tooltip Helpers ---
  const tooltipEl = $("chart-tooltip");
  function showTooltip(event, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.classList.remove("hidden");
    const pad = 14;
    const left = Math.min(window.innerWidth - 290, event.clientX + pad);
    const top = Math.max(12, event.clientY - 24);
    tooltipEl.style.left = `${left}px`;
    tooltipEl.style.top = `${top}px`;
  }
  function hideTooltip() {
    tooltipEl.classList.add("hidden");
  }

  // --- Data Loading ---
  async function loadAllData() {
    const healthPill = $("health-pill");
    try {
      const [health, overview, topics, trends, evolution] = await Promise.all([
        fetchJson("/api/health"),
        fetchJson("/api/metrics/overview"),
        fetchJson("/api/topics" + buildQueryParams({ relationship_type: "" })),
        fetchJson("/api/trends" + buildQueryParams({ status: "", sort_by: "", relationship_type: "" })),
        fetchJson(
          "/api/evolution" +
            buildQueryParams({
              q: "",
              status: "",
              platform: "",
              sort_by: "",
            })
        ),
      ]);

      state.overviewResponse = overview;
      state.topicsResponse = topics;
      state.trendsResponse = trends;
      state.evolutionResponse = evolution;

      // Update health badge
      const srcLabel = health.database_connected
        ? "PostgreSQL + pgvector"
        : health.source === "json_snapshot"
          ? "Pipeline JSON Snapshot"
          : health.source;
      healthPill.textContent = `Healthy · ${srcLabel}`;
      healthPill.className = "health-pill health-ok";

      populatePlatformOptions(topics.available_platforms || []);
      renderOverviewKPIs(overview);
      renderTopicDiscovery(topics);
      renderTrendsDashboard(trends);
      renderEvolutionTab(evolution);
      renderMetricsTab(overview);
    } catch (err) {
      console.error("Dashboard load error:", err);
      healthPill.textContent = "API Error";
      healthPill.className = "health-pill health-warn";
    }
  }

  function populatePlatformOptions(platforms) {
    const select = $("filter-platform");
    const current = state.filters.platform;
    const existing = new Set(Array.from(select.options).map((o) => o.value));
    platforms.forEach((p) => {
      if (!existing.has(p)) {
        const opt = document.createElement("option");
        opt.value = p;
        opt.textContent = p.charAt(0).toUpperCase() + p.slice(1);
        select.appendChild(opt);
      }
    });
    select.value = current;
  }

  // --- KPI Strip ---
  function renderOverviewKPIs(overview) {
    const s = (overview && overview.summary) || {};
    $("kpi-topics").textContent = s.total_topics != null ? s.total_topics : "--";
    $("kpi-posts").textContent = s.total_posts != null ? s.total_posts : "--";
    $("kpi-newly-discovered").textContent =
      s.newly_discovered_count != null ? s.newly_discovered_count : "0";
    $("kpi-reactivated").textContent =
      s.reactivated_count != null ? s.reactivated_count : "0";
    $("kpi-evolution").textContent =
      s.total_evolution_events != null ? s.total_evolution_events : "0";
    $("kpi-changepoints").textContent = `Change-points detected: ${s.change_point_topics || 0}`;

    const dr = s.date_range || {};
    $("kpi-date-range").textContent =
      dr.min_timestamp && dr.max_timestamp
        ? `${formatDateShort(dr.min_timestamp)} to ${formatDateShort(dr.max_timestamp)}`
        : "No timestamps yet";

    const plats = Object.entries(s.platform_distribution || {});
    $("kpi-platforms").textContent = plats.length
      ? plats.map(([k, v]) => `${k}: ${v}`).join(" · ")
      : "No platforms";
  }

  // --- TAB 1: Topic Discovery ---
  function renderTopicDiscovery(data) {
    const topics = (data && data.topics) || [];
    const emptyEl = $("discovery-empty");
    const gridEl = $("topics-card-grid");
    const tableWrapEl = $("topics-table-wrap");
    const tableBody = $("topics-table-body");

    if (!topics.length) {
      emptyEl.classList.remove("hidden");
      gridEl.innerHTML = "";
      tableBody.innerHTML = "";
      tableWrapEl.classList.add("hidden");
      return;
    }
    emptyEl.classList.add("hidden");

    if (state.viewMode === "cards") {
      gridEl.classList.remove("hidden");
      tableWrapEl.classList.add("hidden");
      gridEl.innerHTML = topics.map(renderTopicCard).join("");
    } else {
      gridEl.classList.add("hidden");
      tableWrapEl.classList.remove("hidden");
      tableBody.innerHTML = topics.map(renderTopicTableRow).join("");
    }

    document.querySelectorAll("[data-open-topic]").forEach((btn) => {
      btn.addEventListener("click", () => openTopicDrawer(btn.getAttribute("data-open-topic")));
    });
  }

  function renderTopicCard(topic) {
    const ts = topic.trend_summary || {};
    const growthClass = ts.growth_rate > 0 ? "positive" : ts.growth_rate < 0 ? "negative" : "";
    const keywordsHtml = (topic.keywords || [])
      .slice(0, 8)
      .map((kw) => `<span class="keyword-chip">${escapeHtml(kw)}</span>`)
      .join("");
    const platformsHtml = Object.entries(topic.platform_distribution || {})
      .map(([p, c]) => `<span class="platform-pill">${escapeHtml(p)} (${c})</span>`)
      .join(" ");

    const repPosts = (topic.representative_posts || []).slice(0, 2);
    const repPostsHtml = repPosts.length
      ? repPosts
          .map((p) => {
            const snippet = (p.raw_text || p.clean_text || "").slice(0, 145);
            const ellipsis = (p.raw_text || "").length > 145 ? "..." : "";
            return `
              <div class="rep-post-snippet">
                <div class="rep-post-meta">
                  <span><strong>${escapeHtml(p.platform || "reddit")}</strong></span>
                  <span>${escapeHtml(formatDateTime(p.timestamp))}</span>
                </div>
                <div>${escapeHtml(snippet + ellipsis)}</div>
              </div>
            `;
          })
          .join("")
      : `<div class="rep-post-snippet">No representative posts linked yet.</div>`;

    return `
      <article class="topic-card card-${escapeHtml(topic.lifecycle_badge)}">
        <div class="topic-card-header">
          <div>
            <h3 class="topic-card-title">${escapeHtml(topic.topic_name)}</h3>
            <div class="topic-card-subject">${escapeHtml(topic.main_subject || topic.topic_id)}</div>
          </div>
          ${renderLifecycleBadge(topic.lifecycle_badge, topic.lifecycle_label)}
        </div>
        <p class="topic-card-desc">${escapeHtml(topic.description || "No description generated.")}</p>
        <div class="chip-row">${keywordsHtml}</div>
        <div class="topic-stats-row">
          <div class="stat-cell"><span>Posts</span><span>${topic.post_count}</span></div>
          <div class="stat-cell"><span>Growth</span><span class="${growthClass}">${formatPct(ts.growth_rate)}</span></div>
          <div class="stat-cell"><span>Z-Score</span><span>${formatNum(ts.z_score)}</span></div>
          <div class="stat-cell"><span>Roll Avg</span><span>${formatNum(ts.rolling_average, 1)}</span></div>
        </div>
        <div class="rep-posts-box">
          <span class="rep-posts-label">Representative Posts</span>
          ${repPostsHtml}
        </div>
        <div class="topic-card-footer">
          <div>
            <div>${formatDateShort(topic.first_seen)} &rarr; ${formatDateShort(topic.last_seen)}</div>
            <div style="margin-top:4px">${platformsHtml}</div>
          </div>
          <button class="btn btn-link" type="button" data-open-topic="${escapeHtml(topic.topic_id)}">
            Inspect &rarr;
          </button>
        </div>
      </article>
    `;
  }

  function renderTopicTableRow(topic) {
    const ts = topic.trend_summary || {};
    const growthClass = ts.growth_rate > 0 ? "positive" : ts.growth_rate < 0 ? "negative" : "";
    const kwHtml = (topic.keywords || [])
      .slice(0, 5)
      .map((k) => `<span class="keyword-chip">${escapeHtml(k)}</span>`)
      .join(" ");
    const plats = Object.entries(topic.platform_distribution || {})
      .map(([p, c]) => `<span class="platform-pill">${escapeHtml(p)}:${c}</span>`)
      .join(" ");
    return `
      <tr>
        <td>
          <strong>${escapeHtml(topic.topic_name)}</strong>
          <div class="topic-card-subject">${escapeHtml(topic.main_subject || topic.topic_id)}</div>
        </td>
        <td>${renderLifecycleBadge(topic.lifecycle_badge, topic.lifecycle_label)}</td>
        <td><div class="chip-row">${kwHtml}</div></td>
        <td><strong>${topic.post_count}</strong></td>
        <td>
          <span class="${growthClass}">${formatPct(ts.growth_rate)}</span>
          <div class="topic-card-subject">z=${formatNum(ts.z_score)}</div>
        </td>
        <td>${formatDateShort(topic.first_seen)} &rarr; ${formatDateShort(topic.last_seen)}</td>
        <td>${plats}</td>
        <td>
          <button class="btn btn-link" type="button" data-open-topic="${escapeHtml(topic.topic_id)}">
            Detail
          </button>
        </td>
      </tr>
    `;
  }

  // --- TAB 2: Emerging Trend Dashboard ---
  function renderTrendsDashboard(data) {
    if (!data) return;
    const groups = data.groups || {};
    const counts = data.counts || {};
    const newly = data.newly_discovered_emerging || [];
    const reactivated = data.reactivated_trending || [];

    // Mandatory Distinction Banner
    $("distinction-new-count").textContent = `${newly.length} topic${newly.length === 1 ? "" : "s"}`;
    $("distinction-reactivated-count").textContent = `${reactivated.length} topic${reactivated.length === 1 ? "" : "s"}`;

    $("distinction-new-chips").innerHTML = newly.length
      ? newly
          .map(
            (t) =>
              `<button class="distinction-topic-btn" type="button" data-open-topic="${escapeHtml(t.topic_id)}">&#9733; ${escapeHtml(t.topic_name)} (${formatPct(t.growth_rate)})</button>`
          )
          .join("")
      : `<span class="panel-subtitle">No newly discovered emerging topics in current filter.</span>`;

    $("distinction-reactivated-chips").innerHTML = reactivated.length
      ? reactivated
          .map(
            (t) =>
              `<button class="distinction-topic-btn" type="button" data-open-topic="${escapeHtml(t.topic_id)}">&#8635; ${escapeHtml(t.topic_name)} (${formatPct(t.growth_rate)})</button>`
          )
          .join("")
      : `<span class="panel-subtitle">No reactivated topics in current filter.</span>`;

    // Gather all trend items for time-series selector
    const allItems = [
      ...(groups.emerging || []),
      ...(groups.trending || []),
      ...(groups.declining || []),
      ...(groups.stable || []),
      ...(groups.dormant || []),
    ];

    const selectEl = $("trend-topic-select");
    selectEl.innerHTML = allItems.length
      ? allItems
          .map(
            (t) =>
              `<option value="${escapeHtml(t.topic_id)}">${escapeHtml(t.topic_name)} [${escapeHtml(t.lifecycle_label)}]</option>`
          )
          .join("")
      : `<option value="">No topics available</option>`;

    if (allItems.length) {
      const stillExists = allItems.some((t) => t.topic_id === state.selectedTrendTopicId);
      if (!stillExists) {
        state.selectedTrendTopicId = allItems[0].topic_id;
      }
      selectEl.value = state.selectedTrendTopicId;
      const chosen = allItems.find((t) => t.topic_id === state.selectedTrendTopicId) || allItems[0];
      renderTrendChartPanel(chosen);
    } else {
      $("trend-indicator-strip").innerHTML = "";
      $("trend-chart-container").innerHTML =
        `<div class="empty-state">No temporal activity windows match the active filters.</div>`;
    }

    // 5 dedicated status groups
    ["emerging", "trending", "declining", "stable", "dormant"].forEach((statusKey) => {
      const list = groups[statusKey] || [];
      $(`count-${statusKey}`).textContent = String(counts[statusKey] || list.length);
      const container = $(`group-${statusKey}`);
      if (!list.length) {
        container.innerHTML = `<div class="panel-subtitle">No ${statusKey} topics in this selection.</div>`;
        return;
      }
      container.innerHTML = list
        .map((item) => {
          const gClass = item.growth_rate > 0 ? "positive" : item.growth_rate < 0 ? "negative" : "";
          const cpBadge = item.change_point_detected
            ? `<span class="badge badge-declining">Change-Point</span>`
            : "";
          return `
            <div class="trend-item" data-trend-select="${escapeHtml(item.topic_id)}" data-open-topic="${escapeHtml(item.topic_id)}">
              <div class="trend-item-top">
                <span class="trend-item-title">${escapeHtml(item.topic_name)}</span>
                <div style="display:flex;gap:4px;flex-wrap:wrap;">
                  ${renderLifecycleBadge(item.lifecycle_badge, item.lifecycle_label)}
                  ${cpBadge}
                </div>
              </div>
              <div class="trend-item-metrics">
                <span>Posts: <strong>${item.post_count}</strong></span>
                <span class="${gClass}">Growth: <strong>${formatPct(item.growth_rate)}</strong></span>
                <span>Z: <strong>${formatNum(item.z_score)}</strong></span>
                <span>RollAvg: <strong>${formatNum(item.rolling_average, 1)}</strong></span>
              </div>
              <div class="trend-item-reason">${escapeHtml(item.reason || "")}</div>
            </div>
          `;
        })
        .join("");
    });

    // Bind clicks
    document.querySelectorAll("#tab-trends [data-open-topic]").forEach((el) => {
      el.addEventListener("click", () => {
        const tid = el.getAttribute("data-open-topic");
        state.selectedTrendTopicId = tid;
        if ($("trend-topic-select")) $("trend-topic-select").value = tid;
        const found = allItems.find((x) => x.topic_id === tid);
        if (found) renderTrendChartPanel(found);
        openTopicDrawer(tid);
      });
    });
  }

  function renderTrendChartPanel(item) {
    const gClass = item.growth_rate > 0 ? "positive" : item.growth_rate < 0 ? "negative" : "";
    $("trend-chart-subtitle").innerHTML =
      `${escapeHtml(item.topic_name)} &mdash; ${renderLifecycleBadge(item.lifecycle_badge, item.lifecycle_label)} &mdash; ${escapeHtml(item.reason || "")}`;

    $("trend-indicator-strip").innerHTML = `
      <div class="indicator-box"><div class="ind-label">Window Volume</div><div class="ind-val">${item.post_count_window} (total ${item.post_count})</div></div>
      <div class="indicator-box"><div class="ind-label">Rolling / Baseline Avg</div><div class="ind-val">${formatNum(item.rolling_average, 2)} / ${formatNum(item.baseline_average, 2)}</div></div>
      <div class="indicator-box"><div class="ind-label">Growth Rate</div><div class="ind-val ${gClass}">${formatPct(item.growth_rate)}</div></div>
      <div class="indicator-box"><div class="ind-label">Z-Score</div><div class="ind-val">${formatNum(item.z_score, 2)}</div></div>
      <div class="indicator-box"><div class="ind-label">CUSUM Change-Point</div><div class="ind-val">${item.change_point_detected ? "DETECTED" : "Normal"} (${formatNum(item.change_point_score, 2)})</div></div>
      <div class="indicator-box"><div class="ind-label">Active Windows</div><div class="ind-val">${item.consecutive_active_windows}</div></div>
    `;

    renderTimeSeriesSVG($("trend-chart-container"), item.activity_series || [], 860, 260);
  }

  // --- Custom Responsive SVG Time-Series Chart ---
  function renderTimeSeriesSVG(container, series, width = 820, height = 250) {
    if (!series || !series.length) {
      container.innerHTML = `<div class="empty-state">No time-window series recorded for this topic in the selected date range.</div>`;
      return;
    }
    const pad = { top: 20, right: 24, bottom: 44, left: 46 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxY = Math.max(
      1,
      ...series.map((d) => Math.max(d.post_count || 0, d.rolling_average || 0, d.long_rolling_average || 0))
    );
    const niceMax = Math.ceil(maxY * 1.18);

    const n = series.length;
    const stepX = n > 1 ? plotW / n : plotW;
    const barW = Math.max(6, Math.min(34, stepX * 0.58));
    const xCenter = (i) => pad.left + stepX * i + stepX / 2;
    const yPos = (val) => pad.top + plotH - (Math.max(0, val) / niceMax) * plotH;

    // Horizontal grid lines
    const gridTicks = 4;
    let gridSvg = "";
    for (let t = 0; t <= gridTicks; t++) {
      const val = (niceMax / gridTicks) * t;
      const y = yPos(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-width="1" />
        <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(val < 5 ? 1 : 0)}</text>
      `;
    }

    // Bars
    let barsSvg = "";
    series.forEach((d, i) => {
      const cx = xCenter(i);
      const y = yPos(d.post_count || 0);
      const h = pad.top + plotH - y;
      barsSvg += `
        <rect
          x="${cx - barW / 2}"
          y="${y}"
          width="${barW}"
          height="${Math.max(1, h)}"
          rx="3"
          fill="rgba(59, 130, 246, 0.34)"
          stroke="#3b82f6"
          stroke-width="1"
          class="ts-hover-target"
          data-idx="${i}"
        />
      `;
    });

    // Lines: rolling_average and long_rolling_average
    const shortPts = series.map((d, i) => `${xCenter(i)},${yPos(d.rolling_average || 0)}`).join(" ");
    const longPts = series.map((d, i) => `${xCenter(i)},${yPos(d.long_rolling_average || 0)}`).join(" ");

    // Change-point diamond markers
    let cpSvg = "";
    series.forEach((d, i) => {
      if (d.change_point_detected) {
        const cx = xCenter(i);
        const cy = yPos(Math.max(d.post_count || 0, d.rolling_average || 0)) - 7;
        cpSvg += `
          <polygon
            points="${cx},${cy - 6} ${cx + 6},${cy} ${cx},${cy + 6} ${cx - 6},${cy}"
            fill="#ef4444"
            stroke="#ffffff"
            stroke-width="1.5"
            class="ts-hover-target"
            data-idx="${i}"
          />
        `;
      }
    });

    // X-axis labels (max ~8 ticks)
    const labelStride = Math.max(1, Math.ceil(n / 8));
    let xLabelsSvg = "";
    series.forEach((d, i) => {
      if (i % labelStride === 0 || i === n - 1) {
        const cx = xCenter(i);
        const label = formatDateShort(d.time_window).slice(5);
        xLabelsSvg += `
          <text x="${cx}" y="${height - 16}" text-anchor="middle" font-size="11" fill="#64748b">${escapeHtml(label)}</text>
        `;
      }
    });

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Topic activity time series">
        ${gridSvg}
        ${barsSvg}
        <polyline fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="5,4" points="${longPts}" />
        <polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="${shortPts}" />
        ${cpSvg}
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="#94a3b8" stroke-width="1.2" />
        ${xLabelsSvg}
      </svg>
    `;

    container.querySelectorAll(".ts-hover-target").forEach((el) => {
      el.addEventListener("mousemove", (ev) => {
        const d = series[Number(el.getAttribute("data-idx"))];
        if (!d) return;
        showTooltip(
          ev,
          `
            <strong>${escapeHtml(formatDateTime(d.time_window))}</strong><br/>
            Posts: <strong>${d.post_count}</strong> (cum: ${d.cumulative_post_count})<br/>
            Rolling Avg: ${formatNum(d.rolling_average, 2)} | Baseline: ${formatNum(d.long_rolling_average, 2)}<br/>
            Growth: ${formatPct(d.growth_rate)} | Z-Score: ${formatNum(d.z_score, 2)}<br/>
            Change-Point: ${d.change_point_detected ? "<strong>YES</strong>" : "No"} (CUSUM=${formatNum(d.change_point_score, 2)})
          `
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // --- TAB 3: Topic Evolution Graph ---
  function renderEvolutionTab(data) {
    if (!data) return;
    const summary = data.summary || {};
    $("evo-summary-strip").innerHTML = `
      <div class="indicator-box"><div class="ind-label">Topic Nodes</div><div class="ind-val">${summary.total_nodes || 0}</div></div>
      <div class="indicator-box"><div class="ind-label">Total Lineage Edges</div><div class="ind-val">${summary.total_edges || 0}</div></div>
      <div class="indicator-box"><div class="ind-label">Continuations</div><div class="ind-val">${summary.continuations || 0}</div></div>
      <div class="indicator-box"><div class="ind-label">Splits</div><div class="ind-val">${summary.splits || 0}</div></div>
      <div class="indicator-box"><div class="ind-label">Merges</div><div class="ind-val">${summary.merges || 0}</div></div>
    `;

    renderEvolutionSVG($("evolution-graph-container"), data.nodes || [], data.edges || []);

    const tbody = $("evolution-table-body");
    const edges = data.edges || [];
    if (!edges.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:#64748b;padding:24px;">No evolution events recorded for this filter.</td></tr>`;
      return;
    }
    tbody.innerHTML = edges
      .map(
        (e) => `
        <tr>
          <td>${escapeHtml(formatDateTime(e.timestamp))}</td>
          <td><button class="btn btn-link" type="button" data-open-topic="${escapeHtml(e.previous_topic_id)}">${escapeHtml(e.previous_topic_name)}</button></td>
          <td><span class="badge badge-${e.relationship_type === "split" ? "reactivated_trending" : e.relationship_type === "merge" ? "trending" : "newly_discovered_emerging"}">${escapeHtml(e.relationship_type.toUpperCase())}</span></td>
          <td><button class="btn btn-link" type="button" data-open-topic="${escapeHtml(e.current_topic_id)}">${escapeHtml(e.current_topic_name)}</button></td>
          <td><strong>${formatNum(e.similarity_score, 3)}</strong></td>
          <td>
            cos=${e.cosine_similarity != null ? formatNum(e.cosine_similarity, 2) : "--"} ·
            kw=${e.keyword_overlap != null ? formatNum(e.keyword_overlap, 2) : "--"} ·
            comp=${e.composition_overlap != null ? formatNum(e.composition_overlap, 2) : "--"}
          </td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll("[data-open-topic]").forEach((btn) => {
      btn.addEventListener("click", () => openTopicDrawer(btn.getAttribute("data-open-topic")));
    });
  }

  function renderEvolutionSVG(container, nodes, edges) {
    if (!nodes.length) {
      container.innerHTML = `<div class="empty-state">No topic nodes available for evolution visualization.</div>`;
      return;
    }

    // Sort nodes chronologically by first_seen and assign layered columns
    const sorted = [...nodes].sort((a, b) =>
      String(a.first_seen || "").localeCompare(String(b.first_seen || ""))
    );
    const width = Math.max(820, sorted.length * 145);
    const height = Math.max(300, Math.min(540, 120 + Math.ceil(sorted.length / 2) * 78));

    const badgeFill = {
      newly_discovered_emerging: "#10b981",
      reactivated_trending: "#f97316",
      trending: "#6366f1",
      stable: "#64748b",
      declining: "#f43f5e",
      dormant: "#9ca3af",
    };

    const positions = new Map();
    const padX = 95;
    const padY = 64;
    const usableW = width - padX * 2;
    const rows = Math.min(4, Math.max(2, Math.ceil(sorted.length / 3)));

    sorted.forEach((node, idx) => {
      const fracX = sorted.length > 1 ? idx / (sorted.length - 1) : 0.5;
      const x = padX + fracX * usableW;
      const rowIdx = idx % rows;
      const y = padY + (rows > 1 ? (rowIdx / (rows - 1)) * (height - padY * 2) : (height - padY * 2) / 2);
      positions.set(node.topic_id, { x, y, node });
    });

    const edgeStyle = {
      continuation: { stroke: "#2563eb", dash: "" },
      split: { stroke: "#f59e0b", dash: "6,4" },
      merge: { stroke: "#8b5cf6", dash: "2,4" },
    };

    let edgesSvg = "";
    edges.forEach((edge, idx) => {
      const p1 = positions.get(edge.previous_topic_id);
      const p2 = positions.get(edge.current_topic_id);
      if (!p1 || !p2) return;
      const st = edgeStyle[edge.relationship_type] || edgeStyle.continuation;
      if (edge.previous_topic_id === edge.current_topic_id) {
        // Self-loop continuation arc above node
        edgesSvg += `
          <path
            d="M ${p1.x - 16} ${p1.y - 20} C ${p1.x - 28} ${p1.y - 58}, ${p1.x + 28} ${p1.y - 58}, ${p1.x + 16} ${p1.y - 20}"
            fill="none"
            stroke="${st.stroke}"
            stroke-width="2"
            stroke-dasharray="${st.dash}"
            marker-end="url(#arrow-${edge.relationship_type})"
            class="evo-edge-hover"
            data-edge-idx="${idx}"
          />
        `;
      } else {
        const midX = (p1.x + p2.x) / 2;
        const curveY = (p1.y + p2.y) / 2 - 22;
        edgesSvg += `
          <path
            d="M ${p1.x} ${p1.y} Q ${midX} ${curveY} ${p2.x} ${p2.y}"
            fill="none"
            stroke="${st.stroke}"
            stroke-width="2.4"
            stroke-dasharray="${st.dash}"
            marker-end="url(#arrow-${edge.relationship_type})"
            class="evo-edge-hover"
            data-edge-idx="${idx}"
          />
        `;
      }
    });

    let nodesSvg = "";
    sorted.forEach((node) => {
      const pos = positions.get(node.topic_id);
      const color = badgeFill[node.lifecycle_badge] || "#64748b";
      const radius = Math.max(16, Math.min(28, 13 + Math.sqrt(node.post_count || 1) * 1.4));
      const shortName =
        node.topic_name.length > 22 ? node.topic_name.slice(0, 20) + "..." : node.topic_name;
      nodesSvg += `
        <g class="evo-node" data-open-topic="${escapeHtml(node.topic_id)}" style="cursor:pointer;">
          <circle cx="${pos.x}" cy="${pos.y}" r="${radius}" fill="${color}" stroke="#ffffff" stroke-width="2.5" />
          <text x="${pos.x}" y="${pos.y + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">${node.post_count}</text>
          <text x="${pos.x}" y="${pos.y + radius + 15}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">${escapeHtml(shortName)}</text>
          <text x="${pos.x}" y="${pos.y + radius + 28}" text-anchor="middle" font-size="10" fill="#64748b">${escapeHtml(node.lifecycle_label)}</text>
        </g>
      `;
    });

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Topic Evolution Lineage Graph">
        <defs>
          <marker id="arrow-continuation" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#2563eb" />
          </marker>
          <marker id="arrow-split" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#f59e0b" />
          </marker>
          <marker id="arrow-merge" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#8b5cf6" />
          </marker>
        </defs>
        ${edgesSvg}
        ${nodesSvg}
      </svg>
    `;

    container.querySelectorAll(".evo-node").forEach((el) => {
      el.addEventListener("click", () => openTopicDrawer(el.getAttribute("data-open-topic")));
    });
    container.querySelectorAll(".evo-edge-hover").forEach((el) => {
      el.addEventListener("mousemove", (ev) => {
        const edge = edges[Number(el.getAttribute("data-edge-idx"))];
        if (!edge) return;
        showTooltip(
          ev,
          `
            <strong>${escapeHtml(edge.relationship_type.toUpperCase())}</strong><br/>
            ${escapeHtml(edge.previous_topic_name)} &rarr; ${escapeHtml(edge.current_topic_name)}<br/>
            Similarity: <strong>${formatNum(edge.similarity_score, 3)}</strong><br/>
            Time: ${escapeHtml(formatDateTime(edge.timestamp))}
          `
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // --- TAB 4: Metrics & Evaluation ---
  function renderMetricsTab(overview) {
    if (!overview) return;
    const s = overview.summary || {};

    renderBarBreakdown($("status-breakdown-bars"), s.status_counts || {}, {
      emerging: "#10b981",
      trending: "#6366f1",
      stable: "#64748b",
      declining: "#f43f5e",
      dormant: "#9ca3af",
    });

    renderBarBreakdown($("platform-breakdown-bars"), s.platform_distribution || {}, {
      reddit: "#f97316",
      youtube: "#ef4444",
      x: "#0f172a",
    });

    const evalBadge = $("eval-status-badge");
    const evalEl = $("evaluation-content");
    if (!overview.evaluation_available || !overview.evaluation) {
      evalBadge.textContent = "Not Generated Yet";
      evalBadge.className = "badge badge-dormant";
      evalEl.innerHTML = `<p class="panel-subtitle">Run <code>python main.py evaluate</code> to generate <code>artifacts/evaluation_report.json</code>.</p>`;
      return;
    }

    evalBadge.textContent = "Evaluation Report Loaded";
    evalBadge.className = "badge badge-newly_discovered_emerging";

    const ev = overview.evaluation;
    const topScalarCards = [];
    const collectScalars = (obj, prefix = "") => {
      Object.entries(obj || {}).forEach(([k, v]) => {
        if (typeof v === "number" || typeof v === "boolean") {
          topScalarCards.push({ label: prefix ? `${prefix}.${k}` : k, value: typeof v === "number" ? formatNum(v, 4) : String(v) });
        } else if (v && typeof v === "object" && !Array.isArray(v) && prefix.split(".").length < 2) {
          collectScalars(v, prefix ? `${prefix}.${k}` : k);
        }
      });
    };
    collectScalars(ev);

    const cardsHtml = topScalarCards
      .slice(0, 12)
      .map(
        (c) => `
        <div class="indicator-box">
          <div class="ind-label">${escapeHtml(c.label)}</div>
          <div class="ind-val">${escapeHtml(c.value)}</div>
        </div>
      `
      )
      .join("");

    evalEl.innerHTML = `
      <div class="eval-kv-grid">${cardsHtml}</div>
      <details>
        <summary style="cursor:pointer;font-size:13px;font-weight:600;margin-bottom:8px;">View Full JSON Evaluation Report</summary>
        <pre class="eval-json-pre">${escapeHtml(JSON.stringify(ev, null, 2))}</pre>
      </details>
    `;
  }

  function renderBarBreakdown(container, countsObj, colorMap) {
    const entries = Object.entries(countsObj || {});
    const maxVal = Math.max(1, ...entries.map(([, v]) => Number(v || 0)));
    if (!entries.length) {
      container.innerHTML = `<p class="panel-subtitle">No data available.</p>`;
      return;
    }
    container.innerHTML = entries
      .map(([k, v]) => {
        const pct = (Number(v || 0) / maxVal) * 100;
        const color = (colorMap && colorMap[k]) || "#2563eb";
        return `
          <div class="bar-row">
            <span style="text-transform:capitalize;font-weight:600;">${escapeHtml(k)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color};"></div></div>
            <span style="text-align:right;font-family:var(--font-mono);font-weight:700;">${v}</span>
          </div>
        `;
      })
      .join("");
  }

  // --- Topic Detail Drill-Down Drawer ---
  async function openTopicDrawer(topicId) {
    if (!topicId) return;
    const backdrop = $("drawer-backdrop");
    const drawer = $("topic-drawer");
    backdrop.classList.remove("hidden");
    drawer.classList.remove("hidden");
    $("drawer-title").textContent = "Loading topic...";
    $("drawer-body").innerHTML = `<p class="panel-subtitle">Fetching topic details...</p>`;

    try {
      const qs = buildQueryParams({ q: "", status: "", sort_by: "", relationship_type: "" });
      const detail = await fetchJson(`/api/topics/${encodeURIComponent(topicId)}${qs}`);
      renderTopicDrawer(detail);
    } catch (err) {
      $("drawer-title").textContent = "Failed to load topic";
      $("drawer-body").innerHTML = `<p class="panel-subtitle">${escapeHtml(err.message)}</p>`;
    }
  }

  function closeTopicDrawer() {
    $("drawer-backdrop").classList.add("hidden");
    $("topic-drawer").classList.add("hidden");
  }

  function renderTopicDrawer(d) {
    const trend = d.trend || {};
    const badgeNote = d.is_reactivated
      ? "Established / previously dormant topic experiencing renewed growth"
      : d.is_newly_discovered
        ? "Newly discovered topic with no prior established baseline"
        : `Current lifecycle status: ${d.current_status}`;

    $("drawer-badges").innerHTML = `
      ${renderLifecycleBadge(d.lifecycle_badge, d.lifecycle_label)}
      ${trend.change_point_detected ? '<span class="badge badge-declining">Change-Point Detected</span>' : ""}
    `;
    $("drawer-title").textContent = d.topic_name || d.topic_id;
    $("drawer-meta").textContent = `${d.topic_id} · First seen ${formatDateTime(d.first_seen)} · Last seen ${formatDateTime(d.last_seen)}`;

    const kwHtml = (d.keywords || [])
      .map((k) => `<span class="keyword-chip">${escapeHtml(k)}</span>`)
      .join("");
    const subtopicsHtml = (d.subtopics || [])
      .map((s) => `<span class="platform-pill">${escapeHtml(s)}</span>`)
      .join("");

    const lineage = d.evolution_lineage || { incoming: [], outgoing: [] };
    const lineageItems = [...(lineage.incoming || []), ...(lineage.outgoing || [])];
    const lineageHtml = lineageItems.length
      ? lineageItems
          .map((ev) => {
            const isIncoming = ev.current_topic_id === d.topic_id;
            const otherId = isIncoming ? ev.previous_topic_id : ev.current_topic_id;
            const otherName = isIncoming ? ev.previous_topic_name : ev.current_topic_name;
            const dirLabel = isIncoming ? "From" : "To";
            return `
              <div class="lineage-link-row">
                <div>
                  <span class="badge badge-stable">${escapeHtml(ev.relationship_type)}</span>
                  <strong>${dirLabel}:</strong> ${escapeHtml(otherName)}
                  <div class="topic-card-subject">sim=${formatNum(ev.similarity_score, 3)} · ${escapeHtml(formatDateTime(ev.timestamp))}</div>
                </div>
                ${
                  otherId !== d.topic_id
                    ? `<button class="btn btn-link" type="button" data-drawer-jump="${escapeHtml(otherId)}">Jump &rarr;</button>`
                    : `<span class="topic-card-subject">Self-continuation</span>`
                }
              </div>
            `;
          })
          .join("")
      : `<p class="panel-subtitle">No lineage transitions recorded for this topic.</p>`;

    const postsHtml = (d.representative_posts || []).length
      ? d.representative_posts
          .map((p) => {
            const sub = p.metadata && p.metadata.subreddit ? ` · r/${p.metadata.subreddit}` : "";
            const eng =
              p.metadata && p.metadata.engagement != null ? ` · eng: ${p.metadata.engagement}` : "";
            return `
              <div class="drawer-post-card">
                <div class="drawer-post-head">
                  <span><span class="platform-pill">${escapeHtml(p.platform || "reddit")}</span>${escapeHtml(sub + eng)}</span>
                  <span>${escapeHtml(formatDateTime(p.timestamp))}</span>
                </div>
                <div>${escapeHtml(p.raw_text || p.clean_text || "")}</div>
              </div>
            `;
          })
          .join("")
      : `<p class="panel-subtitle">No representative posts stored.</p>`;

    $("drawer-body").innerHTML = `
      <div class="drawer-section">
        <h4>Overview &amp; Lifecycle Distinction</h4>
        <p style="margin:0 0 6px;font-size:13.5px;">${escapeHtml(d.description || "No LLM description available.")}</p>
        <p class="panel-subtitle"><strong>Main Subject:</strong> ${escapeHtml(d.main_subject || "--")} &middot; <strong>Classification Note:</strong> ${escapeHtml(badgeNote)}</p>
        ${subtopicsHtml ? `<div class="chip-row" style="margin-top:8px;">${subtopicsHtml}</div>` : ""}
      </div>

      <div class="drawer-section">
        <h4>KeyBERT Representative Keywords</h4>
        <div class="chip-row">${kwHtml || '<span class="panel-subtitle">None</span>'}</div>
      </div>

      <div class="drawer-section">
        <h4>Temporal Trend Indicators</h4>
        <div class="indicator-strip">
          <div class="indicator-box"><div class="ind-label">Total Posts</div><div class="ind-val">${d.post_count}</div></div>
          <div class="indicator-box"><div class="ind-label">Growth Rate</div><div class="ind-val">${formatPct(trend.growth_rate)}</div></div>
          <div class="indicator-box"><div class="ind-label">Z-Score</div><div class="ind-val">${formatNum(trend.z_score, 2)}</div></div>
          <div class="indicator-box"><div class="ind-label">Rolling Avg</div><div class="ind-val">${formatNum(trend.rolling_average, 2)}</div></div>
          <div class="indicator-box"><div class="ind-label">Baseline Avg</div><div class="ind-val">${formatNum(trend.baseline_average, 2)}</div></div>
          <div class="indicator-box"><div class="ind-label">CUSUM Score</div><div class="ind-val">${formatNum(trend.change_point_score, 2)}</div></div>
        </div>
        <p class="panel-subtitle">${escapeHtml(trend.reason || "")}</p>
      </div>

      <div class="drawer-section">
        <h4>Historical Activity Timeline</h4>
        <div id="drawer-ts-chart" class="svg-chart-wrap"></div>
      </div>

      <div class="drawer-section">
        <h4>Platform Breakdown</h4>
        <div id="drawer-platform-bars" class="bar-breakdown"></div>
      </div>

      <div class="drawer-section">
        <h4>Evolution Lineage</h4>
        ${lineageHtml}
      </div>

      <div class="drawer-section">
        <h4>Representative Posts (${(d.representative_posts || []).length})</h4>
        ${postsHtml}
      </div>
    `;

    renderTimeSeriesSVG($("drawer-ts-chart"), d.activity_history || [], 600, 210);
    renderBarBreakdown($("drawer-platform-bars"), d.platform_distribution || {}, {
      reddit: "#f97316",
      youtube: "#ef4444",
      x: "#0f172a",
    });

    $("drawer-body")
      .querySelectorAll("[data-drawer-jump]")
      .forEach((btn) => {
        btn.addEventListener("click", () => openTopicDrawer(btn.getAttribute("data-drawer-jump")));
      });
  }

  // --- Event Binding ---
  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        state.activeTab = target;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const isActive = b === btn;
          b.classList.toggle("active", isActive);
          b.setAttribute("aria-selected", String(isActive));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${target}`);
        });
      });
    });

    // View mode toggle
    $("view-cards-btn").addEventListener("click", () => {
      state.viewMode = "cards";
      $("view-cards-btn").classList.add("active");
      $("view-table-btn").classList.remove("active");
      renderTopicDiscovery(state.topicsResponse);
    });
    $("view-table-btn").addEventListener("click", () => {
      state.viewMode = "table";
      $("view-table-btn").classList.add("active");
      $("view-cards-btn").classList.remove("active");
      renderTopicDiscovery(state.topicsResponse);
    });

    // Filters (debounced search)
    let searchTimer = null;
    $("filter-q").addEventListener("input", (e) => {
      state.filters.q = e.target.value.trim();
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadAllData, 220);
    });

    ["filter-status", "filter-platform", "filter-start-date", "filter-end-date", "filter-sort"].forEach(
      (id) => {
        $(id).addEventListener("change", () => {
          state.filters.status = $("filter-status").value;
          state.filters.platform = $("filter-platform").value;
          state.filters.start_date = $("filter-start-date").value;
          state.filters.end_date = $("filter-end-date").value;
          state.filters.sort_by = $("filter-sort").value;
          loadAllData();
        });
      }
    );

    $("evo-rel-filter").addEventListener("change", () => {
      state.filters.relationship_type = $("evo-rel-filter").value;
      loadAllData();
    });

    $("trend-topic-select").addEventListener("change", (e) => {
      state.selectedTrendTopicId = e.target.value;
      if (!state.trendsResponse) return;
      const g = state.trendsResponse.groups || {};
      const all = [
        ...(g.emerging || []),
        ...(g.trending || []),
        ...(g.declining || []),
        ...(g.stable || []),
        ...(g.dormant || []),
      ];
      const found = all.find((x) => x.topic_id === state.selectedTrendTopicId);
      if (found) renderTrendChartPanel(found);
    });

    $("reset-filters-btn").addEventListener("click", () => {
      state.filters = {
        q: "",
        status: "",
        platform: "",
        start_date: "",
        end_date: "",
        sort_by: "post_count",
        relationship_type: "",
      };
      $("filter-q").value = "";
      $("filter-status").value = "";
      $("filter-platform").value = "";
      $("filter-start-date").value = "";
      $("filter-end-date").value = "";
      $("filter-sort").value = "post_count";
      $("evo-rel-filter").value = "";
      loadAllData();
    });

    $("refresh-btn").addEventListener("click", loadAllData);
    $("drawer-close-btn").addEventListener("click", closeTopicDrawer);
    $("drawer-backdrop").addEventListener("click", closeTopicDrawer);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeTopicDrawer();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadAllData();
  });
})();
