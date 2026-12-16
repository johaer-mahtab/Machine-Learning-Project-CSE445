/* PulseStream Intelligence — Interface A: Overview Mode */
(function (global) {
  "use strict";

  const {
    escapeHtml,
    formatDate,
    formatShortDate,
    formatDateTime,
    formatPct,
    statusMeta,
    renderStatusBadge,
    renderGrowthPill,
    ApiClient,
  } = global.PS;

  const { renderSparkline, renderPlatformStackBar, renderOverallActivityChart, renderTopicHistoryChart } =
    global.PSCharts;

  const ovState = {
    rangePreset: "all", // 24h | 7d | 30d | all | custom
    customStart: "",
    customEnd: "",
    activityPlatform: "",
    explore: {
      q: "",
      status: "",
      platform: "",
      sort_by: "post_count",
      order: "desc",
      view: "cards",
      page: 1,
      pageSize: 8,
    },
    cachedActivity: null,
  };

  function computeRangeDates(maxIso, preset) {
    if (!maxIso || preset === "all") return { start_date: "", end_date: "" };
    const endDt = new Date(maxIso);
    if (Number.isNaN(endDt.getTime())) return { start_date: "", end_date: "" };
    const hoursMap = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30 };
    const hours = hoursMap[preset];
    if (!hours) return { start_date: "", end_date: "" };
    const startDt = new Date(endDt.getTime() - hours * 3600 * 1000);
    return {
      start_date: startDt.toISOString(),
      end_date: endDt.toISOString(),
    };
  }

  function renderTopicCard(topic) {
    const ts = topic.trend_summary || {};
    const statusInfo = statusMeta(topic.lifecycle_badge || topic.current_status);
    const sparkSvg = renderSparkline(topic.activity_sparkline || [], statusInfo.color);
    const curVol = topic.current_window_volume != null ? topic.current_window_volume : ts.post_count_window || 0;
    const growth = topic.growth_rate != null ? topic.growth_rate : ts.growth_rate || 0;
    const kwChips = (topic.keywords || [])
      .slice(0, 3)
      .map((k) => `<span class="keyword-tag">${escapeHtml(k)}</span>`)
      .join(" ");

    return `
      <article class="topic-card" data-topic-id="${escapeHtml(topic.topic_id)}" tabindex="0" role="button" aria-label="Open topic ${escapeHtml(topic.topic_name)}">
        <div class="topic-card-top">
          ${renderStatusBadge(topic)}
          ${renderGrowthPill(growth)}
        </div>
        <div>
          <h3 class="topic-card-title">${escapeHtml(topic.topic_name)}</h3>
          <p class="topic-card-desc">${escapeHtml(topic.description || "No summary available.")}</p>
        </div>
        <div class="topic-card-metrics">
          <div class="topic-card-stat-group">
            <div>
              <div style="font-size:11px;color:var(--text-muted);">Total posts</div>
              <div class="topic-card-vol tabular">${topic.post_count}</div>
            </div>
            <div>
              <div style="font-size:11px;color:var(--text-muted);">Latest window</div>
              <div class="topic-card-vol tabular">${curVol}</div>
            </div>
          </div>
          <div title="Recent discussion trend">${sparkSvg}</div>
        </div>
        <div class="topic-card-foot">
          ${renderPlatformStackBar(topic.platform_distribution)}
          <span style="font-size:11.5px;color:var(--text-muted);">Updated ${formatShortDate(topic.last_seen)}</span>
        </div>
        ${kwChips ? `<div style="display:flex;gap:5px;flex-wrap:wrap;">${kwChips}</div>` : ""}
      </article>
    `;
  }

  function bindTopicCardClicks(root, onOpenTopic) {
    root.querySelectorAll("[data-topic-id]").forEach((el) => {
      const open = () => {
        const tid = el.getAttribute("data-topic-id");
        if (tid) onOpenTopic(tid);
      };
      el.addEventListener("click", open);
      el.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          open();
        }
      });
    });
  }

  // ============================================================
  // 1. Overview Dashboard
  // ============================================================
  async function renderDashboard(container, ctx) {
    const [overview, topicsRes, trendsRes, activityRes] = await Promise.all([
      ApiClient.getOverviewMetrics(),
      ApiClient.getTopics({ sort_by: "post_count", order: "desc" }),
      ApiClient.getTrends(),
      loadOverallActivity(),
    ]);

    const summary = overview.summary || {};
    const statusCounts = summary.status_counts || {};
    const allTopics = topicsRes.topics || [];
    const emergingList = (trendsRes.groups && trendsRes.groups.emerging) || [];
    const trendingList = (trendsRes.groups && trendsRes.groups.trending) || [];

    // Select featured topics for the Trending Topics section
    const prioritized = [
      ...allTopics.filter((t) => t.current_status === "trending" || t.current_status === "emerging"),
      ...allTopics.filter((t) => t.current_status === "stable"),
      ...allTopics.filter((t) => t.current_status === "declining" || t.current_status === "dormant"),
    ];
    const seenIds = new Set();
    const featuredTopics = [];
    for (const t of prioritized) {
      if (!seenIds.has(t.topic_id)) {
        seenIds.add(t.topic_id);
        featuredTopics.push(t);
      }
      if (featuredTopics.length >= 6) break;
    }

    const noActiveSurge = emergingList.length === 0 && trendingList.length === 0;
    const rangeSpan =
      activityRes.filtered_start && activityRes.filtered_end
        ? `${formatDate(activityRes.filtered_start)} – ${formatDate(activityRes.filtered_end)}`
        : "Dataset range";

    container.innerHTML = `
      <div class="kpi-grid-4">
        <div class="kpi-card">
          <span class="kpi-label">Total Posts Analyzed</span>
          <span class="kpi-value">${summary.total_posts ?? 0}</span>
          <span class="kpi-foot">${Object.keys(summary.platform_distribution || {}).length || 1} source platform(s)</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Discovered Topics</span>
          <span class="kpi-value">${summary.total_topics ?? allTopics.length}</span>
          <span class="kpi-foot">Tracked across conversation periods</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Emerging Topics</span>
          <span class="kpi-value" style="color:var(--emerging);">${statusCounts.emerging ?? 0}</span>
          <span class="kpi-foot">Newly detected rising discussions</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Currently Trending</span>
          <span class="kpi-value" style="color:var(--trending);">${statusCounts.trending ?? 0}</span>
          <span class="kpi-foot">${summary.reactivated_count ? `${summary.reactivated_count} reactivated` : "Surging above baseline"}</span>
        </div>
      </div>

      <!-- Interactive Overall Discussion Activity Chart -->
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Discussion Activity Over Time</h2>
            <p class="card-subtitle" id="ov-activity-subtitle">
              ${activityRes.total_posts} posts shown · ${escapeHtml(rangeSpan)} (${escapeHtml(activityRes.granularity)} buckets)
            </p>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <div class="segmented" role="group" aria-label="Activity time range">
              <button class="seg-btn ${ovState.rangePreset === "24h" ? "active" : ""}" data-range="24h" type="button">Last 24h</button>
              <button class="seg-btn ${ovState.rangePreset === "7d" ? "active" : ""}" data-range="7d" type="button">Last 7 days</button>
              <button class="seg-btn ${ovState.rangePreset === "30d" ? "active" : ""}" data-range="30d" type="button">Last 30 days</button>
              <button class="seg-btn ${ovState.rangePreset === "all" ? "active" : ""}" data-range="all" type="button">All time</button>
              <button class="seg-btn ${ovState.rangePreset === "custom" ? "active" : ""}" data-range="custom" type="button">Custom</button>
            </div>
            <select id="ov-activity-platform" aria-label="Filter chart by platform">
              <option value="">All Platforms</option>
              ${(topicsRes.available_platforms || [])
                .map(
                  (p) =>
                    `<option value="${escapeHtml(p)}" ${ovState.activityPlatform === p ? "selected" : ""}>${escapeHtml(
                      p.charAt(0).toUpperCase() + p.slice(1)
                    )}</option>`
                )
                .join("")}
            </select>
          </div>
        </div>

        <div id="ov-custom-range-row" class="toolbar-row ${ovState.rangePreset === "custom" ? "" : "hidden"}" style="margin-bottom:12px;">
          <label style="font-size:12px;color:var(--text-secondary);">From <input id="ov-custom-start" type="date" value="${escapeHtml(ovState.customStart)}" /></label>
          <label style="font-size:12px;color:var(--text-secondary);">To <input id="ov-custom-end" type="date" value="${escapeHtml(ovState.customEnd)}" /></label>
          <button id="ov-custom-apply" class="btn btn-primary btn-sm" type="button">Apply Range</button>
        </div>

        <div id="ov-activity-chart" class="svg-chart-wrap"></div>
      </section>

      <!-- Trending & Active Topics Section -->
      <section>
        <div class="section-intro" style="margin-bottom:12px;">
          <div>
            <h2 class="section-heading">Trending &amp; Active Discussions</h2>
            <p class="section-desc">
              ${
                noActiveSurge
                  ? "No topics are currently classified as Trending or Emerging in this snapshot — showing top active discussions with their observed status."
                  : "Topics gaining the most attention and conversation momentum."
              }
            </p>
          </div>
          <button id="ov-view-all-topics" class="btn btn-sm" type="button">Explore all ${allTopics.length} topics &rarr;</button>
        </div>
        ${
          featuredTopics.length
            ? `<div class="topics-grid" id="ov-featured-grid">${featuredTopics.map(renderTopicCard).join("")}</div>`
            : `<div class="empty-panel"><h3>No topics discovered yet</h3><p>Run the pipeline on social media posts to populate topics.</p></div>`
        }
      </section>

      <!-- Emerging Topics Spotlight -->
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Emerging Topics Spotlight</h2>
            <p class="card-subtitle">Newly discovered discussions gaining early traction.</p>
          </div>
          <button id="ov-go-emerging" class="btn btn-sm" type="button">View Emerging Page &rarr;</button>
        </div>
        ${
          emergingList.length
            ? `<div class="topics-grid" id="ov-emerging-grid">${emergingList
                .slice(0, 3)
                .map((item) => {
                  const full = allTopics.find((t) => t.topic_id === item.topic_id) || item;
                  return renderEmergingSpotlightCard(item, full.representative_posts || []);
                })
                .join("")}</div>`
            : `<div class="empty-panel" style="padding:22px;">
                <h3>No newly emerging topics in the latest window</h3>
                <p>All ${allTopics.length} tracked topics currently fall under Stable (${statusCounts.stable || 0}), Declining (${statusCounts.declining || 0}), or Dormant (${statusCounts.dormant || 0}).</p>
               </div>`
        }
      </section>
    `;

    renderOverallActivityChart(activityRes.buckets || [], container.querySelector("#ov-activity-chart"), {
      granularity: activityRes.granularity,
    });

    bindTopicCardClicks(container, ctx.openTopicDetail);

    container.querySelectorAll("[data-range]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        ovState.rangePreset = btn.getAttribute("data-range");
        if (ovState.rangePreset !== "custom") {
          await refreshDashboardActivity(container);
        } else {
          container.querySelector("#ov-custom-range-row").classList.remove("hidden");
          container.querySelectorAll("[data-range]").forEach((b) =>
            b.classList.toggle("active", b.getAttribute("data-range") === "custom")
          );
        }
      });
    });

    const platSel = container.querySelector("#ov-activity-platform");
    if (platSel) {
      platSel.addEventListener("change", async () => {
        ovState.activityPlatform = platSel.value;
        await refreshDashboardActivity(container);
      });
    }

    const applyBtn = container.querySelector("#ov-custom-apply");
    if (applyBtn) {
      applyBtn.addEventListener("click", async () => {
        ovState.customStart = container.querySelector("#ov-custom-start").value;
        ovState.customEnd = container.querySelector("#ov-custom-end").value;
        await refreshDashboardActivity(container);
      });
    }

    const allBtn = container.querySelector("#ov-view-all-topics");
    if (allBtn) allBtn.addEventListener("click", () => ctx.navigate("overview", "explore"));
    const emBtn = container.querySelector("#ov-go-emerging");
    if (emBtn) emBtn.addEventListener("click", () => ctx.navigate("overview", "emerging"));
  }

  async function loadOverallActivity() {
    const base = ovState.cachedActivity || (await ApiClient.getOverallActivity());
    ovState.cachedActivity = base;
    let params = { platform: ovState.activityPlatform };
    if (ovState.rangePreset === "custom") {
      params.start_date = ovState.customStart;
      params.end_date = ovState.customEnd;
    } else if (ovState.rangePreset !== "all") {
      const range = computeRangeDates(base.dataset_max_timestamp, ovState.rangePreset);
      params.start_date = range.start_date;
      params.end_date = range.end_date;
    }
    return ApiClient.getOverallActivity(params);
  }

  async function refreshDashboardActivity(container) {
    container.querySelectorAll("[data-range]").forEach((b) =>
      b.classList.toggle("active", b.getAttribute("data-range") === ovState.rangePreset)
    );
    const customRow = container.querySelector("#ov-custom-range-row");
    if (customRow) customRow.classList.toggle("hidden", ovState.rangePreset !== "custom");
    const res = await loadOverallActivity();
    const span =
      res.filtered_start && res.filtered_end
        ? `${formatDate(res.filtered_start)} – ${formatDate(res.filtered_end)}`
        : "Dataset range";
    const sub = container.querySelector("#ov-activity-subtitle");
    if (sub) {
      sub.textContent = `${res.total_posts} posts shown · ${span} (${res.granularity} buckets)`;
    }
    renderOverallActivityChart(res.buckets || [], container.querySelector("#ov-activity-chart"), {
      granularity: res.granularity,
    });
  }

  function renderEmergingSpotlightCard(item, repPosts) {
    const firstPost = (repPosts || [])[0];
    return `
      <article class="topic-card" data-topic-id="${escapeHtml(item.topic_id)}" tabindex="0" role="button">
        <div class="topic-card-top">
          ${renderStatusBadge(item)}
          ${renderGrowthPill(item.growth_rate)}
        </div>
        <div>
          <h3 class="topic-card-title">${escapeHtml(item.topic_name)}</h3>
          <p class="topic-card-desc">${escapeHtml(item.description || "")}</p>
        </div>
        <div style="display:flex;gap:16px;font-size:12.5px;color:var(--text-secondary);">
          <span>First detected: <strong>${formatDate(item.first_seen)}</strong></span>
          <span>Volume: <strong>${item.post_count}</strong> posts</span>
        </div>
        ${
          firstPost
            ? `<div style="padding:8px 10px;border-radius:7px;background:var(--surface-subtle);font-size:12.5px;color:var(--text-secondary);">
                 "${escapeHtml((firstPost.raw_text || "").slice(0, 130))}${(firstPost.raw_text || "").length > 130 ? "…" : ""}"
               </div>`
            : ""
        }
      </article>
    `;
  }

  // ============================================================
  // 2. Explore Topics
  // ============================================================
  async function renderExplore(container, ctx) {
    const e = ovState.explore;
    const res = await ApiClient.getTopics({
      q: e.q,
      status: e.status,
      platform: e.platform,
      sort_by: e.sort_by,
      order: e.order,
    });

    const topics = res.topics || [];
    const platforms = res.available_platforms || [];
    const totalPages = Math.max(1, Math.ceil(topics.length / e.pageSize));
    if (e.page > totalPages) e.page = totalPages;
    const startIdx = (e.page - 1) * e.pageSize;
    const pageTopics = topics.slice(startIdx, startIdx + e.pageSize);

    const statusOptions = [
      { code: "", label: "All" },
      { code: "emerging", label: "Emerging" },
      { code: "trending", label: "Trending" },
      { code: "reactivated", label: "Reactivated" },
      { code: "stable", label: "Stable" },
      { code: "declining", label: "Declining" },
      { code: "dormant", label: "Dormant" },
    ];

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Explore All Topics</h2>
          <p class="section-desc">Search conversations by keyword, filter by trend momentum, and open any topic for full history.</p>
        </div>
        <div class="segmented" role="group" aria-label="View format">
          <button class="seg-btn ${e.view === "cards" ? "active" : ""}" data-view="cards" type="button">Cards</button>
          <button class="seg-btn ${e.view === "table" ? "active" : ""}" data-view="table" type="button">Table</button>
        </div>
      </div>

      <section class="filter-toolbar">
        <div class="toolbar-row">
          <div class="search-box">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <input id="ex-search" type="search" value="${escapeHtml(e.q)}" placeholder="Search topic name, keyword, or sample post..." />
          </div>
          <select id="ex-platform" aria-label="Platform filter">
            <option value="">All Platforms</option>
            ${platforms
              .map(
                (p) =>
                  `<option value="${escapeHtml(p)}" ${e.platform === p ? "selected" : ""}>${escapeHtml(
                    p.charAt(0).toUpperCase() + p.slice(1)
                  )}</option>`
              )
              .join("")}
          </select>
          <select id="ex-sort" aria-label="Sort topics">
            <option value="post_count" ${e.sort_by === "post_count" ? "selected" : ""}>Sort: Discussion Volume</option>
            <option value="growth_rate" ${e.sort_by === "growth_rate" ? "selected" : ""}>Sort: Growth Rate</option>
            <option value="last_seen" ${e.sort_by === "last_seen" ? "selected" : ""}>Sort: Most Recent</option>
            <option value="first_seen" ${e.sort_by === "first_seen" ? "selected" : ""}>Sort: Newly Detected</option>
            <option value="topic_name" ${e.sort_by === "topic_name" ? "selected" : ""}>Sort: Name (A–Z)</option>
          </select>
          <button id="ex-order-btn" class="btn btn-sm" type="button" title="Toggle ascending / descending">
            ${e.order === "asc" ? "&#8593; Asc" : "&#8595; Desc"}
          </button>
          ${
            e.q || e.status || e.platform
              ? `<button id="ex-reset" class="btn btn-sm" type="button">Clear filters</button>`
              : ""
          }
        </div>

        <div class="filter-pills">
          ${statusOptions
            .map(
              (s) =>
                `<button class="filter-pill ${e.status === s.code ? "active" : ""}" data-status="${escapeHtml(
                  s.code
                )}" type="button">${escapeHtml(s.label)}</button>`
            )
            .join("")}
          <span style="margin-left:auto;font-size:12.5px;color:var(--text-muted);">${topics.length} topic(s)</span>
        </div>
      </section>

      ${
        topics.length === 0
          ? `<div class="empty-panel">
               <h3>No matching topics found</h3>
               <p>Try broadening your search query or clearing status filters.</p>
               <button id="ex-empty-reset" class="btn btn-primary" type="button">Reset filters</button>
             </div>`
          : e.view === "cards"
          ? `<div class="topics-grid">${topics.map(renderTopicCard).join("")}</div>`
          : `<div class="table-wrap">
               <table class="data-table">
                 <thead>
                   <tr>
                     <th class="sortable" data-sort="topic_name">Topic</th>
                     <th>Status</th>
                     <th class="sortable" data-sort="post_count">Volume</th>
                     <th class="sortable" data-sort="growth_rate">Growth</th>
                     <th>Activity</th>
                     <th>Platforms</th>
                     <th class="sortable" data-sort="last_seen">Last Active</th>
                   </tr>
                 </thead>
                 <tbody>
                   ${pageTopics
                     .map((t) => {
                       const sm = statusMeta(t.lifecycle_badge || t.current_status);
                       return `
                         <tr class="clickable-row" data-topic-id="${escapeHtml(t.topic_id)}">
                           <td>
                             <div style="font-weight:650;color:var(--text);">${escapeHtml(t.topic_name)}</div>
                             <div style="font-size:12px;color:var(--text-muted);">${escapeHtml(
                               (t.keywords || []).slice(0, 4).join(", ")
                             )}</div>
                           </td>
                           <td>${renderStatusBadge(t)}</td>
                           <td class="tabular" style="font-weight:600;">${t.post_count}</td>
                           <td>${renderGrowthPill(t.growth_rate)}</td>
                           <td>${renderSparkline(t.activity_sparkline, sm.color)}</td>
                           <td>${renderPlatformStackBar(t.platform_distribution)}</td>
                           <td style="white-space:nowrap;color:var(--text-secondary);">${formatDate(t.last_seen)}</td>
                         </tr>
                       `;
                     })
                     .join("")}
                 </tbody>
               </table>
               <div class="pagination-bar">
                 <span>Showing ${startIdx + 1}–${Math.min(startIdx + e.pageSize, topics.length)} of ${topics.length}</span>
                 <div style="display:flex;gap:6px;">
                   <button id="ex-prev-page" class="btn btn-sm" type="button" ${e.page <= 1 ? "disabled" : ""}>Previous</button>
                   <button id="ex-next-page" class="btn btn-sm" type="button" ${e.page >= totalPages ? "disabled" : ""}>Next</button>
                 </div>
               </div>
             </div>`
      }
    `;

    bindTopicCardClicks(container, ctx.openTopicDetail);

    const searchInput = container.querySelector("#ex-search");
    let debounceTimer = null;
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
          ovState.explore.q = searchInput.value.trim();
          ovState.explore.page = 1;
          renderExplore(container, ctx);
        }, 240);
      });
    }

    container.querySelectorAll("[data-status]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ovState.explore.status = btn.getAttribute("data-status");
        ovState.explore.page = 1;
        renderExplore(container, ctx);
      });
    });

    const platSel = container.querySelector("#ex-platform");
    if (platSel) {
      platSel.addEventListener("change", () => {
        ovState.explore.platform = platSel.value;
        ovState.explore.page = 1;
        renderExplore(container, ctx);
      });
    }

    const sortSel = container.querySelector("#ex-sort");
    if (sortSel) {
      sortSel.addEventListener("change", () => {
        ovState.explore.sort_by = sortSel.value;
        ovState.explore.page = 1;
        renderExplore(container, ctx);
      });
    }

    const ordBtn = container.querySelector("#ex-order-btn");
    if (ordBtn) {
      ordBtn.addEventListener("click", () => {
        ovState.explore.order = ovState.explore.order === "asc" ? "desc" : "asc";
        renderExplore(container, ctx);
      });
    }

    container.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        ovState.explore.view = btn.getAttribute("data-view");
        renderExplore(container, ctx);
      });
    });

    container.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.getAttribute("data-sort");
        if (ovState.explore.sort_by === col) {
          ovState.explore.order = ovState.explore.order === "asc" ? "desc" : "asc";
        } else {
          ovState.explore.sort_by = col;
          ovState.explore.order = col === "topic_name" ? "asc" : "desc";
        }
        renderExplore(container, ctx);
      });
    });

    const resetAction = () => {
      ovState.explore.q = "";
      ovState.explore.status = "";
      ovState.explore.platform = "";
      ovState.explore.page = 1;
      renderExplore(container, ctx);
    };
    const resetBtn = container.querySelector("#ex-reset");
    if (resetBtn) resetBtn.addEventListener("click", resetAction);
    const emptyResetBtn = container.querySelector("#ex-empty-reset");
    if (emptyResetBtn) emptyResetBtn.addEventListener("click", resetAction);

    const prevBtn = container.querySelector("#ex-prev-page");
    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        if (ovState.explore.page > 1) {
          ovState.explore.page--;
          renderExplore(container, ctx);
        }
      });
    }
    const nextBtn = container.querySelector("#ex-next-page");
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        if (ovState.explore.page < totalPages) {
          ovState.explore.page++;
          renderExplore(container, ctx);
        }
      });
    }
  }

  // ============================================================
  // 3. Trending View
  // ============================================================
  async function renderTrending(container, ctx) {
    const [trendsRes, topicsRes] = await Promise.all([
      ApiClient.getTrends(),
      ApiClient.getTopics({ sort_by: "growth_rate", order: "desc" }),
    ]);

    const allTopics = topicsRes.topics || [];
    const byId = new Map(allTopics.map((t) => [t.topic_id, t]));
    const groups = trendsRes.groups || {};
    const trending = groups.trending || [];
    const emerging = groups.emerging || [];
    const reactivated = trendsRes.reactivated_trending || [];
    const stable = groups.stable || [];

    const enrich = (list) =>
      list.map((item) => ({
        ...(byId.get(item.topic_id) || {}),
        ...item,
        activity_sparkline: item.activity_series || (byId.get(item.topic_id) || {}).activity_sparkline || [],
      }));

    const trendingCards = enrich(trending);
    const reactivatedCards = enrich(reactivated);
    const risingStableCards = enrich([...stable].filter((s) => Number(s.growth_rate || 0) > 0));

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Trending Discussions</h2>
          <p class="section-desc">Topics accelerating above their normal historical discussion volume, separated from newly emerging subjects.</p>
        </div>
      </div>

      <div class="kpi-grid-4">
        <div class="kpi-card">
          <span class="kpi-label">Trending Now</span>
          <span class="kpi-value" style="color:var(--trending);">${trending.length}</span>
          <span class="kpi-foot">Surging above historical pace</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Reactivated Surges</span>
          <span class="kpi-value" style="color:var(--reactivated);">${reactivated.length}</span>
          <span class="kpi-foot">Previously quiet topics returning</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Newly Emerging</span>
          <span class="kpi-value" style="color:var(--emerging);">${emerging.length}</span>
          <span class="kpi-foot">First-time topics gaining steam</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Steady with Positive Growth</span>
          <span class="kpi-value" style="color:var(--stable);">${risingStableCards.length}</span>
          <span class="kpi-foot">Active ongoing discussions</span>
        </div>
      </div>

      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Currently Trending Topics</h2>
            <p class="card-subtitle">Established conversations experiencing an active upward surge.</p>
          </div>
        </div>
        ${
          trendingCards.length
            ? `<div class="topics-grid">${trendingCards.map(renderTopicCard).join("")}</div>`
            : `<div class="empty-panel" style="padding:22px;">
                 <h3>No topics currently classified as Trending</h3>
                 <p>In the latest time window, none of the ${allTopics.length} topics met the active surge threshold. Check steady active topics below or explore Emerging topics.</p>
               </div>`
        }
      </section>

      ${
        reactivatedCards.length
          ? `<section class="card">
               <div class="card-header">
                 <div>
                   <h2 class="card-title">Reactivated Discussions</h2>
                   <p class="card-subtitle">Previously quiet conversations surging back into focus.</p>
                 </div>
               </div>
               <div class="topics-grid">${reactivatedCards.map(renderTopicCard).join("")}</div>
             </section>`
          : ""
      }

      ${
        risingStableCards.length
          ? `<section class="card">
               <div class="card-header">
                 <div>
                   <h2 class="card-title">Active Topics with Positive Momentum</h2>
                   <p class="card-subtitle">Ongoing steady discussions showing positive period-over-period growth.</p>
                 </div>
               </div>
               <div class="topics-grid">${risingStableCards.map(renderTopicCard).join("")}</div>
             </section>`
          : ""
      }
    `;

    bindTopicCardClicks(container, ctx.openTopicDetail);
  }

  // ============================================================
  // 4. Emerging Topics View
  // ============================================================
  async function renderEmerging(container, ctx) {
    const [trendsRes, topicsRes] = await Promise.all([
      ApiClient.getTrends(),
      ApiClient.getTopics({ sort_by: "first_seen", order: "desc" }),
    ]);

    const allTopics = topicsRes.topics || [];
    const byId = new Map(allTopics.map((t) => [t.topic_id, t]));
    const emergingItems = (trendsRes.groups && trendsRes.groups.emerging) || [];

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Emerging Topics</h2>
          <p class="section-desc">Newly discovered discussions showing early sustained growth across social platforms.</p>
        </div>
      </div>

      ${
        emergingItems.length
          ? `<div class="topics-grid">
               ${emergingItems
                 .map((item) => {
                   const full = byId.get(item.topic_id) || item;
                   return renderEmergingSpotlightCard(item, full.representative_posts || []);
                 })
                 .join("")}
             </div>`
          : `<section class="card">
               <div class="empty-panel">
                 <h3>No Emerging Topics Currently Flagged</h3>
                 <p>No newly formed topics satisfy the emerging growth criteria in the latest snapshot window.</p>
                 <button id="em-explore-btn" class="btn btn-primary" type="button">Browse Most Recently Discovered Topics</button>
               </div>
             </section>
             <section>
               <div class="section-intro" style="margin-bottom:12px;">
                 <div>
                   <h3 class="section-heading" style="font-size:16px;">Most Recently Discovered Topics</h3>
                   <p class="section-desc">Ordered by first detection timestamp across the dataset.</p>
                 </div>
               </div>
               <div class="topics-grid">${allTopics.slice(0, 6).map(renderTopicCard).join("")}</div>
             </section>`
      }
    `;

    bindTopicCardClicks(container, ctx.openTopicDetail);
    const goBtn = container.querySelector("#em-explore-btn");
    if (goBtn) goBtn.addEventListener("click", () => ctx.navigate("overview", "explore"));
  }

  // ============================================================
  // 5. Topic Detail Page (Human-Friendly)
  // ============================================================
  async function renderTopicDetail(container, ctx, topicId) {
    const detail = await ApiClient.getTopicDetail(topicId);
    const trend = detail.trend || {};
    const history = detail.activity_history || [];
    const repPosts = detail.representative_posts || [];
    const related = detail.related_topics || [];
    const growth = Number(trend.growth_rate || 0);

    let momentumSummary = "Discussion volume is holding steady compared with its typical pace.";
    if (detail.lifecycle_badge === "newly_discovered_emerging") {
      momentumSummary = `Newly discovered topic showing ${formatPct(growth)} early growth across recent discussions.`;
    } else if (detail.lifecycle_badge === "reactivated_trending") {
      momentumSummary = `Previously quiet topic that surged back with ${formatPct(growth)} growth.`;
    } else if (detail.current_status === "trending") {
      momentumSummary = `Discussion activity is surging (${formatPct(growth)} above baseline).`;
    } else if (detail.current_status === "declining") {
      momentumSummary = `Discussion volume has tapered off (${formatPct(growth)} vs prior pace).`;
    } else if (detail.current_status === "dormant") {
      momentumSummary = `Conversation has gone quiet since ${formatDate(detail.last_seen)}.`;
    }

    container.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <button id="td-back-btn" class="btn btn-sm" type="button">&larr; Back to Topics</button>
        <div style="font-size:12.5px;color:var(--text-muted);">First detected ${formatDate(detail.first_seen)} · Last active ${formatDate(detail.last_seen)}</div>
      </div>

      <!-- Topic Overview Header Card -->
      <section class="card">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
          ${renderStatusBadge(detail)}
          ${renderGrowthPill(growth)}
          ${detail.main_subject ? `<span class="keyword-tag">${escapeHtml(detail.main_subject)}</span>` : ""}
        </div>
        <h2 style="margin:0 0 6px;font-size:22px;font-weight:700;letter-spacing:-0.02em;">${escapeHtml(detail.topic_name)}</h2>
        <p style="margin:0 0 14px;font-size:14.5px;color:var(--text-secondary);max-width:78ch;">${escapeHtml(detail.description || "")}</p>
        <div class="notice-banner info" style="margin-bottom:14px;">
          <span>${escapeHtml(momentumSummary)}</span>
        </div>

        <div class="kpi-grid-4">
          <div class="kpi-card">
            <span class="kpi-label">Total Posts</span>
            <span class="kpi-value">${detail.post_count}</span>
            <span class="kpi-foot">Across all tracked periods</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Latest Window Volume</span>
            <span class="kpi-value">${trend.post_count_window ?? 0}</span>
            <span class="kpi-foot">${trend.window_size_hours || 24}h window</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">First Detected</span>
            <span class="kpi-value" style="font-size:18px;padding-top:4px;">${formatShortDate(detail.first_seen)}</span>
            <span class="kpi-foot">${formatDate(detail.first_seen)}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Platform Breakdown</span>
            <div style="padding-top:6px;">${renderPlatformStackBar(detail.platform_distribution)}</div>
          </div>
        </div>
      </section>

      <!-- Discussion History Chart -->
      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Discussion History</h3>
            <p class="card-subtitle">Volume over time with growth (green) and decline (red) periods highlighted.</p>
          </div>
        </div>
        <div id="td-history-chart" class="svg-chart-wrap"></div>
      </section>

      <!-- Representative Discussions & Related Topics -->
      <div class="detail-split">
        <section class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Representative Discussions</h3>
              <p class="card-subtitle">Relevant posts illustrating what people are saying in this topic.</p>
            </div>
          </div>
          ${
            repPosts.length
              ? `<div class="post-list">
                   ${repPosts
                     .map((p) => {
                       const meta = p.metadata || {};
                       return `
                         <article class="post-item">
                           <div class="post-item-head">
                             <div style="display:flex;align-items:center;gap:6px;">
                               <span class="platform-pill">${escapeHtml(p.platform || "reddit")}</span>
                               ${meta.subreddit ? `<span class="platform-pill">r/${escapeHtml(meta.subreddit)}</span>` : ""}
                               ${meta.engagement != null ? `<span>${meta.engagement} engagement</span>` : ""}
                             </div>
                             <div style="display:flex;align-items:center;gap:8px;">
                               <span>${formatDateTime(p.timestamp)}</span>
                               ${
                                 p.post_url
                                   ? `<a href="${escapeHtml(p.post_url)}" target="_blank" rel="noopener noreferrer" class="btn btn-sm">Open &nearr;</a>`
                                   : ""
                               }
                             </div>
                           </div>
                           <p class="post-item-text">${escapeHtml(p.raw_text || p.clean_text || "")}</p>
                         </article>
                       `;
                     })
                     .join("")}
                 </div>`
              : `<div class="empty-panel"><p>No representative posts available for this topic.</p></div>`
          }
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h3 class="card-title">Related Topics</h3>
              <p class="card-subtitle">Discussions with high semantic overlap or shared themes.</p>
            </div>
          </div>
          ${
            related.length
              ? `<div style="display:flex;flex-direction:column;gap:10px;">
                   ${related
                     .map(
                       (rel) => `
                         <div class="topic-card" style="padding:12px 14px;" data-topic-id="${escapeHtml(rel.topic_id)}" tabindex="0" role="button">
                           <div class="topic-card-top">
                             ${renderStatusBadge(rel)}
                             <span style="font-size:12px;color:var(--text-muted);">${rel.post_count} posts</span>
                           </div>
                           <div style="font-weight:650;font-size:14px;color:var(--text);">${escapeHtml(rel.topic_name)}</div>
                           <div style="font-size:12.5px;color:var(--text-secondary);">${escapeHtml(
                             (rel.description || "").slice(0, 100)
                           )}${(rel.description || "").length > 100 ? "…" : ""}</div>
                           ${
                             (rel.shared_keywords || []).length
                               ? `<div style="display:flex;gap:4px;flex-wrap:wrap;">${rel.shared_keywords
                                   .map((k) => `<span class="keyword-tag">${escapeHtml(k)}</span>`)
                                   .join("")}</div>`
                               : ""
                           }
                         </div>
                       `
                     )
                     .join("")}
                 </div>`
              : `<div class="empty-panel"><p>No related topics found.</p></div>`
          }
        </section>
      </div>
    `;

    renderTopicHistoryChart(history, container.querySelector("#td-history-chart"), { mode: "overview" });
    bindTopicCardClicks(container, ctx.openTopicDetail);
    const backBtn = container.querySelector("#td-back-btn");
    if (backBtn) backBtn.addEventListener("click", () => ctx.goBackFromTopic());
  }

  global.PSOverview = {
    renderDashboard,
    renderExplore,
    renderTrending,
    renderEmerging,
    renderTopicDetail,
  };
})(window);
