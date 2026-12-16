/* PulseStream Intelligence — User-Mode Trends Overview & Plain-English Explanation */
(function (global) {
  "use strict";

  const CATEGORY_ORDER = ["emerging", "trending", "stable", "declining", "dormant"];

  const CATEGORY_META = {
    emerging: {
      key: "emerging",
      title: "Emerging",
      colorVar: "var(--emerging)",
      meaning: "A newly spotted topic gaining steady early discussion.",
      emptyText: "No topics are currently classified as Emerging.",
    },
    trending: {
      key: "trending",
      title: "Trending",
      colorVar: "var(--trending)",
      meaning: "Discussion is running noticeably above this topic's usual pace.",
      emptyText: "No topics are currently classified as Trending.",
    },
    stable: {
      key: "stable",
      title: "Stable",
      colorVar: "var(--stable)",
      meaning: "Activity is continuing at a steady pace within its normal range.",
      emptyText: "No topics are currently classified as Stable.",
    },
    declining: {
      key: "declining",
      title: "Declining",
      colorVar: "var(--declining)",
      meaning: "Discussion has slowed down noticeably compared to earlier activity.",
      emptyText: "No topics are currently classified as Declining.",
    },
    dormant: {
      key: "dormant",
      title: "Dormant",
      colorVar: "var(--dormant)",
      meaning: "This topic has gone quiet with no recent posts.",
      emptyText: "No topics are currently classified as Dormant.",
    },
  };

  const PLAIN_STATUS_MEANINGS = {
    emerging: "A newly spotted topic gaining steady early discussion.",
    reactivated_trending: "A previously quiet topic that has picked up again strongly.",
    trending: "Discussion is running noticeably above this topic's usual pace.",
    stable: "Activity is continuing at a steady pace within its normal range.",
    declining: "Discussion has slowed down noticeably compared to earlier activity.",
    dormant: "This topic has gone quiet with no recent posts.",
  };

  const trendsState = {
    classification: "", // "" | "emerging" | "trending" | "stable" | "declining" | "dormant"
    rangePreset: "all", // "all" | "30d" | "7d"
    platform: "",
    q: "",
    sortBy: "activity", // "activity" | "growth_rate" | "recency"
    datasetMaxTimestamp: null,
    lastData: null,
    fetchSeq: 0,
  };

  const detailState = {
    topicId: null,
    rangePreset: "all", // "all" | "30d" | "7d"
    datasetMaxTimestamp: null,
    lastDetail: null,
    fetchSeq: 0,
  };

  function ps() {
    return global.PS || {};
  }

  function charts() {
    return global.PSCharts || {};
  }

  function fmtNumOrDash(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return ps().formatNum(val, digits);
  }

  function fmtPctOrDash(val, digits = 0) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return ps().formatPct(val, digits);
  }

  function renderInlineFetchError(targetEl, err, onRetry) {
    if (!targetEl) return;
    const { escapeHtml } = ps();
    targetEl.innerHTML = `
      <div class="empty-panel">
        <h3>Could not load trend data</h3>
        <p>${escapeHtml(err && err.message ? err.message : "Unexpected error fetching data.")}</p>
        <button type="button" class="btn btn-primary btn-sm tr-inline-retry">Retry</button>
      </div>
    `;
    const btn = targetEl.querySelector(".tr-inline-retry");
    if (btn && typeof onRetry === "function") btn.addEventListener("click", onRetry);
  }

  function computeRangeDates(maxIso, preset) {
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

  function sortTrendItems(items, sortBy) {
    return [...(items || [])].sort((a, b) => {
      if (sortBy === "growth_rate") {
        const ma = Math.abs(Number(a.growth_rate ?? 0));
        const mb = Math.abs(Number(b.growth_rate ?? 0));
        if (ma !== mb) return mb - ma;
        const ga = Number(a.growth_rate ?? 0);
        const gb = Number(b.growth_rate ?? 0);
        if (ga !== gb) return gb - ga;
      } else if (sortBy === "recency") {
        const evA = (a.explanation && a.explanation.evidence) || {};
        const evB = (b.explanation && b.explanation.evidence) || {};
        const ta = new Date(evA.last_active_window || a.last_seen || 0).getTime() || 0;
        const tb = new Date(evB.last_active_window || b.last_seen || 0).getTime() || 0;
        if (ta !== tb) return tb - ta;
      } else {
        // "activity": Most active
        const wsA = a.window_summary || {};
        const wsB = b.window_summary || {};
        const ra = Number(wsA.total_posts_in_range ?? a.post_count_window ?? 0);
        const rb = Number(wsB.total_posts_in_range ?? b.post_count_window ?? 0);
        if (ra !== rb) return rb - ra;
        const rollA = Number(a.rolling_average ?? 0);
        const rollB = Number(b.rolling_average ?? 0);
        if (rollA !== rollB) return rollB - rollA;
      }

      const ta = Number(a.total_post_count ?? a.post_count ?? 0);
      const tb = Number(b.total_post_count ?? b.post_count ?? 0);
      if (ta !== tb) return tb - ta;

      return String(a.topic_name || a.topic_id).localeCompare(String(b.topic_name || b.topic_id));
    });
  }

  // ====================================================================
  // 1. Trends Overview View (User Mode)
  // ====================================================================

  async function fetchTrendsOverviewData() {
    const { ApiClient } = ps();
    const baseParams = {
      q: trendsState.q,
      platform: trendsState.platform,
    };

    if (trendsState.rangePreset !== "all" && !trendsState.datasetMaxTimestamp) {
      const probe = await ApiClient.getTrends(baseParams);
      if (probe && probe.dataset_max_timestamp) {
        trendsState.datasetMaxTimestamp = probe.dataset_max_timestamp;
      } else {
        trendsState.lastData = probe;
        return probe;
      }
    }

    const range = computeRangeDates(trendsState.datasetMaxTimestamp, trendsState.rangePreset);
    const data = await ApiClient.getTrends({
      ...baseParams,
      start_date: range.start_date,
      end_date: range.end_date,
    });
    if (data && data.dataset_max_timestamp) {
      trendsState.datasetMaxTimestamp = data.dataset_max_timestamp;
    }
    trendsState.lastData = data;
    return data;
  }

  function renderClassificationBar(data) {
    const { escapeHtml } = ps();
    const counts = (data && data.counts) || {};
    const computedTotal = CATEGORY_ORDER.reduce((sum, key) => sum + Number(counts[key] || 0), 0);
    const totalTopics = data && data.total_topics != null ? data.total_topics : computedTotal;

    const pills = [
      { key: "", label: "All", count: totalTopics, color: "" },
      { key: "emerging", label: "Emerging", count: counts.emerging ?? 0, color: "var(--emerging)" },
      { key: "trending", label: "Trending", count: counts.trending ?? 0, color: "var(--trending)" },
      { key: "stable", label: "Stable", count: counts.stable ?? 0, color: "var(--stable)" },
      { key: "declining", label: "Declining", count: counts.declining ?? 0, color: "var(--declining)" },
      { key: "dormant", label: "Dormant", count: counts.dormant ?? 0, color: "var(--dormant)" },
    ];

    return `
      <div class="minimal-filter-bar filter-pills" role="group" aria-label="Filter trends by classification">
        ${pills
          .map((p) => {
            const active = trendsState.classification === p.key;
            return `
              <button
                type="button"
                class="filter-pill ${active ? "active" : ""}"
                data-tr-class="${escapeHtml(p.key)}"
                aria-pressed="${active ? "true" : "false"}"
              >
                ${
                  p.color
                    ? `<span class="trend-group-dot" style="background:${p.color};" aria-hidden="true"></span>`
                    : ""
                }
                <span>${escapeHtml(p.label)}</span>
                <span class="pill-badge tabular">${escapeHtml(String(p.count))}</span>
              </button>
            `;
          })
          .join("")}
      </div>
    `;
  }

  function renderControlsToolbar(data) {
    const { escapeHtml } = ps();
    const platforms = (data && data.available_platforms) || [];
    const showPlatformFilter = platforms.length > 1 || Boolean(trendsState.platform);
    const hasActiveFilters = Boolean(
      trendsState.classification ||
        trendsState.q ||
        trendsState.platform ||
        trendsState.rangePreset !== "all"
    );

    const ranges = [
      { code: "all", label: "All" },
      { code: "30d", label: "30d" },
      { code: "7d", label: "7d" },
    ];

    return `
      <div class="toolbar-row" aria-label="Search and sort trends">
        <div class="search-box">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
            <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          <input
            id="tr-search"
            type="search"
            value="${escapeHtml(trendsState.q)}"
            placeholder="Search trends..."
            aria-label="Search trends"
          />
        </div>

        <div class="segmented" role="group" aria-label="Time range">
          ${ranges
            .map(
              (r) => `
                <button
                  type="button"
                  class="seg-btn ${trendsState.rangePreset === r.code ? "active" : ""}"
                  data-tr-range="${escapeHtml(r.code)}"
                  aria-pressed="${trendsState.rangePreset === r.code ? "true" : "false"}"
                >${escapeHtml(r.label)}</button>
              `
            )
            .join("")}
        </div>

        ${
          showPlatformFilter
            ? `
              <select id="tr-platform" aria-label="Filter by platform">
                <option value="">All platforms</option>
                ${platforms
                  .map(
                    (p) => `
                      <option value="${escapeHtml(p)}" ${trendsState.platform === p ? "selected" : ""}>
                        ${escapeHtml(p.charAt(0).toUpperCase() + p.slice(1))}
                      </option>
                    `
                  )
                  .join("")}
              </select>
            `
            : ""
        }

        <select id="tr-sort" aria-label="Sort trends">
          <option value="activity" ${trendsState.sortBy === "activity" ? "selected" : ""}>Most active</option>
          <option value="growth_rate" ${trendsState.sortBy === "growth_rate" ? "selected" : ""}>Biggest change</option>
          <option value="recency" ${trendsState.sortBy === "recency" ? "selected" : ""}>Most recent</option>
        </select>

        <button
          id="tr-clear-filters"
          class="btn btn-ghost btn-sm ${hasActiveFilters ? "" : "hidden"}"
          type="button"
        >Reset</button>
      </div>
    `;
  }

  function buildCardCaption(categoryKey, item) {
    const { formatDate, formatShortDate } = ps();
    const ev = (item.explanation && item.explanation.evidence) || {};

    if (categoryKey === "emerging") {
      const first = ev.first_seen || item.first_seen;
      return first ? `First seen ${formatShortDate(first)}` : "Newly spotted topic";
    }

    if (categoryKey === "trending") {
      const pct =
        item.growth_rate != null && !Number.isNaN(Number(item.growth_rate))
          ? Math.round(Number(item.growth_rate) * 100)
          : null;
      if (item.is_reactivated) {
        return pct != null && pct > 0
          ? `Back after a quiet spell · up ${pct}% vs usual`
          : "Back after a quiet spell";
      }
      return pct != null && pct > 0
        ? `Up ${pct}% vs usual pace`
        : "Growing faster than usual";
    }

    if (categoryKey === "stable") {
      const avg =
        ev.rolling_average ??
        item.rolling_average ??
        ev.baseline_average ??
        item.baseline_average;
      return avg != null && !Number.isNaN(Number(avg))
        ? `Steady around ${fmtNumOrDash(avg, 1)} posts/window`
        : "Steady discussion pace";
    }

    if (categoryKey === "declining") {
      const pct =
        item.growth_rate != null && !Number.isNaN(Number(item.growth_rate))
          ? Math.round(Math.abs(Number(item.growth_rate)) * 100)
          : null;
      const dur = ev.current_status_duration_windows;
      if (pct != null && dur != null && Number(dur) > 0) {
        return `Down ${pct}% over ${dur} recent ${Number(dur) === 1 ? "period" : "periods"}`;
      }
      if (pct != null) {
        return `Down ${pct}% vs usual pace`;
      }
      return "Slowing compared to earlier activity";
    }

    // dormant
    const lastActive = ev.last_active_window || item.last_seen;
    return lastActive ? `Quiet since ${formatDate(lastActive)}` : "Quiet in recent periods";
  }

  function renderTrendCard(categoryKey, item) {
    const { escapeHtml, statusMeta, renderStatusBadge, renderGrowthPill } = ps();
    const { renderSparkline } = charts();
    const statusInfo = statusMeta(item.lifecycle_badge || item.status || categoryKey);
    const sparkSvg =
      typeof renderSparkline === "function"
        ? renderSparkline(item.activity_series || [], statusInfo.color, {
            baseline: item.baseline_average,
          })
        : "";

    const ws = item.window_summary || {};
    const totalVol = item.total_post_count ?? item.post_count ?? 0;
    const displayPosts =
      trendsState.rangePreset !== "all" && ws.total_posts_in_range != null
        ? ws.total_posts_in_range
        : totalVol;

    const caption = buildCardCaption(categoryKey, item);

    return `
      <article
        class="trend-card"
        data-trend-topic-id="${escapeHtml(item.topic_id)}"
        tabindex="0"
        role="button"
        aria-label="Open trend summary for ${escapeHtml(item.topic_name || item.topic_id)}"
      >
        <div class="trend-card-header">
          <h3 class="trend-card-title">${escapeHtml(item.topic_name || item.topic_id)}</h3>
          ${renderStatusBadge(item)}
        </div>

        <div class="trend-card-stats">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <span class="tabular" style="font-size:13.5px;font-weight:600;color:var(--text);">
              ${escapeHtml(String(displayPosts))} ${Number(displayPosts) === 1 ? "post" : "posts"}
            </span>
            ${renderGrowthPill(item.growth_rate)}
          </div>
          <div class="trend-card-spark">${sparkSvg}</div>
        </div>

        <p class="trend-card-caption" style="margin:0;font-size:12.5px;color:var(--text-secondary);line-height:1.45;">
          ${escapeHtml(caption)}
        </p>
      </article>
    `;
  }

  function renderCategorySections(data) {
    const { escapeHtml } = ps();
    const groups = (data && data.groups) || {};

    if (trendsState.classification) {
      const catKey = trendsState.classification;
      const meta = CATEGORY_META[catKey];
      if (!meta) return "";
      const sortedItems = sortTrendItems(groups[catKey] || [], trendsState.sortBy);

      if (!sortedItems.length) {
        return `
          <div class="empty-panel">
            <h3>${escapeHtml(meta.title)}</h3>
            <p>${escapeHtml(meta.emptyText)} ${escapeHtml(meta.meaning)}</p>
            <button type="button" class="btn btn-sm tr-show-all-btn">Show all trends</button>
          </div>
        `;
      }

      return `
        <section class="trend-group-section" data-category="${escapeHtml(catKey)}">
          <div class="trend-group-header">
            <div class="trend-group-title-row">
              <span class="trend-group-dot" style="background:${meta.colorVar};" aria-hidden="true"></span>
              <h2 class="trend-group-title">${escapeHtml(meta.title)}</h2>
              <span class="trend-group-count tabular">${sortedItems.length}</span>
            </div>
            <p class="trend-group-desc">${escapeHtml(meta.meaning)}</p>
          </div>
          <div class="trends-grid">
            ${sortedItems.map((item) => renderTrendCard(catKey, item)).join("")}
          </div>
        </section>
      `;
    }

    const nonEmptyCategories = CATEGORY_ORDER.filter((catKey) => (groups[catKey] || []).length > 0);
    if (!nonEmptyCategories.length) {
      return `
        <div class="empty-panel">
          <h3>No matching trends</h3>
          <p>Try clearing your search or choosing a wider time range.</p>
          <button type="button" class="btn btn-sm tr-reset-empty-btn">Reset filters</button>
        </div>
      `;
    }

    return nonEmptyCategories
      .map((catKey) => {
        const meta = CATEGORY_META[catKey];
        if (!meta) return "";
        const sortedItems = sortTrendItems(groups[catKey] || [], trendsState.sortBy);

        return `
          <section class="trend-group-section" data-category="${escapeHtml(catKey)}">
            <div class="trend-group-header">
              <div class="trend-group-title-row">
                <span class="trend-group-dot" style="background:${meta.colorVar};" aria-hidden="true"></span>
                <h2 class="trend-group-title">${escapeHtml(meta.title)}</h2>
                <span class="trend-group-count tabular">${sortedItems.length}</span>
              </div>
              <p class="trend-group-desc">${escapeHtml(meta.meaning)}</p>
            </div>
            <div class="trends-grid">
              ${sortedItems.map((item) => renderTrendCard(catKey, item)).join("")}
            </div>
          </section>
        `;
      })
      .join("");
  }

  function bindClassificationClicks(container, ctx) {
    container.querySelectorAll("[data-tr-class]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const code = btn.getAttribute("data-tr-class") || "";
        if (!code) {
          trendsState.classification = "";
        } else {
          trendsState.classification = trendsState.classification === code ? "" : code;
        }
        if (trendsState.lastData) {
          updateOverviewDynamicRegions(container, ctx, trendsState.lastData);
        } else {
          renderTrendsOverview(container, ctx);
        }
      });
    });
  }

  function bindTrendCardClicks(root, ctx) {
    root.querySelectorAll("[data-trend-topic-id]").forEach((card) => {
      const open = () => {
        const tid = card.getAttribute("data-trend-topic-id");
        if (tid && ctx && typeof ctx.openTrendDetail === "function") {
          ctx.openTrendDetail(tid);
        }
      };
      card.addEventListener("click", open);
      card.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          open();
        }
      });
    });
  }

  function updateOverviewDynamicRegions(container, ctx, data) {
    const filterBarWrap = container.querySelector("#tr-filter-bar-wrap");
    const sectionsWrap = container.querySelector("#tr-sections-wrap");

    if (filterBarWrap) {
      filterBarWrap.innerHTML = renderClassificationBar(data);
      bindClassificationClicks(container, ctx);
    }

    if (sectionsWrap) {
      sectionsWrap.innerHTML = renderCategorySections(data);
      bindTrendCardClicks(sectionsWrap, ctx);

      const showAllBtn = sectionsWrap.querySelector(".tr-show-all-btn");
      if (showAllBtn) {
        showAllBtn.addEventListener("click", () => {
          trendsState.classification = "";
          if (trendsState.lastData) {
            updateOverviewDynamicRegions(container, ctx, trendsState.lastData);
          }
        });
      }

      const resetEmptyBtn = sectionsWrap.querySelector(".tr-reset-empty-btn");
      if (resetEmptyBtn) {
        resetEmptyBtn.addEventListener("click", () => {
          trendsState.classification = "";
          trendsState.rangePreset = "all";
          trendsState.platform = "";
          trendsState.q = "";
          renderTrendsOverview(container, ctx);
        });
      }
    }

    container.querySelectorAll("[data-tr-range]").forEach((btn) => {
      const code = btn.getAttribute("data-tr-range");
      const active = trendsState.rangePreset === code;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });

    const clearBtn = container.querySelector("#tr-clear-filters");
    if (clearBtn) {
      const hasActiveFilters = Boolean(
        trendsState.classification ||
          trendsState.q ||
          trendsState.platform ||
          trendsState.rangePreset !== "all"
      );
      clearBtn.classList.toggle("hidden", !hasActiveFilters);
    }
  }

  async function renderTrendsOverview(container, ctx) {
    const seq = ++trendsState.fetchSeq;
    const data = await fetchTrendsOverviewData();
    if (seq !== trendsState.fetchSeq) return;

    container.innerHTML = `
      <div class="section-intro">
        <div>
          <h2 class="section-heading">Trends</h2>
          <p class="section-desc">How discussion topics are moving compared to their usual pace.</p>
        </div>
      </div>

      <div id="tr-filter-bar-wrap">${renderClassificationBar(data)}</div>
      <div id="tr-toolbar-wrap">${renderControlsToolbar(data)}</div>
      <div id="tr-sections-wrap">${renderCategorySections(data)}</div>
    `;

    updateOverviewDynamicRegions(container, ctx, data);

    // Debounced search (preserves input focus)
    const searchInput = container.querySelector("#tr-search");
    let searchTimer = null;
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        clearTimeout(searchTimer);
        searchTimer = setTimeout(async () => {
          trendsState.q = searchInput.value.trim();
          const fSeq = ++trendsState.fetchSeq;
          try {
            const nextData = await fetchTrendsOverviewData();
            if (fSeq !== trendsState.fetchSeq) return;
            updateOverviewDynamicRegions(container, ctx, nextData);
          } catch (err) {
            if (fSeq !== trendsState.fetchSeq) return;
            renderInlineFetchError(container.querySelector("#tr-sections-wrap"), err, () =>
              renderTrendsOverview(container, ctx)
            );
          }
        }, 240);
      });
    }

    // Time-range toggle (All, 30d, 7d)
    container.querySelectorAll("[data-tr-range]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const nextRange = btn.getAttribute("data-tr-range") || "all";
        if (nextRange === trendsState.rangePreset) return;
        trendsState.rangePreset = nextRange;
        const fSeq = ++trendsState.fetchSeq;
        try {
          const nextData = await fetchTrendsOverviewData();
          if (fSeq !== trendsState.fetchSeq) return;
          updateOverviewDynamicRegions(container, ctx, nextData);
        } catch (err) {
          if (fSeq !== trendsState.fetchSeq) return;
          renderInlineFetchError(container.querySelector("#tr-sections-wrap"), err, () =>
            renderTrendsOverview(container, ctx)
          );
        }
      });
    });

    // Optional platform filter (when >1 platform)
    const platSel = container.querySelector("#tr-platform");
    if (platSel) {
      platSel.addEventListener("change", async () => {
        trendsState.platform = platSel.value;
        const fSeq = ++trendsState.fetchSeq;
        try {
          const nextData = await fetchTrendsOverviewData();
          if (fSeq !== trendsState.fetchSeq) return;
          updateOverviewDynamicRegions(container, ctx, nextData);
        } catch (err) {
          if (fSeq !== trendsState.fetchSeq) return;
          renderInlineFetchError(container.querySelector("#tr-sections-wrap"), err, () =>
            renderTrendsOverview(container, ctx)
          );
        }
      });
    }

    // Sort select
    const sortSel = container.querySelector("#tr-sort");
    if (sortSel) {
      sortSel.addEventListener("change", () => {
        trendsState.sortBy = sortSel.value;
        if (trendsState.lastData) {
          updateOverviewDynamicRegions(container, ctx, trendsState.lastData);
        }
      });
    }

    // Reset button
    const clearBtn = container.querySelector("#tr-clear-filters");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        trendsState.classification = "";
        trendsState.rangePreset = "all";
        trendsState.platform = "";
        trendsState.q = "";
        renderTrendsOverview(container, ctx);
      });
    }
  }

  // ====================================================================
  // 2. Trend Detail View (Plain-English Summary + Clean Activity Chart)
  // ====================================================================

  async function fetchTrendDetailData(topicId) {
    const { ApiClient } = ps();
    if (detailState.rangePreset !== "all" && !detailState.datasetMaxTimestamp) {
      const probe = await ApiClient.getTrendDetail(topicId, {});
      if (probe && probe.dataset_max_timestamp) {
        detailState.datasetMaxTimestamp = probe.dataset_max_timestamp;
      } else {
        detailState.lastDetail = probe;
        return probe;
      }
    }

    const range = computeRangeDates(detailState.datasetMaxTimestamp, detailState.rangePreset);
    const detail = await ApiClient.getTrendDetail(topicId, {
      start_date: range.start_date,
      end_date: range.end_date,
    });
    if (detail && detail.dataset_max_timestamp) {
      detailState.datasetMaxTimestamp = detail.dataset_max_timestamp;
    }
    detailState.lastDetail = detail;
    return detail;
  }

  function getPlainStatusMeaning(detail) {
    const rawKey = String(detail.lifecycle_badge || detail.status || "stable").toLowerCase();
    if (PLAIN_STATUS_MEANINGS[rawKey]) return PLAIN_STATUS_MEANINGS[rawKey];
    const statusKey = String(detail.status || "stable").toLowerCase();
    return PLAIN_STATUS_MEANINGS[statusKey] || PLAIN_STATUS_MEANINGS.stable;
  }

  function buildPlainEnglishExplanation(detail, ev) {
    const { formatDate } = ps();
    const status = String(detail.status || "stable").toLowerCase();
    const isReactivated = Boolean(
      ev.is_reactivated != null ? ev.is_reactivated : detail.is_reactivated
    );
    const roll = ev.rolling_average != null ? Number(ev.rolling_average) : null;
    const base = ev.baseline_average != null ? Number(ev.baseline_average) : null;
    const gr = ev.growth_rate != null ? Number(ev.growth_rate) : null;
    const total = ev.total_post_count ?? detail.total_post_count ?? detail.post_count ?? null;
    const inactive = ev.trailing_inactive_windows != null ? Number(ev.trailing_inactive_windows) : null;
    const lastActive = ev.last_active_window || ev.last_seen || detail.last_seen;
    const firstSeen = ev.first_seen || detail.first_seen;
    const dur = ev.current_status_duration_windows != null ? Number(ev.current_status_duration_windows) : null;

    if (status === "emerging") {
      const parts = [];
      if (firstSeen) parts.push(`First spotted on ${formatDate(firstSeen)},`);
      if (total != null) {
        parts.push(
          `this topic has gathered ${total} ${total === 1 ? "post" : "posts"}${
            roll != null ? `, averaging ${roll.toFixed(1)} posts per period recently.` : "."
          }`
        );
      } else if (roll != null) {
        parts.push(`recent activity is averaging ${roll.toFixed(1)} posts per period.`);
      }
      return parts.join(" ") || "This topic appeared recently and is gaining steady discussion.";
    }

    if (status === "trending") {
      const pct = gr != null ? Math.round(Math.abs(gr) * 100) : null;
      if (isReactivated) {
        const pacePart =
          roll != null && base != null
            ? `discussion picked back up to ${roll.toFixed(1)} posts per period compared to a usual pace of ${base.toFixed(1)}${
                pct != null ? ` (${gr >= 0 ? "+" : "-"}${pct}%)` : ""
              }.`
            : "discussion has picked back up strongly.";
        const totalPart = total != null ? ` Overall, ${total} posts have been recorded.` : "";
        return `After a quiet spell, ${pacePart}${totalPart}`;
      }

      if (roll != null && base != null) {
        const pctClause = pct != null ? `, which is ${pct}% above its usual pace of ${base.toFixed(1)} posts per period` : ` compared to a usual pace of ${base.toFixed(1)}`;
        const durClause =
          dur != null && dur > 1
            ? ` This elevated pace has continued across ${dur} recent periods.`
            : total != null
            ? ` It has ${total} posts in total.`
            : "";
        return `Recent activity is averaging ${roll.toFixed(1)} posts per period${pctClause}.${durClause}`;
      }
      return "Recent activity is running noticeably above this topic's usual pace.";
    }

    if (status === "declining") {
      const pct = gr != null ? Math.round(Math.abs(gr) * 100) : null;
      const durClause =
        dur != null && dur > 0
          ? ` over ${dur} recent ${dur === 1 ? "period" : "periods"}`
          : "";
      if (roll != null && base != null) {
        const dropClause = pct != null ? `, down ${pct}%` : "";
        const totalClause = total != null ? ` (${total} total posts overall).` : ".";
        return `Recent activity has slowed to ${roll.toFixed(1)} posts per period${dropClause} from its usual pace of ${base.toFixed(1)}${durClause}${totalClause}`;
      }
      return `Discussion has slowed down${pct != null ? ` by ${pct}%` : ""}${durClause} compared to earlier activity.`;
    }

    if (status === "dormant") {
      const quietLead =
        inactive != null && inactive > 0
          ? `There have been no new posts across the last ${inactive} ${inactive === 1 ? "period" : "periods"}.`
          : "There have been no new posts in the most recent period.";
      const lastPart = lastActive ? ` This topic was last active on ${formatDate(lastActive)}` : "";
      const totalPart =
        total != null
          ? lastPart
            ? ` and has ${total} total posts.`
            : ` It has ${total} total posts.`
          : lastPart
          ? "."
          : "";
      return `${quietLead}${lastPart}${totalPart}`;
    }

    // stable
    if (roll != null && base != null) {
      const totalLead = total != null ? `Across ${total} total posts, recent` : "Recent";
      return `${totalLead} activity is averaging ${roll.toFixed(1)} posts per period compared to a usual pace of ${base.toFixed(1)}. Because recent variation remains within its normal range, it is classified as stable.`;
    }
    return total != null
      ? `Across ${total} total posts, discussion has continued within its normal range.`
      : "Discussion has continued at a steady pace within its normal range.";
  }

  function renderSummaryStrip(detail, ev) {
    const { escapeHtml, formatDate, formatShortDate } = ps();
    const totalPosts = ev.total_post_count ?? detail.total_post_count ?? detail.post_count;
    const rollAvg = ev.rolling_average ?? detail.rolling_average;
    const baseAvg = ev.baseline_average ?? detail.baseline_average;
    const growthRate = ev.growth_rate ?? detail.growth_rate;
    const lastActive = ev.last_active_window || ev.last_seen || detail.last_seen;
    const firstSeen = ev.first_seen || detail.first_seen;
    const inactive = ev.trailing_inactive_windows;
    const isDormant = String(detail.status || "").toLowerCase() === "dormant";

    const cells = [
      {
        label: "Total Posts",
        value: totalPosts != null ? String(totalPosts) : "—",
        sub: firstSeen ? `Since ${formatShortDate(firstSeen)}` : "",
      },
      {
        label: "Recent Pace",
        value: rollAvg != null ? `${fmtNumOrDash(rollAvg, 1)} / period` : "—",
        sub: baseAvg != null ? `Usual: ${fmtNumOrDash(baseAvg, 1)} / period` : "",
      },
      {
        label: "Change vs Usual",
        value: fmtPctOrDash(growthRate, 0),
        sub: "Compared to usual pace",
      },
      {
        label: "Last Active",
        value: lastActive ? formatDate(lastActive) : "—",
        sub:
          isDormant && inactive != null && Number(inactive) > 0
            ? `${inactive} quiet ${Number(inactive) === 1 ? "period" : "periods"}`
            : "",
      },
    ];

    return `
      <div class="minimal-stat-strip">
        ${cells
          .map(
            (c) => `
              <div class="minimal-stat-cell">
                <div class="minimal-stat-label">${escapeHtml(c.label)}</div>
                <div class="minimal-stat-value tabular">${escapeHtml(c.value)}</div>
                ${c.sub ? `<div class="minimal-stat-sub">${escapeHtml(c.sub)}</div>` : ""}
              </div>
            `
          )
          .join("")}
      </div>
    `;
  }

  function renderDetailChartSection(container, detail) {
    const { statusMeta } = ps();
    const ev = (detail.explanation && detail.explanation.evidence) || {};
    const activitySeries = detail.activity_series || [];
    const ws = detail.window_summary || {};

    const parts = [];
    if (ws.total_posts_in_range != null && ws.window_count != null) {
      parts.push(
        `${ws.total_posts_in_range} ${Number(ws.total_posts_in_range) === 1 ? "post" : "posts"} across ${ws.window_count} ${Number(ws.window_count) === 1 ? "period" : "periods"}`
      );
    }
    if (ws.avg_posts_per_window != null) {
      parts.push(`avg ${fmtNumOrDash(ws.avg_posts_per_window, 1)}/period`);
    }

    const subtitleEl = container.querySelector("#trd-range-summary");
    if (subtitleEl) {
      subtitleEl.textContent = parts.join(" · ") || "Posts across time";
    }

    const chartEl = container.querySelector("#trd-activity-chart");
    if (chartEl) {
      const statusInfo = statusMeta(detail.lifecycle_badge || detail.status || "stable");
      const { renderMinimalActivityChart, renderTopicHistoryChart } = charts();
      if (typeof renderMinimalActivityChart === "function") {
        renderMinimalActivityChart(activitySeries, chartEl, {
          color: statusInfo.color,
          baseline: ev.baseline_average,
        });
      } else if (typeof renderTopicHistoryChart === "function") {
        renderTopicHistoryChart(activitySeries, chartEl, { mode: "overview" });
      }
    }

    container.querySelectorAll("[data-trd-range]").forEach((btn) => {
      const code = btn.getAttribute("data-trd-range");
      const active = detailState.rangePreset === code;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  async function renderTrendDetail(container, ctx, topicId) {
    if (detailState.topicId !== topicId) {
      detailState.topicId = topicId;
      detailState.rangePreset = "all";
      detailState.datasetMaxTimestamp = null;
    }

    const seq = ++detailState.fetchSeq;
    const detail = await fetchTrendDetailData(topicId);
    if (seq !== detailState.fetchSeq) return;

    const { escapeHtml, formatDate, statusMeta, renderStatusBadge } = ps();
    const explanation = detail.explanation || {};
    const ev = explanation.evidence || {};
    const statusLabel = statusMeta(detail.lifecycle_badge || detail.status || "stable").label;
    const plainMeaning = getPlainStatusMeaning(detail);
    const plainSummary = buildPlainEnglishExplanation(detail, ev);
    const updatedDate = detail.evaluated_at || detail.last_seen;

    container.innerHTML = `
      <div class="back-bar">
        <button id="trd-back-trends" class="back-link" type="button">&larr; Trends</button>
        <button id="trd-open-topic" class="btn btn-primary btn-sm" type="button">Read posts &rarr;</button>
      </div>

      <section class="trend-hero">
        <div class="trend-hero-top">
          <div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
              ${renderStatusBadge(detail)}
              ${
                updatedDate
                  ? `<span style="font-size:12px;color:var(--text-muted);">Updated ${escapeHtml(formatDate(updatedDate))}</span>`
                  : ""
              }
            </div>
            <h2 class="topic-hero-title">${escapeHtml(detail.topic_name || detail.topic_id)}</h2>
          </div>
        </div>
        <p class="trend-definition">${escapeHtml(plainMeaning)}</p>
      </section>

      <section class="minimal-explanation-box" aria-label="Classification explanation">
        <div style="font-size:13.5px;font-weight:700;color:var(--text);">
          Why it's classified as ${escapeHtml(statusLabel)}
        </div>
        <p class="reasoning-summary">${escapeHtml(plainSummary)}</p>
      </section>

      ${renderSummaryStrip(detail, ev)}

      <section class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Activity over time</h3>
            <p class="card-subtitle" id="trd-range-summary"></p>
          </div>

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
                    class="seg-btn ${detailState.rangePreset === r.code ? "active" : ""}"
                    data-trd-range="${escapeHtml(r.code)}"
                    aria-pressed="${detailState.rangePreset === r.code ? "true" : "false"}"
                  >${escapeHtml(r.label)}</button>
                `
              )
              .join("")}
          </div>
        </div>

        <div id="trd-activity-chart" class="svg-chart-wrap"></div>
      </section>

      <footer class="minimal-tech-footer">
        <span>Want Z-scores, CUSUM change-points, and window-by-window logs?</span>
        <button id="trd-open-technical" class="btn btn-sm" type="button">Open Technical Breakdown &rarr;</button>
      </footer>
    `;

    renderDetailChartSection(container, detail);

    const backBtn = container.querySelector("#trd-back-trends");
    if (backBtn) {
      backBtn.addEventListener("click", () => {
        if (ctx && typeof ctx.goBackToTrends === "function") ctx.goBackToTrends();
        else if (ctx && typeof ctx.navigate === "function") ctx.navigate("trends");
      });
    }

    const topicBtn = container.querySelector("#trd-open-topic");
    if (topicBtn) {
      topicBtn.addEventListener("click", () => {
        if (ctx && typeof ctx.openTopicDetail === "function") ctx.openTopicDetail(topicId);
      });
    }

    const techBtn = container.querySelector("#trd-open-technical");
    if (techBtn) {
      techBtn.addEventListener("click", () => {
        if (ctx && typeof ctx.openTechnicalTrend === "function") {
          ctx.openTechnicalTrend(topicId);
        } else if (ctx && typeof ctx.navigate === "function") {
          ctx.navigate("technical", "trends");
        }
      });
    }

    container.querySelectorAll("[data-trd-range]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const nextRange = btn.getAttribute("data-trd-range") || "all";
        if (nextRange === detailState.rangePreset) return;
        detailState.rangePreset = nextRange;
        const fSeq = ++detailState.fetchSeq;
        try {
          const nextDetail = await fetchTrendDetailData(topicId);
          if (fSeq !== detailState.fetchSeq) return;
          renderDetailChartSection(container, nextDetail);
        } catch (err) {
          if (fSeq !== detailState.fetchSeq) return;
          renderInlineFetchError(container.querySelector("#trd-activity-chart"), err, () =>
            renderTrendDetail(container, ctx, topicId)
          );
        }
      });
    });
  }

  global.PSTrends = {
    renderTrendsOverview,
    renderTrendDetail,
  };
})(window);
