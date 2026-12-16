/* PulseStream — Topics Overview & Topic Detail (User Mode) */
(function (global) {
  "use strict";

  const PS = global.PS || {};

  const {
    escapeHtml,
    formatDate,
    formatShortDate,
    statusMeta,
    renderStatusBadge,
    ApiClient,
  } = PS;

  const POSTS_PAGE_SIZE = 15;

  function formatPlatformLabel(plat) {
    const raw = String(plat || "unknown").trim();
    const lower = raw.toLowerCase();
    if (lower === "youtube") return "YouTube";
    if (lower === "reddit") return "Reddit";
    if (lower === "x" || lower === "twitter") return lower === "x" ? "X" : "Twitter";
    return raw.charAt(0).toUpperCase() + raw.slice(1);
  }

  function formatInt(val) {
    const n = Number(val);
    if (val == null || Number.isNaN(n)) return "0";
    return Math.round(n).toLocaleString("en-US");
  }

  function isSafeHttpUrl(url) {
    if (typeof url !== "string") return false;
    return /^https?:\/\//i.test(url.trim());
  }

  function renderSparklineSafe(series, color) {
    const charts = global.PSCharts || {};
    if (typeof charts.renderSparkline !== "function") return "";
    return charts.renderSparkline(series || [], color);
  }

  function renderActivityChartSafe(windows, container, color) {
    if (!container) return;
    const charts = global.PSCharts || {};
    if (typeof charts.renderMinimalActivityChart === "function") {
      charts.renderMinimalActivityChart(windows, container, { color });
    } else if (typeof charts.renderTopicHistoryChart === "function") {
      charts.renderTopicHistoryChart(windows, container, { mode: "overview" });
    }
  }

  // Persistent state for Topics Overview across navigation/theme re-renders
  const overviewState = {
    q: "",
    status: "",
    sort_by: "post_count",
    order: "desc",
    reqSeq: 0,
  };

  // State for Topic Detail (reset when switching to a different topicId)
  const detailState = {
    topicId: null,
    historyRange: "all", // "all" | "30d" | "7d"
    q: "",
    sort_by: "timestamp",
    order: "desc",
    page: 1,
    postsReqSeq: 0,
  };

  function bindTopicNavigation(root, onOpenTopic) {
    if (!root || typeof onOpenTopic !== "function") return;
    root.querySelectorAll("[data-topic-id]").forEach((el) => {
      const open = (ev) => {
        const interactive = ev && ev.target ? ev.target.closest("a, button, input, select") : null;
        if (interactive && interactive !== el) return;
        const tid = el.getAttribute("data-topic-id");
        if (tid) onOpenTopic(tid);
      };
      el.addEventListener("click", open);
      if (el.tagName !== "BUTTON" && el.tagName !== "A") {
        el.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            const interactive = ev.target ? ev.target.closest("a, button, input, select") : null;
            if (interactive && interactive !== el) return;
            ev.preventDefault();
            open(ev);
          }
        });
      }
    });
  }

  // =========================================================================
  // 1. Topics Overview
  // =========================================================================

  function renderTopicCard(topic) {
    const statusInfo = statusMeta(topic.lifecycle_badge || topic.current_status);
    const sparkSvg = renderSparklineSafe(topic.activity_sparkline || [], statusInfo.color);
    const totalPosts = topic.post_count ?? topic.total_post_count ?? 0;

    const kwChips = (topic.keywords || [])
      .slice(0, 3)
      .map((k) => `<span class="keyword-tag">${escapeHtml(k)}</span>`)
      .join("");

    const activeShort = formatShortDate(topic.last_seen);
    const activeFull = formatDate(topic.last_seen);

    return `
      <article class="topic-card" data-topic-id="${escapeHtml(topic.topic_id)}" tabindex="0" role="button" aria-label="Open topic ${escapeHtml(
        topic.topic_name || topic.topic_id
      )}">
        <div class="topic-card-top">
          <h3 class="topic-card-title">${escapeHtml(topic.topic_name || topic.topic_id)}</h3>
          ${renderStatusBadge(topic)}
        </div>
        <p class="topic-card-desc">${escapeHtml(topic.description || "No description available.")}</p>
        ${kwChips ? `<div class="topic-card-keywords">${kwChips}</div>` : ""}
        <div class="topic-card-foot" style="margin-top:auto;padding-top:8px;border-top:1px solid var(--border);">
          <span class="tabular" title="${escapeHtml(activeFull)}">${formatInt(totalPosts)} ${
            Number(totalPosts) === 1 ? "post" : "posts"
          } · Active ${escapeHtml(activeShort)}</span>
          <span aria-hidden="true">${sparkSvg}</span>
        </div>
      </article>
    `;
  }

  function renderTopicsResults(resultsEl, topics, ctx, onResetFilters) {
    if (!resultsEl) return;
    if (!topics.length) {
      const hasFilters = Boolean(overviewState.q || overviewState.status);
      resultsEl.innerHTML = `
        <div class="empty-panel">
          <h3>No topics found</h3>
          <p>${
            hasFilters
              ? "Try broadening your search or clearing the active filter."
              : "No topics are available in the current dataset."
          }</p>
          ${
            hasFilters
              ? `<button id="topics-empty-reset" class="btn btn-sm" type="button">Reset filters</button>`
              : ""
          }
        </div>
      `;
      const resetBtn = resultsEl.querySelector("#topics-empty-reset");
      if (resetBtn) resetBtn.addEventListener("click", onResetFilters);
      return;
    }

    resultsEl.innerHTML = `<div class="topics-grid">${topics.map(renderTopicCard).join("")}</div>`;
    bindTopicNavigation(resultsEl, ctx.openTopicDetail);
  }

  function syncOverviewToolbarControls(root) {
    if (!root) return;
    const searchInput = root.querySelector("#topics-search");
    if (searchInput && searchInput.value !== overviewState.q) {
      searchInput.value = overviewState.q;
    }
    const sortSel = root.querySelector("#topics-sort");
    if (sortSel) {
      sortSel.value = `${overviewState.sort_by}:${overviewState.order}`;
    }
    root.querySelectorAll("[data-topic-status]").forEach((btn) => {
      const active = btn.getAttribute("data-topic-status") === overviewState.status;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  async function refreshTopicsOnly(root, ctx) {
    const resultsEl = root.querySelector("#topics-results");
    const countEl = root.querySelector("#topics-count-label");
    if (!resultsEl) return;

    const seq = ++overviewState.reqSeq;
    resultsEl.style.opacity = "0.6";
    resultsEl.setAttribute("aria-busy", "true");

    try {
      const res = await ApiClient.getTopics({
        q: overviewState.q,
        status: overviewState.status,
        sort_by: overviewState.sort_by,
        order: overviewState.order,
      });
      if (seq !== overviewState.reqSeq) return;

      const topics = res.topics || [];
      if (countEl) {
        countEl.textContent = `${topics.length} ${topics.length === 1 ? "topic" : "topics"}`;
      }
      renderTopicsResults(resultsEl, topics, ctx, () => resetOverviewFilters(root, ctx));
    } catch (err) {
      if (seq !== overviewState.reqSeq) return;
      resultsEl.innerHTML = `
        <div class="empty-panel">
          <h3>Failed to load topics</h3>
          <p>${escapeHtml(err && err.message ? err.message : "Unable to retrieve topics.")}</p>
          <button id="topics-retry-inline" class="btn btn-primary btn-sm" type="button">Retry</button>
        </div>
      `;
      const retry = resultsEl.querySelector("#topics-retry-inline");
      if (retry) retry.addEventListener("click", () => refreshTopicsOnly(root, ctx));
    } finally {
      if (seq === overviewState.reqSeq) {
        resultsEl.style.opacity = "1";
        resultsEl.removeAttribute("aria-busy");
      }
    }
  }

  function resetOverviewFilters(root, ctx) {
    overviewState.q = "";
    overviewState.status = "";
    syncOverviewToolbarControls(root);
    refreshTopicsOnly(root, ctx);
  }

  async function renderTopicsOverview(container, ctx) {
    const seq = ++overviewState.reqSeq;
    let overview;
    let topicsRes;
    try {
      [overview, topicsRes] = await Promise.all([
        ApiClient.getOverviewMetrics().catch(() => null),
        ApiClient.getTopics({
          q: overviewState.q,
          status: overviewState.status,
          sort_by: overviewState.sort_by,
          order: overviewState.order,
        }),
      ]);
    } catch (err) {
      if (seq !== overviewState.reqSeq) return;
      container.innerHTML = `
        <div class="empty-panel">
          <h3>Could not load topics</h3>
          <p>${escapeHtml(err && err.message ? err.message : "Unexpected error fetching topic data.")}</p>
          <button id="topics-err-retry" class="btn btn-primary btn-sm" type="button">Retry</button>
        </div>
      `;
      const retry = container.querySelector("#topics-err-retry");
      if (retry) retry.addEventListener("click", () => renderTopicsOverview(container, ctx));
      return;
    }

    if (seq !== overviewState.reqSeq) return;

    const topics = topicsRes.topics || [];
    const summary = (overview && overview.summary) || {};
    const statusCounts = summary.status_counts || {};
    const totalTopicsCount = summary.total_topics ?? topics.length;

    const statusOptions = [
      { code: "", label: "All", count: totalTopicsCount },
      { code: "emerging", label: "Emerging", count: statusCounts.emerging || 0 },
      { code: "trending", label: "Trending", count: statusCounts.trending || 0 },
      { code: "stable", label: "Stable", count: statusCounts.stable || 0 },
      { code: "declining", label: "Declining", count: statusCounts.declining || 0 },
      { code: "dormant", label: "Dormant", count: statusCounts.dormant || 0 },
    ].filter((s) => s.code === "" || Number(s.count) > 0 || overviewState.status === s.code);

    const sortValue = `${overviewState.sort_by}:${overviewState.order}`;

    container.innerHTML = `
      <div data-topics-overview-root="1" style="display:flex;flex-direction:column;gap:18px;">
        <header class="section-intro">
          <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;">
            <h1 class="section-heading">Topics</h1>
            <span id="topics-count-label" class="tabular" style="font-size:13px;color:var(--text-muted);">${topics.length} ${
              topics.length === 1 ? "topic" : "topics"
            }</span>
          </div>
        </header>

        <section class="minimal-filter-bar filter-toolbar" aria-label="Filter and sort topics">
          <div class="toolbar-row">
            <div class="search-box" style="min-width:200px;flex:1 1 220px;">
              <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
              </svg>
              <input id="topics-search" type="search" value="${escapeHtml(overviewState.q)}" placeholder="Search topics..." aria-label="Search topics" />
            </div>

            <select id="topics-sort" aria-label="Sort topics">
              <option value="post_count:desc" ${sortValue === "post_count:desc" ? "selected" : ""}>Most discussed</option>
              <option value="last_seen:desc" ${sortValue === "last_seen:desc" ? "selected" : ""}>Recently active</option>
              <option value="topic_name:asc" ${sortValue === "topic_name:asc" ? "selected" : ""}>Alphabetical</option>
            </select>

            <div class="filter-pills" role="group" aria-label="Filter by topic status">
              ${statusOptions
                .map((s) => {
                  const active = overviewState.status === s.code;
                  return `<button class="filter-pill ${active ? "active" : ""}" data-topic-status="${escapeHtml(
                    s.code
                  )}" type="button" aria-pressed="${active}">${escapeHtml(s.label)}</button>`;
                })
                .join("")}
            </div>
          </div>
        </section>

        <div id="topics-results"></div>
      </div>
    `;

    const root = container.querySelector("[data-topics-overview-root]");
    const resultsEl = container.querySelector("#topics-results");
    renderTopicsResults(resultsEl, topics, ctx, () => resetOverviewFilters(root, ctx));

    const searchInput = root.querySelector("#topics-search");
    let debounceTimer = null;
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
          overviewState.q = searchInput.value.trim();
          refreshTopicsOnly(root, ctx);
        }, 220);
      });
    }

    const sortSel = root.querySelector("#topics-sort");
    if (sortSel) {
      sortSel.addEventListener("change", () => {
        const [sb, ord] = String(sortSel.value || "post_count:desc").split(":");
        overviewState.sort_by = sb || "post_count";
        overviewState.order = ord || "desc";
        refreshTopicsOnly(root, ctx);
      });
    }

    root.querySelectorAll("[data-topic-status]").forEach((btn) => {
      btn.addEventListener("click", () => {
        overviewState.status = btn.getAttribute("data-topic-status") || "";
        syncOverviewToolbarControls(root);
        refreshTopicsOnly(root, ctx);
      });
    });
  }

  // =========================================================================
  // 2. Topic Detail View
  // =========================================================================

  function filterWindowsByRange(windows, rangePreset, fallbackLastSeen) {
    const list = Array.isArray(windows) ? windows : [];
    if (!list.length || rangePreset === "all") return list;

    const hoursMap = { "7d": 24 * 7, "30d": 24 * 30 };
    const hours = hoursMap[rangePreset];
    if (!hours) return list;

    const times = list
      .map((w) => new Date(w.time_window).getTime())
      .filter((t) => !Number.isNaN(t));
    const maxTime = times.length
      ? Math.max(...times)
      : fallbackLastSeen
      ? new Date(fallbackLastSeen).getTime()
      : NaN;
    if (Number.isNaN(maxTime)) return list;

    const cutoff = maxTime - hours * 3600 * 1000;
    return list.filter((w) => {
      const t = new Date(w.time_window).getTime();
      return !Number.isNaN(t) && t >= cutoff;
    });
  }

  function renderPostCard(post) {
    const meta = post.metadata || {};
    const platform = formatPlatformLabel(post.platform || "reddit");
    const subredditRaw = post.subreddit || meta.subreddit || "";
    const subreddit = subredditRaw ? `r/${String(subredditRaw).replace(/^r\//i, "")}` : "";
    const rawEng =
      post.engagement != null
        ? post.engagement
        : meta.engagement != null
        ? meta.engagement
        : null;
    const engagementNum = rawEng != null ? Number(rawEng) : 0;
    const showEngagement = Number.isFinite(engagementNum) && engagementNum > 0;
    const text = post.raw_text || post.clean_text || "";
    const hasSafeUrl = isSafeHttpUrl(post.post_url);

    const metaParts = [platform, subreddit, formatDate(post.timestamp)].filter(Boolean);

    return `
      <article class="minimal-post-card post-card">
        <p class="post-card-text">${escapeHtml(text)}</p>
        <div class="post-card-meta">
          <div class="post-card-badges">
            <span>${escapeHtml(metaParts.join(" · "))}</span>
            ${
              showEngagement
                ? `<span class="post-engagement-chip tabular">${formatInt(engagementNum)} engagement</span>`
                : ""
            }
          </div>
          ${
            hasSafeUrl
              ? `<a href="${escapeHtml(post.post_url.trim())}" target="_blank" rel="noopener noreferrer" class="post-ext-link">Open &nearr;</a>`
              : ""
          }
        </div>
      </article>
    `;
  }

  function formatPostsCountSummary(postsRes) {
    const total = Number(postsRes.total || 0);
    const totalUnfiltered = Number(postsRes.total_unfiltered ?? total);
    const isFiltered = Boolean(detailState.q);

    if (total === 0) {
      if (isFiltered && totalUnfiltered > 0) {
        return `0 matching of ${formatInt(totalUnfiltered)} posts`;
      }
      return "0 posts";
    }

    if (isFiltered || total !== totalUnfiltered) {
      return `${formatInt(total)} matching of ${formatInt(totalUnfiltered)} posts`;
    }
    return `${formatInt(total)} ${total === 1 ? "post" : "posts"}`;
  }

  function renderPostsFeedBody(feedBodyEl, postsRes, onResetPostFilters, onPageChange) {
    if (!feedBodyEl) return;
    const posts = postsRes.posts || [];
    const total = Number(postsRes.total || 0);
    const page = Number(postsRes.page || 1);
    const totalPages = Math.max(1, Number(postsRes.total_pages || 1));
    const isFiltered = Boolean(detailState.q);

    if (!posts.length) {
      feedBodyEl.innerHTML = `
        <div class="empty-panel">
          <h3>${isFiltered ? "No matching posts" : "No posts available"}</h3>
          <p>${
            isFiltered
              ? "Try a different keyword or clear the search filter."
              : "No posts are linked to this topic yet."
          }</p>
          ${
            isFiltered
              ? `<button id="td-posts-empty-reset" class="btn btn-sm" type="button">Clear search</button>`
              : ""
          }
        </div>
      `;
      const resetBtn = feedBodyEl.querySelector("#td-posts-empty-reset");
      if (resetBtn) resetBtn.addEventListener("click", onResetPostFilters);
      return;
    }

    feedBodyEl.innerHTML = `
      <div class="post-feed">
        ${posts.map(renderPostCard).join("")}
      </div>
      ${
        total > 0
          ? `<div class="pagination-bar" style="margin-top:12px;justify-content:center;gap:12px;">
               <button id="td-posts-prev" class="btn btn-sm" type="button" ${page <= 1 ? "disabled" : ""}>Previous</button>
               <span class="tabular" style="font-size:12.5px;color:var(--text-secondary);">Page ${page} of ${totalPages}</span>
               <button id="td-posts-next" class="btn btn-sm" type="button" ${page >= totalPages ? "disabled" : ""}>Next</button>
             </div>`
          : ""
      }
    `;

    const prevBtn = feedBodyEl.querySelector("#td-posts-prev");
    const nextBtn = feedBodyEl.querySelector("#td-posts-next");
    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        if (page > 1) onPageChange(page - 1);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        if (page < totalPages) onPageChange(page + 1);
      });
    }
  }

  function syncTopicDetailPostControls(root) {
    if (!root) return;
    const searchInput = root.querySelector("#td-posts-search");
    if (searchInput && searchInput.value !== detailState.q) {
      searchInput.value = detailState.q;
    }
    const sortSel = root.querySelector("#td-posts-sort");
    if (sortSel) sortSel.value = `${detailState.sort_by}:${detailState.order}`;

    const activeQ = detailState.q.trim().toLowerCase();
    root.querySelectorAll("[data-topic-keyword]").forEach((btn) => {
      const kw = (btn.getAttribute("data-topic-keyword") || "").toLowerCase();
      const matched = Boolean(activeQ && activeQ === kw);
      btn.classList.toggle("active", matched);
      btn.setAttribute("aria-pressed", String(matched));
    });
  }

  async function refreshTopicPostsOnly(root, topicId) {
    const feedBodyEl = root.querySelector("#td-posts-feed-body");
    const countLabel = root.querySelector("#td-posts-count-label");
    if (!feedBodyEl) return;

    const seq = ++detailState.postsReqSeq;
    feedBodyEl.style.opacity = "0.6";
    feedBodyEl.setAttribute("aria-busy", "true");

    try {
      const postsRes = await ApiClient.getTopicPosts(topicId, {
        q: detailState.q,
        sort_by: detailState.sort_by,
        order: detailState.order,
        page: detailState.page,
        page_size: POSTS_PAGE_SIZE,
      });
      if (seq !== detailState.postsReqSeq) return;

      if (countLabel) {
        countLabel.textContent = formatPostsCountSummary(postsRes);
      }
      renderPostsFeedBody(
        feedBodyEl,
        postsRes,
        () => resetTopicPostFilters(root, topicId),
        (nextPage) => {
          detailState.page = nextPage;
          refreshTopicPostsOnly(root, topicId);
        }
      );
    } catch (err) {
      if (seq !== detailState.postsReqSeq) return;
      feedBodyEl.innerHTML = `
        <div class="empty-panel">
          <h3>Could not load posts</h3>
          <p>${escapeHtml(err && err.message ? err.message : "Failed to fetch topic posts.")}</p>
          <button id="td-posts-retry" class="btn btn-primary btn-sm" type="button">Retry</button>
        </div>
      `;
      const retry = feedBodyEl.querySelector("#td-posts-retry");
      if (retry) retry.addEventListener("click", () => refreshTopicPostsOnly(root, topicId));
    } finally {
      if (seq === detailState.postsReqSeq) {
        feedBodyEl.style.opacity = "1";
        feedBodyEl.removeAttribute("aria-busy");
      }
    }
  }

  function resetTopicPostFilters(root, topicId) {
    detailState.q = "";
    detailState.sort_by = "timestamp";
    detailState.order = "desc";
    detailState.page = 1;
    syncTopicDetailPostControls(root);
    refreshTopicPostsOnly(root, topicId);
  }

  function renderRelatedTopicCard(rel) {
    const count = rel.post_count ?? 0;
    return `
      <button type="button" class="related-topic-card" data-topic-id="${escapeHtml(rel.topic_id)}" aria-label="Open related topic ${escapeHtml(
        rel.topic_name || rel.topic_id
      )}">
        <span style="font-weight:600;font-size:14px;color:var(--text);line-height:1.35;">${escapeHtml(
          rel.topic_name || rel.topic_id
        )}</span>
        <span class="tabular" style="font-size:12px;color:var(--text-muted);">${formatInt(
          count
        )} ${Number(count) === 1 ? "post" : "posts"}</span>
      </button>
    `;
  }

  async function renderTopicDetail(container, ctx, topicId) {
    if (detailState.topicId !== topicId) {
      detailState.topicId = topicId;
      detailState.historyRange = "all";
      detailState.q = "";
      detailState.sort_by = "timestamp";
      detailState.order = "desc";
      detailState.page = 1;
    }

    const seq = ++detailState.postsReqSeq;
    let detail;
    let postsRes;
    try {
      [detail, postsRes] = await Promise.all([
        ApiClient.getTopicDetail(topicId),
        ApiClient.getTopicPosts(topicId, {
          q: detailState.q,
          sort_by: detailState.sort_by,
          order: detailState.order,
          page: detailState.page,
          page_size: POSTS_PAGE_SIZE,
        }),
      ]);
    } catch (err) {
      if (seq !== detailState.postsReqSeq) return;
      container.innerHTML = `
        <div class="back-bar">
          <button id="td-err-back" class="back-link" type="button">&larr; Topics</button>
        </div>
        <div class="empty-panel">
          <h3>Could not load topic</h3>
          <p>${escapeHtml(err && err.message ? err.message : "Failed to fetch topic details.")}</p>
          <button id="td-err-retry" class="btn btn-primary btn-sm" type="button">Retry</button>
        </div>
      `;
      const backBtn = container.querySelector("#td-err-back");
      if (backBtn) backBtn.addEventListener("click", () => ctx.goBackToTopics());
      const retryBtn = container.querySelector("#td-err-retry");
      if (retryBtn) retryBtn.addEventListener("click", () => renderTopicDetail(container, ctx, topicId));
      return;
    }

    if (seq !== detailState.postsReqSeq) return;

    const statusInfo = statusMeta(detail.lifecycle_badge || detail.current_status);
    const history = detail.activity_history || [];
    const related = (detail.related_topics || []).slice(0, 3);
    const keywords = (detail.keywords || []).slice(0, 5);
    const totalAssigned = detail.total_assigned_posts ?? detail.post_count ?? 0;

    const platNames = Object.entries(detail.platform_distribution || {})
      .filter(([, cnt]) => Number(cnt) > 0)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .map(([p]) => formatPlatformLabel(p))
      .join(", ");

    const metaParts = [
      `${formatInt(totalAssigned)} ${Number(totalAssigned) === 1 ? "post" : "posts"}`,
      detail.last_seen ? `Active ${formatDate(detail.last_seen)}` : "",
      platNames,
    ].filter(Boolean);

    const filteredWindows = filterWindowsByRange(history, detailState.historyRange, detail.last_seen);
    const activeQ = detailState.q.trim().toLowerCase();
    const sortVal = `${detailState.sort_by}:${detailState.order}`;

    container.innerHTML = `
      <div data-topic-detail-root="1" style="display:flex;flex-direction:column;gap:18px;">
        <div class="back-bar">
          <button id="td-back-btn" class="back-link" type="button">&larr; Topics</button>
          <button id="td-analyze-trend-btn" class="btn btn-ghost btn-sm" type="button">View trend &rarr;</button>
        </div>

        <header class="topic-hero" aria-label="Topic overview">
          <div class="topic-hero-top">
            <h1 class="topic-hero-title">${escapeHtml(detail.topic_name || detail.topic_id)}</h1>
            ${renderStatusBadge(detail)}
          </div>
          <p style="margin:0;font-size:14px;color:var(--text-secondary);max-width:78ch;line-height:1.6;">
            ${escapeHtml(detail.description || "No description available for this topic.")}
          </p>
          <div class="topic-hero-meta tabular">${escapeHtml(metaParts.join(" · "))}</div>
          ${
            keywords.length
              ? `<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding-top:2px;" aria-label="Topic keywords — click to filter posts">
                   ${keywords
                     .map((kw) => {
                       const isPressed = Boolean(activeQ && activeQ === String(kw).toLowerCase());
                       return `<button type="button" class="keyword-pill-btn ${isPressed ? "active" : ""}" data-topic-keyword="${escapeHtml(
                         kw
                       )}" aria-pressed="${isPressed}" title="Filter posts by ${escapeHtml(kw)}">${escapeHtml(kw)}</button>`;
                     })
                     .join("")}
                 </div>`
              : ""
          }
        </header>

        <section class="card" aria-label="Activity over time">
          <div class="card-header">
            <div>
              <h2 class="card-title">Activity over time</h2>
              <p class="card-subtitle" id="td-history-subtitle">
                ${filteredWindows.length} ${filteredWindows.length === 1 ? "period" : "periods"}
              </p>
            </div>
            <div class="segmented" role="group" aria-label="Chart time range">
              <button class="seg-btn ${detailState.historyRange === "all" ? "active" : ""}" data-history-range="all" type="button">All</button>
              <button class="seg-btn ${detailState.historyRange === "30d" ? "active" : ""}" data-history-range="30d" type="button">30d</button>
              <button class="seg-btn ${detailState.historyRange === "7d" ? "active" : ""}" data-history-range="7d" type="button">7d</button>
            </div>
          </div>
          <div id="td-history-chart" class="svg-chart-wrap"></div>
        </section>

        <section id="td-posts-section" class="card" aria-label="Posts">
          <div class="card-header">
            <div>
              <h2 class="card-title">Posts</h2>
              <p class="card-subtitle" id="td-posts-count-label">${escapeHtml(
                formatPostsCountSummary(postsRes)
              )}</p>
            </div>
          </div>

          <div class="toolbar-row" style="margin-bottom:14px;">
            <div class="search-box" style="min-width:200px;flex:1 1 220px;">
              <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
              </svg>
              <input id="td-posts-search" type="search" value="${escapeHtml(
                detailState.q
              )}" placeholder="Search posts..." aria-label="Search posts" />
            </div>

            <select id="td-posts-sort" aria-label="Sort posts">
              <option value="timestamp:desc" ${sortVal === "timestamp:desc" ? "selected" : ""}>Newest</option>
              <option value="timestamp:asc" ${sortVal === "timestamp:asc" ? "selected" : ""}>Oldest</option>
              <option value="engagement:desc" ${sortVal === "engagement:desc" ? "selected" : ""}>Most engaged</option>
            </select>
          </div>

          <div id="td-posts-feed-body"></div>
        </section>

        ${
          related.length
            ? `<section class="card" aria-label="Related topics">
                 <div class="card-header" style="margin-bottom:12px;">
                   <h2 class="card-title">Related topics</h2>
                 </div>
                 <div class="related-topics-grid">${related.map(renderRelatedTopicCard).join("")}</div>
               </section>`
            : ""
        }
      </div>
    `;

    const root = container.querySelector("[data-topic-detail-root]");
    const chartEl = root.querySelector("#td-history-chart");
    renderActivityChartSafe(filteredWindows, chartEl, statusInfo.color);

    const feedBodyEl = root.querySelector("#td-posts-feed-body");
    renderPostsFeedBody(
      feedBodyEl,
      postsRes,
      () => resetTopicPostFilters(root, topicId),
      (nextPage) => {
        detailState.page = nextPage;
        refreshTopicPostsOnly(root, topicId);
      }
    );

    bindTopicNavigation(root, ctx.openTopicDetail);

    const backBtn = root.querySelector("#td-back-btn");
    if (backBtn) backBtn.addEventListener("click", () => ctx.goBackToTopics());

    const trendBtn = root.querySelector("#td-analyze-trend-btn");
    if (trendBtn) trendBtn.addEventListener("click", () => ctx.openTrendDetail(topicId));

    root.querySelectorAll("[data-history-range]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const range = btn.getAttribute("data-history-range") || "all";
        detailState.historyRange = range;
        root.querySelectorAll("[data-history-range]").forEach((b) =>
          b.classList.toggle("active", b.getAttribute("data-history-range") === range)
        );
        const nextWindows = filterWindowsByRange(history, range, detail.last_seen);
        const sub = root.querySelector("#td-history-subtitle");
        if (sub) {
          sub.textContent = `${nextWindows.length} ${
            nextWindows.length === 1 ? "period" : "periods"
          }`;
        }
        renderActivityChartSafe(nextWindows, chartEl, statusInfo.color);
      });
    });

    root.querySelectorAll("[data-topic-keyword]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const kw = btn.getAttribute("data-topic-keyword") || "";
        const isSame = detailState.q.trim().toLowerCase() === kw.trim().toLowerCase();
        detailState.q = isSame ? "" : kw;
        detailState.page = 1;
        syncTopicDetailPostControls(root);
        refreshTopicPostsOnly(root, topicId);
        if (!isSame) {
          const postsSection = root.querySelector("#td-posts-section");
          if (postsSection && typeof postsSection.scrollIntoView === "function") {
            postsSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
          }
        }
      });
    });

    const postSearch = root.querySelector("#td-posts-search");
    let postDebounce = null;
    if (postSearch) {
      postSearch.addEventListener("input", () => {
        clearTimeout(postDebounce);
        postDebounce = setTimeout(() => {
          detailState.q = postSearch.value.trim();
          detailState.page = 1;
          syncTopicDetailPostControls(root);
          refreshTopicPostsOnly(root, topicId);
        }, 220);
      });
    }

    const postSort = root.querySelector("#td-posts-sort");
    if (postSort) {
      postSort.addEventListener("change", () => {
        const [sb, ord] = String(postSort.value || "timestamp:desc").split(":");
        detailState.sort_by = sb || "timestamp";
        detailState.order = ord || "desc";
        detailState.page = 1;
        syncTopicDetailPostControls(root);
        refreshTopicPostsOnly(root, topicId);
      });
    }
  }

  global.PSTopics = {
    renderTopicsOverview,
    renderTopicDetail,
  };
})(window);
