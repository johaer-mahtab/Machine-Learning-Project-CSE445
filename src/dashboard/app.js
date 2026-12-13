/* Topic & Trend Explorer — Human-First Interactive Analytics Dashboard
 * Self-contained vanilla JS + responsive SVG charts (zero Node build step).
 */

(function () {
  "use strict";

  const STATUS_META = {
    newly_discovered_emerging: {
      label: "New & Rising",
      techLabel: "Emerging · Newly Discovered",
      icon: "&#9733;",
      color: "#10b981",
      plainDesc: "A brand-new conversation gaining early momentum.",
      groupTitle: "New & Rising",
      groupHint: "Newly discovered topics showing early growth",
    },
    reactivated_trending: {
      label: "Back Again",
      techLabel: "Trending · Reactivated",
      icon: "&#8635;",
      color: "#f97316",
      plainDesc: "An established or previously quiet topic surging again.",
      groupTitle: "Back Again",
      groupHint: "Previously quiet topics with renewed momentum",
    },
    trending: {
      label: "Heating Up",
      techLabel: "Trending",
      icon: "&#9650;",
      color: "#6366f1",
      plainDesc: "Conversation volume is accelerating above its normal pace.",
      groupTitle: "Heating Up",
      groupHint: "Accelerating & reactivated conversations",
    },
    stable: {
      label: "Steady",
      techLabel: "Stable",
      icon: "&#9679;",
      color: "#0ea5e9",
      plainDesc: "Ongoing discussion holding near its normal historical pace.",
      groupTitle: "Steady Conversations",
      groupHint: "Consistent discussion volume",
    },
    declining: {
      label: "Cooling Down",
      techLabel: "Declining",
      icon: "&#9660;",
      color: "#f43f5e",
      plainDesc: "Activity has slowed down below its earlier peak.",
      groupTitle: "Cooling Down",
      groupHint: "Discussions tapering off from earlier peaks",
    },
    dormant: {
      label: "Quiet",
      techLabel: "Dormant",
      icon: "&#9676;",
      color: "#94a3b8",
      plainDesc: "No recent posts — still tracked in case the topic returns.",
      groupTitle: "Quiet Recently",
      groupHint: "Inactive recently — monitored for comeback",
    },
  };

  const state = {
    activeTab: "discovery",
    viewMode: "cards",
    showTechnical: false,
    filtersOpen: false,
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
    seriesByTopicId: {},
    selectedTrendTopicId: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  function formatFriendlyDate(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`;
  }

  function formatFriendlyDateTime(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${d.getUTCFullYear()} · ${hh}:${mm} UTC`;
  }

  function formatPct(rate) {
    const num = Number(rate || 0) * 100;
    const sign = num > 0 ? "+" : "";
    return `${sign}${num.toFixed(0)}%`;
  }

  function formatNum(val, digits = 2) {
    return Number(val || 0).toFixed(digits);
  }

  function getBadgeMeta(badgeCode) {
    return STATUS_META[badgeCode] || STATUS_META.stable;
  }

  function renderBadge(badgeCode) {
    const m = getBadgeMeta(badgeCode);
    const techSub = state.showTechnical
      ? ` <span class="badge-sub">(${escapeHtml(m.techLabel)})</span>`
      : "";
    return `<span class="badge badge-${escapeHtml(badgeCode || "stable")}" title="${escapeHtml(m.plainDesc)}">${m.icon} ${escapeHtml(m.label)}${techSub}</span>`;
  }

  function plainMomentumText(topic) {
    const ts = topic.trend_summary || {};
    const badge = topic.lifecycle_badge;
    const growth = Number(ts.growth_rate || 0);
    if (badge === "newly_discovered_emerging") {
      return `New & rising (${formatPct(growth)} growth)`;
    }
    if (badge === "reactivated_trending") {
      return `Back again (${formatPct(growth)} surge)`;
    }
    if (badge === "trending") {
      return `Heating up (${formatPct(growth)} above normal)`;
    }
    if (badge === "declining") {
      return growth < -0.05 ? `Cooling off (${formatPct(growth)})` : "Slowing below earlier pace";
    }
    if (badge === "dormant") {
      return `Quiet since ${formatFriendlyDate(topic.last_seen)}`;
    }
    return "Holding steady";
  }

  function plainWhyStatus(detail) {
    const trend = detail.trend || {};
    const badge = detail.lifecycle_badge;
    const m = getBadgeMeta(badge);
    if (badge === "newly_discovered_emerging") {
      return `<strong>Why "${m.label}":</strong> This is a newly discovered conversation with ${detail.post_count} posts showing sustained early growth across consecutive time windows — distinct from returning older topics.`;
    }
    if (badge === "reactivated_trending") {
      return `<strong>Why "${m.label}":</strong> This topic was already active earlier (first seen ${formatFriendlyDate(detail.first_seen)}), went quiet, and has surged back above its prior baseline (${formatPct(trend.growth_rate)}).`;
    }
    if (badge === "trending") {
      return `<strong>Why "${m.label}":</strong> Recent posting volume (${trend.post_count_window} in the latest window) rose sharply above this topic's usual baseline (${formatNum(trend.baseline_average, 1)} avg).`;
    }
    if (badge === "declining") {
      return `<strong>Why "${m.label}":</strong> Activity dropped below its earlier average after peaking earlier in ${formatFriendlyDate(detail.first_seen)} – ${formatFriendlyDate(detail.last_seen)}.`;
    }
    if (badge === "dormant") {
      return `<strong>Why "${m.label}":</strong> No new posts arrived in the most recent windows after ${formatFriendlyDate(detail.last_seen)}. Its history is preserved so we can flag it as "Back Again" if discussion resumes.`;
    }
    return `<strong>Why "${m.label}":</strong> Discussion volume (${detail.post_count} total posts) is staying within its normal historical range without an unusual surge or drop.`;
  }

  function getSubredditFromPosts(posts) {
    for (const p of posts || []) {
      if (p.metadata && p.metadata.subreddit) {
        return `r/${p.metadata.subreddit}`;
      }
    }
    return "";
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
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  // --- Floating Tooltip ---
  const tooltipEl = $("chart-tooltip");
  function showTooltip(ev, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.classList.remove("hidden");
    const left = Math.min(window.innerWidth - 295, ev.clientX + 14);
    const top = Math.max(12, ev.clientY - 26);
    tooltipEl.style.left = `${left}px`;
    tooltipEl.style.top = `${top}px`;
  }
  function hideTooltip() {
    tooltipEl.classList.add("hidden");
  }

  // --- Theme & Technical Mode ---
  function initPreferences() {
    const savedTheme = localStorage.getItem("tte_theme") || "light";
    applyTheme(savedTheme);
    const savedTech = localStorage.getItem("tte_tech_mode") === "true";
    state.showTechnical = savedTech;
    $("tech-mode-toggle").checked = savedTech;
    document.body.classList.toggle("show-tech", savedTech);
  }

  function applyTheme(theme) {
    const next = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    $("theme-icon").innerHTML = next === "dark" ? "&#9728;" : "&#9790;";
    localStorage.setItem("tte_theme", next);
  }

  // --- Filter Indicator Sync ---
  function syncFilterBadges() {
    const hasSearch = Boolean(state.filters.q);
    $("clear-search-btn").classList.toggle("hidden", !hasSearch);

    let advCount = 0;
    if (state.filters.platform) advCount++;
    if (state.filters.start_date) advCount++;
    if (state.filters.end_date) advCount++;
    if (state.filters.sort_by && state.filters.sort_by !== "post_count") advCount++;

    const badge = $("active-filter-count");
    badge.textContent = String(advCount);
    badge.classList.toggle("hidden", advCount === 0);

    const anyActive = Boolean(hasSearch || state.filters.status || advCount > 0);
    $("reset-filters-btn").classList.toggle("hidden", !anyActive);
  }

  // --- Data Fetching ---
  async function loadAllData() {
    syncFilterBadges();
    const healthPill = $("health-pill");
    const healthText = $("health-text");

    try {
      const [health, overview, topics, trends, evolution] = await Promise.all([
        fetchJson("/api/health"),
        fetchJson("/api/metrics/overview"),
        fetchJson("/api/topics" + buildQueryParams({ relationship_type: "" })),
        fetchJson("/api/trends" + buildQueryParams({ status: "", sort_by: "", relationship_type: "" })),
        fetchJson(
          "/api/evolution" +
            buildQueryParams({ q: "", status: "", platform: "", sort_by: "" })
        ),
      ]);

      state.overviewResponse = overview;
      state.topicsResponse = topics;
      state.trendsResponse = trends;
      state.evolutionResponse = evolution;

      // Index activity_series by topic_id for inline sparklines on Discovery cards
      state.seriesByTopicId = {};
      const groups = (trends && trends.groups) || {};
      Object.values(groups).forEach((arr) => {
        (arr || []).forEach((item) => {
          state.seriesByTopicId[item.topic_id] = item.activity_series || [];
        });
      });

      const srcShort = health.database_connected ? "PostgreSQL" : "Live";
      healthText.textContent = `${srcShort} · ${health.post_count || 0} posts`;
      healthPill.className = "status-dot-pill status-ok";
      healthPill.title = health.database_connected
        ? "Connected to PostgreSQL + pgvector"
        : `Backed by ${health.source}`;

      populatePlatformOptions(topics.available_platforms || []);
      updateStatusPillCounts(trends);
      renderSummaryStrip(overview, topics, trends);
      renderTopicDiscovery(topics);
      renderTrendsDashboard(trends);
      renderEvolutionTab(evolution);
      renderInsightsTab(overview);
    } catch (err) {
      console.error("Dashboard load error:", err);
      healthText.textContent = "Offline";
      healthPill.className = "status-dot-pill status-warn";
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

  function updateStatusPillCounts(trends) {
    const c = (trends && trends.counts) || {};
    const total =
      (c.emerging || 0) + (c.trending || 0) + (c.stable || 0) + (c.declining || 0) + (c.dormant || 0);

    const mapping = [
      ["pill-count-all", total, ""],
      ["pill-count-newly", c.newly_discovered_emerging || 0, "newly_discovered"],
      ["pill-count-reactivated", c.reactivated_trending || 0, "reactivated"],
      ["pill-count-trending", c.trending || 0, "trending"],
      ["pill-count-stable", c.stable || 0, "stable"],
      ["pill-count-declining", c.declining || 0, "declining"],
      ["pill-count-dormant", c.dormant || 0, "dormant"],
    ];

    mapping.forEach(([elId, count, statusKey]) => {
      const el = $(elId);
      if (el) el.textContent = String(count);
      const pill = document.querySelector(`.status-pill[data-status="${statusKey}"]`);
      if (pill && statusKey !== "") {
        pill.classList.toggle("is-zero", count === 0);
      }
    });
  }

  // --- Summary Strip ---
  function renderSummaryStrip(overview, topicsData, trendsData) {
    const s = (overview && overview.summary) || {};
    const sc = s.status_counts || {};
    const activeCount = (sc.emerging || 0) + (sc.trending || 0) + (sc.stable || 0) + (sc.declining || 0);
    const quietCount = sc.dormant || 0;

    $("kpi-topics").textContent = s.total_topics != null ? String(s.total_topics) : "--";
    $("kpi-topics-note").textContent = `${activeCount} active · ${quietCount} quiet`;

    const dr = s.date_range || {};
    $("kpi-date-range").textContent =
      dr.min_timestamp && dr.max_timestamp
        ? `${formatFriendlyDate(dr.min_timestamp)} – ${formatFriendlyDate(dr.max_timestamp)}`
        : "No timestamps recorded";

    $("kpi-posts").textContent = s.total_posts != null ? String(s.total_posts) : "--";
    const plats = Object.entries(s.platform_distribution || {});
    $("kpi-platforms-tag").textContent = plats.length === 1 ? plats[0][0] : `${plats.length} sources`;
    $("kpi-platforms").textContent = plats.length
      ? plats.map(([k, v]) => `${k.charAt(0).toUpperCase() + k.slice(1)}: ${v}`).join(" · ")
      : "No sources";

    // Spotlight card: prioritize Rising/Returning if present, otherwise Most Active Topic
    const rising = (trendsData && trendsData.newly_discovered_emerging) || [];
    const returning = (trendsData && trendsData.reactivated_trending) || [];
    const allTopics = (topicsData && topicsData.topics) || [];
    const spotCard = $("kpi-spotlight-card");

    let spotTopic = null;
    if (rising.length) {
      spotTopic = rising[0];
      $("kpi-spotlight-label").textContent = "★ New & Rising Spotlight";
      $("kpi-spotlight-title").textContent = spotTopic.topic_name;
      $("kpi-spotlight-sub").textContent = `${spotTopic.post_count} posts · ${formatPct(spotTopic.growth_rate)} growth`;
    } else if (returning.length) {
      spotTopic = returning[0];
      $("kpi-spotlight-label").textContent = "↻ Back Again Spotlight";
      $("kpi-spotlight-title").textContent = spotTopic.topic_name;
      $("kpi-spotlight-sub").textContent = `${spotTopic.post_count} posts · Returning surge`;
    } else if (allTopics.length) {
      spotTopic = [...allTopics].sort((a, b) => b.post_count - a.post_count)[0];
      $("kpi-spotlight-label").textContent = "Most Active Conversation";
      $("kpi-spotlight-title").textContent = spotTopic.topic_name;
      $("kpi-spotlight-sub").textContent = `${spotTopic.post_count} posts · Click to explore`;
    } else {
      $("kpi-spotlight-label").textContent = "Most Active Conversation";
      $("kpi-spotlight-title").textContent = "No topics yet";
      $("kpi-spotlight-sub").textContent = "Adjust filters to see topics";
    }

    spotCard.onclick = spotTopic ? () => openTopicDrawer(spotTopic.topic_id) : null;

    // Evolution summary
    const evoSummary = (state.evolutionResponse && state.evolutionResponse.summary) || {};
    $("kpi-evolution").textContent = String(s.total_evolution_events || 0);
    const parts = [];
    if (evoSummary.continuations) parts.push(`${evoSummary.continuations} continued`);
    if (evoSummary.merges) parts.push(`${evoSummary.merges} merged`);
    if (evoSummary.splits) parts.push(`${evoSummary.splits} split`);
    $("kpi-evolution-tag").textContent = evoSummary.merges || evoSummary.splits ? "Dynamic" : "Tracked";
    $("kpi-evolution-sub").textContent = parts.length ? parts.join(" · ") : "Topic lineage over time";
  }

  // --- Inline Mini Sparkline SVG ---
  function renderMiniSparkline(series, color) {
    if (!series || series.length < 2) {
      return `<svg class="sparkline-svg" viewBox="0 0 124 36" aria-hidden="true"><line x1="4" y1="28" x2="120" y2="28" stroke="var(--border-strong)" stroke-width="1.5" stroke-dasharray="3,3" /></svg>`;
    }
    const w = 124;
    const h = 36;
    const padX = 4;
    const padY = 5;
    const counts = series.map((d) => Number(d.post_count || 0));
    const maxV = Math.max(1, ...counts);
    const step = (w - padX * 2) / (counts.length - 1);

    let peakIdx = 0;
    const pts = counts.map((v, i) => {
      if (v >= counts[peakIdx]) peakIdx = i;
      const x = padX + i * step;
      const y = padY + (h - padY * 2) * (1 - v / maxV);
      return [x, y];
    });

    const linePath = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const areaPath = `${padX},${h - padY} ${linePath} ${(padX + (counts.length - 1) * step).toFixed(1)},${h - padY}`;
    const [px, py] = pts[peakIdx];

    return `
      <svg class="sparkline-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Activity sparkline">
        <polygon points="${areaPath}" fill="${color}" fill-opacity="0.14" />
        <polyline points="${linePath}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.8" fill="${color}" />
      </svg>
    `;
  }

  // --- TAB 1: Explore Topics ---
  function renderTopicDiscovery(data) {
    const topics = (data && data.topics) || [];
    const emptyEl = $("discovery-empty");
    const gridEl = $("topics-card-grid");
    const tableWrapEl = $("topics-table-wrap");
    const tableBody = $("topics-table-body");

    $("discovery-subtitle").textContent =
      topics.length === 1
        ? "Showing 1 conversation. Click to view its timeline and sample posts."
        : `Showing ${topics.length} conversations. Click any topic to dive deeper, or click a keyword tag to filter.`;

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

    // Bind card open & keyword filter clicks
    document.querySelectorAll("#tab-discovery [data-open-topic]").forEach((el) => {
      el.addEventListener("click", () => openTopicDrawer(el.getAttribute("data-open-topic")));
    });
    document.querySelectorAll("#tab-discovery [data-keyword-filter]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        const kw = el.getAttribute("data-keyword-filter") || "";
        state.filters.q = kw;
        $("filter-q").value = kw;
        loadAllData();
      });
    });
  }

  function renderTopicCard(topic) {
    const ts = topic.trend_summary || {};
    const badgeMeta = getBadgeMeta(topic.lifecycle_badge);
    const series = state.seriesByTopicId[topic.topic_id] || [];
    const subreddit = getSubredditFromPosts(topic.representative_posts);
    const platforms = Object.keys(topic.platform_distribution || {});
    const primarySource = subreddit || (platforms[0] ? platforms[0].charAt(0).toUpperCase() + platforms[0].slice(1) : "Social");

    const kwHtml = (topic.keywords || [])
      .slice(0, 5)
      .map(
        (kw) =>
          `<button class="keyword-chip" type="button" data-keyword-filter="${escapeHtml(kw)}" title="Filter topics by '${escapeHtml(kw)}'">${escapeHtml(kw)}</button>`
      )
      .join("");

    const samplePost = (topic.representative_posts || [])[0];
    const quoteHtml = samplePost
      ? `
        <div class="quote-preview">
          <div class="quote-preview-text">&ldquo;${escapeHtml((samplePost.raw_text || samplePost.clean_text || "").slice(0, 160))}${(samplePost.raw_text || "").length > 160 ? "..." : ""}&rdquo;</div>
          <div class="quote-preview-meta">
            <span>${escapeHtml(samplePost.platform || "reddit")}${samplePost.metadata && samplePost.metadata.subreddit ? ` · r/${escapeHtml(samplePost.metadata.subreddit)}` : ""}</span>
            <span>${escapeHtml(formatFriendlyDate(samplePost.timestamp))}</span>
          </div>
        </div>
      `
      : "";

    const growthClass = ts.growth_rate > 0 ? "positive" : ts.growth_rate < 0 ? "negative" : "";

    return `
      <article class="topic-card card-${escapeHtml(topic.lifecycle_badge)}">
        <div class="topic-card-top">
          <div style="min-width:0;">
            <h3 class="topic-card-title" data-open-topic="${escapeHtml(topic.topic_id)}">${escapeHtml(topic.topic_name)}</h3>
            <div class="topic-card-meta">
              <span class="source-pill">${escapeHtml(primarySource)}</span>
              <span><strong>${topic.post_count}</strong> posts</span>
              <span class="tech-only inline-tech" style="font-family:var(--font-mono);font-size:11px;">· ${escapeHtml(topic.topic_id)}</span>
            </div>
          </div>
          ${renderBadge(topic.lifecycle_badge)}
        </div>

        <p class="topic-card-summary">${escapeHtml(topic.description || topic.main_subject || "")}</p>

        <div class="sparkline-strip">
          <div class="sparkline-info">
            <span class="sparkline-momentum">${escapeHtml(plainMomentumText(topic))}</span>
            <span class="sparkline-dates">${formatFriendlyDate(topic.first_seen)} &ndash; ${formatFriendlyDate(topic.last_seen)}</span>
          </div>
          ${renderMiniSparkline(series, badgeMeta.color)}
        </div>

        ${kwHtml ? `<div class="chip-row">${kwHtml}</div>` : ""}

        ${quoteHtml}

        <div class="tech-metrics-row tech-only">
          <div class="tech-cell"><span>Growth</span><span class="${growthClass}">${formatPct(ts.growth_rate)}</span></div>
          <div class="tech-cell"><span>Z-Score</span><span>${formatNum(ts.z_score)}</span></div>
          <div class="tech-cell"><span>Roll Avg</span><span>${formatNum(ts.rolling_average, 1)}</span></div>
        </div>

        <div class="topic-card-footer">
          <span style="font-size:12px;color:var(--text-muted);">${escapeHtml(topic.main_subject || "")}</span>
          <button class="btn btn-link-subtle" type="button" data-open-topic="${escapeHtml(topic.topic_id)}">
            Explore topic &rarr;
          </button>
        </div>
      </article>
    `;
  }

  function renderTopicTableRow(topic) {
    const kwHtml = (topic.keywords || [])
      .slice(0, 3)
      .map(
        (k) =>
          `<button class="keyword-chip" type="button" data-keyword-filter="${escapeHtml(k)}">${escapeHtml(k)}</button>`
      )
      .join(" ");
    const plats = Object.entries(topic.platform_distribution || {})
      .map(([p, c]) => `<span class="source-pill">${escapeHtml(p)} (${c})</span>`)
      .join(" ");

    return `
      <tr>
        <td>
          <strong style="cursor:pointer;" data-open-topic="${escapeHtml(topic.topic_id)}">${escapeHtml(topic.topic_name)}</strong>
          <div style="font-size:12px;color:var(--text-muted);">${escapeHtml(topic.main_subject || "")}</div>
        </td>
        <td>${renderBadge(topic.lifecycle_badge)}</td>
        <td><div class="chip-row">${kwHtml}</div></td>
        <td><strong>${topic.post_count}</strong></td>
        <td style="white-space:nowrap;">${formatFriendlyDate(topic.first_seen)} &ndash; ${formatFriendlyDate(topic.last_seen)}</td>
        <td>${plats}</td>
        <td><button class="btn btn-link-subtle" type="button" data-open-topic="${escapeHtml(topic.topic_id)}">Explore</button></td>
      </tr>
    `;
  }

  // --- TAB 2: Trend Pulse ---
  function renderTrendsDashboard(data) {
    if (!data) return;
    const groups = data.groups || {};
    const newly = data.newly_discovered_emerging || [];
    const reactivated = data.reactivated_trending || [];

    // Mandatory Visual Distinction Strip
    $("distinction-new-count").textContent = `${newly.length} topic${newly.length === 1 ? "" : "s"}`;
    $("distinction-reactivated-count").textContent = `${reactivated.length} topic${reactivated.length === 1 ? "" : "s"}`;

    $("distinction-new-chips").innerHTML = newly.length
      ? newly
          .map(
            (t) =>
              `<button class="keyword-chip" type="button" data-open-topic="${escapeHtml(t.topic_id)}">&#9733; ${escapeHtml(t.topic_name)}</button>`
          )
          .join("")
      : `<span style="font-size:12px;color:var(--text-muted);">None in current window</span>`;

    $("distinction-reactivated-chips").innerHTML = reactivated.length
      ? reactivated
          .map(
            (t) =>
              `<button class="keyword-chip" type="button" data-open-topic="${escapeHtml(t.topic_id)}">&#8635; ${escapeHtml(t.topic_name)}</button>`
          )
          .join("")
      : `<span style="font-size:12px;color:var(--text-muted);">None in current window</span>`;

    const allItems = [
      ...(groups.emerging || []),
      ...(groups.trending || []),
      ...(groups.stable || []),
      ...(groups.declining || []),
      ...(groups.dormant || []),
    ].sort((a, b) => b.post_count - a.post_count);

    // Topic Selector Pills
    const pillsEl = $("trend-topic-pills");
    if (!allItems.length) {
      pillsEl.innerHTML = "";
      $("trend-plain-summary").innerHTML = "No conversations match the current filters.";
      $("trend-chart-container").innerHTML = `<div class="empty-state">Try clearing filters to view activity timelines.</div>`;
    } else {
      if (!allItems.some((x) => x.topic_id === state.selectedTrendTopicId)) {
        state.selectedTrendTopicId = allItems[0].topic_id;
      }
      pillsEl.innerHTML = allItems
        .map((item) => {
          const m = getBadgeMeta(item.lifecycle_badge);
          const isActive = item.topic_id === state.selectedTrendTopicId;
          const shortTitle =
            item.topic_name.length > 28 ? item.topic_name.slice(0, 26) + "..." : item.topic_name;
          return `
            <button class="topic-sel-pill ${isActive ? "active" : ""}" type="button" data-select-trend="${escapeHtml(item.topic_id)}">
              <span class="status-mini-dot" style="background:${m.color};"></span>
              <span>${escapeHtml(shortTitle)}</span>
              <span style="opacity:0.65;">(${item.post_count})</span>
            </button>
          `;
        })
        .join("");

      const selected = allItems.find((x) => x.topic_id === state.selectedTrendTopicId) || allItems[0];
      renderTrendSpotlight(selected);
    }

    // Smart Lifecycle Groups: collapse empty buckets into compact pills; display populated groups prominently
    const order = [
      { key: "emerging", badge: "newly_discovered_emerging" },
      { key: "trending", badge: "trending" },
      { key: "stable", badge: "stable" },
      { key: "declining", badge: "declining" },
      { key: "dormant", badge: "dormant" },
    ];

    const emptyBuckets = [];
    const populatedCards = [];

    order.forEach(({ key, badge }) => {
      const list = groups[key] || [];
      const meta = getBadgeMeta(badge);
      if (!list.length) {
        emptyBuckets.push(
          `<span class="empty-bucket-pill"><span class="status-mini-dot" style="background:${meta.color};"></span>${escapeHtml(meta.groupTitle)}: 0</span>`
        );
      } else {
        const rowsHtml = list
          .map((item) => {
            const techLine = state.showTechnical
              ? ` · growth ${formatPct(item.growth_rate)} · z=${formatNum(item.z_score)}`
              : "";
            return `
              <div class="trend-row" data-trend-row="${escapeHtml(item.topic_id)}">
                <div class="trend-row-top">
                  <span class="trend-row-title">${escapeHtml(item.topic_name)}</span>
                  ${renderBadge(item.lifecycle_badge)}
                </div>
                <div class="trend-row-sub">
                  <strong>${item.post_count}</strong> posts · Last active ${formatFriendlyDate(item.last_seen)}${escapeHtml(techLine)}
                </div>
              </div>
            `;
          })
          .join("");

        populatedCards.push(`
          <div class="trend-group-card">
            <div class="trend-group-header">
              <h3><span class="status-mini-dot" style="background:${meta.color};width:10px;height:10px;"></span>${escapeHtml(meta.groupTitle)}</h3>
              <span class="summary-tag">${list.length}</span>
            </div>
            <div class="trend-list">${rowsHtml}</div>
          </div>
        `);
      }
    });

    const emptyBar = $("empty-buckets-bar");
    if (emptyBuckets.length) {
      emptyBar.classList.remove("hidden");
      emptyBar.innerHTML = `<span style="font-weight:600;">No topics currently in:</span> ${emptyBuckets.join("")}`;
    } else {
      emptyBar.classList.add("hidden");
    }

    $("active-trend-groups").innerHTML = populatedCards.join("");

    // Bind interactions
    pillsEl.querySelectorAll("[data-select-trend]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tid = btn.getAttribute("data-select-trend");
        state.selectedTrendTopicId = tid;
        renderTrendsDashboard(state.trendsResponse);
      });
    });

    document.querySelectorAll("#tab-trends [data-trend-row]").forEach((row) => {
      row.addEventListener("click", () => {
        const tid = row.getAttribute("data-trend-row");
        state.selectedTrendTopicId = tid;
        openTopicDrawer(tid);
      });
    });

    document.querySelectorAll("#tab-trends [data-open-topic]").forEach((btn) => {
      btn.addEventListener("click", () => openTopicDrawer(btn.getAttribute("data-open-topic")));
    });
  }

  function renderTrendSpotlight(item) {
    $("trend-chart-title").textContent = item.topic_name;
    $("trend-chart-subtitle").innerHTML = `${renderBadge(item.lifecycle_badge)} &nbsp; Active ${formatFriendlyDate(item.first_seen)} – ${formatFriendlyDate(item.last_seen)}`;
    $("trend-inspect-selected-btn").onclick = () => openTopicDrawer(item.topic_id);

    const series = item.activity_series || [];
    let peak = null;
    series.forEach((pt) => {
      if (!peak || pt.post_count > peak.post_count) peak = pt;
    });
    const cpCount = series.filter((pt) => pt.change_point_detected).length;

    const peakText = peak && peak.post_count > 0
      ? `Peaked at <strong>${peak.post_count} posts</strong> on ${formatFriendlyDate(peak.time_window)}.`
      : "Activity spread lightly across windows.";
    const spikeText = cpCount > 0
      ? ` <strong>${cpCount} sudden shift${cpCount > 1 ? "s" : ""}</strong> detected.`
      : "";

    $("trend-plain-summary").innerHTML =
      `<strong>${item.post_count} total posts</strong> analyzed. ${peakText}${spikeText} ${escapeHtml(getBadgeMeta(item.lifecycle_badge).plainDesc)}`;

    const gClass = item.growth_rate > 0 ? "positive" : item.growth_rate < 0 ? "negative" : "";
    $("trend-indicator-strip").innerHTML = `
      <div class="indicator-box"><div class="ind-label">Latest Window</div><div class="ind-val">${item.post_count_window} posts</div></div>
      <div class="indicator-box"><div class="ind-label">Rolling / Baseline</div><div class="ind-val">${formatNum(item.rolling_average, 2)} / ${formatNum(item.baseline_average, 2)}</div></div>
      <div class="indicator-box"><div class="ind-label">Growth Rate</div><div class="ind-val ${gClass}">${formatPct(item.growth_rate)}</div></div>
      <div class="indicator-box"><div class="ind-label">Z-Score</div><div class="ind-val">${formatNum(item.z_score, 2)}</div></div>
      <div class="indicator-box"><div class="ind-label">CUSUM Shift</div><div class="ind-val">${item.change_point_detected ? "Detected" : "Normal"} (${formatNum(item.change_point_score, 2)})</div></div>
    `;

    renderTimeSeriesSVG($("trend-chart-container"), series, 860, 250);
  }

  // --- Interactive SVG Time-Series Chart with Hover Tooltips ---
  function renderTimeSeriesSVG(container, series, width = 820, height = 240) {
    if (!series || !series.length) {
      container.innerHTML = `<div class="empty-state">No time-window history in this date range.</div>`;
      return;
    }

    const pad = { top: 22, right: 24, bottom: 42, left: 42 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxY = Math.max(
      1,
      ...series.map((d) => Math.max(d.post_count || 0, d.rolling_average || 0, d.long_rolling_average || 0))
    );
    const niceMax = Math.ceil(maxY * 1.18);
    const n = series.length;
    const stepX = n > 1 ? plotW / n : plotW;
    const barW = Math.max(6, Math.min(30, stepX * 0.56));
    const xCenter = (i) => pad.left + stepX * i + stepX / 2;
    const yPos = (val) => pad.top + plotH - (Math.max(0, val) / niceMax) * plotH;

    let gridSvg = "";
    for (let t = 0; t <= 4; t++) {
      const val = (niceMax / 4) * t;
      const y = yPos(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1" />
        <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="var(--text-muted)">${val.toFixed(val < 4 ? 1 : 0)}</text>
      `;
    }

    let barsSvg = "";
    let hitZonesSvg = "";
    series.forEach((d, i) => {
      const cx = xCenter(i);
      const y = yPos(d.post_count || 0);
      const h = pad.top + plotH - y;
      barsSvg += `
        <rect
          x="${cx - barW / 2}"
          y="${y}"
          width="${barW}"
          height="${Math.max(2, h)}"
          rx="4"
          fill="var(--chart-bar)"
          stroke="var(--chart-bar-stroke)"
          stroke-width="1"
        />
      `;
      // Full-height transparent hover target so hovering anywhere on a time column shows the tooltip smoothly!
      hitZonesSvg += `
        <rect
          x="${pad.left + i * stepX}"
          y="${pad.top}"
          width="${stepX}"
          height="${plotH}"
          fill="transparent"
          class="ts-hover-target"
          data-idx="${i}"
          style="cursor:crosshair;"
        />
      `;
    });

    const shortPts = series.map((d, i) => `${xCenter(i)},${yPos(d.rolling_average || 0)}`).join(" ");
    const longPts = series.map((d, i) => `${xCenter(i)},${yPos(d.long_rolling_average || 0)}`).join(" ");

    let cpSvg = "";
    series.forEach((d, i) => {
      if (d.change_point_detected) {
        const cx = xCenter(i);
        const cy = yPos(Math.max(d.post_count || 0, d.rolling_average || 0)) - 8;
        cpSvg += `
          <polygon
            points="${cx},${cy - 6} ${cx + 6},${cy} ${cx},${cy + 6} ${cx - 6},${cy}"
            fill="var(--chart-cp)"
            stroke="var(--surface)"
            stroke-width="1.5"
          />
        `;
      }
    });

    const stride = Math.max(1, Math.ceil(n / 8));
    let xLabels = "";
    series.forEach((d, i) => {
      if (i % stride === 0 || i === n - 1) {
        xLabels += `<text x="${xCenter(i)}" y="${height - 14}" text-anchor="middle" font-size="11" fill="var(--text-muted)">${escapeHtml(formatFriendlyDate(d.time_window))}</text>`;
      }
    });

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Activity timeline chart">
        ${gridSvg}
        ${barsSvg}
        <polyline fill="none" stroke="var(--chart-line-long)" stroke-width="1.8" stroke-dasharray="5,4" points="${longPts}" />
        <polyline fill="none" stroke="var(--chart-line-short)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" points="${shortPts}" />
        ${cpSvg}
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="var(--border-strong)" stroke-width="1.2" />
        ${xLabels}
        ${hitZonesSvg}
      </svg>
    `;

    container.querySelectorAll(".ts-hover-target").forEach((el) => {
      el.addEventListener("mousemove", (ev) => {
        const d = series[Number(el.getAttribute("data-idx"))];
        if (!d) return;
        const cpNote = d.change_point_detected
          ? `<br/><span style="color:#fca5a5;">&#9670; Sudden shift detected</span>`
          : "";
        const techExtra = state.showTechnical
          ? `<br/><span style="opacity:0.8;">Growth: ${formatPct(d.growth_rate)} · Z: ${formatNum(d.z_score, 2)} · CUSUM: ${formatNum(d.change_point_score, 2)}</span>`
          : "";
        showTooltip(
          ev,
          `
            <strong>${escapeHtml(formatFriendlyDate(d.time_window))}</strong><br/>
            Posts: <strong>${d.post_count}</strong> (running total: ${d.cumulative_post_count})<br/>
            Recent trend avg: ${formatNum(d.rolling_average, 1)} · Baseline: ${formatNum(d.long_rolling_average, 1)}
            ${cpNote}
            ${techExtra}
          `
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // --- TAB 3: Topic Journey (Evolution Lineage) ---
  function renderEvolutionTab(data) {
    if (!data) return;
    const s = data.summary || {};
    $("evo-summary-strip").innerHTML = `
      <div class="evo-stat-chip"><strong>${s.total_nodes || 0}</strong>Topics</div>
      <div class="evo-stat-chip"><strong>${s.total_edges || 0}</strong>Total Shifts</div>
      <div class="evo-stat-chip"><strong>${s.continuations || 0}</strong>Continued</div>
      <div class="evo-stat-chip"><strong>${s.splits || 0}</strong>Splits</div>
      <div class="evo-stat-chip"><strong>${s.merges || 0}</strong>Merges</div>
    `;

    renderEvolutionSVG($("evolution-graph-container"), data.nodes || [], data.edges || []);

    // Plain-English Evolution Stories (prioritize merges/splits first, then recent continuations)
    const edges = [...(data.edges || [])];
    const interesting = edges.filter((e) => e.relationship_type !== "continuation");
    const continuations = edges.filter((e) => e.relationship_type === "continuation").reverse();
    const storyList = [...interesting, ...continuations.slice(0, Math.max(6, 12 - interesting.length))];

    const storiesEl = $("evolution-stories");
    if (!storyList.length) {
      storiesEl.innerHTML = `<div class="empty-state">No topic transitions match this filter.</div>`;
    } else {
      storiesEl.innerHTML = storyList
        .map((e) => {
          const pct = Math.round(Number(e.similarity_score || 0) * 100);
          let sentence = "";
          let pillClass = "badge-stable";
          let pillText = "Continued";
          if (e.relationship_type === "merge") {
            pillClass = "badge-trending";
            pillText = "Merged";
            sentence = `<button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.previous_topic_id)}">${escapeHtml(e.previous_topic_name)}</button> merged into <button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.current_topic_id)}">${escapeHtml(e.current_topic_name)}</button> with <strong>${pct}%</strong> semantic similarity.`;
          } else if (e.relationship_type === "split") {
            pillClass = "badge-reactivated_trending";
            pillText = "Split";
            sentence = `<button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.previous_topic_id)}">${escapeHtml(e.previous_topic_name)}</button> branched out into <button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.current_topic_id)}">${escapeHtml(e.current_topic_name)}</button> (<strong>${pct}%</strong> related).`;
          } else {
            pillClass = "badge-newly_discovered_emerging";
            pillText = "Continued";
            sentence = `<button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.current_topic_id)}">${escapeHtml(e.current_topic_name)}</button> stayed active across clustering passes with <strong>${pct}%</strong> continuity.`;
          }
          return `
            <div class="story-card">
              <div class="story-head">
                <span class="badge ${pillClass}">${pillText}</span>
                <span>${escapeHtml(formatFriendlyDate(e.timestamp))}</span>
              </div>
              <div class="story-body">${sentence}</div>
            </div>
          `;
        })
        .join("");
    }

    // Raw Technical Table inside collapsible details
    const tbody = $("evolution-table-body");
    tbody.innerHTML = edges.length
      ? edges
          .map(
            (e) => `
            <tr>
              <td>${escapeHtml(formatFriendlyDateTime(e.timestamp))}</td>
              <td><button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.previous_topic_id)}">${escapeHtml(e.previous_topic_name)}</button></td>
              <td><span class="source-pill">${escapeHtml(e.relationship_type)}</span></td>
              <td><button class="story-topic-link" type="button" data-open-topic="${escapeHtml(e.current_topic_id)}">${escapeHtml(e.current_topic_name)}</button></td>
              <td><strong>${Math.round(Number(e.similarity_score || 0) * 100)}%</strong></td>
              <td style="font-family:var(--font-mono);font-size:12px;">cos=${e.cosine_similarity != null ? formatNum(e.cosine_similarity, 2) : "--"} · kw=${e.keyword_overlap != null ? formatNum(e.keyword_overlap, 2) : "--"} · comp=${e.composition_overlap != null ? formatNum(e.composition_overlap, 2) : "--"}</td>
            </tr>
          `
          )
          .join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:20px;">No events recorded.</td></tr>`;

    $("evolution-raw-details").open = state.showTechnical;

    document.querySelectorAll("#tab-evolution [data-open-topic]").forEach((btn) => {
      btn.addEventListener("click", () => openTopicDrawer(btn.getAttribute("data-open-topic")));
    });
  }

  function renderEvolutionSVG(container, nodes, edges) {
    if (!nodes.length) {
      container.innerHTML = `<div class="empty-state">No topics available for evolution map.</div>`;
      return;
    }

    const sorted = [...nodes].sort((a, b) =>
      String(a.first_seen || "").localeCompare(String(b.first_seen || ""))
    );
    const width = Math.max(820, sorted.length * 135);
    const height = Math.max(300, Math.min(480, 120 + Math.ceil(sorted.length / 3) * 86));

    const positions = new Map();
    const padX = 95;
    const padY = 66;
    const usableW = width - padX * 2;
    const rows = Math.min(4, Math.max(2, Math.ceil(sorted.length / 4)));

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
        edgesSvg += `
          <path
            d="M ${p1.x - 15} ${p1.y - 18} C ${p1.x - 26} ${p1.y - 54}, ${p1.x + 26} ${p1.y - 54}, ${p1.x + 15} ${p1.y - 18}"
            fill="none"
            stroke="${st.stroke}"
            stroke-opacity="0.55"
            stroke-width="1.8"
            marker-end="url(#arrow-${edge.relationship_type})"
            class="evo-edge-hover"
            data-edge-idx="${idx}"
          />
        `;
      } else {
        const midX = (p1.x + p2.x) / 2;
        const curveY = (p1.y + p2.y) / 2 - 24;
        edgesSvg += `
          <path
            d="M ${p1.x} ${p1.y} Q ${midX} ${curveY} ${p2.x} ${p2.y}"
            fill="none"
            stroke="${st.stroke}"
            stroke-width="2.6"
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
      const m = getBadgeMeta(node.lifecycle_badge);
      const radius = Math.max(17, Math.min(28, 13 + Math.sqrt(node.post_count || 1) * 1.4));
      const shortName =
        node.topic_name.length > 22 ? node.topic_name.slice(0, 20) + "..." : node.topic_name;
      nodesSvg += `
        <g class="evo-node" data-open-topic="${escapeHtml(node.topic_id)}" style="cursor:pointer;">
          <circle cx="${pos.x}" cy="${pos.y}" r="${radius}" fill="${m.color}" stroke="var(--surface)" stroke-width="2.5" />
          <text x="${pos.x}" y="${pos.y + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">${node.post_count}</text>
          <text x="${pos.x}" y="${pos.y + radius + 16}" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--text)">${escapeHtml(shortName)}</text>
          <text x="${pos.x}" y="${pos.y + radius + 29}" text-anchor="middle" font-size="10" fill="var(--text-muted)">${escapeHtml(m.label)}</text>
        </g>
      `;
    });

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Topic Evolution Graph">
        <defs>
          <marker id="arrow-continuation" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#2563eb" /></marker>
          <marker id="arrow-split" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#f59e0b" /></marker>
          <marker id="arrow-merge" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8b5cf6" /></marker>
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
        const pct = Math.round(Number(edge.similarity_score || 0) * 100);
        showTooltip(
          ev,
          `
            <strong>${escapeHtml(edge.relationship_type.toUpperCase())}</strong> (${pct}% match)<br/>
            ${escapeHtml(edge.previous_topic_name)} &rarr; ${escapeHtml(edge.current_topic_name)}<br/>
            ${escapeHtml(formatFriendlyDate(edge.timestamp))}
          `
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // --- TAB 4: Research & Model Insights ---
  function renderInsightsTab(overview) {
    if (!overview) return;
    const s = overview.summary || {};

    // Friendly status names for breakdown chart
    const sc = s.status_counts || {};
    renderBarBreakdown(
      $("status-breakdown-bars"),
      {
        "New & Rising": sc.emerging || 0,
        "Heating Up": sc.trending || 0,
        "Steady": sc.stable || 0,
        "Cooling Down": sc.declining || 0,
        "Quiet": sc.dormant || 0,
      },
      {
        "New & Rising": "#10b981",
        "Heating Up": "#6366f1",
        "Steady": "#0ea5e9",
        "Cooling Down": "#f43f5e",
        "Quiet": "#94a3b8",
      }
    );

    renderBarBreakdown($("platform-breakdown-bars"), s.platform_distribution || {}, {
      reddit: "#f97316",
      youtube: "#ef4444",
      x: "#334155",
    });

    const evalBadge = $("eval-status-badge");
    const banner = $("eval-takeaway-banner");
    const root = $("evaluation-visual-root");

    if (!overview.evaluation_available || !overview.evaluation) {
      evalBadge.textContent = "Evaluation Not Run Yet";
      evalBadge.className = "badge badge-dormant";
      banner.classList.add("hidden");
      root.innerHTML = `<div class="surface-card"><p class="section-subtitle">Run <code>python main.py evaluate</code> to generate comparative clustering and chronological trend benchmarks.</p></div>`;
      return;
    }

    evalBadge.textContent = "Verified Benchmark Loaded";
    evalBadge.className = "badge badge-newly_discovered_emerging";

    const ev = overview.evaluation;
    const comp = Array.isArray(ev.comparative_clustering) ? ev.comparative_clustering : [];
    const bench = ev.trend_detection_benchmark || null;
    const dsEntry = comp.find((c) => c.is_primary) || comp[0];

    // Plain-English Takeaway Banner
    if (dsEntry && bench) {
      const m = dsEntry.metrics || {};
      const passPct = Math.round(Number(bench.scenario_pass_rate || 0) * 100);
      const fprPct = Math.round(Number(bench.false_positive_rate || 0) * 100);
      banner.classList.remove("hidden");
      banner.innerHTML = `
        <strong>Research Summary:</strong> Our streaming <strong>${escapeHtml(dsEntry.algorithm)}</strong> model discovered
        <strong>${m.num_clusters || 0} coherent topics</strong> incrementally in <strong>${formatNum(dsEntry.runtime_seconds, 2)}s</strong>
        (ground-truth NMI <strong>${formatNum(m.reference_nmi, 2)}</strong>, ARI <strong>${formatNum(m.reference_ari, 2)}</strong>),
        while our independent trend detector passed <strong>${passPct}% (${bench.total_scenarios || 0} scenarios)</strong> of chronological benchmarks with <strong>${fprPct}% false alarms</strong>.
      `;
    } else {
      banner.classList.add("hidden");
    }

    let html = "";

    // 1. Comparative Clustering Visual Cards
    if (comp.length) {
      const cardsHtml = comp
        .map((c) => {
          const m = c.metrics || {};
          return `
            <div class="algo-card ${c.is_primary ? "is-primary" : ""}">
              <div class="algo-card-head">
                <strong>${escapeHtml(c.algorithm)}</strong>
                <span class="badge ${c.is_primary ? "badge-newly_discovered_emerging" : "badge-dormant"}">
                  ${c.is_primary ? "Primary · Streaming" : "Batch Baseline"}
                </span>
              </div>
              <div class="algo-metric-row"><span>Topics Found</span><strong>${m.num_clusters != null ? m.num_clusters : "--"}</strong></div>
              <div class="algo-metric-row"><span>Topic Alignment (NMI)</span><strong>${m.reference_nmi != null ? formatNum(m.reference_nmi, 3) : "--"}</strong></div>
              <div class="algo-metric-row"><span>Cluster Match (ARI)</span><strong>${m.reference_ari != null ? formatNum(m.reference_ari, 3) : "--"}</strong></div>
              <div class="algo-metric-row"><span>Coherence</span><strong>${m.intra_cluster_coherence_weighted != null ? formatNum(m.intra_cluster_coherence_weighted, 3) : "--"}</strong></div>
              <div class="algo-metric-row"><span>Cosine Silhouette</span><strong>${m.silhouette_cosine != null ? formatNum(m.silhouette_cosine, 3) : "--"}</strong></div>
              <div class="algo-metric-row"><span>Runtime</span><strong>${formatNum(c.runtime_seconds, 2)}s</strong></div>
            </div>
          `;
        })
        .join("");

      // Side-by-side NMI visual bar comparison
      const nmiBars = comp
        .map((c) => {
          const val = Number((c.metrics && c.metrics.reference_nmi) || 0);
          return `
            <div class="bar-row">
              <strong>${escapeHtml(c.algorithm)}</strong>
              <div class="bar-track"><div class="bar-fill" style="width:${(val * 100).toFixed(1)}%;background:${c.is_primary ? "#2563eb" : "#94a3b8"};"></div></div>
              <span style="text-align:right;font-family:var(--font-mono);font-weight:700;">${formatNum(val, 3)}</span>
            </div>
          `;
        })
        .join("");

      html += `
        <div class="surface-card">
          <h3>Streaming DenStream vs. Batch Baselines (OPTICS &amp; HDBSCAN)</h3>
          <p class="section-subtitle" style="margin-bottom:14px;">Evaluated on the same 384-dim Colab T4 SBERT embeddings.</p>
          <div class="algo-cards-grid">${cardsHtml}</div>
          <h4 style="margin:10px 0 8px;font-size:13px;color:var(--text-muted);text-transform:uppercase;">Ground-Truth Topic Alignment (NMI)</h4>
          <div class="bar-breakdown">${nmiBars}</div>
        </div>
      `;
    }

    // 2. Chronological Trend Detection Benchmark Scorecard
    if (bench) {
      html += `
        <div class="surface-card">
          <h3>Chronological Trend Detection Reliability</h3>
          <p class="section-subtitle">Strictly causal evaluation with zero future leakage across ${bench.total_scenarios || 0} scenarios.</p>
          <div class="scorecard-grid">
            <div class="scorecard-item"><div class="scorecard-num">${Math.round(Number(bench.scenario_pass_rate || 0) * 100)}%</div><div class="scorecard-label">Scenarios Passed</div></div>
            <div class="scorecard-item"><div class="scorecard-num">${Math.round(Number(bench.overall_positive_f1 || 0) * 100)}%</div><div class="scorecard-label">Detection F1 Score</div></div>
            <div class="scorecard-item"><div class="scorecard-num">${Math.round(Number(bench.false_positive_rate || 0) * 100)}%</div><div class="scorecard-label">False Alarm Rate</div></div>
            <div class="scorecard-item"><div class="scorecard-num">${Math.round(Number(bench.temporary_spike_rejection_rate || 0) * 100)}%</div><div class="scorecard-label">Noise Spike Rejection</div></div>
            <div class="scorecard-item"><div class="scorecard-num">${Math.round(Number(bench.reactivation_distinction_accuracy || 0) * 100)}%</div><div class="scorecard-label">New vs. Back Again Accuracy</div></div>
            <div class="scorecard-item"><div class="scorecard-num">${formatNum(bench.mean_detection_delay_windows, 1)}w</div><div class="scorecard-label">Avg Detection Delay</div></div>
          </div>
        </div>
      `;
    }

    // 3. Collapsible Raw JSON Report for Technical Reviewers
    html += `
      <details class="collapsible-panel" ${state.showTechnical ? "open" : ""}>
        <summary>Under the Hood: Full Evaluation JSON &amp; Hyperparameter Sweep</summary>
        <pre class="eval-json-pre">${escapeHtml(JSON.stringify(ev, null, 2))}</pre>
      </details>
    `;

    root.innerHTML = html;
  }

  function renderBarBreakdown(container, countsObj, colorMap) {
    const entries = Object.entries(countsObj || {});
    const maxVal = Math.max(1, ...entries.map(([, v]) => Number(v || 0)));
    if (!entries.length) {
      container.innerHTML = `<p class="section-subtitle">No data yet.</p>`;
      return;
    }
    container.innerHTML = entries
      .map(([k, v]) => {
        const pct = (Number(v || 0) / maxVal) * 100;
        const color = (colorMap && colorMap[k]) || "#2563eb";
        return `
          <div class="bar-row">
            <span style="font-weight:600;text-transform:capitalize;">${escapeHtml(k)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color};"></div></div>
            <span style="text-align:right;font-family:var(--font-mono);font-weight:700;">${v}</span>
          </div>
        `;
      })
      .join("");
  }

  // --- Topic Detail Slide-Over Drawer ---
  async function openTopicDrawer(topicId) {
    if (!topicId) return;
    $("drawer-backdrop").classList.remove("hidden");
    $("topic-drawer").classList.remove("hidden");
    $("drawer-title").textContent = "Loading conversation...";
    $("drawer-meta").textContent = "";
    $("drawer-badges").innerHTML = "";
    $("drawer-body").innerHTML = `<p class="section-subtitle">Fetching topic timeline and sample posts...</p>`;

    try {
      const qs = buildQueryParams({ q: "", status: "", sort_by: "", relationship_type: "" });
      const detail = await fetchJson(`/api/topics/${encodeURIComponent(topicId)}${qs}`);
      renderTopicDrawer(detail);
    } catch (err) {
      $("drawer-title").textContent = "Could not load topic";
      $("drawer-body").innerHTML = `<p class="section-subtitle">${escapeHtml(err.message)}</p>`;
    }
  }

  function closeTopicDrawer() {
    $("drawer-backdrop").classList.add("hidden");
    $("topic-drawer").classList.add("hidden");
  }

  function renderTopicDrawer(d) {
    const trend = d.trend || {};
    $("drawer-badges").innerHTML = `
      ${renderBadge(d.lifecycle_badge)}
      ${trend.change_point_detected ? '<span class="badge badge-declining">&#9670; Sudden Shift Detected</span>' : ""}
    `;
    $("drawer-title").textContent = d.topic_name || d.topic_id;
    $("drawer-meta").textContent = `${d.post_count} posts · Active ${formatFriendlyDate(d.first_seen)} – ${formatFriendlyDate(d.last_seen)}` + (state.showTechnical ? ` · ID: ${d.topic_id}` : "");

    const kwHtml = (d.keywords || [])
      .map(
        (k) =>
          `<button class="keyword-chip" type="button" data-drawer-kw="${escapeHtml(k)}">${escapeHtml(k)}</button>`
      )
      .join("");

    const subtopicsHtml = (d.subtopics || [])
      .map((s) => `<span class="source-pill">${escapeHtml(s)}</span>`)
      .join("");

    const lineage = d.evolution_lineage || { incoming: [], outgoing: [] };
    const lineageEvents = [...(lineage.incoming || []), ...(lineage.outgoing || [])];
    const nonSelf = lineageEvents.filter((ev) => ev.previous_topic_id !== ev.current_topic_id);
    const selfCount = lineageEvents.length - nonSelf.length;

    let lineageHtml = "";
    if (nonSelf.length) {
      lineageHtml += nonSelf
        .map((ev) => {
          const isIncoming = ev.current_topic_id === d.topic_id;
          const otherId = isIncoming ? ev.previous_topic_id : ev.current_topic_id;
          const otherName = isIncoming ? ev.previous_topic_name : ev.current_topic_name;
          const verb =
            ev.relationship_type === "merge"
              ? isIncoming
                ? "Merged from"
                : "Merged into"
              : isIncoming
                ? "Split from"
                : "Branched into";
          return `
            <div class="lineage-link-row">
              <div>
                <span class="source-pill">${escapeHtml(verb)}</span>
                <strong style="margin-left:6px;">${escapeHtml(otherName)}</strong>
                <div style="font-size:12px;color:var(--text-muted);margin-top:2px;">${Math.round(Number(ev.similarity_score || 0) * 100)}% similar · ${escapeHtml(formatFriendlyDate(ev.timestamp))}</div>
              </div>
              <button class="btn btn-link-subtle" type="button" data-drawer-jump="${escapeHtml(otherId)}">View &rarr;</button>
            </div>
          `;
        })
        .join("");
    }
    if (selfCount > 0) {
      lineageHtml += `<p class="section-subtitle">Tracked continuously across ${selfCount} clustering pass${selfCount > 1 ? "es" : ""}.</p>`;
    }
    if (!lineageEvents.length) {
      lineageHtml = `<p class="section-subtitle">No split or merge transitions recorded for this topic.</p>`;
    }

    const postsHtml = (d.representative_posts || []).length
      ? d.representative_posts
          .map((p) => {
            const sub = p.metadata && p.metadata.subreddit ? ` · r/${p.metadata.subreddit}` : "";
            const eng =
              p.metadata && p.metadata.engagement != null ? ` · ${p.metadata.engagement} engagement` : "";
            return `
              <div class="drawer-post-card">
                <div class="drawer-post-head">
                  <span><span class="source-pill">${escapeHtml(p.platform || "reddit")}</span>${escapeHtml(sub + eng)}</span>
                  <span>${escapeHtml(formatFriendlyDateTime(p.timestamp))}</span>
                </div>
                <div>&ldquo;${escapeHtml(p.raw_text || p.clean_text || "")}&rdquo;</div>
              </div>
            `;
          })
          .join("")
      : `<p class="section-subtitle">No sample posts available.</p>`;

    $("drawer-body").innerHTML = `
      <div class="why-status-box">${plainWhyStatus(d)}</div>

      <div class="drawer-section">
        <h4>Summary</h4>
        <p style="margin:0 0 8px;font-size:14px;color:var(--text-secondary);">${escapeHtml(d.description || "No summary generated.")}</p>
        ${subtopicsHtml ? `<div class="chip-row">${subtopicsHtml}</div>` : ""}
      </div>

      <div class="drawer-section">
        <h4>Key Phrases (Click to Filter)</h4>
        <div class="chip-row">${kwHtml || '<span class="section-subtitle">None extracted</span>'}</div>
      </div>

      <div class="drawer-section">
        <h4>Activity Over Time</h4>
        <div id="drawer-ts-chart" class="svg-chart-wrap"></div>
      </div>

      <div class="drawer-section">
        <h4>Sample Posts (${(d.representative_posts || []).length})</h4>
        ${postsHtml}
      </div>

      <div class="drawer-section">
        <h4>How This Topic Evolved</h4>
        ${lineageHtml}
      </div>

      <details class="collapsible-panel" ${state.showTechnical ? "open" : ""}>
        <summary>Under the Hood (ML Metrics &amp; Platform Breakdown)</summary>
        <div style="margin-top:14px;">
          <div class="indicator-strip" style="display:grid;">
            <div class="indicator-box"><div class="ind-label">Topic ID</div><div class="ind-val" style="font-size:13px;">${escapeHtml(d.topic_id)}</div></div>
            <div class="indicator-box"><div class="ind-label">Growth Rate</div><div class="ind-val">${formatPct(trend.growth_rate)}</div></div>
            <div class="indicator-box"><div class="ind-label">Z-Score</div><div class="ind-val">${formatNum(trend.z_score, 2)}</div></div>
            <div class="indicator-box"><div class="ind-label">Rolling / Baseline</div><div class="ind-val">${formatNum(trend.rolling_average, 2)} / ${formatNum(trend.baseline_average, 2)}</div></div>
            <div class="indicator-box"><div class="ind-label">CUSUM Score</div><div class="ind-val">${formatNum(trend.change_point_score, 2)}</div></div>
            <div class="indicator-box"><div class="ind-label">Origin Flags</div><div class="ind-val" style="font-size:12px;">new=${String(d.is_newly_discovered)} · react=${String(d.is_reactivated)}</div></div>
          </div>
          <p class="section-subtitle" style="margin-bottom:12px;"><strong>Classifier Note:</strong> ${escapeHtml(trend.reason || "--")}</p>
          <div id="drawer-platform-bars" class="bar-breakdown"></div>
        </div>
      </details>
    `;

    renderTimeSeriesSVG($("drawer-ts-chart"), d.activity_history || [], 600, 200);
    renderBarBreakdown($("drawer-platform-bars"), d.platform_distribution || {}, {
      reddit: "#f97316",
      youtube: "#ef4444",
      x: "#334155",
    });

    $("drawer-body")
      .querySelectorAll("[data-drawer-jump]")
      .forEach((btn) => {
        btn.addEventListener("click", () => openTopicDrawer(btn.getAttribute("data-drawer-jump")));
      });
    $("drawer-body")
      .querySelectorAll("[data-drawer-kw]")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          const kw = btn.getAttribute("data-drawer-kw") || "";
          state.filters.q = kw;
          $("filter-q").value = kw;
          closeTopicDrawer();
          loadAllData();
        });
      });
  }

  // --- Event Listeners ---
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
        // Hide shared filter card on Research & Model Insights tab for a cleaner reading view
        $("shared-controls").classList.toggle("hidden", target === "metrics");
      });
    });

    // Technical Details toggle
    $("tech-mode-toggle").addEventListener("change", (e) => {
      state.showTechnical = Boolean(e.target.checked);
      document.body.classList.toggle("show-tech", state.showTechnical);
      localStorage.setItem("tte_tech_mode", String(state.showTechnical));
      // Re-render current views to update inline labels/badges
      if (state.topicsResponse) renderTopicDiscovery(state.topicsResponse);
      if (state.trendsResponse) renderTrendsDashboard(state.trendsResponse);
      if (state.evolutionResponse) renderEvolutionTab(state.evolutionResponse);
      if (state.overviewResponse) renderInsightsTab(state.overviewResponse);
    });

    // Theme toggle
    $("theme-toggle-btn").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(current === "dark" ? "light" : "dark");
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

    // Collapsible Filters & Sort row
    $("toggle-filters-btn").addEventListener("click", () => {
      state.filtersOpen = !state.filtersOpen;
      $("advanced-filters-row").classList.toggle("hidden", !state.filtersOpen);
      $("toggle-filters-btn").setAttribute("aria-expanded", String(state.filtersOpen));
    });

    // Debounced Search
    let searchTimer = null;
    $("filter-q").addEventListener("input", (e) => {
      state.filters.q = e.target.value.trim();
      syncFilterBadges();
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadAllData, 200);
    });

    $("clear-search-btn").addEventListener("click", () => {
      state.filters.q = "";
      $("filter-q").value = "";
      loadAllData();
    });

    // One-click Status Filter Pills
    document.querySelectorAll(".status-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const nextStatus = pill.getAttribute("data-status") || "";
        state.filters.status = nextStatus;
        document.querySelectorAll(".status-pill").forEach((p) => {
          p.classList.toggle("active", p === pill);
        });
        loadAllData();
      });
    });

    // Advanced Filter Inputs
    ["filter-platform", "filter-start-date", "filter-end-date", "filter-sort"].forEach((id) => {
      $(id).addEventListener("change", () => {
        state.filters.platform = $("filter-platform").value;
        state.filters.start_date = $("filter-start-date").value;
        state.filters.end_date = $("filter-end-date").value;
        state.filters.sort_by = $("filter-sort").value;
        loadAllData();
      });
    });

    // Evolution Relationship Segmented Pills
    document.querySelectorAll("#evo-filter-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.filters.relationship_type = btn.getAttribute("data-rel") || "";
        document.querySelectorAll("#evo-filter-pills .seg-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        loadAllData();
      });
    });

    // Reset Filters
    const resetAll = () => {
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
      $("filter-platform").value = "";
      $("filter-start-date").value = "";
      $("filter-end-date").value = "";
      $("filter-sort").value = "post_count";
      document.querySelectorAll(".status-pill").forEach((p) => {
        p.classList.toggle("active", p.getAttribute("data-status") === "");
      });
      document.querySelectorAll("#evo-filter-pills .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-rel") === "");
      });
      loadAllData();
    };
    $("reset-filters-btn").addEventListener("click", resetAll);
    $("empty-reset-btn").addEventListener("click", resetAll);

    $("refresh-btn").addEventListener("click", loadAllData);
    $("drawer-close-btn").addEventListener("click", closeTopicDrawer);
    $("drawer-backdrop").addEventListener("click", closeTopicDrawer);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeTopicDrawer();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initPreferences();
    bindEvents();
    loadAllData();
  });
})();
