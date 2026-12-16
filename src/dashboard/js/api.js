/* PulseStream Intelligence — API Client, Formatting & Theme Utilities */
(function (global) {
  "use strict";

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const THEME_STORAGE_KEY = "ps-theme";

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatDate(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${d.getUTCFullYear()}`;
  }

  function formatShortDate(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`;
  }

  function formatDateTime(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${d.getUTCFullYear()} · ${hh}:${mm} UTC`;
  }

  function formatRelativeTime(iso, refIso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
    const ref = refIso ? new Date(refIso) : new Date();
    const refMs = Number.isNaN(ref.getTime()) ? Date.now() : ref.getTime();
    const diffMs = refMs - d.getTime();
    if (diffMs < 0) return formatShortDate(iso);

    const mins = Math.floor(diffMs / 60000);
    if (mins < 1) return "just now";
    if (mins < 60) return `${mins}m ago`;
    const hours = Math.floor(diffMs / 3600000);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(diffMs / 86400000);
    if (days < 30) return `${days}d ago`;
    if (days < 365) return `${Math.floor(days / 30)}mo ago`;
    return formatDate(iso);
  }

  function formatPct(rate, digits = 0) {
    if (rate == null || Number.isNaN(Number(rate))) return "--";
    const val = Number(rate) * 100;
    const sign = val > 0 ? "+" : "";
    return `${sign}${val.toFixed(digits)}%`;
  }

  function formatNum(val, digits = 2) {
    if (val == null || Number.isNaN(Number(val))) return "--";
    return Number(val).toFixed(digits);
  }

  function formatRate(val) {
    if (val == null || Number.isNaN(Number(val))) return "--";
    return `${Number(val).toFixed(2)}/hr`;
  }

  function readCssVar(name, fallback) {
    try {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    } catch (_) {
      return fallback;
    }
  }

  const STATUS_INFO = {
    newly_discovered_emerging: { label: "Emerging", className: "status-emerging", cssVar: "--emerging", color: "#059669" },
    emerging: { label: "Emerging", className: "status-emerging", cssVar: "--emerging", color: "#059669" },
    reactivated_trending: { label: "Trending · Reactivated", className: "status-reactivated", cssVar: "--reactivated", color: "#d97706" },
    trending: { label: "Trending", className: "status-trending", cssVar: "--trending", color: "#2563eb" },
    stable: { label: "Stable", className: "status-stable", cssVar: "--stable", color: "#0284c7" },
    declining: { label: "Declining", className: "status-declining", cssVar: "--declining", color: "#dc2626" },
    dormant: { label: "Dormant", className: "status-dormant", cssVar: "--dormant", color: "#64748b" },
  };

  function statusMeta(code) {
    const base = STATUS_INFO[String(code || "stable").toLowerCase()] || STATUS_INFO.stable;
    return {
      label: base.label,
      className: base.className,
      color: readCssVar(base.cssVar, base.color),
    };
  }

  function renderStatusBadge(topicOrCode) {
    const code =
      typeof topicOrCode === "string"
        ? topicOrCode
        : (topicOrCode && (topicOrCode.lifecycle_badge || topicOrCode.current_status || topicOrCode.status)) || "stable";
    const m = statusMeta(code);
    return `<span class="status-badge ${m.className}">${escapeHtml(m.label)}</span>`;
  }

  function renderGrowthPill(growthRate) {
    if (growthRate == null || Number.isNaN(Number(growthRate))) {
      return `<span class="growth-pill growth-flat">--</span>`;
    }
    const num = Number(growthRate);
    const cls = num > 0.03 ? "growth-up" : num < -0.03 ? "growth-down" : "growth-flat";
    const arrow = num > 0.03 ? "&#9650;" : num < -0.03 ? "&#9660;" : "&#8226;";
    return `<span class="growth-pill ${cls}">${arrow} ${formatPct(num)}</span>`;
  }

  function getTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }

  function setTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, resolved);
    } catch (_) {}
    global.dispatchEvent(new CustomEvent("ps:themechange", { detail: { theme: resolved } }));
    return resolved;
  }

  function toggleTheme() {
    return setTheme(getTheme() === "dark" ? "light" : "dark");
  }

  // Initialize theme synchronously from storage without firing change event
  (function initTheme() {
    let initial = "light";
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "dark" || saved === "light") initial = saved;
    } catch (_) {}
    document.documentElement.setAttribute("data-theme", initial);
  })();

  async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        if (body && body.detail) detail = body.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function buildQuery(params) {
    const qs = new URLSearchParams();
    Object.entries(params || {}).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    const str = qs.toString();
    return str ? `?${str}` : "";
  }

  const ApiClient = {
    getHealth: () => fetchJson("/api/health"),
    getOverviewMetrics: () => fetchJson("/api/metrics/overview"),
    getTopics: (params) => fetchJson(`/api/topics${buildQuery(params)}`),
    getTopicDetail: (topicId, params) =>
      fetchJson(`/api/topics/${encodeURIComponent(topicId)}${buildQuery(params)}`),
    getTopicPosts: (topicId, params) =>
      fetchJson(`/api/topics/${encodeURIComponent(topicId)}/posts${buildQuery(params)}`),
    getTrends: (params) => fetchJson(`/api/trends${buildQuery(params)}`),
    getTrendDetail: (topicId, params) =>
      fetchJson(`/api/trends/${encodeURIComponent(topicId)}${buildQuery(params)}`),
    getEvolution: (params) => fetchJson(`/api/evolution${buildQuery(params)}`),
    getOverallActivity: (params) => fetchJson(`/api/activity/overall${buildQuery(params)}`),
    getTechnicalPipeline: () => fetchJson("/api/technical/pipeline"),
    getTechnicalClustering: () => fetchJson("/api/technical/clustering"),
    getTechnicalEmbeddings: (method = "pca") =>
      fetchJson(`/api/technical/embeddings${buildQuery({ method })}`),
    getTechnicalTopicIdentification: (topicId) =>
      fetchJson(`/api/technical/topic-identification${buildQuery({ topic_id: topicId })}`),
    getTechnicalConfig: () => fetchJson("/api/technical/config"),
  };

  function showTooltip(ev, html) {
    const el = document.getElementById("chart-tooltip");
    if (!el) return;
    el.innerHTML = html;
    el.classList.remove("hidden");
    const left = Math.max(12, Math.min(window.innerWidth - 315, ev.clientX + 14));
    const top = Math.max(12, Math.min(window.innerHeight - 140, ev.clientY - 28));
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  }

  function hideTooltip() {
    const el = document.getElementById("chart-tooltip");
    if (el) el.classList.add("hidden");
  }

  global.PS = {
    escapeHtml,
    formatDate,
    formatShortDate,
    formatDateTime,
    formatRelativeTime,
    formatPct,
    formatNum,
    formatRate,
    statusMeta,
    renderStatusBadge,
    renderGrowthPill,
    getTheme,
    setTheme,
    toggleTheme,
    ApiClient,
    showTooltip,
    hideTooltip,
  };
})(window);
