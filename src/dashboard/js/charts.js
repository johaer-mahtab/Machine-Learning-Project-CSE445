/* PulseStream Intelligence — Theme-Aware Interactive SVG Charts */
(function (global) {
  "use strict";

  const PALETTE = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#dc2626",
    "#0891b2",
    "#db2777",
    "#4f46e5",
    "#65a30d",
    "#ea580c",
    "#0d9488",
    "#9333ea",
    "#be123c",
    "#1d4ed8",
  ];

  function getThemeTokens() {
    let cs;
    try {
      cs = getComputedStyle(document.documentElement);
    } catch (_) {
      cs = null;
    }
    const val = (name, fallback) => {
      if (!cs) return fallback;
      const v = cs.getPropertyValue(name);
      return v && v.trim() ? v.trim() : fallback;
    };
    return {
      bg: val("--bg", "#f8fafc"),
      surface: val("--surface", "#ffffff"),
      surfaceSubtle: val("--surface-subtle", "#f1f5f9"),
      surfaceElevated: val("--surface-elevated", "#fcfcfd"),
      border: val("--border", "#e2e8f0"),
      borderStrong: val("--border-strong", "#cbd5e1"),
      text: val("--text", "#0f172a"),
      textSecondary: val("--text-secondary", "#475569"),
      textMuted: val("--text-muted", "#64748b"),
      accent: val("--accent", "#2563eb"),
      techAccent: val("--tech-accent", "#0f766e"),
      emerging: val("--emerging", "#059669"),
      trending: val("--trending", "#2563eb"),
      reactivated: val("--reactivated", "#d97706"),
      stable: val("--stable", "#0284c7"),
      declining: val("--declining", "#dc2626"),
      dormant: val("--dormant", "#64748b"),
    };
  }

  function getPlatformColor(platform, t) {
    const p = String(platform || "").toLowerCase();
    if (p === "reddit") return "#ea580c";
    if (p === "youtube") return "#dc2626";
    if (p === "twitter") return "#0ea5e9";
    if (p === "x") return t.textSecondary;
    return t.dormant;
  }

  function getTopicColor(topicId, indexMap) {
    if (!topicId) return "#94a3b8";
    if (indexMap && indexMap.has(topicId)) {
      return PALETTE[indexMap.get(topicId) % PALETTE.length];
    }
    let h = 0;
    for (let i = 0; i < topicId.length; i++) h = (h * 31 + topicId.charCodeAt(i)) >>> 0;
    return PALETTE[h % PALETTE.length];
  }

  function renderSparkline(series, color, opts = {}) {
    const t = getThemeTokens();
    const strokeColor = color || t.accent;
    const pts = (series || []).map((w) => (typeof w === "number" ? w : Number((w && w.post_count) || 0)));
    const W = 92;
    const H = 28;
    const padX = 3;
    const padY = 4;
    const plotW = W - padX * 2;
    const plotH = H - padY * 2;

    if (pts.length === 0) {
      return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true"><line x1="${padX}" y1="${H - padY}" x2="${W - padX}" y2="${H - padY}" stroke="${t.border}" stroke-width="1.5" /></svg>`;
    }

    if (pts.length === 1) {
      const cy = pts[0] > 0 ? padY + plotH * 0.45 : H - padY;
      return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true"><line x1="${padX}" y1="${cy.toFixed(1)}" x2="${W - padX}" y2="${cy.toFixed(1)}" stroke="${t.border}" stroke-width="1.4" /><circle cx="${(W / 2).toFixed(1)}" cy="${cy.toFixed(1)}" r="2.4" fill="${strokeColor}" /></svg>`;
    }

    const hasBaseline = opts.baseline != null && Number.isFinite(Number(opts.baseline));
    const baselineVal = hasBaseline ? Math.max(0, Number(opts.baseline)) : 0;
    const maxV = Math.max(1, ...pts, baselineVal);

    const yFor = (val) => padY + plotH - (Math.max(0, val) / maxV) * plotH;

    const coords = pts.map((v, i) => {
      const x = padX + (i / (pts.length - 1)) * plotW;
      const y = yFor(v);
      return { x: x.toFixed(1), y: y.toFixed(1) };
    });

    const linePts = coords.map((c) => `${c.x},${c.y}`).join(" ");
    const areaPts = [
      `${coords[0].x},${(H - padY).toFixed(1)}`,
      ...coords.map((c) => `${c.x},${c.y}`),
      `${coords[coords.length - 1].x},${(H - padY).toFixed(1)}`,
    ].join(" ");
    const last = coords[coords.length - 1];

    const baselineLine = hasBaseline
      ? `<line x1="${padX}" y1="${yFor(baselineVal).toFixed(1)}" x2="${W - padX}" y2="${yFor(baselineVal).toFixed(1)}" stroke="${t.textMuted}" stroke-width="1" stroke-dasharray="2.5,2.5" opacity="0.65" />`
      : "";

    return `
      <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true">
        <polygon points="${areaPts}" fill="${strokeColor}" fill-opacity="0.08" />
        ${baselineLine}
        <polyline fill="none" stroke="${strokeColor}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" points="${linePts}" />
        <circle cx="${last.x}" cy="${last.y}" r="2.3" fill="${strokeColor}" />
      </svg>
    `;
  }

  function renderPlatformStackBar(distribution) {
    const t = getThemeTokens();
    const entries = Object.entries(distribution || {}).filter(([, v]) => Number(v) > 0);
    const total = entries.reduce((acc, [, v]) => acc + Number(v), 0);
    if (!total) return `<span class="platform-pill">No source data</span>`;

    const segs = entries
      .map(([plat, cnt]) => {
        const pct = (Number(cnt) / total) * 100;
        const c = getPlatformColor(plat, t);
        return `<span style="width:${pct.toFixed(1)}%;background:${c};" title="${global.PS.escapeHtml(plat)}: ${cnt}"></span>`;
      })
      .join("");

    const labels = entries
      .slice(0, 3)
      .map(([plat, cnt]) => `<span class="platform-pill">${global.PS.escapeHtml(plat)} ${cnt}</span>`)
      .join(" ");

    return `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;"><div class="platform-stack-bar">${segs}</div>${labels}</div>`;
  }

  function renderOverallActivityChart(buckets, container, opts = {}) {
    if (!container) return;
    if (!buckets || !buckets.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No activity in selected range</h3><p>Try expanding the date range or clearing platform filters.</p></div>`;
      return;
    }

    const t = getThemeTokens();
    const W = 920;
    const H = 260;
    const pad = { top: 20, right: 20, bottom: 38, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxCount = Math.max(4, ...buckets.map((b) => Number(b.post_count || 0)));
    const barSlot = plotW / buckets.length;
    const barW = Math.max(4, Math.min(28, barSlot * 0.66));

    let gridSvg = "";
    for (let i = 0; i <= 4; i++) {
      const val = Math.round((maxCount * i) / 4);
      const y = pad.top + plotH - (val / maxCount) * plotH;
      gridSvg += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${t.border}" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${t.textMuted}" font-size="11" font-family="Inter,sans-serif">${val}</text>
      `;
    }

    const linePts = buckets.map((b, i) => {
      const cx = pad.left + (i + 0.5) * barSlot;
      const cy = pad.top + plotH - (Number(b.post_count || 0) / maxCount) * plotH;
      return `${cx.toFixed(1)},${cy.toFixed(1)}`;
    });

    const areaPts = [
      `${(pad.left + 0.5 * barSlot).toFixed(1)},${(pad.top + plotH).toFixed(1)}`,
      ...linePts,
      `${(pad.left + (buckets.length - 0.5) * barSlot).toFixed(1)},${(pad.top + plotH).toFixed(1)}`,
    ].join(" ");

    let barsSvg = "";
    let labelsSvg = "";
    const labelStride = Math.max(1, Math.ceil(buckets.length / 8));

    buckets.forEach((b, i) => {
      const count = Number(b.post_count || 0);
      const cx = pad.left + (i + 0.5) * barSlot;
      const bh = (count / maxCount) * plotH;
      const y = pad.top + plotH - bh;
      const bx = cx - barW / 2;

      barsSvg += `
        <g class="chart-bar-group" data-idx="${i}" style="cursor:pointer;">
          <rect x="${(cx - barSlot / 2).toFixed(1)}" y="${pad.top}" width="${barSlot.toFixed(1)}" height="${plotH}" fill="transparent" />
          <rect x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, bh).toFixed(1)}" rx="3" fill="${t.accent}" fill-opacity="0.24" class="bar-rect" />
          <circle cx="${cx.toFixed(1)}" cy="${y.toFixed(1)}" r="3" fill="${t.accent}" />
        </g>
      `;

      if (i % labelStride === 0 || i === buckets.length - 1) {
        const lbl = opts.granularity === "hour" ? String(b.bucket).slice(11, 16) : global.PS.formatShortDate(b.bucket);
        labelsSvg += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${t.textMuted}" font-size="11">${global.PS.escapeHtml(lbl)}</text>`;
      }
    });

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Discussion activity over time">
        <defs>
          <linearGradient id="psAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${t.accent}" stop-opacity="0.16" />
            <stop offset="100%" stop-color="${t.accent}" stop-opacity="0.01" />
          </linearGradient>
        </defs>
        ${gridSvg}
        <polygon points="${areaPts}" fill="url(#psAreaGrad)" />
        <polyline fill="none" stroke="${t.accent}" stroke-width="2" stroke-linejoin="round" points="${linePts.join(" ")}" />
        ${barsSvg}
        ${labelsSvg}
      </svg>
    `;

    container.querySelectorAll(".chart-bar-group").forEach((g) => {
      const idx = Number(g.getAttribute("data-idx"));
      const b = buckets[idx];
      g.addEventListener("mousemove", (ev) => {
        const plats = Object.entries(b.platform_distribution || {})
          .map(([k, v]) => `${k}: ${v}`)
          .join(" · ");
        const dateStr = opts.granularity === "hour" ? global.PS.formatDateTime(b.bucket) : global.PS.formatDate(b.bucket);
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(dateStr)}</strong><br/>` +
            `Posts: <b>${b.post_count}</b><br/>` +
            `Active topics: ${b.active_topics}` +
            (plats ? `<br/><span style="opacity:0.75;">${global.PS.escapeHtml(plats)}</span>` : "")
        );
      });
      g.addEventListener("mouseleave", global.PS.hideTooltip);
    });
  }

  function renderTopicHistoryChart(windows, container, opts = {}) {
    if (!container) return;
    if (!windows || !windows.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No time-window history</h3><p>Activity window data is unavailable for this selection.</p></div>`;
      return;
    }

    const t = getThemeTokens();
    const isTech = opts.mode === "technical";
    const W = 880;
    const H = 260;
    const pad = { top: 22, right: 20, bottom: 38, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const vals = windows.flatMap((w) =>
      isTech
        ? [Number(w.post_count || 0), Number(w.rolling_average || 0), Number(w.long_rolling_average || 0)]
        : [Number(w.post_count || 0)]
    );
    const maxY = Math.max(3, ...vals);
    const slot = plotW / windows.length;
    const barW = Math.max(5, Math.min(34, slot * 0.62));

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = Math.round((maxY * i) / 4);
      const y = pad.top + plotH - (v / maxY) * plotH;
      grid += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${t.border}" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${t.textMuted}" font-size="11">${v}</text>
      `;
    }

    const shortLine = [];
    const longLine = [];
    let bars = "";
    let cpMarkers = "";
    let xLabels = "";
    const stride = Math.max(1, Math.ceil(windows.length / 8));

    windows.forEach((w, i) => {
      const cx = pad.left + (i + 0.5) * slot;
      const cnt = Number(w.post_count || 0);
      const bh = (cnt / maxY) * plotH;
      const by = pad.top + plotH - bh;
      const growth = Number(w.growth_rate || 0);
      const barColor = isTech
        ? t.techAccent
        : growth > 0.2
        ? t.emerging
        : growth < -0.2
        ? t.declining
        : t.accent;

      bars += `
        <g class="th-bar" data-idx="${i}" style="cursor:pointer;">
          <rect x="${(cx - slot / 2).toFixed(1)}" y="${pad.top}" width="${slot.toFixed(1)}" height="${plotH}" fill="transparent" />
          <rect x="${(cx - barW / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1.5, bh).toFixed(1)}" rx="3" fill="${barColor}" fill-opacity="${isTech ? "0.3" : "0.78"}" />
        </g>
      `;

      const sy = pad.top + plotH - (Number(w.rolling_average || 0) / maxY) * plotH;
      const ly = pad.top + plotH - (Number(w.long_rolling_average || 0) / maxY) * plotH;
      shortLine.push(`${cx.toFixed(1)},${sy.toFixed(1)}`);
      longLine.push(`${cx.toFixed(1)},${ly.toFixed(1)}`);

      if (w.change_point_detected) {
        cpMarkers += `<circle cx="${cx.toFixed(1)}" cy="${Math.max(pad.top + 6, by - 6).toFixed(1)}" r="4.5" fill="${t.declining}" stroke="${t.surface}" stroke-width="1.5" />`;
      }

      if (i % stride === 0 || i === windows.length - 1) {
        xLabels += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${t.textMuted}" font-size="11">${global.PS.escapeHtml(global.PS.formatShortDate(w.time_window))}</text>`;
      }
    });

    const techOverlay = isTech
      ? `
        <polyline fill="none" stroke="${t.textMuted}" stroke-width="1.7" stroke-dasharray="5,4" points="${longLine.join(" ")}" />
        <polyline fill="none" stroke="${t.techAccent}" stroke-width="2.2" stroke-linejoin="round" points="${shortLine.join(" ")}" />
        ${cpMarkers}
      `
      : "";

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Topic discussion history">
        ${grid}
        ${bars}
        ${techOverlay}
        ${xLabels}
      </svg>
    `;

    container.querySelectorAll(".th-bar").forEach((g) => {
      const w = windows[Number(g.getAttribute("data-idx"))];
      g.addEventListener("mousemove", (ev) => {
        if (isTech) {
          global.PS.showTooltip(
            ev,
            `<strong>${global.PS.escapeHtml(global.PS.formatShortDate(w.time_window))}</strong><br/>` +
              `Window count: <b>${w.post_count}</b> (cum: ${w.cumulative_post_count})<br/>` +
              `Short rolling avg: ${global.PS.formatNum(w.rolling_average, 2)}<br/>` +
              `Historical baseline: ${global.PS.formatNum(w.long_rolling_average, 2)}<br/>` +
              `Growth: ${global.PS.formatPct(w.growth_rate)} · Z-score: ${global.PS.formatNum(w.z_score, 2)}<br/>` +
              `CUSUM score: ${global.PS.formatNum(w.change_point_score, 2)}${w.change_point_detected ? " <b>(Change-point)</b>" : ""}`
          );
        } else {
          global.PS.showTooltip(
            ev,
            `<strong>${global.PS.escapeHtml(global.PS.formatDate(w.time_window))}</strong><br/>` +
              `Posts: <b>${w.post_count}</b><br/>` +
              `Change vs baseline: ${global.PS.formatPct(w.growth_rate)}`
          );
        }
      });
      g.addEventListener("mouseleave", global.PS.hideTooltip);
    });
  }

  function renderMinimalActivityChart(windows, container, opts = {}) {
    if (!container) return;
    if (!windows || !windows.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No activity in this range</h3><p>Try expanding the time range to see discussion activity.</p></div>`;
      return;
    }

    const t = getThemeTokens();
    const color =
      opts.color ||
      (opts.status && global.PS && typeof global.PS.statusMeta === "function"
        ? global.PS.statusMeta(opts.status).color
        : t.accent);

    const W = 860;
    const H = 228;
    const pad = { top: 18, right: 18, bottom: 34, left: 42 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const counts = windows.map((w) => Math.max(0, Number(w.post_count || 0)));
    const maxY = Math.max(3, ...counts);
    const slot = plotW / windows.length;
    const barW = Math.max(4, Math.min(30, slot * 0.58));
    const yFor = (v) => pad.top + plotH - (Math.max(0, v) / maxY) * plotH;

    let gridSvg = "";
    const seenTicks = new Set();
    for (let i = 0; i <= 4; i++) {
      const val = Math.round((maxY * i) / 4);
      if (seenTicks.has(val)) continue;
      seenTicks.add(val);
      const y = yFor(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${t.border}" stroke-dasharray="3,3" stroke-opacity="0.8" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${t.textMuted}" font-size="11">${val}</text>
      `;
    }

    const lineCoords = windows.map((w, i) => {
      const cx = pad.left + (i + 0.5) * slot;
      const cy = yFor(Number(w.post_count || 0));
      return { cx, cy };
    });

    const linePts = lineCoords.map((p) => `${p.cx.toFixed(1)},${p.cy.toFixed(1)}`);
    const areaPts =
      lineCoords.length >= 2
        ? [
            `${lineCoords[0].cx.toFixed(1)},${(pad.top + plotH).toFixed(1)}`,
            ...linePts,
            `${lineCoords[lineCoords.length - 1].cx.toFixed(1)},${(pad.top + plotH).toFixed(1)}`,
          ].join(" ")
        : "";

    let barsSvg = "";
    let dotsSvg = "";
    let xLabelsSvg = "";
    const stride = Math.max(1, Math.ceil(windows.length / 7));

    windows.forEach((w, i) => {
      const cnt = Number(w.post_count || 0);
      const cx = pad.left + (i + 0.5) * slot;
      const by = yFor(cnt);
      const bh = Math.max(1.5, pad.top + plotH - by);

      barsSvg += `
        <g class="min-bar" data-idx="${i}" style="cursor:pointer;">
          <rect x="${(cx - slot / 2).toFixed(1)}" y="${pad.top}" width="${slot.toFixed(1)}" height="${plotH}" fill="transparent" />
          <rect x="${(cx - barW / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3.5" fill="${color}" fill-opacity="0.2" />
        </g>
      `;

      if (windows.length <= 28) {
        dotsSvg += `<circle cx="${cx.toFixed(1)}" cy="${by.toFixed(1)}" r="2.6" fill="${color}" stroke="${t.surface}" stroke-width="1.2" style="pointer-events:none;" />`;
      }

      const isLast = i === windows.length - 1;
      const showTick =
        i % stride === 0 ||
        (isLast && (windows.length <= 7 || (windows.length - 1) % stride >= Math.max(1, Math.floor(stride * 0.45))));
      if (showTick) {
        xLabelsSvg += `<text x="${cx.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="${t.textMuted}" font-size="11">${global.PS.escapeHtml(global.PS.formatShortDate(w.time_window))}</text>`;
      }
    });

    const gradId = `psMinGrad_${Math.random().toString(36).slice(2, 8)}`;
    const areaAndLineSvg =
      lineCoords.length >= 2
        ? `
          <polygon points="${areaPts}" fill="url(#${gradId})" />
          <polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${linePts.join(" ")}" />
        `
        : "";

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Activity over time">
        <defs>
          <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${color}" stop-opacity="0.14" />
            <stop offset="100%" stop-color="${color}" stop-opacity="0.01" />
          </linearGradient>
        </defs>
        ${gridSvg}
        <line x1="${pad.left}" y1="${(pad.top + plotH).toFixed(1)}" x2="${W - pad.right}" y2="${(pad.top + plotH).toFixed(1)}" stroke="${t.border}" stroke-width="1" />
        ${areaAndLineSvg}
        ${barsSvg}
        ${dotsSvg}
        ${xLabelsSvg}
      </svg>
    `;

    container.querySelectorAll(".min-bar").forEach((g) => {
      const w = windows[Number(g.getAttribute("data-idx"))];
      g.addEventListener("mousemove", (ev) => {
        const cnt = Number(w.post_count || 0);
        const postWord = cnt === 1 ? "post" : "posts";
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(global.PS.formatDate(w.time_window))}</strong> · ${cnt} ${postWord}`
        );
      });
      g.addEventListener("mouseleave", global.PS.hideTooltip);
    });
  }

  function renderTrendExplanationChart(windows, container, opts = {}) {
    if (!container) return;
    if (!windows || !windows.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No activity windows in range</h3><p>Try expanding the selected time range to view window-by-window activity.</p></div>`;
      return;
    }

    const t = getThemeTokens();
    const showRollingAvg = opts.showRollingAvg !== false;
    const showBaseline = opts.showBaseline !== false;
    const showAnnotations = opts.showAnnotations !== false;
    const annotations = Array.isArray(opts.annotations) ? opts.annotations : [];
    const fallbackBaseline = opts.baselineAverage != null ? Number(opts.baselineAverage) : null;

    const W = 920;
    const hasAnnotations = showAnnotations && annotations.length > 0;
    const H = hasAnnotations ? 304 : 284;
    const pad = {
      top: hasAnnotations ? 42 : 24,
      right: 22,
      bottom: 40,
      left: 54,
    };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const ySeriesValues = [];
    windows.forEach((w) => {
      ySeriesValues.push(Number(w.post_count || 0));
      if (showRollingAvg && w.rolling_average != null) {
        ySeriesValues.push(Number(w.rolling_average));
      }
      if (showBaseline) {
        const bVal = w.long_rolling_average != null ? Number(w.long_rolling_average) : fallbackBaseline;
        if (bVal != null && Number.isFinite(bVal)) ySeriesValues.push(bVal);
      }
    });

    const maxY = Math.max(3, ...ySeriesValues);
    const slot = plotW / windows.length;
    const barW = Math.max(5, Math.min(34, slot * 0.6));

    const yFor = (v) => pad.top + plotH - (Math.max(0, Number(v || 0)) / maxY) * plotH;

    let gridSvg = "";
    for (let i = 0; i <= 4; i++) {
      const val = Math.round((maxY * i) / 4);
      const y = yFor(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${t.border}" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${t.textMuted}" font-size="11" font-family="JetBrains Mono, monospace">${val}</text>
      `;
    }

    const yAxisTitleY = pad.top + plotH / 2;
    const yAxisTitle = `<text x="15" y="${yAxisTitleY.toFixed(1)}" transform="rotate(-90 15 ${yAxisTitleY.toFixed(1)})" text-anchor="middle" fill="${t.textMuted}" font-size="11" font-weight="500">Posts / window</text>`;

    let barsSvg = "";
    let xLabelsSvg = "";
    const rollingPts = [];
    const baselinePts = [];
    const stride = Math.max(1, Math.ceil(windows.length / 8));

    windows.forEach((w, i) => {
      const cx = pad.left + (i + 0.5) * slot;
      const cnt = Number(w.post_count || 0);
      const by = yFor(cnt);
      const bh = Math.max(1.5, pad.top + plotH - by);

      barsSvg += `
        <g class="te-bar" data-idx="${i}" style="cursor:pointer;">
          <rect x="${(cx - slot / 2).toFixed(1)}" y="${pad.top}" width="${slot.toFixed(1)}" height="${plotH}" fill="transparent" />
          <rect x="${(cx - barW / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="${t.accent}" fill-opacity="0.24" stroke="${t.accent}" stroke-opacity="0.35" stroke-width="0.75" />
        </g>
      `;

      if (w.rolling_average != null) {
        rollingPts.push(`${cx.toFixed(1)},${yFor(w.rolling_average).toFixed(1)}`);
      }
      const bVal = w.long_rolling_average != null ? w.long_rolling_average : fallbackBaseline;
      if (bVal != null && Number.isFinite(Number(bVal))) {
        baselinePts.push(`${cx.toFixed(1)},${yFor(bVal).toFixed(1)}`);
      }

      if (i % stride === 0 || i === windows.length - 1) {
        xLabelsSvg += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${t.textMuted}" font-size="11">${global.PS.escapeHtml(global.PS.formatShortDate(w.time_window))}</text>`;
      }
    });

    const baselineLineSvg =
      showBaseline && baselinePts.length >= 2
        ? `<polyline fill="none" stroke="${t.textMuted}" stroke-width="1.7" stroke-dasharray="5,4" points="${baselinePts.join(" ")}" />`
        : showBaseline && baselinePts.length === 1 && fallbackBaseline != null
        ? `<line x1="${pad.left}" y1="${yFor(fallbackBaseline).toFixed(1)}" x2="${W - pad.right}" y2="${yFor(fallbackBaseline).toFixed(1)}" stroke="${t.textMuted}" stroke-width="1.7" stroke-dasharray="5,4" />`
        : "";

    const rollingLineSvg =
      showRollingAvg && rollingPts.length >= 2
        ? `<polyline fill="none" stroke="${t.accent}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" points="${rollingPts.join(" ")}" />`
        : "";

    // Map annotations onto window indices: draw all subtle marker dots,
    // and cap top callout pills to at most 5 well-spaced high-priority events (>= 95px apart).
    let annotationsSvg = "";
    const matchedAnnotations = [];
    if (showAnnotations && annotations.length) {
      const findWindowIdx = (iso) => {
        if (!iso) return -1;
        const target = String(iso);
        let idx = windows.findIndex((w) => String(w.time_window) === target);
        if (idx !== -1) return idx;
        const pref16 = target.slice(0, 16);
        idx = windows.findIndex((w) => String(w.time_window).slice(0, 16) === pref16);
        if (idx !== -1) return idx;
        const pref10 = target.slice(0, 10);
        idx = windows.findIndex((w) => String(w.time_window).slice(0, 10) === pref10);
        return idx;
      };

      const annStyle = (a) => {
        const tp = String(a.type || "").toLowerCase();
        if (tp === "first_detected") return { short: "First seen", color: t.emerging, type: tp };
        if (tp === "change_point") return { short: "Change-pt", color: t.declining, type: tp };
        if (tp === "peak") return { short: "Peak", color: t.trending, type: tp };
        if (tp === "status_change") {
          const stLabel = a.status ? global.PS.statusMeta(a.status).label : "Status";
          return { short: stLabel, color: t.reactivated, type: tp };
        }
        return { short: a.label || "Event", color: t.textSecondary, type: tp };
      };

      const prepared = [];
      annotations.forEach((a, rawIdx) => {
        const wIdx = findWindowIdx(a.time_window);
        if (wIdx < 0) return;
        const style = annStyle(a);
        const cx = pad.left + (wIdx + 0.5) * slot;
        const w = windows[wIdx];
        const markerY = Math.max(pad.top + 4, yFor(w.post_count || 0) - 5);
        const pillW = Math.max(56, style.short.length * 6.5 + 14);
        const pillX = Math.max(pad.left, Math.min(W - pad.right - pillW, cx - pillW / 2));
        prepared.push({
          a,
          rawIdx,
          wIdx,
          cx,
          markerY,
          pillW,
          pillX,
          short: style.short,
          color: style.color,
          type: style.type,
        });
      });

      const firstItem = prepared
        .filter((item) => item.type === "first_detected")
        .sort((x, y) => x.wIdx - y.wIdx)[0];
      const peakItem = prepared
        .filter((item) => item.type === "peak")
        .sort((x, y) => Number(y.a.post_count || 0) - Number(x.a.post_count || 0))[0];
      const shiftItems = prepared
        .filter((item) => item.type === "status_change" || item.type === "change_point")
        .sort((x, y) => {
          if (y.wIdx !== x.wIdx) return y.wIdx - x.wIdx;
          if (x.type === y.type) return 0;
          return x.type === "status_change" ? -1 : 1;
        });
      const otherItems = prepared
        .filter(
          (item) =>
            item.type !== "first_detected" &&
            item.type !== "peak" &&
            item.type !== "status_change" &&
            item.type !== "change_point"
        )
        .sort((x, y) => y.wIdx - x.wIdx);

      const candidates = [firstItem, peakItem, ...shiftItems, ...otherItems].filter(Boolean);
      const pillWinners = [];
      const pillRawIdxSet = new Set();
      const pillWindowSet = new Set();

      candidates.forEach((item) => {
        if (pillWinners.length >= 5) return;
        if (pillRawIdxSet.has(item.rawIdx) || pillWindowSet.has(item.wIdx)) return;
        const tooClose = pillWinners.some(
          (sel) =>
            Math.abs(item.cx - sel.cx) < 95 ||
            (item.pillX < sel.pillX + sel.pillW + 8 && sel.pillX < item.pillX + item.pillW + 8)
        );
        if (tooClose) return;
        pillWinners.push(item);
        pillRawIdxSet.add(item.rawIdx);
        pillWindowSet.add(item.wIdx);
      });

      // Draw non-pill marker dots first, then pill-selected markers + top pills on top
      const py = 12;
      const ordered = [
        ...prepared.filter((item) => !pillRawIdxSet.has(item.rawIdx)).sort((x, y) => x.wIdx - y.wIdx),
        ...pillWinners.sort((x, y) => x.wIdx - y.wIdx),
      ];

      ordered.forEach((item) => {
        const isPill = pillRawIdxSet.has(item.rawIdx);
        const aIdx = matchedAnnotations.length;
        matchedAnnotations.push(item.a);
        if (isPill) {
          annotationsSvg += `
            <g class="te-ann" data-aidx="${aIdx}" style="cursor:pointer;">
              <line x1="${item.cx.toFixed(1)}" y1="${py + 16}" x2="${item.cx.toFixed(1)}" y2="${(pad.top + plotH).toFixed(1)}" stroke="${item.color}" stroke-width="1" stroke-dasharray="2,3" stroke-opacity="0.5" />
              <circle cx="${item.cx.toFixed(1)}" cy="${item.markerY.toFixed(1)}" r="4.2" fill="${item.color}" stroke="${t.surface}" stroke-width="1.5" />
              <rect x="${item.pillX.toFixed(1)}" y="${py}" width="${item.pillW.toFixed(1)}" height="16" rx="4" fill="${t.surface}" stroke="${item.color}" stroke-width="1" />
              <text x="${(item.pillX + item.pillW / 2).toFixed(1)}" y="${py + 11.5}" text-anchor="middle" fill="${item.color}" font-size="10" font-weight="600">${global.PS.escapeHtml(item.short)}</text>
            </g>
          `;
        } else {
          annotationsSvg += `
            <g class="te-ann" data-aidx="${aIdx}" style="cursor:pointer;">
              <circle cx="${item.cx.toFixed(1)}" cy="${item.markerY.toFixed(1)}" r="3.4" fill="${item.color}" fill-opacity="0.85" stroke="${t.surface}" stroke-width="1.2" />
            </g>
          `;
        }
      });
    }

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Topic trend statistical evidence chart">
        ${yAxisTitle}
        ${gridSvg}
        <line x1="${pad.left}" y1="${(pad.top + plotH).toFixed(1)}" x2="${W - pad.right}" y2="${(pad.top + plotH).toFixed(1)}" stroke="${t.borderStrong}" stroke-width="1" />
        ${barsSvg}
        ${baselineLineSvg}
        ${rollingLineSvg}
        ${annotationsSvg}
        ${xLabelsSvg}
      </svg>
    `;

    container.querySelectorAll(".te-bar").forEach((g) => {
      const w = windows[Number(g.getAttribute("data-idx"))];
      g.addEventListener("mousemove", (ev) => {
        const bVal = w.long_rolling_average != null ? w.long_rolling_average : fallbackBaseline;
        const stCode = w.trend_status || w.status;
        const stLabel = stCode ? global.PS.statusMeta(stCode).label : null;
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(global.PS.formatDateTime(w.time_window))}</strong><br/>` +
            `Window posts: <b>${w.post_count ?? 0}</b>` +
            (w.cumulative_post_count != null ? ` · Cumulative: ${w.cumulative_post_count}` : "") +
            `<br/>` +
            (w.arrival_rate != null ? `Arrival rate: ${global.PS.formatRate(w.arrival_rate)}<br/>` : "") +
            `Rolling avg: ${global.PS.formatNum(w.rolling_average, 2)} · Baseline: ${global.PS.formatNum(bVal, 2)}<br/>` +
            `Growth: ${global.PS.formatPct(w.growth_rate, 1)} · Z-score: ${global.PS.formatNum(w.z_score, 2)}<br/>` +
            `CUSUM score: ${global.PS.formatNum(w.change_point_score, 2)}${w.change_point_detected ? " <b>(Change-point)</b>" : ""}` +
            (stLabel ? `<br/>Window status: <b>${global.PS.escapeHtml(stLabel)}</b>` : "")
        );
      });
      g.addEventListener("mouseleave", global.PS.hideTooltip);
    });

    container.querySelectorAll(".te-ann").forEach((g) => {
      const a = matchedAnnotations[Number(g.getAttribute("data-aidx"))];
      if (!a) return;
      g.addEventListener("mousemove", (ev) => {
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(a.label || a.type)}</strong><br/>` +
            `${global.PS.escapeHtml(global.PS.formatDateTime(a.time_window))}<br/>` +
            `Posts in window: <b>${a.post_count ?? 0}</b>` +
            (a.status ? ` · Status: ${global.PS.escapeHtml(global.PS.statusMeta(a.status).label)}` : "")
        );
      });
      g.addEventListener("mouseleave", global.PS.hideTooltip);
    });
  }

  function renderEmbeddingScatter(data, container, opts = {}) {
    if (!container) return;
    if (!data || !data.available || !data.points || !data.points.length) {
      container.innerHTML = `<div class="empty-panel"><h3>Embedding projection unavailable</h3><p>${global.PS.escapeHtml(
        (data && data.reason) || "Post embeddings were not found."
      )}</p></div>`;
      return;
    }

    const t = getThemeTokens();
    const W = 820;
    const H = 430;
    const pad = 28;
    const allX = [...data.points.map((p) => p.x), ...(data.centroids || []).map((c) => c.x)];
    const allY = [...data.points.map((p) => p.y), ...(data.centroids || []).map((c) => c.y)];
    const minX = Math.min(...allX);
    const maxX = Math.max(...allX);
    const minY = Math.min(...allY);
    const maxY = Math.max(...allY);
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;

    const sx = (x) => pad + ((x - minX) / spanX) * (W - 2 * pad);
    const sy = (y) => H - pad - ((y - minY) / spanY) * (H - 2 * pad);

    const topicIndex = new Map();
    (data.centroids || []).forEach((c, idx) => topicIndex.set(c.topic_id, idx));

    const selectedTopic = opts.selectedTopicId || null;
    const showOutliers = opts.showOutliers !== false;

    let outliersSvg = "";
    let assignedSvg = "";
    data.points.forEach((p, idx) => {
      const cx = sx(p.x).toFixed(1);
      const cy = sy(p.y).toFixed(1);
      if (p.is_outlier) {
        if (!showOutliers) return;
        const op = selectedTopic ? 0.2 : 0.48;
        outliersSvg += `<circle class="emb-pt" data-idx="${idx}" cx="${cx}" cy="${cy}" r="3.2" fill="${t.textMuted}" fill-opacity="${op}" />`;
      } else {
        const col = getTopicColor(p.topic_id, topicIndex);
        const isSel = !selectedTopic || selectedTopic === p.topic_id;
        const op = isSel ? 0.85 : 0.14;
        const r = selectedTopic === p.topic_id ? 4.8 : 3.9;
        assignedSvg += `<circle class="emb-pt" data-idx="${idx}" cx="${cx}" cy="${cy}" r="${r}" fill="${col}" fill-opacity="${op}" stroke="${t.surface}" stroke-width="0.6" style="cursor:pointer;" />`;
      }
    });

    let centroidsSvg = "";
    (data.centroids || []).forEach((c, idx) => {
      const cx = sx(c.x);
      const cy = sy(c.y);
      const col = getTopicColor(c.topic_id, topicIndex);
      const isSel = !selectedTopic || selectedTopic === c.topic_id;
      const op = isSel ? 1 : 0.28;
      centroidsSvg += `
        <g class="emb-centroid" data-cidx="${idx}" style="cursor:pointer;opacity:${op};">
          <polygon points="${cx},${cy - 7} ${cx + 7},${cy} ${cx},${cy + 7} ${cx - 7},${cy}" fill="${col}" stroke="${t.text}" stroke-width="1.6" />
        </g>
      `;
    });

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="background:${t.surfaceElevated};border:1px solid ${t.border};border-radius:8px;" role="img" aria-label="2D embedding projection scatter plot">
        <line x1="${pad}" y1="${H / 2}" x2="${W - pad}" y2="${H / 2}" stroke="${t.border}" stroke-width="1" stroke-opacity="0.6" />
        <line x1="${W / 2}" y1="${pad}" x2="${W / 2}" y2="${H - pad}" stroke="${t.border}" stroke-width="1" stroke-opacity="0.6" />
        ${outliersSvg}
        ${assignedSvg}
        ${centroidsSvg}
      </svg>
    `;

    container.querySelectorAll(".emb-pt").forEach((el) => {
      const p = data.points[Number(el.getAttribute("data-idx"))];
      el.addEventListener("mousemove", (ev) => {
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(p.topic_name || "Unassigned / Outlier")}</strong><br/>` +
            `<span class="mono" style="font-size:11px;opacity:0.75;">${global.PS.escapeHtml(p.post_id)}${p.subreddit ? ` · r/${global.PS.escapeHtml(p.subreddit)}` : ""}</span><br/>` +
            `${global.PS.escapeHtml(p.text_snippet || "")}`
        );
      });
      el.addEventListener("mouseleave", global.PS.hideTooltip);
      el.addEventListener("click", () => {
        if (p.topic_id && opts.onSelectTopic) opts.onSelectTopic(p.topic_id);
      });
    });

    container.querySelectorAll(".emb-centroid").forEach((el) => {
      const c = data.centroids[Number(el.getAttribute("data-cidx"))];
      el.addEventListener("mousemove", (ev) => {
        global.PS.showTooltip(
          ev,
          `<strong>Centroid: ${global.PS.escapeHtml(c.topic_name)}</strong><br/>` +
            `<span class="mono" style="font-size:11px;opacity:0.75;">${global.PS.escapeHtml(c.topic_id)}</span> · ${c.post_count} posts · ${global.PS.escapeHtml(c.current_status)}`
        );
      });
      el.addEventListener("mouseleave", global.PS.hideTooltip);
      el.addEventListener("click", () => {
        if (opts.onSelectTopic) opts.onSelectTopic(c.topic_id);
      });
    });
  }

  function renderEvolutionGraph(evoData, container, opts = {}) {
    if (!container) return;
    const nodes = (evoData && evoData.nodes) || [];
    const edges = (evoData && evoData.edges) || [];
    if (!nodes.length) {
      container.innerHTML = `<div class="empty-panel"><h3>No topic identity transitions</h3><p>Evolution events will appear here after multiple clustering passes.</p></div>`;
      return;
    }

    const t = getThemeTokens();
    const W = 900;
    const padLeft = 48;
    const padRight = 240;
    const padY = 42;

    const tsSet = new Set();
    nodes.forEach((n) => {
      if (n.first_seen) tsSet.add(String(n.first_seen).slice(0, 10));
    });
    edges.forEach((e) => {
      if (e.timestamp) tsSet.add(String(e.timestamp).slice(0, 10));
    });
    const dates = Array.from(tsSet).sort();
    const minT = dates.length ? new Date(dates[0]).getTime() : 0;
    const maxT = dates.length ? new Date(dates[dates.length - 1]).getTime() : 1;
    const spanT = maxT - minT || 1;

    const sortedNodes = [...nodes].sort((a, b) => {
      const ta = a.first_seen || "";
      const tb = b.first_seen || "";
      if (ta !== tb) return ta < tb ? -1 : 1;
      return (b.post_count || 0) - (a.post_count || 0);
    });

    const rowH = 38;
    const H = Math.max(280, padY * 2 + sortedNodes.length * rowH);

    const xForTime = (iso) => {
      if (!iso || spanT === 0) return padLeft;
      const tm = new Date(String(iso).slice(0, 10)).getTime();
      if (Number.isNaN(tm)) return padLeft;
      return padLeft + ((tm - minT) / spanT) * (W - padLeft - padRight);
    };

    const nodePos = new Map();
    sortedNodes.forEach((n, idx) => {
      const y = padY + idx * rowH + 14;
      const x1 = xForTime(n.first_seen);
      const x2 = Math.max(x1 + 28, xForTime(n.last_seen));
      nodePos.set(n.topic_id, { x1, x2, y, node: n });
    });

    const relColors = {
      continuation: t.stable,
      split: t.reactivated,
      merge: "#7c3aed",
    };

    let edgesSvg = "";
    edges.forEach((e, idx) => {
      const src = nodePos.get(e.previous_topic_id);
      const dst = nodePos.get(e.current_topic_id);
      if (!src || !dst) return;
      const col = relColors[e.relationship_type] || t.dormant;
      const ex = xForTime(e.timestamp);

      if (e.previous_topic_id === e.current_topic_id) {
        edgesSvg += `<circle class="evo-edge-el" data-eidx="${idx}" cx="${ex.toFixed(1)}" cy="${src.y.toFixed(1)}" r="4.5" fill="${col}" stroke="${t.surface}" stroke-width="1.5" style="cursor:pointer;" />`;
      } else {
        const sx = Math.min(src.x2, ex);
        const dx = Math.max(dst.x1, ex);
        const mx = (sx + dx) / 2;
        const dPath = `M ${sx.toFixed(1)} ${src.y.toFixed(1)} C ${mx.toFixed(1)} ${src.y.toFixed(1)}, ${mx.toFixed(1)} ${dst.y.toFixed(1)}, ${dx.toFixed(1)} ${dst.y.toFixed(1)}`;
        edgesSvg += `<path class="evo-edge-el" data-eidx="${idx}" d="${dPath}" fill="none" stroke="${col}" stroke-width="2.2" stroke-dasharray="${e.relationship_type === "split" ? "5,3" : "none"}" style="cursor:pointer;" />`;
      }
    });

    let nodesSvg = "";
    const selectedId = opts.selectedTopicId || null;
    sortedNodes.forEach((n) => {
      const pos = nodePos.get(n.topic_id);
      const sm = global.PS.statusMeta(n.lifecycle_badge || n.current_status);
      const isSel = selectedId === n.topic_id;
      const lineStroke = isSel ? t.text : sm.color;
      nodesSvg += `
        <g class="evo-node-el" data-tid="${global.PS.escapeHtml(n.topic_id)}" style="cursor:pointer;">
          <line x1="${pos.x1.toFixed(1)}" y1="${pos.y.toFixed(1)}" x2="${pos.x2.toFixed(1)}" y2="${pos.y.toFixed(1)}" stroke="${lineStroke}" stroke-width="${isSel ? 5 : 3}" stroke-opacity="0.35" stroke-linecap="round" />
          <circle cx="${pos.x1.toFixed(1)}" cy="${pos.y.toFixed(1)}" r="${isSel ? 6 : 4.5}" fill="${sm.color}" stroke="${t.surface}" stroke-width="1.5" />
          <circle cx="${pos.x2.toFixed(1)}" cy="${pos.y.toFixed(1)}" r="${isSel ? 6 : 4.5}" fill="${sm.color}" stroke="${t.surface}" stroke-width="1.5" />
          <text x="${(pos.x2 + 10).toFixed(1)}" y="${(pos.y + 4).toFixed(1)}" fill="${isSel ? t.text : t.textSecondary}" font-size="11.5" font-weight="${isSel ? "700" : "500"}">
            ${global.PS.escapeHtml((n.topic_name || n.topic_id).slice(0, 30))}${(n.topic_name || "").length > 30 ? "…" : ""}
          </text>
        </g>
      `;
    });

    const axisLabels = dates.length
      ? `<text x="${padLeft}" y="${H - 12}" text-anchor="start" fill="${t.textMuted}" font-size="11">${global.PS.escapeHtml(dates[0])}</text>
         <text x="${W - padRight}" y="${H - 12}" text-anchor="end" fill="${t.textMuted}" font-size="11">${global.PS.escapeHtml(dates[dates.length - 1])}</text>`
      : "";

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="background:${t.surfaceElevated};border:1px solid ${t.border};border-radius:8px;" role="img" aria-label="Topic identity evolution timeline">
        <line x1="${padLeft}" y1="${H - 28}" x2="${W - padRight}" y2="${H - 28}" stroke="${t.border}" />
        ${axisLabels}
        ${nodesSvg}
        ${edgesSvg}
      </svg>
    `;

    container.querySelectorAll(".evo-edge-el").forEach((el) => {
      const e = edges[Number(el.getAttribute("data-eidx"))];
      el.addEventListener("mousemove", (ev) => {
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(e.relationship_type.toUpperCase())}</strong> · ${global.PS.formatShortDate(e.timestamp)}<br/>` +
            `${global.PS.escapeHtml(e.previous_topic_name)} &rarr; ${global.PS.escapeHtml(e.current_topic_name)}<br/>` +
            `Composite similarity: <b>${global.PS.formatNum(e.similarity_score, 3)}</b>` +
            (e.cosine_similarity != null ? ` · Cosine: ${global.PS.formatNum(e.cosine_similarity, 3)}` : "")
        );
      });
      el.addEventListener("mouseleave", global.PS.hideTooltip);
    });

    container.querySelectorAll(".evo-node-el").forEach((el) => {
      const tid = el.getAttribute("data-tid");
      const n = nodes.find((x) => x.topic_id === tid);
      el.addEventListener("mousemove", (ev) => {
        if (!n) return;
        global.PS.showTooltip(
          ev,
          `<strong>${global.PS.escapeHtml(n.topic_name)}</strong><br/>` +
            `<span class="mono" style="font-size:11px;opacity:0.75;">${global.PS.escapeHtml(n.topic_id)}</span> · ${n.post_count} posts · ${global.PS.escapeHtml(n.lifecycle_label)}`
        );
      });
      el.addEventListener("mouseleave", global.PS.hideTooltip);
      el.addEventListener("click", () => {
        if (opts.onSelectTopic) opts.onSelectTopic(tid);
      });
    });
  }

  function renderVectorStrip(values) {
    if (!values || !values.length) return "";
    const maxAbs = Math.max(0.01, ...values.map((v) => Math.abs(v)));
    return `<div class="vector-strip">${values
      .map((v) => {
        const intensity = Math.min(1, Math.abs(v) / maxAbs);
        const bg =
          v >= 0
            ? `rgba(15, 118, 110, ${(0.18 + 0.82 * intensity).toFixed(2)})`
            : `rgba(220, 38, 38, ${(0.18 + 0.82 * intensity).toFixed(2)})`;
        return `<div class="vector-cell" style="background:${bg};" title="${v}"></div>`;
      })
      .join("")}</div>`;
  }

  global.PSCharts = {
    PALETTE,
    getTopicColor,
    renderSparkline,
    renderPlatformStackBar,
    renderOverallActivityChart,
    renderTopicHistoryChart,
    renderMinimalActivityChart,
    renderTrendExplanationChart,
    renderEmbeddingScatter,
    renderEvolutionGraph,
    renderVectorStrip,
  };
})(window);
