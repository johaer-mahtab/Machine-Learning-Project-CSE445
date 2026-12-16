/* PulseStream Intelligence — Application Shell, Router & Theme Controller */
(function () {
  "use strict";

  const { escapeHtml, ApiClient, getTheme, toggleTheme } = window.PS;

  const TECHNICAL_VIEWS = [
    "pipeline",
    "clustering",
    "identification",
    "evolution",
    "trends",
    "configuration",
  ];

  const router = {
    section: "topics", // "topics" | "trends" | "technical"
    lastUserSection: "topics", // "topics" | "trends"
    subView: null, // for technical: one of TECHNICAL_VIEWS
    topicId: null, // for #topics/{id}, #trends/{id}, or #technical/trends/{id}
    renderSeq: 0,
    lastSyncedHash: null,
  };

  function closeMobileDrawer() {
    const drawer = document.getElementById("mobile-nav-drawer");
    const btn = document.getElementById("mobile-menu-btn");
    if (drawer) drawer.classList.add("hidden");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function toggleMobileDrawer() {
    const drawer = document.getElementById("mobile-nav-drawer");
    const btn = document.getElementById("mobile-menu-btn");
    if (!drawer) return;
    const isHidden = drawer.classList.toggle("hidden");
    if (btn) btn.setAttribute("aria-expanded", String(!isHidden));
  }

  function syncThemeToggleButton() {
    const btn = document.getElementById("theme-toggle-btn");
    if (!btn) return;
    const isDark = getTheme() === "dark";
    btn.setAttribute("title", isDark ? "Switch to light mode" : "Switch to dark mode");
    btn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
    btn.setAttribute("aria-pressed", String(isDark));
  }

  function updateNavState() {
    const isTopics = router.section === "topics";
    const isTrends = router.section === "trends";
    const isTech = router.section === "technical";

    document.body.classList.toggle("section-topics", isTopics);
    document.body.classList.toggle("section-trends", isTrends);
    document.body.classList.toggle("mode-technical", isTech);
    document.body.classList.toggle("mode-user", !isTech);

    const userPrimaryNav = document.getElementById("user-primary-nav");
    if (userPrimaryNav) {
      userPrimaryNav.classList.toggle("hidden", isTech);
    }

    document.querySelectorAll(".workspace-switcher [data-workspace]").forEach((btn) => {
      const ws = btn.getAttribute("data-workspace");
      const active = (ws === "technical" && isTech) || (ws === "user" && !isTech);
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    document
      .querySelectorAll(".primary-nav-btn[data-section], .mobile-nav-item[data-section]")
      .forEach((btn) => {
        const sec = btn.getAttribute("data-section");
        const active = sec === router.section;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-current", active ? "page" : "false");
      });

    const techSubnav = document.getElementById("tech-subnav");
    if (techSubnav) {
      techSubnav.classList.toggle("hidden", !isTech);
      const currentTechView = TECHNICAL_VIEWS.includes(router.subView) ? router.subView : "pipeline";
      techSubnav.querySelectorAll("[data-tech-view]").forEach((btn) => {
        const active = isTech && btn.getAttribute("data-tech-view") === currentTechView;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-current", active ? "page" : "false");
      });
    }
  }

  function renderLoadingSkeleton(container) {
    container.innerHTML = `
      <div class="loading-shell">
        <div class="skeleton skeleton-title"></div>
        <div class="kpi-grid-4">
          <div class="skeleton skeleton-card"></div>
          <div class="skeleton skeleton-card"></div>
          <div class="skeleton skeleton-card"></div>
          <div class="skeleton skeleton-card"></div>
        </div>
        <div class="skeleton skeleton-chart"></div>
      </div>
    `;
  }

  async function refreshHealthStatus() {
    const dot = document.getElementById("header-health-dot");
    const srcChip = document.getElementById("header-source-badge");

    try {
      const health = await ApiClient.getHealth();
      const statusLabel = health.database_connected
        ? `PostgreSQL · ${health.topic_count} topics`
        : `${health.source || "Snapshot"} · ${health.topic_count} topics`;
      if (dot) dot.className = "health-dot ok";
      if (srcChip) srcChip.textContent = statusLabel;
    } catch (_) {
      if (dot) dot.className = "health-dot error";
      if (srcChip) srcChip.textContent = "Offline";
    }
  }

  function syncHash(replace = false) {
    let nextHash = "#topics";
    if (router.section === "topics") {
      nextHash = router.topicId ? `#topics/${encodeURIComponent(router.topicId)}` : "#topics";
    } else if (router.section === "trends") {
      nextHash = router.topicId ? `#trends/${encodeURIComponent(router.topicId)}` : "#trends";
    } else if (router.section === "technical") {
      const v = TECHNICAL_VIEWS.includes(router.subView) ? router.subView : "pipeline";
      nextHash =
        v === "trends" && router.topicId
          ? `#technical/trends/${encodeURIComponent(router.topicId)}`
          : `#technical/${v}`;
    }

    router.lastSyncedHash = nextHash;
    if (window.location.hash !== nextHash) {
      if (replace && window.history && window.history.replaceState) {
        window.history.replaceState(null, "", nextHash);
      } else {
        window.location.hash = nextHash;
      }
    }
  }

  function createContext() {
    return {
      navigate,
      openTopicDetail: (topicId) => {
        if (!topicId) return;
        router.section = "topics";
        router.lastUserSection = "topics";
        router.subView = null;
        router.topicId = String(topicId);
        syncHash();
        renderActiveView();
        window.scrollTo({ top: 0, behavior: "auto" });
      },
      openTrendDetail: (topicId) => {
        if (!topicId) return;
        router.section = "trends";
        router.lastUserSection = "trends";
        router.subView = null;
        router.topicId = String(topicId);
        syncHash();
        renderActiveView();
        window.scrollTo({ top: 0, behavior: "auto" });
      },
      openTechnicalTrend: (topicId) => {
        router.section = "technical";
        router.subView = "trends";
        router.topicId = topicId ? String(topicId) : null;
        syncHash();
        renderActiveView();
        window.scrollTo({ top: 0, behavior: "auto" });
      },
      goBackToTopics: () => {
        navigate("topics");
      },
      goBackToTrends: () => {
        navigate("trends");
      },
    };
  }

  async function renderActiveView() {
    const seq = ++router.renderSeq;
    updateNavState();
    const container = document.getElementById("workspace-main");
    if (!container) return;
    renderLoadingSkeleton(container);

    const ctx = createContext();

    try {
      if (router.section === "topics") {
        if (!window.PSTopics) throw new Error("Topics module failed to load.");
        if (router.topicId) {
          await window.PSTopics.renderTopicDetail(container, ctx, router.topicId);
        } else {
          await window.PSTopics.renderTopicsOverview(container, ctx);
        }
      } else if (router.section === "trends") {
        if (!window.PSTrends) throw new Error("Trends module failed to load.");
        if (router.topicId) {
          await window.PSTrends.renderTrendDetail(container, ctx, router.topicId);
        } else {
          await window.PSTrends.renderTrendsOverview(container, ctx);
        }
      } else if (router.section === "technical") {
        if (!window.PSTechnical) throw new Error("Technical Analysis module failed to load.");
        const view = TECHNICAL_VIEWS.includes(router.subView) ? router.subView : "pipeline";
        if (view === "pipeline") await window.PSTechnical.renderPipeline(container);
        else if (view === "clustering") await window.PSTechnical.renderClustering(container);
        else if (view === "identification") await window.PSTechnical.renderTopicIdentification(container);
        else if (view === "evolution") await window.PSTechnical.renderEvolution(container);
        else if (view === "trends") await window.PSTechnical.renderTrendAnalysis(container, router.topicId);
        else if (view === "configuration") await window.PSTechnical.renderConfiguration(container);
        else await window.PSTechnical.renderPipeline(container);
      }

      if (seq !== router.renderSeq) return;
    } catch (err) {
      if (seq !== router.renderSeq) return;
      container.innerHTML = `
        <div class="empty-panel">
          <h3>Could not load this view</h3>
          <p>${escapeHtml(err && err.message ? err.message : "Unexpected error fetching data.")}</p>
          <button id="err-retry-btn" class="btn btn-primary" type="button">Retry</button>
        </div>
      `;
      const retry = container.querySelector("#err-retry-btn");
      if (retry) retry.addEventListener("click", renderActiveView);
    }
  }

  function navigate(section, subViewOrId, topicId) {
    closeMobileDrawer();
    window.PS.hideTooltip();

    if (section === "overview") {
      section = "topics";
      subViewOrId = null;
    }

    if (section === "trends") {
      router.section = "trends";
      router.lastUserSection = "trends";
      router.subView = null;
      router.topicId = subViewOrId ? String(subViewOrId) : null;
    } else if (section === "technical") {
      router.section = "technical";
      router.subView = TECHNICAL_VIEWS.includes(subViewOrId) ? subViewOrId : "pipeline";
      router.topicId = router.subView === "trends" && topicId ? String(topicId) : null;
    } else {
      router.section = "topics";
      router.lastUserSection = "topics";
      router.subView = null;
      router.topicId = subViewOrId ? String(subViewOrId) : null;
    }

    syncHash();
    renderActiveView();
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  function parseHash() {
    const raw = (window.location.hash || "").replace(/^#/, "").trim();
    if (!raw) {
      router.section = "topics";
      router.lastUserSection = "topics";
      router.subView = null;
      router.topicId = null;
      return;
    }

    const parts = raw.split("/").filter(Boolean);
    const head = (parts[0] || "").toLowerCase();

    // Legacy #overview/* hash redirects
    if (head === "overview") {
      const second = (parts[1] || "").toLowerCase();
      if (second === "trending" || second === "emerging") {
        router.section = "trends";
        router.lastUserSection = "trends";
        router.subView = null;
        router.topicId = null;
      } else if (second === "topic" && parts[2]) {
        router.section = "topics";
        router.lastUserSection = "topics";
        router.subView = null;
        router.topicId = decodeURIComponent(parts[2]);
      } else {
        router.section = "topics";
        router.lastUserSection = "topics";
        router.subView = null;
        router.topicId = null;
      }
      syncHash(true);
      return;
    }

    if (head === "topics") {
      router.section = "topics";
      router.lastUserSection = "topics";
      router.subView = null;
      router.topicId = parts[1] ? decodeURIComponent(parts[1]) : null;
      return;
    }

    if (head === "trends") {
      router.section = "trends";
      router.lastUserSection = "trends";
      router.subView = null;
      router.topicId = parts[1] ? decodeURIComponent(parts[1]) : null;
      return;
    }

    if (head === "technical") {
      const sub = (parts[1] || "").toLowerCase();
      router.section = "technical";
      router.subView = TECHNICAL_VIEWS.includes(sub) ? sub : "pipeline";
      router.topicId = router.subView === "trends" && parts[2] ? decodeURIComponent(parts[2]) : null;
      return;
    }

    // Fallback to default landing view
    router.section = "topics";
    router.lastUserSection = "topics";
    router.subView = null;
    router.topicId = null;
  }

  function bindGlobalEvents() {
    const brandLink = document.getElementById("brand-home-link");
    if (brandLink) {
      brandLink.addEventListener("click", (ev) => {
        ev.preventDefault();
        navigate("topics");
      });
    }

    document.querySelectorAll(".workspace-switcher [data-workspace]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ws = btn.getAttribute("data-workspace");
        if (ws === "technical") {
          navigate("technical", router.subView || "pipeline", router.topicId);
        } else {
          navigate(router.lastUserSection || "topics");
        }
      });
    });

    document.querySelectorAll("[data-section]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetSection = btn.getAttribute("data-section");
        if (targetSection === "technical") {
          navigate("technical", router.subView || "pipeline", router.topicId);
        } else {
          navigate(targetSection);
        }
      });
    });

    document.querySelectorAll("#tech-subnav [data-tech-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const view = btn.getAttribute("data-tech-view");
        navigate("technical", view);
      });
    });

    const themeBtn = document.getElementById("theme-toggle-btn");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        toggleTheme();
        syncThemeToggleButton();
      });
    }

    const refreshBtn = document.getElementById("refresh-all-btn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", async () => {
        refreshBtn.classList.add("spinning");
        refreshBtn.disabled = true;
        try {
          await refreshHealthStatus();
          await renderActiveView();
        } finally {
          refreshBtn.classList.remove("spinning");
          refreshBtn.disabled = false;
        }
      });
    }

    const mobileBtn = document.getElementById("mobile-menu-btn");
    if (mobileBtn) {
      mobileBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        toggleMobileDrawer();
      });
    }

    document.addEventListener("click", (ev) => {
      const drawer = document.getElementById("mobile-nav-drawer");
      const mobileBtnEl = document.getElementById("mobile-menu-btn");
      if (
        drawer &&
        !drawer.classList.contains("hidden") &&
        !drawer.contains(ev.target) &&
        mobileBtnEl &&
        !mobileBtnEl.contains(ev.target)
      ) {
        closeMobileDrawer();
      }
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeMobileDrawer();
    });

    window.addEventListener("hashchange", () => {
      if (window.location.hash === router.lastSyncedHash) {
        router.lastSyncedHash = null;
        return;
      }
      router.lastSyncedHash = null;
      parseHash();
      renderActiveView();
    });

    window.addEventListener("ps:themechange", () => {
      syncThemeToggleButton();
      renderActiveView();
    });
  }

  async function init() {
    syncThemeToggleButton();
    parseHash();
    bindGlobalEvents();
    await refreshHealthStatus();
    await renderActiveView();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
