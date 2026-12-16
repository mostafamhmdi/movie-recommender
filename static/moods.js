/* Mood Tree — interactive 3-level branching vibe explorer (Discover mode). */

const STORY_PREFILL_KEY = "cinevault.story.prefill";

const state = {
  built: false,
  container: null,
  api: {},
  els: {},
  tree: null,
  treeLoading: false,
  treeError: null,
  rootId: null,
  branchId: null,
  leafId: null,
  variant: "balanced",
  under105: false,
  requestSeq: 0,
  loadingMovies: false,
  resultsError: null,
  lastResult: null,
};

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function nodesMap() {
  return (state.tree && state.tree.nodes) || {};
}

function rootsList() {
  return (state.tree && state.tree.roots) || [];
}

function pathFor(nodeId) {
  const nodes = nodesMap();
  const path = [];
  let cur = nodes[nodeId] || null;
  while (cur) {
    path.unshift(cur);
    cur = cur.parent_id ? nodes[cur.parent_id] : null;
  }
  return path;
}

function activeNode() {
  const nodes = nodesMap();
  const id = state.leafId || state.branchId || null;
  return id ? nodes[id] || null : null;
}

function buildMarkup() {
  return `
  <div class="mood-shell">
    <header class="mood-head">
      <div class="mood-head-copy">
        <p class="mood-eyebrow"><span aria-hidden="true"></span>Mood Tree · Qwen3 vector map</p>
        <h1 class="mood-title">Follow a mood.</h1>
        <p class="mood-lede">
          Six instincts branch into eighteen currents and thirty-six exact feelings.
          Pick a path — films resolve instantly from precomputed local vectors.
        </p>
      </div>
      <button type="button" class="mood-surprise-btn" id="mood-surprise-btn">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
          <polyline points="16 3 21 3 21 8"></polyline>
          <line x1="4" y1="20" x2="21" y2="3"></line>
          <polyline points="21 16 21 21 16 21"></polyline>
          <line x1="15" y1="15" x2="21" y2="21"></line>
          <line x1="4" y1="4" x2="9" y2="9"></line>
        </svg>
        <span>Surprise Path</span>
      </button>
    </header>

    <nav class="mood-breadcrumb" id="mood-breadcrumb" aria-label="Mood path"></nav>

    <div class="mood-tree" id="mood-tree">
      <div class="mood-tree-loading hidden" id="mood-tree-loading">
        <span class="mood-loader" aria-hidden="true"></span>
        <p>Opening the mood atlas…</p>
      </div>
      <div class="mood-tree-error hidden" id="mood-tree-error"></div>
      <div class="mood-roots" id="mood-roots"></div>
      <div class="mood-branches-wrap hidden" id="mood-branches-wrap">
        <div class="mood-level-head">
          <span class="mood-level-num">02</span>
          <h2 id="mood-branch-heading">Choose a current</h2>
        </div>
        <div class="mood-branches" id="mood-branches"></div>
        <div class="mood-leaves-wrap hidden" id="mood-leaves-wrap">
          <div class="mood-level-head">
            <span class="mood-level-num">03</span>
            <h2 id="mood-leaf-heading">Find the exact feeling</h2>
            <button type="button" class="mood-branch-all" id="mood-explore-branch">
              Explore this whole branch
            </button>
          </div>
          <div class="mood-leaves" id="mood-leaves"></div>
        </div>
      </div>
    </div>

    <section class="mood-results" id="mood-results" aria-live="polite">
      <header class="mood-results-head" id="mood-results-head"></header>
      <div class="mood-controls" id="mood-controls"></div>
      <div class="mood-grid movie-grid" id="mood-grid"></div>
    </section>
  </div>`;
}

function cacheEls() {
  const c = state.container;
  state.els = {
    surprise: c.querySelector("#mood-surprise-btn"),
    breadcrumb: c.querySelector("#mood-breadcrumb"),
    treeLoading: c.querySelector("#mood-tree-loading"),
    treeError: c.querySelector("#mood-tree-error"),
    roots: c.querySelector("#mood-roots"),
    branchesWrap: c.querySelector("#mood-branches-wrap"),
    branchHeading: c.querySelector("#mood-branch-heading"),
    branches: c.querySelector("#mood-branches"),
    leavesWrap: c.querySelector("#mood-leaves-wrap"),
    leafHeading: c.querySelector("#mood-leaf-heading"),
    exploreBranch: c.querySelector("#mood-explore-branch"),
    leaves: c.querySelector("#mood-leaves"),
    resultsHead: c.querySelector("#mood-results-head"),
    controls: c.querySelector("#mood-controls"),
    grid: c.querySelector("#mood-grid"),
    results: c.querySelector("#mood-results"),
  };
}

function renderBreadcrumb() {
  const el = state.els.breadcrumb;
  if (!el) return;
  const nodes = nodesMap();
  const trail = [];
  trail.push({ id: null, label: "All Moods", level: 0 });
  const activeId = state.leafId || state.branchId || state.rootId;
  if (activeId) {
    pathFor(activeId).forEach((node) => {
      trail.push({ id: node.id, label: node.title, level: node.level });
    });
  }
  el.innerHTML = "";
  trail.forEach((entry, index) => {
    if (index > 0) {
      const sep = document.createElement("span");
      sep.className = "mood-crumb-sep";
      sep.textContent = "→";
      sep.setAttribute("aria-hidden", "true");
      el.appendChild(sep);
    }
    const isCurrent = index === trail.length - 1;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mood-crumb" + (isCurrent ? " is-current" : "");
    btn.textContent = entry.label;
    if (isCurrent) btn.setAttribute("aria-current", "page");
    btn.addEventListener("click", () => {
      if (entry.level === 0) {
        clearSelection();
      } else if (entry.level === 1) {
        selectRoot(entry.id);
      } else if (entry.level === 2) {
        selectBranch(entry.id);
      } else if (entry.level === 3) {
        selectLeaf(entry.id);
      }
    });
    el.appendChild(btn);
  });
}

function renderRoots() {
  const roots = rootsList();
  const nodes = nodesMap();
  const box = state.els.roots;
  if (!box) return;
  box.innerHTML = "";
  roots.forEach((root) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mood-root-card" + (root.id === state.rootId ? " is-selected" : "");
    btn.style.setProperty("--mood-accent", root.accent || "#e5a93c");
    btn.setAttribute("aria-pressed", root.id === state.rootId ? "true" : "false");
    const preview = (root.children || [])
      .map((id) => nodes[id] && nodes[id].title)
      .filter(Boolean)
      .map((title) => `<span>${escapeHtml(title)}</span>`)
      .join("");
    btn.innerHTML = `
      <span class="mood-root-glow" aria-hidden="true"></span>
      <span class="mood-root-index">0${roots.indexOf(root) + 1}</span>
      <span class="mood-root-title">${escapeHtml(root.title)}</span>
      <span class="mood-root-tagline">${escapeHtml(root.tagline)}</span>
      <span class="mood-root-preview">${preview}</span>
      <span class="mood-root-arrow" aria-hidden="true">→</span>
    `;
    btn.addEventListener("click", () => selectRoot(root.id));
    box.appendChild(btn);
  });
}

function renderBranches() {
  const wrap = state.els.branchesWrap;
  if (!wrap) return;
  const nodes = nodesMap();
  const root = state.rootId ? nodes[state.rootId] : null;
  if (!root) {
    wrap.classList.add("hidden");
    if (state.els.leavesWrap) state.els.leavesWrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  state.els.branchHeading.textContent = `${root.title} · choose a current`;
  const box = state.els.branches;
  box.innerHTML = "";
  (root.children || []).forEach((bid, index) => {
    const branch = nodes[bid];
    if (!branch) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mood-branch-card" + (bid === state.branchId ? " is-active" : "");
    btn.style.setProperty("--mood-accent", branch.accent || "#e5a93c");
    btn.setAttribute("aria-pressed", bid === state.branchId ? "true" : "false");
    const leafCount = (branch.children || []).length;
    btn.innerHTML = `
      <span class="mood-branch-num">0${index + 1}</span>
      <span class="mood-branch-title">${escapeHtml(branch.title)}</span>
      <span class="mood-branch-tagline">${escapeHtml(branch.tagline)}</span>
      <span class="mood-branch-meta">${leafCount} moods</span>
    `;
    btn.addEventListener("click", () => selectBranch(bid));
    box.appendChild(btn);
  });
  renderLeaves();
}

function renderLeaves() {
  const nodes = nodesMap();
  const wrap = state.els.leavesWrap;
  if (!wrap) return;
  const branch = state.branchId ? nodes[state.branchId] : null;
  if (!branch) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");
  state.els.leafHeading.textContent = branch.title;
  const box = state.els.leaves;
  box.innerHTML = "";
  (branch.children || []).forEach((lid) => {
    const leaf = nodes[lid];
    if (!leaf) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mood-leaf-card" + (lid === state.leafId ? " is-active" : "");
    btn.style.setProperty("--mood-accent", leaf.accent || branch.accent || "#e5a93c");
    btn.setAttribute("aria-pressed", lid === state.leafId ? "true" : "false");
    const hasShort = leaf.max_duration ? `<span class="mood-leaf-flag">≤ ${escapeHtml(leaf.max_duration)}m</span>` : "";
    const hasAvoid = (leaf.exclude_genres || []).length
      ? `<span class="mood-leaf-flag is-avoid">No ${escapeHtml(leaf.exclude_genres.join(" / "))}</span>`
      : "";
    btn.innerHTML = `
      <span class="mood-leaf-dot" aria-hidden="true"></span>
      <span class="mood-leaf-title">${escapeHtml(leaf.title)}</span>
      <span class="mood-leaf-tagline">${escapeHtml(leaf.tagline)}</span>
      <span class="mood-leaf-flags">${hasShort}${hasAvoid}</span>
    `;
    btn.addEventListener("click", () => selectLeaf(lid));
    box.appendChild(btn);
  });
}

function renderTree() {
  if (!state.els.roots) return;
  const loading = state.treeLoading && !state.tree;
  state.els.treeLoading.classList.toggle("hidden", !loading);
  const error = state.treeError && !state.tree;
  state.els.treeError.classList.toggle("hidden", !error);
  if (error) {
    state.els.treeError.innerHTML = `
      <strong>The mood atlas could not be loaded.</strong>
      <span>${escapeHtml(state.treeError)}</span>
      <button type="button" id="mood-tree-retry">Try again</button>
    `;
    const retry = state.els.treeError.querySelector("#mood-tree-retry");
    if (retry) retry.addEventListener("click", fetchTree);
  }
  if (!state.tree) {
    renderBreadcrumb();
    return;
  }
  state.els.roots.classList.toggle("is-subdued", Boolean(state.rootId));
  renderBreadcrumb();
  renderRoots();
  renderBranches();
  if (state.els.exploreBranch) {
    state.els.exploreBranch.onclick = () => {
      if (!state.branchId) return;
      state.leafId = null;
      renderTree();
      loadMovies();
    };
  }
}

function renderResultsHead() {
  const el = state.els.resultsHead;
  if (!el) return;
  const node = activeNode();
  if (!node) {
    el.innerHTML = `
      <div class="mood-placeholder">
        <p class="mood-results-eyebrow"><span aria-hidden="true"></span>Instant results</p>
        <h2>Pick a branch or leaf to open its films.</h2>
        <p>Every path has its own precomputed Qwen3 mood vector — recommendations appear in milliseconds.</p>
      </div>`;
    return;
  }
  const path = pathFor(node.id).map((n) => n.title).join(" / ");
  const bits = [];
  if ((node.boost_genres || []).length) {
    bits.push(`Leans ${escapeHtml(node.boost_genres.slice(0, 3).join(" · "))}`);
  }
  if (node.max_duration) bits.push(`Under ${escapeHtml(node.max_duration)} min`);
  if ((node.exclude_genres || []).length) {
    bits.push(`Excludes ${escapeHtml(node.exclude_genres.join(" / "))}`);
  }
  el.innerHTML = `
    <div class="mood-results-title-wrap">
      <p class="mood-results-eyebrow"><span aria-hidden="true"></span>${escapeHtml(path)}</p>
      <h2 class="mood-results-title">${escapeHtml(node.title)}</h2>
      <p class="mood-results-tagline">${escapeHtml(node.tagline)}</p>
      ${bits.length ? `<div class="mood-node-meta">${bits.map((b) => `<span>${b}</span>`).join("")}</div>` : ""}
    </div>`;
}

function renderControls() {
  const el = state.els.controls;
  if (!el) return;
  const node = activeNode();
  if (!node) {
    el.innerHTML = "";
    return;
  }
  const result = state.lastResult;
  const timing = result && typeof result.timing_ms === "number"
    ? result.timing_ms
    : result && result.timing_ms && typeof result.timing_ms.total === "number"
      ? result.timing_ms.total
      : null;
  const variants = [
    ["balanced", "Balanced"],
    ["hidden_gems", "Hidden Gems"],
    ["acclaimed", "Acclaimed"],
  ];
  el.innerHTML = `
    <div class="mood-controls-left">
      <div class="mood-variants" role="group" aria-label="Quality variant">
        ${variants
          .map(
            ([value, label]) => `
          <button type="button" class="mood-variant-pill${
            state.variant === value ? " is-active" : ""
          }" data-variant="${value}" aria-pressed="${state.variant === value ? "true" : "false"}">
            ${label}
          </button>`
          )
          .join("")}
      </div>
      <button type="button" class="mood-duration-toggle${
        state.under105 ? " is-active" : ""
      }" id="mood-under105" aria-pressed="${state.under105 ? "true" : "false"}" title="Only show films up to 105 minutes">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
          <circle cx="12" cy="12" r="8"></circle>
          <polyline points="12 7.5 12 12 15.2 13.8"></polyline>
        </svg>
        <span>Under 105m</span>
      </button>
    </div>
    <div class="mood-controls-right">
      <span class="mood-timing${timing == null || state.loadingMovies ? " is-pending" : ""}">
        <span class="mood-timing-dot" aria-hidden="true"></span>
        ${state.loadingMovies ? "matching…" : timing != null ? `~${Math.max(1, Math.round(timing))} ms` : "instant"}
      </span>
      <button type="button" class="mood-refine-btn" id="mood-refine-story" title="Open this mood description in Story Search">
        Refine in Story <span aria-hidden="true">→</span>
      </button>
    </div>`;

  el.querySelectorAll(".mood-variant-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.variant === btn.dataset.variant) return;
      state.variant = btn.dataset.variant;
      renderControls();
      loadMovies();
    });
  });
  const dur = el.querySelector("#mood-under105");
  if (dur) {
    dur.addEventListener("click", () => {
      state.under105 = !state.under105;
      renderControls();
      loadMovies();
    });
  }
  const refine = el.querySelector("#mood-refine-story");
  if (refine) {
    refine.addEventListener("click", () => {
      try {
        sessionStorage.setItem(STORY_PREFILL_KEY, node.query_text || node.title);
      } catch (err) {
        /* storage may be unavailable */
      }
      if (state.api && typeof state.api.navigate === "function") {
        state.api.navigate("/story");
      } else {
        window.location.href = "/story";
      }
    });
  }
}

function renderSkeletons() {
  const grid = state.els.grid;
  if (!grid) return;
  grid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let i = 0; i < 12; i += 1) {
    const sk = document.createElement("div");
    sk.className = "skeleton-card mood-skeleton";
    sk.innerHTML = `
      <div class="skeleton-poster"></div>
      <div class="skeleton-line"></div>
      <div class="skeleton-line short"></div>`;
    frag.appendChild(sk);
  }
  grid.appendChild(frag);
}

function renderMovies(items) {
  const grid = state.els.grid;
  if (!grid) return;
  grid.innerHTML = "";
  if (!items.length) {
    grid.innerHTML = `
      <div class="mood-empty">
        <strong>No films matched this mood with those filters.</strong>
        <span>Try Balanced, turn off Under 105m, or choose a neighbouring branch.</span>
      </div>`;
    return;
  }
  const top = Math.max(1e-6, ...items.map((item) => Number(item.score) || 0));
  const frag = document.createDocumentFragment();
  items.forEach((item, index) => {
    const relative = (Number(item.score) || 0) / top;
    const matchPct = clamp(Math.round(relative * 100), 35, 99);
    if (state.api && typeof state.api.createMovieCard === "function") {
      const card = state.api.createMovieCard(item, {
        matchPct,
        delay: Math.min(index, 18) * 15,
      });
      frag.appendChild(card);
    } else {
      const card = document.createElement("article");
      card.className = "movie-card";
      card.innerHTML = `<div class="card-meta"><div class="card-title">${escapeHtml(item.title)}</div><div class="card-sub">${escapeHtml(item.year || "")}</div></div>`;
      frag.appendChild(card);
    }
  });
  grid.appendChild(frag);
}

async function loadMovies() {
  const node = activeNode();
  if (!node) {
    state.requestSeq += 1;
    state.lastResult = null;
    state.loadingMovies = false;
    state.resultsError = null;
    renderResultsHead();
    renderControls();
    if (state.els.grid) state.els.grid.innerHTML = "";
    return;
  }
  const seq = ++state.requestSeq;
  state.loadingMovies = true;
  state.resultsError = null;
  state.lastResult = null;
  renderResultsHead();
  renderControls();
  renderSkeletons();

  const params = new URLSearchParams();
  params.set("limit", "18");
  params.set("variant", state.variant);
  if (state.under105) params.set("max_duration", "105");

  try {
    const res = await fetch(
      `/api/moods/${encodeURIComponent(node.id)}/movies?${params.toString()}`
    );
    if (seq !== state.requestSeq) return;
    if (!res.ok) {
      let detail = "";
      try {
        const body = await res.json();
        detail = body.detail ? ` (${body.detail})` : "";
      } catch (err) {
        /* ignore */
      }
      throw new Error(`Mood request failed${detail}`);
    }
    const data = await res.json();
    if (seq !== state.requestSeq) return;
    state.loadingMovies = false;
    state.lastResult = data;
    renderControls();
    renderMovies(data.items || []);
  } catch (err) {
    if (seq !== state.requestSeq) return;
    state.loadingMovies = false;
    state.resultsError = err && err.message ? err.message : "Mood request failed";
    renderControls();
    state.els.grid.innerHTML = `
      <div class="mood-empty">
        <strong>The projector stuttered.</strong>
        <span>${escapeHtml(state.resultsError)}</span>
      </div>`;
  }
}

function clearSelection() {
  state.rootId = null;
  state.branchId = null;
  state.leafId = null;
  renderTree();
  loadMovies();
}

function selectRoot(rootId) {
  const nodes = nodesMap();
  const root = nodes[rootId];
  if (!root) return;
  state.rootId = rootId;
  state.branchId = (root.children && root.children[0]) || null;
  state.leafId = null;
  renderTree();
  loadMovies();
}

function selectBranch(branchId) {
  const nodes = nodesMap();
  const branch = nodes[branchId];
  if (!branch) return;
  state.branchId = branchId;
  state.rootId = branch.parent_id || state.rootId;
  state.leafId = null;
  renderTree();
  loadMovies();
}

function selectLeaf(leafId) {
  const nodes = nodesMap();
  const leaf = nodes[leafId];
  if (!leaf) return;
  state.leafId = leafId;
  state.branchId = leaf.parent_id || state.branchId;
  const branch = state.branchId ? nodes[state.branchId] : null;
  state.rootId = (branch && branch.parent_id) || state.rootId;
  renderTree();
  loadMovies();
}

function surprisePath() {
  const roots = rootsList();
  const nodes = nodesMap();
  if (!roots.length) return;
  const root = roots[Math.floor(Math.random() * roots.length)];
  const branchIds = (root.children || []).filter((id) => nodes[id]);
  if (!branchIds.length) return;
  const branchId = branchIds[Math.floor(Math.random() * branchIds.length)];
  const branch = nodes[branchId];
  const leafIds = (branch.children || []).filter((id) => nodes[id]);
  const leafId = leafIds.length
    ? leafIds[Math.floor(Math.random() * leafIds.length)]
    : null;
  state.rootId = root.id;
  state.branchId = branchId;
  state.leafId = leafId;
  renderTree();
  loadMovies();
}

async function fetchTree() {
  if (state.treeLoading) return;
  state.treeLoading = true;
  state.treeError = null;
  renderTree();
  try {
    const res = await fetch("/api/moods/tree");
    if (!res.ok) throw new Error(`Tree request failed (${res.status})`);
    const data = await res.json();
    state.tree = data;
    state.treeError = null;
  } catch (err) {
    state.treeError = err && err.message ? err.message : "Could not load mood tree";
  } finally {
    state.treeLoading = false;
  }
  renderTree();
  if (state.tree) {
    renderResultsHead();
    renderControls();
  }
}

export function mountMoodTree(container, api = {}) {
  if (!container) return;
  state.container = container;
  state.api = api || {};
  if (!state.built || !container.querySelector(".mood-shell")) {
    state.built = true;
    container.innerHTML = buildMarkup();
    cacheEls();
    state.els.surprise.addEventListener("click", surprisePath);
    state.tree = null;
    state.treeError = null;
    state.treeLoading = false;
    state.rootId = null;
    state.branchId = null;
    state.leafId = null;
    state.lastResult = null;
  } else {
    cacheEls();
  }
  if (!state.tree && !state.treeLoading) {
    fetchTree();
  } else {
    renderTree();
    renderResultsHead();
    renderControls();
  }
  if (state.tree && state.els.grid && !state.lastResult && !state.loadingMovies) {
    if (activeNode()) loadMovies();
  }
}
