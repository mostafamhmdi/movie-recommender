const TMDB_POSTER_BASE = "https://image.tmdb.org/t/p/w500";
const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  mode: "random", // "random" | "browse"
  q: "",
  genre: "",
  person: "",
  yearMin: "",
  yearMax: "",
  ratingMin: "",
  minVotes: "",
  language: "",
  sort: "popularity",
  page: 1,
  limit: 24,
  total: 0,
  totalPages: 1,
};

const graphState = {
  movieId: null,
  alpha: 0.6,
  neighbors: 12,
  payload: null,
  activeId: null,
  requestSeq: 0,
  alphaTimer: null,
  searchTimer: null,
  resizeTimer: null,
};

const els = {
  brandLink: document.getElementById("brand-link"),
  searchForm: document.getElementById("search-form"),
  searchInput: document.getElementById("search-input"),
  clearSearchBtn: document.getElementById("clear-search-btn"),
  shuffleBtn: document.getElementById("shuffle-btn"),
  graphNavBtn: document.getElementById("graph-nav-btn"),
  browseView: document.getElementById("browse-view"),
  detailView: document.getElementById("detail-view"),
  graphView: document.getElementById("graph-view"),
  genreStrip: document.getElementById("genre-strip"),
  filterYearMin: document.getElementById("filter-year-min"),
  filterYearMax: document.getElementById("filter-year-max"),
  filterRating: document.getElementById("filter-rating"),
  filterVotes: document.getElementById("filter-votes"),
  filterLanguage: document.getElementById("filter-language"),
  filterSort: document.getElementById("filter-sort"),
  resetFiltersBtn: document.getElementById("reset-filters-btn"),
  resultsSummary: document.getElementById("results-summary"),
  activeChips: document.getElementById("active-chips"),
  movieGrid: document.getElementById("movie-grid"),
  pagination: document.getElementById("pagination"),
  prevPageBtn: document.getElementById("prev-page-btn"),
  nextPageBtn: document.getElementById("next-page-btn"),
  pageIndicator: document.getElementById("page-indicator"),
  graphCanvas: document.getElementById("graph-canvas"),
  graphSvg: document.getElementById("graph-svg"),
  graphNodes: document.getElementById("graph-nodes"),
  graphLoading: document.getElementById("graph-loading"),
  graphInspector: document.getElementById("graph-inspector"),
  graphSearchInput: document.getElementById("graph-search-input"),
  graphSearchResults: document.getElementById("graph-search-results"),
  graphSearchClear: document.getElementById("graph-search-clear"),
  graphRandomBtn: document.getElementById("graph-random-btn"),
  graphAlpha: document.getElementById("graph-alpha"),
  graphAlphaValue: document.getElementById("graph-alpha-value"),
  graphNeighbors: document.getElementById("graph-neighbors"),
};

let searchTimer = null;

/* ------------------------------------------------------------------ utils */

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function posterUrl(posterPath) {
  if (!posterPath) return null;
  const clean = posterPath.startsWith("/") ? posterPath : `/${posterPath}`;
  return `${TMDB_POSTER_BASE}${clean}`;
}

function formatVotes(votes) {
  if (!votes) return "";
  if (votes >= 1_000_000) return `${(votes / 1_000_000).toFixed(1)}M`;
  if (votes >= 1_000) return `${(votes / 1_000).toFixed(1)}K`;
  return String(votes);
}

function formatRuntime(mins) {
  if (!mins) return null;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function matchPercent(score) {
  const raw = Number(score);
  if (!Number.isFinite(raw)) return null;
  return clamp(Math.round(raw * 100), 1, 99);
}

function hideAllViews() {
  els.browseView.classList.add("hidden");
  els.detailView.classList.add("hidden");
  els.graphView.classList.add("hidden");
}

function buildFallbackPoster(movie) {
  const wrap = document.createElement("div");
  wrap.className = "poster-fallback";
  wrap.innerHTML = `
    <span class="poster-fallback-year">${movie.year ? escapeHtml(movie.year) : "Archive"}</span>
    <span class="poster-fallback-title">${escapeHtml(movie.title)}</span>
    <span class="poster-fallback-dir">${escapeHtml(movie.director ? movie.director.split(",")[0] : "")}</span>
  `;
  return wrap;
}

function buildGraphFallback(movie) {
  const wrap = document.createElement("div");
  wrap.className = "gn-fallback";
  wrap.innerHTML = `
    <span>${movie.year ? escapeHtml(movie.year) : "N/A"}</span>
    <span>${escapeHtml(movie.title)}</span>
  `;
  return wrap;
}

/* ------------------------------------------------------------- movie cards */

function createMovieCard(movie, opts = {}) {
  const card = document.createElement("article");
  card.className = "movie-card";
  card.tabIndex = 0;
  card.setAttribute("role", "button");
  card.setAttribute("aria-label", `${movie.title}${movie.year ? ` (${movie.year})` : ""}`);

  const frame = document.createElement("div");
  frame.className = "poster-frame";

  const url = posterUrl(movie.poster_path);
  if (url) {
    const img = document.createElement("img");
    img.className = "poster-img";
    img.src = url;
    img.alt = `${movie.title} poster`;
    img.loading = "lazy";
    img.onerror = () => {
      img.replaceWith(buildFallbackPoster(movie));
    };
    frame.appendChild(img);
  } else {
    frame.appendChild(buildFallbackPoster(movie));
  }

  if (movie.imdb_rating) {
    const badge = document.createElement("span");
    badge.className = "rating-badge";
    badge.textContent = `★ ${Number(movie.imdb_rating).toFixed(1)}`;
    frame.appendChild(badge);
  }

  if (opts.matchPct != null) {
    const match = document.createElement("span");
    match.className = "match-badge";
    match.textContent = `${opts.matchPct}% match`;
    frame.appendChild(match);
  }

  const meta = document.createElement("div");
  meta.className = "card-meta";
  const primaryGenre = movie.genre ? movie.genre.split(",")[0].trim() : "";
  const subParts = [movie.year, primaryGenre].filter(Boolean).join(" • ");

  meta.innerHTML = `
    <div class="card-title" title="${escapeHtml(movie.title)}">${escapeHtml(movie.title)}</div>
    <div class="card-sub">${escapeHtml(subParts || "—")}</div>
  `;

  card.appendChild(frame);
  card.appendChild(meta);

  const openDetail = () => navigateToMovie(movie.id);
  card.addEventListener("click", openDetail);
  card.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openDetail();
    }
  });

  return card;
}

/* ---------------------------------------------------------------- browse UI */

function renderSkeletons(count = 24) {
  els.movieGrid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let i = 0; i < count; i++) {
    const sk = document.createElement("div");
    sk.className = "skeleton-card";
    sk.innerHTML = `
      <div class="skeleton-poster"></div>
      <div class="skeleton-line"></div>
      <div class="skeleton-line short"></div>
    `;
    frag.appendChild(sk);
  }
  els.movieGrid.appendChild(frag);
}

function hasActiveFilters() {
  return Boolean(
    state.q ||
      state.genre ||
      state.person ||
      state.yearMin ||
      state.yearMax ||
      state.ratingMin ||
      state.minVotes ||
      state.language
  );
}

function syncControlsFromState() {
  els.searchInput.value = state.q;
  els.clearSearchBtn.classList.toggle("hidden", !state.q);
  els.filterYearMin.value = state.yearMin;
  els.filterYearMax.value = state.yearMax;
  els.filterRating.value = state.ratingMin;
  els.filterVotes.value = state.minVotes;
  els.filterLanguage.value = state.language;
  els.filterSort.value = state.sort;
  els.resetFiltersBtn.classList.toggle("hidden", !hasActiveFilters());

  document.querySelectorAll(".genre-pill").forEach((pill) => {
    const g = pill.dataset.genre || "";
    pill.classList.toggle("active", g === state.genre);
  });
}

function renderActiveChips() {
  els.activeChips.innerHTML = "";
  const chips = [];
  if (state.q) chips.push({ key: "q", label: `Search: "${state.q}"` });
  if (state.person) chips.push({ key: "person", label: `Credit: ${state.person}` });
  if (state.genre) chips.push({ key: "genre", label: `Genre: ${state.genre}` });
  if (state.yearMin || state.yearMax) {
    chips.push({ key: "year", label: `Years: ${state.yearMin || "…"}–${state.yearMax || "…"}` });
  }
  if (state.ratingMin) chips.push({ key: "ratingMin", label: `IMDb ${state.ratingMin}+` });
  if (state.minVotes) chips.push({ key: "minVotes", label: `${Number(state.minVotes).toLocaleString()}+ votes` });
  if (state.language) chips.push({ key: "language", label: `Language: ${state.language}` });

  for (const ch of chips) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "filter-chip";
    btn.innerHTML = `${escapeHtml(ch.label)} <span>&times;</span>`;
    btn.addEventListener("click", () => {
      if (ch.key === "year") {
        state.yearMin = "";
        state.yearMax = "";
      } else {
        state[ch.key] = "";
      }
      state.page = 1;
      state.mode = hasActiveFilters() ? "browse" : "random";
      syncControlsFromState();
      loadCurrentView();
    });
    els.activeChips.appendChild(btn);
  }
}

async function fetchRandomMovies() {
  state.mode = "random";
  syncControlsFromState();
  renderActiveChips();
  els.pagination.classList.add("hidden");
  els.resultsSummary.textContent = "Randomly sampled from the archive";
  renderSkeletons(24);

  const res = await fetch(`/api/movies/random?limit=${state.limit}`);
  const data = await res.json();
  renderMoviesGrid(data.items || []);
}

async function fetchBrowseMovies() {
  state.mode = "browse";
  syncControlsFromState();
  renderActiveChips();
  renderSkeletons(24);

  const params = new URLSearchParams();
  if (state.q) params.set("q", state.q);
  if (state.genre) params.set("genre", state.genre);
  if (state.person) params.set("person", state.person);
  if (state.yearMin) params.set("year_min", state.yearMin);
  if (state.yearMax) params.set("year_max", state.yearMax);
  if (state.ratingMin) params.set("rating_min", state.ratingMin);
  if (state.minVotes) params.set("min_votes", state.minVotes);
  if (state.language) params.set("language", state.language);
  params.set("sort", state.sort);
  params.set("page", String(state.page));
  params.set("limit", String(state.limit));

  const res = await fetch(`/api/movies?${params.toString()}`);
  const data = await res.json();

  state.total = data.total || 0;
  state.totalPages = data.total_pages || 1;

  els.resultsSummary.innerHTML = `Showing <strong>${state.total.toLocaleString()}</strong> matching films`;
  renderMoviesGrid(data.items || []);

  if (state.total > state.limit) {
    els.pagination.classList.remove("hidden");
    els.pageIndicator.textContent = `Page ${state.page} of ${state.totalPages.toLocaleString()}`;
    els.prevPageBtn.disabled = state.page <= 1;
    els.nextPageBtn.disabled = state.page >= state.totalPages;
  } else {
    els.pagination.classList.add("hidden");
  }
}

function renderMoviesGrid(items) {
  els.movieGrid.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <h2>No films match these filters</h2>
      <p>Try widening your year range, lowering the minimum rating, or clearing your search query.</p>
      <button type="button" class="btn btn-primary" id="empty-reset-btn">Reset all filters</button>
    `;
    els.movieGrid.appendChild(empty);
    document.getElementById("empty-reset-btn").addEventListener("click", resetAllFilters);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const movie of items) {
    frag.appendChild(createMovieCard(movie));
  }
  els.movieGrid.appendChild(frag);
}

function loadCurrentView() {
  hideAllViews();
  els.browseView.classList.remove("hidden");
  if (state.mode === "random" && !hasActiveFilters()) {
    fetchRandomMovies();
  } else {
    fetchBrowseMovies();
  }
}

function resetAllFilters() {
  state.q = "";
  state.genre = "";
  state.person = "";
  state.yearMin = "";
  state.yearMax = "";
  state.ratingMin = "";
  state.minVotes = "";
  state.language = "";
  state.sort = "popularity";
  state.page = 1;
  state.mode = "random";
  syncControlsFromState();
  loadCurrentView();
}

/* ------------------------------------------------------------- detail view */

function formatPlotParagraphs(plotText) {
  if (!plotText) return "";
  const paragraphs = plotText
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  return paragraphs.map((p) => `<p>${escapeHtml(p)}</p>`).join("");
}

function renderCreditRow(label, rawNames) {
  if (!rawNames) return null;
  const names = rawNames
    .split(",")
    .map((n) => n.trim())
    .filter(Boolean)
    .slice(0, 18);
  if (!names.length) return null;

  const row = document.createElement("div");
  row.className = "credit-row";

  const lbl = document.createElement("div");
  lbl.className = "credit-label";
  lbl.textContent = label;

  const chips = document.createElement("div");
  chips.className = "credit-chips";

  for (const name of names) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "person-chip";
    btn.textContent = name;
    btn.addEventListener("click", () => {
      state.q = "";
      state.genre = "";
      state.person = name;
      state.page = 1;
      state.mode = "browse";
      history.pushState({}, "", "/");
      syncControlsFromState();
      loadCurrentView();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    chips.appendChild(btn);
  }

  row.appendChild(lbl);
  row.appendChild(chips);
  return row;
}

async function openMovieDetail(movieId) {
  hideAllViews();
  els.detailView.classList.remove("hidden");
  els.detailView.innerHTML = `<div class="detail-inner"><p style="color: var(--text-muted)">Loading film details…</p></div>`;
  window.scrollTo({ top: 0 });

  const res = await fetch(`/api/movies/${movieId}`);
  if (!res.ok) {
    els.detailView.innerHTML = `
      <div class="detail-inner">
        <button type="button" class="btn btn-ghost back-btn" id="detail-back-btn">Back to browse</button>
        <div class="empty-state">
          <h2>Film not found</h2>
          <p>This record could not be loaded from the local archive.</p>
        </div>
      </div>
    `;
    document.getElementById("detail-back-btn").addEventListener("click", goHome);
    return;
  }

  const m = await res.json();
  const pUrl = posterUrl(m.poster_path);
  const runtimeStr = formatRuntime(m.duration);
  const genres = m.genre
    ? m.genre.split(",").map((g) => g.trim()).filter(Boolean)
    : [];

  const factsHtml = [
    m.year ? `<span>${escapeHtml(m.year)}</span>` : "",
    runtimeStr ? `<span>${escapeHtml(runtimeStr)}</span>` : "",
    m.country ? `<span>${escapeHtml(m.country)}</span>` : "",
    m.language ? `<span>Language: ${escapeHtml(m.language.toUpperCase())}</span>` : "",
    m.imdb_rating
      ? `<span class="fact-rating">★ ${Number(m.imdb_rating).toFixed(1)}${
          m.imdb_voting ? ` (${formatVotes(m.imdb_voting)} votes)` : ""
        }</span>`
      : "",
  ]
    .filter(Boolean)
    .join("");

  els.detailView.innerHTML = `
    <div class="detail-backdrop">
      ${pUrl ? `<img class="detail-backdrop-img" src="${pUrl}" alt="" aria-hidden="true" />` : ""}
      <div class="detail-backdrop-scrim">
        <div class="detail-inner">
          <button type="button" class="btn btn-ghost back-btn" id="detail-back-btn">Back to browse</button>

          <div class="detail-layout">
            <div class="detail-poster-wrap" id="detail-poster-wrap"></div>

            <div>
              <h1 class="detail-title">${escapeHtml(m.title)}</h1>
              ${m.tagline ? `<p class="detail-tagline">"${escapeHtml(m.tagline)}"</p>` : ""}

              <div class="detail-facts">${factsHtml}</div>

              <div class="detail-genres" id="detail-genres"></div>

              ${
                m.overview
                  ? `<section class="detail-section">
                      <h2>Overview</h2>
                      <p class="detail-overview">${escapeHtml(m.overview)}</p>
                    </section>`
                  : ""
              }

              <div class="credits-grid" id="detail-credits"></div>

              ${
                m.plot
                  ? `<section class="detail-section detail-plot">
                      <h2>Wikipedia Plot</h2>
                      ${formatPlotParagraphs(m.plot)}
                    </section>`
                  : ""
              }
            </div>
          </div>

          <section class="similar-section hidden" id="similar-section">
            <div class="similar-head">
              <h2>Similar Films</h2>
              <button type="button" class="btn btn-ghost" id="similar-graph-btn">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                  <circle cx="12" cy="12" r="2.5"></circle>
                  <circle cx="5" cy="5" r="2"></circle>
                  <circle cx="19" cy="6" r="2"></circle>
                  <circle cx="6" cy="19" r="2"></circle>
                  <circle cx="18" cy="18" r="2"></circle>
                </svg>
                <span>Explore in Graph</span>
              </button>
            </div>
            <div class="movie-grid" id="similar-grid"></div>
          </section>
        </div>
      </div>
    </div>
  `;

  document.getElementById("detail-back-btn").addEventListener("click", goHome);

  const posterWrap = document.getElementById("detail-poster-wrap");
  if (pUrl) {
    const img = document.createElement("img");
    img.className = "poster-img";
    img.src = pUrl;
    img.alt = `${m.title} poster`;
    img.onerror = () => img.replaceWith(buildFallbackPoster(m));
    posterWrap.appendChild(img);
  } else {
    posterWrap.appendChild(buildFallbackPoster(m));
  }

  const genreBox = document.getElementById("detail-genres");
  for (const g of genres) {
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = "genre-pill";
    pill.textContent = g;
    pill.addEventListener("click", () => {
      state.q = "";
      state.person = "";
      state.genre = g;
      state.page = 1;
      state.mode = "browse";
      history.pushState({}, "", "/");
      syncControlsFromState();
      loadCurrentView();
    });
    genreBox.appendChild(pill);
  }

  const creditsBox = document.getElementById("detail-credits");
  const dirRow = renderCreditRow("Director", m.director);
  const writerRow = renderCreditRow("Writer", m.writer);
  const castRow = renderCreditRow("Cast", m.cast);
  if (dirRow) creditsBox.appendChild(dirRow);
  if (writerRow) creditsBox.appendChild(writerRow);
  if (castRow) creditsBox.appendChild(castRow);

  if (m.similar && m.similar.length) {
    const simSection = document.getElementById("similar-section");
    const simGrid = document.getElementById("similar-grid");
    simSection.classList.remove("hidden");

    document.getElementById("similar-graph-btn").addEventListener("click", () => {
      history.pushState({ movieId: m.id }, "", `/recommend/${m.id}`);
      loadGraphView(m.id);
    });

    const frag = document.createDocumentFragment();
    for (const sm of m.similar) {
      frag.appendChild(
        createMovieCard(sm, { matchPct: matchPercent(sm.score) })
      );
    }
    simGrid.appendChild(frag);
  }
}

function navigateToMovie(movieId) {
  history.pushState({ movieId }, "", `/movie/${movieId}`);
  openMovieDetail(movieId);
}

function goHome() {
  history.pushState({}, "", "/");
  loadCurrentView();
}

/* -------------------------------------------------------------- graph view */

function svgEl(name, attrs = {}) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

function showGraphLoading(visible) {
  els.graphLoading.classList.toggle("hidden", !visible);
}

async function loadGraphView(movieId) {
  hideAllViews();
  els.graphView.classList.remove("hidden");
  void els.graphCanvas.offsetWidth; // force layout before measuring

  graphState.movieId = movieId || null;

  if (!movieId) {
    await loadRandomGraphCenter({ push: "replace" });
    return;
  }

  await fetchAndRenderGraph(movieId);
}

async function loadRandomGraphCenter({ push = "replace" } = {}) {
  showGraphLoading(true);
  try {
    const res = await fetch("/api/movies/random?limit=12");
    const data = await res.json();
    const items = data.items || [];
    if (!items.length) {
      showGraphLoading(false);
      renderGraphError("No films available in the archive.");
      return;
    }
    const pick = items.reduce((best, item) =>
      Number(item.popularity || 0) > Number(best.popularity || 0) ? item : best
    );
    graphState.movieId = pick.id;
    const url = `/recommend/${pick.id}`;
    if (push === "replace") history.replaceState({}, "", url);
    else history.pushState({}, "", url);
    await fetchAndRenderGraph(pick.id);
  } catch (err) {
    showGraphLoading(false);
    renderGraphError("Could not reach the recommender service.");
  }
}

async function fetchAndRenderGraph(movieId) {
  const seq = ++graphState.requestSeq;
  showGraphLoading(true);

  try {
    const res = await fetch(
      `/api/movies/${movieId}/similar?limit=${graphState.neighbors}&alpha=${graphState.alpha}`
    );
    if (seq !== graphState.requestSeq) return;

    if (!res.ok) {
      showGraphLoading(false);
      renderGraphError("That film could not be loaded.");
      return;
    }

    const payload = await res.json();
    graphState.payload = payload;
    graphState.activeId = null;
    showGraphLoading(false);
    renderGraph(payload);
    renderInspector(payload.movie, { isCenter: true });
  } catch (err) {
    if (seq !== graphState.requestSeq) return;
    showGraphLoading(false);
    renderGraphError("The recommender is offline right now.");
  }
}

function renderGraphError(message) {
  els.graphSvg.innerHTML = "";
  els.graphNodes.innerHTML = "";
  const box = document.createElement("div");
  box.className = "inspector-empty";
  box.innerHTML = `<strong>Nothing to map</strong>${escapeHtml(message)}`;
  els.graphNodes.appendChild(box);
}

function buildGraphNode(kind, movie) {
  const el = document.createElement(kind === "center" ? "div" : "button");
  el.className = `graph-node ${kind}`;
  el.dataset.id = movie.id;
  if (kind === "satellite") {
    el.type = "button";
  } else {
    el.setAttribute("role", "group");
  }

  const poster = document.createElement("div");
  poster.className = "gn-poster";

  const url = posterUrl(movie.poster_path);
  if (url) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = `${movie.title} poster`;
    img.loading = "lazy";
    img.onerror = () => img.replaceWith(buildGraphFallback(movie));
    poster.appendChild(img);
  } else {
    poster.appendChild(buildGraphFallback(movie));
  }

  if (kind === "satellite") {
    const pct = matchPercent(movie.score);
    if (pct != null) {
      const pill = document.createElement("span");
      pill.className = "gn-score";
      pill.textContent = `${pct}%`;
      poster.appendChild(pill);
    }
  }

  el.appendChild(poster);

  if (kind === "center") {
    const title = document.createElement("div");
    title.className = "gn-title";
    title.textContent = movie.title;
    el.appendChild(title);

    const sub = document.createElement("div");
    sub.className = "gn-sub";
    const bits = [];
    if (movie.year) bits.push(`<span>${escapeHtml(movie.year)}</span>`);
    if (movie.imdb_rating) bits.push(`<b>★ ${Number(movie.imdb_rating).toFixed(1)}</b>`);
    sub.innerHTML = bits.join("");
    el.appendChild(sub);

    const link = document.createElement("button");
    link.type = "button";
    link.className = "graph-center-link";
    link.textContent = "View Full Details";
    link.addEventListener("click", (e) => {
      e.stopPropagation();
      navigateToMovie(movie.id);
    });
    el.appendChild(link);
  } else {
    const caption = document.createElement("div");
    caption.className = "gn-caption";
    caption.textContent = movie.year ? `${movie.title} · ${movie.year}` : movie.title;
    el.appendChild(caption);
  }

  return el;
}

function renderGraph(payload) {
  const canvas = els.graphCanvas;
  const W = canvas.clientWidth || 900;
  const H = canvas.clientHeight || 760;
  const cx = W / 2;
  const cy = H / 2;

  // Poster footprints (must match styles.css)
  const CENTER_W = 136;
  const CENTER_H = 204;
  const SAT_W = 72;
  const SAT_H = 108;

  // Elliptical lanes: wide screens get a wide constellation, narrow ones stay round.
  const rxMin = CENTER_W / 2 + SAT_W / 2 + 18;
  const ryMin = CENTER_H / 2 + SAT_H / 2 + 20;
  const rxMax = Math.max(rxMin + 70, W / 2 - SAT_W / 2 - 28);
  const ryMax = Math.max(ryMin + 70, H / 2 - SAT_H / 2 - 28);

  const movie = payload.movie;
  const items = payload.items || [];

  const svg = els.graphSvg;
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  // --- ambient background -------------------------------------------------
  const defs = svgEl("defs");
  const glow = svgEl("radialGradient", { id: "graph-glow" });
  glow.appendChild(svgEl("stop", { offset: "0%", "stop-color": "rgba(229,169,60,0.18)" }));
  glow.appendChild(svgEl("stop", { offset: "55%", "stop-color": "rgba(229,169,60,0.045)" }));
  glow.appendChild(svgEl("stop", { offset: "100%", "stop-color": "rgba(229,169,60,0)" }));
  defs.appendChild(glow);
  svg.appendChild(defs);

  svg.appendChild(
    svgEl("ellipse", {
      cx,
      cy,
      rx: rxMin + 46,
      ry: ryMin + 52,
      fill: "url(#graph-glow)",
    })
  );

  // --- concentration rings ------------------------------------------------
  const ringTs = [0, 0.5, 1];
  for (const t of ringTs) {
    svg.appendChild(
      svgEl("ellipse", {
        cx,
        cy,
        rx: rxMin + t * (rxMax - rxMin),
        ry: ryMin + t * (ryMax - ryMin),
        fill: "none",
        stroke: "rgba(255,255,255,0.05)",
        "stroke-width": 1,
        "stroke-dasharray": "2 8",
      })
    );
  }

  // --- node placement -----------------------------------------------------
  const N = items.length;
  const nodes = [];

  const scores = items.map((item) => Number(item.score) || 0);
  let smin = Math.min(...scores);
  let smax = Math.max(...scores);
  if (!Number.isFinite(smin)) smin = 0;
  if (!Number.isFinite(smax)) smax = 1;
  if (smax - smin < 1e-6) {
    smin -= 0.5;
    smax += 0.5;
  }
  const span = smax - smin || 1;

  if (N > 0) {
    const base = -Math.PI / 2;
    const step = (2 * Math.PI) / N;
    for (let i = 0; i < N; i += 1) {
      const t = clamp((scores[i] - smin) / span, 0, 1);
      nodes.push({
        item: items[i],
        t,
        a: base + i * step + (i % 2 === 0 ? -0.05 : 0.05) * step,
      });
    }

    const radiiFor = (node) => ({
      rx: rxMax - node.t * (rxMax - rxMin),
      ry: ryMax - node.t * (ryMax - ryMin),
    });
    const posFor = (node) => {
      const { rx, ry } = radiiFor(node);
      return { x: cx + rx * Math.cos(node.a), y: cy + ry * Math.sin(node.a) };
    };

    // Elliptical collision avoidance: nudge angles apart until footprints clear.
    const sepX = SAT_W + 16;
    const sepY = SAT_H + 40; // poster + caption
    for (let pass = 0; pass < 220; pass += 1) {
      let moved = false;
      for (let i = 0; i < nodes.length; i += 1) {
        for (let j = i + 1; j < nodes.length; j += 1) {
          const a = nodes[i];
          const b = nodes[j];
          const pa = posFor(a);
          const pb = posFor(b);
          const dx = (pb.x - pa.x) / sepX;
          const dy = (pb.y - pa.y) / sepY;
          const dist = Math.hypot(dx, dy);
          if (dist >= 1 || dist === 0) continue;

          let delta = b.a - a.a;
          delta = ((delta + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
          const sign = delta >= 0 ? 1 : -1;
          const swing = ((1 - dist) * 0.22) / Math.max(1, Math.hypot(pa.x - cx, pa.y - cy) / 120);
          a.a -= sign * swing;
          b.a += sign * swing;
          moved = true;
        }
      }
      if (!moved) break;
    }

    nodes.forEach((node) => {
      const p = posFor(node);
      node.x = p.x;
      node.y = p.y;
    });
  }

  // --- edges --------------------------------------------------------------
  const edgeLayer = svgEl("g");
  svg.appendChild(edgeLayer);

  const edgeMap = new Map();
  for (const node of nodes) {
    const { x, y } = node;
    const opacity = 0.16 + node.t * 0.52;
    const width = 1.1 + node.t * 1.9;

    const hit = svgEl("line", {
      x1: cx,
      y1: cy,
      x2: x,
      y2: y,
      stroke: "transparent",
      "stroke-width": 18,
      "stroke-linecap": "round",
      "pointer-events": "stroke",
    });
    hit.dataset.id = node.item.id;

    const line = svgEl("line", {
      x1: cx,
      y1: cy,
      x2: x,
      y2: y,
      stroke: "rgba(229,169,60,0.85)",
      "stroke-opacity": opacity,
      "stroke-width": width,
      "stroke-linecap": "round",
      "pointer-events": "none",
    });

    edgeLayer.appendChild(line);
    edgeLayer.appendChild(hit);
    edgeMap.set(node.item.id, { line, hit, width, opacity });
  }

  // --- nodes layer --------------------------------------------------------
  els.graphNodes.innerHTML = "";

  const centerEl = buildGraphNode("center", movie);
  centerEl.style.left = `${cx}px`;
  centerEl.style.top = `${cy + 10}px`;
  els.graphNodes.appendChild(centerEl);

  const satelliteEls = new Map();
  for (const node of nodes) {
    const item = node.item;
    const el = buildGraphNode("satellite", item);
    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;

    el.addEventListener("mouseenter", () => setGraphActive(item.id));
    el.addEventListener("focus", () => setGraphActive(item.id));
    el.addEventListener("mouseleave", () => setGraphActive(null));
    el.addEventListener("blur", () => setGraphActive(null));
    el.addEventListener("click", () => {
      history.pushState({ movieId: item.id }, "", `/recommend/${item.id}`);
      graphState.movieId = item.id;
      fetchAndRenderGraph(item.id);
    });

    els.graphNodes.appendChild(el);
    satelliteEls.set(item.id, el);
  }

  graphState._edgeMap = edgeMap;
  graphState._satelliteEls = satelliteEls;
  graphState._items = items;

  for (const [, edge] of edgeMap) {
    edge.hit.addEventListener("mouseenter", () => setGraphActive(Number(edge.hit.dataset.id)));
    edge.hit.addEventListener("mouseleave", () => setGraphActive(null));
  }
}

function setGraphActive(id) {
  if (graphState.activeId === id) return;
  graphState.activeId = id;

  const edges = graphState._edgeMap || new Map();
  const satellites = graphState._satelliteEls || new Map();

  for (const [key, edge] of edges) {
    const active = key === id;
    edge.line.setAttribute("stroke", active ? "#e5a93c" : "rgba(229,169,60,0.85)");
    edge.line.setAttribute("stroke-opacity", active ? 0.95 : edge.opacity);
    edge.line.setAttribute("stroke-width", active ? edge.width + 1.6 : edge.width);
  }

  for (const [key, el] of satellites) {
    el.classList.toggle("is-active", key === id);
  }

  const item = id == null ? null : (graphState._items || []).find((m) => m.id === id);
  if (item) {
    renderInspector(item, { isCenter: false });
  } else if (graphState.payload) {
    renderInspector(graphState.payload.movie, { isCenter: true });
  }
}

/* ------------------------------------------------------------ inspector UI */

function inspectorPoster(movie) {
  const wrap = document.createElement("div");
  wrap.className = "inspector-poster";
  const url = posterUrl(movie.poster_path);
  if (url) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = `${movie.title} poster`;
    img.onerror = () => img.replaceWith(buildGraphFallback(movie));
    wrap.appendChild(img);
  } else {
    wrap.appendChild(buildGraphFallback(movie));
  }
  return wrap;
}

function bar(label, value, variant) {
  const pct = clamp(Math.round((Number(value) || 0) * 100), 0, 100);
  const wrap = document.createElement("div");
  wrap.innerHTML = `
    <div class="inspector-bar-label"><span>${label}</span><b>${pct}%</b></div>
    <div class="inspector-bar-track"><div class="inspector-bar-fill ${variant || ""}" style="width:${pct}%"></div></div>
  `;
  return wrap;
}

function renderInspector(movie, { isCenter = false } = {}) {
  const box = els.graphInspector;
  box.innerHTML = "";

  if (!movie) {
    box.innerHTML = `
      <div class="inspector-empty">
        <strong>Pick a film</strong>
        Hover any poster in the constellation to inspect the match, or search above to re-centre the map.
      </div>
    `;
    return;
  }

  const top = document.createElement("div");
  top.className = "inspector-top";
  top.appendChild(inspectorPoster(movie));

  const head = document.createElement("div");
  head.className = "inspector-head";

  const genres = movie.genre ? movie.genre.split(",").map((g) => g.trim()).filter(Boolean).slice(0, 3) : [];
  const metaBits = [];
  if (movie.year) metaBits.push(escapeHtml(movie.year));
  if (movie.imdb_rating) metaBits.push(`<b>★ ${Number(movie.imdb_rating).toFixed(1)}</b>`);
  if (movie.imdb_voting) metaBits.push(`${formatVotes(movie.imdb_voting)} votes`);

  head.innerHTML = `
    <h3 class="inspector-title">${escapeHtml(movie.title)}</h3>
    <div class="inspector-meta">${metaBits.join(" · ") || "—"}</div>
    ${movie.director ? `<div class="inspector-meta">Directed by ${escapeHtml(movie.director.split(",")[0])}</div>` : ""}
  `;
  top.appendChild(head);
  box.appendChild(top);

  if (genres.length) {
    const g = document.createElement("div");
    g.className = "inspector-genres";
    for (const name of genres) {
      const chip = document.createElement("span");
      chip.className = "inspector-genre";
      chip.textContent = name;
      g.appendChild(chip);
    }
    box.appendChild(g);
  }

  if (movie.overview) {
    const p = document.createElement("p");
    p.className = "inspector-overview";
    p.textContent = movie.overview;
    box.appendChild(p);
  }

  if (!isCenter) {
    const bars = document.createElement("div");
    bars.className = "inspector-bars";
    bars.appendChild(bar("Overall match", movie.score, ""));
    bars.appendChild(bar("Story similarity", movie.story_sim, "story"));
    bars.appendChild(bar("Metadata similarity", movie.meta_sim, "meta"));
    box.appendChild(bars);
  } else {
    const payload = graphState.payload || {};
    const requested = Number(payload.alpha);
    const effective = Number(payload.effective_alpha);
    const gated =
      Number.isFinite(requested) &&
      Number.isFinite(effective) &&
      effective < requested - 0.01;

    const note = document.createElement("div");
    note.className = "inspector-genre" + (gated ? " is-note" : "");
    note.textContent = gated
      ? "Metadata-led match — this film has little plot text, so the story signal is down-weighted."
      : "Center of this graph";
    box.appendChild(note);
  }

  const detailBtn = document.createElement("button");
  detailBtn.type = "button";
  detailBtn.className = "btn btn-primary";
  detailBtn.textContent = "View Full Details";
  detailBtn.addEventListener("click", () => navigateToMovie(movie.id));
  box.appendChild(detailBtn);
}

/* ------------------------------------------------------- graph search picker */

function hideGraphSearchResults() {
  els.graphSearchResults.classList.add("hidden");
  els.graphSearchResults.innerHTML = "";
}

async function runGraphSearch(query) {
  try {
    const res = await fetch(
      `/api/movies?q=${encodeURIComponent(query)}&limit=8&sort=popularity`
    );
    const data = await res.json();
    renderGraphSearchResults(data.items || []);
  } catch (err) {
    hideGraphSearchResults();
  }
}

function renderGraphSearchResults(items) {
  const box = els.graphSearchResults;
  box.innerHTML = "";

  if (!items.length) {
    box.innerHTML = `<div class="inspector-empty" style="padding:16px 10px">No films matched that search.</div>`;
    box.classList.remove("hidden");
    return;
  }

  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "graph-result";
    btn.setAttribute("role", "option");

    const thumb = document.createElement("div");
    thumb.className = "graph-result-thumb";
    const url = posterUrl(item.poster_path);
    if (url) {
      const img = document.createElement("img");
      img.src = url;
      img.alt = "";
      img.loading = "lazy";
      thumb.appendChild(img);
    } else {
      thumb.textContent = item.year || "N/A";
    }

    const body = document.createElement("div");
    body.className = "graph-result-body";
    body.innerHTML = `
      <div class="graph-result-title">${escapeHtml(item.title)}</div>
      <div class="graph-result-meta">${escapeHtml([item.year, item.director ? item.director.split(",")[0] : ""].filter(Boolean).join(" · ") || "—")}</div>
    `;

    const rating = document.createElement("div");
    rating.className = "graph-result-rating";
    rating.textContent = item.imdb_rating ? `★ ${Number(item.imdb_rating).toFixed(1)}` : "";

    btn.appendChild(thumb);
    btn.appendChild(body);
    btn.appendChild(rating);

    btn.addEventListener("click", () => {
      hideGraphSearchResults();
      els.graphSearchInput.value = "";
      els.graphSearchClear.classList.add("hidden");
      history.pushState({ movieId: item.id }, "", `/recommend/${item.id}`);
      graphState.movieId = item.id;
      fetchAndRenderGraph(item.id);
    });

    box.appendChild(btn);
  }

  box.classList.remove("hidden");
}

/* -------------------------------------------------------------- app wiring */

async function initMetadata() {
  const [gRes, lRes] = await Promise.all([
    fetch("/api/genres?limit=35"),
    fetch("/api/languages?limit=30"),
  ]);
  const gData = await gRes.json();
  const lData = await lRes.json();

  els.genreStrip.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = "genre-pill active";
  allBtn.dataset.genre = "";
  allBtn.textContent = "All Genres";
  allBtn.addEventListener("click", () => {
    state.genre = "";
    state.page = 1;
    state.mode = hasActiveFilters() ? "browse" : "random";
    syncControlsFromState();
    loadCurrentView();
  });
  els.genreStrip.appendChild(allBtn);

  for (const g of gData.genres || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "genre-pill";
    btn.dataset.genre = g.name;
    btn.textContent = g.name;
    btn.title = `${g.count.toLocaleString()} films`;
    btn.addEventListener("click", () => {
      state.genre = state.genre === g.name ? "" : g.name;
      state.page = 1;
      state.mode = hasActiveFilters() ? "browse" : "random";
      syncControlsFromState();
      loadCurrentView();
    });
    els.genreStrip.appendChild(btn);
  }

  for (const l of lData.languages || []) {
    const opt = document.createElement("option");
    opt.value = l.code;
    opt.textContent = `${l.code.toUpperCase()} (${l.count.toLocaleString()})`;
    els.filterLanguage.appendChild(opt);
  }
}

function bindEvents() {
  els.brandLink.addEventListener("click", (e) => {
    e.preventDefault();
    history.pushState({}, "", "/");
    resetAllFilters();
  });

  els.graphNavBtn.addEventListener("click", () => {
    history.pushState({}, "", "/recommend");
    loadGraphView(null);
  });

  els.shuffleBtn.addEventListener("click", () => {
    history.pushState({}, "", "/");
    if (hasActiveFilters()) {
      state.sort = "random";
      state.page = 1;
      syncControlsFromState();
      loadCurrentView();
    } else {
      fetchRandomMovies();
    }
  });

  els.searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    clearTimeout(searchTimer);
    state.q = els.searchInput.value.trim();
    state.page = 1;
    state.mode = hasActiveFilters() ? "browse" : "random";
    history.pushState({}, "", "/");
    loadCurrentView();
  });

  els.searchInput.addEventListener("input", () => {
    const val = els.searchInput.value.trim();
    els.clearSearchBtn.classList.toggle("hidden", !val);
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.q = val;
      state.page = 1;
      state.mode = hasActiveFilters() ? "browse" : "random";
      loadCurrentView();
    }, 300);
  });

  els.clearSearchBtn.addEventListener("click", () => {
    state.q = "";
    state.page = 1;
    state.mode = hasActiveFilters() ? "browse" : "random";
    syncControlsFromState();
    loadCurrentView();
  });

  const onFilterChange = () => {
    state.yearMin = els.filterYearMin.value.trim();
    state.yearMax = els.filterYearMax.value.trim();
    state.ratingMin = els.filterRating.value;
    state.minVotes = els.filterVotes.value;
    state.language = els.filterLanguage.value;
    state.sort = els.filterSort.value;
    state.page = 1;
    state.mode = hasActiveFilters() || state.sort !== "popularity" ? "browse" : "random";
    loadCurrentView();
  };

  [
    els.filterYearMin,
    els.filterYearMax,
    els.filterRating,
    els.filterVotes,
    els.filterLanguage,
    els.filterSort,
  ].forEach((el) => el.addEventListener("change", onFilterChange));

  els.resetFiltersBtn.addEventListener("click", resetAllFilters);

  els.prevPageBtn.addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      loadCurrentView();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });

  els.nextPageBtn.addEventListener("click", () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      loadCurrentView();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });

  /* --- graph controls ---------------------------------------------------- */
  els.graphRandomBtn.addEventListener("click", () => loadRandomGraphCenter({ push: "push" }));

  els.graphAlpha.addEventListener("input", () => {
    const value = Number(els.graphAlpha.value);
    els.graphAlphaValue.textContent = value.toFixed(2);
    graphState.alpha = value;
    clearTimeout(graphState.alphaTimer);
    graphState.alphaTimer = setTimeout(() => {
      if (graphState.movieId) fetchAndRenderGraph(graphState.movieId);
    }, 380);
  });

  els.graphNeighbors.addEventListener("change", () => {
    graphState.neighbors = Number(els.graphNeighbors.value) || 12;
    if (graphState.movieId) fetchAndRenderGraph(graphState.movieId);
  });

  els.graphSearchInput.addEventListener("input", () => {
    const query = els.graphSearchInput.value.trim();
    els.graphSearchClear.classList.toggle("hidden", !query);
    clearTimeout(graphState.searchTimer);
    if (!query) {
      hideGraphSearchResults();
      return;
    }
    graphState.searchTimer = setTimeout(() => runGraphSearch(query), 240);
  });

  els.graphSearchInput.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      hideGraphSearchResults();
      els.graphSearchInput.blur();
    }
  });

  els.graphSearchClear.addEventListener("click", () => {
    els.graphSearchInput.value = "";
    els.graphSearchClear.classList.add("hidden");
    hideGraphSearchResults();
    els.graphSearchInput.focus();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".graph-search-wrap")) hideGraphSearchResults();
  });

  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(() => {
      clearTimeout(graphState.resizeTimer);
      graphState.resizeTimer = setTimeout(() => {
        if (graphState.payload && !els.graphView.classList.contains("hidden")) {
          renderGraph(graphState.payload);
        }
      }, 180);
    });
    observer.observe(els.graphCanvas);
  }

  window.addEventListener("popstate", handleRoute);
}

/* -------------------------------------------------------------- routing */

function handleRoute() {
  const path = window.location.pathname;

  const recMatch = path.match(/^\/recommend(?:\/(\d+))?\/?$/);
  if (recMatch) {
    loadGraphView(recMatch[1] ? Number(recMatch[1]) : null);
    return;
  }

  const movieMatch = path.match(/^\/movie\/(\d+)/);
  if (movieMatch) {
    openMovieDetail(Number(movieMatch[1]));
    return;
  }

  loadCurrentView();
}

async function bootstrap() {
  bindEvents();
  await initMetadata();
  els.graphAlphaValue.textContent = Number(els.graphAlpha.value).toFixed(2);
  handleRoute();
}

bootstrap();
