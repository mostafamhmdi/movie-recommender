import { mountStoryView } from "./story.js";

const TMDB_POSTER_BASE = "https://image.tmdb.org/t/p/w500";
const SVG_NS = "http://www.w3.org/2000/svg";
const RECENT_KEY = "cinevault.recentSearches.v1";
const RECENT_LIMIT = 5;

const CANONICAL_GENRES = [
  "Action",
  "Adventure",
  "Animation",
  "Biography",
  "Comedy",
  "Crime",
  "Documentary",
  "Drama",
  "Family",
  "Fantasy",
  "Film Noir",
  "History",
  "Horror",
  "Music",
  "Musical",
  "Mystery",
  "Romance",
  "Science Fiction",
  "Sport",
  "Thriller",
  "TV Movie",
  "War",
  "Western",
];
const CANONICAL_BY_LOWER = new Map(CANONICAL_GENRES.map((g) => [g.toLowerCase(), g]));

const GENRE_BLURBS = {
  Action: "Momentum, danger, and bodies in motion — the archive at full velocity.",
  Adventure: "Maps, horizons, and the stubborn urge to see what lies beyond.",
  Animation: "Hand-drawn worlds, digital dreamscapes, and everything in between.",
  Biography: "Lives retold, revised, and occasionally reinvented.",
  Comedy: "The oldest social technology: laughter in the dark.",
  Crime: "Bad deeds, long shadows, and the people who live inside them.",
  Documentary: "The world, observed — essays, portraits, and arguments.",
  Drama: "The human condition, played out in close-up.",
  Family: "Films built for the living room and the long car ride home.",
  Fantasy: "Older magic, new mythologies, and impossible doorways.",
  "Film Noir": "Rain-slick streets, fatal women, and decisions made too late.",
  History: "The past, staged, argued over, and made vivid again.",
  Horror: "What waits in the dark — and what we bring with us.",
  Music: "Performance, sound, and the lives that make both possible.",
  Musical: "When feeling becomes song and the room starts to move.",
  Mystery: "Clues, gaps, and the pleasure of not knowing yet.",
  Romance: "Desire, timing, and the distance between two people.",
  "Science Fiction": "Other futures, other machines, and the same old questions.",
  Sport: "Bodies under pressure, teams under lights, games that matter.",
  Thriller: "The clock, the chase, and the nerve that holds.",
  "TV Movie": "Small-screen stories with big-screen ambitions.",
  War: "Conflict at the centre of the frame, and everything it displaces.",
  Western: "Frontiers, silences, and the myth of the open country.",
};

const ORBIT_ICON = `
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
    <circle cx="12" cy="12" r="2.3"></circle>
    <ellipse cx="12" cy="12" rx="8.4" ry="3.5" transform="rotate(-27 12 12)"></ellipse>
    <ellipse cx="12" cy="12" rx="8.4" ry="3.5" transform="rotate(47 12 12)"></ellipse>
  </svg>`;

/* ------------------------------------------------------------------ state */

const state = {
  route: { name: "discover", movieId: null, genre: null },
  browse: {
    mode: "acclaimed", // "acclaimed" | "archive" | "browse" | "moods"
    q: "",
    genre: "",
    genreLabel: "",
    person: "",
    yearMin: "",
    yearMax: "",
    ratingMin: "",
    minVotes: "",
    maxVotes: "",
    language: "",
    sort: "popularity",
    preset: "",
    page: 1,
    limit: 24,
    total: 0,
    totalPages: 1,
    requestSeq: 0,
  },
  hero: { data: null, loading: false, seq: 0 },
  genres: {
    strip: [],
    languages: [],
    items: [],
    loaded: false,
    loading: false,
    loadPromise: null,
  },
  search: {
    items: [],
    activeIndex: -1,
    timer: null,
    requestSeq: 0,
    recent: loadRecent(),
  },
  graph: {
    movieId: null,
    alpha: 0.6,
    neighbors: 12,
    payload: null,
    activeId: null,
    hoverId: null,
    pinnedId: null,
    trail: [],
    trailMeta: new Map(),
    requestSeq: 0,
    alphaTimer: null,
    resizeTimer: null,
    searchTimer: null,
    searchItems: [],
    searchActive: -1,
    seeds: [],
    excludeSeeds: [],
    negWeight: 0.35,
    mode: "blend",
    modeExplicit: false,
    addMode: false,
    excludeMode: false,
    _edgeMap: new Map(),
    _nodeEls: new Map(),
    _ringMap: new Map(),
    _itemTier: new Map(),
    _items: [],
    _sunEl: null,
    _seedAnchors: new Map(),
  },
};

const els = {
  brandLink: document.getElementById("brand-link"),
  primaryNav: document.getElementById("primary-nav"),
  navLinks: Array.from(document.querySelectorAll(".nav-link")),
  searchShell: document.getElementById("search-shell"),
  searchForm: document.getElementById("search-form"),
  searchInput: document.getElementById("search-input"),
  searchKbd: document.getElementById("search-kbd"),
  clearSearchBtn: document.getElementById("clear-search-btn"),
  searchDropdown: document.getElementById("search-dropdown"),
  shuffleBtn: document.getElementById("shuffle-btn"),
  graphNavBtn: document.getElementById("graph-nav-btn"),

  browseView: document.getElementById("browse-view"),
  heroWrap: document.getElementById("hero-wrap"),
  heroSpotlight: document.getElementById("hero-spotlight"),
  discoverToolbar: document.getElementById("discover-toolbar"),
  modeToggle: document.getElementById("mode-toggle"),
  genreStripWrap: document.getElementById("genre-strip-wrap"),
  genreStrip: document.getElementById("genre-strip"),
  genrePresets: document.getElementById("genre-presets"),
  genreBanner: document.getElementById("genre-banner"),
  filterDrawer: document.getElementById("filter-drawer"),
  filtersToggle: document.getElementById("filters-toggle"),
  filterBadge: document.getElementById("filter-badge"),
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

  genresView: document.getElementById("genres-view"),
  genreHubGrid: document.getElementById("genre-hub-grid"),

  detailView: document.getElementById("detail-view"),

  galaxyView: document.getElementById("galaxy-view"),
  galaxyStage: document.getElementById("galaxy-stage"),
  galaxyCanvas: document.getElementById("galaxy-canvas"),
  galaxySvg: document.getElementById("galaxy-svg"),
  galaxyNodes: document.getElementById("galaxy-nodes"),
  galaxyAura: document.getElementById("galaxy-aura"),
  galaxyTiers: document.getElementById("galaxy-tiers"),
  galaxyLoading: document.getElementById("galaxy-loading"),
  galaxyInspector: document.getElementById("graph-inspector"),
  galaxySearchWrap: document.getElementById("galaxy-search-wrap"),
  galaxySearchInput: document.getElementById("galaxy-search-input"),
  galaxySearchResults: document.getElementById("galaxy-search-results"),
  galaxySearchClear: document.getElementById("galaxy-search-clear"),
  galaxySeedDock: document.getElementById("galaxy-seed-dock"),
  galaxyModeToggle: document.getElementById("galaxy-mode-toggle"),
  graphRandomBtn: document.getElementById("graph-random-btn"),
  graphAlpha: document.getElementById("graph-alpha"),
  graphAlphaValue: document.getElementById("graph-alpha-value"),
  graphNeighbors: document.getElementById("graph-neighbors"),
  journeyTrail: document.getElementById("journey-trail"),
  storyView: document.getElementById("story-view"),
  moodTreeStage: document.getElementById("mood-tree-stage"),
};

/* ------------------------------------------------------------------ utils */

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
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

function backdropUrl(posterPath) {
  const url = posterUrl(posterPath);
  return url ? url.replace("/w500", "/w780") : null;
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

function primaryName(raw) {
  if (!raw) return "";
  return String(raw).split(",")[0].trim();
}

function splitNames(raw, max = 18) {
  if (!raw) return [];
  return String(raw)
    .split(",")
    .map((n) => n.trim())
    .filter(Boolean)
    .slice(0, max);
}

function cleanGenres(raw) {
  const list = String(raw || "")
    .split(",")
    .map((g) => g.trim())
    .filter(Boolean);
  const seen = new Set();
  const canonical = [];
  for (const name of list) {
    const display = CANONICAL_BY_LOWER.get(name.toLowerCase());
    if (display && !seen.has(display)) {
      seen.add(display);
      canonical.push(display);
    }
  }
  if (canonical.length) return canonical;
  const fallback = list.filter((name) => !/film$/i.test(name) || /film noir/i.test(name));
  return Array.from(new Set(fallback)).slice(0, 3);
}

function isTypingTarget(target) {
  if (!target || !(target instanceof Element)) return false;
  return Boolean(
    target.closest("input, textarea, select, [contenteditable='true'], [contenteditable='']")
  );
}

function svgEl(name, attrs = {}) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

function loadRecent() {
  try {
    const raw = window.localStorage.getItem(RECENT_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.slice(0, RECENT_LIMIT) : [];
  } catch (err) {
    return [];
  }
}

function saveRecent(list) {
  try {
    window.localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, RECENT_LIMIT)));
  } catch (err) {
    /* storage can be unavailable in privacy modes */
  }
}

function pushRecent(entry) {
  if (!entry) return;
  const next = state.search.recent.filter((item) => {
    if (entry.query) return !(item.query && item.query.toLowerCase() === entry.query.toLowerCase());
    return !(item.id && entry.id && item.id === entry.id);
  });
  next.unshift(entry);
  state.search.recent = next.slice(0, RECENT_LIMIT);
  saveRecent(state.search.recent);
}

function clearRecent() {
  state.search.recent = [];
  saveRecent([]);
}

function debounceTimer(key, ms, fn) {
  window.clearTimeout(state[key]);
  state[key] = window.setTimeout(fn, ms);
}

/* -------------------------------------------------------------- poster art */

function buildPosterFallback(movie) {
  const wrap = document.createElement("div");
  wrap.className = "poster-fallback";
  wrap.innerHTML = `
    <span class="poster-fallback-year">${movie.year ? escapeHtml(movie.year) : "Archive"}</span>
    <span class="poster-fallback-title">${escapeHtml(movie.title || "Untitled")}</span>
    <span class="poster-fallback-dir">${escapeHtml(primaryName(movie.director))}</span>
  `;
  return wrap;
}

function buildGraphFallback(movie) {
  const wrap = document.createElement("div");
  wrap.className = "gn-fallback";
  wrap.innerHTML = `
    <span>${movie.year ? escapeHtml(movie.year) : "N/A"}</span>
    <span>${escapeHtml(movie.title || "Untitled")}</span>
  `;
  return wrap;
}

function makePosterImage(movie, { className = "poster-img", lazy = true, variant = "grid" } = {}) {
  const fallback = variant === "graph"
    ? () => buildGraphFallback(movie)
    : () => buildPosterFallback(movie);
  const url = posterUrl(movie.poster_path);
  if (!url) return fallback();
  const img = document.createElement("img");
  img.className = className;
  img.alt = `${movie.title} poster`;
  if (lazy) img.loading = "lazy";
  let settled = false;
  const settle = (node) => {
    if (settled) return;
    settled = true;
    window.clearTimeout(timer);
    img.replaceWith(node);
  };
  // Offline or very slow image hosts never fire `error`, so guard with a timer.
  const timer = window.setTimeout(() => {
    if (!img.complete || img.naturalWidth === 0) settle(fallback());
  }, 3200);
  img.onload = () => {
    settled = true;
    window.clearTimeout(timer);
  };
  img.onerror = () => settle(fallback());
  img.src = url;
  return img;
}

/* -------------------------------------------------------------- navigation */

function parseRoute(pathname = window.location.pathname, search = window.location.search) {
  if (pathname === "/" || pathname === "") return { name: "discover" };
  if (/^\/genres\/?$/.test(pathname)) return { name: "genres" };
  if (/^\/story\/?$/.test(pathname)) return { name: "story" };
  if (/^\/moods\/?$/.test(pathname)) return { name: "moods" };

  const genreMatch = pathname.match(/^\/genres\/(.+?)\/?$/);
  if (genreMatch) {
    let name = genreMatch[1];
    try {
      name = decodeURIComponent(name);
    } catch (err) {
      /* keep raw */
    }
    return { name: "genre", genre: name };
  }

  const recMatch = pathname.match(/^\/recommend(?:\/(\d+))?\/?$/);
  if (recMatch) {
    const route = {
      name: "galaxy",
      movieId: recMatch[1] ? Number(recMatch[1]) : null,
      ids: null,
      exclude: null,
      mode: null,
    };
    if (!recMatch[1]) {
      const params = new URLSearchParams(search || "");
      const idsParam = params.get("ids");
      if (idsParam) {
        const ids = idsParam
          .split(",")
          .map((part) => Number(part.trim()))
          .filter((n) => Number.isInteger(n) && n > 0);
        if (ids.length) route.ids = ids.slice(0, 5);
      }
      const excludeParam = params.get("exclude");
      if (excludeParam) {
        const excluded = excludeParam
          .split(",")
          .map((part) => Number(part.trim()))
          .filter((n) => Number.isInteger(n) && n > 0);
        if (excluded.length) route.exclude = excluded.slice(0, 3);
      }
      const modeParam = params.get("mode");
      if (modeParam === "blend" || modeParam === "mix") route.mode = modeParam;
    }
    return route;
  }

  const movieMatch = pathname.match(/^\/movie\/(\d+)\/?$/);
  if (movieMatch) return { name: "movie", movieId: Number(movieMatch[1]) };

  return { name: "notfound" };
}

function navigate(path, { replace = false } = {}) {
  if (replace) history.replaceState({}, "", path);
  else history.pushState({}, "", path);
  handleRoute();
}

function handleRoute() {
  const route = parseRoute();
  closeSearch();
  closeGalaxySearch();

  if (route.name === "notfound") {
    history.replaceState({}, "", "/");
    route.name = "discover";
  }

  state.route = route;
  updateNav();
  updateGraphButton();

  if (route.name === "discover") {
    showDiscoverRoute();
    return;
  }
  if (route.name === "genres") {
    showGenresRoute();
    return;
  }
  if (route.name === "genre") {
    showGenreRoute(route.genre);
    return;
  }
  if (route.name === "moods") {
    showMoodRoute();
    return;
  }
  if (route.name === "story") {
    hideAllViews();
    els.storyView.classList.remove("hidden");
    document.title = "Story Search · CineVault";
    window.__cinevaultPrevRoute = "story";
    mountStoryView(els.storyView, { navigate, makePosterImage, ORBIT_ICON });
    try {
      const prefill = sessionStorage.getItem("cinevault.story.prefill");
      if (prefill) {
        sessionStorage.removeItem("cinevault.story.prefill");
        const ta = els.storyView.querySelector("#story-prompt");
        if (ta) {
          ta.value = prefill;
          ta.dispatchEvent(new Event("input", { bubbles: true }));
          ta.focus();
        }
      }
    } catch (err) {
      /* storage may be unavailable */
    }
    return;
  }
  if (route.name === "movie") {
    showMovieRoute(route.movieId);
    return;
  }
  if (route.name === "galaxy") {
    showGalaxyRoute(route.movieId, route);
  }
}

function updateNav() {
  const active =
    state.route.name === "genres" || state.route.name === "genre"
      ? "genres"
      : state.route.name === "galaxy"
        ? "galaxy"
        : state.route.name === "story"
          ? "story"
          : "discover";
  for (const link of els.navLinks) {
    link.classList.toggle("is-active", link.dataset.nav === active);
    link.setAttribute("aria-current", link.dataset.nav === active ? "page" : "false");
  }
}

function galaxyTarget() {
  if (state.route.name === "movie" && state.route.movieId) {
    return `/recommend/${state.route.movieId}`;
  }
  if (
    state.route.name === "galaxy" &&
    state.graph.seeds.length &&
    (state.graph.seeds.length > 1 || (state.graph.excludeSeeds || []).length)
  ) {
    return galaxyUrlForSeeds(state.graph.seeds, state.graph.mode || "blend");
  }
  if (state.route.name === "galaxy" && state.graph.movieId) {
    return `/recommend/${state.graph.movieId}`;
  }
  return "/recommend";
}

function updateGraphButton() {
  if (!els.graphNavBtn) return;
  const target = galaxyTarget();
  els.graphNavBtn.title =
    state.route.name === "movie" && state.route.movieId
      ? "Explore this film in the galaxy"
      : "Open the recommendation galaxy";
  els.graphNavBtn.dataset.target = target;
}

function hideAllViews() {
  els.browseView.classList.add("hidden");
  els.genresView.classList.add("hidden");
  els.detailView.classList.add("hidden");
  els.galaxyView.classList.add("hidden");
  els.storyView.classList.add("hidden");
}

let moodModulePromise = null;

function setMoodStage(active) {
  els.browseView.classList.toggle("is-mood-mode", active);
  if (els.moodTreeStage) els.moodTreeStage.classList.toggle("hidden", !active);
}

async function mountMoodStage() {
  if (!els.moodTreeStage) return;
  try {
    if (!moodModulePromise) moodModulePromise = import("/static/moods.js?v=3");
    const mod = await moodModulePromise;
    if (state.route.name !== "moods") return;
    mod.mountMoodTree(els.moodTreeStage, {
      navigate,
      createMovieCard,
      makePosterImage,
      ORBIT_ICON,
    });
  } catch (err) {
    els.moodTreeStage.innerHTML = `
      <div class="mood-empty">
        <strong>The mood atlas could not be opened.</strong>
        <span>Refresh the page to try again.</span>
      </div>`;
  }
}

function showMoodRoute() {
  hideAllViews();
  els.browseView.classList.remove("hidden");
  document.title = "Mood Tree — CineVault";
  window.__cinevaultPrevRoute = "moods";
  state.browse.mode = "moods";
  els.heroWrap.classList.add("hidden");
  els.genreBanner.classList.add("hidden");
  els.discoverToolbar.classList.remove("is-genre");
  els.modeToggle.classList.remove("hidden");
  els.genreStripWrap.classList.add("hidden");
  els.genrePresets.classList.add("hidden");
  closeFiltersDrawer();
  els.pagination.classList.add("hidden");
  setMoodStage(true);
  renderModeToggle();
  void mountMoodStage();
}

function showDiscoverRoute() {
  hideAllViews();
  els.browseView.classList.remove("hidden");
  setMoodStage(false);
  document.title = "CineVault — Local Film Archive";
  if (state.browse.mode === "moods") state.browse.mode = "acclaimed";

  const wasGenre = state.browse.genre && state.browse.genreLabel;
  if (wasGenre && state.route.name === "discover" && state.browse.genreLabel) {
    // Leaving a genre room clears its context unless the user explicitly filtered.
    const previous = window.__cinevaultPrevRoute;
    if (previous === "genre") {
      state.browse.genre = "";
      state.browse.genreLabel = "";
      state.browse.mode = "acclaimed";
    }
  }

  els.heroWrap.classList.remove("hidden");
  els.genreBanner.classList.add("hidden");
  els.discoverToolbar.classList.remove("is-genre");
  els.modeToggle.classList.remove("hidden");
  els.genreStripWrap.classList.remove("hidden");
  els.genrePresets.classList.add("hidden");
  els.searchInput.value = state.browse.q || "";

  if (!state.browse.genre) state.browse.mode = state.browse.mode === "browse" ? "acclaimed" : state.browse.mode;
  syncBrowseControls();
  renderModeToggle();
  ensureHero();
  loadBrowse();
  closeFiltersDrawer();
  window.__cinevaultPrevRoute = "discover";
}

function showGenresRoute() {
  hideAllViews();
  els.genresView.classList.remove("hidden");
  document.title = "Genres — CineVault";
  renderGenreHub();
  window.__cinevaultPrevRoute = "genres";
}

function showGenreRoute(name) {
  hideAllViews();
  els.browseView.classList.remove("hidden");
  setMoodStage(false);
  document.title = `${name} — CineVault`;
  window.__cinevaultPrevRoute = "genre";

  const showcase = state.genres.items.find((g) => g.name.toLowerCase() === name.toLowerCase());
  const label = showcase ? showcase.name : name;
  const dbName = showcase ? showcase.db_name : name.toLowerCase() === "film noir" ? "film noir" : name;

  state.browse.q = "";
  state.browse.person = "";
  state.browse.genre = dbName;
  state.browse.genreLabel = label;
  state.browse.mode = "browse";
  state.browse.preset = "";
  state.browse.page = 1;
  state.browse.yearMin = "";
  state.browse.yearMax = "";
  state.browse.ratingMin = "";
  state.browse.minVotes = "";
  state.browse.maxVotes = "";
  state.browse.language = "";
  state.browse.sort = "popularity";

  els.heroWrap.classList.add("hidden");
  els.genreBanner.classList.remove("hidden");
  els.discoverToolbar.classList.add("is-genre");
  els.modeToggle.classList.add("hidden");
  els.genreStripWrap.classList.add("hidden");
  els.genrePresets.classList.remove("hidden");
  els.searchInput.value = "";

  renderGenreBanner(label);
  renderPresets();
  syncBrowseControls();
  loadBrowse();
  closeFiltersDrawer();

  if (!state.genres.loaded) {
    ensureGenreShowcase().then(() => {
      if (state.route.name !== "genre") return;
      const current = state.route.genre.toLowerCase();
      if (current !== name.toLowerCase()) return;
      const fresh = state.genres.items.find((g) => g.name.toLowerCase() === current);
      if (fresh && fresh.db_name !== state.browse.genre) {
        state.browse.genre = fresh.db_name;
        state.browse.genreLabel = fresh.name;
        loadBrowse();
      }
      renderGenreBanner(fresh ? fresh.name : label);
    });
  }
}

function showMovieRoute(movieId) {
  hideAllViews();
  els.detailView.classList.remove("hidden");
  window.__cinevaultPrevRoute = "movie";
  openMovieDetail(movieId);
}

function showGalaxyRoute(movieId, route = null) {
  hideAllViews();
  els.galaxyView.classList.remove("hidden");
  window.__cinevaultPrevRoute = "galaxy";
  syncGraphControls();
  void els.galaxyCanvas.offsetWidth;

  const routeIds = route && Array.isArray(route.ids) ? route.ids : null;
  if (routeIds && routeIds.length) {
    const mode =
      (route && route.mode) || (state.graph.modeExplicit ? state.graph.mode : "blend");
    state.graph.mode = mode;
    if (route && route.mode) state.graph.modeExplicit = true;
    state.graph.pinnedId = null;
    state.graph.hoverId = null;
    state.graph.activeId = null;
    const routeExclude = route && Array.isArray(route.exclude) ? route.exclude : [];
    state.graph.seeds = routeIds.map((id) => {
      const existing = state.graph.seeds.find((seed) => seed.id === id);
      return existing || { id, title: `Film #${id}`, year: null, poster_path: null };
    });
    state.graph.excludeSeeds = routeExclude
      .filter((id) => !routeIds.includes(id))
      .map((id) => {
        const existing = (state.graph.excludeSeeds || []).find((seed) => seed.id === id);
        return existing || { id, title: `Film #${id}`, year: null, poster_path: null };
      });
    renderSeedDock();
    loadGalaxyMulti(routeIds, mode, routeExclude);
    return;
  }

  if (movieId) {
    state.graph.excludeSeeds = [];
    if (!(state.graph.seeds.length === 1 && state.graph.seeds[0].id === movieId)) {
      state.graph.seeds = [];
      renderSeedDock();
    }
    reconcileGalaxyTrail(movieId);
    graphStateCenter(movieId);
  } else if (state.graph.movieId) {
    history.replaceState({}, "", `/recommend/${state.graph.movieId}`);
    graphStateCenter(state.graph.movieId);
  } else {
    pickRandomAcclaimedCenter({ replace: true });
  }
}

/* ------------------------------------------------------------------ header */

function bindHeader() {
  els.brandLink.addEventListener("click", (e) => {
    e.preventDefault();
    resetBrowseFilters({ keepMode: false });
    navigate("/");
  });

  els.navLinks.forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      const nav = link.dataset.nav;
      if (nav === "discover") {
        resetBrowseFilters({ keepMode: false });
        navigate("/");
      } else if (nav === "genres") {
        navigate("/genres");
      } else if (nav === "story") {
        navigate("/story");
      } else {
        navigate(galaxyTarget());
      }
    });
  });

  els.graphNavBtn.addEventListener("click", () => {
    navigate(els.graphNavBtn.dataset.target || galaxyTarget());
  });

  els.shuffleBtn.addEventListener("click", shuffleAction);
}

function shuffleAction() {
  if (state.route.name === "genre") {
    state.browse.preset = "";
    state.browse.sort = "random";
    state.browse.mode = "browse";
    state.browse.page = 1;
    syncBrowseControls();
    loadBrowse();
    window.scrollTo({ top: 0, behavior: "smooth" });
    return;
  }

  if (state.route.name === "discover") {
    if (hasActiveFilters() || state.browse.sort !== "popularity") {
      state.browse.preset = "";
      state.browse.sort = "random";
      state.browse.mode = "browse";
      state.browse.page = 1;
      syncBrowseControls();
      loadBrowse();
    } else {
      state.browse.mode = state.browse.mode === "archive" ? "acclaimed" : "archive";
      syncBrowseControls();
      renderModeToggle();
      loadBrowse();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
    return;
  }

  resetBrowseFilters({ keepMode: true });
  state.browse.mode = "archive";
  navigate("/");
}

/* ------------------------------------------------------------- live search */

function bindSearch() {
  els.searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const query = els.searchInput.value.trim();
    if (!query) {
      closeSearch();
      resetBrowseFilters({ keepMode: false });
      navigate("/");
      return;
    }
    performSearch(query);
  });

  els.searchInput.addEventListener("input", () => {
    const query = els.searchInput.value.trim();
    els.clearSearchBtn.classList.toggle("hidden", !query);
    window.clearTimeout(state.search.timer);

    if (!query) {
      state.search.requestSeq += 1;
      renderRecentDropdown();
      return;
    }

    state.search.timer = window.setTimeout(() => fetchSearchSuggest(query), 220);
  });

  els.searchInput.addEventListener("focus", () => {
    if (!els.searchInput.value.trim()) renderRecentDropdown();
  });

  els.searchInput.addEventListener("keydown", handleSearchKeydown);

  els.clearSearchBtn.addEventListener("click", () => {
    els.searchInput.value = "";
    els.clearSearchBtn.classList.add("hidden");
    state.search.requestSeq += 1;
    closeSearch();
    if (state.route.name === "discover" || state.route.name === "genre") {
      state.browse.q = "";
      state.browse.page = 1;
      state.browse.mode = state.route.name === "genre" ? "browse" : hasActiveFilters() ? "browse" : "acclaimed";
      if (state.route.name === "discover") syncBrowseControls();
      loadBrowse();
    }
    els.searchInput.focus();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest("#search-shell")) closeSearch();
    if (!e.target.closest("#galaxy-search-wrap")) closeGalaxySearch();
  });

  document.addEventListener("keydown", (e) => {
    const isShortcut =
      ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") ||
      (e.key === "/" && !isTypingTarget(e.target) && !e.ctrlKey && !e.metaKey && !e.altKey);
    if (isShortcut) {
      e.preventDefault();
      els.searchInput.focus();
      els.searchInput.select();
    }
  });
}

function performSearch(query) {
  pushRecent({ query });
  closeSearch();
  els.searchInput.value = query;
  els.clearSearchBtn.classList.remove("hidden");
  state.browse.q = query;
  state.browse.genre = "";
  state.browse.genreLabel = "";
  state.browse.person = "";
  state.browse.page = 1;
  state.browse.mode = "browse";
  state.browse.preset = "";
  if (state.route.name === "discover" || state.route.name === "genre") {
    history.pushState({}, "", "/");
    state.route = { name: "discover", movieId: null, genre: null };
    updateNav();
    updateGraphButton();
    hideAllViews();
    els.browseView.classList.remove("hidden");
    els.heroWrap.classList.add("hidden");
    els.genreBanner.classList.add("hidden");
    els.discoverToolbar.classList.remove("is-genre");
    els.modeToggle.classList.remove("hidden");
    els.genreStripWrap.classList.remove("hidden");
    els.genrePresets.classList.add("hidden");
    syncBrowseControls();
    renderModeToggle();
    loadBrowse();
  } else {
    navigate("/");
  }
}

function fetchSearchSuggest(query) {
  const seq = ++state.search.requestSeq;
  fetch(`/api/search/suggest?q=${encodeURIComponent(query)}&limit=8`)
    .then((res) => (res.ok ? res.json() : { items: [] }))
    .then((data) => {
      if (seq !== state.search.requestSeq) return;
      const items = (data.items || []).map((movie) => ({ type: "movie", movie }));
      renderSearchDropdown(items, { emptyQuery: false, query });
    })
    .catch(() => {
      if (seq === state.search.requestSeq) {
        renderSearchDropdown([], { emptyQuery: false, query });
      }
    });
}

function renderRecentDropdown() {
  const recents = state.search.recent.map((entry) =>
    entry.query ? { type: "query", query: entry.query } : { type: "movie", movie: entry, recent: true }
  );
  renderSearchDropdown(recents, { emptyQuery: true });
}

function renderSearchDropdown(items, { emptyQuery = false, query = "" } = {}) {
  const box = els.searchDropdown;
  box.innerHTML = "";
  state.search.items = items;
  state.search.activeIndex = -1;
  els.searchInput.setAttribute("aria-expanded", "true");
  els.searchInput.removeAttribute("aria-activedescendant");

  if (emptyQuery) {
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "search-empty";
      empty.innerHTML = `
        <strong style="display:block;color:var(--text);font-family:var(--serif);font-size:1.05rem;margin-bottom:6px">Search the vault</strong>
        Try <em>Inception</em>, <em>The Godfather</em>, <em>Dune</em> or a director's name.
      `;
      box.appendChild(empty);
      box.classList.remove("hidden");
      return;
    }

    const head = document.createElement("div");
    head.className = "search-dropdown-head";
    head.innerHTML = `<span>Recent searches</span><button type="button" class="search-clear-recent">Clear</button>`;
    head.querySelector(".search-clear-recent").addEventListener("click", (e) => {
      e.stopPropagation();
      clearRecent();
      renderRecentDropdown();
    });
    box.appendChild(head);
  } else {
    const head = document.createElement("div");
    head.className = "search-dropdown-head";
    head.innerHTML = `<span>${items.length ? "Top matches" : "Search results"}</span><span>${escapeHtml(query)}</span>`;
    box.appendChild(head);
  }

  items.forEach((entry, index) => {
    box.appendChild(createSearchRow(entry, index));
  });

  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "search-empty";
    empty.innerHTML = `No films matched <strong style="color:var(--text)">${escapeHtml(query)}</strong>.<br />Press Enter to browse the full archive search.`;
    box.appendChild(empty);
  }

  if (!emptyQuery) {
    const hint = document.createElement("div");
    hint.className = "search-hint";
    hint.innerHTML = `<kbd>↑</kbd> <kbd>↓</kbd> navigate · <kbd>Enter</kbd> for all results · <kbd>Esc</kbd> close`;
    box.appendChild(hint);
  }

  box.classList.remove("hidden");
}

function createSearchThumb(movie) {
  const thumb = document.createElement("div");
  thumb.className = "search-thumb";
  const url = posterUrl(movie.poster_path);
  if (url) {
    const img = document.createElement("img");
    img.alt = "";
    img.loading = "lazy";
    img.onerror = () => {
      thumb.innerHTML = `<span>${escapeHtml(movie.year || "—")}</span>`;
    };
    img.src = url;
    thumb.appendChild(img);
  } else {
    thumb.innerHTML = `<span>${escapeHtml(movie.year || "—")}</span>`;
  }
  return thumb;
}

function createSearchRow(entry, index) {
  const row = document.createElement("div");
  row.className = "search-row";
  row.dataset.index = String(index);
  row.id = `search-opt-${index}`;
  row.setAttribute("role", "option");

  if (entry.type === "query") {
    const icon = document.createElement("div");
    icon.className = "search-recent-icon";
    icon.textContent = "↺";

    const main = document.createElement("button");
    main.type = "button";
    main.className = "search-row-main";
    const body = document.createElement("div");
    body.className = "search-body";
    body.innerHTML = `
      <div class="search-title-line"><span class="search-title">Search “${escapeHtml(entry.query)}”</span></div>
      <div class="search-sub">See every matching film in the archive</div>
    `;
    main.appendChild(icon);
    main.appendChild(body);
    main.addEventListener("click", () => performSearch(entry.query));
    row.appendChild(main);
    return row;
  }

  const movie = entry.movie;
  const main = document.createElement("button");
  main.type = "button";
  main.className = "search-row-main";
  main.appendChild(createSearchThumb(movie));

  const body = document.createElement("div");
  body.className = "search-body";
  const genres = cleanGenres(movie.genre).slice(0, 3);
  const director = primaryName(movie.director);
  body.innerHTML = `
    <div class="search-title-line">
      <span class="search-title">${escapeHtml(movie.title)}</span>
      ${movie.year ? `<span class="search-year">${escapeHtml(movie.year)}</span>` : ""}
      ${movie.imdb_rating ? `<span class="search-rating">★ ${Number(movie.imdb_rating).toFixed(1)}</span>` : ""}
    </div>
    ${director ? `<div class="search-sub">${escapeHtml(director)}</div>` : ""}
    ${
      genres.length
        ? `<div class="search-genres">${genres.map((g) => `<span>${escapeHtml(g)}</span>`).join("")}</div>`
        : ""
    }
  `;
  main.appendChild(body);
  main.addEventListener("click", () => {
    pushRecent(movie);
    closeSearch();
    navigate(`/movie/${movie.id}`);
  });
  row.appendChild(main);

  const orbit = document.createElement("button");
  orbit.type = "button";
  orbit.className = "search-orbit";
  orbit.title = "Open this film in the Galaxy";
  orbit.setAttribute("aria-label", `Open ${movie.title} in the Galaxy`);
  orbit.innerHTML = ORBIT_ICON;
  orbit.addEventListener("click", (e) => {
    e.stopPropagation();
    pushRecent(movie);
    closeSearch();
    navigate(`/recommend/${movie.id}`);
  });
  row.appendChild(orbit);

  return row;
}

function handleSearchKeydown(e) {
  const box = els.searchDropdown;
  if (box.classList.contains("hidden")) {
    if (e.key === "ArrowDown" && els.searchInput.value.trim()) {
      e.preventDefault();
      fetchSearchSuggest(els.searchInput.value.trim());
    } else if (e.key === "Enter") {
      const query = els.searchInput.value.trim();
      if (query) {
        e.preventDefault();
        performSearch(query);
      }
    }
    return;
  }

  const items = state.search.items;
  if (e.key === "ArrowDown") {
    e.preventDefault();
    if (!items.length) return;
    setSearchActive((state.search.activeIndex + 1) % items.length);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    if (!items.length) return;
    setSearchActive((state.search.activeIndex - 1 + items.length) % items.length);
  } else if (e.key === "Enter") {
    if (state.search.activeIndex >= 0 && items[state.search.activeIndex]) {
      e.preventDefault();
      activateSearchItem(items[state.search.activeIndex]);
    } else {
      const query = els.searchInput.value.trim();
      if (query) {
        e.preventDefault();
        performSearch(query);
      }
    }
  } else if (e.key === "Escape") {
    e.preventDefault();
    closeSearch();
    els.searchInput.blur();
  }
}

function setSearchActive(index) {
  state.search.activeIndex = index;
  const rows = Array.from(els.searchDropdown.querySelectorAll(".search-row"));
  rows.forEach((row, i) => row.classList.toggle("is-active", i === index));
  const active = rows[index];
  if (active) {
    els.searchInput.setAttribute("aria-activedescendant", active.id);
    active.scrollIntoView({ block: "nearest" });
  }
}

function activateSearchItem(entry) {
  if (!entry) return;
  if (entry.type === "query") {
    performSearch(entry.query);
    return;
  }
  const movie = entry.movie;
  pushRecent(movie);
  closeSearch();
  navigate(`/movie/${movie.id}`);
}

function closeSearch() {
  if (!els.searchDropdown) return;
  els.searchDropdown.classList.add("hidden");
  els.searchDropdown.innerHTML = "";
  els.searchInput.setAttribute("aria-expanded", "false");
  els.searchInput.removeAttribute("aria-activedescendant");
  state.search.items = [];
  state.search.activeIndex = -1;
}

/* -------------------------------------------------------------------- hero */

function renderHeroSkeleton() {
  els.heroSpotlight.innerHTML = `
    <div class="hero-scrim"></div>
    <div class="hero-inner">
      <div class="hero-poster-col"><div class="hero-poster skeleton-poster" style="border:none"></div></div>
      <div class="hero-content">
        <div class="skeleton-line" style="width:140px;margin-bottom:18px"></div>
        <div class="skeleton-line" style="width:72%;height:48px;margin-bottom:12px"></div>
        <div class="skeleton-line" style="width:52%;height:48px;margin-bottom:22px"></div>
        <div class="skeleton-line" style="width:90%;margin-bottom:8px"></div>
        <div class="skeleton-line" style="width:84%;margin-bottom:8px"></div>
        <div class="skeleton-line short"></div>
      </div>
    </div>
  `;
}

function ensureHero(force = false) {
  if (state.hero.loading) return;
  if (state.hero.data && !force) {
    renderHero(state.hero.data);
    return;
  }
  const seq = ++state.hero.seq;
  state.hero.loading = true;
  renderHeroSkeleton();

  const exclude = state.hero.data && state.hero.data.id ? `?exclude=${state.hero.data.id}` : "";
  fetch(`/api/movies/spotlight${exclude}`)
    .then((res) => {
      if (!res.ok) throw new Error("spotlight unavailable");
      return res.json();
    })
    .then((movie) => {
      if (seq !== state.hero.seq) return;
      state.hero.data = movie;
      renderHero(movie);
    })
    .catch(() => {
      if (seq !== state.hero.seq) return;
      els.heroSpotlight.innerHTML = `
        <div class="hero-scrim"></div>
        <div class="hero-inner">
          <div class="hero-content">
            <p class="hero-eyebrow">Editorial spotlight</p>
            <h1 class="hero-title">The archive is quiet tonight.</h1>
            <p class="hero-overview">The spotlight could not be loaded. Browse the acclaimed grid below, or try the Galaxy.</p>
          </div>
        </div>
      `;
    })
    .finally(() => {
      if (seq === state.hero.seq) state.hero.loading = false;
    });
}

function renderHero(movie) {
  const bg = backdropUrl(movie.poster_path);
  const genres = cleanGenres(movie.genre).slice(0, 3);
  const runtime = formatRuntime(movie.duration);
  const factBits = [
    movie.year ? `<span class="hero-fact">${escapeHtml(movie.year)}</span>` : "",
    runtime ? `<span class="hero-fact">${escapeHtml(runtime)}</span>` : "",
    movie.imdb_rating
      ? `<span class="hero-rating">★ ${Number(movie.imdb_rating).toFixed(1)}</span>`
      : "",
    genres.length ? `<span class="hero-fact">${escapeHtml(genres.join(" · "))}</span>` : "",
  ]
    .filter(Boolean)
    .join("");

  els.heroSpotlight.innerHTML = `
    ${bg ? `<div class="hero-bg" style="background-image:url('${bg}')"></div>` : ""}
    <div class="hero-scrim"></div>
    <button type="button" class="hero-refresh" id="hero-refresh" title="Cycle the spotlight film">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
        <polyline points="23 4 23 10 17 10"></polyline>
        <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
      </svg>
      <span>Refresh spotlight</span>
    </button>
    <div class="hero-inner">
      <div class="hero-poster-col">
        <div class="hero-poster" id="hero-poster"></div>
      </div>
      <div class="hero-content">
        <p class="hero-eyebrow">Editorial spotlight · acclaimed</p>
        <h1 class="hero-title">${escapeHtml(movie.title)}</h1>
        ${movie.tagline ? `<p class="hero-tagline">“${escapeHtml(movie.tagline)}”</p>` : ""}
        <div class="hero-facts">${factBits}</div>
        ${movie.overview ? `<p class="hero-overview">${escapeHtml(movie.overview)}</p>` : ""}
        <div class="hero-actions">
          <button type="button" class="btn btn-primary" id="hero-view-btn">
            View Film
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <line x1="5" y1="12" x2="19" y2="12"></line>
              <polyline points="12 5 19 12 12 19"></polyline>
            </svg>
          </button>
          <button type="button" class="btn btn-ghost" id="hero-galaxy-btn">
            ${ORBIT_ICON}
            Explore in Galaxy
          </button>
        </div>
      </div>
    </div>
  `;

  const poster = document.getElementById("hero-poster");
  poster.appendChild(
    makePosterImage(movie, { className: "hero-poster-img", lazy: false })
  );

  document.getElementById("hero-view-btn").addEventListener("click", () => navigate(`/movie/${movie.id}`));
  document.getElementById("hero-galaxy-btn").addEventListener("click", () => navigate(`/recommend/${movie.id}`));
  const refresh = document.getElementById("hero-refresh");
  refresh.addEventListener("click", () => {
    refresh.classList.add("is-loading");
    ensureHero(true);
    window.setTimeout(() => refresh.classList.remove("is-loading"), 1100);
  });
}

/* ------------------------------------------------------------ browse engine */

function defaultBrowseState() {
  return {
    mode: "acclaimed",
    q: "",
    genre: "",
    genreLabel: "",
    person: "",
    yearMin: "",
    yearMax: "",
    ratingMin: "",
    minVotes: "",
    maxVotes: "",
    language: "",
    sort: "popularity",
    preset: "",
    page: 1,
    limit: 24,
    total: 0,
    totalPages: 1,
  };
}

function resetBrowseFilters({ keepMode = false } = {}) {
  const mode = keepMode ? state.browse.mode : "acclaimed";
  Object.assign(state.browse, defaultBrowseState(), { mode });
  closeFiltersDrawer();
}

function hasContextFilters() {
  return Boolean(
    state.browse.q ||
      state.browse.person ||
      state.browse.yearMin ||
      state.browse.yearMax ||
      state.browse.ratingMin ||
      state.browse.minVotes ||
      state.browse.maxVotes ||
      state.browse.language ||
      state.browse.sort !== "popularity"
  );
}

function hasActiveFilters() {
  return hasContextFilters() || Boolean(state.browse.genre);
}

function activeFilterCount() {
  let count = 0;
  if (state.browse.q) count += 1;
  if (state.browse.person) count += 1;
  if (state.browse.yearMin || state.browse.yearMax) count += 1;
  if (state.browse.ratingMin) count += 1;
  if (state.browse.minVotes || state.browse.maxVotes) count += 1;
  if (state.browse.language) count += 1;
  if (state.browse.sort !== "popularity") count += 1;
  return count;
}

function syncBrowseControls() {
  els.filterYearMin.value = state.browse.yearMin;
  els.filterYearMax.value = state.browse.yearMax;
  els.filterRating.value = state.browse.ratingMin;
  els.filterVotes.value = state.browse.minVotes;
  els.filterLanguage.value = state.browse.language;
  els.filterSort.value = state.browse.sort;
  els.resetFiltersBtn.classList.toggle("hidden", !hasContextFilters());

  const count = activeFilterCount();
  els.filterBadge.textContent = String(count);
  els.filterBadge.classList.toggle("hidden", count === 0);

  document.querySelectorAll(".genre-pill[data-genre]").forEach((pill) => {
    pill.classList.toggle("is-active", pill.dataset.genre === state.browse.genre);
  });
}

function renderModeToggle() {
  const effective = state.browse.mode === "browse" ? "acclaimed" : state.browse.mode;
  els.modeToggle.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.classList.toggle("is-active", pill.dataset.mode === effective);
  });
}

function closeFiltersDrawer() {
  els.filterDrawer.classList.remove("is-open");
  els.filtersToggle.setAttribute("aria-expanded", "false");
}

function toggleFiltersDrawer() {
  const open = !els.filterDrawer.classList.contains("is-open");
  els.filterDrawer.classList.toggle("is-open", open);
  els.filtersToggle.setAttribute("aria-expanded", open ? "true" : "false");
}

function renderActiveChips() {
  els.activeChips.innerHTML = "";
  const chips = [];
  if (state.browse.q) chips.push({ key: "q", label: `Search: “${state.browse.q}”` });
  if (state.browse.person) chips.push({ key: "person", label: `Credit: ${state.browse.person}` });
  if (state.browse.genre && state.route.name === "discover") {
    chips.push({ key: "genre", label: `Genre: ${state.browse.genreLabel || state.browse.genre}` });
  }
  if (state.browse.yearMin || state.browse.yearMax) {
    chips.push({
      key: "year",
      label: `Years: ${state.browse.yearMin || "…"}–${state.browse.yearMax || "…"}`,
    });
  }
  if (state.browse.ratingMin) chips.push({ key: "ratingMin", label: `IMDb ${state.browse.ratingMin}+` });
  if (state.browse.minVotes || state.browse.maxVotes) {
    const lo = state.browse.minVotes ? `${Number(state.browse.minVotes).toLocaleString()}+` : "Any";
    chips.push({ key: "votes", label: `Votes: ${lo}` });
  }
  if (state.browse.language) chips.push({ key: "language", label: `Language: ${state.browse.language.toUpperCase()}` });
  if (state.browse.sort !== "popularity") {
    const labels = { rating: "IMDb rating", votes: "Most voted", year: "Release year", hidden: "Hidden gems", random: "Random" };
    chips.push({ key: "sort", label: `Sort: ${labels[state.browse.sort] || state.browse.sort}` });
  }

  for (const chip of chips) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "filter-chip";
    btn.innerHTML = `${escapeHtml(chip.label)} <span>&times;</span>`;
    btn.addEventListener("click", () => {
      if (chip.key === "year") {
        state.browse.yearMin = "";
        state.browse.yearMax = "";
      } else if (chip.key === "votes") {
        state.browse.minVotes = "";
        state.browse.maxVotes = "";
      } else if (chip.key === "sort") {
        state.browse.sort = "popularity";
      } else {
        state.browse[chip.key] = "";
        if (chip.key === "genre") state.browse.genreLabel = "";
      }
      state.browse.preset = "";
      state.browse.page = 1;
      if (state.route.name === "discover") {
        state.browse.mode = hasContextFilters() ? "browse" : "acclaimed";
      }
      syncBrowseControls();
      renderModeToggle();
      loadBrowse();
    });
    els.activeChips.appendChild(btn);
  }
}

function renderSkeletons(count = 24) {
  els.movieGrid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let i = 0; i < count; i += 1) {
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

function updateHeroVisibility() {
  if (state.route.name !== "discover") {
    els.heroWrap.classList.add("hidden");
    return;
  }
  const hide = hasContextFilters() || state.browse.mode === "archive";
  els.heroWrap.classList.toggle("hidden", hide);
}

async function loadBrowse() {
  const seq = ++state.browse.requestSeq;
  updateHeroVisibility();
  syncBrowseControls();
  renderModeToggle();
  renderActiveChips();

  if (state.route.name === "genre") {
    state.browse.mode = "browse";
    await fetchBrowseMovies(seq);
    return;
  }

  if (state.browse.mode === "acclaimed" && !hasContextFilters()) {
    await fetchRandomMovies(seq, true);
    return;
  }
  if (state.browse.mode === "archive" && !hasContextFilters()) {
    await fetchRandomMovies(seq, false);
    return;
  }

  state.browse.mode = "browse";
  await fetchBrowseMovies(seq);
}

async function fetchRandomMovies(seq, acclaimed) {
  renderSkeletons(state.browse.limit);
  els.pagination.classList.add("hidden");
  els.resultsSummary.innerHTML = acclaimed
    ? `<strong>Acclaimed picks</strong> · curated from the archive's highest-rated films`
    : `<strong>Deep archive shuffle</strong> · a true random sample from 364,000 films`;

  try {
    const query = acclaimed ? `&acclaimed=true&require_poster=true` : "";
    const res = await fetch(`/api/movies/random?limit=${state.browse.limit}${query}`);
    if (!res.ok) throw new Error("random failed");
    const data = await res.json();
    if (seq !== state.browse.requestSeq) return;
    renderMoviesGrid(data.items || []);
  } catch (err) {
    if (seq !== state.browse.requestSeq) return;
    renderBrowseError();
  }
}

async function fetchBrowseMovies(seq) {
  renderSkeletons(state.browse.limit);
  const params = new URLSearchParams();
  if (state.browse.q) params.set("q", state.browse.q);
  if (state.browse.genre) params.set("genre", state.browse.genre);
  if (state.browse.person) params.set("person", state.browse.person);
  if (state.browse.yearMin) params.set("year_min", state.browse.yearMin);
  if (state.browse.yearMax) params.set("year_max", state.browse.yearMax);
  if (state.browse.ratingMin) params.set("rating_min", state.browse.ratingMin);
  if (state.browse.minVotes) params.set("min_votes", state.browse.minVotes);
  if (state.browse.maxVotes) params.set("max_votes", state.browse.maxVotes);
  if (state.browse.language) params.set("language", state.browse.language);
  params.set("sort", state.browse.sort);
  params.set("page", String(state.browse.page));
  params.set("limit", String(state.browse.limit));

  try {
    const res = await fetch(`/api/movies?${params.toString()}`);
    if (!res.ok) throw new Error("browse failed");
    const data = await res.json();
    if (seq !== state.browse.requestSeq) return;

    state.browse.total = data.total || 0;
    state.browse.totalPages = data.total_pages || 1;

    const scope =
      state.route.name === "genre"
        ? ` in <span class="accent">${escapeHtml(state.browse.genreLabel || state.browse.genre)}</span>`
        : "";
    els.resultsSummary.innerHTML = `Showing <strong>${Number(state.browse.total).toLocaleString()}</strong> film${state.browse.total === 1 ? "" : "s"}${scope}`;
    renderMoviesGrid(data.items || []);

    if (state.browse.total > state.browse.limit) {
      els.pagination.classList.remove("hidden");
      els.pageIndicator.textContent = `Page ${state.browse.page} of ${Number(state.browse.totalPages).toLocaleString()}`;
      els.prevPageBtn.disabled = state.browse.page <= 1;
      els.nextPageBtn.disabled = state.browse.page >= state.browse.totalPages;
    } else {
      els.pagination.classList.add("hidden");
    }
  } catch (err) {
    if (seq !== state.browse.requestSeq) return;
    renderBrowseError();
  }
}

function renderBrowseError() {
  els.movieGrid.innerHTML = `
    <div class="empty-state">
      <h2>The projector stuttered</h2>
      <p>The archive could not be reached. Please try again.</p>
      <button type="button" class="btn btn-primary" id="browse-retry-btn">Try again</button>
    </div>
  `;
  document.getElementById("browse-retry-btn").addEventListener("click", loadBrowse);
}

function renderMoviesGrid(items, { grid = els.movieGrid } = {}) {
  grid.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <h2>No films match these filters</h2>
      <p>Try widening the year range, lowering the minimum rating, or clearing the search query.</p>
      <button type="button" class="btn btn-primary" id="empty-reset-btn">Reset all filters</button>
    `;
    grid.appendChild(empty);
    document.getElementById("empty-reset-btn").addEventListener("click", () => {
      resetBrowseFilters({ keepMode: false });
      if (state.route.name !== "discover") navigate("/");
      else {
        syncBrowseControls();
        renderModeToggle();
        loadBrowse();
      }
    });
    return;
  }

  const frag = document.createDocumentFragment();
  items.forEach((movie, index) => {
    frag.appendChild(createMovieCard(movie, { delay: Math.min(index, 18) * 15 }));
  });
  grid.appendChild(frag);
}

function createMovieCard(movie, { matchPct = null, delay = 0 } = {}) {
  const card = document.createElement("article");
  card.className = "movie-card";
  card.tabIndex = 0;
  card.setAttribute("role", "button");
  card.setAttribute("aria-label", `${movie.title}${movie.year ? ` (${movie.year})` : ""}`);
  card.style.setProperty("--card-delay", `${delay}ms`);

  const frame = document.createElement("div");
  frame.className = "poster-frame";
  frame.appendChild(makePosterImage(movie));

  if (movie.imdb_rating) {
    const badge = document.createElement("span");
    badge.className = "rating-badge";
    badge.textContent = `★ ${Number(movie.imdb_rating).toFixed(1)}`;
    frame.appendChild(badge);
  }

  const pct = matchPct != null ? matchPct : matchPercent(movie.score);
  if (pct != null) {
    const match = document.createElement("span");
    match.className = "match-badge";
    match.textContent = `${pct}% match`;
    frame.appendChild(match);
  }

  const actions = document.createElement("div");
  actions.className = "movie-card-actions";
  const orbit = document.createElement("button");
  orbit.type = "button";
  orbit.className = "card-orbit-btn";
  orbit.title = "Open in Galaxy";
  orbit.setAttribute("aria-label", `Open ${movie.title} in the Galaxy`);
  orbit.innerHTML = ORBIT_ICON;
  orbit.addEventListener("click", (e) => {
    e.stopPropagation();
    navigate(`/recommend/${movie.id}`);
  });
  actions.appendChild(orbit);
  frame.appendChild(actions);

  const meta = document.createElement("div");
  meta.className = "card-meta";
  const genres = cleanGenres(movie.genre);
  const subParts = [movie.year, genres[0]].filter(Boolean).join(" · ");
  meta.innerHTML = `
    <div class="card-title" title="${escapeHtml(movie.title)}">${escapeHtml(movie.title)}</div>
    <div class="card-sub">${escapeHtml(subParts || "—")}</div>
  `;

  card.appendChild(frame);
  card.appendChild(meta);

  const openDetail = () => navigate(`/movie/${movie.id}`);
  card.addEventListener("click", openDetail);
  card.addEventListener("keydown", (e) => {
    if (e.target !== card) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openDetail();
    }
  });

  return card;
}

function bindBrowseControls() {
  els.modeToggle.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      if (pill.dataset.mode === "moods") {
        navigate("/moods");
        return;
      }
      state.browse.mode = pill.dataset.mode;
      state.browse.page = 1;
      state.browse.preset = "";
      state.browse.q = "";
      state.browse.person = "";
      state.browse.yearMin = "";
      state.browse.yearMax = "";
      state.browse.ratingMin = "";
      state.browse.minVotes = "";
      state.browse.maxVotes = "";
      state.browse.language = "";
      state.browse.sort = "popularity";
      if (state.route.name === "moods") {
        navigate("/");
        return;
      }
      syncBrowseControls();
      renderModeToggle();
      loadBrowse();
    });
  });

  els.filtersToggle.addEventListener("click", toggleFiltersDrawer);

  const onFilterChange = () => {
    state.browse.yearMin = els.filterYearMin.value.trim();
    state.browse.yearMax = els.filterYearMax.value.trim();
    state.browse.ratingMin = els.filterRating.value;
    state.browse.minVotes = els.filterVotes.value;
    state.browse.language = els.filterLanguage.value;
    state.browse.sort = els.filterSort.value;
    state.browse.maxVotes = "";
    state.browse.preset = "";
    state.browse.page = 1;
    if (state.route.name === "discover") {
      state.browse.mode = hasContextFilters() ? "browse" : "acclaimed";
    }
    syncBrowseControls();
    renderModeToggle();
    loadBrowse();
  };

  [
    els.filterYearMin,
    els.filterYearMax,
    els.filterRating,
    els.filterVotes,
    els.filterLanguage,
    els.filterSort,
  ].forEach((el) => el.addEventListener("change", onFilterChange));

  els.resetFiltersBtn.addEventListener("click", () => {
    const genre = state.route.name === "genre" ? state.browse.genre : "";
    const genreLabel = state.route.name === "genre" ? state.browse.genreLabel : "";
    resetBrowseFilters({ keepMode: false });
    state.browse.genre = genre;
    state.browse.genreLabel = genreLabel;
    state.browse.mode = state.route.name === "genre" ? "browse" : "acclaimed";
    syncBrowseControls();
    renderModeToggle();
    loadBrowse();
  });

  els.prevPageBtn.addEventListener("click", () => {
    if (state.browse.page > 1) {
      state.browse.page -= 1;
      loadBrowse();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });

  els.nextPageBtn.addEventListener("click", () => {
    if (state.browse.page < state.browse.totalPages) {
      state.browse.page += 1;
      loadBrowse();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });
}

/* --------------------------------------------------------------- genre hub */

async function ensureGenreShowcase() {
  if (state.genres.loaded) return state.genres.items;
  if (state.genres.loadPromise) return state.genres.loadPromise;

  state.genres.loading = true;
  state.genres.loadPromise = fetch("/api/genres/showcase")
    .then((res) => (res.ok ? res.json() : { genres: [] }))
    .then((data) => {
      state.genres.items = data.genres || [];
      state.genres.loaded = true;
      return state.genres.items;
    })
    .catch(() => {
      state.genres.items = [];
      return [];
    })
    .finally(() => {
      state.genres.loading = false;
      state.genres.loadPromise = null;
    });

  return state.genres.loadPromise;
}

function renderGenreHubSkeleton() {
  els.genreHubGrid.innerHTML = "";
  for (let i = 0; i < 12; i += 1) {
    const card = document.createElement("div");
    card.className = "genre-card";
    card.style.setProperty("--card-delay", `${i * 20}ms`);
    card.innerHTML = `<div class="genre-collage skeleton-poster" style="border-radius:0"></div>`;
    els.genreHubGrid.appendChild(card);
  }
}

async function renderGenreHub() {
  renderGenreHubSkeleton();
  const items = await ensureGenreShowcase();
  els.genreHubGrid.innerHTML = "";

  if (!items.length) {
    els.genreHubGrid.innerHTML = `<div class="empty-state"><h2>The atlas is empty</h2><p>Genre data could not be loaded.</p></div>`;
    return;
  }

  items.forEach((genre, index) => {
    const card = document.createElement("article");
    const mod = index % 7;
    card.className = `genre-card${mod === 0 ? " is-large" : mod === 1 ? " is-wide" : ""}`;
    card.tabIndex = 0;
    card.setAttribute("role", "link");
    card.setAttribute("aria-label", `${genre.name}, ${genre.count.toLocaleString()} films`);
    card.style.setProperty("--card-delay", `${Math.min(index, 18) * 28}ms`);

    const fallback = document.createElement("div");
    fallback.className = "genre-card-fallback";
    fallback.innerHTML = `<span>${escapeHtml(genre.name.charAt(0))}</span>`;
    card.appendChild(fallback);

    const posters = (genre.posters || []).slice(0, 3);
    if (posters.length) {
      card.classList.add("has-art");
      const collage = document.createElement("div");
      collage.className = "genre-collage";
      posters.forEach((path, i) => {
        const img = document.createElement("img");
        img.alt = "";
        img.loading = "lazy";
        img.style.transform = i === 0 ? "rotate(-9deg)" : i === 1 ? "rotate(2deg)" : "rotate(11deg)";
        const timer = window.setTimeout(() => {
          if (!img.complete || img.naturalWidth === 0) img.remove();
        }, 2600);
        img.onload = () => window.clearTimeout(timer);
        img.onerror = () => {
          window.clearTimeout(timer);
          img.remove();
        };
        img.src = posterUrl(path);
        collage.appendChild(img);
      });
      card.appendChild(collage);
    }

    const scrim = document.createElement("div");
    scrim.className = "genre-scrim";
    card.appendChild(scrim);

    const body = document.createElement("div");
    body.className = "genre-card-body";
    body.innerHTML = `
      <div>
        <p class="genre-card-kicker">Genre room</p>
        <h2 class="genre-card-title">${escapeHtml(genre.name)}</h2>
        <div class="genre-card-count">${Number(genre.count).toLocaleString()} films</div>
      </div>
      <span class="genre-card-arrow" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <line x1="5" y1="12" x2="19" y2="12"></line>
          <polyline points="12 5 19 12 12 19"></polyline>
        </svg>
      </span>
    `;
    card.appendChild(body);

    const open = () => navigate(`/genres/${encodeURIComponent(genre.name)}`);
    card.addEventListener("click", open);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    });
    els.genreHubGrid.appendChild(card);
  });
}

function renderGenreBanner(name) {
  const genre = state.genres.items.find((g) => g.name.toLowerCase() === name.toLowerCase());
  const count = genre ? genre.count : 0;
  const posters = genre ? (genre.posters || []).slice(0, 3) : [];
  const bg = posters.length ? backdropUrl(posters[0]) : null;
  const blurb = GENRE_BLURBS[genre ? genre.name : name] || "A room in the CineVault archive.";

  els.genreBanner.innerHTML = `
    ${bg ? `<div class="genre-banner-bg" style="background-image:url('${bg}')"></div>` : ""}
    <div class="genre-banner-scrim"></div>
    <div class="genre-banner-inner">
      <div class="genre-banner-copy">
        <a href="/genres" class="genre-back" id="genre-back-link">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
            <line x1="19" y1="12" x2="5" y2="12"></line>
            <polyline points="12 19 5 12 12 5"></polyline>
          </svg>
          All genres
        </a>
        <p class="genre-banner-eyebrow">Genre room</p>
        <h1 class="genre-banner-title">${escapeHtml(genre ? genre.name : name)}</h1>
        <div class="genre-banner-meta">
          <span>${Number(count).toLocaleString()} films</span>
          <span class="dot"></span>
          <span>${escapeHtml(blurb)}</span>
        </div>
      </div>
      <div class="genre-banner-posters">
        ${posters.map((p) => `<img src="${posterUrl(p)}" alt="" loading="lazy" />`).join("")}
      </div>
    </div>
  `;

  document.getElementById("genre-back-link").addEventListener("click", (e) => {
    e.preventDefault();
    navigate("/genres");
  });
}

const PRESETS = [
  { id: "popular", label: "Most Popular" },
  { id: "top", label: "Top Rated 8.0+" },
  { id: "modern", label: "Modern 2015+" },
  { id: "classics", label: "Classics Pre-1990" },
  { id: "hidden", label: "Hidden Gems" },
];

function renderPresets() {
  els.genrePresets.innerHTML = "";
  for (const preset of PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-pill" + (state.browse.preset === preset.id ? " is-active" : "");
    btn.textContent = preset.label;
    btn.addEventListener("click", () => applyGenrePreset(preset.id));
    els.genrePresets.appendChild(btn);
  }
}

function applyGenrePreset(id) {
  state.browse.preset = id;
  state.browse.page = 1;
  state.browse.q = "";
  state.browse.person = "";
  state.browse.language = "";
  if (id === "popular") {
    state.browse.sort = "popularity";
    state.browse.ratingMin = "";
    state.browse.minVotes = "";
    state.browse.maxVotes = "";
    state.browse.yearMin = "";
    state.browse.yearMax = "";
  } else if (id === "top") {
    state.browse.sort = "rating";
    state.browse.ratingMin = "8";
    state.browse.minVotes = "";
    state.browse.maxVotes = "";
    state.browse.yearMin = "";
    state.browse.yearMax = "";
  } else if (id === "modern") {
    state.browse.sort = "popularity";
    state.browse.yearMin = "2015";
    state.browse.yearMax = "";
    state.browse.ratingMin = "";
    state.browse.minVotes = "";
    state.browse.maxVotes = "";
  } else if (id === "classics") {
    state.browse.sort = "rating";
    state.browse.yearMin = "";
    state.browse.yearMax = "1989";
    state.browse.ratingMin = "";
    state.browse.minVotes = "";
    state.browse.maxVotes = "";
  } else if (id === "hidden") {
    state.browse.sort = "hidden";
    state.browse.ratingMin = "7";
    state.browse.minVotes = "50";
    state.browse.maxVotes = "25000";
    state.browse.yearMin = "";
    state.browse.yearMax = "";
  }
  syncBrowseControls();
  renderPresets();
  loadBrowse();
}

/* -------------------------------------------------------------- detail view */

function formatPlotParagraphs(plotText) {
  if (!plotText) return "";
  return String(plotText)
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => `<p>${escapeHtml(p)}</p>`)
    .join("");
}

function renderCreditRow(label, rawNames, onPick) {
  const names = splitNames(rawNames);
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
    btn.addEventListener("click", () => onPick(name));
    chips.appendChild(btn);
  }
  row.appendChild(lbl);
  row.appendChild(chips);
  return row;
}

async function openMovieDetail(movieId) {
  els.detailView.innerHTML = `<div class="detail-inner"><p style="color:var(--muted)">Loading film details…</p></div>`;
  window.scrollTo({ top: 0 });

  try {
    const res = await fetch(`/api/movies/${movieId}`);
    if (!res.ok) throw new Error("not found");
    const movie = await res.json();
    renderMovieDetail(movie);
    pushRecent({
      id: movie.id,
      title: movie.title,
      year: movie.year,
      poster_path: movie.poster_path,
      imdb_rating: movie.imdb_rating,
    });
    document.title = `${movie.title} — CineVault`;
  } catch (err) {
    els.detailView.innerHTML = `
      <div class="detail-inner">
        <button type="button" class="detail-back" id="detail-back-btn">← Back to Discover</button>
        <div class="empty-state">
          <h2>Film not found</h2>
          <p>This record could not be loaded from the local archive.</p>
        </div>
      </div>
    `;
    document.getElementById("detail-back-btn").addEventListener("click", () => navigate("/"));
  }
}

function renderMovieDetail(movie) {
  const bg = backdropUrl(movie.poster_path);
  const runtime = formatRuntime(movie.duration);
  const genres = cleanGenres(movie.genre);
  const facts = [
    movie.year ? `<span>${escapeHtml(movie.year)}</span>` : "",
    runtime ? `<span>${escapeHtml(runtime)}</span>` : "",
    movie.country ? `<span>${escapeHtml(movie.country)}</span>` : "",
    movie.language ? `<span>${escapeHtml(movie.language.toUpperCase())}</span>` : "",
    movie.imdb_rating
      ? `<span class="fact-rating">★ ${Number(movie.imdb_rating).toFixed(1)}${
          movie.imdb_voting ? ` · ${formatVotes(movie.imdb_voting)} votes` : ""
        }</span>`
      : "",
  ]
    .filter(Boolean)
    .join("");

  els.detailView.innerHTML = `
    <div class="detail-backdrop">
      ${bg ? `<img class="detail-backdrop-img" src="${bg}" alt="" aria-hidden="true" />` : ""}
      <div class="detail-backdrop-scrim">
        <div class="detail-inner">
          <button type="button" class="detail-back" id="detail-back-btn">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
              <line x1="19" y1="12" x2="5" y2="12"></line>
              <polyline points="12 19 5 12 12 5"></polyline>
            </svg>
            Back to Discover
          </button>

          <div class="detail-layout">
            <div class="detail-poster-wrap" id="detail-poster-wrap"></div>
            <div class="detail-main">
              <h1 class="detail-title">${escapeHtml(movie.title)}</h1>
              ${movie.tagline ? `<p class="detail-tagline">“${escapeHtml(movie.tagline)}”</p>` : ""}
              <div class="detail-facts">${facts}</div>
              <div class="detail-genres" id="detail-genres"></div>
              <div class="detail-actions">
                <button type="button" class="btn btn-primary" id="detail-galaxy-btn">
                  ${ORBIT_ICON}
                  Explore in Galaxy
                </button>
                <button type="button" class="btn btn-ghost" id="detail-similar-btn">See Similar Films</button>
              </div>

              ${
                movie.overview
                  ? `<section class="detail-section">
                      <h2>Overview</h2>
                      <p class="detail-overview">${escapeHtml(movie.overview)}</p>
                    </section>`
                  : ""
              }

              <div class="credits-grid" id="detail-credits"></div>

              ${
                movie.plot
                  ? `<section class="detail-section detail-plot">
                      <h2>Wikipedia Plot</h2>
                      ${formatPlotParagraphs(movie.plot)}
                    </section>`
                  : ""
              }
            </div>
          </div>

          <section class="similar-section hidden" id="similar-section">
            <div class="similar-head">
              <h2>Similar Films</h2>
              <button type="button" class="btn btn-ghost" id="similar-galaxy-btn">
                ${ORBIT_ICON}
                Open in Galaxy
              </button>
            </div>
            <div class="movie-grid" id="similar-grid"></div>
          </section>
        </div>
      </div>
    </div>
  `;

  document.getElementById("detail-back-btn").addEventListener("click", () => {
    if (history.length > 1) history.back();
    else navigate("/");
  });

  const posterWrap = document.getElementById("detail-poster-wrap");
  posterWrap.appendChild(makePosterImage(movie, { lazy: false }));

  const genreBox = document.getElementById("detail-genres");
  genres.forEach((g) => {
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = "genre-pill";
    pill.textContent = g;
    pill.addEventListener("click", () => {
      if (CANONICAL_BY_LOWER.has(g.toLowerCase())) {
        navigate(`/genres/${encodeURIComponent(g)}`);
      } else {
        state.browse.genre = g;
        state.browse.genreLabel = g;
        state.browse.mode = "browse";
        state.browse.page = 1;
        navigate("/");
      }
    });
    genreBox.appendChild(pill);
  });

  const credits = document.getElementById("detail-credits");
  const pickCredit = (name) => {
    state.browse.q = "";
    state.browse.genre = "";
    state.browse.genreLabel = "";
    state.browse.person = name;
    state.browse.page = 1;
    state.browse.mode = "browse";
    navigate("/");
  };
  const dirRow = renderCreditRow("Director", movie.director, pickCredit);
  const writerRow = renderCreditRow("Writer", movie.writer, pickCredit);
  const castRow = renderCreditRow("Cast", movie.cast, pickCredit);
  if (dirRow) credits.appendChild(dirRow);
  if (writerRow) credits.appendChild(writerRow);
  if (castRow) credits.appendChild(castRow);

  document.getElementById("detail-galaxy-btn").addEventListener("click", () => {
    navigate(`/recommend/${movie.id}`);
  });

  const similar = movie.similar || [];
  if (similar.length) {
    const section = document.getElementById("similar-section");
    const grid = document.getElementById("similar-grid");
    section.classList.remove("hidden");
    document.getElementById("detail-similar-btn").addEventListener("click", () => {
      section.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    document.getElementById("similar-galaxy-btn").addEventListener("click", () => {
      navigate(`/recommend/${movie.id}`);
    });
    renderMoviesGrid(similar, { grid });
  }
}

/* ----------------------------------------------------------------- galaxy */

const GALAXY_SEARCH_PLACEHOLDER = "Search 364,000 films by title, director or cast…";
const GALAXY_EXCLUDE_PLACEHOLDER = "Search a film vibe to exclude…";

function galaxyUrlForSeeds(
  seeds,
  mode,
  excludeSeeds = state.graph.excludeSeeds || [],
  negWeight = state.graph.negWeight
) {
  if (!seeds || !seeds.length) return "/recommend";
  const excludes = (excludeSeeds || []).filter(
    (seed) => seed && !seeds.some((pos) => pos.id === seed.id)
  );
  if (seeds.length === 1 && !excludes.length) return `/recommend/${seeds[0].id}`;
  const params = new URLSearchParams();
  params.set("ids", seeds.map((seed) => seed.id).join(","));
  if (excludes.length) params.set("exclude", excludes.map((seed) => seed.id).join(","));
  params.set("mode", mode || "blend");
  if (typeof negWeight === "number" && Math.abs(negWeight - 0.35) > 1e-6) {
    params.set("neg_weight", String(negWeight));
  }
  return `/recommend?${params.toString()}`;
}

function isMultiSeedMode() {
  return (
    state.graph.seeds.length > 1 ||
    (state.graph.excludeSeeds && state.graph.excludeSeeds.length > 0)
  );
}

function buildSeedChip(seed, { removable = false, negative = false } = {}) {
  const chip = document.createElement("div");
  chip.className = "seed-chip" + (negative ? " is-negative" : "");
  chip.dataset.seedId = String(seed.id);
  if (negative) chip.dataset.seedPolarity = "negative";

  const polarity = document.createElement("button");
  polarity.type = "button";
  polarity.className = "seed-polarity";
  polarity.textContent = negative ? "−" : "+";
  polarity.setAttribute("aria-label", negative ? "Switch to positive seed" : "Switch to negative seed");
  polarity.title = negative
    ? "Switch to a positive seed"
    : state.graph.seeds.length <= 1
      ? "Add another positive seed before excluding this one"
      : "Switch to an excluded vibe";
  if (!negative && state.graph.seeds.length <= 1) {
    polarity.disabled = true;
  } else if (negative && state.graph.seeds.length >= 5) {
    polarity.disabled = true;
    polarity.title = "Constellation is full (5 positive films)";
  }
  polarity.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleSeedPolarity(seed, negative);
  });

  const thumb = document.createElement("div");
  thumb.className = "seed-thumb";
  thumb.appendChild(makePosterImage(seed, { className: "", lazy: false, variant: "graph" }));

  const title = document.createElement("span");
  title.className = "seed-title";
  title.textContent = seed.title || `Film #${seed.id}`;
  title.title = title.textContent;

  chip.appendChild(polarity);
  chip.appendChild(thumb);
  chip.appendChild(title);

  if (seed.year) {
    const year = document.createElement("span");
    year.className = "seed-year";
    year.textContent = seed.year;
    chip.appendChild(year);
  }

  const canRemove = negative ? true : removable && state.graph.seeds.length > 1;
  if (canRemove) {
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "seed-remove";
    remove.textContent = "×";
    remove.title = negative ? "Remove excluded vibe" : "Remove from blend";
    remove.setAttribute(
      "aria-label",
      `Remove ${seed.title || "film"} from ${negative ? "excluded vibes" : "constellation"}`
    );
    remove.addEventListener("click", (e) => {
      e.stopPropagation();
      if (negative) removeExcludeSeed(movieIdOf(seed));
      else removeSeedMovie(movieIdOf(seed));
    });
    chip.appendChild(remove);
  }

  return chip;
}

function movieIdOf(seed) {
  return Number(seed && (seed.id ?? seed.movie_id));
}

function renderSeedDock() {
  const dock = els.galaxySeedDock;
  if (!dock) return;
  const seeds = state.graph.seeds || [];
  const excludes = state.graph.excludeSeeds || [];
  const multi = seeds.length >= 2;

  if (els.galaxyModeToggle) {
    els.galaxyModeToggle.classList.toggle("hidden", !multi);
    els.galaxyModeToggle.querySelectorAll(".galaxy-mode-btn").forEach((btn) => {
      const active = btn.dataset.mode === state.graph.mode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  dock.innerHTML = "";
  if (!seeds.length && !excludes.length) {
    dock.classList.add("hidden");
    return;
  }
  dock.classList.remove("hidden");

  seeds.forEach((seed) => {
    dock.appendChild(buildSeedChip(seed, { removable: seeds.length > 1 }));
  });

  if (excludes.length) {
    const sep = document.createElement("span");
    sep.className = "seed-dock-polarity-sep";
    sep.textContent = "AVOID";
    sep.setAttribute("aria-hidden", "true");
    dock.appendChild(sep);
    excludes.forEach((seed) => {
      dock.appendChild(buildSeedChip(seed, { removable: true, negative: true }));
    });
  }

  if (seeds.length < 5) {
    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className =
      "seed-add-btn" + (state.graph.addMode ? " is-armed" : "");
    addBtn.textContent = `+ Add film to blend (${seeds.length}/5)`;
    addBtn.title = "Focus the search to add another film to this constellation";
    addBtn.addEventListener("click", activateGalaxyAddMode);
    dock.appendChild(addBtn);
  }

  if (excludes.length < 3) {
    const exclBtn = document.createElement("button");
    exclBtn.type = "button";
    exclBtn.className =
      "seed-exclude-btn" + (state.graph.excludeMode ? " is-armed" : "");
    exclBtn.textContent =
      excludes.length > 0
        ? `− Exclude vibe (${excludes.length}/3)`
        : "− Exclude vibe";
    exclBtn.title = "Search for a film whose vibe should be pushed away";
    exclBtn.addEventListener("click", activateGalaxyExcludeMode);
    dock.appendChild(exclBtn);
  }
}

function activateGalaxyAddMode() {
  if (state.graph.seeds.length >= 5) return;
  state.graph.addMode = true;
  state.graph.excludeMode = false;
  els.galaxySearchInput.placeholder = "Adding to constellation… pick a film to append";
  els.galaxySearchWrap.classList.add("is-adding");
  els.galaxySearchWrap.classList.remove("is-excluding");
  renderSeedDock();
  els.galaxySearchInput.focus();
  const query = els.galaxySearchInput.value.trim();
  if (query) fetchGalaxySearch(query);
}

function activateGalaxyExcludeMode() {
  if ((state.graph.excludeSeeds || []).length >= 3) return;
  state.graph.addMode = false;
  state.graph.excludeMode = true;
  els.galaxySearchInput.placeholder = GALAXY_EXCLUDE_PLACEHOLDER;
  els.galaxySearchWrap.classList.remove("is-adding");
  els.galaxySearchWrap.classList.add("is-excluding");
  renderSeedDock();
  els.galaxySearchInput.focus();
  const query = els.galaxySearchInput.value.trim();
  if (query) fetchGalaxySearch(query);
}

function resetGalaxyAddMode() {
  state.graph.addMode = false;
  state.graph.excludeMode = false;
  if (els.galaxySearchInput) els.galaxySearchInput.placeholder = GALAXY_SEARCH_PLACEHOLDER;
  if (els.galaxySearchWrap) {
    els.galaxySearchWrap.classList.remove("is-adding");
    els.galaxySearchWrap.classList.remove("is-excluding");
  }
}

function applyGalaxySeeds({ push = true } = {}) {
  const seeds = state.graph.seeds || [];
  const excludes = state.graph.excludeSeeds || [];
  if (!seeds.length) return;
  state.graph.pinnedId = null;
  state.graph.hoverId = null;
  state.graph.activeId = null;

  if (seeds.length === 1 && !excludes.length) {
    const only = seeds[0];
    if (push) history.pushState({}, "", `/recommend/${only.id}`);
    state.route = { name: "galaxy", movieId: only.id, ids: null, exclude: null, mode: null };
    updateNav();
    updateGraphButton();
    renderSeedDock();
    loadGalaxy(only.id);
    return;
  }

  const mode = state.graph.mode || "blend";
  const ids = seeds.map((seed) => seed.id);
  const excludeIds = excludes.map((seed) => seed.id);
  if (push) {
    history.pushState({}, "", galaxyUrlForSeeds(seeds, mode, excludes, state.graph.negWeight));
  }
  state.route = { name: "galaxy", movieId: null, ids, exclude: excludeIds, mode };
  updateNav();
  updateGraphButton();
  renderSeedDock();
  loadGalaxyMulti(ids, mode, excludeIds);
  if (push && window.matchMedia("(max-width: 960px)").matches) {
    els.galaxyView.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function addSeedMovie(movie) {
  if (!movie || movie.id == null) return;
  if (state.graph.seeds.some((seed) => seed.id === movie.id)) return;
  if (state.graph.seeds.length >= 5) return;

  resetGalaxyAddMode();
  state.graph.excludeSeeds = (state.graph.excludeSeeds || []).filter(
    (seed) => seed.id !== movie.id
  );
  state.graph.seeds.push(movie);
  if (state.graph.seeds.length >= 2 && !state.graph.modeExplicit) {
    state.graph.mode = "blend";
  }

  if (state.graph.seeds.length === 1 && !state.graph.excludeSeeds.length) {
    centerGalaxy(state.graph.seeds[0].id, { push: true, meta: state.graph.seeds[0] });
    return;
  }
  applyGalaxySeeds();
}

function addExcludeMovie(movie) {
  if (!movie || movie.id == null) return;
  if (state.graph.seeds.some((seed) => seed.id === movie.id)) return;
  if ((state.graph.excludeSeeds || []).some((seed) => seed.id === movie.id)) return;
  if ((state.graph.excludeSeeds || []).length >= 3) return;
  if (!state.graph.seeds.length) {
    const center = state.graph.payload && state.graph.payload.movie;
    if (!center) return;
    state.graph.seeds = [center];
  }

  resetGalaxyAddMode();
  state.graph.excludeSeeds = state.graph.excludeSeeds || [];
  state.graph.excludeSeeds.push(movie);
  ensureTrailMeta(movie);
  applyGalaxySeeds();
}

function removeExcludeSeed(movieId) {
  const excludes = state.graph.excludeSeeds || [];
  const remaining = excludes.filter((seed) => seed.id !== movieId);
  if (remaining.length === excludes.length) return;
  state.graph.excludeSeeds = remaining;
  resetGalaxyAddMode();
  applyGalaxySeeds();
}

function toggleSeedPolarity(seed, currentlyNegative) {
  const id = movieIdOf(seed);
  if (currentlyNegative) {
    if (state.graph.seeds.length >= 5) return;
    state.graph.excludeSeeds = (state.graph.excludeSeeds || []).filter(
      (entry) => entry.id !== id
    );
    if (!state.graph.seeds.some((entry) => entry.id === id)) {
      state.graph.seeds.push({
        id,
        title: seed.title || `Film #${id}`,
        year: seed.year || null,
        poster_path: seed.poster_path || null,
        genre: seed.genre || null,
        director: seed.director || null,
      });
    }
  } else {
    if (state.graph.seeds.length <= 1) return;
    if ((state.graph.excludeSeeds || []).length >= 3) return;
    state.graph.seeds = state.graph.seeds.filter((entry) => entry.id !== id);
    state.graph.excludeSeeds = state.graph.excludeSeeds || [];
    if (!state.graph.excludeSeeds.some((entry) => entry.id === id)) {
      state.graph.excludeSeeds.push(seed);
    }
  }
  resetGalaxyAddMode();
  applyGalaxySeeds();
}

function removeSeedMovie(movieId) {
  if (state.graph.seeds.length <= 1) return;
  const remaining = state.graph.seeds.filter((seed) => seed.id !== movieId);
  if (remaining.length === state.graph.seeds.length) return;

  state.graph.seeds = remaining;
  resetGalaxyAddMode();
  applyGalaxySeeds();
}

function switchGalaxyMode(mode) {
  if (mode !== "blend" && mode !== "mix") return;
  if (state.graph.seeds.length < 2) return;
  state.graph.mode = mode;
  state.graph.modeExplicit = true;
  if (state.graph.payload && state.graph.payload.mode === mode) {
    renderSeedDock();
    return;
  }
  const ids = state.graph.seeds.map((seed) => seed.id);
  const excludeIds = (state.graph.excludeSeeds || []).map((seed) => seed.id);
  history.pushState({}, "", galaxyUrlForSeeds(state.graph.seeds, mode));
  state.route = { name: "galaxy", movieId: null, ids, exclude: excludeIds, mode };
  updateNav();
  updateGraphButton();
  renderSeedDock();
  loadGalaxyMulti(ids, mode, excludeIds);
}

function reloadGalaxy() {
  if (state.graph.seeds.length >= 2) {
    loadGalaxyMulti(
      state.graph.seeds.map((seed) => seed.id),
      state.graph.mode || "blend"
    );
  } else if (state.graph.movieId) {
    loadGalaxy(state.graph.movieId);
  }
}

function renderGalaxyCenter() {
  const payload = state.graph.payload;
  if (!payload) return;
  if (state.graph.seeds.length >= 2) {
    renderInspector(state.graph.seeds[0], { isCenter: true, isMulti: true });
  } else if (payload.movie) {
    renderInspector(payload.movie, { isCenter: true });
  }
}

function showGraphLoading(visible) {
  els.galaxyLoading.classList.toggle("hidden", !visible);
}

function syncGraphControls() {

  els.graphAlpha.value = String(state.graph.alpha);
  els.graphAlphaValue.textContent = Number(state.graph.alpha).toFixed(2);
  els.graphNeighbors.value = String(state.graph.neighbors);
}

function graphStateCenter(movieId) {
  state.graph.movieId = movieId;
  loadGalaxy(movieId);
}

function ensureTrailMeta(movie) {
  if (!movie || !movie.id) return;
  state.graph.trailMeta.set(movie.id, {
    id: movie.id,
    title: movie.title,
    year: movie.year,
  });
}

function reconcileGalaxyTrail(movieId) {
  if (!movieId) return;
  const idx = state.graph.trail.indexOf(movieId);
  if (idx >= 0) {
    state.graph.trail = state.graph.trail.slice(0, idx + 1);
  } else if (!state.graph.trail.includes(movieId)) {
    state.graph.trail.push(movieId);
  }
}

async function loadGalaxy(movieId) {
  const seq = ++state.graph.requestSeq;
  state.graph.movieId = movieId;
  resetGalaxyAddMode();
  showGraphLoading(true);
  els.galaxySvg.innerHTML = "";
  els.galaxyNodes.innerHTML = "";
  els.galaxyTiers.innerHTML = "";

  try {
    const res = await fetch(
      `/api/movies/${movieId}/similar?limit=${state.graph.neighbors}&alpha=${state.graph.alpha}`
    );
    if (seq !== state.graph.requestSeq) return;
    if (!res.ok) throw new Error("galaxy failed");
    const payload = await res.json();
    if (seq !== state.graph.requestSeq) return;

    payload.seeds = payload.movie ? [payload.movie] : [];
    payload.negative_seeds = [];
    payload.neg_weight = state.graph.negWeight;
    payload.mode = "single";
    state.graph.payload = payload;
    state.graph.mode = state.graph.mode || "blend";
    state.graph.seeds = payload.seeds;
    state.graph.excludeSeeds = [];
    state.graph.activeId = null;
    state.graph.hoverId = null;
    state.graph.pinnedId = null;
    ensureTrailMeta(payload.movie);
    state.graph.trailMeta.set(payload.movie.id, {
      id: payload.movie.id,
      title: payload.movie.title,
      year: payload.movie.year,
    });
    if (!state.graph.trail.includes(payload.movie.id)) state.graph.trail.push(payload.movie.id);

    showGraphLoading(false);
    renderSeedDock();
    renderGalaxy(payload);
    renderInspector(payload.movie, { isCenter: true });
    renderJourneyTrail();
    updateGalaxyAura(payload.movie);
    document.title = `${payload.movie.title} — Galaxy · CineVault`;
    state.route = { name: "galaxy", movieId: payload.movie.id, ids: null, exclude: null, mode: null };
    updateNav();
    updateGraphButton();
  } catch (err) {
    if (seq !== state.graph.requestSeq) return;
    showGraphLoading(false);
    renderGalaxyError("The recommender is offline right now, or this film has no neighbours.");
  }
}

async function loadGalaxyMulti(ids, mode, excludeIdsParam = null) {
  const cleanIds = (ids || [])
    .map(Number)
    .filter((n) => Number.isInteger(n) && n > 0)
    .slice(0, 5);
  if (!cleanIds.length) return;
  const rawExcludes =
    excludeIdsParam !== null
      ? excludeIdsParam
      : (state.graph.excludeSeeds || []).map((seed) => seed.id);
  const cleanExcludeIds = (rawExcludes || [])
    .map(Number)
    .filter((n) => Number.isInteger(n) && n > 0 && !cleanIds.includes(n))
    .filter((n, index, arr) => arr.indexOf(n) === index)
    .slice(0, 3);

  const seq = ++state.graph.requestSeq;
  state.graph.movieId = cleanIds[0];
  resetGalaxyAddMode();
  showGraphLoading(true);
  els.galaxySvg.innerHTML = "";
  els.galaxyNodes.innerHTML = "";
  els.galaxyTiers.innerHTML = "";

  const params = new URLSearchParams();
  params.set("ids", cleanIds.join(","));
  params.set("mode", mode || "blend");
  params.set("limit", String(state.graph.neighbors));
  params.set("alpha", String(state.graph.alpha));
  params.set("neg_weight", String(state.graph.negWeight ?? 0.35));
  if (cleanExcludeIds.length) params.set("exclude_ids", cleanExcludeIds.join(","));

  try {
    const res = await fetch(`/api/recommend/multi?${params.toString()}`);
    if (seq !== state.graph.requestSeq) return;
    if (!res.ok) throw new Error("multi galaxy failed");
    const payload = await res.json();
    if (seq !== state.graph.requestSeq) return;

    payload.seeds = Array.isArray(payload.seeds) ? payload.seeds : [];
    if (!payload.seeds.length) throw new Error("no seeds");
    payload.negative_seeds = Array.isArray(payload.negative_seeds)
      ? payload.negative_seeds
      : [];
    payload.mode = payload.mode || mode || "blend";
    payload.neg_weight =
      typeof payload.neg_weight === "number" ? payload.neg_weight : state.graph.negWeight;
    payload.movie = payload.seeds[0];

    state.graph.payload = payload;
    state.graph.mode = payload.mode;
    state.graph.seeds = payload.seeds;
    state.graph.excludeSeeds = payload.negative_seeds;
    state.graph.negWeight = payload.neg_weight;
    state.graph.movieId = payload.seeds[0].id;
    state.graph.activeId = null;
    state.graph.hoverId = null;
    state.graph.pinnedId = null;

    payload.seeds.forEach((seed) => {
      ensureTrailMeta(seed);
      if (!state.graph.trail.includes(seed.id)) state.graph.trail.push(seed.id);
    });
    payload.negative_seeds.forEach((seed) => ensureTrailMeta(seed));

    showGraphLoading(false);
    renderSeedDock();
    renderGalaxy(payload);
    renderGalaxyCenter();
    renderJourneyTrail();
    updateGalaxyAura(payload.seeds[0]);
    const titles = payload.seeds.map((seed) => seed.title).filter(Boolean);
    const label =
      titles.length > 2
        ? `${titles.slice(0, 2).join(" + ")} +${titles.length - 2}`
        : titles.join(" + ");
    const avoidTitles = payload.negative_seeds.map((seed) => seed.title).filter(Boolean);
    document.title = `${label || "Constellation"}${avoidTitles.length ? " without " + avoidTitles[0] : ""} — Galaxy · CineVault`;
    state.route = {
      name: "galaxy",
      movieId: null,
      ids: payload.seeds.map((seed) => seed.id),
      exclude: payload.negative_seeds.map((seed) => seed.id),
      mode: payload.mode,
    };
    updateNav();
    updateGraphButton();
  } catch (err) {
    if (seq !== state.graph.requestSeq) return;
    showGraphLoading(false);
    renderGalaxyError("The recommender is offline right now, or these films could not be mapped.");
  }
}

function dedupeGalaxyItems(payload) {
  const seen = new Set();
  if (payload.movie && payload.movie.id != null) seen.add(payload.movie.id);
  for (const seed of payload.seeds || []) {
    if (seed && seed.id != null) seen.add(seed.id);
  }
  for (const seed of payload.negative_seeds || []) {
    if (seed && seed.id != null) seen.add(seed.id);
  }
  const items = [];
  for (const item of payload.items || []) {
    if (!item || item.id == null || seen.has(item.id)) continue;
    seen.add(item.id);
    items.push(item);
  }
  items.sort((a, b) => (Number(b.score) || 0) - (Number(a.score) || 0));
  return items;
}

function baseTierCounts(n) {
  if (n <= 0) return [0, 0, 0];
  if (n === 1) return [1, 0, 0];
  if (n === 2) return [1, 1, 0];
  if (n === 3) return [1, 1, 1];
  const preset = { 8: [2, 3, 3], 12: [3, 4, 5], 16: [4, 5, 7], 20: [4, 7, 9] }[n];
  if (preset) return preset;
  const a = Math.max(1, Math.round(n * 0.25));
  const b = Math.max(1, Math.round(n * 0.35));
  return [a, b, Math.max(0, n - a - b)];
}

function splitTierGroups(items) {
  const counts = baseTierCounts(items.length);
  const groups = [[], [], []];
  let cursor = 0;
  counts.forEach((count, tier) => {
    groups[tier] = items.slice(cursor, cursor + count);
    cursor += count;
  });
  // Guard against rounding leaving an item behind.
  while (cursor < items.length) {
    groups[2].push(items[cursor]);
    cursor += 1;
  }
  return groups;
}

function buildTierSpecs(R3, sunWidth, W, H, sizeFactor = 1) {
  const scale = clamp(R3 / 384, 0.82, 1.24) * sizeFactor;
  const innerW = 70 * scale;
  const innerH = 105 * scale;
  const midW = 60 * scale;
  const midH = 90 * scale;
  const outerW = 52 * scale;
  const outerH = 78 * scale;

  const r1 = R3 * 0.47;
  const r2 = R3 * 0.73;
  const r3 = R3;
  const innerLimit = Math.acos(
    clamp((sunWidth / 2 + innerW / 2 + 16) / Math.max(r1, 1), -1, 1)
  );
  const half = Math.PI / 2 - 0.2;

  return [
    {
      key: "inner",
      label: "Closest orbit",
      radius: r1,
      width: innerW,
      height: innerH,
      start: -innerLimit + 0.03,
      range: Math.max(0.2, 2 * innerLimit - 0.06),
      sep: (innerW + 15) / Math.max(r1, 1),
      glow: 0.58,
    },
    {
      key: "mid",
      label: "Mid orbit",
      radius: r2,
      width: midW,
      height: midH,
      start: -half,
      range: 2 * half,
      sep: (midW + 15) / Math.max(r2, 1),
      glow: 0.38,
    },
    {
      key: "outer",
      label: "Outer orbit",
      radius: r3,
      width: outerW,
      height: outerH,
      start: -half,
      range: 2 * half,
      sep: (outerW + 15) / Math.max(r3, 1),
      glow: 0.22,
    },
  ];
}

function rectsOverlap(a, b, pad = 5) {
  return (
    Math.abs(a.x - b.x) < (a.w + b.w) / 2 + pad &&
    Math.abs(a.y - b.y) < (a.h + b.h) / 2 + pad
  );
}

function arcRect(spec, angle, sunX, sunY, stretch = 1) {
  return {
    x: sunX + spec.radius * stretch * Math.cos(angle),
    y: sunY + spec.radius * Math.sin(angle),
    w: spec.width,
    h: spec.height,
  };
}

function findFreeAngle(spec, ideal, placed, sunRect, sunX, sunY, stretch = 1) {
  const step = 0.012;
  const min = spec.start;
  const max = spec.start + spec.range;
  const center = clamp(ideal, min, max);
  const limit = Math.ceil(spec.range / step);
  for (let k = 0; k <= limit; k += 1) {
    const offsets = k === 0 ? [0] : [-k * step, k * step];
    for (const offset of offsets) {
      const angle = center + offset;
      if (angle < min || angle > max) continue;
      const rect = arcRect(spec, angle, sunX, sunY, stretch);
      if (rectsOverlap(rect, sunRect, 8)) continue;
      if (placed.some((p) => rectsOverlap(rect, p, 4))) continue;
      return { angle, rect };
    }
  }
  return null;
}

function layoutGalaxy(items, W, H, options = {}) {
  const multi = Boolean(options.multi);
  const seedCount = Math.max(1, Number(options.seedCount) || 0);
  const negativeCount = Math.max(0, Number(options.negativeCount) || 0);
  let sunWidth;
  let sunHeight;
  let coreW = 0;
  let coreH = 0;

  if (multi) {
    const totalCards = seedCount + negativeCount;
    coreW = totalCards <= 4 ? 88 : 76;
    const innerW = coreW - 18;
    const itemH = innerW * 1.5 + 20;
    const gap = 8;
    coreH = 18 + seedCount * itemH + Math.max(0, seedCount - 1) * gap;
    if (negativeCount) {
      const negInnerW = innerW * 0.78;
      const negItemH = negInnerW * 1.5 + 20;
      coreH += 18 + negativeCount * negItemH + Math.max(0, negativeCount - 1) * 6;
    }
    sunWidth = coreW;
    sunHeight = coreH;
  } else {
    sunWidth = clamp(W * 0.12, 108, 154);
    sunHeight = sunWidth * 1.5 + 92;
  }

  const sunX = Math.max(sunWidth / 2 + 24, Math.min(W * 0.15, 204));
  const sunY = H / 2;
  const sunRect = { x: sunX, y: sunY, w: sunWidth, h: sunHeight };

  const R3 = Math.max(240, Math.min(H / 2 - 52, W - sunX - 40));

  let best = null;

  // Try progressively smaller planet cards until every neighbour finds a
  // collision-free slot on its arc. Greedy angle search keeps the fan shape
  // while guaranteeing no overlapping posters at 8–20 neighbours.
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const specs = buildTierSpecs(R3, sunWidth, W, H, Math.pow(0.9, attempt));
    // Stretch the orbit arcs into ellipses so the fan sweeps across the full
    // wide canvas instead of hugging the Sun on the left.
    const outerHalf = specs[2].width / 2;
    const stretch = clamp((W - sunX - outerHalf - 30) / R3, 1, 2.8);
    const groups = splitTierGroups(items).map((group) => group.slice());
    const placements = [];
    let overflow = [];

    specs.forEach((spec, tier) => {
      const list = groups[tier].concat(overflow);
      overflow = [];
      const count = list.length;
      list.forEach((item, index) => {
        const ideal = spec.start + (spec.range * (index + 0.5)) / Math.max(count, 1);
        const found = findFreeAngle(spec, ideal, placements, sunRect, sunX, sunY, stretch);
        if (found) {
          placements.push({
            item,
            tier: spec.key,
            tierIndex: tier,
            spec,
            angle: found.angle,
            x: found.rect.x,
            y: found.rect.y,
            w: spec.width,
            h: spec.height,
          });
        } else {
          overflow.push(item);
        }
      });
    });

    best = {
      sunX,
      sunY,
      sunWidth,
      sunHeight,
      R3,
      stretch,
      specs,
      groups,
      placements,
      multi,
      coreW,
      coreH,
    };
    if (!overflow.length) break;

    // Last resort for extreme density: distribute leftovers on the outer arc.
    if (attempt === 5) {
      const spec = specs[2];
      overflow.forEach((item, index) => {
        const angle = spec.start + (spec.range * (index + 0.5)) / Math.max(overflow.length, 1);
        const rect = arcRect(spec, angle, sunX, sunY, stretch);
        placements.push({
          item,
          tier: spec.key,
          tierIndex: 2,
          spec,
          angle,
          x: rect.x,
          y: rect.y,
          w: spec.width,
          h: spec.height,
        });
      });
    }
  }

  return best;
}

function renderGalaxy(payload) {
  const items = dedupeGalaxyItems(payload);
  const seeds =
    Array.isArray(payload.seeds) && payload.seeds.length
      ? payload.seeds
      : payload.movie
        ? [payload.movie]
        : state.graph.seeds;
  const negatives = Array.isArray(payload.negative_seeds)
    ? payload.negative_seeds
    : state.graph.excludeSeeds || [];
  const isMulti = seeds.length >= 2 || negatives.length > 0;
  state.graph._items = items;
  state.graph._edgeMap = new Map();
  state.graph._nodeEls = new Map();
  state.graph._ringMap = new Map();
  state.graph._itemTier = new Map();
  state.graph._sunEl = null;
  state.graph._seedAnchors = new Map();

  if (window.matchMedia("(max-width: 960px)").matches) {
    renderGalaxyTiers(payload, items, seeds, isMulti);
    return;
  }

  const W = els.galaxyCanvas.clientWidth || 1000;
  const H = els.galaxyCanvas.clientHeight || 880;
  const layout = layoutGalaxy(items, W, H, {
    multi: isMulti,
    seedCount: seeds.length,
    negativeCount: negatives.length,
  });
  const { sunX, sunY, sunWidth, R3 } = layout;

  els.galaxyNodes.innerHTML = "";
  const sunEl = isMulti
    ? buildMultiSunNode(seeds, negatives)
    : buildSunNode(payload.movie || seeds[0], sunWidth);
  if (isMulti) sunEl.style.width = `${sunWidth}px`;
  sunEl.style.left = `${sunX}px`;
  sunEl.style.top = `${sunY}px`;
  els.galaxyNodes.appendChild(sunEl);
  state.graph._sunEl = sunEl;

  if (isMulti) {
    const canvasRect = els.galaxyCanvas.getBoundingClientRect();
    sunEl.querySelectorAll(".multi-sun-item").forEach((itemEl) => {
      const r = itemEl.getBoundingClientRect();
      state.graph._seedAnchors.set(Number(itemEl.dataset.seedId), {
        x: r.left - canvasRect.left + r.width / 2,
        y: r.top - canvasRect.top + r.height / 2,
        negative: itemEl.classList.contains("is-negative"),
      });
    });
  }

  layout.placements.forEach((placement) => {
    const el = buildPlanetNode(placement.item, placement);
    el.style.left = `${placement.x}px`;
    el.style.top = `${placement.y}px`;
    el.style.width = `${placement.w}px`;
    el.style.height = `${placement.h}px`;

    el.addEventListener("mouseenter", () => setGalaxyActive(placement.item.id));
    el.addEventListener("focus", () => setGalaxyActive(placement.item.id));
    el.addEventListener("mouseleave", () => setGalaxyActive(null));
    el.addEventListener("blur", () => setGalaxyActive(null));
    el.addEventListener("click", () => {
      if (isMultiSeedMode()) {
        state.graph.pinnedId = placement.item.id;
        setGalaxyActive(placement.item.id, { pin: true });
      } else {
        centerGalaxy(placement.item.id, { push: true, meta: placement.item });
      }
    });

    els.galaxyNodes.appendChild(el);
    state.graph._nodeEls.set(placement.item.id, el);
    state.graph._itemTier.set(placement.item.id, placement.tier);
  });

  drawGalaxySvg(payload, layout, W, H, isMulti);

  // Slight parallax drift on the ambient aura.
  const aura = els.galaxyAura;
  aura.style.width = `${Math.max(320, R3 * (layout.stretch || 1) * 1.2)}px`;
}

function galaxyCurvePath(sx, sy, px, py, bend) {
  const dx = px - sx;
  const dy = py - sy;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const c1x = sx + dx * 0.32 + nx * bend;
  const c1y = sy + dy * 0.32 + ny * bend;
  const c2x = sx + dx * 0.72 + nx * bend;
  const c2y = sy + dy * 0.72 + ny * bend;
  return `M ${sx} ${sy} C ${c1x} ${c1y} ${c2x} ${c2y} ${px} ${py}`;
}

function drawGalaxySvg(payload, layout, W, H, isMulti = false) {
  const svg = els.galaxySvg;
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const defs = svgEl("defs");
  const glow = svgEl("radialGradient", { id: "galaxy-sun-glow" });
  glow.appendChild(svgEl("stop", { offset: "0%", "stop-color": "rgba(229,169,60,0.2)" }));
  glow.appendChild(svgEl("stop", { offset: "46%", "stop-color": "rgba(229,169,60,0.055)" }));
  glow.appendChild(svgEl("stop", { offset: "100%", "stop-color": "rgba(229,169,60,0)" }));
  defs.appendChild(glow);
  svg.appendChild(defs);

  svg.appendChild(
    svgEl("circle", {
      cx: layout.sunX,
      cy: layout.sunY,
      r: Math.max(190, layout.R3 * 0.56),
      fill: "url(#galaxy-sun-glow)",
    })
  );

  const ringHalf = Math.PI / 2 - 0.055;
  const stretch = layout.stretch || 1;
  for (const spec of layout.specs) {
    const start = -ringHalf;
    const end = ringHalf;
    const rx = spec.radius * stretch;
    const x1 = layout.sunX + rx * Math.cos(start);
    const y1 = layout.sunY + spec.radius * Math.sin(start);
    const x2 = layout.sunX + rx * Math.cos(end);
    const y2 = layout.sunY + spec.radius * Math.sin(end);
    const d = `M ${x1} ${y1} A ${rx} ${spec.radius} 0 0 1 ${x2} ${y2}`;

    const ring = svgEl("path", {
      d,
      fill: "none",
      stroke: `rgba(229,169,60,${0.06 + spec.glow * 0.14})`,
      "stroke-width": spec.key === "inner" ? 1.1 : 0.9,
      "stroke-dasharray": "1 9",
      "stroke-linecap": "round",
      "pointer-events": "none",
    });
    ring.dataset.baseOpacity = ring.getAttribute("stroke-opacity") || "";
    svg.appendChild(ring);
    state.graph._ringMap.set(spec.key, ring);
  }

  const edgeLayer = svgEl("g");
  svg.appendChild(edgeLayer);
  const rayLayer = svgEl("g");
  svg.appendChild(rayLayer);

  layout.placements.forEach((placement, index) => {
    const sx = layout.sunX;
    const sy = layout.sunY;
    const px = placement.x;
    const py = placement.y;
    const dx = px - sx;
    const dy = py - sy;
    const len = Math.hypot(dx, dy) || 1;
    const bend = Math.min(58, len * 0.16) * (index % 2 === 0 ? 1 : -1);
    const d = galaxyCurvePath(sx, sy, px, py, bend);

    const hit = svgEl("path", {
      d,
      fill: "none",
      stroke: "transparent",
      "stroke-width": 16,
      "stroke-linecap": "round",
      "pointer-events": "stroke",
    });
    hit.dataset.id = String(placement.item.id);

    const visible = svgEl("path", {
      d,
      fill: "none",
      stroke: "rgba(229,169,60,0.8)",
      "stroke-opacity": placement.spec.glow * 0.6,
      "stroke-width": placement.spec.key === "inner" ? 1.6 : placement.spec.key === "mid" ? 1.25 : 1,
      "stroke-linecap": "round",
      "pointer-events": "none",
    });

    edgeLayer.appendChild(visible);
    edgeLayer.appendChild(hit);
    const edge = {
      visible,
      hit,
      rays: [],
      negativeRays: [],
      baseOpacity: Number(visible.getAttribute("stroke-opacity")) || 0.2,
      baseWidth: Number(visible.getAttribute("stroke-width")) || 1,
    };
    state.graph._edgeMap.set(placement.item.id, edge);

    if (isMulti) {
      const breakdown = Array.isArray(placement.item.breakdown)
        ? placement.item.breakdown
        : [];
      breakdown.forEach((entry, rayIndex) => {
        const anchor = state.graph._seedAnchors.get(Number(entry.movie_id)) || {
          x: layout.sunX,
          y: layout.sunY,
        };
        const rayLen = Math.hypot(px - anchor.x, py - anchor.y) || 1;
        const rayBend =
          Math.min(46, rayLen * 0.14) * (rayIndex % 2 === 0 ? 1 : -1);
        const ray = svgEl("path", {
          d: galaxyCurvePath(anchor.x, anchor.y, px, py, rayBend),
          fill: "none",
          stroke: "#f3c66f",
          "stroke-opacity": 0,
          "stroke-width": 1.2,
          "stroke-linecap": "round",
          "pointer-events": "none",
        });
        rayLayer.appendChild(ray);
        edge.rays.push({ path: ray, score: Number(entry.score) || 0 });
      });
      const negBreakdown = Array.isArray(placement.item.negative_breakdown)
        ? placement.item.negative_breakdown
        : [];
      negBreakdown.forEach((entry, rayIndex) => {
        const anchor = state.graph._seedAnchors.get(Number(entry.movie_id)) || {
          x: layout.sunX,
          y: layout.sunY,
        };
        const rayLen = Math.hypot(px - anchor.x, py - anchor.y) || 1;
        const rayBend =
          Math.min(46, rayLen * 0.14) * (rayIndex % 2 === 0 ? -1 : 1);
        const ray = svgEl("path", {
          d: galaxyCurvePath(anchor.x, anchor.y, px, py, rayBend),
          fill: "none",
          stroke: "rgba(232,138,138,0.8)",
          "stroke-opacity": 0,
          "stroke-width": 1,
          "stroke-dasharray": "3 5",
          "stroke-linecap": "round",
          "pointer-events": "none",
        });
        rayLayer.appendChild(ray);
        edge.negativeRays.push({ path: ray, score: Number(entry.score) || 0 });
      });
    }

    hit.addEventListener("mouseenter", () => setGalaxyActive(placement.item.id));
    hit.addEventListener("mouseleave", () => setGalaxyActive(null));
  });
}

function buildSunNode(movie, width) {
  const el = document.createElement("div");
  el.className = "galaxy-node sun";
  el.style.width = `${width}px`;
  el.setAttribute("role", "group");
  el.setAttribute("aria-label", `${movie.title}, centre of the galaxy`);

  const card = document.createElement("div");
  card.className = "sun-card";

  const poster = document.createElement("div");
  poster.className = "sun-poster";
  poster.appendChild(makePosterImage(movie, { lazy: false }));

  const title = document.createElement("div");
  title.className = "sun-title";
  title.textContent = movie.title;

  const meta = document.createElement("div");
  meta.className = "sun-meta";
  const bits = [];
  if (movie.year) bits.push(`<span>${escapeHtml(movie.year)}</span>`);
  if (movie.imdb_rating) bits.push(`<b>★ ${Number(movie.imdb_rating).toFixed(1)}</b>`);
  meta.innerHTML = bits.join("<span>·</span>");

  const link = document.createElement("button");
  link.type = "button";
  link.className = "sun-link";
  link.textContent = "View Full Details";
  link.addEventListener("click", (e) => {
    e.stopPropagation();
    navigate(`/movie/${movie.id}`);
  });

  card.appendChild(poster);
  card.appendChild(title);
  card.appendChild(meta);
  card.appendChild(link);
  el.appendChild(card);
  return el;
}

function buildMultiSunNode(seeds, negatives = []) {
  const el = document.createElement("div");
  el.className = "galaxy-node multi-sun";
  el.setAttribute("role", "group");
  el.setAttribute(
    "aria-label",
    `Constellation of ${seeds.length} film${seeds.length === 1 ? "" : "s"}${
      negatives.length ? ` avoiding ${negatives.length}` : ""
    }`
  );

  const core = document.createElement("div");
  core.className = "multi-sun-core" + (negatives.length ? " has-negatives" : "");

  const buildItem = (seed, negative) => {
    const item = document.createElement("div");
    item.className = "multi-sun-item" + (negative ? " is-negative" : "");
    item.dataset.seedId = String(seed.id);
    if (negative) item.dataset.seedPolarity = "negative";

    const poster = document.createElement("div");
    poster.className = "multi-sun-poster";
    poster.appendChild(makePosterImage(seed, { className: "", lazy: false, variant: "graph" }));

    const titleWrap = document.createElement("div");
    titleWrap.className = "multi-sun-title-row";
    const polarity = document.createElement("span");
    polarity.className = "multi-sun-polarity";
    polarity.textContent = negative ? "−" : "+";
    polarity.setAttribute("aria-hidden", "true");
    const title = document.createElement("div");
    title.className = "multi-sun-title";
    title.textContent = seed.title || `Film #${seed.id}`;
    title.title = title.textContent;
    titleWrap.appendChild(polarity);
    titleWrap.appendChild(title);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "multi-sun-remove";
    remove.textContent = "×";
    remove.title = negative ? "Remove excluded vibe" : "Remove from blend";
    remove.setAttribute(
      "aria-label",
      `Remove ${seed.title || "film"} from ${negative ? "excluded vibes" : "constellation"}`
    );
    remove.addEventListener("click", (e) => {
      e.stopPropagation();
      if (negative) removeExcludeSeed(movieIdOf(seed));
      else removeSeedMovie(movieIdOf(seed));
    });

    item.appendChild(poster);
    item.appendChild(titleWrap);
    item.appendChild(remove);
    return item;
  };

  seeds.forEach((seed) => core.appendChild(buildItem(seed, false)));

  if (negatives.length) {
    const divider = document.createElement("div");
    divider.className = "multi-sun-avoid-divider";
    divider.innerHTML = `<span>AVOID</span>`;
    core.appendChild(divider);
    negatives.forEach((seed) => core.appendChild(buildItem(seed, true)));
  }

  el.appendChild(core);
  return el;
}

function buildPlanetNode(movie, placement) {
  const el = document.createElement("button");
  el.type = "button";
  el.className = `galaxy-node tier-${placement.tier}`;
  el.setAttribute(
    "aria-label",
    `${movie.title}${movie.year ? `, ${movie.year}` : ""}, ${matchPercent(movie.score) || 0}% match`
  );

  const card = document.createElement("div");
  card.className = "planet-card";

  const poster = document.createElement("div");
  poster.className = "planet-poster";
  poster.appendChild(makePosterImage(movie, { className: "", lazy: true, variant: "graph" }));

  const pct = matchPercent(movie.score);
  if (pct != null) {
    const pill = document.createElement("span");
    pill.className = "planet-score";
    pill.textContent = `${pct}%`;
    poster.appendChild(pill);
  }

  const caption = document.createElement("div");
  caption.className = "planet-caption";
  caption.innerHTML = `
    <div class="planet-title">${escapeHtml(movie.title)}</div>
    <div class="planet-year">${movie.year ? escapeHtml(movie.year) : "—"}</div>
  `;
  poster.appendChild(caption);

  card.appendChild(poster);
  el.appendChild(card);
  return el;
}

function setGalaxyActive(id, { pin = false } = {}) {
  if (pin) state.graph.pinnedId = id;
  state.graph.hoverId = id;
  const displayId = state.graph.hoverId ?? state.graph.pinnedId ?? null;
  state.graph.activeId = displayId;
  updateGalaxyActiveVisual(displayId);
}

function updateGalaxyActiveVisual(id) {
  const active = id != null;
  const activeTier = active ? state.graph._itemTier.get(id) : null;
  const multi = isMultiSeedMode();

  for (const [key, edge] of state.graph._edgeMap) {
    const isActive = key === id;
    if (edge.rays && edge.rays.length) {
      if (isActive) {
        edge.visible.setAttribute("stroke", "#f3c66f");
        edge.visible.setAttribute("stroke-opacity", 0.16);
        edge.visible.setAttribute("stroke-width", edge.baseWidth);
      } else {
        edge.visible.setAttribute("stroke", "rgba(229,169,60,0.8)");
        edge.visible.setAttribute(
          "stroke-opacity",
          active ? Math.max(0.03, edge.baseOpacity * 0.28) : edge.baseOpacity
        );
        edge.visible.setAttribute("stroke-width", edge.baseWidth);
      }
      edge.rays.forEach((ray) => {
        if (!isActive) {
          ray.path.setAttribute("stroke-opacity", 0);
          return;
        }
        const score = clamp(Number(ray.score) || 0, 0, 1);
        ray.path.setAttribute("stroke-opacity", (0.22 + 0.72 * score).toFixed(3));
        ray.path.setAttribute("stroke-width", (1 + 2.4 * score).toFixed(2));
      });
      (edge.negativeRays || []).forEach((ray) => {
        if (!isActive) {
          ray.path.setAttribute("stroke-opacity", 0);
          return;
        }
        const score = clamp(Number(ray.score) || 0, 0, 1);
        ray.path.setAttribute("stroke-opacity", (0.10 + 0.28 * score).toFixed(3));
        ray.path.setAttribute("stroke-width", (0.9 + 1.2 * score).toFixed(2));
      });
    } else {
      edge.visible.setAttribute("stroke", isActive ? "#f3c66f" : "rgba(229,169,60,0.8)");
      edge.visible.setAttribute(
        "stroke-opacity",
        isActive ? 1 : active ? Math.max(0.03, edge.baseOpacity * 0.28) : edge.baseOpacity
      );
      edge.visible.setAttribute("stroke-width", isActive ? edge.baseWidth + 1.4 : edge.baseWidth);
    }
  }

  for (const [key, el] of state.graph._nodeEls) {
    el.classList.toggle("is-active", key === id);
    el.classList.toggle("is-dimmed", active && key !== id);
  }

  for (const [tier, ring] of state.graph._ringMap) {
    const on = active && tier === activeTier;
    ring.setAttribute("stroke", on ? "rgba(243,198,111,0.72)" : "rgba(229,169,60,0.14)");
    ring.setAttribute("stroke-width", on ? "1.7" : tier === "inner" ? "1.1" : "0.9");
  }

  if (active) {
    const item = state.graph._items.find((m) => m.id === id);
    if (item) renderInspector(item, { isCenter: false, isMulti: multi });
  } else if (state.graph.payload) {
    renderGalaxyCenter();
  }
}

function updateGalaxyAura(movie) {
  const url = backdropUrl(movie.poster_path);
  els.galaxyAura.style.backgroundImage = url ? `url('${url}')` : "none";
}

function renderGalaxyError(message) {
  els.galaxySvg.innerHTML = "";
  els.galaxyNodes.innerHTML = "";
  els.galaxyTiers.innerHTML = "";
  const box = document.createElement("div");
  box.className = "inspector-empty";
  box.style.position = "absolute";
  box.style.inset = "0";
  box.style.display = "flex";
  box.style.flexDirection = "column";
  box.style.justifyContent = "center";
  box.innerHTML = `<strong>Nothing to map</strong>${escapeHtml(message)}`;
  if (window.matchMedia("(max-width: 960px)").matches) {
    els.galaxyTiers.innerHTML = `<div class="inspector-empty"><strong>Nothing to map</strong>${escapeHtml(message)}</div>`;
  } else {
    els.galaxyNodes.appendChild(box);
  }
  els.galaxyInspector.innerHTML = `<div class="inspector-empty"><strong>Galaxy unavailable</strong>${escapeHtml(message)}</div>`;
  els.journeyTrail.innerHTML = "";
}

function renderGalaxyTiers(payload, items, seeds = null, isMulti = false) {
  els.galaxyTiers.innerHTML = "";
  const center = payload.movie || (payload.seeds && payload.seeds[0]);
  const seedList =
    seeds && seeds.length
      ? seeds
      : payload.seeds && payload.seeds.length
        ? payload.seeds
        : center
          ? [center]
          : [];
  const negativeList = Array.isArray(payload.negative_seeds)
    ? payload.negative_seeds
    : state.graph.excludeSeeds || [];
  const multi = isMulti || seedList.length >= 2 || negativeList.length > 0;

  if (multi) {
    const seedRow = document.createElement("div");
    seedRow.className = "mobile-seed-row";
    seedList.forEach((seed) => {
      seedRow.appendChild(buildSeedChip(seed, { removable: true }));
    });
    if (negativeList.length) {
      const sep = document.createElement("span");
      sep.className = "mobile-seed-avoid";
      sep.textContent = "AVOID";
      seedRow.appendChild(sep);
      negativeList.forEach((seed) => {
        seedRow.appendChild(buildSeedChip(seed, { removable: true, negative: true }));
      });
    }
    els.galaxyTiers.appendChild(seedRow);
  } else {
    const sun = document.createElement("div");
    sun.className = "mobile-sun";

    const sunPoster = document.createElement("div");
    sunPoster.className = "mobile-sun-poster";
    sunPoster.appendChild(makePosterImage(center, { className: "", lazy: false }));

    const sunBody = document.createElement("div");
    sunBody.className = "mobile-sun-body";
    sunBody.innerHTML = `
      <div class="mobile-sun-title">${escapeHtml(center.title)}</div>
      <div class="mobile-sun-meta">${[center.year, center.imdb_rating ? `★ ${Number(center.imdb_rating).toFixed(1)}` : ""]
        .filter(Boolean)
        .join(" · ")}</div>
    `;
    const sunLink = document.createElement("button");
    sunLink.type = "button";
    sunLink.className = "mobile-sun-link";
    sunLink.textContent = "View Full Details";
    sunLink.addEventListener("click", () => navigate(`/movie/${center.id}`));
    sunBody.appendChild(sunLink);

    sun.appendChild(sunPoster);
    sun.appendChild(sunBody);
    els.galaxyTiers.appendChild(sun);
  }

  const groups = splitTierGroups(items);
  const labels = ["Closest Orbit", "Mid Orbit", "Outer Orbit"];
  groups.forEach((group, tier) => {
    if (!group.length) return;
    const row = document.createElement("section");
    row.className = "orbit-row";
    row.innerHTML = `
      <div class="orbit-row-head">
        <span class="orbit-row-title">${labels[tier]}</span>
        <span class="orbit-row-count">${group.length} film${group.length === 1 ? "" : "s"}</span>
      </div>
      <div class="orbit-scroller"></div>
    `;
    const scroller = row.querySelector(".orbit-scroller");
    group.forEach((movie) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "orbit-card";

      const poster = document.createElement("div");
      poster.className = "orbit-poster";
      poster.appendChild(makePosterImage(movie, { className: "", lazy: true }));

      const pill = document.createElement("span");
      pill.className = "orbit-score";
      pill.textContent = `${matchPercent(movie.score) || 0}%`;
      poster.appendChild(pill);

      const title = document.createElement("div");
      title.className = "orbit-card-title";
      title.textContent = movie.title;

      const meta = document.createElement("div");
      meta.className = "orbit-card-meta";
      meta.textContent = movie.year || "";

      card.appendChild(poster);
      card.appendChild(title);
      card.appendChild(meta);
      card.addEventListener("click", () => {
        if (multi) {
          state.graph.pinnedId = movie.id;
          setGalaxyActive(movie.id, { pin: true });
        } else {
          centerGalaxy(movie.id, { push: true, meta: movie });
        }
      });
      scroller.appendChild(card);
    });
    els.galaxyTiers.appendChild(row);
  });
}

function renderInspector(movie, { isCenter = false, isMulti = false } = {}) {
  const box = els.galaxyInspector;
  box.innerHTML = "";

  if (!movie) {
    box.innerHTML = `<div class="inspector-empty"><strong>Pick a film</strong>Hover a planet to inspect its match, or search above to re-centre the galaxy.</div>`;
    return;
  }

  const top = document.createElement("div");
  top.className = "inspector-top";
  const poster = document.createElement("div");
  poster.className = "inspector-poster";
  poster.appendChild(makePosterImage(movie, { lazy: false }));
  top.appendChild(poster);

  const head = document.createElement("div");
  head.className = "inspector-head";
  const runtime = formatRuntime(movie.duration);
  const metaBits = [];
  if (movie.year) metaBits.push(escapeHtml(movie.year));
  if (movie.imdb_rating) metaBits.push(`<b>★ ${Number(movie.imdb_rating).toFixed(1)}</b>`);
  if (movie.imdb_voting) metaBits.push(`${formatVotes(movie.imdb_voting)} votes`);
  if (runtime) metaBits.push(escapeHtml(runtime));
  const kicker = isCenter
    ? isMulti
      ? "Constellation anchor"
      : "Centre sun"
    : isMulti
      ? "Constellation match"
      : "Orbit match";
  head.innerHTML = `
    <div class="inspector-kicker">${kicker}</div>
    <h3 class="inspector-title">${escapeHtml(movie.title)}</h3>
    <div class="inspector-meta">${metaBits.join(" · ") || "—"}</div>
    ${movie.director ? `<div class="inspector-meta">Directed by ${escapeHtml(primaryName(movie.director))}</div>` : ""}
  `;
  top.appendChild(head);
  box.appendChild(top);

  const genres = cleanGenres(movie.genre).slice(0, 4);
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
    bars.appendChild(inspectorBar("Overall match", movie.score, ""));
    bars.appendChild(inspectorBar("Story similarity", movie.story_sim, "story"));
    bars.appendChild(inspectorBar("Metadata similarity", movie.meta_sim, "meta"));
    box.appendChild(bars);

    if (isMulti && Array.isArray(movie.breakdown) && movie.breakdown.length) {
      const breakdownBox = document.createElement("div");
      breakdownBox.className = "inspector-breakdown";
      const heading = document.createElement("p");
      heading.className = "inspector-breakdown-title";
      heading.textContent = "Match per Film";
      breakdownBox.appendChild(heading);
      movie.breakdown.forEach((entry) => {
        const pct = clamp(Math.round((Number(entry.score) || 0) * 100), 0, 100);
        const row = document.createElement("div");
        row.className = "breakdown-row";
        row.innerHTML = `
          <div class="breakdown-label"><span>${escapeHtml(
            entry.title || `Film #${entry.movie_id}`
          )}</span><b>${pct}%</b></div>
          <div class="breakdown-track"><div class="breakdown-fill" style="width:${pct}%"></div></div>
        `;
        breakdownBox.appendChild(row);
      });
      box.appendChild(breakdownBox);
    }

    if (
      isMulti &&
      Array.isArray(movie.negative_breakdown) &&
      movie.negative_breakdown.length
    ) {
      const repelBox = document.createElement("div");
      repelBox.className = "inspector-repel";
      const repelTitle = document.createElement("p");
      repelTitle.className = "inspector-repel-title";
      repelTitle.textContent = "Repelled from";
      repelBox.appendChild(repelTitle);
      const chips = document.createElement("div");
      chips.className = "inspector-repel-chips";
      movie.negative_breakdown.forEach((entry) => {
        const pct = clamp(Math.round((Number(entry.score) || 0) * 100), 0, 100);
        const chip = document.createElement("span");
        chip.className = "repel-chip";
        chip.textContent = `${entry.title || `Film #${entry.movie_id}`} · ${pct}%`;
        chip.title = `Avoided vibe similarity: ${pct}%`;
        chips.appendChild(chip);
      });
      repelBox.appendChild(chips);
      box.appendChild(repelBox);
    }

    const payload = state.graph.payload;
    let center = null;
    if (payload) {
      if (isMulti && payload.seeds && payload.seeds.length) {
        center =
          payload.seeds.find((seed) => seed.id === movie.primary_seed_id) ||
          payload.seeds[0];
      } else {
        center = payload.movie || (payload.seeds && payload.seeds[0]) || null;
      }
    }
    const why = center ? whyItMatches(center, movie) : [];
    if (why.length) {
      const whyBox = document.createElement("div");
      whyBox.className = "inspector-why";
      whyBox.innerHTML = `<p class="why-label">Why it matches</p>`;
      why.forEach((trait) => {
        const badge = document.createElement("span");
        badge.className = "why-badge";
        badge.textContent = trait;
        whyBox.appendChild(badge);
      });
      box.appendChild(whyBox);
    }

    const actions = document.createElement("div");
    actions.className = "inspector-actions" + (isMulti ? " is-multi" : "");
    if (isMulti) {
      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = "btn btn-primary";
      addBtn.textContent = "+ Add to Galaxy";
      const alreadySeed = state.graph.seeds.some((seed) => seed.id === movie.id);
      const full = state.graph.seeds.length >= 5;
      if (alreadySeed || full) {
        addBtn.disabled = true;
        addBtn.title = alreadySeed
          ? "Already part of this constellation"
          : "Constellation is full (5 films)";
      }
      addBtn.addEventListener("click", () => addSeedMovie(movie));
      const soloBtn = document.createElement("button");
      soloBtn.type = "button";
      soloBtn.className = "btn btn-ghost";
      soloBtn.textContent = "Solo Galaxy";
      soloBtn.addEventListener("click", () =>
        centerGalaxy(movie.id, { push: true, meta: movie })
      );
      actions.appendChild(addBtn);
      actions.appendChild(soloBtn);

      const excludeSeeds = state.graph.excludeSeeds || [];
      const alreadyExcluded = excludeSeeds.some((seed) => seed.id === movie.id);
      const alreadyPositive = state.graph.seeds.some((seed) => seed.id === movie.id);
      if (!alreadyExcluded && !alreadyPositive && excludeSeeds.length < 3) {
        const avoidBtn = document.createElement("button");
        avoidBtn.type = "button";
        avoidBtn.className = "btn btn-ghost inspector-avoid-btn";
        avoidBtn.textContent = "− Avoid this vibe";
        avoidBtn.title = "Push recommendations away from this film's vibe";
        avoidBtn.addEventListener("click", () => addExcludeMovie(movie));
        actions.appendChild(avoidBtn);
      }
    } else {
      const centerBtn = document.createElement("button");
      centerBtn.type = "button";
      centerBtn.className = "btn btn-primary";
      centerBtn.textContent = "Make Center Sun";
      centerBtn.addEventListener("click", () =>
        centerGalaxy(movie.id, { push: true, meta: movie })
      );
      actions.appendChild(centerBtn);

      const excludeSeeds = state.graph.excludeSeeds || [];
      const alreadyExcluded = excludeSeeds.some((seed) => seed.id === movie.id);
      const isCurrentSun =
        state.graph.payload &&
        state.graph.payload.movie &&
        state.graph.payload.movie.id === movie.id;
      if (!alreadyExcluded && !isCurrentSun && excludeSeeds.length < 3) {
        const avoidBtn = document.createElement("button");
        avoidBtn.type = "button";
        avoidBtn.className = "btn btn-ghost inspector-avoid-btn";
        avoidBtn.textContent = "− Avoid this vibe";
        avoidBtn.title = "Push recommendations away from this film's vibe";
        avoidBtn.addEventListener("click", () => addExcludeMovie(movie));
        actions.appendChild(avoidBtn);
      }
    }
    const detailBtn = document.createElement("button");
    detailBtn.type = "button";
    detailBtn.className = "btn btn-ghost";
    detailBtn.textContent = "View Full Details";
    detailBtn.addEventListener("click", () => navigate(`/movie/${movie.id}`));
    actions.appendChild(detailBtn);
    box.appendChild(actions);
  } else {
    const note = document.createElement("div");
    note.className = "inspector-genre is-note";
    note.textContent = isMulti
      ? `${state.graph.seeds.length} films anchor this constellation. Hover a planet to inspect its match, or click a planet to pin it here.`
      : "This film anchors the galaxy. Hover a planet to see its story and metadata match.";
    box.appendChild(note);

    const actions = document.createElement("div");
    actions.className = "inspector-actions";
    const detailBtn = document.createElement("button");
    detailBtn.type = "button";
    detailBtn.className = "btn btn-primary";
    detailBtn.textContent = "View Full Details";
    detailBtn.addEventListener("click", () => navigate(`/movie/${movie.id}`));
    const randomBtn = document.createElement("button");
    randomBtn.type = "button";
    randomBtn.className = "btn btn-ghost";
    randomBtn.textContent = "New Random Sun";
    randomBtn.addEventListener("click", () => pickRandomAcclaimedCenter({ replace: false }));
    actions.appendChild(detailBtn);
    actions.appendChild(randomBtn);
    box.appendChild(actions);
  }
}

function inspectorBar(label, value, variant) {
  const pct = clamp(Math.round((Number(value) || 0) * 100), 0, 100);
  const wrap = document.createElement("div");
  wrap.innerHTML = `
    <div class="inspector-bar-label"><span>${label}</span><b>${pct}%</b></div>
    <div class="inspector-bar-track"><div class="inspector-bar-fill ${variant || ""}" style="width:${pct}%"></div></div>
  `;
  return wrap;
}

function whyItMatches(center, movie) {
  const traits = [];
  const centerDir = primaryName(center.director).toLowerCase();
  const movieDir = primaryName(movie.director).toLowerCase();
  if (centerDir && movieDir && centerDir === movieDir) {
    traits.push(`Same director · ${primaryName(movie.director)}`);
  }

  const centerGenres = cleanGenres(center.genre);
  const movieGenres = cleanGenres(movie.genre);
  const shared = movieGenres.filter((g) => centerGenres.includes(g));
  if (shared.length) traits.push(`Shares ${shared.slice(0, 2).join(" + ")}`);

  if (center.year && movie.year && Math.floor(center.year / 10) === Math.floor(movie.year / 10)) {
    traits.push(`Same decade · ${Math.floor(movie.year / 10) * 10}s`);
  }

  const centerCast = new Set(splitNames(center.cast, 12));
  const sharedCast = splitNames(movie.cast, 12).filter((name) => centerCast.has(name));
  if (sharedCast.length) traits.push(`Shared cast · ${sharedCast[0]}`);

  if (!traits.length) traits.push("Adjacent story vectors");
  return traits;
}

function centerGalaxy(movieId, { push = true, fromTrail = false, meta = null } = {}) {
  if (!movieId) return;
  if (meta) ensureTrailMeta(meta);

  if (fromTrail) {
    const idx = state.graph.trail.indexOf(movieId);
    if (idx >= 0) state.graph.trail = state.graph.trail.slice(0, idx + 1);
  } else if (!state.graph.trail.includes(movieId)) {
    state.graph.trail.push(movieId);
  }

  state.graph.movieId = movieId;
  state.graph.seeds = meta ? [meta] : [];
  state.graph.excludeSeeds = [];
  state.graph.pinnedId = null;
  state.graph.hoverId = null;
  resetGalaxyAddMode();
  renderSeedDock();
  if (push) history.pushState({ movieId }, "", `/recommend/${movieId}`);
  else history.replaceState({ movieId }, "", `/recommend/${movieId}`);
  loadGalaxy(movieId);
  if (window.matchMedia("(max-width: 960px)").matches) {
    els.galaxyView.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function pickRandomAcclaimedCenter({ replace = false } = {}) {
  showGraphLoading(true);
  const exclude = state.graph.movieId ? `?exclude=${state.graph.movieId}` : "";
  try {
    const res = await fetch(`/api/movies/spotlight${exclude}`);
    if (!res.ok) throw new Error("spotlight failed");
    const movie = await res.json();
    ensureTrailMeta(movie);
    if (!state.graph.trail.includes(movie.id)) state.graph.trail.push(movie.id);
    state.graph.movieId = movie.id;
    const url = `/recommend/${movie.id}`;
    if (replace) history.replaceState({}, "", url);
    else history.pushState({}, "", url);
    if (state.route.name === "galaxy") {
      state.route = { name: "galaxy", movieId: movie.id, ids: null, mode: null };
    }
    updateNav();
    updateGraphButton();
    await loadGalaxy(movie.id);
  } catch (err) {
    showGraphLoading(false);
    renderGalaxyError("Could not reach the recommender service.");
  }
}

function renderJourneyTrail() {
  const trail = state.graph.trail;
  if (!trail.length) {
    els.journeyTrail.innerHTML = "";
    return;
  }

  els.journeyTrail.innerHTML = `<span class="journey-label">Journey</span>`;
  trail.forEach((id, index) => {
    if (index > 0) {
      const arrow = document.createElement("span");
      arrow.className = "journey-arrow";
      arrow.textContent = "→";
      els.journeyTrail.appendChild(arrow);
    }
    const meta = state.graph.trailMeta.get(id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "journey-chip" + (id === state.graph.movieId ? " is-current" : "");
    btn.textContent = meta ? meta.title : `Film #${id}`;
    btn.title = meta ? `${meta.title}${meta.year ? ` (${meta.year})` : ""}` : `Film #${id}`;
    btn.addEventListener("click", () => {
      if (id === state.graph.movieId) return;
      centerGalaxy(id, { fromTrail: true, push: true });
    });
    els.journeyTrail.appendChild(btn);
  });
}

/* ------------------------------------------------------------ galaxy search */

function bindGalaxyControls() {
  els.graphRandomBtn.addEventListener("click", () => pickRandomAcclaimedCenter({ replace: false }));

  els.graphAlpha.addEventListener("input", () => {
    const value = Number(els.graphAlpha.value);
    els.graphAlphaValue.textContent = value.toFixed(2);
    state.graph.alpha = value;
    window.clearTimeout(state.graph.alphaTimer);
    state.graph.alphaTimer = window.setTimeout(() => {
      reloadGalaxy();
    }, 380);
  });

  els.graphNeighbors.addEventListener("change", () => {
    state.graph.neighbors = Number(els.graphNeighbors.value) || 12;
    reloadGalaxy();
  });

  if (els.galaxyModeToggle) {
    els.galaxyModeToggle.querySelectorAll(".galaxy-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchGalaxyMode(btn.dataset.mode));
    });
  }

  els.galaxySearchInput.addEventListener("input", () => {
    const query = els.galaxySearchInput.value.trim();
    els.galaxySearchClear.classList.toggle("hidden", !query);
    els.galaxySearchInput.setAttribute("aria-expanded", query ? "true" : "false");
    window.clearTimeout(state.graph.searchTimer);
    if (!query) {
      closeGalaxySearch();
      return;
    }
    state.graph.searchTimer = window.setTimeout(() => fetchGalaxySearch(query), 240);
  });

  els.galaxySearchInput.addEventListener("keydown", (e) => {
    if (els.galaxySearchResults.classList.contains("hidden")) {
      if (e.key === "Escape") els.galaxySearchInput.blur();
      return;
    }
    const items = state.graph.searchItems;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (items.length) setGalaxySearchActive((state.graph.searchActive + 1) % items.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (items.length) setGalaxySearchActive((state.graph.searchActive - 1 + items.length) % items.length);
    } else if (e.key === "Enter") {
      if (state.graph.searchActive >= 0 && items[state.graph.searchActive]) {
        e.preventDefault();
        chooseGalaxySearchItem(items[state.graph.searchActive]);
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      resetGalaxyAddMode();
      renderSeedDock();
      closeGalaxySearch();
      els.galaxySearchInput.blur();
    }
  });

  els.galaxySearchClear.addEventListener("click", () => {
    els.galaxySearchInput.value = "";
    els.galaxySearchClear.classList.add("hidden");
    resetGalaxyAddMode();
    renderSeedDock();
    closeGalaxySearch();
    els.galaxySearchInput.focus();
  });

  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(() => {
      window.clearTimeout(state.graph.resizeTimer);
      state.graph.resizeTimer = window.setTimeout(() => {
        if (state.graph.payload && !els.galaxyView.classList.contains("hidden")) {
          renderGalaxy(state.graph.payload);
        }
      }, 160);
    });
    observer.observe(els.galaxyCanvas);
  }

  const mq = window.matchMedia("(max-width: 960px)");
  const onBreakpoint = () => {
    if (state.graph.payload && !els.galaxyView.classList.contains("hidden")) {
      renderGalaxy(state.graph.payload);
    }
  };
  if (mq.addEventListener) mq.addEventListener("change", onBreakpoint);
  else if (mq.addListener) mq.addListener(onBreakpoint);
}

function fetchGalaxySearch(query) {
  fetch(`/api/search/suggest?q=${encodeURIComponent(query)}&limit=8`)
    .then((res) => (res.ok ? res.json() : { items: [] }))
    .then((data) => renderGalaxySearchResults(data.items || []))
    .catch(() => closeGalaxySearch());
}

function renderGalaxySearchResults(items) {
  const box = els.galaxySearchResults;
  box.innerHTML = "";
  state.graph.searchItems = items;
  state.graph.searchActive = -1;

  if (!items.length) {
    box.innerHTML = `<div class="inspector-empty" style="padding:16px 10px">No films matched that search.</div>`;
    box.classList.remove("hidden");
    return;
  }

  items.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "graph-result";
    row.id = `galaxy-opt-${index}`;
    row.setAttribute("role", "option");
    row.tabIndex = -1;

    const thumb = document.createElement("div");
    thumb.className = "graph-result-thumb";
    if (posterUrl(item.poster_path)) {
      const img = document.createElement("img");
      img.alt = "";
      img.loading = "lazy";
      img.onerror = () => {
        thumb.textContent = item.year || "—";
      };
      img.src = posterUrl(item.poster_path);
      thumb.appendChild(img);
    } else {
      thumb.textContent = item.year || "—";
    }

    const body = document.createElement("div");
    body.className = "graph-result-body";
    body.innerHTML = `
      <div class="graph-result-title">${escapeHtml(item.title)}</div>
      <div class="graph-result-meta">${escapeHtml(
        [item.year, primaryName(item.director), cleanGenres(item.genre)[0]]
          .filter(Boolean)
          .join(" · ")
      )}</div>
    `;

    const rating = document.createElement("div");
    rating.className = "graph-result-rating";
    rating.textContent = item.imdb_rating ? `★ ${Number(item.imdb_rating).toFixed(1)}` : "";

    row.appendChild(thumb);
    row.appendChild(body);
    row.appendChild(rating);

    const alreadySeed = state.graph.seeds.some((seed) => seed.id === item.id);
    if (!alreadySeed && state.graph.seeds.length < 5) {
      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = "graph-result-add";
      addBtn.textContent = "+ Add";
      addBtn.title = `Add ${item.title} to constellation`;
      addBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pushRecent(item);
        resetGalaxyAddMode();
        els.galaxySearchInput.value = "";
        els.galaxySearchClear.classList.add("hidden");
        closeGalaxySearch();
        addSeedMovie(item);
      });
      row.appendChild(addBtn);
    }

    const excludeSeeds = state.graph.excludeSeeds || [];
    const alreadyExcluded = excludeSeeds.some((seed) => seed.id === item.id);
    if (!alreadySeed && !alreadyExcluded && excludeSeeds.length < 3) {
      const avoidBtn = document.createElement("button");
      avoidBtn.type = "button";
      avoidBtn.className = "graph-result-avoid";
      avoidBtn.textContent = "− Avoid";
      avoidBtn.title = `Exclude ${item.title}'s vibe from the constellation`;
      avoidBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pushRecent(item);
        resetGalaxyAddMode();
        els.galaxySearchInput.value = "";
        els.galaxySearchClear.classList.add("hidden");
        closeGalaxySearch();
        addExcludeMovie(item);
      });
      row.appendChild(avoidBtn);
    }

    row.addEventListener("click", () => chooseGalaxySearchItem(item));
    box.appendChild(row);
  });

  box.classList.remove("hidden");
}

function setGalaxySearchActive(index) {
  state.graph.searchActive = index;
  const rows = Array.from(els.galaxySearchResults.querySelectorAll(".graph-result"));
  rows.forEach((row, i) => row.classList.toggle("is-active", i === index));
  const active = rows[index];
  if (active) {
    active.scrollIntoView({ block: "nearest" });
    els.galaxySearchInput.setAttribute("aria-activedescendant", active.id);
  }
}

function chooseGalaxySearchItem(item) {
  const append = state.graph.addMode;
  const exclude = state.graph.excludeMode;
  resetGalaxyAddMode();
  closeGalaxySearch();
  els.galaxySearchInput.value = "";
  els.galaxySearchClear.classList.add("hidden");
  pushRecent(item);
  if (exclude) {
    addExcludeMovie(item);
  } else if (append) {
    addSeedMovie(item);
  } else {
    state.graph.seeds = [item];
    state.graph.excludeSeeds = [];
    renderSeedDock();
    centerGalaxy(item.id, { push: true, meta: item });
  }
}

function closeGalaxySearch() {
  els.galaxySearchResults.classList.add("hidden");
  els.galaxySearchResults.innerHTML = "";
  state.graph.searchItems = [];
  state.graph.searchActive = -1;
  if (els.galaxySearchInput) {
    els.galaxySearchInput.setAttribute("aria-expanded", "false");
    els.galaxySearchInput.removeAttribute("aria-activedescendant");
  }
}

/* --------------------------------------------------------------- metadata */

async function initMetadata() {
  try {
    const [canonRes, langRes] = await Promise.all([
      fetch("/api/genres?canonical=true&limit=40"),
      fetch("/api/languages?limit=30"),
    ]);
    const canonData = await canonRes.json();
    const langData = await langRes.json();
    state.genres.strip = canonData.genres || [];
    state.genres.languages = langData.languages || [];
  } catch (err) {
    state.genres.strip = [];
    state.genres.languages = [];
  }

  els.genreStrip.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = "genre-pill" + (!state.browse.genre ? " is-active" : "");
  allBtn.dataset.genre = "";
  allBtn.textContent = "All Genres";
  allBtn.addEventListener("click", () => {
    state.browse.genre = "";
    state.browse.genreLabel = "";
    state.browse.page = 1;
    state.browse.mode = hasContextFilters() ? "browse" : "acclaimed";
    if (state.route.name === "genre") navigate("/");
    else {
      syncBrowseControls();
      renderModeToggle();
      loadBrowse();
    }
  });
  els.genreStrip.appendChild(allBtn);

  for (const genre of state.genres.strip) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "genre-pill" + (state.browse.genre === genre.db_name ? " is-active" : "");
    btn.dataset.genre = genre.db_name;
    btn.dataset.label = genre.name;
    btn.textContent = genre.name;
    btn.title = `${Number(genre.count).toLocaleString()} films`;
    btn.addEventListener("click", () => {
      const active = state.browse.genre === genre.db_name;
      state.browse.genre = active ? "" : genre.db_name;
      state.browse.genreLabel = active ? "" : genre.name;
      state.browse.page = 1;
      state.browse.mode = hasContextFilters() ? "browse" : "acclaimed";
      if (state.route.name === "genre") {
        if (active) navigate("/");
        else navigate(`/genres/${encodeURIComponent(genre.name)}`);
      } else {
        syncBrowseControls();
        renderModeToggle();
        loadBrowse();
      }
    });
    els.genreStrip.appendChild(btn);
  }

  for (const language of state.genres.languages) {
    const opt = document.createElement("option");
    opt.value = language.code;
    opt.textContent = `${language.code.toUpperCase()} (${Number(language.count).toLocaleString()})`;
    els.filterLanguage.appendChild(opt);
  }
}

/* ------------------------------------------------------------------- boot */

function bindGlobal() {
  window.addEventListener("popstate", handleRoute);

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeSearch();
      closeGalaxySearch();
      closeFiltersDrawer();
    }
  });
}

async function bootstrap() {
  bindHeader();
  bindSearch();
  bindBrowseControls();
  bindGalaxyControls();
  bindGlobal();

  await initMetadata();

  els.graphAlphaValue.textContent = Number(els.graphAlpha.value).toFixed(2);
  state.graph.alpha = Number(els.graphAlpha.value);
  state.graph.neighbors = Number(els.graphNeighbors.value) || 12;

  // Warm the genre showcase so genre routes and the hub open instantly.
  ensureGenreShowcase();

  handleRoute();
}

bootstrap();
