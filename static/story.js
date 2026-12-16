const TMDB_POSTER_BASE = "https://image.tmdb.org/t/p/w500";

const SAMPLES = [
  "مردی که حافظه‌اش را از دست داده و برای پیدا کردن قاتل همسرش روی بدنش یادداشت می‌گذارد",
  "یه فیلم علمی تخیلی مثل Interstellar بعد از ۲۰۱۰ که ترسناک نباشه و حس تنهایی داشته باشه",
  "A bank robbery that spirals completely out of control, tense 1970s vibe, not comedy",
  "یه فیلم معمایی کره‌ای ناشناخته با پایان غافلگیرکننده",
];

const DEFAULT_ORBIT_ICON = `
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
    <circle cx="12" cy="12" r="2.3"></circle>
    <ellipse cx="12" cy="12" rx="8.4" ry="3.5" transform="rotate(-27 12 12)"></ellipse>
    <ellipse cx="12" cy="12" rx="8.4" ry="3.5" transform="rotate(47 12 12)"></ellipse>
  </svg>`;

const EMPTY_HTML = `
  <div class="story-empty-orb" aria-hidden="true"></div>
  <p class="story-empty-title">The archive is listening.</p>
  <p class="story-empty-copy">
    Describe a half-remembered scene, a plot, or a feeling. Persian and English both work —
    constraints become editable chips you can switch off.
  </p>`;

const state = {
  built: false,
  container: null,
  els: {},
  api: {},
  requestSeq: 0,
  loading: false,
  disabled: new Set(),
  lastResult: null,
  hasSearched: false,
  hintTimer: null,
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

function posterUrl(posterPath) {
  if (!posterPath) return null;
  const clean = String(posterPath).startsWith("/") ? String(posterPath) : `/${posterPath}`;
  return `${TMDB_POSTER_BASE}${clean}`;
}

function primaryName(value) {
  if (!value) return "";
  return String(value)
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)[0] || "";
}

function formatRuntime(minutes) {
  const mins = Number(minutes);
  if (!mins || mins <= 0) return "";
  const hours = Math.floor(mins / 60);
  const rest = Math.round(mins % 60);
  if (hours <= 0) return `${rest}m`;
  if (rest === 0) return `${hours}h`;
  return `${hours}h ${rest}m`;
}

function buildStoryMarkup() {
  return `
  <div class="story-shell">
    <header class="story-hero">
      <p class="story-eyebrow"><span aria-hidden="true"></span>Story search · Local Qwen3</p>
      <h1 class="story-title">Describe a story,<br /><em>mood, or memory.</em></h1>
      <p class="story-lede">
        Write in Persian or English — a half-remembered plot, a feeling, a film you wish existed.
        CineVault reads between the lines and searches 364,000 films entirely on your machine.
      </p>
    </header>

    <div class="story-composer">
      <div class="story-composer-frame">
        <div class="story-composer-head">
          <label class="story-label" for="story-prompt">Your story prompt</label>
          <span class="story-dir-note">فارسی / English · RTL &amp; LTR</span>
        </div>
        <textarea
          id="story-prompt"
          class="story-textarea"
          dir="auto"
          maxlength="1000"
          rows="4"
          placeholder="A man who lost his memory keeps notes on his body… / مردی که حافظه‌اش را از دست داده…"
          aria-describedby="story-counter-note"
        ></textarea>
        <div class="story-composer-meta">
          <span class="story-counter" id="story-counter-note"><span id="story-count">0</span> / 1000</span>
          <span class="story-shortcut"><kbd>Ctrl</kbd><span>+</span><kbd>Enter</kbd><span>to search</span></span>
        </div>
      </div>
      <div class="story-actions">
        <button type="button" class="story-btn story-btn-clear" id="story-clear">Clear</button>
        <button type="button" class="story-btn story-btn-find" id="story-submit">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true">
            <circle cx="11" cy="11" r="6.5"></circle>
            <line x1="20" y1="20" x2="15.7" y2="15.7"></line>
          </svg>
          <span>Find Films</span>
        </button>
      </div>
    </div>

    <div class="story-samples">
      <p class="story-samples-label">Try a story</p>
      <div class="story-sample-grid" id="story-sample-grid"></div>
    </div>

    <div class="story-status-row hidden" id="story-status-row">
      <div class="story-chips-wrap" id="story-chips-wrap">
        <span class="story-chips-label">Read as</span>
        <div class="story-chips" id="story-chips"></div>
        <button type="button" class="story-reset-chips hidden" id="story-reset-chips">Reset</button>
      </div>
      <div class="story-timing hidden" id="story-timing"></div>
    </div>

    <div class="story-loader hidden" id="story-loader" role="status">
      <div class="story-pulse" aria-hidden="true">
        <span class="story-pulse-ring story-pulse-ring--outer"></span>
        <span class="story-pulse-ring story-pulse-ring--mid"></span>
        <span class="story-pulse-ring story-pulse-ring--inner"></span>
        <span class="story-pulse-core"></span>
      </div>
      <p class="story-loader-title">Reading your story\u2026</p>
      <p class="story-loader-hint hidden" id="story-loader-hint">Loading local Qwen3 model on first search\u2026</p>
    </div>

    <div class="story-error hidden" id="story-error" role="alert"></div>

    <div class="story-empty" id="story-empty">${EMPTY_HTML}</div>
    <section class="story-results" id="story-results" aria-live="polite"></section>
  </div>`;
}

function updateCounter() {
  const els = state.els;
  if (!els.textarea || !els.count) return;
  const length = els.textarea.value.length;
  els.count.textContent = String(length);
  if (els.counter) els.counter.classList.toggle("is-near-limit", length > 900);
}

function sampleMarkup() {
  return SAMPLES.map(
    (sample, index) => `
    <button type="button" class="story-sample" data-sample-index="${index}">
      <span class="story-sample-num">0${index + 1}</span>
      <span class="story-sample-text" dir="auto">${escapeHtml(sample)}</span>
    </button>`
  ).join("");
}

function build(container, api) {
  state.container = container;
  state.api = api || {};
  container.innerHTML = buildStoryMarkup();

  const els = {
    textarea: container.querySelector("#story-prompt"),
    count: container.querySelector("#story-count"),
    counter: container.querySelector("#story-counter-note"),
    clearBtn: container.querySelector("#story-clear"),
    submitBtn: container.querySelector("#story-submit"),
    sampleGrid: container.querySelector("#story-sample-grid"),
    statusRow: container.querySelector("#story-status-row"),
    chipsWrap: container.querySelector("#story-chips-wrap"),
    chips: container.querySelector("#story-chips"),
    resetChips: container.querySelector("#story-reset-chips"),
    timing: container.querySelector("#story-timing"),
    loader: container.querySelector("#story-loader"),
    loaderHint: container.querySelector("#story-loader-hint"),
    error: container.querySelector("#story-error"),
    empty: container.querySelector("#story-empty"),
    results: container.querySelector("#story-results"),
  };
  state.els = els;

  els.sampleGrid.innerHTML = sampleMarkup();
  els.empty.innerHTML = EMPTY_HTML;

  els.textarea.addEventListener("input", updateCounter);
  els.textarea.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      submitStory();
    }
  });
  els.submitBtn.addEventListener("click", () => submitStory());
  els.clearBtn.addEventListener("click", clearStory);
  els.sampleGrid.addEventListener("click", (event) => {
    const button = event.target.closest("[data-sample-index]");
    if (!button) return;
    const sample = SAMPLES[Number(button.dataset.sampleIndex)];
    if (!sample) return;
    els.textarea.value = sample;
    updateCounter();
    submitStory();
  });
  els.chips.addEventListener("click", (event) => {
    const removeBtn = event.target.closest(".story-chip-x");
    if (!removeBtn) return;
    const key = removeBtn.dataset.chipKey;
    if (!key) return;
    state.disabled.add(key);
    submitStory();
  });
  els.resetChips.addEventListener("click", () => {
    state.disabled.clear();
    if (els.textarea.value.trim()) submitStory();
    else renderChips(state.lastResult?.parsed?.chips || []);
  });
  els.results.addEventListener("click", (event) => {
    const orbitBtn = event.target.closest(".story-orbit-btn");
    if (orbitBtn) {
      event.preventDefault();
      event.stopPropagation();
      const id = orbitBtn.dataset.orbitId;
      if (id && state.api && typeof state.api.navigate === "function") {
        state.api.navigate(`/recommend/${id}`);
      }
      return;
    }
    const card = event.target.closest(".story-card");
    if (card && card.dataset.id) {
      if (state.api && typeof state.api.navigate === "function") {
        state.api.navigate(`/movie/${card.dataset.id}`);
      }
    }
  });
  els.results.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const card = event.target.closest(".story-card");
    if (!card || event.target !== card) return;
    event.preventDefault();
    if (state.api && typeof state.api.navigate === "function") {
      state.api.navigate(`/movie/${card.dataset.id}`);
    }
  });

  container.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      submitStory();
    }
  });
}

function clearLoaderTimer() {
  if (state.hintTimer) {
    window.clearTimeout(state.hintTimer);
    state.hintTimer = null;
  }
}

function finishLoading(seq) {
  if (seq !== state.requestSeq) return;
  state.loading = false;
  clearLoaderTimer();
  const els = state.els;
  els.loader.classList.add("hidden");
  els.loaderHint.classList.add("hidden");
  els.results.classList.remove("is-loading");
  els.error.classList.add("hidden");
}

function showError(message) {
  const els = state.els;
  if (!els.error) return;
  els.error.textContent = message || "Story search failed.";
  els.error.classList.remove("hidden");
  els.empty.classList.add("hidden");
}

async function submitStory() {
  const els = state.els;
  if (!els.textarea) return;
  const prompt = els.textarea.value.trim();
  if (!prompt) {
    showError("Write a story prompt first — a plot, a mood, or a film you loved.");
    els.textarea.focus();
    return;
  }

  const seq = ++state.requestSeq;
  const firstSearch = !state.hasSearched;
  state.hasSearched = true;
  state.loading = true;

  els.error.classList.add("hidden");
  els.empty.classList.add("hidden");
  els.loader.classList.remove("hidden");
  els.loaderHint.classList.add("hidden");
  els.results.classList.add("is-loading");
  els.submitBtn.classList.add("is-busy");
  els.submitBtn.setAttribute("aria-busy", "true");

  clearLoaderTimer();
  if (firstSearch) {
    state.hintTimer = window.setTimeout(() => {
      if (seq === state.requestSeq && state.loading) {
        els.loaderHint.classList.remove("hidden");
      }
    }, 1500);
  }

  let response = null;
  let payload = null;
  try {
    response = await fetch("/api/recommend/story", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        limit: 16,
        disabled_constraints: Array.from(state.disabled),
      }),
    });
    try {
      payload = await response.json();
    } catch (err) {
      payload = null;
    }
  } catch (err) {
    if (seq !== state.requestSeq) return;
    finishLoading(seq);
    els.submitBtn.classList.remove("is-busy");
    els.submitBtn.removeAttribute("aria-busy");
    showError("Could not reach the story search server. Make sure the local app is running.");
    return;
  }

  if (seq !== state.requestSeq) return;
  els.submitBtn.classList.remove("is-busy");
  els.submitBtn.removeAttribute("aria-busy");

  if (!response || !response.ok) {
    finishLoading(seq);
    const detail = payload && (payload.detail || payload.message);
    let message = "Story search failed.";
    if (typeof detail === "string" && detail.trim()) {
      message = detail;
    } else if (response && response.status === 503) {
      message = "The local Qwen3 story model is not available right now.";
    }
    showError(message);
    return;
  }

  state.lastResult = payload;
  finishLoading(seq);
  const parsed = payload.parsed || {};
  renderChips(parsed.chips || []);
  renderTiming(payload.timing_ms || {}, (payload.items || []).length);
  renderResults(payload.items || []);
}

function renderChips(chips) {
  const els = state.els;
  if (!els.chips) return;
  const hasChips = chips.length > 0;
  if (!hasChips) {
    els.chips.innerHTML = "";
    els.chipsWrap.classList.add("hidden");
  } else {
    els.chipsWrap.classList.remove("hidden");
    els.chips.innerHTML = chips
      .map((chip) => {
        const key = String(chip.key || "");
        const type = String(chip.type || "story").replace(/[^a-z]/g, "") || "story";
        const label = escapeHtml(chip.label || key);
        const disabled = Boolean(chip.disabled) || state.disabled.has(key);
        if (disabled) {
          return `
          <span class="story-chip story-chip--${type} is-disabled" aria-disabled="true" title="Constraint switched off">
            <span class="story-chip-label">${label}</span>
            <span class="story-chip-off" aria-hidden="true">&times;</span>
          </span>`;
        }
        return `
        <span class="story-chip story-chip--${type}">
          <span class="story-chip-label">${label}</span>
          <button
            type="button"
            class="story-chip-x"
            data-chip-key="${escapeHtml(key)}"
            aria-label="Remove constraint ${escapeHtml(chip.label || key)}"
            title="Remove constraint"
          >&times;</button>
        </span>`;
      })
      .join("");
  }
  els.statusRow.classList.remove("hidden");
  const anyDisabled = chips.some((chip) => chip.disabled || state.disabled.has(String(chip.key || "")));
  els.resetChips.classList.toggle("hidden", !(anyDisabled || state.disabled.size > 0));
}

function renderTiming(timing, count) {
  const els = state.els;
  if (!els.timing) return;
  const total = Number(timing.total);
  if (!Number.isFinite(total)) {
    els.timing.classList.add("hidden");
    return;
  }
  const parts = [`${Math.round(total)} ms`, `${count} ${count === 1 ? "match" : "matches"}`];
  const detail = [
    `parse ${Math.round(Number(timing.parse) || 0)} ms`,
    `encode ${Math.round(Number(timing.encode) || 0)} ms`,
    `retrieve ${Math.round(Number(timing.retrieve) || 0)} ms`,
  ].join(" · ");
  els.timing.innerHTML = `
    <span class="story-timing-dot" aria-hidden="true"></span>
    <span>${escapeHtml(parts[0])}</span>
    <span class="story-timing-sep" aria-hidden="true">·</span>
    <span>${escapeHtml(parts[1])}</span>`;
  els.timing.title = detail;
  els.timing.classList.remove("hidden");
}

function appendPoster(wrapper, item) {
  const api = state.api || {};
  let node = null;
  if (typeof api.makePosterImage === "function") {
    try {
      node = api.makePosterImage(item, {
        className: "story-poster-img",
        lazy: true,
        variant: "grid",
      });
    } catch (err) {
      node = null;
    }
  }
  if (!node) {
    const url = posterUrl(item.poster_path);
    if (url) {
      node = document.createElement("img");
      node.className = "story-poster-img";
      node.loading = "lazy";
      node.alt = `${item.title || "Film"} poster`;
      node.onerror = () => {
        const fallback = document.createElement("div");
        fallback.className = "story-poster-fallback";
        fallback.innerHTML = `<span>${escapeHtml(item.year || "")}</span><strong>${escapeHtml(item.title || "Untitled")}</strong>`;
        node.replaceWith(fallback);
      };
      node.src = url;
    } else {
      node = document.createElement("div");
      node.className = "story-poster-fallback";
      node.innerHTML = `<span>${escapeHtml(item.year || "")}</span><strong>${escapeHtml(item.title || "Untitled")}</strong>`;
    }
  }
  wrapper.appendChild(node);
}

function cardMarkup(item, index, topScore, orbitIcon) {
  const title = escapeHtml(item.title || "Untitled");
  const year = item.year ? escapeHtml(item.year) : "";
  const runtime = formatRuntime(item.duration);
  const director = primaryName(item.director);
  const ratingNumber = Number(item.imdb_rating);
  const rating = Number.isFinite(ratingNumber) && ratingNumber > 0 ? ratingNumber.toFixed(1) : "";
  const overview = item.overview
    ? escapeHtml(String(item.overview).trim())
    : "No overview is on file for this film.";
  const reasons = (Array.isArray(item.match_reasons) ? item.match_reasons : [])
    .slice(0, 4)
    .map((reason) => `<span class="story-reason">${escapeHtml(reason)}</span>`)
    .join("");

  const score = Number(item.score) || 0;
  const sim = Math.max(Number(item.story_sim) || 0, Number(item.anchor_sim) || 0);
  const relative = topScore > 0 ? score / topScore : sim;
  const matchPercent = Math.max(35, Math.min(99, Math.round(relative * 100)));

  const metaBits = [];
  if (year) metaBits.push(`<span>${year}</span>`);
  if (runtime) metaBits.push(`<span>${escapeHtml(runtime)}</span>`);
  if (rating) {
    metaBits.push(
      `<span class="story-rating"><span class="story-star" aria-hidden="true">\u2605</span>${escapeHtml(rating)}</span>`
    );
  }

  return `
  <article
    class="story-card"
    data-index="${index}"
    data-id="${escapeHtml(item.id)}"
    tabindex="0"
    role="link"
    aria-label="${title} — open film details"
  >
    <div class="story-card-poster">
      <span class="story-match-badge">${matchPercent}%</span>
      <span class="story-rank" aria-hidden="true">#${String(index + 1).padStart(2, "0")}</span>
    </div>
    <div class="story-card-body">
      <div class="story-card-meta">${metaBits.join('<span class="story-meta-sep" aria-hidden="true">·</span>')}</div>
      <h3 class="story-card-title" dir="auto">${title}</h3>
      <p class="story-card-director">${
        director ? `Directed by <span>${escapeHtml(director)}</span>` : "Director unknown"
      }</p>
      <p class="story-card-overview" dir="auto">${overview}</p>
      ${reasons ? `<div class="story-reasons">${reasons}</div>` : ""}
      <div class="story-card-foot">
        <span class="story-card-cta">Open film <span aria-hidden="true">\u2192</span></span>
        <button
          type="button"
          class="story-orbit-btn"
          data-orbit-id="${escapeHtml(item.id)}"
          title="Open in Galaxy"
          aria-label="Open ${title} in Galaxy"
        >${orbitIcon}</button>
      </div>
    </div>
  </article>`;
}

function renderResults(items) {
  const els = state.els;
  if (!els.results) return;
  if (!items.length) {
    els.empty.classList.remove("hidden");
    els.empty.innerHTML = `
      <div class="story-empty-orb" aria-hidden="true"></div>
      <p class="story-empty-title">No films matched that reading.</p>
      <p class="story-empty-copy">Try removing a chip, widening the story, or turning off a constraint above.</p>`;
    els.results.innerHTML = "";
    return;
  }
  els.empty.classList.add("hidden");
  const orbitIcon = (state.api && state.api.ORBIT_ICON) || DEFAULT_ORBIT_ICON;
  const scores = items.map((item) => Number(item.score) || 0);
  const topScore = Math.max(1e-6, ...scores);

  els.results.innerHTML = `
    <header class="story-results-head">
      <p class="story-results-eyebrow"><span aria-hidden="true"></span>Sorted by story resonance</p>
      <h2 class="story-results-title">${items.length} films that feel like your story</h2>
    </header>
    <div class="story-grid">
      ${items.map((item, index) => cardMarkup(item, index, topScore, orbitIcon)).join("")}
    </div>`;

  const cards = els.results.querySelectorAll(".story-card");
  cards.forEach((card, index) => {
    const posterWrap = card.querySelector(".story-card-poster");
    const item = items[index];
    if (posterWrap && item) appendPoster(posterWrap, item);
  });
}

function clearStory() {
  const els = state.els;
  if (!els.textarea) return;
  state.requestSeq += 1;
  state.loading = false;
  clearLoaderTimer();
  state.disabled.clear();
  state.lastResult = null;
  els.textarea.value = "";
  updateCounter();
  els.loader.classList.add("hidden");
  els.loaderHint.classList.add("hidden");
  els.error.classList.add("hidden");
  els.results.classList.remove("is-loading");
  els.results.innerHTML = "";
  els.chips.innerHTML = "";
  els.chipsWrap.classList.add("hidden");
  els.resetChips.classList.add("hidden");
  els.timing.classList.add("hidden");
  els.statusRow.classList.add("hidden");
  els.submitBtn.classList.remove("is-busy");
  els.submitBtn.removeAttribute("aria-busy");
  els.empty.innerHTML = EMPTY_HTML;
  els.empty.classList.remove("hidden");
  els.textarea.focus();
}

export function mountStoryView(container, api = {}) {
  if (!container) return;
  state.api = api || {};
  if (!state.built || state.container !== container) {
    state.built = true;
    build(container, state.api);
  }
}
