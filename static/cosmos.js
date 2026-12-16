/* ==========================================================================
   CineVault Cosmos Engine — 3D Starfield, Nebula, Warp, Energy Pulses & Tilt
   Zero-dependency drop-in visual layer; keeps all APIs and app.js untouched.
   ========================================================================== */

const SVG_NS = "http://www.w3.org/2000/svg";
const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const DEFAULT_PRIMARY = [235, 178, 72];
const DEFAULT_SECONDARY = [98, 158, 240];

const cosmos = {
  view: document.getElementById("galaxy-view"),
  stage: document.getElementById("galaxy-stage"),
  canvasWrap: document.getElementById("galaxy-canvas"),
  canvas: document.getElementById("galaxy-cosmos-canvas"),
  svg: document.getElementById("galaxy-svg"),
  nodes: document.getElementById("galaxy-nodes"),
  aura: document.getElementById("galaxy-aura"),
  shockwave: document.getElementById("galaxy-shockwave"),
  ctx: null,
  width: 0,
  height: 0,
  dpr: 1,
  rafId: null,
  running: false,
  time: 0,
  lastTs: 0,
  stars: [],
  dust: [],
  meteors: [],
  nextMeteorAt: 4.5,
  warp: 0,
  mouseX: 0,
  mouseY: 0,
  targetMouseX: 0,
  targetMouseY: 0,
  sunPos: { x: 0.16, y: 0.5 },
  primary: [...DEFAULT_PRIMARY],
  targetPrimary: [...DEFAULT_PRIMARY],
  secondary: [...DEFAULT_SECONDARY],
  targetSecondary: [...DEFAULT_SECONDARY],
  lastSunSignature: "",
  pulseRaf: null,
};

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/* ----------------------------------------------------- starfield & nebula */

function initParticles(w, h) {
  const area = Math.max(1, w * h);
  const starCount = clamp(Math.round(area / 5200), 110, 260);
  const dustCount = clamp(Math.round(area / 28000), 18, 48);

  cosmos.stars = [];
  for (let i = 0; i < starCount; i += 1) {
    const layer = i % 3; // 0 = far, 1 = mid, 2 = near
    const tintRoll = Math.random();
    const tint = tintRoll < 0.16 ? "gold" : tintRoll < 0.34 ? "blue" : "white";
    cosmos.stars.push({
      x: Math.random() * w,
      y: Math.random() * h,
      z: layer === 0 ? 0.25 : layer === 1 ? 0.6 : 1.0,
      r: layer === 0 ? 0.55 + Math.random() * 0.5 : layer === 1 ? 0.8 + Math.random() * 0.7 : 1.15 + Math.random() * 0.95,
      alpha: 0.24 + Math.random() * 0.66,
      twinkleSpeed: 0.6 + Math.random() * 2.1,
      twinklePhase: Math.random() * Math.PI * 2,
      driftX: (Math.random() - 0.5) * (layer + 1) * 2.2,
      driftY: (Math.random() - 0.5) * (layer + 1) * 1.4,
      tint,
    });
  }

  cosmos.dust = [];
  for (let i = 0; i < dustCount; i += 1) {
    cosmos.dust.push({
      x: Math.random() * w,
      y: Math.random() * h,
      r: 1.5 + Math.random() * 2.8,
      vx: 3 + Math.random() * 7,
      vy: (Math.random() - 0.5) * 4,
      alpha: 0.08 + Math.random() * 0.18,
      phase: Math.random() * Math.PI * 2,
    });
  }
}

function resizeCanvas() {
  if (!cosmos.canvas || !cosmos.canvasWrap) return;
  const rect = cosmos.canvasWrap.getBoundingClientRect();
  if (rect.width < 20 || rect.height < 20) return;
  cosmos.dpr = Math.min(window.devicePixelRatio || 1, 2);
  cosmos.width = rect.width;
  cosmos.height = rect.height;
  cosmos.canvas.width = Math.round(rect.width * cosmos.dpr);
  cosmos.canvas.height = Math.round(rect.height * cosmos.dpr);
  cosmos.ctx = cosmos.canvas.getContext("2d");
  initParticles(cosmos.width, cosmos.height);
  measureSunPosition();
  if (REDUCED_MOTION) renderFrame(0);
}

function measureSunPosition() {
  if (!cosmos.canvasWrap || !cosmos.nodes) return;
  const sun = cosmos.nodes.querySelector(".galaxy-node.sun, .galaxy-node.multi-sun");
  if (!sun) return;
  const wrapRect = cosmos.canvasWrap.getBoundingClientRect();
  if (wrapRect.width <= 0 || wrapRect.height <= 0) return;
  const sunRect = sun.getBoundingClientRect();
  const nx = clamp((sunRect.left - wrapRect.left + sunRect.width / 2) / wrapRect.width, 0.06, 0.5);
  const ny = clamp((sunRect.top - wrapRect.top + sunRect.height / 2) / wrapRect.height, 0.15, 0.85);
  cosmos.sunPos.x = nx;
  cosmos.sunPos.y = ny;

  if (cosmos.shockwave) {
    cosmos.shockwave.style.left = `${(nx * 100).toFixed(2)}%`;
    cosmos.shockwave.style.top = `${(ny * 100).toFixed(2)}%`;
  }
}

function spawnMeteor() {
  const w = cosmos.width;
  const h = cosmos.height;
  if (!w || !h) return;
  const startX = w * (0.35 + Math.random() * 0.62);
  const startY = h * (0.04 + Math.random() * 0.35);
  const angle = Math.PI * (0.68 + Math.random() * 0.18);
  const speed = 520 + Math.random() * 340;
  cosmos.meteors.push({
    x: startX,
    y: startY,
    vx: Math.cos(angle) * speed,
    vy: Math.sin(angle) * speed,
    life: 0,
    maxLife: 0.65 + Math.random() * 0.45,
    length: 70 + Math.random() * 85,
  });
}

function renderFrame(dt) {
  const ctx = cosmos.ctx;
  const w = cosmos.width;
  const h = cosmos.height;
  if (!ctx || !w || !h) return;

  cosmos.time += dt;
  cosmos.mouseX = lerp(cosmos.mouseX, cosmos.targetMouseX, Math.min(1, dt * 4.5));
  cosmos.mouseY = lerp(cosmos.mouseY, cosmos.targetMouseY, Math.min(1, dt * 4.5));
  cosmos.warp = Math.max(0, cosmos.warp - dt * 1.15);

  for (let i = 0; i < 3; i += 1) {
    cosmos.primary[i] = lerp(cosmos.primary[i], cosmos.targetPrimary[i], Math.min(1, dt * 2.2));
    cosmos.secondary[i] = lerp(cosmos.secondary[i], cosmos.targetSecondary[i], Math.min(1, dt * 2.2));
  }

  const [pr, pg, pb] = cosmos.primary.map(Math.round);
  const [sr, sg, sb] = cosmos.secondary.map(Math.round);

  ctx.save();
  ctx.scale(cosmos.dpr, cosmos.dpr);

  // 1. Deep cosmic void base
  ctx.fillStyle = "#03050a";
  ctx.fillRect(0, 0, w, h);

  const sx = cosmos.sunPos.x * w + cosmos.mouseX * -14;
  const sy = cosmos.sunPos.y * h + cosmos.mouseY * -10;
  const breathe = Math.sin(cosmos.time * 0.45) * 0.5 + 0.5;

  // 2. Volumetric nebula clouds
  const neb1X = sx + Math.sin(cosmos.time * 0.18) * 28;
  const neb1Y = sy + Math.cos(cosmos.time * 0.14) * 22;
  const g1 = ctx.createRadialGradient(neb1X, neb1Y, 10, neb1X, neb1Y, Math.max(w * 0.52, 420));
  g1.addColorStop(0, `rgba(${pr}, ${pg}, ${pb}, ${(0.18 + breathe * 0.05 + cosmos.warp * 0.08).toFixed(3)})`);
  g1.addColorStop(0.35, `rgba(${pr}, ${pg}, ${pb}, ${(0.065 + breathe * 0.02).toFixed(3)})`);
  g1.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = g1;
  ctx.fillRect(0, 0, w, h);

  const neb2X = w * 0.78 + Math.cos(cosmos.time * 0.12) * 52 + cosmos.mouseX * 22;
  const neb2Y = h * 0.22 + Math.sin(cosmos.time * 0.15) * 34 + cosmos.mouseY * 18;
  const g2 = ctx.createRadialGradient(neb2X, neb2Y, 10, neb2X, neb2Y, Math.max(w * 0.48, 380));
  g2.addColorStop(0, `rgba(${sr}, ${sg}, ${sb}, ${(0.15 + (1 - breathe) * 0.04).toFixed(3)})`);
  g2.addColorStop(0.45, `rgba(${sr}, ${sg}, ${sb}, 0.045)`);
  g2.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = g2;
  ctx.fillRect(0, 0, w, h);

  const neb3X = w * 0.64 + Math.sin(cosmos.time * 0.1) * 44 - cosmos.mouseX * 16;
  const neb3Y = h * 0.86 + Math.cos(cosmos.time * 0.13) * 26 - cosmos.mouseY * 14;
  const g3 = ctx.createRadialGradient(neb3X, neb3Y, 10, neb3X, neb3Y, Math.max(w * 0.42, 340));
  g3.addColorStop(0, "rgba(130, 86, 210, 0.11)");
  g3.addColorStop(0.5, "rgba(70, 48, 130, 0.035)");
  g3.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = g3;
  ctx.fillRect(0, 0, w, h);

  // 3. Subtle rotating solar corona rays behind the sun
  ctx.save();
  ctx.translate(sx, sy);
  ctx.rotate(cosmos.time * 0.035);
  const rayRadius = Math.min(w, h) * 0.34;
  for (let i = 0; i < 6; i += 1) {
    ctx.rotate(Math.PI / 3);
    const rg = ctx.createLinearGradient(0, 0, rayRadius, 0);
    rg.addColorStop(0, `rgba(${pr}, ${pg}, ${pb}, ${(0.08 + breathe * 0.03).toFixed(3)})`);
    rg.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.moveTo(0, -3);
    ctx.lineTo(rayRadius, -26);
    ctx.lineTo(rayRadius, 26);
    ctx.lineTo(0, 3);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // 4. Astrolabe precision ticks around the sun
  ctx.save();
  ctx.translate(sx, sy);
  ctx.strokeStyle = `rgba(${pr}, ${pg}, ${pb}, 0.12)`;
  ctx.lineWidth = 1;
  const astrolabeR = Math.min(w, h) * 0.21;
  const tickCount = 36;
  for (let i = 0; i < tickCount; i += 1) {
    const a = (i / tickCount) * Math.PI * 2 + cosmos.time * 0.015;
    if (Math.cos(a) < -0.25) continue;
    const inner = astrolabeR;
    const outer = astrolabeR + (i % 3 === 0 ? 7 : 3.5);
    ctx.beginPath();
    ctx.moveTo(Math.cos(a) * inner, Math.sin(a) * inner);
    ctx.lineTo(Math.cos(a) * outer, Math.sin(a) * outer);
    ctx.stroke();
  }
  ctx.restore();

  // 5. 3-Layer parallax stars + warp streaks
  const warpBoost = cosmos.warp * cosmos.warp;
  for (let i = 0; i < cosmos.stars.length; i += 1) {
    const st = cosmos.stars[i];
    if (!REDUCED_MOTION) {
      st.x += st.driftX * dt;
      st.y += st.driftY * dt;
      if (st.x < -12) st.x = w + 12;
      if (st.x > w + 12) st.x = -12;
      if (st.y < -12) st.y = h + 12;
      if (st.y > h + 12) st.y = -12;
    }

    const px = st.x + cosmos.mouseX * -24 * st.z;
    const py = st.y + cosmos.mouseY * -18 * st.z;
    const twinkle = 0.65 + 0.35 * Math.sin(cosmos.time * st.twinkleSpeed + st.twinklePhase);
    const a = clamp(st.alpha * twinkle, 0.08, 0.95);

    const color =
      st.tint === "gold"
        ? `rgba(${pr}, ${pg}, ${pb}, ${a.toFixed(3)})`
        : st.tint === "blue"
          ? `rgba(${sr}, ${sg}, ${sb}, ${a.toFixed(3)})`
          : `rgba(236, 242, 255, ${a.toFixed(3)})`;

    if (warpBoost > 0.02) {
      const dx = px - sx;
      const dy = py - sy;
      const dist = Math.hypot(dx, dy) || 1;
      const streak = warpBoost * (22 + st.z * 56) * clamp(dist / 260, 0.25, 1.4);
      ctx.strokeStyle = color;
      ctx.lineWidth = st.r * 0.95;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + (dx / dist) * streak, py + (dy / dist) * streak);
      ctx.stroke();
    } else {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, st.r, 0, Math.PI * 2);
      ctx.fill();
      if (st.z > 0.8 && st.r > 1.55) {
        ctx.fillStyle = `rgba(255, 255, 255, ${(a * 0.16).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(px, py, st.r * 3.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // 6. Luminous cosmic dust motes
  for (let i = 0; i < cosmos.dust.length; i += 1) {
    const d = cosmos.dust[i];
    if (!REDUCED_MOTION) {
      d.x += d.vx * dt;
      d.y += d.vy * dt + Math.sin(cosmos.time * 0.7 + d.phase) * 3.5 * dt;
      if (d.x > w + 20) d.x = -20;
      if (d.y < -20) d.y = h + 20;
      if (d.y > h + 20) d.y = -20;
    }
    const px = d.x + cosmos.mouseX * -34;
    const py = d.y + cosmos.mouseY * -24;
    const dg = ctx.createRadialGradient(px, py, 0, px, py, d.r * 2.6);
    dg.addColorStop(0, `rgba(${pr}, ${pg}, ${pb}, ${d.alpha.toFixed(3)})`);
    dg.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = dg;
    ctx.beginPath();
    ctx.arc(px, py, d.r * 2.6, 0, Math.PI * 2);
    ctx.fill();
  }

  // 7. Occasional delicate shooting stars
  if (!REDUCED_MOTION) {
    if (cosmos.time >= cosmos.nextMeteorAt) {
      spawnMeteor();
      cosmos.nextMeteorAt = cosmos.time + 6 + Math.random() * 7;
    }
    for (let i = cosmos.meteors.length - 1; i >= 0; i -= 1) {
      const m = cosmos.meteors[i];
      m.life += dt;
      m.x += m.vx * dt;
      m.y += m.vy * dt;
      if (m.life >= m.maxLife) {
        cosmos.meteors.splice(i, 1);
        continue;
      }
      const p = m.life / m.maxLife;
      const alpha = Math.sin(p * Math.PI) * 0.72;
      const speed = Math.hypot(m.vx, m.vy) || 1;
      const tx = m.x - (m.vx / speed) * m.length;
      const ty = m.y - (m.vy / speed) * m.length;
      const mg = ctx.createLinearGradient(m.x, m.y, tx, ty);
      mg.addColorStop(0, `rgba(255, 246, 224, ${alpha.toFixed(3)})`);
      mg.addColorStop(0.35, `rgba(${pr}, ${pg}, ${pb}, ${(alpha * 0.55).toFixed(3)})`);
      mg.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.strokeStyle = mg;
      ctx.lineWidth = 1.5;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(m.x, m.y);
      ctx.lineTo(tx, ty);
      ctx.stroke();
    }
  }

  ctx.restore();
}

function tick(ts) {
  if (!cosmos.running) return;
  const dt = cosmos.lastTs ? Math.min(0.05, (ts - cosmos.lastTs) / 1000) : 0.016;
  cosmos.lastTs = ts;
  renderFrame(dt);
  cosmos.rafId = window.requestAnimationFrame(tick);
}

function syncLoopState() {
  const visible =
    cosmos.view &&
    !cosmos.view.classList.contains("hidden") &&
    !document.hidden &&
    !window.matchMedia("(max-width: 960px)").matches;

  if (visible && !cosmos.running) {
    resizeCanvas();
    if (REDUCED_MOTION) {
      renderFrame(0);
      return;
    }
    cosmos.running = true;
    cosmos.lastTs = 0;
    cosmos.rafId = window.requestAnimationFrame(tick);
  } else if (!visible && cosmos.running) {
    cosmos.running = false;
    if (cosmos.rafId) window.cancelAnimationFrame(cosmos.rafId);
    cosmos.rafId = null;
  }
}

/* ------------------------------------------- adaptive palette from poster */

function setCosmicPalette(primary, secondary) {
  cosmos.targetPrimary = primary;
  cosmos.targetSecondary = secondary;
  if (cosmos.stage) {
    cosmos.stage.style.setProperty("--cosmos-accent-rgb", primary.join(", "));
    cosmos.stage.style.setProperty("--cosmos-secondary-rgb", secondary.join(", "));
  }
}

function extractPaletteFromUrl(url) {
  if (!url) {
    setCosmicPalette([...DEFAULT_PRIMARY], [...DEFAULT_SECONDARY]);
    return;
  }
  const probe = new Image();
  probe.crossOrigin = "anonymous";
  probe.onload = () => {
    try {
      const c = document.createElement("canvas");
      const size = 24;
      c.width = size;
      c.height = size;
      const g = c.getContext("2d");
      g.drawImage(probe, 0, 0, size, size);
      const data = g.getImageData(0, 0, size, size).data;

      let bestScore = -1;
      let bestRgb = [...DEFAULT_PRIMARY];
      let coolScore = -1;
      let coolRgb = [...DEFAULT_SECONDARY];

      for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const gr = data[i + 1];
        const b = data[i + 2];
        const max = Math.max(r, gr, b);
        const min = Math.min(r, gr, b);
        const lum = (max + min) / 510;
        const sat = max === min ? 0 : (max - min) / (max + min > 255 ? 510 - max - min : max + min);
        if (lum < 0.22 || lum > 0.86) continue;

        const score = sat * (1 - Math.abs(lum - 0.56));
        if (score > bestScore) {
          bestScore = score;
          bestRgb = [r, gr, b];
        }
        const coolBias = b > r ? score * 1.3 : score * 0.4;
        if (coolBias > coolScore && Math.abs(r - bestRgb[0]) + Math.abs(b - bestRgb[2]) > 75) {
          coolScore = coolBias;
          coolRgb = [r, gr, b];
        }
      }

      // Blend slightly toward cinema gold & boost luminance for dark cosmic contrast
      const boostedPrimary = [
        clamp(Math.round(lerp(bestRgb[0], 238, 0.22)), 95, 250),
        clamp(Math.round(lerp(bestRgb[1], 185, 0.22)), 85, 232),
        clamp(Math.round(lerp(bestRgb[2], 95, 0.18)), 65, 245),
      ];
      const boostedSecondary = [
        clamp(Math.round(lerp(coolRgb[0], 96, 0.3)), 70, 215),
        clamp(Math.round(lerp(coolRgb[1], 145, 0.25)), 90, 225),
        clamp(Math.round(lerp(coolRgb[2], 235, 0.3)), 135, 250),
      ];
      setCosmicPalette(boostedPrimary, boostedSecondary);
    } catch (err) {
      setCosmicPalette([...DEFAULT_PRIMARY], [...DEFAULT_SECONDARY]);
    }
  };
  probe.onerror = () => setCosmicPalette([...DEFAULT_PRIMARY], [...DEFAULT_SECONDARY]);
  probe.src = url;
}

/* ------------------------------------ warp shockwave + orbital float init */

function triggerShockwave() {
  if (REDUCED_MOTION || !cosmos.shockwave) return;
  cosmos.warp = 1.0;
  cosmos.shockwave.classList.remove("is-firing");
  void cosmos.shockwave.offsetWidth;
  cosmos.shockwave.classList.add("is-firing");
}

function decorateGalaxyNodes() {
  if (!cosmos.nodes) return;
  const planets = cosmos.nodes.querySelectorAll(".galaxy-node:not(.sun):not(.multi-sun)");
  planets.forEach((node, idx) => {
    if (!node.dataset.cosmosDecorated) {
      node.dataset.cosmosDecorated = "1";
      node.style.setProperty("--node-delay", `${Math.min(idx, 20) * 32}ms`);
      node.style.setProperty("--float-dur", `${(4.8 + (idx % 5) * 0.75).toFixed(2)}s`);
      node.style.setProperty("--float-delay", `${(-1 * (idx * 0.65)).toFixed(2)}s`);
      node.style.setProperty("--float-y", `${idx % 2 === 0 ? -5 : 5}px`);
    }
  });

  const sun = cosmos.nodes.querySelector(".galaxy-node.sun, .galaxy-node.multi-sun");
  if (sun) {
    const label = sun.getAttribute("aria-label") || "";
    const img = sun.querySelector("img");
    const sig = `${label}|${img ? img.src : ""}`;
    window.requestAnimationFrame(measureSunPosition);
    if (sig !== cosmos.lastSunSignature) {
      cosmos.lastSunSignature = sig;
      triggerShockwave();
      if (img && img.src) extractPaletteFromUrl(img.src);
      else setCosmicPalette([...DEFAULT_PRIMARY], [...DEFAULT_SECONDARY]);
    }
  }
}

/* ------------------------------------------- glowing SVG energy pulse beam */

function syncSvgEnergyPulses() {
  if (!cosmos.svg) return;
  if (cosmos.pulseRaf) window.cancelAnimationFrame(cosmos.pulseRaf);
  cosmos.pulseRaf = window.requestAnimationFrame(() => {
    const svg = cosmos.svg;
    let pulseLayer = svg.querySelector("g.cosmos-pulse-layer");
    if (!pulseLayer) {
      pulseLayer = document.createElementNS(SVG_NS, "g");
      pulseLayer.setAttribute("class", "cosmos-pulse-layer");
      pulseLayer.setAttribute("pointer-events", "none");
      svg.appendChild(pulseLayer);
    }
    pulseLayer.innerHTML = "";

    const paths = svg.querySelectorAll("path");
    paths.forEach((p) => {
      if (p.closest("g.cosmos-pulse-layer")) return;
      const stroke = p.getAttribute("stroke") || "";
      const opacity = parseFloat(p.getAttribute("stroke-opacity") || "0");
      const isGoldActive = stroke === "#f3c66f" && opacity >= 0.2;
      const isNegActive = stroke.includes("232,138,138") && opacity >= 0.08;
      if (!isGoldActive && !isNegActive) return;

      const d = p.getAttribute("d");
      if (!d) return;

      const glow = document.createElementNS(SVG_NS, "path");
      glow.setAttribute("d", d);
      glow.setAttribute("fill", "none");
      glow.setAttribute("class", isNegActive ? "cosmos-energy-glow is-neg" : "cosmos-energy-glow");
      pulseLayer.appendChild(glow);

      if (!REDUCED_MOTION) {
        const beam = document.createElementNS(SVG_NS, "path");
        beam.setAttribute("d", d);
        beam.setAttribute("fill", "none");
        beam.setAttribute("class", isNegActive ? "cosmos-energy-beam is-neg" : "cosmos-energy-beam");
        pulseLayer.appendChild(beam);
      }
    });
  });
}

/* -------------------------------------- 3D holographic card tilt & glare */

const TILT_SELECTORS =
  ".galaxy-node:not(.sun):not(.multi-sun) .planet-card, .galaxy-node.sun .sun-poster, .movie-card .poster-frame, .genre-card, .story-card, #mood-tree-stage .mood-root-card";

let activeTiltEl = null;

function resetTilt(el) {
  if (!el) return;
  el.style.removeProperty("--tilt-rx");
  el.style.removeProperty("--tilt-ry");
  el.style.removeProperty("--glare-x");
  el.style.removeProperty("--glare-y");
  el.classList.remove("is-tilting");
}

function bindGlobalTilt() {
  if (REDUCED_MOTION || window.matchMedia("(pointer: coarse)").matches) return;

  document.addEventListener(
    "pointermove",
    (e) => {
      const target = e.target instanceof Element ? e.target.closest(TILT_SELECTORS) : null;
      if (activeTiltEl && activeTiltEl !== target) {
        resetTilt(activeTiltEl);
        activeTiltEl = null;
      }
      if (!target) return;

      activeTiltEl = target;
      const rect = target.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const px = clamp((e.clientX - rect.left) / rect.width, 0, 1);
      const py = clamp((e.clientY - rect.top) / rect.height, 0, 1);
      const maxAngle = target.classList.contains("genre-card") || target.classList.contains("story-card") ? 6 : 11;
      const ry = (px - 0.5) * maxAngle * 2;
      const rx = (0.5 - py) * maxAngle * 2;

      target.style.setProperty("--tilt-rx", `${rx.toFixed(2)}deg`);
      target.style.setProperty("--tilt-ry", `${ry.toFixed(2)}deg`);
      target.style.setProperty("--glare-x", `${(px * 100).toFixed(1)}%`);
      target.style.setProperty("--glare-y", `${(py * 100).toFixed(1)}%`);
      target.classList.add("is-tilting");
    },
    { passive: true }
  );

  document.addEventListener("pointerleave", () => {
    resetTilt(activeTiltEl);
    activeTiltEl = null;
  });
}

/* ------------------------------------------------------------------- init */

function bootCosmos() {
  bindGlobalTilt();

  if (!cosmos.canvasWrap || !cosmos.canvas) return;

  cosmos.canvasWrap.addEventListener(
    "pointermove",
    (e) => {
      const rect = cosmos.canvasWrap.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      cosmos.targetMouseX = clamp(((e.clientX - rect.left) / rect.width - 0.5) * 2, -1, 1);
      cosmos.targetMouseY = clamp(((e.clientY - rect.top) / rect.height - 0.5) * 2, -1, 1);
    },
    { passive: true }
  );

  cosmos.canvasWrap.addEventListener("pointerleave", () => {
    cosmos.targetMouseX = 0;
    cosmos.targetMouseY = 0;
  });

  if (cosmos.nodes) {
    const nodeObserver = new MutationObserver(() => {
      decorateGalaxyNodes();
      syncSvgEnergyPulses();
    });
    nodeObserver.observe(cosmos.nodes, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["class"],
    });
  }

  if (cosmos.svg) {
    const svgObserver = new MutationObserver(() => {
      syncSvgEnergyPulses();
    });
    svgObserver.observe(cosmos.svg, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["stroke", "stroke-opacity"],
    });
  }

  if (cosmos.view) {
    const viewObserver = new MutationObserver(syncLoopState);
    viewObserver.observe(cosmos.view, { attributes: true, attributeFilter: ["class"] });
  }

  if ("ResizeObserver" in window) {
    const ro = new ResizeObserver(() => {
      if (cosmos.running || (cosmos.view && !cosmos.view.classList.contains("hidden"))) {
        resizeCanvas();
      }
    });
    ro.observe(cosmos.canvasWrap);
  }

  document.addEventListener("visibilitychange", syncLoopState);
  window.addEventListener("resize", syncLoopState);

  decorateGalaxyNodes();
  syncLoopState();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootCosmos);
} else {
  bootCosmos();
}