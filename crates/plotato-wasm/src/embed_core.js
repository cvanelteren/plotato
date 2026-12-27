window.__plotatoInitEmbed = window.__plotatoInitEmbed || function (rootId) {
  let root = null;
  let dataEl = null;
  if (typeof rootId === "string") {
    root = document.getElementById(rootId);
    dataEl = document.getElementById(rootId + "-data") || (root && root.querySelector ? root.querySelector('script[type="application/json"]') : null);
  } else if (rootId && typeof rootId === "object") {
    root = rootId;
    dataEl = root.querySelector ? root.querySelector('script[type="application/json"]') : null;
  }
  if (!root || !dataEl) return null;
  if (root.dataset && root.dataset.plotatoEmbedInit === "1") {
    return typeof root.__plotatoDispose === "function" ? root.__plotatoDispose : null;
  }
  if (root.dataset) root.dataset.plotatoEmbedInit = "1";
  const disposers = [];
  const disposedFlag = { value: false };
  let meta;
  try { meta = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return null; }

  const stage = root.querySelector('[data-mp-stage="1"]');
  const svg = stage ? stage.querySelector('svg[data-mp-svg="1"]') : null;
  const statusEl = root.querySelector('[data-mp-status="1"]');
  const tooltip = root.querySelector('[data-mp-tooltip="1"]');
  const xhairV = root.querySelector('[data-mp-xhair-v="1"]');
  const xhairH = root.querySelector('[data-mp-xhair-h="1"]');
  const snapDot = root.querySelector('[data-mp-snap-dot="1"]');
  const zoomBox = root.querySelector('[data-mp-zoom-box="1"]');
  if (!stage || !svg) return;

  const figW = meta.figure_width_pt || 1;
  const figH = meta.figure_height_pt || 1;
  const isCoarsePointer = typeof window !== "undefined" && window.matchMedia && window.matchMedia("(pointer: coarse)").matches;

  let crosshairEnabled = true;
  let boxZoomMode = false;
  let boxSelectMode = false;
  let lassoMode = false;
  let linkedBrushEnabled = !!meta.linked_brush;
  let brushUnselectedAlpha = 0.2;
  let brushHighlightColor = null;
  let controlsHandle = null;
  let activeSelection = null;
  let pointerInside = false;
  let lastActive2dId = null;
  const hiddenSeries = new Set(); // "axId:seriesIdx"

  // Collect all 2D/3D axes (main axes + attached panels + nested insets)
  const all2dAxes = [];
  const all3dAxes = [];
  function collectAxes(ax) {
    if (ax.is_3d) all3dAxes.push(ax); else all2dAxes.push(ax);
    for (const p of (ax.panels || [])) collectAxes(p);
    for (const ins of (ax.insets || [])) collectAxes(ins);
  }
  for (const ax of (meta.axes || [])) collectAxes(ax);

  let defaultHint = statusEl ? statusEl.textContent : "";
  if (isCoarsePointer) {
    const has2d = all2dAxes.length > 0;
    const has3d = all3dAxes.length > 0;
    if (has2d && has3d) {
      defaultHint = "Pinch: zoom · Drag: pan/orbit · Tap: inspect · Double-tap: reset";
    } else if (has3d) {
      defaultHint = "Drag: orbit 3D · Pinch: zoom · Double-tap: reset";
    } else if (has2d) {
      defaultHint = "Pinch: zoom · Drag: pan · Tap: inspect · Double-tap: reset";
    }
    if (statusEl && defaultHint) statusEl.textContent = defaultHint;
  }

  // Adaptive host theme: probe the nearest opaque host background luminance and expose it as
  // data-plotato-host-theme="dark"|"light" so the scoped CSS can switch chrome/toolbar inks,
  // even inside custom dark apps without standard theme class names. Re-checks on live theme
  // toggles (class / data-theme / data-jp-theme-light / style changes) and OS scheme changes.
  const adaptiveTheme = !!(meta.adaptive_theme && root.getAttribute && root.getAttribute("data-adaptive") === "1");
  function parseCssRgba(str) {
    const m = /rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,\s/]+([\d.]+%?))?\s*\)/i.exec(str || "");
    if (!m) return null;
    let a = 1;
    if (m[4] !== undefined) a = m[4].endsWith("%") ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
    return { r: +m[1] / 255, g: +m[2] / 255, b: +m[3] / 255, a: a };
  }
  function relLuminance(c) {
    const lin = function(v) { return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b);
  }
  function hostParent(el) {
    if (el.parentElement) return el.parentElement;
    const rn = el.getRootNode ? el.getRootNode() : null;
    return rn && rn.host ? rn.host : null;
  }
  function detectHostTheme() {
    if (!adaptiveTheme || typeof getComputedStyle !== "function") return;
    let el = hostParent(root);
    let mode = null;
    while (el && el.nodeType === 1) {
      const bg = parseCssRgba(getComputedStyle(el).backgroundColor);
      if (bg && bg.a > 0.5) {
        mode = relLuminance(bg) < 0.18 ? "dark" : "light";
        break;
      }
      el = hostParent(el);
    }
    if (!mode) {
      // No painted host background: the visible canvas follows the user agent scheme, so a
      // dark OS preference wins over unpainted light hints; otherwise light inherited text
      // implies a dark UI, and dark text is left to the CSS rules.
      const prefersDark = !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
      const fg = parseCssRgba(getComputedStyle(root).color);
      if (prefersDark) mode = "dark";
      else if (fg && fg.a > 0.5 && relLuminance(fg) > 0.5) mode = "dark";
    }
    if (mode) root.setAttribute("data-plotato-host-theme", mode);
    else root.removeAttribute("data-plotato-host-theme");
  }
  // Adaptive classes for regenerated ticks come from per-axis metadata decided by the same
  // policy as the static SVG (never for insets, inward ticks, interior spines, or explicit
  // colors), so static and dynamic ticks always agree.
  function tickChromeClass(flag, kind) {
    if (!adaptiveTheme || !flag) return null;
    return kind === "stroke" ? "plt-chrome-stroke" : "plt-chrome-text";
  }
  if (adaptiveTheme) {
    let themeRaf = 0;
    let themeMo = null;
    // Auto-disposal on removal applies only to embeds that were attached at some point, so an
    // embed rendered into a detached container is kept until it is mounted.
    let wasConnected = !!root.isConnected;
    const observed = typeof WeakSet === "function" ? new WeakSet() : null;
    const themeAttrs = ["class", "style", "data-theme", "data-bs-theme", "data-color-mode", "data-jp-theme-light", "data-vscode-theme-kind"];
    // Observe the whole host ancestor chain (crossing shadow roots) up to the document element, so toggling
    // any containing element's theme class/style updates the probe immediately. Each ancestor's children
    // are observed too (and any shadow root on the way), so removing the embed or any containing subtree
    // fires the callback at once and releases every registration without a later event.
    const observeNode = function(node, opts) {
      if (!node || (observed && observed.has(node))) return;
      try { themeMo.observe(node, opts); } catch (_) {}
      if (observed) observed.add(node);
    };
    const observeAncestors = function() {
      if (!themeMo) return;
      let node = root;
      while (node) {
        const parent = node.parentNode;
        if (!parent) break;
        if (parent.nodeType === 1) {
          observeNode(parent, { attributes: true, attributeFilter: themeAttrs, childList: true });
          node = parent;
        } else if (parent.nodeType === 11) {
          observeNode(parent, { childList: true });
          if (!parent.host) break;
          node = parent.host;
          observeNode(node, { attributes: true, attributeFilter: themeAttrs });
        } else {
          // Document node: watching its children catches removal of the document element.
          observeNode(parent, { childList: true });
          break;
        }
      }
    };
    const runThemeCheck = function() {
      themeRaf = 0;
      if (disposedFlag.value) return;
      if (root.isConnected) wasConnected = true;
      else if (wasConnected) {
        // Host removed the embed without calling dispose(): release all registrations.
        if (typeof root.__plotatoDispose === "function") root.__plotatoDispose();
        return;
      }
      observeAncestors();
      detectHostTheme();
    };
    const scheduleThemeCheck = function() {
      if (!root.isConnected) { runThemeCheck(); return; }
      wasConnected = true;
      if (themeRaf) return;
      const raf = window.requestAnimationFrame || function(cb) { return setTimeout(cb, 16); };
      themeRaf = raf(runThemeCheck);
    };
    if (typeof MutationObserver === "function") {
      themeMo = new MutationObserver(scheduleThemeCheck);
      if (document.documentElement) {
        observeNode(document.documentElement, { attributes: true, attributeFilter: themeAttrs, childList: true });
      }
      observeAncestors();
      disposers.push(function() { if (themeMo) { themeMo.disconnect(); themeMo = null; } });
    }
    if (window.matchMedia) {
      const mql = window.matchMedia("(prefers-color-scheme: dark)");
      if (mql && mql.addEventListener) {
        mql.addEventListener("change", scheduleThemeCheck);
        disposers.push(function() { mql.removeEventListener("change", scheduleThemeCheck); });
      }
    }
    detectHostTheme();
    // The host element's background may only be styled after insertion (e.g. widget mounts).
    const lateCheck = setTimeout(function() { if (!disposedFlag.value) runThemeCheck(); }, 60);
    disposers.push(function() { clearTimeout(lateCheck); });
  }

  // Per-2D-axes zoom/pan state: svg' = t + z * svg0
  const view2d = new Map();
  const axes2dById = new Map();
  for (const ax of all2dAxes) {
    view2d.set(ax.axes_id, { zx: 1, zy: 1, tx: 0, ty: 0 });
    axes2dById.set(ax.axes_id, ax);
  }

  function dispatchPlotatoEvent(name, detail, cancelable) {
    if (typeof CustomEvent !== "function" || !root || !root.dispatchEvent) return null;
    try {
      const ev = new CustomEvent(name, {
        detail: detail,
        bubbles: true,
        composed: true,
        cancelable: !!cancelable
      });
      root.dispatchEvent(ev);
      return ev;
    } catch (_) {
      return null;
    }
  }

  function current2dDataBounds(ax) {
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const pb = ax.plot_box;
    const p0 = svg0ToData(ax, (pb.x - v.tx) / v.zx, (pb.y + pb.height - v.ty) / v.zy);
    const p1 = svg0ToData(ax, (pb.x + pb.width - v.tx) / v.zx, (pb.y - v.ty) / v.zy);
    return { xlim: [p0.x, p1.x], ylim: [p0.y, p1.y], zx: v.zx, zy: v.zy };
  }

  function emit2dZoom(ax, isReset) {
    if (!ax) return;
    const b = current2dDataBounds(ax);
    const detail = {
      container_id: meta.container_id,
      axes_id: ax.axes_id,
      xlim: b.xlim,
      ylim: b.ylim,
      zx: b.zx,
      zy: b.zy,
      reset: !!isReset
    };
    if (ax.projection === "geo" && ax.geo) {
      const gb = geoVisibleBounds(ax, b);
      if (gb) {
        detail.lonlim = gb.lonlim;
        detail.latlim = gb.latlim;
      }
    }
    dispatchPlotatoEvent("plotato:zoom", detail);
  }

  const ROB_X = [1.0, 0.9986, 0.9954, 0.99, 0.9822, 0.973, 0.96, 0.9427, 0.9216, 0.8962, 0.8679, 0.835, 0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322];
  const ROB_Y = [0.0, 0.062, 0.124, 0.186, 0.248, 0.31, 0.372, 0.434, 0.4958, 0.5571, 0.6176, 0.6769, 0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0];
  function normLon180(lon) {
    if (!Number.isFinite(lon)) return 0;
    let v = ((lon + 180) % 360 + 360) % 360 - 180;
    if (v === -180 && lon > 0) v = 180;
    return v;
  }
  function robInterp(tbl, absLat) {
    const clamped = Math.min(90, Math.max(0, absLat));
    const idxF = clamped / 5;
    const i = Math.min(17, Math.floor(idxF));
    const t = idxF - i;
    return tbl[i] + t * (tbl[i + 1] - tbl[i]);
  }
  function geoUnproject(geo, x, y) {
    if (!geo || !Number.isFinite(x) || !Number.isFinite(y)) return null;
    const p = geo.projection_name || "robinson";
    const cLon = Number.isFinite(geo.center_lon) ? geo.center_lon : 0;
    const cLat = Number.isFinite(geo.center_lat) ? geo.center_lat : 0;
    const RAD2DEG = 180 / Math.PI;
    let lon = null, lat = null, ownCenter = false;
    if (p === "plate_carree") {
      if (Math.abs(x) <= 180.001 && Math.abs(y) <= 90.001) {
        lon = normLon180(x);
        lat = Math.min(90, Math.max(-90, y));
      }
    } else if (p === "mercator") {
      if (Math.abs(x) <= Math.PI + 1e-6) {
        lat = (2 * Math.atan(Math.exp(y)) - Math.PI / 2) * RAD2DEG;
        if (Math.abs(lat) <= 85.01) {
          lon = normLon180(x * RAD2DEG);
          lat = Math.min(85, Math.max(-85, lat));
        } else { lat = null; }
      }
    } else if (p === "robinson") {
      if (Math.abs(y) <= 1.3523 + 1e-5) {
        const ty = Math.min(1, Math.max(0, Math.abs(y) / 1.3523));
        let lo = 0, hi = 90;
        for (let k = 0; k < 32; k++) {
          const mid = 0.5 * (lo + hi);
          if (robInterp(ROB_Y, mid) < ty) lo = mid; else hi = mid;
        }
        const absLat = 0.5 * (lo + hi);
        const xf = robInterp(ROB_X, absLat);
        const lonR = x / (0.8487 * xf);
        if (Math.abs(lonR) <= Math.PI + 1e-5) {
          lon = normLon180(lonR * RAD2DEG);
          lat = y === 0 ? 0 : Math.sign(y) * absLat;
        }
      }
    } else if (p === "mollweide") {
      const s2 = Math.SQRT2;
      if (Math.abs(y) <= s2 + 1e-5) {
        const th = Math.asin(Math.min(1, Math.max(-1, y / s2)));
        const ct = Math.cos(th);
        const lonR = Math.abs(ct) < 1e-9 ? (Math.abs(x) < 1e-4 ? 0 : NaN) : (x * Math.PI / (2 * s2 * ct));
        if (Number.isFinite(lonR) && Math.abs(lonR) <= Math.PI + 1e-5) {
          lon = normLon180(lonR * RAD2DEG);
          lat = Math.asin(Math.min(1, Math.max(-1, (2 * th + Math.sin(2 * th)) / Math.PI))) * RAD2DEG;
        }
      }
    } else if (p === "equal_earth") {
      const a1 = 1.340264, a2 = -0.081106, a3 = 0.000893, a4 = 0.003796;
      const ymax = (Math.PI / 3) * (a1 + a2 * Math.pow(Math.PI / 3, 2) + Math.pow(Math.PI / 3, 6) * (a3 + a4 * Math.pow(Math.PI / 3, 2)));
      if (Math.abs(y) <= ymax + 1e-5) {
        let th = Math.min(Math.PI / 3, Math.max(-Math.PI / 3, y / a1));
        for (let k = 0; k < 16; k++) {
          const t2 = th * th, t6 = t2 * t2 * t2;
          const f = th * (a1 + a2 * t2 + t6 * (a3 + a4 * t2)) - y;
          const df = a1 + 3 * a2 * t2 + t6 * (7 * a3 + 9 * a4 * t2);
          th = Math.min(Math.PI / 3, Math.max(-Math.PI / 3, th - f / df));
        }
        const t2 = th * th, t6 = t2 * t2 * t2;
        const denom = 3 * (a1 + 3 * a2 * t2 + t6 * (7 * a3 + 9 * a4 * t2));
        const lonR = x * denom / (2 * Math.sqrt(3) * Math.cos(th));
        if (Math.abs(lonR) <= Math.PI + 1e-5) {
          lon = normLon180(lonR * RAD2DEG);
          lat = Math.asin(Math.min(1, Math.max(-1, (2 / Math.sqrt(3)) * Math.sin(th)))) * RAD2DEG;
        }
      }
    } else if (p === "hammer") {
      const z2 = 1 - Math.pow(0.25 * x, 2) - Math.pow(0.5 * y, 2);
      if (z2 >= -1e-5) {
        const z = Math.sqrt(Math.max(0, z2));
        const lonR = 2 * Math.atan2(z * x, 2 * (2 * z * z - 1));
        if (Math.abs(lonR) <= Math.PI + 1e-5) {
          lon = normLon180(lonR * RAD2DEG);
          lat = Math.asin(Math.min(1, Math.max(-1, z * y))) * RAD2DEG;
        }
      }
    } else if (p === "sinusoidal") {
      if (Math.abs(y) <= Math.PI / 2 + 1e-5) {
        const lr = Math.min(Math.PI / 2, Math.max(-Math.PI / 2, y));
        const cl = Math.cos(lr);
        const lonR = Math.abs(cl) < 1e-9 ? (Math.abs(x) < 1e-4 ? 0 : NaN) : (x / cl);
        if (Number.isFinite(lonR) && Math.abs(lonR) <= Math.PI + 1e-5) {
          lon = normLon180(lonR * RAD2DEG);
          lat = lr * RAD2DEG;
        }
      }
    } else if (p === "eckert_iv") {
      const cx = 2 / Math.sqrt(Math.PI * (4 + Math.PI));
      const cy = 2 * Math.sqrt(Math.PI / (4 + Math.PI));
      if (Math.abs(y) <= cy + 1e-5) {
        const th = Math.asin(Math.min(1, Math.max(-1, y / cy)));
        const lonR = x / (cx * (1 + Math.cos(th)));
        if (Math.abs(lonR) <= Math.PI + 1e-5) {
          lon = normLon180(lonR * RAD2DEG);
          lat = Math.asin(Math.min(1, Math.max(-1, (th + Math.sin(th) * Math.cos(th) + 2 * Math.sin(th)) / (2 + Math.PI / 2)))) * RAD2DEG;
        }
      }
    } else if (p === "orthographic") {
      ownCenter = true;
      const rho = Math.hypot(x, y);
      if (rho <= 1 + 1e-5) {
        if (rho < 1e-12) {
          lon = normLon180(cLon);
          lat = Math.min(90, Math.max(-90, cLat));
        } else {
          const c = Math.asin(Math.min(1, rho));
          const sc = Math.sin(c), cc = Math.cos(c);
          const s0 = Math.sin(cLat * Math.PI / 180), c0 = Math.cos(cLat * Math.PI / 180);
          lat = Math.asin(Math.min(1, Math.max(-1, cc * s0 + (y * sc * c0) / rho))) * RAD2DEG;
          lon = normLon180(cLon + Math.atan2(x * sc, rho * c0 * cc - y * s0 * sc) * RAD2DEG);
        }
      }
    } else if (p === "north_polar_stereo") {
      ownCenter = true;
      const r = Math.hypot(x, y);
      const l = 90 - 2 * Math.atan(r) * RAD2DEG;
      if (l >= -1e-5) {
        lon = normLon180(cLon + (r < 1e-12 ? 0 : Math.atan2(x, -y) * RAD2DEG));
        lat = Math.min(90, Math.max(0, l));
      }
    } else if (p === "south_polar_stereo") {
      ownCenter = true;
      const r = Math.hypot(x, y);
      const l = -90 + 2 * Math.atan(r) * RAD2DEG;
      if (l <= 1e-5) {
        lon = normLon180(cLon + (r < 1e-12 ? 0 : Math.atan2(x, y) * RAD2DEG));
        lat = Math.min(0, Math.max(-90, l));
      }
    }
    if (lon === null || lat === null || !Number.isFinite(lon) || !Number.isFinite(lat)) return null;
    if (!ownCenter && cLon !== 0) lon = normLon180(lon + cLon);
    return { lon: lon, lat: lat };
  }
  function fmtDeg(val, posHem, negHem, dms) {
    const hem = val >= 0 ? posHem : negHem;
    const av = Math.abs(val);
    if (dms) {
      const d = Math.floor(av);
      const mf = (av - d) * 60;
      const m = Math.floor(mf);
      const s = Math.round((mf - m) * 60);
      return d + "\u00b0" + pad2(m) + "'" + pad2(s) + "\"" + hem;
    }
    return av.toFixed(2) + "\u00b0" + hem;
  }
  function fmtLonLat(lon, lat, dms) {
    return fmtDeg(lat, "N", "S", dms) + ", " + fmtDeg(lon, "E", "W", dms);
  }
  function geoVisibleBounds(ax, b) {
    if (!ax || !ax.geo || !b) return null;
    const pts = [
      geoUnproject(ax.geo, b.xlim[0], b.ylim[0]),
      geoUnproject(ax.geo, b.xlim[1], b.ylim[0]),
      geoUnproject(ax.geo, b.xlim[0], b.ylim[1]),
      geoUnproject(ax.geo, b.xlim[1], b.ylim[1]),
      geoUnproject(ax.geo, 0.5 * (b.xlim[0] + b.xlim[1]), 0.5 * (b.ylim[0] + b.ylim[1]))
    ].filter(Boolean);
    if (!pts.length) return null;
    let lonMin = Infinity, lonMax = -Infinity, latMin = Infinity, latMax = -Infinity;
    for (let i = 0; i < pts.length; i++) {
      if (pts[i].lon < lonMin) lonMin = pts[i].lon;
      if (pts[i].lon > lonMax) lonMax = pts[i].lon;
      if (pts[i].lat < latMin) latMin = pts[i].lat;
      if (pts[i].lat > latMax) latMax = pts[i].lat;
    }
    return { lonlim: [lonMin, lonMax], latlim: [latMin, latMax] };
  }
  function computeTaylorReadout(ax, dx, dy) {
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return null;
    const std = Math.hypot(dx, dy);
    const corr = std > 1e-12 ? Math.min(1, Math.max(-1, dx / std)) : 1;
    const thetaDeg = Math.acos(corr) * 180 / Math.PI;
    const refStd = (ax && ax.taylor && Number.isFinite(ax.taylor.ref_std) && ax.taylor.ref_std > 0) ? ax.taylor.ref_std : null;
    const rmsd = refStd !== null ? Math.sqrt(Math.max(0, std * std + refStd * refStd - 2 * std * refStd * corr)) : null;
    return { std: std, corr: corr, thetaDeg: thetaDeg, rmsd: rmsd };
  }

  function sourcePointIdx(ser, i) {
    return (ser && Array.isArray(ser.point_indices) && ser.point_indices[i] != null)
      ? ser.point_indices[i]
      : i;
  }

