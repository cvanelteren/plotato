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

  function findNearest2dPoint(ax, svgX, svgY, maxDist) {
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    let best = null;
    let bestDist = maxDist == null ? 26 : maxDist;
    for (const ser of (ax.series_2d || [])) {
      if (hiddenSeries.has(ax.axes_id + ":" + ser.series_idx)) continue;
      const pts = ser.points || [];
      for (let i = 0; i < pts.length; i++) {
        const sp0 = dataToSvg0(ax, pts[i][0], pts[i][1]);
        const spx = v.tx + v.zx * sp0.x;
        const spy = v.ty + v.zy * sp0.y;
        const d = Math.hypot(spx - svgX, spy - svgY);
        if (d < bestDist) {
          bestDist = d;
          best = {
            series: ser,
            pointIdx: sourcePointIdx(ser, i),
            rawIdx: i,
            x: pts[i][0],
            y: pts[i][1],
            lonlat: (ser.lonlat && ser.lonlat[i]) ? ser.lonlat[i] : null,
            sx: ax.xscale,
            sy: ax.yscale,
            spx: spx,
            spy: spy,
            dist: d
          };
        }
      }
    }
    return best;
  }

  function emit2dClick(ax, clientX, clientY) {
    if (!ax) return;
    const p = clientToSvg(clientX, clientY);
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const sx0 = (p.x - v.tx) / v.zx;
    const sy0 = (p.y - v.ty) / v.zy;
    const dataPt = svg0ToData(ax, sx0, sy0);
    const best = findNearest2dPoint(ax, p.x, p.y, 26);
    const outX = best ? best.x : dataPt.x;
    const outY = best ? best.y : dataPt.y;
    const detail = {
      container_id: meta.container_id,
      axes_id: ax.axes_id,
      x: outX,
      y: outY,
      data_x: dataPt.x,
      data_y: dataPt.y,
      screen_x: best ? best.spx : p.x,
      screen_y: best ? best.spy : p.y,
      distance_px: best && Number.isFinite(best.dist) ? best.dist : null,
      snapped: !!best,
      series_idx: best ? best.series.series_idx : null,
      series_index: best ? best.series.series_idx : null,
      point_idx: best ? best.pointIdx : null,
      point_index: best ? best.pointIdx : null,
      label: best ? (best.series.label || null) : null,
      series_label: best ? (best.series.label || null) : null
    };
    if (ax.projection === "geo" && ax.geo) {
      const ll = (best && best.lonlat) ? { lon: best.lonlat[0], lat: best.lonlat[1] } : geoUnproject(ax.geo, dataPt.x, dataPt.y);
      if (ll) { detail.lon = ll.lon; detail.lat = ll.lat; }
    } else if (ax.projection === "taylor") {
      const tr = computeTaylorReadout(ax, outX, outY);
      if (tr) { detail.std = tr.std; detail.corr = tr.corr; if (tr.rmsd !== null) detail.rmsd = tr.rmsd; }
    }
    dispatchPlotatoEvent("plotato:click", detail);
  }

  function pointInPolygon(px, py, poly) {
    if (!poly || poly.length < 3) return false;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      const intersect = ((yi > py) !== (yj > py)) &&
        (px < ((xj - xi) * (py - yi)) / (yj - yi) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function removeLassoPolygon() {
    const oldPolys = svg.querySelectorAll('[data-mp-lasso="1"],[data-mp-lasso-draft="1"]');
    for (let i = 0; i < oldPolys.length; i++) {
      if (oldPolys[i].parentNode) oldPolys[i].parentNode.removeChild(oldPolys[i]);
    }
  }

  function removeDraftLassoPolygon() {
    const drafts = svg.querySelectorAll('[data-mp-lasso-draft="1"]');
    for (let i = 0; i < drafts.length; i++) {
      if (drafts[i].parentNode) drafts[i].parentNode.removeChild(drafts[i]);
    }
  }

  function clearBrushVisuals() {
    const dimmed = svg.querySelectorAll('[data-mp-brush-dimmed="1"]');
    for (let i = 0; i < dimmed.length; i++) {
      dimmed[i].removeAttribute("data-mp-brush-dimmed");
      dimmed[i].style.opacity = "";
    }
    const layers = svg.querySelectorAll("[data-mp-brush-highlights]");
    for (let i = 0; i < layers.length; i++) {
      while (layers[i].firstChild) layers[i].removeChild(layers[i].firstChild);
    }
    const clearBtn = root.querySelector('[data-mp-action="clear-selection"]');
    if (clearBtn) clearBtn.style.display = "none";
  }

  function getOrCreateBrushLayer(axesId) {
    let layer = svg.querySelector('[data-mp-brush-highlights="' + axesId + '"]');
    if (layer) return layer;
    const zoomLayer = svg.querySelector('[data-mp-zoom-layer="' + axesId + '"]');
    if (!zoomLayer) return null;
    layer = svgEl("g", {
      "class": "plotato-brush-highlights",
      "data-mp-brush-highlights": String(axesId)
    });
    zoomLayer.appendChild(layer);
    return layer;
  }

  function seriesOrigLen(ser) {
    if (!ser) return 0;
    if (ser.orig_len != null) return ser.orig_len;
    if (ser.total_points != null) return ser.total_points;
    return (ser.points || []).length;
  }

  function applyBrushHighlights(activeAx, selectedPoints) {
    clearBrushVisuals();
    if (!selectedPoints || selectedPoints.length === 0) {
      return [];
    }
    // Group selected indices strictly by (source series_idx) on the source subplot
    // and by (true original series length) for cross-panel linked brushing.
    const sourceBySeries = new Map();
    const indicesByOrigLen = new Map();
    const allIdxSet = new Set();
    const srcSeriesByIdx = new Map();
    for (const s of (activeAx.series_2d || [])) {
      srcSeriesByIdx.set(s.series_idx, s);
    }
    for (let i = 0; i < selectedPoints.length; i++) {
      const sp = selectedPoints[i];
      allIdxSet.add(sp.point_idx);
      let sSet = sourceBySeries.get(sp.series_idx);
      if (!sSet) {
        sSet = new Set();
        sourceBySeries.set(sp.series_idx, sSet);
      }
      sSet.add(sp.point_idx);
      const srcSer = srcSeriesByIdx.get(sp.series_idx);
      const origLen = seriesOrigLen(srcSer);
      if (origLen > 0) {
        let lenSet = indicesByOrigLen.get(origLen);
        if (!lenSet) {
          lenSet = new Set();
          indicesByOrigLen.set(origLen, lenSet);
        }
        lenSet.add(sp.point_idx);
      }
    }

    const linkedAxes = [];
    const targetAxes = linkedBrushEnabled ? all2dAxes : [activeAx];
    const isDark = root.getAttribute("data-plotato-theme") === "dark";
    const ringColor = brushHighlightColor || (isDark ? "#ffffff" : "#111827");
    const dimOpacityStr = String(brushUnselectedAlpha);

    for (let a = 0; a < targetAxes.length; a++) {
      const targetAx = targetAxes[a];
      const isSource = targetAx.axes_id === activeAx.axes_id;
      const matchedPairs = [];
      for (const ser of (targetAx.series_2d || [])) {
        if (hiddenSeries.has(targetAx.axes_id + ":" + ser.series_idx)) continue;
        const origLen = seriesOrigLen(ser);
        if (origLen <= 0) continue;
        if (isSource) {
          matchedPairs.push({ ser: ser, idxSet: sourceBySeries.get(ser.series_idx) || null });
        } else {
          const lenSet = indicesByOrigLen.get(origLen);
          if (lenSet && lenSet.size > 0) {
            matchedPairs.push({ ser: ser, idxSet: lenSet });
          }
        }
      }
      if (matchedPairs.length === 0) continue;
      linkedAxes.push(targetAx.axes_id);

      const brushLayer = getOrCreateBrushLayer(targetAx.axes_id);
      for (let s = 0; s < matchedPairs.length; s++) {
        const ser = matchedPairs[s].ser;
        const idxSet = matchedPairs[s].idxSet;
        const serEl = svg.querySelector(
          '[data-mp-series-ax="' + targetAx.axes_id + '"][data-mp-series-idx="' + ser.series_idx + '"]'
        );
        if (serEl) {
          serEl.setAttribute("data-mp-brush-dimmed", "1");
          serEl.style.opacity = dimOpacityStr;
        }
        if (!brushLayer || !idxSet || idxSet.size === 0) continue;
        const pts = ser.points || [];
        const fillCol = ser.color || "#2b5b84";
        for (let i = 0; i < pts.length; i++) {
          const ptIdx = sourcePointIdx(ser, i);
          if (!idxSet.has(ptIdx)) continue;
          const sp0 = dataToSvg0(targetAx, pts[i][0], pts[i][1]);
          if (!Number.isFinite(sp0.x) || !Number.isFinite(sp0.y)) continue;
          brushLayer.appendChild(svgEl("circle", {
            "class": "plotato-brush-point",
            cx: sp0.x.toFixed(2),
            cy: sp0.y.toFixed(2),
            r: "4.2",
            fill: fillCol,
            stroke: ringColor,
            "stroke-width": "1.35",
            opacity: "1",
            "data-mp-brush-ax": String(targetAx.axes_id),
            "data-mp-brush-series": String(ser.series_idx),
            "data-mp-point-idx": String(ptIdx)
          }));
        }
      }
    }

    const clearBtn = root.querySelector('[data-mp-action="clear-selection"]');
    if (clearBtn) clearBtn.style.display = "";
    if (statusEl) {
      if (linkedAxes.length > 1) {
        statusEl.textContent = "Selected " + allIdxSet.size + " point" + (allIdxSet.size === 1 ? "" : "s") +
          " linked across " + linkedAxes.length + " panels (Esc/dblclick to clear)";
      } else {
        statusEl.textContent = "Selected " + allIdxSet.size + " point" + (allIdxSet.size === 1 ? "" : "s") +
          " (Esc/dblclick to clear)";
      }
    }
    return linkedAxes;
  }

  function clearBrushSelection(emitEvent) {
    removeLassoPolygon();
    clearBrushVisuals();
    const prevAx = activeSelection ? activeSelection.axes_index : lastActive2dId;
    const hadSelection = activeSelection !== null;
    activeSelection = null;
    if (emitEvent && hadSelection) {
      const clearDetail = {
        container_id: meta.container_id,
        mode: "clear",
        axes_index: prevAx,
        axes_id: prevAx,
        indices: [],
        linked_axes: [],
        points: [],
        x_range: null,
        y_range: null,
        polygon: []
      };
      dispatchPlotatoEvent("plotato:selection", clearDetail);
      dispatchPlotatoEvent("plotato:select", {
        container_id: meta.container_id,
        axes_id: prevAx,
        mode: "clear",
        indices: [],
        linked_axes: [],
        points: [],
        sampled: false,
        complete: true,
        total_points: 0,
        sampled_points: 0,
        bounds: null,
        _from_selection: true
      });
      if (statusEl) statusEl.textContent = defaultHint;
    }
  }

  function commitSelection(ax, mode, selected, bounds, polygonData, stats, keepBrushVisuals) {
    const idxSet = new Set();
    for (let i = 0; i < selected.length; i++) {
      idxSet.add(selected[i].point_idx);
    }
    const indices = Array.from(idxSet).sort(function(a, b) { return a - b; });
    const shouldHighlight = keepBrushVisuals && indices.length > 0;
    const linkedAxes = shouldHighlight
      ? applyBrushHighlights(ax, selected)
      : (clearBrushVisuals(), []);
    if (!shouldHighlight) {
      removeLassoPolygon();
    }
    const xRange = bounds ? [bounds.xmin, bounds.xmax] : null;
    const yRange = bounds ? [bounds.ymin, bounds.ymax] : null;
    const polyOut = Array.isArray(polygonData) ? polygonData : [];

    const selectionDetail = {
      container_id: meta.container_id,
      mode: mode,
      axes_index: ax.axes_id,
      axes_id: ax.axes_id,
      indices: indices,
      linked_axes: linkedAxes,
      points: selected,
      x_range: xRange,
      y_range: yRange,
      polygon: polyOut,
      sampled: stats.anySampled,
      complete: !stats.anySampled,
      total_points: stats.totalPoints,
      sampled_points: stats.sampledPoints
    };
    activeSelection = shouldHighlight ? selectionDetail : null;

    dispatchPlotatoEvent("plotato:selection", selectionDetail);
    dispatchPlotatoEvent("plotato:select", {
      container_id: meta.container_id,
      axes_id: ax.axes_id,
      mode: mode,
      indices: indices,
      linked_axes: linkedAxes,
      points: selected,
      polygon: polyOut,
      sampled: stats.anySampled,
      complete: !stats.anySampled,
      total_points: stats.totalPoints,
      sampled_points: stats.sampledPoints,
      bounds: bounds,
      _from_selection: true
    });
  }

  function emit2dSelectBox(ax, xMinSvg, xMaxSvg, yMinSvg, yMaxSvg, keepBrushVisuals) {
    if (!ax) return;
    removeLassoPolygon();
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const pBL = svg0ToData(ax, (xMinSvg - v.tx) / v.zx, (yMaxSvg - v.ty) / v.zy);
    const pTR = svg0ToData(ax, (xMaxSvg - v.tx) / v.zx, (yMinSvg - v.ty) / v.zy);
    const selected = [];
    let anySampled = false;
    let totalPoints = 0;
    let sampledPoints = 0;
    for (const ser of (ax.series_2d || [])) {
      if (hiddenSeries.has(ax.axes_id + ":" + ser.series_idx)) continue;
      const pts = ser.points || [];
      const serTotal = (ser.total_points != null) ? ser.total_points : pts.length;
      totalPoints += serTotal;
      sampledPoints += pts.length;
      if (serTotal > pts.length) anySampled = true;
      for (let i = 0; i < pts.length; i++) {
        const sp0 = dataToSvg0(ax, pts[i][0], pts[i][1]);
        const spx = v.tx + v.zx * sp0.x;
        const spy = v.ty + v.zy * sp0.y;
        if (spx >= xMinSvg && spx <= xMaxSvg && spy >= yMinSvg && spy <= yMaxSvg) {
          selected.push({
            axes_id: ax.axes_id,
            series_idx: ser.series_idx,
            point_idx: sourcePointIdx(ser, i),
            label: ser.label || null,
            x: pts[i][0],
            y: pts[i][1]
          });
        }
      }
    }
    const bounds = {
      xmin: Math.min(pBL.x, pTR.x),
      xmax: Math.max(pBL.x, pTR.x),
      ymin: Math.min(pBL.y, pTR.y),
      ymax: Math.max(pBL.y, pTR.y)
    };
    commitSelection(
      ax,
      "box",
      selected,
      bounds,
      [],
      { anySampled: anySampled, totalPoints: totalPoints, sampledPoints: sampledPoints },
      !!keepBrushVisuals
    );
  }

  function emit2dSelectLasso(ax, svgPoly) {
    if (!ax || !svgPoly || svgPoly.length < 3) return;
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    let xMinD = Infinity, xMaxD = -Infinity, yMinD = Infinity, yMaxD = -Infinity;
    const dataPoly = [];
    for (let k = 0; k < svgPoly.length; k++) {
      const dp = svg0ToData(ax, (svgPoly[k][0] - v.tx) / v.zx, (svgPoly[k][1] - v.ty) / v.zy);
      dataPoly.push([dp.x, dp.y]);
      if (Number.isFinite(dp.x)) {
        if (dp.x < xMinD) xMinD = dp.x;
        if (dp.x > xMaxD) xMaxD = dp.x;
      }
      if (Number.isFinite(dp.y)) {
        if (dp.y < yMinD) yMinD = dp.y;
        if (dp.y > yMaxD) yMaxD = dp.y;
      }
    }
    const selected = [];
    let anySampled = false;
    let totalPoints = 0;
    let sampledPoints = 0;
    for (const ser of (ax.series_2d || [])) {
      if (hiddenSeries.has(ax.axes_id + ":" + ser.series_idx)) continue;
      const pts = ser.points || [];
      const serTotal = (ser.total_points != null) ? ser.total_points : pts.length;
      totalPoints += serTotal;
      sampledPoints += pts.length;
      if (serTotal > pts.length) anySampled = true;
      for (let i = 0; i < pts.length; i++) {
        const sp0 = dataToSvg0(ax, pts[i][0], pts[i][1]);
        const spx = v.tx + v.zx * sp0.x;
        const spy = v.ty + v.zy * sp0.y;
        if (pointInPolygon(spx, spy, svgPoly)) {
          selected.push({
            axes_id: ax.axes_id,
            series_idx: ser.series_idx,
            point_idx: sourcePointIdx(ser, i),
            label: ser.label || null,
            x: pts[i][0],
            y: pts[i][1]
          });
        }
      }
    }
    const bounds = (Number.isFinite(xMinD) && Number.isFinite(yMinD))
      ? { xmin: xMinD, xmax: xMaxD, ymin: yMinD, ymax: yMaxD }
      : null;
    commitSelection(
      ax,
      "lasso",
      selected,
      bounds,
      dataPoly,
      { anySampled: anySampled, totalPoints: totalPoints, sampledPoints: sampledPoints },
      true
    );
  }

  function clientToSvg(clientX, clientY) {
    const ctm = svg.getScreenCTM && svg.getScreenCTM();
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      const p = pt.matrixTransform(ctm.inverse());
      return { x: p.x, y: p.y };
    }
    const r = svg.getBoundingClientRect();
    return {
      x: ((clientX - r.left) / Math.max(1, r.width)) * figW,
      y: ((clientY - r.top) / Math.max(1, r.height)) * figH
    };
  }

  function expParams(s) {
    const a = (Number.isFinite(s.a) && s.a > 0 && Math.abs(s.a - 1) > 1e-12) ? s.a : Math.E;
    const b = (Number.isFinite(s.b) && Math.abs(s.b) > 1e-12) ? s.b : 1;
    const c = (Number.isFinite(s.c) && Math.abs(s.c) > 1e-12) ? s.c : 1;
    return [a, b, c];
  }
  function expFwdDirect(v, a, b, c) {
    if (!Number.isFinite(v)) return NaN;
    const xc = v === 0 ? 0 : Math.sign(v) * Math.pow(Math.abs(v), c);
    return Math.pow(a, b * xc);
  }
  function expInvDirect(t, a, b, c) {
    if (!Number.isFinite(t) || t <= 0) return NaN;
    const u = (Math.log(t) / Math.log(a)) / b;
    return u === 0 ? 0 : Math.sign(u) * Math.pow(Math.abs(u), 1 / c);
  }
  function logicleCoeffs(s) {
    const t = (Number.isFinite(s.t) && s.t > 0) ? s.t : 262144;
    const m = (Number.isFinite(s.m) && s.m > 0) ? s.m : 4.5;
    const w = (Number.isFinite(s.w) && s.w >= 0) ? s.w : 0.5;
    const a = Number.isFinite(s.a) ? s.a : 0;
    const mPlusA = m + a;
    if (mPlusA <= 0 || a < -w || w >= m || (2 * w) >= mPlusA) return null;
    const wNorm = w / mPlusA;
    const x1 = (w + a) / mPlusA;
    const b = mPlusA * Math.LN10;
    let d = b;
    if (wNorm > 0) {
      let lo = 0, hi = b;
      d = 0.5 * b;
      const lnB = Math.log(b);
      for (let i = 0; i < 80; i++) {
        const f = 2 * (Math.log(d) - lnB) + wNorm * (b + d);
        if (Math.abs(f) <= 1e-15) break;
        if (f < 0) lo = d; else hi = d;
        const cand = d - f / (2 / d + wNorm);
        d = (cand > lo && cand < hi && Number.isFinite(cand)) ? cand : 0.5 * (lo + hi);
        if ((hi - lo) <= 1e-15 * b) break;
      }
    }
    const ratio = Math.exp(wNorm * (b + d));
    const uTop = 1 - x1;
    const denom = Math.expm1(b * uTop) - ratio * Math.expm1(-d * uTop);
    if (!Number.isFinite(denom) || denom <= 0) return null;
    const a0 = t / denom;
    const c0 = a0 * ratio;
    if (!Number.isFinite(a0) || !Number.isFinite(c0) || a0 <= 0 || c0 <= 0) return null;
    return { x1, b, d, a0, c0, w, m, a, t };
  }
  function logicleEvalU(c, u) {
    const bu = c.b * u;
    const negDu = -c.d * u;
    if (bu > 709) return [Infinity, Infinity];
    if (negDu > 709) return [-Infinity, Infinity];
    const val = c.a0 * Math.expm1(bu) - c.c0 * Math.expm1(negDu);
    const deriv = c.a0 * c.b * Math.exp(bu) + c.c0 * c.d * Math.exp(negDu);
    return [val, deriv];
  }
  function logicleFwd(x, s) {
    if (!Number.isFinite(x)) return NaN;
    const c = logicleCoeffs(s);
    if (!c) return x;
    if (x === 0) return c.x1;
    const slope0 = c.a0 * c.b + c.c0 * c.d;
    let lo, hi, u;
    if (x > 0) {
      const ratio = x / c.a0;
      const uAsym = Number.isFinite(ratio) ? Math.log1p(ratio) / c.b : (Math.log(x) - Math.log(c.a0)) / c.b;
      if (c.b * uAsym > 690) return c.x1 + (Math.log(x) - Math.log(c.a0)) / c.b;
      let upper = Math.max(1e-15, Math.min(x / slope0, uAsym));
      while (logicleEvalU(c, upper)[0] < x && upper < 700 / c.b) upper *= 2;
      lo = 0; hi = upper; u = Math.min(upper, uAsym);
    } else {
      const nx = -x;
      const ratio = nx / c.c0;
      const uAsym = Number.isFinite(ratio) ? -Math.log1p(ratio) / c.d : -(Math.log(nx) - Math.log(c.c0)) / c.d;
      if (-c.d * uAsym > 690) return c.x1 - (Math.log(nx) - Math.log(c.c0)) / c.d;
      let lower = Math.min(-1e-15, Math.max(-nx / slope0, uAsym));
      while (logicleEvalU(c, lower)[0] > x && -lower < 700 / c.d) lower *= 2;
      lo = lower; hi = 0; u = Math.max(lower, uAsym);
    }
    const tolX = 1e-13 * (1 + Math.abs(x));
    for (let i = 0; i < 80; i++) {
      const [val, deriv] = logicleEvalU(c, u);
      const err = val - x;
      if (Math.abs(err) <= tolX) break;
      if (err < 0) lo = u; else hi = u;
      let next = 0.5 * (lo + hi);
      if (Number.isFinite(deriv) && deriv > 0) {
        const cand = u - err / deriv;
        if (cand > lo && cand < hi && Number.isFinite(cand)) next = cand;
      }
      if (Math.abs(next - u) <= 1e-14 * (1 + Math.abs(u))) { u = next; break; }
      u = next;
    }
    return c.x1 + u;
  }
  function logicleInv(y, s) {
    if (!Number.isFinite(y)) return NaN;
    const c = logicleCoeffs(s);
    if (!c) return y;
    return logicleEvalU(c, y - c.x1)[0];
  }

  function scaleFwd(v, s) {
    if (!s || s.kind === "linear" || s.kind === "categorical" || s.kind === "datetime") return v;
    if (s.kind === "log") return v > 0 ? Math.log(v) / Math.log(s.base || 10) : NaN;
    if (s.kind === "symlog") {
      if (!Number.isFinite(v)) return NaN;
      const lt = Math.max(1e-12, Math.abs(s.linthresh || 1));
      const ls = (Number.isFinite(s.linscale) && s.linscale > 0) ? s.linscale : 1;
      const base = (Number.isFinite(s.base) && s.base > 1 + 1e-9) ? s.base : 10;
      return Math.abs(v) <= lt ? (v / lt) * ls : Math.sign(v) * (ls + Math.log(Math.abs(v) / lt) / Math.log(base));
    }
    if (s.kind === "logit") {
      if (!Number.isFinite(v)) return NaN;
      const p = Math.min(1 - 1e-7, Math.max(1e-7, v));
      return Math.log(p / (1 - p));
    }
    if (s.kind === "power") {
      if (!Number.isFinite(v)) return NaN;
      if (v === 0) return 0;
      const g = (Number.isFinite(s.gamma) && s.gamma > 0) ? s.gamma : 1;
      const eff = s.inverse ? (1 / g) : g;
      return Math.sign(v) * Math.pow(Math.abs(v), eff);
    }
    if (s.kind === "inverse") {
      return (Number.isFinite(v) && v > 0) ? -1 / v : NaN;
    }
    if (s.kind === "sine_lat") {
      if (!Number.isFinite(v)) return NaN;
      const cl = Math.min(90, Math.max(-90, v));
      return Math.sin(cl * Math.PI / 180);
    }
    if (s.kind === "mercator_lat") {
      if (!Number.isFinite(v)) return NaN;
      const bound = Number.isFinite(s.thresh) ? Math.min(89.999, Math.max(1, Math.abs(s.thresh))) : 85;
      const cl = Math.min(bound, Math.max(-bound, v)) * Math.PI / 180;
      return Math.log(Math.tan(Math.PI / 4 + 0.5 * cl));
    }
    if (s.kind === "exp") {
      const [a, b, c] = expParams(s);
      return s.inverse ? expInvDirect(v, a, b, c) : expFwdDirect(v, a, b, c);
    }
    if (s.kind === "cutoff") {
      if (!Number.isFinite(v)) return NaN;
      const ts = s.ts;
      if (!ts || !ts.length) return v;
      const m = ts.length;
      if (v <= ts[0]) return s.ys[0] + (v - ts[0]) * s.pre;
      if (v >= ts[m - 1]) return s.ys[m - 1] + (v - ts[m - 1]) * s.post;
      let idx = 0;
      while (idx + 1 < m - 1 && ts[idx + 1] <= v) idx++;
      return s.ys[idx] + (v - ts[idx]) * s.segs[idx];
    }
    if (s.kind === "asinh") {
      if (!Number.isFinite(v)) return NaN;
      const w = (Number.isFinite(s.linear_width) && s.linear_width > 0) ? s.linear_width : 1;
      return Math.asinh(v / w);
    }
    if (s.kind === "logicle") {
      return logicleFwd(v, s);
    }
    return v;
  }

  function scaleInv(t, s) {
    if (!s || s.kind === "linear" || s.kind === "categorical" || s.kind === "datetime") return t;
    if (s.kind === "log") return Math.pow(s.base || 10, t);
    if (s.kind === "symlog") {
      if (!Number.isFinite(t)) return NaN;
      const lt = Math.max(1e-12, Math.abs(s.linthresh || 1));
      const ls = (Number.isFinite(s.linscale) && s.linscale > 0) ? s.linscale : 1;
      const base = (Number.isFinite(s.base) && s.base > 1 + 1e-9) ? s.base : 10;
      return Math.abs(t) <= ls ? (t / ls) * lt : Math.sign(t) * lt * Math.pow(base, Math.abs(t) - ls);
    }
    if (s.kind === "logit") {
      if (!Number.isFinite(t)) return NaN;
      return 1 / (1 + Math.exp(-t));
    }
    if (s.kind === "power") {
      if (!Number.isFinite(t)) return NaN;
      if (t === 0) return 0;
      const g = (Number.isFinite(s.gamma) && s.gamma > 0) ? s.gamma : 1;
      const eff = s.inverse ? (1 / g) : g;
      return Math.sign(t) * Math.pow(Math.abs(t), 1 / eff);
    }
    if (s.kind === "inverse") {
      return (Number.isFinite(t) && t < 0) ? -1 / t : NaN;
    }
    if (s.kind === "sine_lat") {
      if (!Number.isFinite(t)) return NaN;
      return Math.asin(Math.min(1, Math.max(-1, t))) * 180 / Math.PI;
    }
    if (s.kind === "mercator_lat") {
      if (!Number.isFinite(t)) return NaN;
      return (2 * Math.atan(Math.exp(t)) - Math.PI / 2) * 180 / Math.PI;
    }
    if (s.kind === "exp") {
      const [a, b, c] = expParams(s);
      return s.inverse ? expFwdDirect(t, a, b, c) : expInvDirect(t, a, b, c);
    }
    if (s.kind === "cutoff") {
      if (!Number.isFinite(t)) return NaN;
      const ts = s.ts;
      if (!ts || !ts.length) return t;
      const m = ts.length;
      if (t <= s.ys[0]) return ts[0] + (t - s.ys[0]) / s.pre;
      if (t >= s.ys[m - 1]) return ts[m - 1] + (t - s.ys[m - 1]) / s.post;
      for (let i = 0; i < m - 1; i++) {
        if (s.ys[i + 1] > s.ys[i] && t >= s.ys[i] && t <= s.ys[i + 1]) {
          return ts[i] + (t - s.ys[i]) / s.segs[i];
        }
      }
      return ts[m - 1];
    }
    if (s.kind === "asinh") {
      if (!Number.isFinite(t)) return NaN;
      const w = (Number.isFinite(s.linear_width) && s.linear_width > 0) ? s.linear_width : 1;
      return w * Math.sinh(t);
    }
    if (s.kind === "logicle") {
      return logicleInv(t, s);
    }
    return t;
  }

  function dataToSvg0(ax, dx, dy) {
    const pb = ax.plot_box;
    if (ax.projection === "polar") {
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const minDim = Math.min(pb.width, pb.height);
      const labelMargin = Math.max(12, Math.min(20, minDim * 0.14));
      const maxR = Math.max(8, 0.5 * minDim - labelMargin);
      const r0 = ax.y_bounds[0];
      const r1 = ax.y_bounds[1];
      const span = Math.abs(r1 - r0) < 1e-30 ? 1 : (r1 - r0);
      const frac = (dy - r0) / span;
      return { x: cx + frac * maxR * Math.cos(dx), y: cy - frac * maxR * Math.sin(dx) };
    }
    const fx0 = scaleFwd(ax.x_bounds[0], ax.xscale);
    const fx1 = scaleFwd(ax.x_bounds[1], ax.xscale);
    const fx = scaleFwd(dx, ax.xscale);
    let tx = Math.abs(fx1 - fx0) < 1e-30 ? 0.5 : (fx - fx0) / (fx1 - fx0);
    if (ax.invert_x) tx = 1 - tx;

    const fy0 = scaleFwd(ax.y_bounds[0], ax.yscale);
    const fy1 = scaleFwd(ax.y_bounds[1], ax.yscale);
    const fy = scaleFwd(dy, ax.yscale);
    let ty = Math.abs(fy1 - fy0) < 1e-30 ? 0.5 : (fy - fy0) / (fy1 - fy0);
    if (ax.invert_y) ty = 1 - ty;

    return { x: pb.x + tx * pb.width, y: pb.y + (1 - ty) * pb.height };
  }

  function svg0ToData(ax, sx0, sy0) {
    const pb = ax.plot_box;
    if (ax.projection === "polar") {
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const minDim = Math.min(pb.width, pb.height);
      const labelMargin = Math.max(12, Math.min(20, minDim * 0.14));
      const maxR = Math.max(8, 0.5 * minDim - labelMargin);
      const dx = sx0 - cx;
      const dy = cy - sy0;
      let theta = Math.atan2(dy, dx);
      if (theta < 0) theta += 2 * Math.PI;
      const r = ax.y_bounds[0] + (Math.hypot(dx, dy) / maxR) * (ax.y_bounds[1] - ax.y_bounds[0]);
      return { x: theta, y: r };
    }
    let tx = (sx0 - pb.x) / Math.max(1e-9, pb.width);
    if (ax.invert_x) tx = 1 - tx;
    const fx0 = scaleFwd(ax.x_bounds[0], ax.xscale);
    const fx1 = scaleFwd(ax.x_bounds[1], ax.xscale);
    const dx = scaleInv(fx0 + tx * (fx1 - fx0), ax.xscale);

    let ty = 1 - (sy0 - pb.y) / Math.max(1e-9, pb.height);
    if (ax.invert_y) ty = 1 - ty;
    const fy0 = scaleFwd(ax.y_bounds[0], ax.yscale);
    const fy1 = scaleFwd(ax.y_bounds[1], ax.yscale);
    const dy = scaleInv(fy0 + ty * (fy1 - fy0), ax.yscale);
    return { x: dx, y: dy };
  }

  function twinValueAt(ax, twin, sx0, sy0, isTwinX) {
    const pb = ax.plot_box;
    let t = isTwinX ? (1 - (sy0 - pb.y) / Math.max(1e-9, pb.height)) : ((sx0 - pb.x) / Math.max(1e-9, pb.width));
    if (twin.invert) t = 1 - t;
    const f0 = scaleFwd(twin.bounds[0], twin.scale);
    const f1 = scaleFwd(twin.bounds[1], twin.scale);
    return scaleInv(f0 + t * (f1 - f0), twin.scale);
  }

  function twinToSvg0(ax, twin, dx, dy, isTwinX) {
    if (!isTwinX) {
      const twinAx = { plot_box: ax.plot_box, x_bounds: twin.bounds, y_bounds: ax.y_bounds, xscale: twin.scale, yscale: ax.yscale, invert_x: twin.invert, invert_y: ax.invert_y };
      return dataToSvg0(twinAx, dx, dy);
    }
    const twinAx = { plot_box: ax.plot_box, x_bounds: ax.x_bounds, y_bounds: twin.bounds, xscale: ax.xscale, yscale: twin.scale, invert_x: ax.invert_x, invert_y: twin.invert };
    return dataToSvg0(twinAx, dx, dy);
  }

  const SVG_NS = svg.namespaceURI;
  const MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const DAYS_SHORT = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const SUP_MAP = { "0": "\u2070", "1": "\u00b9", "2": "\u00b2", "3": "\u00b3", "4": "\u2074", "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079", "-": "\u207b" };

  function toSuperscript(n) {
    return String(n).replace(/[0-9-]/g, function(ch) { return SUP_MAP[ch] || ch; });
  }

  function pad2(n) {
    return n < 10 ? ("0" + n) : String(n);
  }

  function pad3(n) {
    return n < 10 ? ("00" + n) : (n < 100 ? ("0" + n) : String(n));
  }

  function niceStep(span, targetTicks) {
    if (!Number.isFinite(span) || span <= 0) return 1;
    const n = Math.max(2, targetTicks || 5);
    const raw = span / n;
    const exp = Math.floor(Math.log10(raw));
    const mag = Math.pow(10, exp);
    const frac = raw / mag;
    let mult;
    if (frac <= 1.4) mult = 1;
    else if (frac <= 3.0) mult = 2;
    else if (frac <= 7.0) mult = 5;
    else mult = 10;
    return mult * mag;
  }

  function fmtNum(v, step) {
    if (!Number.isFinite(v)) return "";
    const tol = 1e-12 * Math.max(1, Math.abs(step || 1));
    if (Math.abs(v) < tol) return "0";
    const av = Math.abs(v);
    if (av >= 1e5 || (av > 0 && av < 1e-3)) {
      const expStr = v.toExponential(2);
      const parts = expStr.split("e");
      let mant = parts[0];
      if (mant.indexOf(".") !== -1) mant = mant.replace(/0+$/, "").replace(/\.$/, "");
      const expNum = parseInt(parts[1], 10);
      return mant + "e" + expNum;
    }
    const dec = (Number.isFinite(step) && step > 0 && step < 1)
      ? Math.min(10, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)))
      : 0;
    let out = v.toFixed(dec);
    if (out.indexOf(".") !== -1) out = out.replace(/0+$/, "").replace(/\.$/, "");
    if (out === "-0") out = "0";
    return out;
  }

  function formatStrftime(dateObj, fmt) {
    if (!dateObj || isNaN(dateObj.getTime())) return "";
    const y = dateObj.getUTCFullYear();
    const m = dateObj.getUTCMonth();
    const d = dateObj.getUTCDate();
    const H = dateObj.getUTCHours();
    const M = dateObj.getUTCMinutes();
    const S = dateObj.getUTCSeconds();
    const w = dateObj.getUTCDay();
    return String(fmt).replace(/%([YymbBdeHMSaFT%])/g, function(_, code) {
      if (code === "Y") return String(y);
      if (code === "y") return pad2(((y % 100) + 100) % 100);
      if (code === "m") return pad2(m + 1);
      if (code === "b") return MONTHS_SHORT[m] || "";
      if (code === "B") return MONTHS_FULL[m] || "";
      if (code === "d") return pad2(d);
      if (code === "e") return String(d);
      if (code === "H") return pad2(H);
      if (code === "M") return pad2(M);
      if (code === "S") return pad2(S);
      if (code === "a") return DAYS_SHORT[w] || "";
      if (code === "F") return String(y) + "-" + pad2(m + 1) + "-" + pad2(d);
      if (code === "T") return pad2(H) + ":" + pad2(M) + ":" + pad2(S);
      if (code === "%") return "%";
      return "%" + code;
    });
  }

  function computeDateTicks(lo, hi, targetTicks, tzOffset, fmt) {
    const tMin = Math.min(lo, hi);
    const tMax = Math.max(lo, hi);
    const span = tMax - tMin;
    if (!Number.isFinite(span) || span <= 0) return [];
    const n = Math.max(2, targetTicks || 5);
    const tz = Number.isFinite(tzOffset) ? tzOffset : 0;
    const sMin = tMin + tz;
    const sMax = tMax + tz;
    const approx = span / n;
    const out = [];
    const maxTicks = 40;

    if (approx >= 180 * 86400) {
      const yStep = Math.max(1, Math.round(niceStep(span / (365.2425 * 86400), n)));
      const d0 = new Date(sMin * 1000);
      if (isNaN(d0.getTime())) return [];
      const y0 = Math.floor(d0.getUTCFullYear() / yStep) * yStep;
      for (let i = 0; i < maxTicks; i++) {
        const yr = y0 + i * yStep;
        const sec = Date.UTC(yr, 0, 1) / 1000;
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : String(yr) });
        }
      }
      return out;
    }

    if (approx >= 20 * 86400) {
      const mSpan = span / (30.4375 * 86400);
      const mSteps = [1, 2, 3, 4, 6];
      let mStep = 6;
      for (let i = 0; i < mSteps.length; i++) {
        if (mSpan / mSteps[i] <= n * 1.45) { mStep = mSteps[i]; break; }
      }
      const d0 = new Date(sMin * 1000);
      if (isNaN(d0.getTime())) return [];
      let yr = d0.getUTCFullYear();
      let mo = Math.floor(d0.getUTCMonth() / mStep) * mStep;
      for (let i = 0; i < maxTicks; i++) {
        const sec = Date.UTC(yr, mo, 1) / 1000;
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : formatStrftime(dt, "%b %Y") });
        }
        mo += mStep;
        while (mo >= 12) { mo -= 12; yr += 1; }
      }
      return out;
    }

    if (approx >= 12 * 3600) {
      const dSpan = span / 86400;
      const dSteps = [1, 2, 5, 7, 10, 14];
      let dStep = 14;
      for (let i = 0; i < dSteps.length; i++) {
        if (dSpan / dSteps[i] <= n * 1.45) { dStep = dSteps[i]; break; }
      }
      const stepSec = dStep * 86400;
      const startDay = Math.floor(sMin / 86400);
      let sec = Math.floor(startDay / dStep) * stepSec;
      for (let i = 0; i < maxTicks; i++) {
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : formatStrftime(dt, "%b %e") });
        }
        sec += stepSec;
      }
      return out;
    }

    let stepSec;
    let autoFmt;
    let subSec = false;
    if (approx >= 1800) {
      const hSteps = [1, 2, 3, 4, 6, 12];
      let hStep = 12;
      for (let i = 0; i < hSteps.length; i++) {
        if ((span / 3600) / hSteps[i] <= n * 1.45) { hStep = hSteps[i]; break; }
      }
      stepSec = hStep * 3600;
      autoFmt = "%H:%M";
    } else if (approx >= 30) {
      const minSteps = [1, 2, 5, 10, 15, 30];
      let minStep = 30;
      for (let i = 0; i < minSteps.length; i++) {
        if ((span / 60) / minSteps[i] <= n * 1.45) { minStep = minSteps[i]; break; }
      }
      stepSec = minStep * 60;
      autoFmt = "%H:%M";
    } else if (approx >= 0.5) {
      const secSteps = [1, 2, 5, 10, 15, 30];
      let sStep = 30;
      for (let i = 0; i < secSteps.length; i++) {
        if (span / secSteps[i] <= n * 1.45) { sStep = secSteps[i]; break; }
      }
      stepSec = sStep;
      autoFmt = "%H:%M:%S";
    } else {
      stepSec = niceStep(span, n);
      autoFmt = "%H:%M:%S";
      subSec = true;
    }

    let sec = Math.ceil((sMin - 1e-6 * stepSec) / stepSec) * stepSec;
    for (let i = 0; i < maxTicks; i++) {
      if (sec > sMax + 1e-6 * stepSec) break;
      if (sec >= sMin - 1e-6 * stepSec) {
        const dt = new Date(sec * 1000);
        let lbl;
        if (fmt) {
          lbl = formatStrftime(dt, fmt);
        } else if (subSec) {
          lbl = formatStrftime(dt, autoFmt) + "." + pad3(dt.getUTCMilliseconds());
        } else {
          lbl = formatStrftime(dt, autoFmt);
        }
        out.push({ value: sec - tz, label: lbl });
      }
      sec += stepSec;
    }
    return out;
  }

  function computeNiceTicks(lo, hi, scale, targetTicks, tzOffset, dateFmt) {
    const kind = (scale && scale.kind) ? scale.kind : "linear";
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];

    if (kind === "datetime") {
      return computeDateTicks(lo, hi, targetTicks, tzOffset, dateFmt);
    }

    if (kind === "categorical" && scale && Array.isArray(scale.labels)) {
      const iMin = Math.max(0, Math.ceil(Math.min(lo, hi) - 1e-6));
      const iMax = Math.min(scale.labels.length - 1, Math.floor(Math.max(lo, hi) + 1e-6));
      if (iMin > iMax) return [];
      const stride = Math.max(1, Math.ceil((iMax - iMin + 1) / Math.max(2, targetTicks || 6)));
      const out = [];
      for (let i = iMin; i <= iMax; i += stride) {
        out.push({ value: i, label: String(scale.labels[i]) });
      }
      return out;
    }

    if (kind === "log") {
      const base = (scale && Number.isFinite(scale.base) && scale.base > 1) ? scale.base : 10;
      let vMin = Math.min(lo, hi);
      let vMax = Math.max(lo, hi);
      if (vMax <= 0) return [];
      if (vMin <= 0) vMin = vMax / Math.pow(base, 6);
      const eMin = Math.log(vMin) / Math.log(base);
      const eMax = Math.log(vMax) / Math.log(base);
      const decades = eMax - eMin;
      if (decades >= 1.5) {
        const eStep = Math.max(1, Math.ceil(decades / Math.max(2, targetTicks || 5)));
        const kStart = Math.ceil((eMin - 1e-9) / eStep) * eStep;
        const kEnd = Math.floor(eMax + 1e-9);
        const out = [];
        for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k += eStep, cnt++) {
          const val = Math.pow(base, k);
          let lbl;
          if (Math.abs(base - 10) < 1e-9) {
            lbl = (k >= -2 && k <= 3) ? fmtNum(val, val) : ("10" + toSuperscript(k));
          } else {
            lbl = fmtNum(base, 1) + toSuperscript(k);
          }
          out.push({ value: val, label: lbl });
        }
        return out;
      }
      // Narrow log range (< 1.5 decades): 1-2-5 nice ticks
      const step = niceStep(vMax - vMin, targetTicks);
      const kStart = Math.ceil((vMin - 1e-9 * step) / step);
      const kEnd = Math.floor((vMax + 1e-9 * step) / step);
      const out = [];
      for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
        const val = k * step;
        if (val > 0) out.push({ value: val, label: fmtNum(val, step) });
      }
      return out;
    }

    if (kind === "logicle") {
      const vMin = Math.min(lo, hi);
      const vMax = Math.max(lo, hi);
      if (!Number.isFinite(vMin) || !Number.isFinite(vMax) || vMax <= vMin) return [];
      const c = logicleCoeffs(scale);
      let rawLt = 100;
      if (c) {
        const yEdge = (2 * c.w + c.a) / (c.m + c.a);
        const inv = Math.abs(logicleEvalU(c, yEdge - c.x1)[0]);
        if (Number.isFinite(inv) && inv > 0) {
          rawLt = inv;
        } else {
          const exp = -Math.max(-12, Math.min(12, c.m - 2 * c.w));
          rawLt = Math.abs(c.t * Math.pow(10, exp));
        }
      }
      const lt = (Number.isFinite(rawLt) && rawLt > 0)
        ? Math.pow(10, Math.max(-12, Math.min(12, Math.round(Math.log10(rawLt)))))
        : 100;
      if (vMax - vMin <= 2.5 * lt) {
        const step = niceStep(vMax - vMin, targetTicks);
        const kStart = Math.ceil((vMin - 1e-9 * step) / step);
        const kEnd = Math.floor((vMax + 1e-9 * step) / step);
        const out = [];
        for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
          const val = Math.abs(k * step) < 1e-12 * step ? 0 : (k * step);
          out.push({ value: val, label: fmtNum(val, step) });
        }
        return out;
      }
      const ltExp = Math.round(Math.log10(lt));
      const vals = [];
      if (vMin < -lt) {
        const maxNegExp = Math.floor(Math.log10(-vMin) + 1e-9);
        for (let k = maxNegExp; k >= ltExp; k--) {
          const v = -Math.pow(10, k);
          if (v >= vMin - 1e-9 * Math.abs(v) && v <= vMax + 1e-9 * Math.abs(v)) vals.push(v);
        }
      }
      if (vMin <= 0 && vMax >= 0) vals.push(0);
      if (vMax > lt) {
        const maxPosExp = Math.floor(Math.log10(vMax) + 1e-9);
        for (let k = ltExp; k <= maxPosExp; k++) {
          const v = Math.pow(10, k);
          if (v >= vMin - 1e-9 * v && v <= vMax + 1e-9 * v) vals.push(v);
        }
      }
      const maxN = Math.max(4, (targetTicks || 6) + 2);
      const stride = vals.length > maxN ? Math.ceil(vals.length / maxN) : 1;
      const out = [];
      for (let i = 0; i < vals.length; i += stride) {
        const v = vals[i];
        const stepHint = Math.abs(v) <= lt ? lt : Math.abs(v);
        out.push({ value: v, label: fmtNum(v, stepHint) });
      }
      if (vMin <= 0 && vMax >= 0 && !out.some(function(t) { return t.value === 0; })) {
        out.push({ value: 0, label: "0" });
        out.sort(function(a, b) { return a.value - b.value; });
      }
      return out;
    }

    const vMin = Math.min(lo, hi);
    const vMax = Math.max(lo, hi);
    const span = vMax - vMin;
    if (!Number.isFinite(span) || span <= 0) return [];
    const step = niceStep(span, targetTicks);
    const kStart = Math.ceil((vMin - 1e-9 * step) / step);
    const kEnd = Math.floor((vMax + 1e-9 * step) / step);
    const isLat = (kind === "sine_lat" || kind === "mercator_lat");
    const out = [];
    for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
      const val = Math.abs(k * step) < 1e-12 * step ? 0 : (k * step);
      let lbl = fmtNum(val, step);
      if (isLat) lbl += "\u00b0";
      out.push({ value: val, label: lbl });
    }
    return out;
  }

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      if (attrs[k] !== null && attrs[k] !== undefined && attrs[k] !== "") {
        el.setAttribute(k, String(attrs[k]));
      }
    }
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function tickEndpointsJs(pos, size, dir, posOut) {
    const sign = posOut ? 1 : -1;
    if (dir === "in") return [pos - sign * size, pos];
    if (dir === "inout") return [pos - 0.5 * sign * size, pos + 0.5 * sign * size];
    return [pos, pos + sign * size];
  }

  function updateDynamicTicks(ax, forceDynamic) {
    if (!ax || !ax.dynamic_ticks || ax.is_3d || !ax.tick_geom) return;
    const v = view2d.get(ax.axes_id);
    if (!v) return;
    const isTransformed = !!forceDynamic || !!ax._streamBoundsUpdated || Math.abs(v.zx - 1) > 1e-5 || Math.abs(v.zy - 1) > 1e-5 || Math.abs(v.tx) > 0.05 || Math.abs(v.ty) > 0.05;
    const staticTicksX = svg.querySelector('[data-mp-static-ticks-x="' + ax.axes_id + '"]');
    const staticTicksY = svg.querySelector('[data-mp-static-ticks-y="' + ax.axes_id + '"]');
    const staticGrid = svg.querySelector('[data-mp-static-grid="' + ax.axes_id + '"]');
    const dynTicks = svg.querySelector('[data-mp-dyn-ax="' + ax.axes_id + '"]');
    const dynGrid = svg.querySelector('[data-mp-dyn-grid="' + ax.axes_id + '"]');

    if (!isTransformed) {
      if (staticTicksX) staticTicksX.style.display = "";
      if (staticTicksY) staticTicksY.style.display = "";
      if (staticGrid) staticGrid.style.display = "";
      if (dynTicks) while (dynTicks.firstChild) dynTicks.removeChild(dynTicks.firstChild);
      if (dynGrid) while (dynGrid.firstChild) dynGrid.removeChild(dynGrid.firstChild);
      return;
    }

    if (staticTicksX) staticTicksX.style.display = "none";
    if (staticTicksY) staticTicksY.style.display = "none";
    if (staticGrid) staticGrid.style.display = "none";
    if (dynTicks) while (dynTicks.firstChild) dynTicks.removeChild(dynTicks.firstChild);
    if (dynGrid) while (dynGrid.firstChild) dynGrid.removeChild(dynGrid.firstChild);

    const pb = ax.plot_box;
    const g = ax.tick_geom;
    const pBL = svg0ToData(ax, (pb.x - v.tx) / v.zx, (pb.y + pb.height - v.ty) / v.zy);
    const pTR = svg0ToData(ax, (pb.x + pb.width - v.tx) / v.zx, (pb.y - v.ty) / v.zy);
    const targetX = Math.max(2, Math.min(8, Math.round(pb.width / ((ax.xscale && ax.xscale.kind === "datetime") ? 58 : 44))));
    const targetY = Math.max(2, Math.min(8, Math.round(pb.height / 32)));

    const xTicks = computeNiceTicks(pBL.x, pTR.x, ax.xscale, targetX, ax.x_tz_offset, ax.x_date_fmt);
    const yTicks = computeNiceTicks(pBL.y, pTR.y, ax.yscale, targetY, ax.y_tz_offset, ax.y_date_fmt);

    const tickFrag = dynTicks ? document.createDocumentFragment() : null;
    const gridFrag = dynGrid ? document.createDocumentFragment() : null;
    const refY = 0.5 * (ax.y_bounds[0] + ax.y_bounds[1]);
    const refX = 0.5 * (ax.x_bounds[0] + ax.x_bounds[1]);

    // X dynamic ticks & gridlines
    const xPosList = [];
    for (let i = 0; i < xTicks.length; i++) {
      const sp0 = dataToSvg0(ax, xTicks[i].value, refY);
      const px = v.tx + v.zx * sp0.x;
      if (Number.isFinite(px) && px >= pb.x - 0.5 && px <= pb.x + pb.width + 0.5) {
        xPosList.push({ px: px, label: xTicks[i].label });
      }
    }
    xPosList.sort(function(a, b) { return a.px - b.px; });

    const xOnTop = ax.x_tick_side === "top";
    const xTickOut = (g.x_tick_width > 0 && g.x_tick_dir !== "in") ? g.x_tick_len : 0;
    const fsX = ax.x_tick_font_size || 8;
    const rotX = -(g.tick_rotation_x || 0);
    const cosX = Math.abs(Math.cos(rotX * Math.PI / 180));
    const anchorY = xOnTop
      ? (g.x_tick_y - xTickOut - g.tick_pad - 0.5 * fsX * cosX)
      : (g.x_tick_y + xTickOut + g.tick_pad + 0.5 * fsX * cosX);
    let xAnchor = "middle";
    if (rotX > 1e-6) xAnchor = xOnTop ? "end" : "start";
    else if (rotX < -1e-6) xAnchor = xOnTop ? "start" : "end";

    let lastXLabelRight = -Infinity;
    for (let i = 0; i < xPosList.length; i++) {
      const item = xPosList[i];
      if (gridFrag && g.grid_x) {
        gridFrag.appendChild(svgEl("line", {
          x1: item.px.toFixed(2), y1: pb.y.toFixed(2),
          x2: item.px.toFixed(2), y2: (pb.y + pb.height).toFixed(2),
          stroke: g.grid_color, "stroke-width": g.grid_linewidth.toFixed(2),
          "stroke-opacity": g.grid_alpha < 0.999 ? g.grid_alpha.toFixed(3) : null,
          "stroke-dasharray": g.grid_dasharray || null
        }));
      }
      if (tickFrag) {
        if (g.x_tick_len > 0 && g.x_tick_width > 0) {
          const ends = tickEndpointsJs(g.x_tick_y, g.x_tick_len, g.x_tick_dir, !xOnTop);
          tickFrag.appendChild(svgEl("line", {
            x1: item.px.toFixed(2), y1: ends[0].toFixed(2),
            x2: item.px.toFixed(2), y2: ends[1].toFixed(2),
            stroke: ax.x_tick_color, "stroke-width": g.x_tick_width.toFixed(2),
            class: tickChromeClass(ax.adaptive_x_ticks, "stroke")
          }));
        }
        if (ax.show_x_ticklabels && item.label) {
          const estW = item.label.length * fsX * 0.56 + 4;
          const canDraw = Math.abs(rotX) > 1e-6 || (item.px - 0.5 * estW >= lastXLabelRight);
          if (canDraw) {
            const attrs = {
              x: item.px.toFixed(2), y: anchorY.toFixed(2),
              "font-size": fsX.toFixed(2), "font-family": ax.x_tick_font_family,
              fill: ax.x_tick_label_color || ax.x_tick_color, "text-anchor": xAnchor, "dominant-baseline": "central",
              class: tickChromeClass(ax.adaptive_x_labels, "text")
            };
            if (Math.abs(rotX) > 1e-6) {
              attrs.transform = "rotate(" + rotX.toFixed(2) + ", " + item.px.toFixed(2) + ", " + anchorY.toFixed(2) + ")";
            }
            tickFrag.appendChild(svgEl("text", attrs, item.label));
            lastXLabelRight = item.px + 0.5 * estW;
          }
        }
      }
    }

    // Y dynamic ticks & gridlines
    const yPosList = [];
    for (let i = 0; i < yTicks.length; i++) {
      const sp0 = dataToSvg0(ax, refX, yTicks[i].value);
      const py = v.ty + v.zy * sp0.y;
      if (Number.isFinite(py) && py >= pb.y - 0.5 && py <= pb.y + pb.height + 0.5) {
        yPosList.push({ py: py, label: yTicks[i].label });
      }
    }
    yPosList.sort(function(a, b) { return a.py - b.py; });

    const yOnRight = ax.y_tick_side === "right";
    const yTickOut = (g.y_tick_width > 0 && g.y_tick_dir !== "in") ? g.y_tick_len : 0;
    const fsY = ax.y_tick_font_size || ax.x_tick_font_size || 8;
    const rotY = -(g.tick_rotation_y || 0);
    const yColor = ax.y_tick_color || ax.x_tick_color;
    const yLabelColor = ax.y_tick_label_color || yColor;
    const labelX = yOnRight ? (g.y_tick_x + yTickOut + g.tick_pad) : (g.y_tick_x - yTickOut - g.tick_pad);
    const yAnchor = yOnRight ? "start" : "end";

    let lastYLabelBottom = -Infinity;
    for (let i = 0; i < yPosList.length; i++) {
      const item = yPosList[i];
      if (gridFrag && g.grid_y) {
        gridFrag.appendChild(svgEl("line", {
          x1: pb.x.toFixed(2), y1: item.py.toFixed(2),
          x2: (pb.x + pb.width).toFixed(2), y2: item.py.toFixed(2),
          stroke: g.grid_color, "stroke-width": g.grid_linewidth.toFixed(2),
          "stroke-opacity": g.grid_alpha < 0.999 ? g.grid_alpha.toFixed(3) : null,
          "stroke-dasharray": g.grid_dasharray || null
        }));
      }
      if (tickFrag) {
        if (g.y_tick_len > 0 && g.y_tick_width > 0) {
          const ends = tickEndpointsJs(g.y_tick_x, g.y_tick_len, g.y_tick_dir, yOnRight);
          tickFrag.appendChild(svgEl("line", {
            x1: ends[0].toFixed(2), y1: item.py.toFixed(2),
            x2: ends[1].toFixed(2), y2: item.py.toFixed(2),
            stroke: yColor, "stroke-width": g.y_tick_width.toFixed(2),
            class: tickChromeClass(ax.adaptive_y_ticks, "stroke")
          }));
        }
        if (ax.show_y_ticklabels && item.label) {
          const canDraw = (item.py - 0.55 * fsY >= lastYLabelBottom);
          if (canDraw) {
            const attrs = {
              x: labelX.toFixed(2), y: item.py.toFixed(2),
              "font-size": fsY.toFixed(2), "font-family": ax.x_tick_font_family,
              fill: yLabelColor, "text-anchor": yAnchor, "dominant-baseline": "central",
              class: tickChromeClass(ax.adaptive_y_labels, "text")
            };
            if (Math.abs(rotY) > 1e-6) {
              attrs.transform = "rotate(" + rotY.toFixed(2) + ", " + labelX.toFixed(2) + ", " + item.py.toFixed(2) + ")";
            }
            tickFrag.appendChild(svgEl("text", attrs, item.label));
            lastYLabelBottom = item.py + 0.55 * fsY;
          }
        }
      }
    }

    if (dynGrid && gridFrag) dynGrid.appendChild(gridFrag);
    if (dynTicks && tickFrag) dynTicks.appendChild(tickFrag);
  }

  function fmtVal(v, s, dateFmt, tzOffset) {
    if (!Number.isFinite(v)) return "NaN";
    if (s && s.kind === "categorical" && Array.isArray(s.labels)) {
      const idx = Math.round(v);
      if (Math.abs(v - idx) < 0.35 && idx >= 0 && idx < s.labels.length) {
        return s.labels[idx];
      }
    }
    if (s && s.kind === "datetime") {
      try {
        const tz = Number.isFinite(tzOffset) ? tzOffset : 0;
        const d = new Date((v + tz) * 1000);
        if (dateFmt) return formatStrftime(d, dateFmt);
        return d.toISOString().slice(0, 19).replace("T", " ");
      } catch (_) {}
    }
    const av = Math.abs(v);
    const num = (av !== 0 && (av >= 1e5 || av < 1e-3))
      ? v.toExponential(3)
      : Number(v.toPrecision(5)).toString();
    if (s && (s.kind === "sine_lat" || s.kind === "mercator_lat")) {
      return num + "\u00b0";
    }
    return num;
  }

  function findAxes2dAt(sx, sy) {
    for (let i = all2dAxes.length - 1; i >= 0; i--) {
      const ax = all2dAxes[i];
      const pb = ax.plot_box;
      if (sx >= pb.x && sx <= pb.x + pb.width && sy >= pb.y && sy <= pb.y + pb.height) {
        return ax;
      }
    }
    return null;
  }

  function apply2dTransform(axesId, skipLinks) {
    const v = view2d.get(axesId);
    if (!v) return;
    const layer = svg.querySelector('[data-mp-zoom-layer="' + axesId + '"]');
    if (layer) {
      if (Math.abs(v.zx - 1) < 1e-6 && Math.abs(v.zy - 1) < 1e-6 && Math.abs(v.tx) < 1e-4 && Math.abs(v.ty) < 1e-4) {
        layer.removeAttribute("transform");
      } else {
        layer.setAttribute("transform", "translate(" + v.tx.toFixed(3) + "," + v.ty.toFixed(3) + ") scale(" + v.zx.toFixed(5) + "," + v.zy.toFixed(5) + ")");
      }
    }
    const ax = axes2dById.get(axesId);
    if (ax) updateDynamicTicks(ax);
    if (!skipLinks && controlsHandle && typeof controlsHandle.syncAxisLinks === "function") {
      controlsHandle.syncAxisLinks(axesId);
    }
  }

  function update2dStatus(ax) {
    if (!statusEl || !ax) return;
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const pb = ax.plot_box;
    const p0 = svg0ToData(ax, (pb.x - v.tx) / v.zx, (pb.y + pb.height - v.ty) / v.zy);
    const p1 = svg0ToData(ax, (pb.x + pb.width - v.tx) / v.zx, (pb.y - v.ty) / v.zy);
    const isZoomed = Math.abs(v.zx - 1) > 1e-3 || Math.abs(v.zy - 1) > 1e-3 || Math.abs(v.tx) > 0.1 || Math.abs(v.ty) > 0.1;
    if (isZoomed) {
      if (ax.projection === "geo" && ax.geo) {
        const gb = geoVisibleBounds(ax, { xlim: [p0.x, p1.x], ylim: [p0.y, p1.y] });
        if (gb) {
          const dms = !!ax.geo.dms;
          statusEl.textContent = "lat: [" + fmtDeg(gb.latlim[0], "N", "S", dms) + ", " + fmtDeg(gb.latlim[1], "N", "S", dms) + "]  lon: [" + fmtDeg(gb.lonlim[0], "E", "W", dms) + ", " + fmtDeg(gb.lonlim[1], "E", "W", dms) + "] (" + v.zx.toFixed(1) + "x)";
          return;
        }
      }
      statusEl.textContent = "x: [" + fmtVal(p0.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset) + ", " + fmtVal(p1.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset) + "]  y: [" + fmtVal(p0.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset) + ", " + fmtVal(p1.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset) + "] (" + v.zx.toFixed(1) + "x)";
    } else {
      statusEl.textContent = defaultHint;
    }
  }

  function hideHover() {
    if (tooltip) tooltip.style.display = "none";
    if (xhairV) xhairV.style.display = "none";
    if (xhairH) xhairH.style.display = "none";
    if (snapDot) snapDot.style.display = "none";
  }

  function hideZoomBox() {
    if (zoomBox) zoomBox.style.display = "none";
  }

  // 2D Hover, Tap-to-Inspect, Pan, Pinch-Zoom, Box-Zoom, Box-Select, Lasso, Wheel-Zoom, Double-Click/Double-Tap Reset
  const active2dPointers = new Map();
  let panState = null;
  let boxState = null;
  let lassoState = null;
  let pinch2d = null;
  let wasPinch2d = false;
  let touchDown2d = null;
  let lastTapTime2d = 0;
  let lastTapX2d = 0;
  let lastTapY2d = 0;

  function inspect2dAt(clientX, clientY) {
    const p = clientToSvg(clientX, clientY);
    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) { hideHover(); return false; }
    lastActive2dId = ax.axes_id;

    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const sx0 = (p.x - v.tx) / v.zx;
    const sy0 = (p.y - v.ty) / v.zy;
    const dataPt = svg0ToData(ax, sx0, sy0);

    // Crosshair positioned in stage CSS coordinates
    const stageRect = stage.getBoundingClientRect();
    const pxLeft = clientX - stageRect.left;
    const pxTop = clientY - stageRect.top;
    if (crosshairEnabled && xhairV && xhairH) {
      xhairV.style.display = "block";
      xhairH.style.display = "block";
      xhairV.style.left = pxLeft.toFixed(1) + "px";
      xhairH.style.top = pxTop.toFixed(1) + "px";
    } else {
      if (xhairV) xhairV.style.display = "none";
      if (xhairH) xhairH.style.display = "none";
    }

    // Nearest series point lookup (snapped tooltip + highlight ring)
    let best = null;
    let bestDist = 26; // SVG pt radius
    for (const ser of (ax.series_2d || [])) {
      if (hiddenSeries.has(ax.axes_id + ":" + ser.series_idx)) continue;
      const pts = ser.points || [];
      for (let i = 0; i < pts.length; i++) {
        const sp0 = dataToSvg0(ax, pts[i][0], pts[i][1]);
        const spx = v.tx + v.zx * sp0.x;
        const spy = v.ty + v.zy * sp0.y;
        const d = Math.hypot(spx - p.x, spy - p.y);
        if (d < bestDist) {
          bestDist = d;
          best = {
            series: ser,
            pointIdx: sourcePointIdx(ser, i),
            x: pts[i][0],
            y: pts[i][1],
            lonlat: (ser.lonlat && ser.lonlat[i]) ? ser.lonlat[i] : null,
            sx: ax.xscale,
            sy: ax.yscale,
            spx: spx,
            spy: spy
          };
        }
      }
    }
    if (ax.twin_x) {
      const txId = ax.twin_x.axes_id;
      for (const ser of (ax.twin_x.series_2d || [])) {
        if (txId != null && hiddenSeries.has(txId + ":" + ser.series_idx)) continue;
        const pts = ser.points || [];
        for (let i = 0; i < pts.length; i++) {
          const sp0 = twinToSvg0(ax, ax.twin_x, pts[i][0], pts[i][1], true);
          const spx = v.tx + v.zx * sp0.x;
          const spy = v.ty + v.zy * sp0.y;
          const d = Math.hypot(spx - p.x, spy - p.y);
          if (d < bestDist) {
            bestDist = d;
            best = { series: ser, x: pts[i][0], y: pts[i][1], sx: ax.xscale, sy: ax.twin_x.scale, spx: spx, spy: spy };
          }
        }
      }
    }
    if (ax.twin_y) {
      const tyId = ax.twin_y.axes_id;
      for (const ser of (ax.twin_y.series_2d || [])) {
        if (tyId != null && hiddenSeries.has(tyId + ":" + ser.series_idx)) continue;
        const pts = ser.points || [];
        for (let i = 0; i < pts.length; i++) {
          const sp0 = twinToSvg0(ax, ax.twin_y, pts[i][0], pts[i][1], false);
          const spx = v.tx + v.zx * sp0.x;
          const spy = v.ty + v.zy * sp0.y;
          const d = Math.hypot(spx - p.x, spy - p.y);
          if (d < bestDist) {
            bestDist = d;
            best = { series: ser, x: pts[i][0], y: pts[i][1], sx: ax.twin_y.scale, sy: ax.yscale, spx: spx, spy: spy };
          }
        }
      }
    }

    if (snapDot) {
      if (best) {
        snapDot.style.display = "block";
        snapDot.style.left = ((best.spx / figW) * stageRect.width).toFixed(1) + "px";
        snapDot.style.top = ((best.spy / figH) * stageRect.height).toFixed(1) + "px";
        snapDot.style.borderColor = best.series.color || "#2b5b84";
      } else {
        snapDot.style.display = "none";
      }
    }

    const geoCursor = (ax.projection === "geo" && ax.geo) ? geoUnproject(ax.geo, dataPt.x, dataPt.y) : null;
    const geoBest = (best && best.lonlat) ? { lon: best.lonlat[0], lat: best.lonlat[1] } : null;
    const taylorCursor = (ax.projection === "taylor") ? computeTaylorReadout(ax, dataPt.x, dataPt.y) : null;
    const taylorBest = (ax.projection === "taylor" && best) ? computeTaylorReadout(ax, best.x, best.y) : null;

    if (tooltip) {
      let html = "";
      if (best) {
        const lbl = best.series.label ? best.series.label : ("Series " + (best.series.series_idx + 1));
        if (geoBest) {
          html += "<div><span class=\"mp-swatch-dot\" style=\"background:" + escapeHtml(best.series.color) + "\"></span><b>" +
            escapeHtml(lbl) + "</b>: " + escapeHtml(fmtLonLat(geoBest.lon, geoBest.lat, !!(ax.geo && ax.geo.dms))) + "</div>";
        } else if (taylorBest) {
          html += "<div><span class=\"mp-swatch-dot\" style=\"background:" + escapeHtml(best.series.color) + "\"></span><b>" +
            escapeHtml(lbl) + "</b>: R=" + taylorBest.corr.toFixed(3) + ", std=" + fmtVal(taylorBest.std, ax.xscale) +
            (taylorBest.rmsd !== null ? (", RMSD=" + fmtVal(taylorBest.rmsd, ax.xscale)) : "") + "</div>";
        } else {
          html += "<div><span class=\"mp-swatch-dot\" style=\"background:" + escapeHtml(best.series.color) + "\"></span><b>" +
            escapeHtml(lbl) + "</b>: (" + escapeHtml(fmtVal(best.x, best.sx, ax.x_date_fmt, ax.x_tz_offset)) + ", " + escapeHtml(fmtVal(best.y, best.sy, ax.y_date_fmt, ax.y_tz_offset)) + ")</div>";
        }
      }
      if (ax.projection === "polar") {
        const deg = (dataPt.x * 180 / Math.PI).toFixed(1);
        html += "<div><b>\u03b8:</b> " + escapeHtml(fmtVal(dataPt.x, ax.xscale)) + " rad (" + deg + "\u00b0) &nbsp;<b>r:</b> " + escapeHtml(fmtVal(dataPt.y, ax.yscale)) + "</div>";
      } else if (ax.projection === "geo" && geoCursor) {
        html += "<div><b>lat/lon:</b> " + escapeHtml(fmtLonLat(geoCursor.lon, geoCursor.lat, !!(ax.geo && ax.geo.dms))) + "</div>";
      } else if (ax.projection === "taylor" && taylorCursor) {
        html += "<div><b>R:</b> " + taylorCursor.corr.toFixed(3) + " &nbsp;<b>std:</b> " + escapeHtml(fmtVal(taylorCursor.std, ax.xscale)) +
          (taylorCursor.rmsd !== null ? (" &nbsp;<b>RMSD:</b> " + escapeHtml(fmtVal(taylorCursor.rmsd, ax.xscale))) : "") + "</div>";
      } else {
        html += "<div><b>x:</b> " + escapeHtml(fmtVal(dataPt.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset)) + " &nbsp;<b>y:</b> " + escapeHtml(fmtVal(dataPt.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset)) + "</div>";
      }
      if (ax.twin_x) {
        const y2 = twinValueAt(ax, ax.twin_x, sx0, sy0, true);
        html += "<div><b>y2:</b> " + escapeHtml(fmtVal(y2, ax.twin_x.scale)) + "</div>";
      }
      if (ax.twin_y) {
        const x2 = twinValueAt(ax, ax.twin_y, sx0, sy0, false);
        html += "<div><b>x2:</b> " + escapeHtml(fmtVal(x2, ax.twin_y.scale)) + "</div>";
      }
      tooltip.innerHTML = html;
      tooltip.style.display = "block";
      const tw = tooltip.offsetWidth || 130;
      const th = tooltip.offsetHeight || 36;
      const anchorX = best ? ((best.spx / figW) * stageRect.width) : pxLeft;
      const anchorY = best ? ((best.spy / figH) * stageRect.height) : pxTop;
      const left = (anchorX + 12 + tw > stageRect.width) ? Math.max(4, anchorX - tw - 10) : anchorX + 12;
      const top = (anchorY - 12 - th < 4) ? anchorY + 14 : anchorY - th - 8;
      tooltip.style.left = left.toFixed(1) + "px";
      tooltip.style.top = top.toFixed(1) + "px";
    }
    if (statusEl) {
      if (best) {
        const lbl = best.series.label ? best.series.label : ("Series " + (best.series.series_idx + 1));
        if (geoBest) {
          statusEl.textContent = lbl + " (" + fmtLonLat(geoBest.lon, geoBest.lat, !!(ax.geo && ax.geo.dms)) + ")";
        } else if (taylorBest) {
          statusEl.textContent = lbl + " (R=" + taylorBest.corr.toFixed(3) + ", std=" + fmtVal(taylorBest.std, ax.xscale) + (taylorBest.rmsd !== null ? (", RMSD=" + fmtVal(taylorBest.rmsd, ax.xscale)) : "") + ")";
        } else {
          statusEl.textContent = lbl + " (" + fmtVal(best.x, best.sx, ax.x_date_fmt, ax.x_tz_offset) + ", " + fmtVal(best.y, best.sy, ax.y_date_fmt, ax.y_tz_offset) + ")";
        }
      } else if (ax.projection === "polar") {
        statusEl.textContent = "\u03b8=" + (dataPt.x * 180 / Math.PI).toFixed(1) + "\u00b0, r=" + fmtVal(dataPt.y, ax.yscale);
      } else if (ax.projection === "geo" && geoCursor) {
        statusEl.textContent = fmtLonLat(geoCursor.lon, geoCursor.lat, !!(ax.geo && ax.geo.dms));
      } else if (ax.projection === "taylor" && taylorCursor) {
        statusEl.textContent = "R=" + taylorCursor.corr.toFixed(3) + ", std=" + fmtVal(taylorCursor.std, ax.xscale) + (taylorCursor.rmsd !== null ? (", RMSD=" + fmtVal(taylorCursor.rmsd, ax.xscale)) : "");
      } else {
        statusEl.textContent = "x=" + fmtVal(dataPt.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset) + ", y=" + fmtVal(dataPt.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset);
      }
    }
    const hoverDetail = {
      container_id: meta.container_id,
      axes_id: ax.axes_id,
      projection: ax.projection,
      x: best ? best.x : dataPt.x,
      y: best ? best.y : dataPt.y,
      data_x: dataPt.x,
      data_y: dataPt.y,
      screen_x: best ? best.spx : p.x,
      screen_y: best ? best.spy : p.y,
      distance_px: best && Number.isFinite(best.dist) ? best.dist : null,
      snapped: !!best,
      series_idx: best ? best.series.series_idx : null,
      series_index: best ? best.series.series_idx : null,
      point_idx: best ? (best.pointIdx != null ? best.pointIdx : null) : null,
      point_index: best ? (best.pointIdx != null ? best.pointIdx : null) : null,
      label: best ? (best.series.label || null) : null,
      series_label: best ? (best.series.label || null) : null
    };
    if (geoBest || geoCursor) {
      const g = geoBest || geoCursor;
      hoverDetail.lon = g.lon;
      hoverDetail.lat = g.lat;
    }
    if (taylorBest || taylorCursor) {
      const t = taylorBest || taylorCursor;
      hoverDetail.std = t.std;
      hoverDetail.corr = t.corr;
      if (t.rmsd !== null) hoverDetail.rmsd = t.rmsd;
    }
    dispatchPlotatoEvent("plotato:hover", hoverDetail);
    return true;
  }

  svg.addEventListener("pointerdown", function(e) {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (e.target && e.target.closest && e.target.closest("[data-mp-legend-item]")) return;
    if (root && typeof root.focus === "function") {
      try { root.focus({ preventScroll: true }); } catch (_) { try { root.focus(); } catch (__) {} }
    }
    const p = clientToSvg(e.clientX, e.clientY);
    active2dPointers.set(e.pointerId, {
      clientX: e.clientX,
      clientY: e.clientY,
      sx: p.x,
      sy: p.y,
      pointerType: e.pointerType
    });

    if (active2dPointers.size === 2) {
      panState = null;
      boxState = null;
      if (lassoState) { removeDraftLassoPolygon(); lassoState = null; }
      touchDown2d = null;
      wasPinch2d = true;
      hideZoomBox();
      hideHover();
      const entries = Array.from(active2dPointers.entries());
      const id1 = entries[0][0], p1 = entries[0][1];
      const id2 = entries[1][0], p2 = entries[1][1];
      const midX = 0.5 * (p1.sx + p2.sx);
      const midY = 0.5 * (p1.sy + p2.sy);
      const ax = findAxes2dAt(midX, midY) || findAxes2dAt(p1.sx, p1.sy) || findAxes2dAt(p2.sx, p2.sy);
      if (ax) {
        lastActive2dId = ax.axes_id;
        const v = view2d.get(ax.axes_id);
        const startDist = Math.max(1e-3, Math.hypot(p2.sx - p1.sx, p2.sy - p1.sy));
        pinch2d = {
          id1: id1,
          id2: id2,
          axesId: ax.axes_id,
          ax: ax,
          startDist: startDist,
          startMidX: midX,
          startMidY: midY,
          origZx: v.zx,
          origZy: v.zy,
          origTx: v.tx,
          origTy: v.ty
        };
      }
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }

    if (active2dPointers.size > 2) {
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }

    wasPinch2d = false;
    if (e.pointerType === "touch") {
      touchDown2d = { pointerId: e.pointerId, clientX: e.clientX, clientY: e.clientY };
    } else {
      touchDown2d = null;
    }

    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) {
      if (e.pointerType !== "touch") active2dPointers.delete(e.pointerId);
      return;
    }
    lastActive2dId = ax.axes_id;
    if (lassoMode) {
      removeDraftLassoPolygon();
      const pb = ax.plot_box;
      const cx0 = Math.min(pb.x + pb.width, Math.max(pb.x, p.x));
      const cy0 = Math.min(pb.y + pb.height, Math.max(pb.y, p.y));
      const polyEl = svgEl("polygon", {
        "class": "plotato-lasso",
        "data-mp-lasso-draft": "1",
        points: cx0.toFixed(2) + "," + cy0.toFixed(2)
      });
      svg.appendChild(polyEl);
      lassoState = {
        axesId: ax.axes_id,
        ax: ax,
        pointerId: e.pointerId,
        svgPts: [[cx0, cy0]],
        polyEl: polyEl
      };
      hideHover();
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }
    if (boxSelectMode) {
      boxState = { axesId: ax.axes_id, ax: ax, x0: p.x, y0: p.y, x1: p.x, y1: p.y, zoomOnRelease: false };
      hideHover();
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }
    if (boxZoomMode || e.shiftKey) {
      boxState = { axesId: ax.axes_id, ax: ax, x0: p.x, y0: p.y, x1: p.x, y1: p.y, zoomOnRelease: true };
      hideHover();
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }
    const v = view2d.get(ax.axes_id);
    const dragHit = findNearest2dPoint(ax, p.x, p.y, 18);
    const startData = svg0ToData(ax, (p.x - v.tx) / v.zx, (p.y - v.ty) / v.zy);
    let dragCaptured = false;
    if (dragHit) {
      const startEv = dispatchPlotatoEvent("plotato:drag", {
        container_id: meta.container_id,
        phase: "start",
        axes_id: ax.axes_id,
        series_idx: dragHit.series.series_idx,
        series_index: dragHit.series.series_idx,
        series_label: dragHit.series.label || null,
        point_idx: dragHit.pointIdx,
        point_index: dragHit.pointIdx,
        start_x: startData.x,
        start_y: startData.y,
        x: startData.x,
        y: startData.y,
        dx: 0,
        dy: 0,
        screen_x: p.x,
        screen_y: p.y,
        snapped: true
      }, true);
      dragCaptured = !!(startEv && startEv.defaultPrevented);
    }
    panState = {
      axesId: ax.axes_id,
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      startX: p.x,
      startY: p.y,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startData: startData,
      dragHit: dragHit,
      dragCaptured: dragCaptured,
      origTx: v.tx,
      origTy: v.ty,
      ax: ax,
      moved: false,
      maxMovePx: 0
    };
    if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
  });

  svg.addEventListener("pointermove", function(e) {
    const p = clientToSvg(e.clientX, e.clientY);
    if (active2dPointers.has(e.pointerId)) {
      active2dPointers.set(e.pointerId, {
        clientX: e.clientX,
        clientY: e.clientY,
        sx: p.x,
        sy: p.y,
        pointerType: e.pointerType
      });
    }

    if (pinch2d && active2dPointers.size >= 2) {
      const p1 = active2dPointers.get(pinch2d.id1);
      const p2 = active2dPointers.get(pinch2d.id2);
      if (p1 && p2) {
        const midX = 0.5 * (p1.sx + p2.sx);
        const midY = 0.5 * (p1.sy + p2.sy);
        const curDist = Math.max(1e-3, Math.hypot(p2.sx - p1.sx, p2.sy - p1.sy));
        const scale = curDist / Math.max(1e-3, pinch2d.startDist);
        const nextZx = Math.min(80, Math.max(0.2, pinch2d.origZx * scale));
        const nextZy = Math.min(80, Math.max(0.2, pinch2d.origZy * scale));
        const v = view2d.get(pinch2d.axesId);
        v.zx = nextZx;
        v.zy = nextZy;
        v.tx = midX - (pinch2d.startMidX - pinch2d.origTx) * (nextZx / pinch2d.origZx);
        v.ty = midY - (pinch2d.startMidY - pinch2d.origTy) * (nextZy / pinch2d.origZy);
        apply2dTransform(pinch2d.axesId);
        update2dStatus(pinch2d.ax);
        hideHover();
      }
      return;
    }

    if (lassoState && lassoState.pointerId === e.pointerId) {
      const pb = lassoState.ax.plot_box;
      const cx = Math.min(pb.x + pb.width, Math.max(pb.x, p.x));
      const cy = Math.min(pb.y + pb.height, Math.max(pb.y, p.y));
      const last = lassoState.svgPts[lassoState.svgPts.length - 1];
      if (!last || Math.hypot(cx - last[0], cy - last[1]) >= 1.5) {
        lassoState.svgPts.push([cx, cy]);
        if (lassoState.polyEl) {
          lassoState.polyEl.setAttribute(
            "points",
            lassoState.svgPts.map(function(q) { return q[0].toFixed(2) + "," + q[1].toFixed(2); }).join(" ")
          );
        }
      }
      hideHover();
      return;
    }

    if (boxState) {
      const pb = boxState.ax.plot_box;
      boxState.x1 = Math.min(pb.x + pb.width, Math.max(pb.x, p.x));
      boxState.y1 = Math.min(pb.y + pb.height, Math.max(pb.y, p.y));
      if (zoomBox) {
        const sr = stage.getBoundingClientRect();
        const xMin = Math.min(boxState.x0, boxState.x1);
        const xMax = Math.max(boxState.x0, boxState.x1);
        const yMin = Math.min(boxState.y0, boxState.y1);
        const yMax = Math.max(boxState.y0, boxState.y1);
        zoomBox.style.display = "block";
        zoomBox.style.left = ((xMin / figW) * sr.width).toFixed(1) + "px";
        zoomBox.style.top = ((yMin / figH) * sr.height).toFixed(1) + "px";
        zoomBox.style.width = Math.max(1, ((xMax - xMin) / figW) * sr.width).toFixed(1) + "px";
        zoomBox.style.height = Math.max(1, ((yMax - yMin) / figH) * sr.height).toFixed(1) + "px";
      }
      hideHover();
      return;
    }
    if (panState && panState.pointerId === e.pointerId) {
      const movePx = Math.hypot(e.clientX - panState.startClientX, e.clientY - panState.startClientY);
      if (movePx > panState.maxMovePx) panState.maxMovePx = movePx;
      if (panState.pointerType === "touch" && !panState.moved) {
        if (movePx <= 6) return;
        panState.moved = true;
      }
      const v = view2d.get(panState.axesId);
      if (panState.dragHit) {
        const curData = svg0ToData(panState.ax, (p.x - v.tx) / v.zx, (p.y - v.ty) / v.zy);
        const moveEv = dispatchPlotatoEvent("plotato:drag", {
          container_id: meta.container_id,
          phase: "move",
          axes_id: panState.axesId,
          series_idx: panState.dragHit.series.series_idx,
          series_index: panState.dragHit.series.series_idx,
          series_label: panState.dragHit.series.label || null,
          point_idx: panState.dragHit.pointIdx,
          point_index: panState.dragHit.pointIdx,
          start_x: panState.startData.x,
          start_y: panState.startData.y,
          x: curData.x,
          y: curData.y,
          dx: curData.x - panState.startData.x,
          dy: curData.y - panState.startData.y,
          screen_x: p.x,
          screen_y: p.y,
          snapped: true
        }, true);
        if (moveEv && moveEv.defaultPrevented) {
          panState.dragCaptured = true;
        }
      }
      if (panState.dragCaptured) {
        hideHover();
        return;
      }
      v.tx = panState.origTx + (p.x - panState.startX);
      v.ty = panState.origTy + (p.y - panState.startY);
      apply2dTransform(panState.axesId);
      update2dStatus(panState.ax);
      hideHover();
      return;
    }

    if (e.pointerType === "touch") return;
    inspect2dAt(e.clientX, e.clientY);
  });

  svg.addEventListener("pointerup", function(e) {
    active2dPointers.delete(e.pointerId);
    if (svg.releasePointerCapture) {
      try { svg.releasePointerCapture(e.pointerId); } catch (_) {}
    }
    if (pinch2d) {
      if (active2dPointers.size < 2) pinch2d = null;
      if (active2dPointers.size === 0) wasPinch2d = false;
      return;
    }
    if (lassoState && lassoState.pointerId === e.pointerId) {
      const finished = lassoState;
      lassoState = null;
      if (finished.svgPts.length >= 3) {
        const oldPolys = svg.querySelectorAll('[data-mp-lasso="1"]');
        for (let i = 0; i < oldPolys.length; i++) {
          if (oldPolys[i].parentNode) oldPolys[i].parentNode.removeChild(oldPolys[i]);
        }
        if (finished.polyEl) {
          finished.polyEl.removeAttribute("data-mp-lasso-draft");
          finished.polyEl.setAttribute("data-mp-lasso", "1");
        }
        emit2dSelectLasso(finished.ax, finished.svgPts);
      } else {
        removeDraftLassoPolygon();
      }
      if (active2dPointers.size === 0) wasPinch2d = false;
      return;
    }
    if (boxState) {
      hideZoomBox();
      const pb = boxState.ax.plot_box;
      const xMin = Math.min(boxState.x0, boxState.x1);
      const xMax = Math.max(boxState.x0, boxState.x1);
      const yMin = Math.min(boxState.y0, boxState.y1);
      const yMax = Math.max(boxState.y0, boxState.y1);
      if ((xMax - xMin) >= 4 && (yMax - yMin) >= 4) {
        emit2dSelectBox(boxState.ax, xMin, xMax, yMin, yMax, !boxState.zoomOnRelease || linkedBrushEnabled);
        if (boxState.zoomOnRelease) {
          const v = view2d.get(boxState.axesId);
          const u0 = (xMin - v.tx) / v.zx;
          const u1 = (xMax - v.tx) / v.zx;
          const w0 = (yMin - v.ty) / v.zy;
          const w1 = (yMax - v.ty) / v.zy;
          const nextZx = Math.min(200, Math.max(0.2, pb.width / Math.max(1e-6, u1 - u0)));
          const nextZy = Math.min(200, Math.max(0.2, pb.height / Math.max(1e-6, w1 - w0)));
          v.zx = nextZx;
          v.zy = nextZy;
          v.tx = pb.x - nextZx * u0;
          v.ty = pb.y - nextZy * w0;
          apply2dTransform(boxState.axesId);
          update2dStatus(boxState.ax);
          emit2dZoom(boxState.ax, false);
        }
      }
      boxState = null;
      if (active2dPointers.size === 0) wasPinch2d = false;
      return;
    }
    const endedPan = (panState && panState.pointerId === e.pointerId) ? panState : null;
    if (endedPan) panState = null;

    if (endedPan && endedPan.dragHit && (endedPan.maxMovePx >= 3 || endedPan.dragCaptured)) {
      const pEnd = clientToSvg(e.clientX, e.clientY);
      const vEnd = view2d.get(endedPan.axesId) || { zx: 1, zy: 1, tx: 0, ty: 0 };
      const endData = svg0ToData(endedPan.ax, (pEnd.x - vEnd.tx) / vEnd.zx, (pEnd.y - vEnd.ty) / vEnd.zy);
      dispatchPlotatoEvent("plotato:drag", {
        container_id: meta.container_id,
        phase: "end",
        axes_id: endedPan.axesId,
        series_idx: endedPan.dragHit.series.series_idx,
        series_index: endedPan.dragHit.series.series_idx,
        series_label: endedPan.dragHit.series.label || null,
        point_idx: endedPan.dragHit.pointIdx,
        point_index: endedPan.dragHit.pointIdx,
        start_x: endedPan.startData.x,
        start_y: endedPan.startData.y,
        x: endData.x,
        y: endData.y,
        dx: endData.x - endedPan.startData.x,
        dy: endData.y - endedPan.startData.y,
        screen_x: pEnd.x,
        screen_y: pEnd.y,
        snapped: true
      });
    }

    if (endedPan && !endedPan.dragCaptured && endedPan.maxMovePx >= 6) {
      emit2dZoom(endedPan.ax, false);
    } else if (endedPan && !endedPan.dragCaptured && e.pointerType !== "touch" && endedPan.maxMovePx < 6) {
      emit2dClick(endedPan.ax, e.clientX, e.clientY);
    }

    if (e.pointerType === "touch" && !wasPinch2d) {
      const refX = endedPan ? endedPan.startClientX : (touchDown2d ? touchDown2d.clientX : e.clientX);
      const refY = endedPan ? endedPan.startClientY : (touchDown2d ? touchDown2d.clientY : e.clientY);
      const totalMove = Math.max(endedPan ? endedPan.maxMovePx : 0, Math.hypot(e.clientX - refX, e.clientY - refY));
      if (totalMove < 8) {
        const now = Date.now();
        const isDoubleTap = (now - lastTapTime2d) < 320 && Math.hypot(e.clientX - lastTapX2d, e.clientY - lastTapY2d) < 28;
        const p = clientToSvg(e.clientX, e.clientY);
        const ax = findAxes2dAt(p.x, p.y);
        if (isDoubleTap && ax) {
          const v = view2d.get(ax.axes_id);
          v.zx = 1; v.zy = 1; v.tx = 0; v.ty = 0;
          apply2dTransform(ax.axes_id);
          update2dStatus(ax);
          emit2dZoom(ax, true);
          hideHover();
          lastTapTime2d = 0;
        } else {
          lastTapTime2d = now;
          lastTapX2d = e.clientX;
          lastTapY2d = e.clientY;
          if (ax) emit2dClick(ax, e.clientX, e.clientY);
          if (!inspect2dAt(e.clientX, e.clientY)) {
            if (statusEl) statusEl.textContent = defaultHint;
          }
        }
      }
    }
    if (touchDown2d && touchDown2d.pointerId === e.pointerId) touchDown2d = null;
    if (active2dPointers.size === 0) wasPinch2d = false;
  });

  svg.addEventListener("pointercancel", function(e) {
    active2dPointers.delete(e.pointerId);
    if (svg.releasePointerCapture) {
      try { svg.releasePointerCapture(e.pointerId); } catch (_) {}
    }
    pinch2d = null;
    panState = null;
    boxState = null;
    if (lassoState) { removeDraftLassoPolygon(); lassoState = null; }
    touchDown2d = null;
    if (active2dPointers.size === 0) wasPinch2d = false;
    hideZoomBox();
  });

  svg.addEventListener("pointerleave", function(e) {
    if (e.pointerType === "touch") return;
    if (!panState && !boxState && !lassoState && !pinch2d) {
      hideHover();
      if (statusEl && !activeSelection) statusEl.textContent = defaultHint;
    }
  });

  svg.addEventListener("wheel", function(e) {
    const p = clientToSvg(e.clientX, e.clientY);
    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) return;
    e.preventDefault();
    lastActive2dId = ax.axes_id;
    const v = view2d.get(ax.axes_id);
    const factor = e.deltaY < 0 ? 1.15 : (1 / 1.15);
    const nextZx = Math.min(80, Math.max(0.2, v.zx * factor));
    const nextZy = Math.min(80, Math.max(0.2, v.zy * factor));
    const rx = nextZx / v.zx;
    const ry = nextZy / v.zy;
    v.tx = p.x - (p.x - v.tx) * rx;
    v.ty = p.y - (p.y - v.ty) * ry;
    v.zx = nextZx;
    v.zy = nextZy;
    apply2dTransform(ax.axes_id);
    update2dStatus(ax);
    emit2dZoom(ax, false);
  }, { passive: false });

  svg.addEventListener("dblclick", function(e) {
    const p = clientToSvg(e.clientX, e.clientY);
    const ax = findAxes2dAt(p.x, p.y);
    if (activeSelection !== null) {
      clearBrushSelection(true);
    }
    if (!ax) return;
    lastActive2dId = ax.axes_id;
    const v = view2d.get(ax.axes_id);
    v.zx = 1; v.zy = 1; v.tx = 0; v.ty = 0;
    apply2dTransform(ax.axes_id);
    update2dStatus(ax);
    emit2dZoom(ax, true);
  });

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, function(ch) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[ch];
    });
  }

  // Interactive 3D Orbit & Zoom Canvas (static SVG kept crisp until first interaction)
  const controllers3d = [];
  for (const ax of all3dAxes) {
    if (!ax.is_3d || !ax.camera) continue;
    const initCam = ax.camera;
    const state = {
      elev: initCam.elev_deg,
      azim: initCam.azim_deg,
      dist: initCam.distance,
      fov: initCam.fov_deg,
      ortho: !!initCam.orthographic
    };
    let active3d = false;
    let rafPending = false;
    let rafId = null;
    const rgbCache = new Map();

    const canvas = document.createElement("canvas");
    canvas.className = "mp-3d-canvas";
    canvas.setAttribute("data-mp-3d-canvas", String(ax.axes_id));
    if (canvas.dataset) canvas.dataset.mp3dActive = "0";
    const pb = ax.plot_box;
    canvas.style.left = (pb.x / figW * 100).toFixed(4) + "%";
    canvas.style.top = (pb.y / figH * 100).toFixed(4) + "%";
    canvas.style.width = (pb.width / figW * 100).toFixed(4) + "%";
    canvas.style.height = (pb.height / figH * 100).toFixed(4) + "%";
    stage.appendChild(canvas);

    // Subtle HUD pill displaying azim / elev and Reset button
    const hud = document.createElement("div");
    hud.className = "mp-3d-hud";
    hud.setAttribute("data-mp-3d-hud", String(ax.axes_id));
    hud.style.left = (Math.min(96, ((pb.x + pb.width) / figW) * 100) - 0.5).toFixed(4) + "%";
    hud.style.top = (Math.max(0.5, (pb.y / figH) * 100) + 0.5).toFixed(4) + "%";
    hud.style.transform = "translateX(-100%)";
    const hudReadout = document.createElement("span");
    hudReadout.className = "mp-3d-hud-readout";
    hudReadout.setAttribute("data-mp-3d-readout", String(ax.axes_id));
    const hudResetBtn = document.createElement("button");
    hudResetBtn.type = "button";
    hudResetBtn.className = "mp-3d-hud-reset";
    hudResetBtn.setAttribute("data-mp-3d-reset", String(ax.axes_id));
    hudResetBtn.title = "Reset 3D camera";
    hudResetBtn.textContent = "Reset";
    hud.appendChild(hudReadout);
    hud.appendChild(hudResetBtn);
    stage.appendChild(hud);

    const svg3dGroup = svg.querySelector('[data-mp-3d-svg="' + ax.axes_id + '"]');

    function updateHud3d() {
      hudReadout.textContent = "azim " + state.azim.toFixed(0) + "\u00b0 / elev " + state.elev.toFixed(0) + "\u00b0";
    }
    updateHud3d();

    function emitCamera3d(isReset, skipLinks) {
      const baseDist = Math.max(0.1, initCam.distance || 2.6);
      if (!skipLinks && controlsHandle && typeof controlsHandle.syncCameraLinks === "function") {
        controlsHandle.syncCameraLinks(ax.axes_id, state);
      }
      dispatchPlotatoEvent("plotato:camera3d", {
        container_id: meta.container_id,
        axes_id: ax.axes_id,
        elev: Number(state.elev.toFixed(2)),
        azim: Number(state.azim.toFixed(2)),
        dist: Number(state.dist.toFixed(3)),
        zoom: Number((baseDist / Math.max(0.1, state.dist)).toFixed(3)),
        reset: !!isReset
      });
    }

    function hasHiddenSeriesInAxes() {
      for (const s3 of (ax.series_3d || [])) {
        if (!s3.basemap && hiddenSeries.has(ax.axes_id + ":" + s3.series_idx)) return true;
      }
      return false;
    }

    function activate3d() {
      if (!active3d) {
        active3d = true;
        if (canvas.dataset) canvas.dataset.mp3dActive = "1";
        if (svg3dGroup) svg3dGroup.style.display = "none";
      }
    }

    function deactivateToSvg3d() {
      if (svg3dGroup && !hasHiddenSeriesInAxes()) {
        active3d = false;
        if (canvas.dataset) canvas.dataset.mp3dActive = "0";
        const ctx = canvas.getContext && canvas.getContext("2d");
        if (ctx && canvas.width > 0 && canvas.height > 0) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
        svg3dGroup.style.display = "";
        return true;
      }
      return false;
    }

    function cancelPendingRaf3d() {
      if (rafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(rafId);
      }
      rafId = null;
      rafPending = false;
    }

    function scheduleRender3d() {
      activate3d();
      updateHud3d();
      if (rafPending) return;
      rafPending = true;
      if (typeof requestAnimationFrame === "function") {
        rafId = requestAnimationFrame(function() {
          rafPending = false;
          rafId = null;
          if (!active3d) return;
          render3d();
        });
      } else {
        rafPending = false;
        if (active3d) render3d();
      }
    }

    function reset3d() {
      cancelPendingRaf3d();
      state.elev = initCam.elev_deg;
      state.azim = initCam.azim_deg;
      state.dist = initCam.distance;
      updateHud3d();
      if (!deactivateToSvg3d()) {
        activate3d();
        render3d();
      }
      if (statusEl) statusEl.textContent = defaultHint;
      emitCamera3d(true);
    }

    hudResetBtn.addEventListener("click", function(e) {
      e.stopPropagation();
      reset3d();
    });

    function render3d() {
      const rect = canvas.getBoundingClientRect();
      const cssW = Math.max(10, rect.width || pb.width * 96 / 72);
      const cssH = Math.max(10, rect.height || pb.height * 96 / 72);
      const dpr = window.devicePixelRatio || 1;
      const bw = Math.max(1, Math.round(cssW * dpr));
      const bh = Math.max(1, Math.round(cssH * dpr));
      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw;
        canvas.height = bh;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const t3d = ax.ticks_3d || { facecolor: "#ffffff", edgecolor: "#22252a", grid_color: "#000000", grid_alpha: 0.1, x: [], y: [], z: [] };
      ctx.fillStyle = t3d.facecolor || "#ffffff";
      ctx.fillRect(0, 0, cssW, cssH);

      // Camera math matching Camera3D in plotato-core
      const elevR = state.elev * Math.PI / 180;
      const azimR = state.azim * Math.PI / 180;
      const d = Math.max(0.1, state.dist);
      const eye = [
        d * Math.cos(elevR) * Math.cos(azimR),
        d * Math.cos(elevR) * Math.sin(azimR),
        d * Math.sin(elevR)
      ];
      const fLen = Math.hypot(eye[0], eye[1], eye[2]) || 1;
      const fx = -eye[0] / fLen, fy = -eye[1] / fLen, fz = -eye[2] / fLen;
      const up = Math.abs(Math.abs(state.elev) - 90) < 1e-3 ? [0, 1, 0] : [0, 0, 1];
      let sx = fy * up[2] - fz * up[1];
      let sy = fz * up[0] - fx * up[2];
      let sz = fx * up[1] - fy * up[0];
      const sLen = Math.hypot(sx, sy, sz) || 1;
      sx /= sLen; sy /= sLen; sz /= sLen;
      const ux = sy * fz - sz * fy;
      const uy = sz * fx - sx * fz;
      const uz = sx * fy - sy * fx;

      const aspect = Math.max(0.1, cssW / Math.max(1, cssH));
      const near = 0.05, far = 50.0;
      const fovR = Math.min(2.8, Math.max(0.1, state.fov * Math.PI / 180));
      const fProj = 1 / Math.tan(0.5 * fovR);

      function project(p) {
        const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
        const vx = sx * dx + sy * dy + sz * dz;
        const vy = ux * dx + uy * dy + uz * dz;
        const vz = -(fx * dx + fy * dy + fz * dz);
        let ndcX, ndcY, ndcZ;
        if (state.ortho) {
          const so = 1.05 * (d / 2.6);
          ndcX = vx / (so * aspect);
          ndcY = vy / so;
          ndcZ = (-vz - near) / (far - near);
        } else {
          const w = Math.abs(-vz) < 1e-6 ? 1e-6 : -vz;
          ndcX = (vx * fProj / aspect) / w;
          ndcY = (vy * fProj) / w;
          ndcZ = (far / (near - far) * vz + (far * near) / (near - far)) / w;
        }
        return [(ndcX * 0.5 + 0.5) * cssW, (0.5 - ndcY * 0.5) * cssH, ndcZ];
      }

      const bx = eye[0] >= 0 ? -0.5 : 0.5;
      const by = eye[1] >= 0 ? -0.5 : 0.5;
      const bz = eye[2] >= 0 ? -0.5 : 0.5;
      const fxC = -bx, fyC = -by, fzC = -bz;

      function drawSeg(a, b) {
        const pa = project(a), pb = project(b);
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      }

      if (!ax.is_globe) {
        // 1. Subtle back grid planes
        ctx.fillStyle = "rgba(34, 37, 42, 0.035)";
        const planes = [
          [[bx, by, bz], [fxC, by, bz], [fxC, fyC, bz], [bx, fyC, bz]],
          [[bx, by, bz], [fxC, by, bz], [fxC, by, fzC], [bx, by, fzC]],
          [[bx, by, bz], [bx, fyC, bz], [bx, fyC, fzC], [bx, by, fzC]]
        ];
        for (const pl of planes) {
          ctx.beginPath();
          for (let k = 0; k < 4; k++) {
            const q = project(pl[k]);
            if (k === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
          }
          ctx.closePath();
          ctx.fill();
        }

        // Grid lines
        ctx.strokeStyle = "rgba(0, 0, 0, " + (t3d.grid_alpha || 0.1) + ")";
        ctx.lineWidth = 0.7;
        for (const tk of (t3d.x || [])) {
          drawSeg([tk.norm, by, bz], [tk.norm, fyC, bz]);
          drawSeg([tk.norm, by, bz], [tk.norm, by, fzC]);
        }
        for (const tk of (t3d.y || [])) {
          drawSeg([bx, tk.norm, bz], [fxC, tk.norm, bz]);
          drawSeg([bx, tk.norm, bz], [bx, tk.norm, fzC]);
        }
        for (const tk of (t3d.z || [])) {
          drawSeg([bx, by, tk.norm], [fxC, by, tk.norm]);
          drawSeg([bx, by, tk.norm], [bx, fyC, tk.norm]);
        }

        // 2. Back bounding cube edges
        ctx.strokeStyle = t3d.edgecolor || "#22252a";
        ctx.lineWidth = 0.85;
        const backEdges = [
          [[bx, by, bz], [fxC, by, bz]], [[bx, by, bz], [bx, fyC, bz]], [[bx, by, bz], [bx, by, fzC]],
          [[fxC, by, bz], [fxC, fyC, bz]], [[fxC, by, bz], [fxC, by, fzC]],
          [[bx, fyC, bz], [fxC, fyC, bz]], [[bx, fyC, bz], [bx, fyC, fzC]],
          [[bx, by, fzC], [fxC, by, fzC]], [[bx, by, fzC], [bx, fyC, fzC]]
        ];
        for (const e of backEdges) drawSeg(e[0], e[1]);
      }

      // 3. Collect, shade, depth-sort, and draw 3D primitives
      const ldx = 0.38, ldy = -0.52, ldz = 0.76;
      const lLen = Math.hypot(ldx, ldy, ldz);
      const lx = ldx / lLen, ly = ldy / lLen, lz = ldz / lLen;

      function hexToRgb(hex) {
        let rgb = rgbCache.get(hex);
        if (rgb) return rgb;
        const h = hex.startsWith("#") ? hex.slice(1) : hex;
        rgb = [parseInt(h.slice(0, 2), 16) || 0, parseInt(h.slice(2, 4), 16) || 0, parseInt(h.slice(4, 6), 16) || 0];
        rgbCache.set(hex, rgb);
        return rgb;
      }
      function lambertRgba(hex, nx, ny, nz, alpha, signedSphere) {
        const len = Math.hypot(nx, ny, nz);
        let factor = 1;
        if (len > 1e-9) {
          const ndotl = (nx * lx + ny * ly + nz * lz) / len;
          factor = signedSphere ? (0.52 + 0.48 * (0.5 + 0.5 * ndotl)) : (0.58 + 0.42 * Math.abs(ndotl));
        }
        const rgb = hexToRgb(hex);
        const r = Math.min(255, Math.round(rgb[0] * factor));
        const g = Math.min(255, Math.round(rgb[1] * factor));
        const b = Math.min(255, Math.round(rgb[2] * factor));
        return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
      }

      const prims = [];
      for (const s3 of (ax.series_3d || [])) {
        if (!s3.basemap && hiddenSeries.has(ax.axes_id + ":" + s3.series_idx)) continue;
        const a = s3.alpha == null ? 1 : s3.alpha;
        if (s3.kind === "surface") {
          const verts = s3.vertices || [];
          const proj = new Array(verts.length);
          for (let i = 0; i < verts.length; i++) proj[i] = project(verts[i]);
          for (const q of (s3.quads || [])) {
            const p0 = proj[q.i[0]], p1 = proj[q.i[1]], p2 = proj[q.i[2]], p3 = proj[q.i[3]];
            const v0 = verts[q.i[0]], v1 = verts[q.i[1]], v2 = verts[q.i[2]], v3 = verts[q.i[3]];
            const ax1 = v2[0] - v0[0], ay1 = v2[1] - v0[1], az1 = v2[2] - v0[2];
            const bx1 = v3[0] - v1[0], by1 = v3[1] - v1[1], bz1 = v3[2] - v1[2];
            const nx = ay1 * bz1 - az1 * by1, ny = az1 * bx1 - ax1 * bz1, nz = ax1 * by1 - ay1 * bx1;
            prims.push({
              kind: "poly",
              depth: 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
              pts: [p0, p1, p2, p3],
              fill: lambertRgba(q.c, nx, ny, nz, a, false),
              wire: !!s3.wireframe,
              alpha: a
            });
          }
        } else if (s3.kind === "mesh") {
          const verts = s3.vertices || [];
          const proj = new Array(verts.length);
          for (let i = 0; i < verts.length; i++) proj[i] = project(verts[i]);
          const cull = !!s3.cull_backface;
          const sphereShade = !!ax.is_globe;
          for (const tr of (s3.tris || [])) {
            const v0 = verts[tr.i[0]], v1 = verts[tr.i[1]], v2 = verts[tr.i[2]];
            const ax1 = v1[0] - v0[0], ay1 = v1[1] - v0[1], az1 = v1[2] - v0[2];
            const bx1 = v2[0] - v0[0], by1 = v2[1] - v0[1], bz1 = v2[2] - v0[2];
            const nx = ay1 * bz1 - az1 * by1, ny = az1 * bx1 - ax1 * bz1, nz = ax1 * by1 - ay1 * bx1;
            if (cull) {
              const vx = state.ortho ? eye[0] : (eye[0] - (v0[0] + v1[0] + v2[0]) / 3);
              const vy = state.ortho ? eye[1] : (eye[1] - (v0[1] + v1[1] + v2[1]) / 3);
              const vz = state.ortho ? eye[2] : (eye[2] - (v0[2] + v1[2] + v2[2]) / 3);
              if (nx * vx + ny * vy + nz * vz <= 0) continue;
            }
            const p0 = proj[tr.i[0]], p1 = proj[tr.i[1]], p2 = proj[tr.i[2]];
            prims.push({
              kind: "poly",
              depth: (p0[2] + p1[2] + p2[2]) / 3,
              pts: [p0, p1, p2],
              fill: lambertRgba(tr.c, nx, ny, nz, a, sphereShade),
              wire: false,
              alpha: a
            });
          }
        } else if (s3.kind === "scatter") {
          const pts = s3.points || [];
          const hc = !!s3.hemisphere_cull;
          for (let i = 0; i < pts.length; i++) {
            const pt = pts[i];
            if (hc) {
              const r2 = pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2];
              const dotEye = pt[0] * eye[0] + pt[1] * eye[1] + pt[2] * eye[2];
              if (state.ortho ? (dotEye <= -0.01) : (dotEye <= r2 * 0.90)) continue;
            }
            const p = project(pt);
            prims.push({
              kind: "pt",
              depth: hc ? (p[2] - 0.005) : p[2],
              p: p,
              r: (s3.radii && s3.radii[i]) || 2.5,
              color: (s3.colors && s3.colors[i]) || "#2b5b84",
              alpha: a
            });
          }
        } else if (s3.kind === "line") {
          const pts = s3.points || [];
          const proj = new Array(pts.length);
          for (let i = 0; i < pts.length; i++) proj[i] = project(pts[i]);
          const hc = !!s3.hemisphere_cull;
          for (const seg of (s3.segments || [])) {
            if (hc) {
              const va = pts[seg[0]], vb = pts[seg[1]];
              const mx = 0.5 * (va[0] + vb[0]), my = 0.5 * (va[1] + vb[1]), mz = 0.5 * (va[2] + vb[2]);
              const r2 = mx * mx + my * my + mz * mz;
              const dotEye = mx * eye[0] + my * eye[1] + mz * eye[2];
              if (state.ortho ? (dotEye <= -0.01) : (dotEye <= r2 * 0.90)) continue;
            }
            const p0 = proj[seg[0]], p1 = proj[seg[1]];
            prims.push({
              kind: "line",
              depth: (hc ? 0.5 * (p0[2] + p1[2]) - 0.004 : 0.5 * (p0[2] + p1[2])),
              p0: p0,
              p1: p1,
              color: s3.color || "#2b5b84",
              w: s3.linewidth || 1.5,
              alpha: a
            });
          }
        }
      }

      prims.sort(function(a, b) { return b.depth - a.depth; });
      for (let i = 0; i < prims.length; i++) {
        const pr = prims[i];
        if (pr.kind === "poly") {
          ctx.beginPath();
          ctx.moveTo(pr.pts[0][0], pr.pts[0][1]);
          for (let k = 1; k < pr.pts.length; k++) ctx.lineTo(pr.pts[k][0], pr.pts[k][1]);
          ctx.closePath();
          ctx.fillStyle = pr.fill;
          ctx.fill();
          if (pr.wire) {
            ctx.strokeStyle = "rgba(30, 34, 42, " + (0.65 * pr.alpha) + ")";
            ctx.lineWidth = 0.6;
            ctx.stroke();
          } else if (pr.alpha >= 0.99) {
            ctx.strokeStyle = pr.fill;
            ctx.lineWidth = 0.4;
            ctx.stroke();
          }
        } else if (pr.kind === "line") {
          ctx.globalAlpha = pr.alpha;
          ctx.strokeStyle = pr.color;
          ctx.lineWidth = pr.w;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(pr.p0[0], pr.p0[1]);
          ctx.lineTo(pr.p1[0], pr.p1[1]);
          ctx.stroke();
          ctx.globalAlpha = 1;
        } else if (pr.kind === "pt") {
          ctx.globalAlpha = pr.alpha;
          ctx.fillStyle = pr.color;
          ctx.beginPath();
          ctx.arc(pr.p[0], pr.p[1], pr.r, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "rgba(34, 37, 42, 0.45)";
          ctx.lineWidth = 0.5;
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      }

      if (!ax.is_globe) {
        // 4. Subtle front wireframe edges
        ctx.globalAlpha = 0.35;
        ctx.strokeStyle = t3d.edgecolor || "#22252a";
        ctx.lineWidth = 0.65;
        drawSeg([fxC, fyC, fzC], [bx, fyC, fzC]);
        drawSeg([fxC, fyC, fzC], [fxC, by, fzC]);
        drawSeg([fxC, fyC, fzC], [fxC, fyC, bz]);
        ctx.globalAlpha = 1;

        // 5. Crisp tick labels along front X/Y and side Z edges
        ctx.fillStyle = t3d.edgecolor || "#22252a";
        ctx.font = "9px Helvetica, Arial, sans-serif";
        ctx.textBaseline = "middle";
        function drawTicks(ticks, makePt, outFrom, outTo) {
          if (!ticks || !ticks.length) return;
          const pA = project(outFrom), pB = project(outTo);
          let ox = pB[0] - pA[0], oy = pB[1] - pA[1];
          const oLen = Math.hypot(ox, oy) || 1;
          ox /= oLen; oy /= oLen;
          ctx.textAlign = ox > 0.25 ? "left" : (ox < -0.25 ? "right" : "center");
          for (const tk of ticks) {
            const p = project(makePt(tk.norm));
            const lx = Math.min(cssW - 14, Math.max(14, p[0] + ox * 10));
            const ly = Math.min(cssH - 8, Math.max(8, p[1] + oy * 10));
            ctx.fillText(tk.label, lx, ly);
          }
        }
        drawTicks(t3d.x, function(n) { return [n, fyC, bz]; }, [0, by, bz], [0, fyC, bz]);
        drawTicks(t3d.y, function(n) { return [fxC, n, bz]; }, [bx, 0, bz], [fxC, 0, bz]);
        function drawAxisTitle(text, midPt, outFrom, outTo) {
          if (!text) return;
          const pA = project(outFrom), pB = project(outTo), pM = project(midPt);
          let ox = pB[0] - pA[0], oy = pB[1] - pA[1];
          const oLen = Math.hypot(ox, oy) || 1;
          ox /= oLen; oy /= oLen;
          ctx.font = "600 10px Helvetica, Arial, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const tx = Math.min(cssW - 18, Math.max(18, pM[0] + ox * 24));
          const ty = Math.min(cssH - 10, Math.max(10, pM[1] + oy * 24));
          ctx.fillText(text, tx, ty);
        }
        drawAxisTitle(t3d.xlabel, [0, fyC, bz], [0, by, bz], [0, fyC, bz]);
        drawAxisTitle(t3d.ylabel, [fxC, 0, bz], [bx, 0, bz], [fxC, 0, bz]);
        if (t3d.z && t3d.z.length) {
          const cA = project([fxC, by, 0]);
          const cB = project([bx, fyC, 0]);
          const ctr = project([0, 0, 0]);
          const zEdge = Math.abs(cA[0] - ctr[0]) >= Math.abs(cB[0] - ctr[0]) ? [fxC, by] : [bx, fyC];
          const edgeMid = project([zEdge[0], zEdge[1], 0]);
          const zDir = edgeMid[0] >= ctr[0] ? 1 : -1;
          ctx.font = "9px Helvetica, Arial, sans-serif";
          ctx.textAlign = zDir > 0 ? "left" : "right";
          for (const tk of t3d.z) {
            const p = project([zEdge[0], zEdge[1], tk.norm]);
            const lx = Math.min(cssW - 6, Math.max(6, p[0] + zDir * 8));
            const ly = Math.min(cssH - 8, Math.max(8, p[1]));
            ctx.fillText(tk.label, lx, ly);
          }
          if (t3d.zlabel) {
            ctx.save();
            ctx.font = "600 10px Helvetica, Arial, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            const zx = Math.min(cssW - 10, Math.max(10, edgeMid[0] + zDir * 30));
            const zy = Math.min(cssH - 14, Math.max(14, edgeMid[1]));
            ctx.translate(zx, zy);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText(t3d.zlabel, 0, 0);
            ctx.restore();
          }
        }
      }
    }

    const active3dPointers = new Map();
    let drag3d = null;
    let pinch3d = null;
    let wasPinch3d = false;
    let touchDown3d = null;
    let lastTapTime3d = 0;
    let lastTapX3d = 0;
    let lastTapY3d = 0;

    canvas.addEventListener("pointerdown", function(e) {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      active3dPointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY, pointerType: e.pointerType });
      if (canvas.setPointerCapture) { try { canvas.setPointerCapture(e.pointerId); } catch (_) {} }
      if (active3dPointers.size === 2) {
        drag3d = null;
        touchDown3d = null;
        wasPinch3d = true;
        const entries = Array.from(active3dPointers.entries());
        const id1 = entries[0][0], p1 = entries[0][1];
        const id2 = entries[1][0], p2 = entries[1][1];
        const startDist = Math.max(1e-3, Math.hypot(p2.clientX - p1.clientX, p2.clientY - p1.clientY));
        pinch3d = { id1: id1, id2: id2, startDist: startDist, origDist: state.dist };
        return;
      }
      if (active3dPointers.size > 2) return;
      wasPinch3d = false;
      drag3d = { pointerId: e.pointerId, x: e.clientX, y: e.clientY, elev: state.elev, azim: state.azim, maxMovePx: 0 };
      if (e.pointerType === "touch") {
        touchDown3d = { pointerId: e.pointerId, x: e.clientX, y: e.clientY };
      } else {
        touchDown3d = null;
      }
    });
    canvas.addEventListener("pointermove", function(e) {
      if (active3dPointers.has(e.pointerId)) {
        active3dPointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY, pointerType: e.pointerType });
      }
      if (pinch3d && active3dPointers.size >= 2) {
        const p1 = active3dPointers.get(pinch3d.id1);
        const p2 = active3dPointers.get(pinch3d.id2);
        if (p1 && p2) {
          const curDist = Math.max(1e-3, Math.hypot(p2.clientX - p1.clientX, p2.clientY - p1.clientY));
          state.dist = Math.max(1.0, Math.min(8.0, pinch3d.origDist * (pinch3d.startDist / curDist)));
          scheduleRender3d();
          emitCamera3d(false);
          if (statusEl) {
            statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
          }
        }
        return;
      }
      if (!drag3d || drag3d.pointerId !== e.pointerId) return;
      const dx = e.clientX - drag3d.x;
      const dy = e.clientY - drag3d.y;
      const movePx = Math.hypot(dx, dy);
      if (movePx > drag3d.maxMovePx) drag3d.maxMovePx = movePx;
      if (e.pointerType === "touch" && drag3d.maxMovePx <= 4) return;
      state.azim = drag3d.azim - dx * 0.45;
      state.elev = Math.max(-89.9, Math.min(89.9, drag3d.elev + dy * 0.45));
      scheduleRender3d();
      emitCamera3d(false);
      if (statusEl) {
        statusEl.textContent = (ax.is_globe ? "Globe Orbit" : "3D Orbit") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
      }
    });
    canvas.addEventListener("pointerup", function(e) {
      active3dPointers.delete(e.pointerId);
      if (canvas.releasePointerCapture) { try { canvas.releasePointerCapture(e.pointerId); } catch (_) {} }
      if (pinch3d) {
        if (active3dPointers.size < 2) pinch3d = null;
        if (active3dPointers.size === 0) wasPinch3d = false;
        return;
      }
      const endedDrag = (drag3d && drag3d.pointerId === e.pointerId) ? drag3d : null;
      if (endedDrag) drag3d = null;
      if (endedDrag && e.pointerType !== "touch" && endedDrag.maxMovePx < 5) {
        dispatchPlotatoEvent("plotato:click", {
          container_id: meta.container_id,
          axes_id: ax.axes_id,
          elev: Number(state.elev.toFixed(2)),
          azim: Number(state.azim.toFixed(2)),
          is_3d: true
        });
      }
      if (e.pointerType === "touch" && !wasPinch3d && touchDown3d && touchDown3d.pointerId === e.pointerId) {
        const movePx = Math.max(endedDrag ? endedDrag.maxMovePx : 0, Math.hypot(e.clientX - touchDown3d.x, e.clientY - touchDown3d.y));
        if (movePx < 8) {
          const now = Date.now();
          if ((now - lastTapTime3d) < 320 && Math.hypot(e.clientX - lastTapX3d, e.clientY - lastTapY3d) < 28) {
            reset3d();
            lastTapTime3d = 0;
          } else {
            lastTapTime3d = now;
            lastTapX3d = e.clientX;
            lastTapY3d = e.clientY;
          }
        }
      }
      if (touchDown3d && touchDown3d.pointerId === e.pointerId) touchDown3d = null;
      if (active3dPointers.size === 0) wasPinch3d = false;
    });
    canvas.addEventListener("pointercancel", function(e) {
      active3dPointers.delete(e.pointerId);
      if (canvas.releasePointerCapture) { try { canvas.releasePointerCapture(e.pointerId); } catch (_) {} }
      pinch3d = null;
      drag3d = null;
      touchDown3d = null;
      if (active3dPointers.size === 0) wasPinch3d = false;
    });
    canvas.addEventListener("wheel", function(e) {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 0.9 : 1.1;
      state.dist = Math.max(1.0, Math.min(8.0, state.dist * factor));
      scheduleRender3d();
      emitCamera3d(false);
      if (statusEl) {
        statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
      }
    }, { passive: false });
    canvas.addEventListener("dblclick", function() {
      reset3d();
    });

    if (typeof ResizeObserver !== "undefined") {
      const ro3d = new ResizeObserver(function() { if (active3d) render3d(); });
      ro3d.observe(canvas);
      disposers.push(function() { ro3d.disconnect(); });
    }
    disposers.push(function() {
      cancelPendingRaf3d();
      active3d = false;
    });
    controllers3d.push({
      axesId: ax.axes_id,
      reset: reset3d,
      setCamera: function(elevDeg, azimDeg, dist, skipLinks, fovDeg) {
        if (Number.isFinite(elevDeg)) state.elev = Math.max(-89.9, Math.min(89.9, elevDeg));
        if (Number.isFinite(azimDeg)) state.azim = azimDeg;
        if (Number.isFinite(dist) && dist > 0.1) state.dist = Math.max(0.5, Math.min(20.0, dist));
        if (Number.isFinite(fovDeg) && fovDeg >= 5 && fovDeg <= 160) state.fov = fovDeg;
        scheduleRender3d();
        emitCamera3d(false, !!skipLinks);
      },
      getCamera: function() {
        return { elev: state.elev, azim: state.azim, dist: state.dist };
      },
      zoom: function(factor) {
        state.dist = Math.max(1.0, Math.min(8.0, state.dist / factor));
        scheduleRender3d();
        emitCamera3d(false);
        if (statusEl && all2dAxes.length === 0) {
          statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " - elev: " + state.elev.toFixed(1) + "\u00b0, azim: " + state.azim.toFixed(1) + "\u00b0, dist: " + state.dist.toFixed(2);
        }
      },
      render: function() {
        activate3d();
        render3d();
      },
      isActive: function() { return active3d; }
    });
  }

  // Interactive Legend Toggle
  const legendMap = new Map();
  for (const leg of (meta.legends || [])) {
    for (const item of (leg.items || [])) {
      legendMap.set(leg.legend_idx + ":" + item.item_idx, item);
    }
  }
  const legEls = svg.querySelectorAll("[data-mp-legend-item]");
  for (let i = 0; i < legEls.length; i++) {
    const el = legEls[i];
    el.addEventListener("click", function() {
      const key = el.getAttribute("data-mp-legend-item");
      const itemMeta = legendMap.get(key);
      const nowHidden = el.getAttribute("data-mp-hidden") !== "true";
      el.setAttribute("data-mp-hidden", nowHidden ? "true" : "false");
      if (itemMeta && Array.isArray(itemMeta.targets)) {
        for (const t of itemMeta.targets) {
          const sk = t.axes_id + ":" + t.series_idx;
          if (nowHidden) hiddenSeries.add(sk); else hiddenSeries.delete(sk);
          const serEl = svg.querySelector('[data-mp-series-ax="' + t.axes_id + '"][data-mp-series-idx="' + t.series_idx + '"]');
          if (serEl) serEl.style.display = nowHidden ? "none" : "";
        }
      }
      for (const c3 of controllers3d) c3.render();
    });
  }

  // Toolbar Actions & Keyboard Shortcuts (R = Reset, +/- = Zoom)
  function zoomByFactor(factor) {
    const targets2d = (lastActive2dId != null && axes2dById.has(lastActive2dId))
      ? [axes2dById.get(lastActive2dId)]
      : all2dAxes;
    for (let i = 0; i < targets2d.length; i++) {
      const ax = targets2d[i];
      const v = view2d.get(ax.axes_id);
      if (!v) continue;
      const pb = ax.plot_box;
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const nextZx = Math.min(80, Math.max(0.2, v.zx * factor));
      const nextZy = Math.min(80, Math.max(0.2, v.zy * factor));
      const rx = nextZx / v.zx;
      const ry = nextZy / v.zy;
      v.tx = cx - (cx - v.tx) * rx;
      v.ty = cy - (cy - v.ty) * ry;
      v.zx = nextZx;
      v.zy = nextZy;
      apply2dTransform(ax.axes_id);
      if (i === targets2d.length - 1) update2dStatus(ax);
      emit2dZoom(ax, false);
    }
    for (let i = 0; i < controllers3d.length; i++) {
      controllers3d[i].zoom(factor);
    }
    hideHover();
  }

  function resetAllViews() {
    clearBrushSelection(true);
    for (const [id, v] of view2d.entries()) {
      v.zx = 1; v.zy = 1; v.tx = 0; v.ty = 0;
      apply2dTransform(id);
      const ax2 = axes2dById.get(id);
      if (ax2) emit2dZoom(ax2, true);
    }
    for (const c3 of controllers3d) c3.reset();
    hideHover();
    hideZoomBox();
    if (statusEl) statusEl.textContent = defaultHint;
  }

  root.addEventListener("pointerenter", function() { pointerInside = true; });
  root.addEventListener("pointerleave", function() { pointerInside = false; });

  function onDocumentKeyDown(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const active = document.activeElement;
    if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.tagName === "SELECT" || active.isContentEditable)) {
      return;
    }
    const isFocused = (active === root) || !!(active && root.contains(active));
    if (e.key === "Escape") {
      if (isFocused && (activeSelection !== null || lassoState !== null)) {
        if (lassoState) { removeDraftLassoPolygon(); lassoState = null; }
        clearBrushSelection(true);
      }
      return;
    }
    if (pointerInside || isFocused) {
      if (e.key === "r" || e.key === "R") {
        resetAllViews();
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        zoomByFactor(1.35);
      } else if (e.key === "-") {
        e.preventDefault();
        zoomByFactor(1 / 1.35);
      }
    }
  }
  document.addEventListener("keydown", onDocumentKeyDown);
  disposers.push(function() {
    if (document.removeEventListener) {
      document.removeEventListener("keydown", onDocumentKeyDown);
    }
  });

  const zoomInBtn = root.querySelector('[data-mp-action="zoom-in"]');
  if (zoomInBtn) {
    zoomInBtn.addEventListener("click", function() { zoomByFactor(1.35); });
  }

  const zoomOutBtn = root.querySelector('[data-mp-action="zoom-out"]');
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener("click", function() { zoomByFactor(1 / 1.35); });
  }

  const boxZoomBtn = root.querySelector('[data-mp-action="box-zoom"]');
  const boxSelectBtn = root.querySelector('[data-mp-action="box-select"]');
  const lassoBtn = root.querySelector('[data-mp-action="lasso"]');
  const linkedBrushBtn = root.querySelector('[data-mp-action="linked-brush"]');
  const clearSelBtn = root.querySelector('[data-mp-action="clear-selection"]');

  function syncDragModeButtons() {
    if (boxZoomBtn) boxZoomBtn.setAttribute("aria-pressed", boxZoomMode ? "true" : "false");
    if (boxSelectBtn) boxSelectBtn.setAttribute("aria-pressed", boxSelectMode ? "true" : "false");
    if (lassoBtn) lassoBtn.setAttribute("aria-pressed", lassoMode ? "true" : "false");
    stage.style.cursor = (boxZoomMode || boxSelectMode || lassoMode) ? "crosshair" : "";
  }

  if (boxZoomBtn) {
    boxZoomBtn.addEventListener("click", function() {
      boxZoomMode = !boxZoomMode;
      if (boxZoomMode) { boxSelectMode = false; lassoMode = false; }
      syncDragModeButtons();
    });
  }

  if (boxSelectBtn) {
    boxSelectBtn.addEventListener("click", function() {
      boxSelectMode = !boxSelectMode;
      if (boxSelectMode) { boxZoomMode = false; lassoMode = false; }
      syncDragModeButtons();
    });
  }

  if (lassoBtn) {
    lassoBtn.addEventListener("click", function() {
      lassoMode = !lassoMode;
      if (lassoMode) { boxZoomMode = false; boxSelectMode = false; }
      syncDragModeButtons();
    });
  }

  if (linkedBrushBtn) {
    linkedBrushBtn.setAttribute("aria-pressed", linkedBrushEnabled ? "true" : "false");
    linkedBrushBtn.addEventListener("click", function() {
      linkedBrushEnabled = !linkedBrushEnabled;
      linkedBrushBtn.setAttribute("aria-pressed", linkedBrushEnabled ? "true" : "false");
      if (activeSelection && activeSelection.points && activeSelection.points.length > 0) {
        const srcAx = axes2dById.get(activeSelection.axes_index);
        if (srcAx) {
          activeSelection.linked_axes = applyBrushHighlights(srcAx, activeSelection.points);
        }
      }
    });
  }

  if (clearSelBtn) {
    clearSelBtn.addEventListener("click", function() {
      clearBrushSelection(true);
    });
  }

  const resetBtn = root.querySelector('[data-mp-action="reset"]');
  if (resetBtn) {
    resetBtn.addEventListener("click", resetAllViews);
  }

  const xhairBtn = root.querySelector('[data-mp-action="crosshair"]');
  if (xhairBtn) {
    xhairBtn.addEventListener("click", function() {
      crosshairEnabled = !crosshairEnabled;
      xhairBtn.setAttribute("aria-pressed", crosshairEnabled ? "true" : "false");
      if (!crosshairEnabled) hideHover();
    });
  }

  function buildExportSvgString(include3dStatic) {
    const clone = svg.cloneNode(true);
    clone.removeAttribute("style");
    clone.removeAttribute("data-mp-svg");
    const zoomLayers = clone.querySelectorAll("[data-mp-zoom-layer]");
    for (let i = 0; i < zoomLayers.length; i++) zoomLayers[i].removeAttribute("transform");
    const dynGroups = clone.querySelectorAll("[data-mp-dyn-ax],[data-mp-dyn-grid],[data-mp-brush-highlights],[data-mp-lasso],[data-mp-lasso-draft]");
    for (let i = 0; i < dynGroups.length; i++) {
      if ((dynGroups[i].hasAttribute("data-mp-lasso") || dynGroups[i].hasAttribute("data-mp-lasso-draft")) && dynGroups[i].parentNode) {
        dynGroups[i].parentNode.removeChild(dynGroups[i]);
      } else {
        while (dynGroups[i].firstChild) dynGroups[i].removeChild(dynGroups[i].firstChild);
      }
    }
    const dimmedSer = clone.querySelectorAll("[data-mp-brush-dimmed]");
    for (let i = 0; i < dimmedSer.length; i++) {
      dimmedSer[i].removeAttribute("data-mp-brush-dimmed");
      dimmedSer[i].style.opacity = "";
    }
    const staticGroups = clone.querySelectorAll("[data-mp-static-ticks-x],[data-mp-static-ticks-y],[data-mp-static-grid]");
    for (let i = 0; i < staticGroups.length; i++) staticGroups[i].style.display = "";
    const hidden3d = clone.querySelectorAll("[data-mp-3d-svg]");
    for (let i = 0; i < hidden3d.length; i++) {
      if (include3dStatic) {
        hidden3d[i].style.display = "";
      } else {
        const axId = hidden3d[i].getAttribute("data-mp-3d-svg");
        const c3 = stage.querySelector('canvas[data-mp-3d-canvas="' + axId + '"]');
        const isLive = !!(c3 && c3.dataset && c3.dataset.mp3dActive === "1");
        hidden3d[i].style.display = isLive ? "none" : "";
      }
    }
    const serializer = new XMLSerializer();
    return serializer.serializeToString(clone);
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function() { URL.revokeObjectURL(url); }, 1500);
  }

  const dlSvgBtn = root.querySelector('[data-mp-action="download-svg"]');
  if (dlSvgBtn) {
    dlSvgBtn.addEventListener("click", function() {
      const svgText = buildExportSvgString(true);
      const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
      triggerBlobDownload(blob, "plotato.svg");
    });
  }

  const dlPngBtn = root.querySelector('[data-mp-action="download-png"]');
  if (dlPngBtn) {
    dlPngBtn.addEventListener("click", function() {
      const scale = Math.max(2, Math.min(3, window.devicePixelRatio || 2));
      const pxW = Math.max(1, Math.round((figW * 96 / 72) * scale));
      const pxH = Math.max(1, Math.round((figH * 96 / 72) * scale));
      const hasLive3d = controllers3d.some(function(c) { return c.isActive && c.isActive(); });
      const svgText = buildExportSvgString(!hasLive3d);
      const svgBlob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
      const svgUrl = URL.createObjectURL(svgBlob);
      const img = new Image();
      img.onload = function() {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = pxW;
          canvas.height = pxH;
          const ctx = canvas.getContext("2d");
          if (!ctx) return;
          ctx.fillStyle = meta.figure_facecolor || "#ffffff";
          ctx.fillRect(0, 0, pxW, pxH);
          ctx.drawImage(img, 0, 0, pxW, pxH);
          if (hasLive3d) {
            const canvases3d = stage.querySelectorAll("canvas[data-mp-3d-canvas]");
            for (let i = 0; i < canvases3d.length; i++) {
              const c3 = canvases3d[i];
              if (!c3.dataset || c3.dataset.mp3dActive !== "1") continue;
              const axId = Number(c3.getAttribute("data-mp-3d-canvas"));
              const ax3 = all3dAxes.find(function(a) { return a.axes_id === axId; });
              if (ax3 && ax3.plot_box) {
                const pb = ax3.plot_box;
                ctx.drawImage(
                  c3,
                  (pb.x / figW) * pxW,
                  (pb.y / figH) * pxH,
                  (pb.width / figW) * pxW,
                  (pb.height / figH) * pxH
                );
              }
            }
          }
          if (canvas.toBlob) {
            canvas.toBlob(function(pngBlob) {
              if (pngBlob) triggerBlobDownload(pngBlob, "plotato.png");
            }, "image/png");
          } else {
            const a = document.createElement("a");
            a.href = canvas.toDataURL("image/png");
            a.download = "plotato.png";
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
          }
        } finally {
          URL.revokeObjectURL(svgUrl);
        }
      };
      img.onerror = function() { URL.revokeObjectURL(svgUrl); };
      img.src = svgUrl;
    });
  }

  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    disposedFlag.value = true;
    for (let i = 0; i < disposers.length; i++) {
      try { disposers[i](); } catch (_) {}
    }
    disposers.length = 0;
    if (root.dataset) root.dataset.plotatoEmbedInit = "0";
  }
  root.__plotatoSetCamera3d = function(axesId, elevDeg, azimDeg, dist, skipLinks, fovDeg) {
    for (let i = 0; i < controllers3d.length; i++) {
      if (controllers3d[i].axesId === axesId) {
        controllers3d[i].setCamera(elevDeg, azimDeg, dist, skipLinks, fovDeg);
        return true;
      }
    }
    return false;
  };
  root.__plotatoGetState = function() {
    const views = {};
    for (const [id, v] of view2d.entries()) {
      views[id] = { zx: v.zx, zy: v.zy, tx: v.tx, ty: v.ty };
    }
    const cameras3d = {};
    for (let i = 0; i < controllers3d.length; i++) {
      cameras3d[controllers3d[i].axesId] = controllers3d[i].getCamera();
    }
    return {
      views: views,
      cameras3d: cameras3d,
      crosshairEnabled: crosshairEnabled,
      boxZoomMode: boxZoomMode,
      boxSelectMode: boxSelectMode,
      lassoMode: lassoMode,
      linkedBrushEnabled: linkedBrushEnabled,
      controls: controlsHandle && typeof controlsHandle.getControlState === "function"
        ? controlsHandle.getControlState()
        : null
    };
  };
  root.__plotatoRestoreState = function(st) {
    if (!st || typeof st !== "object") return;
    if (typeof st.crosshairEnabled === "boolean") {
      crosshairEnabled = st.crosshairEnabled;
      if (xhairBtn) xhairBtn.setAttribute("aria-pressed", crosshairEnabled ? "true" : "false");
    }
    if (typeof st.boxZoomMode === "boolean") boxZoomMode = st.boxZoomMode;
    if (typeof st.boxSelectMode === "boolean") boxSelectMode = st.boxSelectMode;
    if (typeof st.lassoMode === "boolean") lassoMode = st.lassoMode;
    syncDragModeButtons();
    if (typeof st.linkedBrushEnabled === "boolean") {
      linkedBrushEnabled = st.linkedBrushEnabled;
      if (linkedBrushBtn) linkedBrushBtn.setAttribute("aria-pressed", linkedBrushEnabled ? "true" : "false");
    }
    if (st.controls && controlsHandle && typeof controlsHandle.restoreControlState === "function") {
      controlsHandle.restoreControlState(st.controls);
    }
    if (st.views && typeof st.views === "object") {
      for (const k in st.views) {
        const id = Number(k);
        if (view2d.has(id) && st.views[k]) {
          const sv = st.views[k];
          const v = view2d.get(id);
          v.zx = sv.zx; v.zy = sv.zy; v.tx = sv.tx; v.ty = sv.ty;
          apply2dTransform(id, true);
        }
      }
    }
    if (st.cameras3d && typeof st.cameras3d === "object") {
      for (const k in st.cameras3d) {
        const id = Number(k);
        const cam = st.cameras3d[k];
        if (cam) root.__plotatoSetCamera3d(id, cam.elev, cam.azim, cam.dist, true);
      }
    }
  };
  function buildStreamPathD(ax, xs, ys) {
    const n = Math.min(xs ? xs.length : 0, ys ? ys.length : 0);
    if (n === 0) return "";
    const parts = [];
    let drawing = false;
    for (let i = 0; i < n; i++) {
      const xv = xs[i];
      const yv = ys[i];
      if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
        drawing = false;
        continue;
      }
      const sp = dataToSvg0(ax, xv, yv);
      if (!Number.isFinite(sp.x) || !Number.isFinite(sp.y)) {
        drawing = false;
        continue;
      }
      parts.push((drawing ? "L" : "M") + sp.x.toFixed(2) + " " + sp.y.toFixed(2));
      drawing = true;
    }
    return parts.join(" ");
  }

  function applyStreamDelta(deltaBatch) {
    const batch = typeof deltaBatch === "string" ? JSON.parse(deltaBatch) : deltaBatch;
    if (!batch || !Array.isArray(batch.streams)) return false;
    let applied = false;
    for (let si = 0; si < batch.streams.length; si++) {
      const sd = batch.streams[si];
      if (!sd) continue;
      const ax = all2dAxes.find(function(a) { return a.axes_id === sd.axes_id; });
      if (!ax) continue;
      let boundsChanged = false;
      if (Array.isArray(sd.xlim) && sd.xlim.length === 2 && Number.isFinite(sd.xlim[0]) && Number.isFinite(sd.xlim[1])) {
        if (!ax.x_bounds || ax.x_bounds[0] !== sd.xlim[0] || ax.x_bounds[1] !== sd.xlim[1]) {
          ax.x_bounds = [sd.xlim[0], sd.xlim[1]];
          boundsChanged = true;
        }
      }
      if (Array.isArray(sd.ylim) && sd.ylim.length === 2 && Number.isFinite(sd.ylim[0]) && Number.isFinite(sd.ylim[1])) {
        if (!ax.y_bounds || ax.y_bounds[0] !== sd.ylim[0] || ax.y_bounds[1] !== sd.ylim[1]) {
          ax.y_bounds = [sd.ylim[0], sd.ylim[1]];
          boundsChanged = true;
        }
      }
      if (boundsChanged) {
        ax._streamBoundsUpdated = true;
        updateDynamicTicks(ax, true);
      }
      const channels = Array.isArray(sd.channels) ? sd.channels : [];
      const zoomLayer = svg.querySelector('[data-mp-zoom-layer="' + ax.axes_id + '"]');
      for (let ci = 0; ci < channels.length; ci++) {
        const ch = channels[ci];
        if (!ch || typeof ch.series_idx !== "number") continue;
        const dStr = buildStreamPathD(ax, ch.x, ch.y);
        let serEl = svg.querySelector(
          '[data-mp-series-ax="' + ax.axes_id + '"][data-mp-series-idx="' + ch.series_idx + '"]'
        );
        if (!serEl && zoomLayer) {
          serEl = svgEl("g", {
            "data-mp-series-ax": String(ax.axes_id),
            "data-mp-series-idx": String(ch.series_idx)
          });
          zoomLayer.appendChild(serEl);
        }
        if (serEl) {
          let pathEl = serEl.tagName && serEl.tagName.toLowerCase() === "path"
            ? serEl
            : serEl.querySelector("path");
          if (!pathEl) {
            pathEl = svgEl("path", {
              fill: "none",
              stroke: ch.color || "#2b5b84",
              "stroke-width": "1.5",
              "stroke-linejoin": "round",
              "stroke-linecap": "round"
            });
            serEl.appendChild(pathEl);
          }
          pathEl.setAttribute("d", dStr);
        }
        if (Array.isArray(ax.series)) {
          const metaSer = ax.series.find(function(s) { return s.series_idx === ch.series_idx; });
          if (metaSer && Array.isArray(ch.x) && Array.isArray(ch.y)) {
            metaSer.x = ch.x;
            metaSer.y = ch.y;
          }
        }
        applied = true;
      }
    }
    return applied;
  }

  if (meta.interactive && typeof window.__plotatoInitControls === "function") {
    controlsHandle = window.__plotatoInitControls({
      root: root,
      svg: svg,
      meta: meta,
      axes2dById: axes2dById,
      controllers3d: controllers3d,
      view2d: view2d,
      hiddenSeries: hiddenSeries,
      disposers: disposers,
      dataToSvg0: dataToSvg0,
      current2dDataBounds: current2dDataBounds,
      apply2dTransform: apply2dTransform,
      updateDynamicTicks: updateDynamicTicks,
      buildStreamPathD: buildStreamPathD,
      dispatchPlotatoEvent: dispatchPlotatoEvent,
      setCamera3d: root.__plotatoSetCamera3d,
      setBrushConfig: function(cfg) {
        if (!cfg) return;
        if (typeof cfg.unselected_alpha === "number" && Number.isFinite(cfg.unselected_alpha)) {
          brushUnselectedAlpha = Math.max(0, Math.min(1, cfg.unselected_alpha));
        }
        if (typeof cfg.highlight_color === "string" && cfg.highlight_color) {
          brushHighlightColor = cfg.highlight_color;
        }
        if (typeof cfg.linked === "boolean") {
          linkedBrushEnabled = cfg.linked;
          if (linkedBrushBtn) linkedBrushBtn.setAttribute("aria-pressed", linkedBrushEnabled ? "true" : "false");
        }
        if (cfg.default_mode === "lasso") {
          boxZoomMode = false; boxSelectMode = false; lassoMode = true;
          syncDragModeButtons();
        } else if (cfg.default_mode === "box") {
          boxZoomMode = false; boxSelectMode = true; lassoMode = false;
          syncDragModeButtons();
        }
      }
    });
  }

  root.__plotatoApplyStreamDelta = applyStreamDelta;
  root.__plotatoDispose = dispose;
  return dispose;
};
window.__plotatoApplyStreamDelta = window.__plotatoApplyStreamDelta || function (rootId, deltaBatch) {
  const root = typeof rootId === "string" ? document.getElementById(rootId) : rootId;
  if (!root || typeof root.__plotatoApplyStreamDelta !== "function") return false;
  return root.__plotatoApplyStreamDelta(deltaBatch);
};
