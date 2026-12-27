window.__plotatoControlPlugins = window.__plotatoControlPlugins || {};
window.__plotatoRegisterControl = window.__plotatoRegisterControl || function (pluginKind, factory) {
  if (typeof pluginKind === "string" && pluginKind && typeof factory === "function") {
    window.__plotatoControlPlugins[pluginKind] = factory;
  }
};

window.__plotatoInitControls = window.__plotatoInitControls || function (ctx) {
  if (!ctx || !ctx.meta || !ctx.meta.interactive) return null;
  const inter = ctx.meta.interactive;
  const root = ctx.root;
  const svg = ctx.svg;
  const controls = Array.isArray(inter.controls) ? inter.controls : [];
  const tracksById = new Map();
  for (const tr of (inter.tracks || [])) { if (tr && tr.id) tracksById.set(tr.id, tr); }

  function buildPeerMap(links, mkEntry) {
    const map = new Map();
    for (const lk of (links || [])) {
      const ids = Array.isArray(lk.axes_ids) ? lk.axes_ids : [];
      for (let i = 0; i < ids.length; i++) {
        let arr = map.get(ids[i]);
        if (!arr) { arr = []; map.set(ids[i], arr); }
        for (let j = 0; j < ids.length; j++) {
          if (i !== j) arr.push(mkEntry(ids[j], lk));
        }
      }
    }
    return map;
  }

  const axisLinkPeers = buildPeerMap(inter.axis_links, function (id, lk) {
    return { axesId: id, linkX: lk.link_x !== false, linkY: lk.link_y !== false };
  });
  const cameraLinkPeers = buildPeerMap(inter.camera_links, function (id, lk) {
    return { axesId: id, syncDist: lk.sync_distance !== false, syncFov: !!lk.sync_fov };
  });

  let syncingAxis = false;
  function syncAxisLinks(sourceAxesId) {
    if (syncingAxis) return;
    const peers = axisLinkPeers.get(sourceAxesId);
    const srcAx = peers && peers.length ? ctx.axes2dById.get(sourceAxesId) : null;
    if (!srcAx) return;
    syncingAxis = true;
    try {
      const b = ctx.current2dDataBounds(srcAx);
      for (const peer of peers) {
        const pax = ctx.axes2dById.get(peer.axesId);
        const pv = ctx.view2d.get(peer.axesId);
        if (!pax || !pv) continue;
        const pb = pax.plot_box;
        const s0 = ctx.dataToSvg0(pax, b.xlim[0], b.ylim[0]);
        const s1 = ctx.dataToSvg0(pax, b.xlim[1], b.ylim[1]);
        if (peer.linkX && Number.isFinite(s0.x) && Number.isFinite(s1.x) && Math.abs(s1.x - s0.x) > 1e-9) {
          pv.zx = Math.min(80, Math.max(0.2, pb.width / (s1.x - s0.x)));
          pv.tx = pb.x - pv.zx * s0.x;
        }
        if (peer.linkY && Number.isFinite(s0.y) && Number.isFinite(s1.y) && Math.abs(s0.y - s1.y) > 1e-9) {
          pv.zy = Math.min(80, Math.max(0.2, pb.height / (s0.y - s1.y)));
          pv.ty = pb.y - pv.zy * s1.y;
        }
        ctx.apply2dTransform(peer.axesId, true);
      }
    } finally { syncingAxis = false; }
  }

  let syncingCam = false;
  function syncCameraLinks(sourceAxesId, cam) {
    if (syncingCam || !cam) return;
    const peers = cameraLinkPeers.get(sourceAxesId);
    if (!peers || !peers.length) return;
    syncingCam = true;
    try {
      for (const p of peers) {
        ctx.setCamera3d(p.axesId, cam.elev, cam.azim, p.syncDist ? cam.dist : null, true, p.syncFov ? cam.fov : null);
      }
    } finally { syncingCam = false; }
  }

  if (inter.brush_config && typeof ctx.setBrushConfig === "function") ctx.setBrushConfig(inter.brush_config);

  function evalEasing(t, kind) {
    const x = Math.max(0, Math.min(1, t));
    if (kind === "quad_out") return 1 - (1 - x) * (1 - x);
    if (kind === "cubic_in_out") return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
    if (kind === "exp_out") return x >= 1 ? 1 : 1 - Math.pow(2, -10 * x);
    if (kind === "spring") return x <= 0 ? 0 : (x >= 1 ? 1 : 1 - Math.exp(-6 * x) * Math.cos(Math.PI * 4 * x));
    return x;
  }
  const lerp = function (a, b, u) { return a + (b - a) * u; };
  function lerpArr(a, b, u) {
    if (!Array.isArray(a)) return Array.isArray(b) ? b.slice() : null;
    if (!Array.isArray(b) || b.length !== a.length) return u >= 0.5 && Array.isArray(b) ? b.slice() : a.slice();
    const out = new Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = a[i] + (b[i] - a[i]) * u;
    return out;
  }

  function formatSliderVal(val, ctrl) {
    const num = Number(val);
    if (!Number.isFinite(num)) return String(val);
    const step = Math.abs(ctrl.step || 1);
    const decimals = (step >= 1 && Math.abs(step - Math.round(step)) < 1e-9)
      ? 0 : (step > 0 ? Math.min(4, Math.max(0, Math.ceil(-Math.log10(step)))) : 2);
    if (typeof ctrl.format === "string" && ctrl.format.length > 0) {
      const m = /\{(?:value)?(?::\.(\d+)f?)?\}/.exec(ctrl.format);
      if (m) return ctrl.format.replace(m[0], num.toFixed(m[1] !== undefined ? Math.min(6, parseInt(m[1], 10)) : decimals));
    }
    const base = num.toFixed(decimals);
    return ctrl.unit ? (base + " " + ctrl.unit) : base;
  }

  function updateSeriesDom(ax, sd0, sd1, u) {
    const serEl = svg.querySelector('[data-mp-series-ax="' + sd0.axes_id + '"][data-mp-series-idx="' + sd0.series_idx + '"]');
    if (!serEl) return;
    if (sd0.alpha != null) {
      const a = sd1 && sd1.alpha != null ? lerp(sd0.alpha, sd1.alpha, u) : sd0.alpha;
      serEl.style.opacity = String(Math.max(0, Math.min(1, a)));
      serEl.style.display = a <= 0 ? "none" : "";
    }
    const xs = sd0.x ? lerpArr(sd0.x, sd1 && sd1.x, u) : null;
    const ys = sd0.y ? lerpArr(sd0.y, sd1 && sd1.y, u) : null;
    const hs = sd0.heights ? lerpArr(sd0.heights, sd1 && sd1.heights, u) : null;
    const sizes = sd0.sizes ? lerpArr(sd0.sizes, sd1 && sd1.sizes, u) : null;
    const metaSer = (ax.series_2d || []).find(function (s) { return s.series_idx === sd0.series_idx; });
    if (sd0.series_kind === "line" && (xs || ys)) {
      const px = xs || (metaSer ? metaSer.points.map(function (p) { return p[0]; }) : null);
      const py = ys || (metaSer ? metaSer.points.map(function (p) { return p[1]; }) : null);
      const pathEl = px && py ? serEl.querySelector("path") : null;
      if (pathEl) pathEl.setAttribute("d", ctx.buildStreamPathD(ax, px, py));
      if (metaSer && px && py && px.length === py.length && metaSer.points.length === px.length) {
        for (let i = 0; i < px.length; i++) metaSer.points[i] = [px[i], py[i]];
      }
    } else if (sd0.series_kind === "scatter" && (xs || ys || sizes)) {
      const circles = serEl.querySelectorAll("circle");
      const n = Math.min(circles.length, (xs || ys || sizes).length);
      for (let i = 0; i < n; i++) {
        const xv = xs ? xs[i] : (metaSer && metaSer.points[i] ? metaSer.points[i][0] : 0);
        const yv = ys ? ys[i] : (metaSer && metaSer.points[i] ? metaSer.points[i][1] : 0);
        const sp = ctx.dataToSvg0(ax, xv, yv);
        if (Number.isFinite(sp.x) && Number.isFinite(sp.y)) {
          circles[i].setAttribute("cx", sp.x.toFixed(2));
          circles[i].setAttribute("cy", sp.y.toFixed(2));
        }
        if (sizes && sizes[i] != null && sizes[i] >= 0) circles[i].setAttribute("r", Math.sqrt(sizes[i] / Math.PI).toFixed(2));
        if (metaSer && metaSer.points[i]) metaSer.points[i] = [xv, yv];
      }
    } else if (sd0.series_kind === "bar" && (xs || ys || hs)) {
      const rects = serEl.querySelectorAll("rect");
      const vals = hs || ys;
      const bw = sd0.bar_width || 0.8;
      const n = Math.min(rects.length, (vals || xs).length);
      for (let i = 0; i < n; i++) {
        const pos = xs ? xs[i] : (metaSer && metaSer.points[i] ? metaSer.points[i][0] : i);
        const h = vals ? vals[i] : (metaSer && metaSer.points[i] ? metaSer.points[i][1] : 0);
        const p0 = sd0.bar_horizontal ? ctx.dataToSvg0(ax, 0, pos - bw * 0.5) : ctx.dataToSvg0(ax, pos - bw * 0.5, 0);
        const p1 = sd0.bar_horizontal ? ctx.dataToSvg0(ax, h, pos + bw * 0.5) : ctx.dataToSvg0(ax, pos + bw * 0.5, h);
        rects[i].setAttribute("x", Math.min(p0.x, p1.x).toFixed(2));
        rects[i].setAttribute("y", Math.min(p0.y, p1.y).toFixed(2));
        rects[i].setAttribute("width", Math.abs(p1.x - p0.x).toFixed(2));
        rects[i].setAttribute("height", Math.abs(p1.y - p0.y).toFixed(2));
        if (metaSer && metaSer.points[i]) metaSer.points[i] = [pos, h];
      }
    }
  }

  function applyNumericTrack(track, value, interpolate) {
    const stops = track.stops || [];
    if (!stops.length) return;
    let s0 = stops[0], s1 = null, u = 0;
    const keyMatch = typeof value === "string" ? stops.find(function (s) { return s.key === value; }) : null;
    if (keyMatch) {
      s0 = keyMatch;
    } else {
      const p = Number(value);
      if (Number.isFinite(p) && stops.length > 1 && p > stops[0].at) {
        if (p >= stops[stops.length - 1].at) {
          s0 = stops[stops.length - 1];
        } else {
          let lo = 0;
          for (let i = 0; i < stops.length - 1; i++) {
            if (stops[i].at <= p && p <= stops[i + 1].at) { lo = i; break; }
          }
          s0 = stops[lo]; s1 = stops[lo + 1];
          const span = s1.at - s0.at;
          const rawT = span > 0 ? Math.max(0, Math.min(1, (p - s0.at) / span)) : 0;
          if (!interpolate) { if (rawT >= 0.5) s0 = s1; s1 = null; }
          else u = evalEasing(rawT, track.easing);
        }
      }
    }
    for (const ad0 of (s0.axes || [])) {
      const ad1 = s1 ? (s1.axes || []).find(function (d) { return d.axes_id === ad0.axes_id; }) : null;
      const ax = ctx.axes2dById.get(ad0.axes_id);
      if (ax) {
        let changed = false;
        if (ad0.xlim) {
          ax.x_bounds = ad1 && ad1.xlim ? [lerp(ad0.xlim[0], ad1.xlim[0], u), lerp(ad0.xlim[1], ad1.xlim[1], u)] : ad0.xlim.slice();
          changed = true;
        }
        if (ad0.ylim) {
          ax.y_bounds = ad1 && ad1.ylim ? [lerp(ad0.ylim[0], ad1.ylim[0], u), lerp(ad0.ylim[1], ad1.ylim[1], u)] : ad0.ylim.slice();
          changed = true;
        }
        if (changed) ctx.updateDynamicTicks(ax, true);
      }
      if (ad0.camera) {
        const c1 = ad1 && ad1.camera ? ad1.camera : null;
        ctx.setCamera3d(
          ad0.axes_id,
          c1 ? lerp(ad0.camera.elev_deg, c1.elev_deg, u) : ad0.camera.elev_deg,
          c1 ? lerp(ad0.camera.azim_deg, c1.azim_deg, u) : ad0.camera.azim_deg,
          c1 ? lerp(ad0.camera.distance, c1.distance, u) : ad0.camera.distance,
          false
        );
      }
    }
    for (const sd0 of (s0.series || [])) {
      const ax = ctx.axes2dById.get(sd0.axes_id);
      if (!ax) continue;
      const sd1 = s1 ? (s1.series || []).find(function (d) { return d.axes_id === sd0.axes_id && d.series_idx === sd0.series_idx; }) : null;
      updateSeriesDom(ax, sd0, sd1, u);
    }
  }

  function applySnapshotTrack(track, value) {
    const stops = track.stops || [], snaps = track.snapshots || [];
    if (!stops.length || !snaps.length) return;
    const keyStr = typeof value === "boolean" ? (value ? "true" : "false") : String(value);
    let chosen = stops.find(function (s) { return s.key === keyStr; }) || stops[0];
    if (chosen.key !== keyStr) {
      const num = Number(value);
      if (Number.isFinite(num)) {
        let best = Infinity;
        for (const s of stops) { const d = Math.abs(s.at - num); if (d < best) { best = d; chosen = s; } }
      }
    }
    if (track._activeSnapIdx === chosen.snapshot_idx || typeof snaps[chosen.snapshot_idx] !== "string") return;
    track._activeSnapIdx = chosen.snapshot_idx;
    svg.innerHTML = snaps[chosen.snapshot_idx];
    for (const st of (chosen.axes_state || [])) {
      const ax = ctx.axes2dById.get(st.axes_id);
      if (!ax) continue;
      ax.x_bounds = [st.x_bounds[0], st.x_bounds[1]];
      ax.y_bounds = [st.y_bounds[0], st.y_bounds[1]];
      ax.xscale = st.xscale; ax.yscale = st.yscale;
      ctx.apply2dTransform(st.axes_id, true);
    }
    for (const sk of ctx.hiddenSeries) {
      const p = sk.split(":");
      const el = svg.querySelector('[data-mp-series-ax="' + p[0] + '"][data-mp-series-idx="' + p[1] + '"]');
      if (el) el.style.display = "none";
    }
  }

  function applySeriesVisibility(action, val) {
    const visible = action.invert ? !val : !!val;
    const indices = action.series_indices || [];
    for (const si of indices) {
      const sk = action.axes_id + ":" + si;
      if (visible) ctx.hiddenSeries.delete(sk); else ctx.hiddenSeries.add(sk);
      const serEl = svg.querySelector('[data-mp-series-ax="' + action.axes_id + '"][data-mp-series-idx="' + si + '"]');
      if (serEl) serEl.style.display = visible ? "" : "none";
    }
    for (const leg of (ctx.meta.legends || [])) {
      for (const item of (leg.items || [])) {
        if ((item.targets || []).some(function (t) { return t.axes_id === action.axes_id && indices.indexOf(t.series_idx) !== -1; })) {
          const legEl = svg.querySelector('[data-mp-legend-item="' + leg.legend_idx + ":" + item.item_idx + '"]');
          if (legEl) legEl.setAttribute("data-mp-hidden", visible ? "false" : "true");
        }
      }
    }
    for (const c3 of ctx.controllers3d) c3.render();
  }

  const controlState = {}, controlsById = new Map(), uiUpdaters = new Map();
  for (const ctrl of controls) {
    controlsById.set(ctrl.id, ctrl);
    controlState[ctrl.id] = ctrl.kind === "dropdown" ? ctrl.selected : (ctrl.kind === "toggle" ? !!ctrl.value : ctrl.value);
  }

  function applyControlValue(controlId, rawValue, opts) {
    const ctrl = controlsById.get(controlId);
    if (!ctrl) return false;
    const options = opts || {};
    let val = rawValue;
    if (ctrl.kind === "slider") {
      const num = Number(rawValue);
      if (!Number.isFinite(num)) return false;
      val = Math.max(ctrl.min, Math.min(ctrl.max, num));
    } else if (ctrl.kind === "toggle") val = !!rawValue;
    else if (ctrl.kind === "dropdown") val = String(rawValue);
    controlState[controlId] = val;
    if (options.syncUi !== false && uiUpdaters.has(controlId)) uiUpdaters.get(controlId)(val);
    for (const act of (ctrl.actions || [])) {
      if (act.kind === "series_visibility") applySeriesVisibility(act, val);
      else if (act.kind === "camera_preset") {
        const cam = act.presets && act.presets[String(val)];
        if (cam) ctx.setCamera3d(act.axes_id, cam.elev_deg, cam.azim_deg, cam.distance, false, cam.fov_deg);
      } else if (act.kind === "track") {
        const tr = tracksById.get(act.track_id);
        if (tr && tr.kind === "numeric_delta") applyNumericTrack(tr, val, !!act.interpolate);
        else if (tr && tr.kind === "svg_layer_snapshots") applySnapshotTrack(tr, val);
      }
    }
    if (options.emit !== false) {
      ctx.dispatchPlotatoEvent("plotato:control", {
        container_id: ctx.meta.container_id,
        control_id: controlId,
        value: val,
        state: Object.assign({}, controlState),
        final: options.isFinal !== false
      });
    }
    return true;
  }

  const controlsEl = root.querySelector('[data-mp-controls="1"]');
  if (controlsEl && controls.length > 0) {
    while (controlsEl.firstChild) controlsEl.removeChild(controlsEl.firstChild);
    for (const ctrl of controls) {
      const item = document.createElement("div");
      item.className = "mp-ctrl-item" + (ctrl.kind === "slider" ? " mp-ctrl-slider" : "");
      item.setAttribute("data-mp-ctrl-id", ctrl.id);
      const isHostOnly = !!ctrl.host_callback && (!ctrl.actions || !ctrl.actions.length);

      if (ctrl.kind === "slider") {
        let playBtn = null, playing = false, playDir = 1, playRaf = null, lastTs = 0;
        if (ctrl.play) {
          playBtn = document.createElement("button");
          playBtn.type = "button"; playBtn.className = "mp-btn mp-btn-icon";
          playBtn.setAttribute("data-mp-play", ctrl.id); playBtn.setAttribute("aria-pressed", "false");
          playBtn.title = "Play / Pause"; playBtn.textContent = "Play";
          item.appendChild(playBtn);
        }
        const lbl = document.createElement("label"); lbl.className = "mp-ctrl-label"; lbl.textContent = ctrl.label;
        const input = document.createElement("input");
        input.type = "range"; input.className = "mp-ctrl-range";
        input.min = String(ctrl.min); input.max = String(ctrl.max);
        input.step = String(ctrl.step); input.value = String(ctrl.value);
        input.setAttribute("aria-label", ctrl.label);
        const valEl = document.createElement("span"); valEl.className = "mp-ctrl-val";
        valEl.textContent = formatSliderVal(ctrl.value, ctrl);
        input.addEventListener("input", function () {
          applyControlValue(ctrl.id, parseFloat(input.value), { isFinal: false, syncUi: false });
          valEl.textContent = formatSliderVal(controlState[ctrl.id], ctrl);
        });
        input.addEventListener("change", function () {
          applyControlValue(ctrl.id, parseFloat(input.value), { isFinal: true, syncUi: false });
          valEl.textContent = formatSliderVal(controlState[ctrl.id], ctrl);
        });
        uiUpdaters.set(ctrl.id, function (v) { input.value = String(v); valEl.textContent = formatSliderVal(v, ctrl); });
        item.appendChild(lbl); item.appendChild(input); item.appendChild(valEl);
        if (ctrl.play && playBtn) {
          const stepMs = 1000 / Math.max(1, Math.min(120, ctrl.play.fps || 24));
          const stopPlay = function () {
            playing = false;
            if (playRaf !== null && typeof cancelAnimationFrame === "function") cancelAnimationFrame(playRaf);
            playRaf = null; playBtn.setAttribute("aria-pressed", "false"); playBtn.textContent = "Play";
          };
          const tick = function (ts) {
            if (!playing) return;
            if (!lastTs) lastTs = ts;
            if (ts - lastTs >= stepMs) {
              lastTs = ts;
              let next = Number(controlState[ctrl.id]) + playDir * ctrl.step;
              if (next > ctrl.max + 1e-12) {
                if (ctrl.play.loop_mode === "once") { next = ctrl.max; stopPlay(); }
                else if (ctrl.play.loop_mode === "ping_pong") { next = Math.max(ctrl.min, ctrl.max - ctrl.step); playDir = -1; }
                else next = ctrl.min;
              } else if (next < ctrl.min - 1e-12) {
                next = Math.min(ctrl.max, ctrl.min + ctrl.step); playDir = 1;
              }
              applyControlValue(ctrl.id, next, { isFinal: !playing, syncUi: true });
            }
            if (playing && typeof requestAnimationFrame === "function") playRaf = requestAnimationFrame(tick);
          };
          const startPlay = function () {
            if (playing) return;
            playing = true; lastTs = 0; playBtn.setAttribute("aria-pressed", "true"); playBtn.textContent = "Pause";
            if (typeof requestAnimationFrame === "function") playRaf = requestAnimationFrame(tick);
          };
          playBtn.addEventListener("click", function () { if (playing) stopPlay(); else startPlay(); });
          ctx.disposers.push(stopPlay);
          if (ctrl.play.autoplay) startPlay();
        }
      } else if (ctrl.kind === "toggle") {
        const btn = document.createElement("button");
        btn.type = "button"; btn.className = "mp-ctrl-toggle";
        btn.setAttribute("role", "switch"); btn.setAttribute("aria-checked", ctrl.value ? "true" : "false");
        btn.textContent = ctrl.label;
        btn.addEventListener("click", function () { applyControlValue(ctrl.id, !controlState[ctrl.id], { isFinal: true, syncUi: true }); });
        uiUpdaters.set(ctrl.id, function (v) { btn.setAttribute("aria-checked", v ? "true" : "false"); });
        item.appendChild(btn);
      } else if (ctrl.kind === "dropdown") {
        const lbl = document.createElement("label"); lbl.className = "mp-ctrl-label"; lbl.textContent = ctrl.label;
        const sel = document.createElement("select"); sel.className = "mp-ctrl-select"; sel.setAttribute("aria-label", ctrl.label);
        for (const opt of (ctrl.options || [])) {
          const o = document.createElement("option"); o.value = String(opt.value); o.textContent = String(opt.label);
          if (opt.value === ctrl.selected) o.selected = true;
          sel.appendChild(o);
        }
        sel.addEventListener("change", function () { applyControlValue(ctrl.id, sel.value, { isFinal: true, syncUi: false }); });
        uiUpdaters.set(ctrl.id, function (v) { sel.value = String(v); });
        item.appendChild(lbl); item.appendChild(sel);
      } else if (ctrl.kind === "custom") {
        const factory = window.__plotatoControlPlugins && window.__plotatoControlPlugins[ctrl.plugin_kind];
        if (typeof factory === "function") {
          try {
            const d = factory(item, ctrl, {
              getValue: function () { return controlState[ctrl.id]; },
              setValue: function (v, isFinal) { applyControlValue(ctrl.id, v, { isFinal: isFinal !== false, syncUi: false }); }
            });
            if (typeof d === "function") ctx.disposers.push(d);
          } catch (_) {}
        } else {
          const badge = document.createElement("span"); badge.className = "mp-ctrl-badge";
          badge.textContent = ctrl.label + " (" + ctrl.plugin_kind + ")";
          item.appendChild(badge);
        }
      }
      if (isHostOnly) {
        const badge = document.createElement("span"); badge.className = "mp-ctrl-badge";
        badge.title = "Live kernel required"; badge.textContent = "Live kernel";
        item.appendChild(badge);
      }
      controlsEl.appendChild(item);
    }
  }

  root.__plotatoSetControl = function (controlId, value, opts) { return applyControlValue(controlId, value, opts); };
  root.__plotatoGetControlState = function () { return Object.assign({}, controlState); };
  return {
    syncAxisLinks: syncAxisLinks,
    syncCameraLinks: syncCameraLinks,
    getControlState: function () { return Object.assign({}, controlState); },
    restoreControlState: function (saved) {
      if (!saved || typeof saved !== "object") return;
      for (const k in saved) { if (controlsById.has(k)) applyControlValue(k, saved[k], { emit: false, syncUi: true }); }
    }
  };
};
if (Array.isArray(window.__plotatoEmbedQueue)) {
  var q = window.__plotatoEmbedQueue.splice(0);
  for (var qi = 0; qi < q.length; qi++) {
    window.__plotatoInitEmbed(q[qi]);
  }
}
