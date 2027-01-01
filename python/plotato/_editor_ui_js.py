"""Client-side vanilla JavaScript for Plotato's interactive direct-manipulation editor."""

from __future__ import annotations

EDITOR_UI_JS_PART1: str = r"""
(function () {
  "use strict";

  let TOKEN = "";
  const STATE = {
    svg: "",
    layout: null,
    artists: [],
    selectedId: null,
    dirtyChanges: {},
    preview: null,
    canUndo: false,
    undoDepth: 0,
    scriptName: "",
    sidecarName: "",
    externalChange: false,
    diffOpen: false,
    drag: null,
    revision: -1,
    sessionId: null,
    inFlight: 0,
    needsResync: false,
  };
  let mutationChain = Promise.resolve();

  const els = {
    pairOverlay: document.getElementById("pair-overlay"),
    pairForm: document.getElementById("pair-form"),
    pairCodeInput: document.getElementById("pair-code-input"),
    pairErr: document.getElementById("pair-err"),
    stageCard: document.getElementById("stage-card"),
    svgMount: document.getElementById("svg-mount"),
    hitLayer: document.getElementById("hit-layer"),
    dragHud: document.getElementById("drag-hud"),
    artistList: document.getElementById("artist-list"),
    inspectorEmpty: document.getElementById("inspector-empty"),
    inspectorForm: document.getElementById("inspector-form"),
    provenanceBox: document.getElementById("provenance-box"),
    diffDrawer: document.getElementById("diff-drawer"),
    diffBody: document.getElementById("diff-body"),
    diffBadge: document.getElementById("diff-badge"),
    scriptLabel: document.getElementById("script-label"),
    statusBadge: document.getElementById("status-badge"),
    reloadBanner: document.getElementById("reload-banner"),
    toast: document.getElementById("toast"),
    btnResync: document.getElementById("btn-resync"),
    btnDiff: document.getElementById("btn-diff"),
    btnReset: document.getElementById("btn-reset"),
    btnUndo: document.getElementById("btn-undo"),
    btnSaveSidecar: document.getElementById("btn-save-sidecar"),
    btnSaveCode: document.getElementById("btn-save-code"),
    btnReload: document.getElementById("btn-reload"),
    btnTheme: document.getElementById("btn-theme"),
    btnClose: document.getElementById("btn-close"),
    btnCloseDiff: document.getElementById("btn-close-diff"),
  };

  function showToast(msg, kind) {
    els.toast.textContent = msg;
    els.toast.className = "toast show " + (kind || "info");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => els.toast.classList.remove("show"), 3600);
  }

  async function api(method, path, body, allowUnauth) {
    const headers = { "Content-Type": "application/json" };
    if (!allowUnauth && TOKEN) headers["X-Plotato-Token"] = TOKEN;
    const opts = { method, headers };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const resp = await fetch(path, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const err = new Error(data.error || ("HTTP " + resp.status));
      err.status = resp.status;
      err.conflict = Boolean(data.conflict);
      throw err;
    }
    return data;
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function fmtDisplay(v) {
    const num = Number(v);
    if (!Number.isFinite(num)) return "";
    if (num === 0) return "0";
    if (Math.abs(num) < 1e-3 || Math.abs(num) >= 1e5) return num.toPrecision(4);
    return String(Math.round(num * 10000) / 10000);
  }

  function scaleForward(v, sc) {
    if (!Number.isFinite(v)) return null;
    if (!sc || sc === "Linear") return v;
    if (typeof sc === "object") {
      if (sc.Log) {
        if (v <= 0) return null;
        const base = Number(sc.Log.base || 10);
        return Math.log(v) / Math.log(base);
      }
      if (sc.SymLog) {
        const lt = Math.abs(Number(sc.SymLog.linthresh || 1));
        const base = Number(sc.SymLog.base || 10);
        const ls = Math.max(1e-12, Number(sc.SymLog.linscale || 1));
        if (Math.abs(v) <= lt) return (v / lt) * ls;
        return Math.sign(v) * (ls + Math.log(Math.abs(v) / lt) / Math.log(base));
      }
      if (sc.Logit) {
        if (v <= 0 || v >= 1) return null;
        return Math.log(v / (1 - v));
      }
      if (sc.Power) {
        const g = Number(sc.Power.gamma || 1);
        return v < 0 ? -Math.pow(-v, g) : Math.pow(v, g);
      }
      if (sc.Asinh) {
        const lw = Math.max(1e-12, Math.abs(Number(sc.Asinh.linear_width || 1)));
        return Math.asinh(v / lw);
      }
    }
    return v;
  }

  function scaleInverse(fv, sc) {
    if (!Number.isFinite(fv)) return null;
    if (!sc || sc === "Linear") return fv;
    if (typeof sc === "object") {
      if (sc.Log) return Math.pow(Number(sc.Log.base || 10), fv);
      if (sc.SymLog) {
        const lt = Math.abs(Number(sc.SymLog.linthresh || 1));
        const base = Number(sc.SymLog.base || 10);
        const ls = Math.max(1e-12, Number(sc.SymLog.linscale || 1));
        if (Math.abs(fv) <= ls) return (fv / ls) * lt;
        return Math.sign(fv) * lt * Math.pow(base, Math.abs(fv) - ls);
      }
      if (sc.Logit) return 1 / (1 + Math.exp(-fv));
      if (sc.Power) {
        const g = Number(sc.Power.gamma || 1);
        if (Math.abs(g) < 1e-12) return null;
        const ig = 1 / g;
        return fv < 0 ? -Math.pow(-fv, ig) : Math.pow(fv, ig);
      }
      if (sc.Asinh) {
        const lw = Math.max(1e-12, Math.abs(Number(sc.Asinh.linear_width || 1)));
        return lw * Math.sinh(fv);
      }
    }
    return fv;
  }

  function findAxesLayout(axesId) {
    if (!STATE.layout || !Array.isArray(STATE.layout.axes)) return null;
    return STATE.layout.axes.find((ax) => ax && ax.axes_id === axesId) || null;
  }

  function getArtist(id) {
    return STATE.artists.find((a) => a.artist_id === id) || null;
  }

  function countPendingEdits() {
    let n = 0;
    for (const k of Object.keys(STATE.dirtyChanges || {})) {
      const ch = STATE.dirtyChanges[k];
      if (ch && Object.keys(ch).length > 0) n += Object.keys(ch).length;
    }
    return n;
  }

  function syncToolbar() {
    const n = countPendingEdits();
    const busy = STATE.inFlight > 0;
    els.diffBadge.textContent = String(n);
    els.diffBadge.style.display = n > 0 ? "inline-flex" : "none";
    els.btnSaveCode.disabled = n === 0 || busy || STATE.needsResync;
    els.btnSaveSidecar.disabled = n === 0 || busy || STATE.needsResync;
    els.btnReset.disabled = n === 0 || busy;
    els.btnUndo.disabled = !STATE.canUndo || n > 0 || busy || STATE.needsResync;
    els.btnResync.style.display = STATE.needsResync ? "inline-flex" : "none";
    els.scriptLabel.textContent = STATE.scriptName || "Interactive Figure";
    if (n > 0) {
      els.statusBadge.textContent = n + (n === 1 ? " pending edit" : " pending edits");
      els.statusBadge.className = "pill pill-warn";
    } else {
      els.statusBadge.textContent = "Clean";
      els.statusBadge.className = "pill pill-ok";
    }
    els.reloadBanner.style.display = STATE.externalChange ? "flex" : "none";
  }

  function renderStage() {
    els.svgMount.innerHTML = STATE.svg || "";
    const figW = (STATE.layout && STATE.layout.figure_width_pt) || 400;
    const figH = (STATE.layout && STATE.layout.figure_height_pt) || 300;
    const renderedSvg = els.svgMount.querySelector("svg");
    if (renderedSvg) {
      renderedSvg.removeAttribute("width");
      renderedSvg.removeAttribute("height");
      renderedSvg.style.width = "100%";
      renderedSvg.style.height = "auto";
      renderedSvg.style.display = "block";
    }

    const ns = "http://www.w3.org/2000/svg";
    els.hitLayer.setAttribute("viewBox", "0 0 " + figW + " " + figH);
    els.hitLayer.innerHTML = "";

    for (const artist of STATE.artists) {
      const g = artist.geometry || {};
      const r = g.rect;
      if (!r) continue;
      const isSelected = artist.artist_id === STATE.selectedId;
      const isDirty = Boolean(STATE.dirtyChanges && STATE.dirtyChanges[artist.artist_id]);
      const grp = document.createElementNS(ns, "g");
      grp.setAttribute("class", "hit-group" + (isSelected ? " selected" : "") + (isDirty ? " dirty" : "") + (g.draggable ? " draggable" : ""));
      grp.dataset.artistId = artist.artist_id;

      if (artist.kind === "annotate" && g.target_x_pt != null && g.target_y_pt != null) {
        const line = document.createElementNS(ns, "line");
        line.setAttribute("class", "anno-guide");
        line.setAttribute("x1", String(g.x_pt));
        line.setAttribute("y1", String(g.y_pt));
        line.setAttribute("x2", String(g.target_x_pt));
        line.setAttribute("y2", String(g.target_y_pt));
        grp.appendChild(line);

        const pin = document.createElementNS(ns, "rect");
        pin.setAttribute("class", "anno-target");
        pin.setAttribute("x", String(g.target_x_pt - 2.5));
        pin.setAttribute("y", String(g.target_y_pt - 2.5));
        pin.setAttribute("width", "5");
        pin.setAttribute("height", "5");
        grp.appendChild(pin);
      }

      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("class", "hit-rect");
      rect.setAttribute("x", String(r.x));
      rect.setAttribute("y", String(r.y));
      rect.setAttribute("width", String(Math.max(12, r.width)));
      rect.setAttribute("height", String(Math.max(10, r.height)));
      rect.setAttribute("rx", "2");
      grp.appendChild(rect);

      if (isSelected && g.draggable) {
        const handle = document.createElementNS(ns, "rect");
        handle.setAttribute("class", "drag-handle");
        handle.setAttribute("x", String(r.x + Math.max(12, r.width) - 3));
        handle.setAttribute("y", String(r.y - 3));
        handle.setAttribute("width", "6");
        handle.setAttribute("height", "6");
        handle.setAttribute("rx", "1");
        grp.appendChild(handle);
      }

      grp.addEventListener("pointerdown", (ev) => onArtistPointerDown(ev, artist, grp));
      els.hitLayer.appendChild(grp);
    }
  }

  function svgPointFromEvent(ev) {
    const rect = els.hitLayer.getBoundingClientRect();
    const figW = (STATE.layout && STATE.layout.figure_width_pt) || 400;
    const figH = (STATE.layout && STATE.layout.figure_height_pt) || 300;
    return {
      x: ((ev.clientX - rect.left) / Math.max(1, rect.width)) * figW,
      y: ((ev.clientY - rect.top) / Math.max(1, rect.height)) * figH,
    };
  }

  function computeNewCoords(artist, dxPt, dyPt) {
    const g = artist.geometry || {};
    const props = artist.props || {};
    const figW = (STATE.layout && STATE.layout.figure_width_pt) || 400;
    const figH = (STATE.layout && STATE.layout.figure_height_pt) || 300;
    const axL = artist.axes_id != null ? findAxesLayout(artist.axes_id) : null;
    const pb = axL && axL.plot_box;

    if (artist.kind === "legend" && pb) {
      const u = ((g.x_pt || 0) + dxPt - pb.x) / Math.max(1, pb.width);
      const v = 1.0 - ((g.y_pt || 0) + dyPt - pb.y) / Math.max(1, pb.height);
      let loc = "ur";
      if (u > 1.04) loc = "r";
      else if (u < -0.04) loc = "l";
      else if (v > 1.04) loc = "t";
      else if (v < -0.04) loc = "b";
      else {
        const col = u < 0.34 ? "l" : (u > 0.66 ? "r" : "c");
        const row = v > 0.66 ? "u" : (v < 0.34 ? "l" : "c");
        loc = (row === "c" && col === "c") ? "c" : (row === "c" ? "c" + col : row + col);
      }
      return { changes: { loc }, hud: 'loc = "' + loc + '"' };
    }

    if (artist.kind === "xlabel" && pb) {
      const nx = Math.max(0.0, Math.min(1.0, Number(props.x ?? 0.5) + dxPt / Math.max(1, pb.width)));
      return { changes: { x: nx }, hud: "x = " + fmtDisplay(nx) + " [axes]" };
    }
    if (artist.kind === "ylabel" && pb) {
      const ny = Math.max(0.0, Math.min(1.0, Number(props.y ?? 0.5) - dyPt / Math.max(1, pb.height)));
      return { changes: { y: ny }, hud: "y = " + fmtDisplay(ny) + " [axes]" };
    }
    if (artist.kind === "suptitle") {
      const nx = Math.max(0.02, Math.min(0.98, Number(props.x ?? 0.5) + dxPt / Math.max(1, figW)));
      const ny = Math.max(0.02, Math.min(0.99, Number(props.y ?? 0.96) - dyPt / Math.max(1, figH)));
      return { changes: { x: nx, y: ny }, hud: "x = " + fmtDisplay(nx) + ", y = " + fmtDisplay(ny) + " [figure]" };
    }

    const cs = g.coord_space || props.coord_space || "data";
    const basePt = artist.kind === "annotate"
      ? (props.xytext || props.xy || [0, 0])
      : [Number(props.x || 0), Number(props.y || 0)];
    let nx = Number(basePt[0]);
    let ny = Number(basePt[1]);

    if (cs === "offset_points") {
      nx = nx + dxPt;
      ny = ny - dyPt;
    } else if (cs === "figure") {
      nx = nx + dxPt / Math.max(1, figW);
      ny = ny - dyPt / Math.max(1, figH);
    } else if (cs === "axes" && pb) {
      nx = nx + dxPt / Math.max(1, pb.width);
      ny = ny - dyPt / Math.max(1, pb.height);
    } else if (pb && axL && axL.x_bounds && axL.y_bounds) {
      const newXPt = (g.x_pt || 0) + dxPt;
      const newYPt = (g.y_pt || 0) + dyPt;
      let u = (newXPt - pb.x) / Math.max(1, pb.width);
      let v = 1.0 - (newYPt - pb.y) / Math.max(1, pb.height);
      if (g.invert_x) u = 1.0 - u;
      if (g.invert_y) v = 1.0 - v;
      const fx0 = scaleForward(axL.x_bounds[0], g.xscale);
      const fx1 = scaleForward(axL.x_bounds[1], g.xscale);
      const fy0 = scaleForward(axL.y_bounds[0], g.yscale);
      const fy1 = scaleForward(axL.y_bounds[1], g.yscale);
      if (fx0 != null && fx1 != null && fy0 != null && fy1 != null) {
        const candX = scaleInverse(fx0 + u * (fx1 - fx0), g.xscale);
        const candY = scaleInverse(fy0 + v * (fy1 - fy0), g.yscale);
        if (candX != null && Number.isFinite(candX)) nx = candX;
        if (candY != null && Number.isFinite(candY)) ny = candY;
      }
    }

    if (artist.kind === "annotate") {
      return { changes: { xytext: [nx, ny] }, hud: "xytext = (" + fmtDisplay(nx) + ", " + fmtDisplay(ny) + ") [" + cs + "]" };
    }
    return { changes: { x: nx, y: ny }, hud: "x = " + fmtDisplay(nx) + ", y = " + fmtDisplay(ny) + " [" + cs + "]" };
  }

  function onArtistPointerDown(ev, artist, grpEl) {
    ev.preventDefault();
    ev.stopPropagation();
    selectArtist(artist.artist_id);
    const g = artist.geometry || {};
    if (!g.draggable) return;
    const startPt = svgPointFromEvent(ev);
    STATE.drag = { artist, grpEl, startPt, dxPt: 0, dyPt: 0, moved: false, lastResult: null };

    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onCancel);
      window.removeEventListener("blur", onCancel);
      els.dragHud.style.display = "none";
    };
    const onCancel = () => {
      cleanup();
      if (STATE.drag) {
        STATE.drag.grpEl.removeAttribute("transform");
        STATE.drag = null;
      }
    };
    const onMove = (mev) => {
      if (!STATE.drag) return;
      const curPt = svgPointFromEvent(mev);
      let dx = curPt.x - STATE.drag.startPt.x;
      let dy = curPt.y - STATE.drag.startPt.y;
      if (g.drag_axis === "x") dy = 0;
      if (g.drag_axis === "y") dx = 0;
      if (Math.abs(dx) > 0.6 || Math.abs(dy) > 0.6) STATE.drag.moved = true;
      STATE.drag.dxPt = dx;
      STATE.drag.dyPt = dy;
      grpEl.setAttribute("transform", "translate(" + dx.toFixed(2) + " " + dy.toFixed(2) + ")");
      const res = computeNewCoords(artist, dx, dy);
      STATE.drag.lastResult = res;
      els.dragHud.textContent = res.hud;
      els.dragHud.style.display = "block";
      els.dragHud.style.left = Math.min(window.innerWidth - 220, mev.clientX + 14) + "px";
      els.dragHud.style.top = Math.max(56, mev.clientY - 30) + "px";
    };
    const onUp = () => {
      cleanup();
      const drag = STATE.drag;
      STATE.drag = null;
      if (drag && drag.moved && drag.lastResult) {
        commitUpdate(drag.artist.artist_id, drag.lastResult.changes);
      } else if (drag) {
        drag.grpEl.removeAttribute("transform");
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
    window.addEventListener("blur", onCancel);
  }

  function renderArtistList() {
    const kindLabels = {
      suptitle: "SUP", title: "TITLE", xlabel: "XLAB", ylabel: "YLAB",
      xlim: "XLIM", ylim: "YLIM", text: "TEXT", annotate: "ANNO", legend: "LEG", patch: "PATCH",
    };
    els.artistList.innerHTML = "";
    for (const a of STATE.artists) {
      const btn = document.createElement("button");
      btn.type = "button";
      const isSelected = a.artist_id === STATE.selectedId;
      const isDirty = Boolean(STATE.dirtyChanges && STATE.dirtyChanges[a.artist_id]);
      btn.className = "artist-row" + (isSelected ? " active" : "") + (isDirty ? " dirty" : "");
      btn.dataset.artistId = a.artist_id;
      let summary = a.artist_id;
      if (a.props && a.props.text) summary = a.props.text;
      else if (a.kind === "xlim" && a.props.xlim) summary = "[" + fmtDisplay(a.props.xlim[0]) + ", " + fmtDisplay(a.props.xlim[1]) + "]";
      else if (a.kind === "ylim" && a.props.ylim) summary = "[" + fmtDisplay(a.props.ylim[0]) + ", " + fmtDisplay(a.props.ylim[1]) + "]";
      else if (a.kind === "legend") summary = "loc=" + (a.props.loc || "ur");
      const provTag = a.provenance && a.provenance.file_name
        ? '<span class="tag tag-code">L' + a.provenance.lineno + "</span>"
        : '<span class="tag tag-sidecar">tweaks</span>';
      btn.innerHTML =
        '<span class="kind-pill">' + escapeHtml(kindLabels[a.kind] || a.kind.toUpperCase()) + "</span>" +
        '<span class="artist-summary">' + escapeHtml(summary) + "</span>" + provTag;
      btn.addEventListener("click", () => selectArtist(a.artist_id));
      els.artistList.appendChild(btn);
    }
  }
"""
