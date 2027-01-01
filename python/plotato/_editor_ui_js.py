"""Client-side vanilla JavaScript for Plotato's interactive direct-manipulation editor."""

from __future__ import annotations

EDITOR_UI_JS: str = r"""
(function () {
  "use strict";

  const CFG = window.__PLOTATO_EDITOR_CONFIG__ || {};
  const TOKEN = CFG.token || "";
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
  };

  const els = {
    stageCard: document.getElementById("stage-card"), svgMount: document.getElementById("svg-mount"),
    hitLayer: document.getElementById("hit-layer"), dragHud: document.getElementById("drag-hud"),
    artistList: document.getElementById("artist-list"), inspectorEmpty: document.getElementById("inspector-empty"),
    inspectorForm: document.getElementById("inspector-form"), provenanceBox: document.getElementById("provenance-box"),
    diffDrawer: document.getElementById("diff-drawer"), diffBody: document.getElementById("diff-body"),
    diffBadge: document.getElementById("diff-badge"), scriptLabel: document.getElementById("script-label"),
    statusBadge: document.getElementById("status-badge"), reloadBanner: document.getElementById("reload-banner"),
    toast: document.getElementById("toast"), btnDiff: document.getElementById("btn-diff"),
    btnReset: document.getElementById("btn-reset"), btnUndo: document.getElementById("btn-undo"),
    btnSaveSidecar: document.getElementById("btn-save-sidecar"), btnSaveCode: document.getElementById("btn-save-code"),
    btnReload: document.getElementById("btn-reload"), btnTheme: document.getElementById("btn-theme"),
    btnClose: document.getElementById("btn-close"), btnCloseDiff: document.getElementById("btn-close-diff"),
  };

  function showToast(msg, kind) {
    els.toast.textContent = msg;
    els.toast.className = "toast show " + (kind || "info");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => {
      els.toast.classList.remove("show");
    }, 3200);
  }

  async function api(method, path, body) {
    const opts = {
      method,
      headers: {
        "X-Plotato-Token": TOKEN,
        "Content-Type": "application/json",
      },
    };
    if (body !== undefined) {
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(path, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || ("HTTP " + resp.status));
    }
    return data;
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function round4(v) {
    return Math.round(Number(v) * 10000) / 10000;
  }

  function findAxesLayout(axesId) {
    if (!STATE.layout || !Array.isArray(STATE.layout.axes)) return null;
    for (const ax of STATE.layout.axes) {
      if (ax && ax.axes_id === axesId) return ax;
    }
    return null;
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
    els.diffBadge.textContent = String(n);
    els.diffBadge.style.display = n > 0 ? "inline-flex" : "none";
    els.btnSaveCode.disabled = n === 0;
    els.btnSaveSidecar.disabled = n === 0;
    els.btnReset.disabled = n === 0;
    els.btnUndo.disabled = !STATE.canUndo;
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
    const sx = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * figW;
    const sy = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * figH;
    return { x: sx, y: sy };
  }

  function computeNewCoords(artist, dxPt, dyPt) {
    const g = artist.geometry || {};
    const props = artist.props || {};
    const figW = (STATE.layout && STATE.layout.figure_width_pt) || 400;
    const figH = (STATE.layout && STATE.layout.figure_height_pt) || 300;
    const axL = artist.axes_id != null ? findAxesLayout(artist.axes_id) : null;
    const pb = axL && axL.plot_box;

    if (artist.kind === "legend" && pb) {
      const nxPt = (g.x_pt || 0) + dxPt;
      const nyPt = (g.y_pt || 0) + dyPt;
      const u = (nxPt - pb.x) / Math.max(1, pb.width);
      const v = 1.0 - (nyPt - pb.y) / Math.max(1, pb.height);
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
      const curX = props.x != null ? Number(props.x) : 0.5;
      const nx = round4(Math.max(0.0, Math.min(1.0, curX + dxPt / Math.max(1, pb.width))));
      return { changes: { x: nx }, hud: "x = " + nx + " (axes)" };
    }

    if (artist.kind === "ylabel" && pb) {
      const curY = props.y != null ? Number(props.y) : 0.5;
      const ny = round4(Math.max(0.0, Math.min(1.0, curY - dyPt / Math.max(1, pb.height))));
      return { changes: { y: ny }, hud: "y = " + ny + " (axes)" };
    }

    if (artist.kind === "suptitle") {
      const curX = props.x != null ? Number(props.x) : 0.5;
      const curY = props.y != null ? Number(props.y) : 0.96;
      const nx = round4(Math.max(0.02, Math.min(0.98, curX + dxPt / Math.max(1, figW))));
      const ny = round4(Math.max(0.02, Math.min(0.99, curY - dyPt / Math.max(1, figH))));
      return { changes: { x: nx, y: ny }, hud: "x = " + nx + ", y = " + ny + " (figure)" };
    }

    const cs = g.coord_space || props.coord_space || "data";
    const basePt = artist.kind === "annotate"
      ? (props.xytext || props.xy || [0, 0])
      : [Number(props.x || 0), Number(props.y || 0)];

    let nx = Number(basePt[0]);
    let ny = Number(basePt[1]);

    if (cs === "figure") {
      nx = round4(nx + dxPt / Math.max(1, figW));
      ny = round4(ny - dyPt / Math.max(1, figH));
    } else if (cs === "axes" && pb) {
      nx = round4(nx + dxPt / Math.max(1, pb.width));
      ny = round4(ny - dyPt / Math.max(1, pb.height));
    } else if (pb && axL && axL.x_bounds && axL.y_bounds) {
      const dxData = (dxPt / Math.max(1, pb.width)) * (axL.x_bounds[1] - axL.x_bounds[0]);
      const dyData = -(dyPt / Math.max(1, pb.height)) * (axL.y_bounds[1] - axL.y_bounds[0]);
      nx = round4(nx + dxData);
      ny = round4(ny + dyData);
    }

    if (artist.kind === "annotate") {
      return {
        changes: { xytext: [nx, ny] },
        hud: "xytext = (" + nx + ", " + ny + ") [" + cs + "]",
      };
    }
    return {
      changes: { x: nx, y: ny },
      hud: "x = " + nx + ", y = " + ny + " [" + cs + "]",
    };
  }

  function onArtistPointerDown(ev, artist, grpEl) {
    ev.preventDefault();
    ev.stopPropagation();
    selectArtist(artist.artist_id);
    const g = artist.geometry || {};
    if (!g.draggable) return;

    const startPt = svgPointFromEvent(ev);
    STATE.drag = {
      artist,
      grpEl,
      startPt,
      dxPt: 0,
      dyPt: 0,
      moved: false,
      lastResult: null,
    };

    const onMove = (mev) => {
      if (!STATE.drag) return;
      const curPt = svgPointFromEvent(mev);
      let dx = curPt.x - STATE.drag.startPt.x;
      let dy = curPt.y - STATE.drag.startPt.y;
      if (g.drag_axis === "x") dy = 0;
      if (g.drag_axis === "y") dx = 0;
      if (Math.abs(dx) > 0.6 || Math.abs(dy) > 0.6) {
        STATE.drag.moved = true;
      }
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

    const onUp = async () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      els.dragHud.style.display = "none";
      const drag = STATE.drag;
      STATE.drag = null;
      if (drag && drag.moved && drag.lastResult) {
        await commitUpdate(drag.artist.artist_id, drag.lastResult.changes);
      } else if (drag) {
        drag.grpEl.removeAttribute("transform");
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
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
      else if (a.kind === "xlim" && a.props.xlim) summary = "[" + round4(a.props.xlim[0]) + ", " + round4(a.props.xlim[1]) + "]";
      else if (a.kind === "ylim" && a.props.ylim) summary = "[" + round4(a.props.ylim[0]) + ", " + round4(a.props.ylim[1]) + "]";
      else if (a.kind === "legend") summary = "loc=" + (a.props.loc || "ur");

      const provTag = a.provenance && a.provenance.file_name
        ? '<span class="tag tag-code">L' + a.provenance.lineno + "</span>"
        : '<span class="tag tag-sidecar">tweaks</span>';

      btn.innerHTML =
        '<span class="kind-pill">' + escapeHtml(kindLabels[a.kind] || a.kind.toUpperCase()) + "</span>" +
        '<span class="artist-summary">' + escapeHtml(summary) + "</span>" +
        provTag;
      btn.addEventListener("click", () => selectArtist(a.artist_id));
      els.artistList.appendChild(btn);
    }
  }

  function renderInspector() {
    const a = getArtist(STATE.selectedId);
    if (!a) {
      els.inspectorEmpty.style.display = "block";
      els.inspectorForm.style.display = "none";
      return;
    }
    els.inspectorEmpty.style.display = "none";
    els.inspectorForm.style.display = "flex";
    const p = a.props || {};
    const rows = [];

    rows.push(
      '<div class="field-header"><span class="field-id">' + escapeHtml(a.artist_id) +
      '</span><span class="field-kind">' + escapeHtml(a.kind) + "</span></div>"
    );

    if (["text", "annotate", "title", "xlabel", "ylabel", "suptitle"].includes(a.kind)) {
      rows.push(
        '<label class="field"><span>Text</span>' +
        '<input id="inp-text" type="text" value="' + escapeHtml(p.text || "") + '"></label>'
      );
    }

    if (a.kind === "text" || a.kind === "suptitle") {
      rows.push(
        '<div class="field-grid">' +
        '<label class="field"><span>X (' + escapeHtml(p.coord_space || (a.kind === "suptitle" ? "figure" : "data")) + ')</span>' +
        '<input id="inp-x" type="number" step="any" value="' + escapeHtml(round4(p.x ?? 0.5)) + '"></label>' +
        '<label class="field"><span>Y</span>' +
        '<input id="inp-y" type="number" step="any" value="' + escapeHtml(round4(p.y ?? 0.5)) + '"></label>' +
        "</div>"
      );
    }

    if (a.kind === "annotate") {
      const xyt = p.xytext || p.xy || [0, 0];
      rows.push(
        '<div class="field-grid">' +
        '<label class="field"><span>xytext X</span>' +
        '<input id="inp-xyt-x" type="number" step="any" value="' + escapeHtml(round4(xyt[0])) + '"></label>' +
        '<label class="field"><span>xytext Y</span>' +
        '<input id="inp-xyt-y" type="number" step="any" value="' + escapeHtml(round4(xyt[1])) + '"></label>' +
        "</div>"
      );
    }

    if (a.kind === "xlabel") {
      rows.push(
        '<label class="field"><span>Anchor X (0 to 1)</span>' +
        '<input id="inp-x" type="number" step="0.02" min="0" max="1" value="' + escapeHtml(round4(p.x ?? 0.5)) + '"></label>'
      );
    }

    if (a.kind === "ylabel") {
      rows.push(
        '<label class="field"><span>Anchor Y (0 to 1)</span>' +
        '<input id="inp-y" type="number" step="0.02" min="0" max="1" value="' + escapeHtml(round4(p.y ?? 0.5)) + '"></label>'
      );
    }

    if (["text", "annotate", "title", "xlabel", "ylabel", "suptitle", "legend"].includes(a.kind)) {
      const fsVal = p.fontsize != null ? round4(p.fontsize) : 9.0;
      const colVal = (p.color && /^#[0-9a-fA-F]{6}$/.test(p.color)) ? p.color : "#111827";
      const showColor = a.kind !== "legend";
      rows.push(
        '<div class="field-grid">' +
        '<label class="field"><span>Font Size (pt)</span>' +
        '<input id="inp-fontsize" type="number" step="0.5" min="4" max="72" value="' + escapeHtml(fsVal) + '"></label>' +
        (showColor
          ? '<label class="field"><span>Color</span><div class="color-row">' +
            '<input id="inp-color-swatch" type="color" value="' + escapeHtml(colVal) + '">' +
            '<input id="inp-color" type="text" value="' + escapeHtml(p.color || colVal) + '">' +
            "</div></label>"
          : "<div></div>") +
        "</div>"
      );
    }

    if (["text", "annotate", "suptitle"].includes(a.kind)) {
      const curHa = (p.ha || "left").toLowerCase();
      const curVa = (p.va || "center").toLowerCase();
      rows.push(
        '<div class="field"><span>Horizontal Align (ha)</span><div class="seg-group" data-field="ha">' +
        ["left", "center", "right"].map((v) =>
          '<button type="button" class="seg-btn' + (curHa === v ? " active" : "") + '" data-val="' + v + '">' + v + "</button>"
        ).join("") + "</div></div>"
      );
      rows.push(
        '<div class="field"><span>Vertical Align (va)</span><div class="seg-group" data-field="va">' +
        ["bottom", "center", "top", "baseline"].map((v) =>
          '<button type="button" class="seg-btn' + (curVa === v ? " active" : "") + '" data-val="' + v + '">' + v + "</button>"
        ).join("") + "</div></div>"
      );
    }

    if (a.kind === "xlim" && Array.isArray(p.xlim)) {
      rows.push(
        '<div class="field-grid">' +
        '<label class="field"><span>X Min</span>' +
        '<input id="inp-lim-lo" type="number" step="any" value="' + escapeHtml(round4(p.xlim[0])) + '"></label>' +
        '<label class="field"><span>X Max</span>' +
        '<input id="inp-lim-hi" type="number" step="any" value="' + escapeHtml(round4(p.xlim[1])) + '"></label>' +
        "</div>"
      );
    }

    if (a.kind === "ylim" && Array.isArray(p.ylim)) {
      rows.push(
        '<div class="field-grid">' +
        '<label class="field"><span>Y Min</span>' +
        '<input id="inp-lim-lo" type="number" step="any" value="' + escapeHtml(round4(p.ylim[0])) + '"></label>' +
        '<label class="field"><span>Y Max</span>' +
        '<input id="inp-lim-hi" type="number" step="any" value="' + escapeHtml(round4(p.ylim[1])) + '"></label>' +
        "</div>"
      );
    }

    if (a.kind === "legend") {
      const locs = [
        ["ur", "Upper Right (ur)"], ["ul", "Upper Left (ul)"],
        ["ll", "Lower Left (ll)"], ["lr", "Lower Right (lr)"],
        ["uc", "Upper Center (uc)"], ["lc", "Lower Center (lc)"],
        ["cl", "Center Left (cl)"], ["cr", "Center Right (cr)"],
        ["c", "Center (c)"], ["r", "Outer Right (r)"],
        ["l", "Outer Left (l)"], ["t", "Outer Top (t)"], ["b", "Outer Bottom (b)"],
      ];
      const curLoc = (p.loc || "ur").toLowerCase();
      rows.push(
        '<label class="field"><span>Legend Location (loc)</span><select id="inp-loc">' +
        locs.map(([k, lbl]) => '<option value="' + k + '"' + (curLoc === k ? " selected" : "") + ">" + lbl + "</option>").join("") +
        "</select></label>"
      );
      rows.push(
        '<label class="field"><span>Legend Title</span>' +
        '<input id="inp-leg-title" type="text" value="' + escapeHtml(p.title || "") + '"></label>'
      );
    }

    els.inspectorForm.innerHTML = rows.join("");
    wireInspectorInputs(a);
    renderProvenance(a);
  }

  function wireInspectorInputs(a) {
    const bindChange = (id, fn) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("change", () => {
        const patch = fn(el);
        if (patch) commitUpdate(a.artist_id, patch);
      });
    };

    bindChange("inp-text", (el) => ({ text: el.value }));
    bindChange("inp-x", (el) => ({ x: parseFloat(el.value) }));
    bindChange("inp-y", (el) => ({ y: parseFloat(el.value) }));
    bindChange("inp-fontsize", (el) => ({ fontsize: parseFloat(el.value) }));
    bindChange("inp-color", (el) => ({ color: el.value.trim() }));
    bindChange("inp-color-swatch", (el) => {
      const txt = document.getElementById("inp-color");
      if (txt) txt.value = el.value;
      return { color: el.value };
    });
    bindChange("inp-loc", (el) => ({ loc: el.value }));
    bindChange("inp-leg-title", (el) => ({ title: el.value }));

    const xytX = document.getElementById("inp-xyt-x");
    const xytY = document.getElementById("inp-xyt-y");
    if (xytX && xytY) {
      const onXyt = () => commitUpdate(a.artist_id, {
        xytext: [parseFloat(xytX.value), parseFloat(xytY.value)],
      });
      xytX.addEventListener("change", onXyt);
      xytY.addEventListener("change", onXyt);
    }

    const limLo = document.getElementById("inp-lim-lo");
    const limHi = document.getElementById("inp-lim-hi");
    if (limLo && limHi) {
      const onLim = () => commitUpdate(a.artist_id, {
        [a.kind]: [parseFloat(limLo.value), parseFloat(limHi.value)],
      });
      limLo.addEventListener("change", onLim);
      limHi.addEventListener("change", onLim);
    }

    for (const seg of els.inspectorForm.querySelectorAll(".seg-group")) {
      const field = seg.dataset.field;
      for (const btn of seg.querySelectorAll(".seg-btn")) {
        btn.addEventListener("click", () => {
          commitUpdate(a.artist_id, { [field]: btn.dataset.val });
        });
      }
    }
  }

  function renderProvenance(a) {
    const prov = a.provenance;
    const diags = (STATE.preview && STATE.preview.diagnostics || []).filter((d) => d.artist_id === a.artist_id);
    const parts = [];
    if (prov && prov.file_name) {
      parts.push(
        '<div class="prov-line"><strong>Source:</strong> <code>' +
        escapeHtml(prov.file_name + ":" + prov.lineno) + "</code> (" +
        escapeHtml(a.call_method) + ")</div>"
      );
    } else {
      parts.push(
        '<div class="prov-line"><strong>Source:</strong> Untracked artist (edits save to <code>*.tweaks.json</code>)</div>'
      );
    }
    for (const d of diags) {
      const cls = d.mode === "source" ? "diag-code" : "diag-sidecar";
      parts.push(
        '<div class="diag-item ' + cls + '"><span>' + escapeHtml(d.field) + "</span>: " +
        escapeHtml(d.reason) + "</div>"
      );
    }
    els.provenanceBox.innerHTML = parts.join("");
  }

  function formatDiffHtml(diffText) {
    return diffText.split("\n").map((line) => {
      let cls = "diff-ctx";
      if (line.startsWith("+++") || line.startsWith("---")) cls = "diff-file";
      else if (line.startsWith("@@")) cls = "diff-hunk";
      else if (line.startsWith("+")) cls = "diff-add";
      else if (line.startsWith("-")) cls = "diff-del";
      return '<div class="' + cls + '">' + escapeHtml(line || " ") + "</div>";
    }).join("");
  }

  function renderDiffDrawer() {
    els.diffDrawer.classList.toggle("open", STATE.diffOpen);
    const prev = STATE.preview;
    if (!prev || (!prev.has_source_changes && !prev.has_sidecar_changes)) {
      els.diffBody.innerHTML = '<div class="diff-empty">No pending changes yet. Click or drag an element on the figure to see a live unified diff.</div>';
      return;
    }
    const cards = [];
    for (const sf of (prev.source_diffs || [])) {
      cards.push(
        '<div class="diff-card">' +
        '<div class="diff-card-head"><span class="tag tag-code">Python Source</span> <code>' +
        escapeHtml(sf.name) + '</code> <span class="muted">(' + sf.applied_count + " span rewrite" + (sf.applied_count === 1 ? "" : "s") + ")</span></div>" +
        '<pre class="diff-code">' + formatDiffHtml(sf.diff) + "</pre></div>"
      );
    }
    if (prev.sidecar && prev.sidecar.diff) {
      cards.push(
        '<div class="diff-card">' +
        '<div class="diff-card-head"><span class="tag tag-sidecar">Tweaks Sidecar</span> <code>' +
        escapeHtml(prev.sidecar.name) + '</code> <span class="muted">(' + prev.sidecar.count + " artist" + (prev.sidecar.count === 1 ? "" : "s") + ")</span></div>" +
        '<pre class="diff-code">' + formatDiffHtml(prev.sidecar.diff) + "</pre></div>"
      );
    }
    const blocks = [];
    if (cards.length) {
      blocks.push('<div class="diff-grid">' + cards.join("") + "</div>");
    }
    if (prev.diagnostics && prev.diagnostics.length) {
      const sidecarNotes = prev.diagnostics.filter((d) => d.mode === "sidecar");
      if (sidecarNotes.length) {
        blocks.push(
          '<div class="diff-notes">' +
          sidecarNotes.map((d) =>
            '<div class="diag-item diag-sidecar"><strong>' + escapeHtml(d.artist_id + "." + d.field) + "</strong>: " + escapeHtml(d.reason) + "</div>"
          ).join("") + "</div>"
        );
      }
    }
    els.diffBody.innerHTML = blocks.join("");
  }

  function selectArtist(id) {
    STATE.selectedId = id;
    renderStage();
    renderArtistList();
    renderInspector();
  }

  function applyStatePayload(data) {
    if (data.svg !== undefined) STATE.svg = data.svg;
    if (data.layout !== undefined) STATE.layout = data.layout;
    if (data.artists !== undefined) STATE.artists = data.artists;
    if (data.dirty_changes !== undefined) STATE.dirtyChanges = data.dirty_changes;
    if (data.preview !== undefined) STATE.preview = data.preview;
    if (data.can_undo !== undefined) STATE.canUndo = Boolean(data.can_undo);
    if (data.undo_depth !== undefined) STATE.undoDepth = Number(data.undo_depth || 0);
    if (data.script_name !== undefined) STATE.scriptName = data.script_name;
    if (data.sidecar_name !== undefined) STATE.sidecarName = data.sidecar_name;
    if (data.external_change !== undefined) STATE.externalChange = Boolean(data.external_change);
    if (!STATE.selectedId && STATE.artists.length > 0) {
      const preferred = STATE.artists.find((a) => a.kind === "text" || a.kind === "annotate") || STATE.artists[0];
      STATE.selectedId = preferred.artist_id;
    }
    syncToolbar();
    renderStage();
    renderArtistList();
    renderInspector();
    renderDiffDrawer();
  }

  async function commitUpdate(artistId, changes) {
    try {
      const data = await api("POST", "/api/update", { artist_id: artistId, changes });
      applyStatePayload(data);
    } catch (err) {
      showToast("Update failed: " + err.message, "error");
    }
  }

  async function saveChanges(mode) {
    try {
      const data = await api("POST", "/api/save", { mode });
      applyStatePayload(data);
      const written = (data.saved_files || []).concat(data.sidecar_files || []);
      showToast("Saved: " + (written.join(", ") || "no changes"), "ok");
    } catch (err) {
      showToast("Save failed: " + err.message, "error");
    }
  }

  async function undoLastSave() {
    try {
      const data = await api("POST", "/api/undo", {});
      applyStatePayload(data);
      showToast("Restored: " + (data.restored_files || []).join(", "), "info");
    } catch (err) {
      showToast("Undo failed: " + err.message, "error");
    }
  }

  async function resetEdits() {
    try {
      const data = await api("POST", "/api/reset", {});
      applyStatePayload(data);
      showToast("Reverted unsaved edits", "info");
    } catch (err) {
      showToast("Reset failed: " + err.message, "error");
    }
  }

  async function reloadFromDisk() {
    try {
      const data = await api("POST", "/api/reload", {});
      applyStatePayload(data);
      showToast("Reloaded figure from script", "ok");
    } catch (err) {
      showToast("Reload failed: " + err.message, "error");
    }
  }

  async function shutdownServer() {
    try {
      await api("POST", "/api/shutdown", {});
      showToast("Editor server stopped", "info");
    } catch (_e) {
      // Server may close socket immediately
    }
  }

  function initTheme() {
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const initial = prefersDark ? "dark" : "light";
    document.documentElement.dataset.theme = initial;
    els.btnTheme.textContent = initial === "dark" ? "Light" : "Dark";
    els.btnTheme.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      els.btnTheme.textContent = next === "dark" ? "Light" : "Dark";
    });
  }

  els.btnDiff.addEventListener("click", () => {
    STATE.diffOpen = !STATE.diffOpen;
    renderDiffDrawer();
  });
  els.btnCloseDiff.addEventListener("click", () => {
    STATE.diffOpen = false;
    renderDiffDrawer();
  });
  els.btnReset.addEventListener("click", resetEdits);
  els.btnUndo.addEventListener("click", undoLastSave);
  els.btnSaveSidecar.addEventListener("click", () => saveChanges("sidecar"));
  els.btnSaveCode.addEventListener("click", () => saveChanges("code"));
  els.btnReload.addEventListener("click", reloadFromDisk);
  els.btnClose.addEventListener("click", shutdownServer);

  async function pollStatus() {
    try {
      const st = await api("GET", "/api/status");
      if (Boolean(st.external_change) !== STATE.externalChange) {
        STATE.externalChange = Boolean(st.external_change);
        syncToolbar();
      }
    } catch (_e) {
      // Ignore transient disconnect
    }
  }

  async function boot() {
    initTheme();
    try {
      const data = await api("GET", "/api/state");
      applyStatePayload(data);
    } catch (err) {
      showToast("Failed to load figure state: " + err.message, "error");
    }
    setInterval(pollStatus, 2500);
  }

  boot();
})();
"""
