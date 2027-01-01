"""Inspector, live diff drawer, and serialized API client JS for the web editor."""

from __future__ import annotations

EDITOR_UI_JS_PART2: str = r"""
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
    const rows = [
      '<div class="field-header"><span class="field-id">' + escapeHtml(a.artist_id) +
      '</span><span class="field-kind">' + escapeHtml(a.kind) + "</span></div>",
    ];
    if (["text", "annotate", "title", "xlabel", "ylabel", "suptitle"].includes(a.kind)) {
      rows.push('<label class="field"><span>Text</span><input id="inp-text" type="text" value="' + escapeHtml(p.text || "") + '"></label>');
    }
    if (a.kind === "text" || a.kind === "suptitle") {
      rows.push(
        '<div class="field-grid"><label class="field"><span>X (' + escapeHtml(p.coord_space || (a.kind === "suptitle" ? "figure" : "data")) + ')</span>' +
        '<input id="inp-x" type="number" step="any" value="' + escapeHtml(p.x ?? 0.5) + '"></label>' +
        '<label class="field"><span>Y</span><input id="inp-y" type="number" step="any" value="' + escapeHtml(p.y ?? 0.5) + '"></label></div>'
      );
    }
    if (a.kind === "annotate") {
      const xyt = p.xytext || p.xy || [0, 0];
      rows.push(
        '<div class="field-grid"><label class="field"><span>xytext X</span><input id="inp-xyt-x" type="number" step="any" value="' + escapeHtml(xyt[0]) + '"></label>' +
        '<label class="field"><span>xytext Y</span><input id="inp-xyt-y" type="number" step="any" value="' + escapeHtml(xyt[1]) + '"></label></div>'
      );
    }
    if (a.kind === "xlabel") {
      rows.push('<label class="field"><span>Anchor X (0 to 1)</span><input id="inp-x" type="number" step="0.02" min="0" max="1" value="' + escapeHtml(p.x ?? 0.5) + '"></label>');
    }
    if (a.kind === "ylabel") {
      rows.push('<label class="field"><span>Anchor Y (0 to 1)</span><input id="inp-y" type="number" step="0.02" min="0" max="1" value="' + escapeHtml(p.y ?? 0.5) + '"></label>');
    }
    if (["text", "annotate", "title", "xlabel", "ylabel", "suptitle", "legend"].includes(a.kind)) {
      const fsVal = p.fontsize != null ? p.fontsize : 9.0;
      const colVal = (p.color && /^#[0-9a-fA-F]{6}$/.test(p.color)) ? p.color : "#111827";
      const showColor = a.kind !== "legend";
      rows.push(
        '<div class="field-grid"><label class="field"><span>Font Size (pt)</span>' +
        '<input id="inp-fontsize" type="number" step="0.5" min="4" max="72" value="' + escapeHtml(fsVal) + '"></label>' +
        (showColor
          ? '<label class="field"><span>Color</span><div class="color-row"><input id="inp-color-swatch" type="color" value="' + escapeHtml(colVal) + '"><input id="inp-color" type="text" value="' + escapeHtml(p.color || colVal) + '"></div></label>'
          : "<div></div>") + "</div>"
      );
    }
    if (["text", "annotate", "suptitle"].includes(a.kind)) {
      const curHa = (p.ha || "left").toLowerCase();
      const curVa = (p.va || "center").toLowerCase();
      rows.push('<div class="field"><span>Horizontal Align (ha)</span><div class="seg-group" data-field="ha">' +
        ["left", "center", "right"].map((v) => '<button type="button" class="seg-btn' + (curHa === v ? " active" : "") + '" data-val="' + v + '">' + v + "</button>").join("") + "</div></div>");
      rows.push('<div class="field"><span>Vertical Align (va)</span><div class="seg-group" data-field="va">' +
        ["bottom", "center", "top", "baseline"].map((v) => '<button type="button" class="seg-btn' + (curVa === v ? " active" : "") + '" data-val="' + v + '">' + v + "</button>").join("") + "</div></div>");
    }
    if ((a.kind === "xlim" && Array.isArray(p.xlim)) || (a.kind === "ylim" && Array.isArray(p.ylim))) {
      const pair = a.kind === "xlim" ? p.xlim : p.ylim;
      const lbl = a.kind === "xlim" ? "X" : "Y";
      rows.push(
        '<div class="field-grid"><label class="field"><span>' + lbl + ' Start</span><input id="inp-lim-lo" type="number" step="any" value="' + escapeHtml(pair[0]) + '"></label>' +
        '<label class="field"><span>' + lbl + ' End</span><input id="inp-lim-hi" type="number" step="any" value="' + escapeHtml(pair[1]) + '"></label></div>'
      );
    }
    if (a.kind === "legend") {
      const locs = [
        ["ur", "Upper Right (ur)"], ["ul", "Upper Left (ul)"], ["ll", "Lower Left (ll)"], ["lr", "Lower Right (lr)"],
        ["uc", "Upper Center (uc)"], ["lc", "Lower Center (lc)"], ["cl", "Center Left (cl)"], ["cr", "Center Right (cr)"],
        ["c", "Center (c)"], ["r", "Outer Right (r)"], ["l", "Outer Left (l)"], ["t", "Outer Top (t)"], ["b", "Outer Bottom (b)"],
      ];
      const curLoc = (p.loc || "ur").toLowerCase();
      rows.push('<label class="field"><span>Legend Location (loc)</span><select id="inp-loc">' +
        locs.map(([k, lbl]) => '<option value="' + k + '"' + (curLoc === k ? " selected" : "") + ">" + lbl + "</option>").join("") + "</select></label>");
      rows.push('<label class="field"><span>Legend Title</span><input id="inp-leg-title" type="text" value="' + escapeHtml(p.title || "") + '"></label>');
    }
    els.inspectorForm.innerHTML = rows.join("");
    wireInspectorInputs(a);
    renderProvenance(a);
  }

  function wireInspectorInputs(a) {
    const parseNum = (el) => {
      const v = Number(el.value);
      return el.value.trim() !== "" && Number.isFinite(v) ? v : null;
    };
    const bindChange = (id, fn) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("change", () => {
        const patch = fn(el);
        if (patch) commitUpdate(a.artist_id, patch);
        else renderInspector();
      });
    };
    bindChange("inp-text", (el) => ({ text: el.value }));
    bindChange("inp-x", (el) => { const v = parseNum(el); return v == null ? null : { x: v }; });
    bindChange("inp-y", (el) => { const v = parseNum(el); return v == null ? null : { y: v }; });
    bindChange("inp-fontsize", (el) => { const v = parseNum(el); return (v == null || v <= 0) ? null : { fontsize: v }; });
    bindChange("inp-color", (el) => el.value.trim() ? { color: el.value.trim() } : null);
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
      const onXyt = () => {
        const vx = parseNum(xytX), vy = parseNum(xytY);
        if (vx != null && vy != null) commitUpdate(a.artist_id, { xytext: [vx, vy] });
        else renderInspector();
      };
      xytX.addEventListener("change", onXyt);
      xytY.addEventListener("change", onXyt);
    }
    const limLo = document.getElementById("inp-lim-lo");
    const limHi = document.getElementById("inp-lim-hi");
    if (limLo && limHi) {
      const onLim = () => {
        const v0 = parseNum(limLo), v1 = parseNum(limHi);
        if (v0 != null && v1 != null && Math.abs(v1 - v0) > 1e-12) commitUpdate(a.artist_id, { [a.kind]: [v0, v1] });
        else renderInspector();
      };
      limLo.addEventListener("change", onLim);
      limHi.addEventListener("change", onLim);
    }
    for (const seg of els.inspectorForm.querySelectorAll(".seg-group")) {
      const field = seg.dataset.field;
      for (const btn of seg.querySelectorAll(".seg-btn")) {
        btn.addEventListener("click", () => commitUpdate(a.artist_id, { [field]: btn.dataset.val }));
      }
    }
  }

  function renderProvenance(a) {
    const prov = a.provenance;
    const diags = (STATE.preview && STATE.preview.diagnostics || []).filter((d) => d.artist_id === a.artist_id);
    const parts = [];
    if (prov && prov.file_name) {
      parts.push('<div class="prov-line"><strong>Source:</strong> <code>' + escapeHtml(prov.file_name + ":" + prov.lineno) + "</code> (" + escapeHtml(a.call_method) + ")</div>");
    } else {
      parts.push('<div class="prov-line"><strong>Source:</strong> Untracked artist (edits save to <code>*.tweaks.json</code>)</div>');
    }
    for (const d of diags) {
      const cls = d.mode === "source" ? "diag-code" : "diag-sidecar";
      parts.push('<div class="diag-item ' + cls + '"><span>' + escapeHtml(d.field) + "</span>: " + escapeHtml(d.reason) + "</div>");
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
    if (prev && prev.error) {
      els.diffBody.innerHTML = '<div class="diag-item diag-sidecar">' + escapeHtml(prev.error) + "</div>";
      return;
    }
    if (!prev || (!prev.has_source_changes && !prev.has_sidecar_changes)) {
      els.diffBody.innerHTML = '<div class="diff-empty">No pending changes yet. Click or drag an element on the figure to see a live unified diff.</div>';
      return;
    }
    const cards = [];
    for (const sf of (prev.source_diffs || [])) {
      cards.push(
        '<div class="diff-card"><div class="diff-card-head"><span class="tag tag-code">Python Source</span> <code>' +
        escapeHtml(sf.name) + '</code> <span class="muted">(' + sf.applied_count + " span rewrite" + (sf.applied_count === 1 ? "" : "s") + ")</span></div>" +
        '<pre class="diff-code">' + formatDiffHtml(sf.diff) + "</pre></div>"
      );
    }
    if (prev.sidecar && prev.sidecar.diff) {
      cards.push(
        '<div class="diff-card"><div class="diff-card-head"><span class="tag tag-sidecar">Tweaks Sidecar</span> <code>' +
        escapeHtml(prev.sidecar.name) + '</code> <span class="muted">(' + prev.sidecar.count + " artist" + (prev.sidecar.count === 1 ? "" : "s") + ")</span></div>" +
        '<pre class="diff-code">' + formatDiffHtml(prev.sidecar.diff) + "</pre></div>"
      );
    }
    const blocks = cards.length ? ['<div class="diff-grid">' + cards.join("") + "</div>"] : [];
    const sidecarNotes = (prev.diagnostics || []).filter((d) => d.mode === "sidecar");
    if (sidecarNotes.length) {
      blocks.push('<div class="diff-notes">' + sidecarNotes.map((d) =>
        '<div class="diag-item diag-sidecar"><strong>' + escapeHtml(d.artist_id + "." + d.field) + "</strong>: " + escapeHtml(d.reason) + "</div>"
      ).join("") + "</div>");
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
    const incomingSid = typeof data.session_id === "string" && data.session_id ? data.session_id : null;
    const sameSession = Boolean(STATE.sessionId && (!incomingSid || incomingSid === STATE.sessionId));
    if (sameSession && typeof data.revision === "number" && data.revision < STATE.revision) {
      return;
    }
    if (incomingSid && incomingSid !== STATE.sessionId) {
      STATE.sessionId = incomingSid;
      STATE.revision = -1;
    }
    if (typeof data.revision === "number") STATE.revision = data.revision;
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
    STATE.needsResync = false;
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

  function enqueueMutation(fn) {
    STATE.inFlight += 1;
    syncToolbar();
    const task = mutationChain.then(fn, fn).finally(() => {
      STATE.inFlight = Math.max(0, STATE.inFlight - 1);
      syncToolbar();
    });
    mutationChain = task.catch(() => {});
    return task;
  }

  function commitUpdate(artistId, changes) {
    return enqueueMutation(async () => {
      try {
        const data = await api("POST", "/api/update", { artist_id: artistId, changes });
        applyStatePayload(data);
      } catch (err) {
        if (!err.status) STATE.needsResync = true;
        showToast("Update failed: " + err.message, "error");
        renderInspector();
      }
    });
  }

  function saveChanges(mode) {
    return enqueueMutation(async () => {
      try {
        const data = await api("POST", "/api/save", { mode });
        applyStatePayload(data);
        const written = (data.saved_files || []).concat(data.sidecar_files || []);
        showToast("Saved: " + (written.join(", ") || "no changes"), "ok");
      } catch (err) {
        if (err.conflict || !err.status) STATE.needsResync = true;
        showToast("Save failed: " + err.message, "error");
      }
    });
  }

  function undoLastSave() {
    return enqueueMutation(async () => {
      try {
        const data = await api("POST", "/api/undo", {});
        applyStatePayload(data);
        showToast("Restored: " + (data.restored_files || []).join(", "), "info");
      } catch (err) {
        if (err.conflict || !err.status) STATE.needsResync = true;
        showToast("Undo failed: " + err.message, "error");
      }
    });
  }

  function resetEdits() {
    return enqueueMutation(async () => {
      try {
        const data = await api("POST", "/api/reset", {});
        applyStatePayload(data);
        showToast("Reverted unsaved edits", "info");
      } catch (err) {
        STATE.needsResync = true;
        showToast("Reset failed: " + err.message, "error");
      }
    });
  }

  function resyncFromServer() {
    return enqueueMutation(async () => {
      try {
        const data = await api("GET", "/api/state");
        applyStatePayload(data);
        showToast("Resynchronized state", "ok");
      } catch (err) {
        STATE.needsResync = true;
        showToast("Resync failed: " + err.message, "error");
      }
    });
  }

  function reloadFromDisk() {
    return enqueueMutation(async () => {
      try {
        const data = await api("POST", "/api/reload", {});
        applyStatePayload(data);
        showToast("Reloaded figure from script", "ok");
      } catch (err) {
        STATE.needsResync = true;
        showToast("Reload failed: " + err.message, "error");
      }
    });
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

  els.btnDiff.addEventListener("click", () => { STATE.diffOpen = !STATE.diffOpen; renderDiffDrawer(); });
  els.btnCloseDiff.addEventListener("click", () => { STATE.diffOpen = false; renderDiffDrawer(); });
  els.btnResync.addEventListener("click", resyncFromServer);
  els.btnReset.addEventListener("click", resetEdits);
  els.btnUndo.addEventListener("click", undoLastSave);
  els.btnSaveSidecar.addEventListener("click", () => saveChanges("sidecar"));
  els.btnSaveCode.addEventListener("click", () => saveChanges("code"));
  els.btnReload.addEventListener("click", reloadFromDisk);
  els.btnClose.addEventListener("click", shutdownServer);

  async function pollStatus() {
    if (!TOKEN) return;
    try {
      const st = await api("GET", "/api/status");
      if (Boolean(st.external_change) !== STATE.externalChange) {
        STATE.externalChange = Boolean(st.external_change);
        syncToolbar();
      }
    } catch (_e) {
      STATE.needsResync = true;
      syncToolbar();
    }
  }

  async function startAuthorizedSession() {
    els.pairOverlay.style.display = "none";
    try {
      const data = await api("GET", "/api/state");
      applyStatePayload(data);
    } catch (err) {
      STATE.needsResync = true;
      syncToolbar();
      showToast("Failed to load figure state: " + err.message, "error");
    }
  }

  els.pairForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const code = (els.pairCodeInput.value || "").trim();
    if (!code) {
      els.pairErr.textContent = "Enter the pairing code printed in your terminal.";
      return;
    }
    els.pairErr.textContent = "";
    try {
      const res = await api("POST", "/api/pair", { code }, true);
      TOKEN = res.token || "";
      els.pairCodeInput.value = "";
      await startAuthorizedSession();
    } catch (err) {
      els.pairErr.textContent = err.message || "Pairing failed";
    }
  });

  initTheme();
  setInterval(pollStatus, 2500);
})();
"""
