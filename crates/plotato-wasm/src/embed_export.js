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
