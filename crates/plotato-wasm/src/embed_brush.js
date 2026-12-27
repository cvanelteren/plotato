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

