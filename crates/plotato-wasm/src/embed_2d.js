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

