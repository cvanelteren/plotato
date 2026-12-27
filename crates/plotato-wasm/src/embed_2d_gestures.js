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

