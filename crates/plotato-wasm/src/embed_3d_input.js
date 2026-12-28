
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
            statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " - elev: " + state.elev.toFixed(1) + "\u00b0, azim: " + state.azim.toFixed(1) + "\u00b0, dist: " + state.dist.toFixed(2);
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
        statusEl.textContent = (ax.is_globe ? "Globe Orbit" : "3D Orbit") + " - elev: " + state.elev.toFixed(1) + "\u00b0, azim: " + state.azim.toFixed(1) + "\u00b0, dist: " + state.dist.toFixed(2);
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
        statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " - elev: " + state.elev.toFixed(1) + "\u00b0, azim: " + state.azim.toFixed(1) + "\u00b0, dist: " + state.dist.toFixed(2);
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

