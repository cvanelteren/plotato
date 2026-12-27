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
