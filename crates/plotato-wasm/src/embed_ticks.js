  function computeDateTicks(lo, hi, targetTicks, tzOffset, fmt) {
    const tMin = Math.min(lo, hi);
    const tMax = Math.max(lo, hi);
    const span = tMax - tMin;
    if (!Number.isFinite(span) || span <= 0) return [];
    const n = Math.max(2, targetTicks || 5);
    const tz = Number.isFinite(tzOffset) ? tzOffset : 0;
    const sMin = tMin + tz;
    const sMax = tMax + tz;
    const approx = span / n;
    const out = [];
    const maxTicks = 40;

    if (approx >= 180 * 86400) {
      const yStep = Math.max(1, Math.round(niceStep(span / (365.2425 * 86400), n)));
      const d0 = new Date(sMin * 1000);
      if (isNaN(d0.getTime())) return [];
      const y0 = Math.floor(d0.getUTCFullYear() / yStep) * yStep;
      for (let i = 0; i < maxTicks; i++) {
        const yr = y0 + i * yStep;
        const sec = Date.UTC(yr, 0, 1) / 1000;
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : String(yr) });
        }
      }
      return out;
    }

    if (approx >= 20 * 86400) {
      const mSpan = span / (30.4375 * 86400);
      const mSteps = [1, 2, 3, 4, 6];
      let mStep = 6;
      for (let i = 0; i < mSteps.length; i++) {
        if (mSpan / mSteps[i] <= n * 1.45) { mStep = mSteps[i]; break; }
      }
      const d0 = new Date(sMin * 1000);
      if (isNaN(d0.getTime())) return [];
      let yr = d0.getUTCFullYear();
      let mo = Math.floor(d0.getUTCMonth() / mStep) * mStep;
      for (let i = 0; i < maxTicks; i++) {
        const sec = Date.UTC(yr, mo, 1) / 1000;
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : formatStrftime(dt, "%b %Y") });
        }
        mo += mStep;
        while (mo >= 12) { mo -= 12; yr += 1; }
      }
      return out;
    }

    if (approx >= 12 * 3600) {
      const dSpan = span / 86400;
      const dSteps = [1, 2, 5, 7, 10, 14];
      let dStep = 14;
      for (let i = 0; i < dSteps.length; i++) {
        if (dSpan / dSteps[i] <= n * 1.45) { dStep = dSteps[i]; break; }
      }
      const stepSec = dStep * 86400;
      const startDay = Math.floor(sMin / 86400);
      let sec = Math.floor(startDay / dStep) * stepSec;
      for (let i = 0; i < maxTicks; i++) {
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : formatStrftime(dt, "%b %e") });
        }
        sec += stepSec;
      }
      return out;
    }

    let stepSec;
    let autoFmt;
    let subSec = false;
    if (approx >= 1800) {
      const hSteps = [1, 2, 3, 4, 6, 12];
      let hStep = 12;
      for (let i = 0; i < hSteps.length; i++) {
        if ((span / 3600) / hSteps[i] <= n * 1.45) { hStep = hSteps[i]; break; }
      }
      stepSec = hStep * 3600;
      autoFmt = "%H:%M";
    } else if (approx >= 30) {
      const minSteps = [1, 2, 5, 10, 15, 30];
      let minStep = 30;
      for (let i = 0; i < minSteps.length; i++) {
        if ((span / 60) / minSteps[i] <= n * 1.45) { minStep = minSteps[i]; break; }
      }
      stepSec = minStep * 60;
      autoFmt = "%H:%M";
    } else if (approx >= 0.5) {
      const secSteps = [1, 2, 5, 10, 15, 30];
      let sStep = 30;
      for (let i = 0; i < secSteps.length; i++) {
        if (span / secSteps[i] <= n * 1.45) { sStep = secSteps[i]; break; }
      }
      stepSec = sStep;
      autoFmt = "%H:%M:%S";
    } else {
      stepSec = niceStep(span, n);
      autoFmt = "%H:%M:%S";
      subSec = true;
    }

    let sec = Math.ceil((sMin - 1e-6 * stepSec) / stepSec) * stepSec;
    for (let i = 0; i < maxTicks; i++) {
      if (sec > sMax + 1e-6 * stepSec) break;
      if (sec >= sMin - 1e-6 * stepSec) {
        const dt = new Date(sec * 1000);
        let lbl;
        if (fmt) {
          lbl = formatStrftime(dt, fmt);
        } else if (subSec) {
          lbl = formatStrftime(dt, autoFmt) + "." + pad3(dt.getUTCMilliseconds());
        } else {
          lbl = formatStrftime(dt, autoFmt);
        }
        out.push({ value: sec - tz, label: lbl });
      }
      sec += stepSec;
    }
    return out;
  }

  function computeNiceTicks(lo, hi, scale, targetTicks, tzOffset, dateFmt) {
    const kind = (scale && scale.kind) ? scale.kind : "linear";
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];

    if (kind === "datetime") {
      return computeDateTicks(lo, hi, targetTicks, tzOffset, dateFmt);
    }

    if (kind === "categorical" && scale && Array.isArray(scale.labels)) {
      const iMin = Math.max(0, Math.ceil(Math.min(lo, hi) - 1e-6));
      const iMax = Math.min(scale.labels.length - 1, Math.floor(Math.max(lo, hi) + 1e-6));
      if (iMin > iMax) return [];
      const stride = Math.max(1, Math.ceil((iMax - iMin + 1) / Math.max(2, targetTicks || 6)));
      const out = [];
      for (let i = iMin; i <= iMax; i += stride) {
        out.push({ value: i, label: String(scale.labels[i]) });
      }
      return out;
    }

    if (kind === "log") {
      const base = (scale && Number.isFinite(scale.base) && scale.base > 1) ? scale.base : 10;
      let vMin = Math.min(lo, hi);
      let vMax = Math.max(lo, hi);
      if (vMax <= 0) return [];
      if (vMin <= 0) vMin = vMax / Math.pow(base, 6);
      const eMin = Math.log(vMin) / Math.log(base);
      const eMax = Math.log(vMax) / Math.log(base);
      const decades = eMax - eMin;
      if (decades >= 1.5) {
        const eStep = Math.max(1, Math.ceil(decades / Math.max(2, targetTicks || 5)));
        const kStart = Math.ceil((eMin - 1e-9) / eStep) * eStep;
        const kEnd = Math.floor(eMax + 1e-9);
        const out = [];
        for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k += eStep, cnt++) {
          const val = Math.pow(base, k);
          let lbl;
          if (Math.abs(base - 10) < 1e-9) {
            lbl = (k >= -2 && k <= 3) ? fmtNum(val, val) : ("10" + toSuperscript(k));
          } else {
            lbl = fmtNum(base, 1) + toSuperscript(k);
          }
          out.push({ value: val, label: lbl });
        }
        return out;
      }
      // Narrow log range (< 1.5 decades): 1-2-5 nice ticks
      const step = niceStep(vMax - vMin, targetTicks);
      const kStart = Math.ceil((vMin - 1e-9 * step) / step);
      const kEnd = Math.floor((vMax + 1e-9 * step) / step);
      const out = [];
      for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
        const val = k * step;
        if (val > 0) out.push({ value: val, label: fmtNum(val, step) });
      }
      return out;
    }

    if (kind === "logicle") {
      const vMin = Math.min(lo, hi);
      const vMax = Math.max(lo, hi);
      if (!Number.isFinite(vMin) || !Number.isFinite(vMax) || vMax <= vMin) return [];
      const c = logicleCoeffs(scale);
      let rawLt = 100;
      if (c) {
        const yEdge = (2 * c.w + c.a) / (c.m + c.a);
        const inv = Math.abs(logicleEvalU(c, yEdge - c.x1)[0]);
        if (Number.isFinite(inv) && inv > 0) {
          rawLt = inv;
        } else {
          const exp = -Math.max(-12, Math.min(12, c.m - 2 * c.w));
          rawLt = Math.abs(c.t * Math.pow(10, exp));
        }
      }
      const lt = (Number.isFinite(rawLt) && rawLt > 0)
        ? Math.pow(10, Math.max(-12, Math.min(12, Math.round(Math.log10(rawLt)))))
        : 100;
      if (vMax - vMin <= 2.5 * lt) {
        const step = niceStep(vMax - vMin, targetTicks);
        const kStart = Math.ceil((vMin - 1e-9 * step) / step);
        const kEnd = Math.floor((vMax + 1e-9 * step) / step);
        const out = [];
        for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
          const val = Math.abs(k * step) < 1e-12 * step ? 0 : (k * step);
          out.push({ value: val, label: fmtNum(val, step) });
        }
        return out;
      }
      const ltExp = Math.round(Math.log10(lt));
      const vals = [];
      if (vMin < -lt) {
        const maxNegExp = Math.floor(Math.log10(-vMin) + 1e-9);
        for (let k = maxNegExp; k >= ltExp; k--) {
          const v = -Math.pow(10, k);
          if (v >= vMin - 1e-9 * Math.abs(v) && v <= vMax + 1e-9 * Math.abs(v)) vals.push(v);
        }
      }
      if (vMin <= 0 && vMax >= 0) vals.push(0);
      if (vMax > lt) {
        const maxPosExp = Math.floor(Math.log10(vMax) + 1e-9);
        for (let k = ltExp; k <= maxPosExp; k++) {
          const v = Math.pow(10, k);
          if (v >= vMin - 1e-9 * v && v <= vMax + 1e-9 * v) vals.push(v);
        }
      }
      const maxN = Math.max(4, (targetTicks || 6) + 2);
      const stride = vals.length > maxN ? Math.ceil(vals.length / maxN) : 1;
      const out = [];
      for (let i = 0; i < vals.length; i += stride) {
        const v = vals[i];
        const stepHint = Math.abs(v) <= lt ? lt : Math.abs(v);
        out.push({ value: v, label: fmtNum(v, stepHint) });
      }
      if (vMin <= 0 && vMax >= 0 && !out.some(function(t) { return t.value === 0; })) {
        out.push({ value: 0, label: "0" });
        out.sort(function(a, b) { return a.value - b.value; });
      }
      return out;
    }

    const vMin = Math.min(lo, hi);
    const vMax = Math.max(lo, hi);
    const span = vMax - vMin;
    if (!Number.isFinite(span) || span <= 0) return [];
    const step = niceStep(span, targetTicks);
    const kStart = Math.ceil((vMin - 1e-9 * step) / step);
    const kEnd = Math.floor((vMax + 1e-9 * step) / step);
    const isLat = (kind === "sine_lat" || kind === "mercator_lat");
    const out = [];
    for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
      const val = Math.abs(k * step) < 1e-12 * step ? 0 : (k * step);
      let lbl = fmtNum(val, step);
      if (isLat) lbl += "\u00b0";
      out.push({ value: val, label: lbl });
    }
    return out;
  }

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      if (attrs[k] !== null && attrs[k] !== undefined && attrs[k] !== "") {
        el.setAttribute(k, String(attrs[k]));
      }
    }
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function tickEndpointsJs(pos, size, dir, posOut) {
    const sign = posOut ? 1 : -1;
    if (dir === "in") return [pos - sign * size, pos];
    if (dir === "inout") return [pos - 0.5 * sign * size, pos + 0.5 * sign * size];
    return [pos, pos + sign * size];
  }

  function updateDynamicTicks(ax, forceDynamic) {
    if (!ax || !ax.dynamic_ticks || ax.is_3d || !ax.tick_geom) return;
    const v = view2d.get(ax.axes_id);
    if (!v) return;
    const isTransformed = !!forceDynamic || !!ax._streamBoundsUpdated || Math.abs(v.zx - 1) > 1e-5 || Math.abs(v.zy - 1) > 1e-5 || Math.abs(v.tx) > 0.05 || Math.abs(v.ty) > 0.05;
    const staticTicksX = svg.querySelector('[data-mp-static-ticks-x="' + ax.axes_id + '"]');
    const staticTicksY = svg.querySelector('[data-mp-static-ticks-y="' + ax.axes_id + '"]');
    const staticGrid = svg.querySelector('[data-mp-static-grid="' + ax.axes_id + '"]');
    const dynTicks = svg.querySelector('[data-mp-dyn-ax="' + ax.axes_id + '"]');
    const dynGrid = svg.querySelector('[data-mp-dyn-grid="' + ax.axes_id + '"]');

    if (!isTransformed) {
      if (staticTicksX) staticTicksX.style.display = "";
      if (staticTicksY) staticTicksY.style.display = "";
      if (staticGrid) staticGrid.style.display = "";
      if (dynTicks) while (dynTicks.firstChild) dynTicks.removeChild(dynTicks.firstChild);
      if (dynGrid) while (dynGrid.firstChild) dynGrid.removeChild(dynGrid.firstChild);
      return;
    }

    if (staticTicksX) staticTicksX.style.display = "none";
    if (staticTicksY) staticTicksY.style.display = "none";
    if (staticGrid) staticGrid.style.display = "none";
    if (dynTicks) while (dynTicks.firstChild) dynTicks.removeChild(dynTicks.firstChild);
    if (dynGrid) while (dynGrid.firstChild) dynGrid.removeChild(dynGrid.firstChild);

    const pb = ax.plot_box;
    const g = ax.tick_geom;
    const pBL = svg0ToData(ax, (pb.x - v.tx) / v.zx, (pb.y + pb.height - v.ty) / v.zy);
    const pTR = svg0ToData(ax, (pb.x + pb.width - v.tx) / v.zx, (pb.y - v.ty) / v.zy);
    const targetX = Math.max(2, Math.min(8, Math.round(pb.width / ((ax.xscale && ax.xscale.kind === "datetime") ? 58 : 44))));
    const targetY = Math.max(2, Math.min(8, Math.round(pb.height / 32)));

    const xTicks = computeNiceTicks(pBL.x, pTR.x, ax.xscale, targetX, ax.x_tz_offset, ax.x_date_fmt);
    const yTicks = computeNiceTicks(pBL.y, pTR.y, ax.yscale, targetY, ax.y_tz_offset, ax.y_date_fmt);

    const tickFrag = dynTicks ? document.createDocumentFragment() : null;
    const gridFrag = dynGrid ? document.createDocumentFragment() : null;
    const refY = 0.5 * (ax.y_bounds[0] + ax.y_bounds[1]);
    const refX = 0.5 * (ax.x_bounds[0] + ax.x_bounds[1]);

    // X dynamic ticks & gridlines
    const xPosList = [];
    for (let i = 0; i < xTicks.length; i++) {
      const sp0 = dataToSvg0(ax, xTicks[i].value, refY);
      const px = v.tx + v.zx * sp0.x;
      if (Number.isFinite(px) && px >= pb.x - 0.5 && px <= pb.x + pb.width + 0.5) {
        xPosList.push({ px: px, label: xTicks[i].label });
      }
    }
    xPosList.sort(function(a, b) { return a.px - b.px; });

    const xOnTop = ax.x_tick_side === "top";
    const xTickOut = (g.x_tick_width > 0 && g.x_tick_dir !== "in") ? g.x_tick_len : 0;
    const fsX = ax.x_tick_font_size || 8;
    const rotX = -(g.tick_rotation_x || 0);
    const cosX = Math.abs(Math.cos(rotX * Math.PI / 180));
    const anchorY = xOnTop
      ? (g.x_tick_y - xTickOut - g.tick_pad - 0.5 * fsX * cosX)
      : (g.x_tick_y + xTickOut + g.tick_pad + 0.5 * fsX * cosX);
    let xAnchor = "middle";
    if (rotX > 1e-6) xAnchor = xOnTop ? "end" : "start";
    else if (rotX < -1e-6) xAnchor = xOnTop ? "start" : "end";

    let lastXLabelRight = -Infinity;
    for (let i = 0; i < xPosList.length; i++) {
      const item = xPosList[i];
      if (gridFrag && g.grid_x) {
        gridFrag.appendChild(svgEl("line", {
          x1: item.px.toFixed(2), y1: pb.y.toFixed(2),
          x2: item.px.toFixed(2), y2: (pb.y + pb.height).toFixed(2),
          stroke: g.grid_color, "stroke-width": g.grid_linewidth.toFixed(2),
          "stroke-opacity": g.grid_alpha < 0.999 ? g.grid_alpha.toFixed(3) : null,
          "stroke-dasharray": g.grid_dasharray || null
        }));
      }
      if (tickFrag) {
        if (g.x_tick_len > 0 && g.x_tick_width > 0) {
          const ends = tickEndpointsJs(g.x_tick_y, g.x_tick_len, g.x_tick_dir, !xOnTop);
          tickFrag.appendChild(svgEl("line", {
            x1: item.px.toFixed(2), y1: ends[0].toFixed(2),
            x2: item.px.toFixed(2), y2: ends[1].toFixed(2),
            stroke: ax.x_tick_color, "stroke-width": g.x_tick_width.toFixed(2),
            class: tickChromeClass(ax.adaptive_x_ticks, "stroke")
          }));
        }
        if (ax.show_x_ticklabels && item.label) {
          const estW = item.label.length * fsX * 0.56 + 4;
          const canDraw = Math.abs(rotX) > 1e-6 || (item.px - 0.5 * estW >= lastXLabelRight);
          if (canDraw) {
            const attrs = {
              x: item.px.toFixed(2), y: anchorY.toFixed(2),
              "font-size": fsX.toFixed(2), "font-family": ax.x_tick_font_family,
              fill: ax.x_tick_label_color || ax.x_tick_color, "text-anchor": xAnchor, "dominant-baseline": "central",
              class: tickChromeClass(ax.adaptive_x_labels, "text")
            };
            if (Math.abs(rotX) > 1e-6) {
              attrs.transform = "rotate(" + rotX.toFixed(2) + ", " + item.px.toFixed(2) + ", " + anchorY.toFixed(2) + ")";
            }
            tickFrag.appendChild(svgEl("text", attrs, item.label));
            lastXLabelRight = item.px + 0.5 * estW;
          }
        }
      }
    }

    // Y dynamic ticks & gridlines
    const yPosList = [];
    for (let i = 0; i < yTicks.length; i++) {
      const sp0 = dataToSvg0(ax, refX, yTicks[i].value);
      const py = v.ty + v.zy * sp0.y;
      if (Number.isFinite(py) && py >= pb.y - 0.5 && py <= pb.y + pb.height + 0.5) {
        yPosList.push({ py: py, label: yTicks[i].label });
      }
    }
    yPosList.sort(function(a, b) { return a.py - b.py; });

    const yOnRight = ax.y_tick_side === "right";
    const yTickOut = (g.y_tick_width > 0 && g.y_tick_dir !== "in") ? g.y_tick_len : 0;
    const fsY = ax.y_tick_font_size || ax.x_tick_font_size || 8;
    const rotY = -(g.tick_rotation_y || 0);
    const yColor = ax.y_tick_color || ax.x_tick_color;
    const yLabelColor = ax.y_tick_label_color || yColor;
    const labelX = yOnRight ? (g.y_tick_x + yTickOut + g.tick_pad) : (g.y_tick_x - yTickOut - g.tick_pad);
    const yAnchor = yOnRight ? "start" : "end";

    let lastYLabelBottom = -Infinity;
    for (let i = 0; i < yPosList.length; i++) {
      const item = yPosList[i];
      if (gridFrag && g.grid_y) {
        gridFrag.appendChild(svgEl("line", {
          x1: pb.x.toFixed(2), y1: item.py.toFixed(2),
          x2: (pb.x + pb.width).toFixed(2), y2: item.py.toFixed(2),
          stroke: g.grid_color, "stroke-width": g.grid_linewidth.toFixed(2),
          "stroke-opacity": g.grid_alpha < 0.999 ? g.grid_alpha.toFixed(3) : null,
          "stroke-dasharray": g.grid_dasharray || null
        }));
      }
      if (tickFrag) {
        if (g.y_tick_len > 0 && g.y_tick_width > 0) {
          const ends = tickEndpointsJs(g.y_tick_x, g.y_tick_len, g.y_tick_dir, yOnRight);
          tickFrag.appendChild(svgEl("line", {
            x1: ends[0].toFixed(2), y1: item.py.toFixed(2),
            x2: ends[1].toFixed(2), y2: item.py.toFixed(2),
            stroke: yColor, "stroke-width": g.y_tick_width.toFixed(2),
            class: tickChromeClass(ax.adaptive_y_ticks, "stroke")
          }));
        }
        if (ax.show_y_ticklabels && item.label) {
          const canDraw = (item.py - 0.55 * fsY >= lastYLabelBottom);
          if (canDraw) {
            const attrs = {
              x: labelX.toFixed(2), y: item.py.toFixed(2),
              "font-size": fsY.toFixed(2), "font-family": ax.x_tick_font_family,
              fill: yLabelColor, "text-anchor": yAnchor, "dominant-baseline": "central",
              class: tickChromeClass(ax.adaptive_y_labels, "text")
            };
            if (Math.abs(rotY) > 1e-6) {
              attrs.transform = "rotate(" + rotY.toFixed(2) + ", " + labelX.toFixed(2) + ", " + item.py.toFixed(2) + ")";
            }
            tickFrag.appendChild(svgEl("text", attrs, item.label));
            lastYLabelBottom = item.py + 0.55 * fsY;
          }
        }
      }
    }

    if (dynGrid && gridFrag) dynGrid.appendChild(gridFrag);
    if (dynTicks && tickFrag) dynTicks.appendChild(tickFrag);
  }

  function fmtVal(v, s, dateFmt, tzOffset) {
    if (!Number.isFinite(v)) return "NaN";
    if (s && s.kind === "categorical" && Array.isArray(s.labels)) {
      const idx = Math.round(v);
      if (Math.abs(v - idx) < 0.35 && idx >= 0 && idx < s.labels.length) {
        return s.labels[idx];
      }
    }
    if (s && s.kind === "datetime") {
      try {
        const tz = Number.isFinite(tzOffset) ? tzOffset : 0;
        const d = new Date((v + tz) * 1000);
        if (dateFmt) return formatStrftime(d, dateFmt);
        return d.toISOString().slice(0, 19).replace("T", " ");
      } catch (_) {}
    }
    const av = Math.abs(v);
    const num = (av !== 0 && (av >= 1e5 || av < 1e-3))
      ? v.toExponential(3)
      : Number(v.toPrecision(5)).toString();
    if (s && (s.kind === "sine_lat" || s.kind === "mercator_lat")) {
      return num + "\u00b0";
    }
    return num;
  }

  function findAxes2dAt(sx, sy) {
    for (let i = all2dAxes.length - 1; i >= 0; i--) {
      const ax = all2dAxes[i];
      const pb = ax.plot_box;
      if (sx >= pb.x && sx <= pb.x + pb.width && sy >= pb.y && sy <= pb.y + pb.height) {
        return ax;
      }
    }
    return null;
  }

