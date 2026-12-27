  function expParams(s) {
    const a = (Number.isFinite(s.a) && s.a > 0 && Math.abs(s.a - 1) > 1e-12) ? s.a : Math.E;
    const b = (Number.isFinite(s.b) && Math.abs(s.b) > 1e-12) ? s.b : 1;
    const c = (Number.isFinite(s.c) && Math.abs(s.c) > 1e-12) ? s.c : 1;
    return [a, b, c];
  }
  function expFwdDirect(v, a, b, c) {
    if (!Number.isFinite(v)) return NaN;
    const xc = v === 0 ? 0 : Math.sign(v) * Math.pow(Math.abs(v), c);
    return Math.pow(a, b * xc);
  }
  function expInvDirect(t, a, b, c) {
    if (!Number.isFinite(t) || t <= 0) return NaN;
    const u = (Math.log(t) / Math.log(a)) / b;
    return u === 0 ? 0 : Math.sign(u) * Math.pow(Math.abs(u), 1 / c);
  }
  function logicleCoeffs(s) {
    const t = (Number.isFinite(s.t) && s.t > 0) ? s.t : 262144;
    const m = (Number.isFinite(s.m) && s.m > 0) ? s.m : 4.5;
    const w = (Number.isFinite(s.w) && s.w >= 0) ? s.w : 0.5;
    const a = Number.isFinite(s.a) ? s.a : 0;
    const mPlusA = m + a;
    if (mPlusA <= 0 || a < -w || w >= m || (2 * w) >= mPlusA) return null;
    const wNorm = w / mPlusA;
    const x1 = (w + a) / mPlusA;
    const b = mPlusA * Math.LN10;
    let d = b;
    if (wNorm > 0) {
      let lo = 0, hi = b;
      d = 0.5 * b;
      const lnB = Math.log(b);
      for (let i = 0; i < 80; i++) {
        const f = 2 * (Math.log(d) - lnB) + wNorm * (b + d);
        if (Math.abs(f) <= 1e-15) break;
        if (f < 0) lo = d; else hi = d;
        const cand = d - f / (2 / d + wNorm);
        d = (cand > lo && cand < hi && Number.isFinite(cand)) ? cand : 0.5 * (lo + hi);
        if ((hi - lo) <= 1e-15 * b) break;
      }
    }
    const ratio = Math.exp(wNorm * (b + d));
    const uTop = 1 - x1;
    const denom = Math.expm1(b * uTop) - ratio * Math.expm1(-d * uTop);
    if (!Number.isFinite(denom) || denom <= 0) return null;
    const a0 = t / denom;
    const c0 = a0 * ratio;
    if (!Number.isFinite(a0) || !Number.isFinite(c0) || a0 <= 0 || c0 <= 0) return null;
    return { x1, b, d, a0, c0, w, m, a, t };
  }
  function logicleEvalU(c, u) {
    const bu = c.b * u;
    const negDu = -c.d * u;
    if (bu > 709) return [Infinity, Infinity];
    if (negDu > 709) return [-Infinity, Infinity];
    const val = c.a0 * Math.expm1(bu) - c.c0 * Math.expm1(negDu);
    const deriv = c.a0 * c.b * Math.exp(bu) + c.c0 * c.d * Math.exp(negDu);
    return [val, deriv];
  }
  function logicleFwd(x, s) {
    if (!Number.isFinite(x)) return NaN;
    const c = logicleCoeffs(s);
    if (!c) return x;
    if (x === 0) return c.x1;
    const slope0 = c.a0 * c.b + c.c0 * c.d;
    let lo, hi, u;
    if (x > 0) {
      const ratio = x / c.a0;
      const uAsym = Number.isFinite(ratio) ? Math.log1p(ratio) / c.b : (Math.log(x) - Math.log(c.a0)) / c.b;
      if (c.b * uAsym > 690) return c.x1 + (Math.log(x) - Math.log(c.a0)) / c.b;
      let upper = Math.max(1e-15, Math.min(x / slope0, uAsym));
      while (logicleEvalU(c, upper)[0] < x && upper < 700 / c.b) upper *= 2;
      lo = 0; hi = upper; u = Math.min(upper, uAsym);
    } else {
      const nx = -x;
      const ratio = nx / c.c0;
      const uAsym = Number.isFinite(ratio) ? -Math.log1p(ratio) / c.d : -(Math.log(nx) - Math.log(c.c0)) / c.d;
      if (-c.d * uAsym > 690) return c.x1 - (Math.log(nx) - Math.log(c.c0)) / c.d;
      let lower = Math.min(-1e-15, Math.max(-nx / slope0, uAsym));
      while (logicleEvalU(c, lower)[0] > x && -lower < 700 / c.d) lower *= 2;
      lo = lower; hi = 0; u = Math.max(lower, uAsym);
    }
    const tolX = 1e-13 * (1 + Math.abs(x));
    for (let i = 0; i < 80; i++) {
      const [val, deriv] = logicleEvalU(c, u);
      const err = val - x;
      if (Math.abs(err) <= tolX) break;
      if (err < 0) lo = u; else hi = u;
      let next = 0.5 * (lo + hi);
      if (Number.isFinite(deriv) && deriv > 0) {
        const cand = u - err / deriv;
        if (cand > lo && cand < hi && Number.isFinite(cand)) next = cand;
      }
      if (Math.abs(next - u) <= 1e-14 * (1 + Math.abs(u))) { u = next; break; }
      u = next;
    }
    return c.x1 + u;
  }
  function logicleInv(y, s) {
    if (!Number.isFinite(y)) return NaN;
    const c = logicleCoeffs(s);
    if (!c) return y;
    return logicleEvalU(c, y - c.x1)[0];
  }

  function scaleFwd(v, s) {
    if (!s || s.kind === "linear" || s.kind === "categorical" || s.kind === "datetime") return v;
    if (s.kind === "log") return v > 0 ? Math.log(v) / Math.log(s.base || 10) : NaN;
    if (s.kind === "symlog") {
      if (!Number.isFinite(v)) return NaN;
      const lt = Math.max(1e-12, Math.abs(s.linthresh || 1));
      const ls = (Number.isFinite(s.linscale) && s.linscale > 0) ? s.linscale : 1;
      const base = (Number.isFinite(s.base) && s.base > 1 + 1e-9) ? s.base : 10;
      return Math.abs(v) <= lt ? (v / lt) * ls : Math.sign(v) * (ls + Math.log(Math.abs(v) / lt) / Math.log(base));
    }
    if (s.kind === "logit") {
      if (!Number.isFinite(v)) return NaN;
      const p = Math.min(1 - 1e-7, Math.max(1e-7, v));
      return Math.log(p / (1 - p));
    }
    if (s.kind === "power") {
      if (!Number.isFinite(v)) return NaN;
      if (v === 0) return 0;
      const g = (Number.isFinite(s.gamma) && s.gamma > 0) ? s.gamma : 1;
      const eff = s.inverse ? (1 / g) : g;
      return Math.sign(v) * Math.pow(Math.abs(v), eff);
    }
    if (s.kind === "inverse") {
      return (Number.isFinite(v) && v > 0) ? -1 / v : NaN;
    }
    if (s.kind === "sine_lat") {
      if (!Number.isFinite(v)) return NaN;
      const cl = Math.min(90, Math.max(-90, v));
      return Math.sin(cl * Math.PI / 180);
    }
    if (s.kind === "mercator_lat") {
      if (!Number.isFinite(v)) return NaN;
      const bound = Number.isFinite(s.thresh) ? Math.min(89.999, Math.max(1, Math.abs(s.thresh))) : 85;
      const cl = Math.min(bound, Math.max(-bound, v)) * Math.PI / 180;
      return Math.log(Math.tan(Math.PI / 4 + 0.5 * cl));
    }
    if (s.kind === "exp") {
      const [a, b, c] = expParams(s);
      return s.inverse ? expInvDirect(v, a, b, c) : expFwdDirect(v, a, b, c);
    }
    if (s.kind === "cutoff") {
      if (!Number.isFinite(v)) return NaN;
      const ts = s.ts;
      if (!ts || !ts.length) return v;
      const m = ts.length;
      if (v <= ts[0]) return s.ys[0] + (v - ts[0]) * s.pre;
      if (v >= ts[m - 1]) return s.ys[m - 1] + (v - ts[m - 1]) * s.post;
      let idx = 0;
      while (idx + 1 < m - 1 && ts[idx + 1] <= v) idx++;
      return s.ys[idx] + (v - ts[idx]) * s.segs[idx];
    }
    if (s.kind === "asinh") {
      if (!Number.isFinite(v)) return NaN;
      const w = (Number.isFinite(s.linear_width) && s.linear_width > 0) ? s.linear_width : 1;
      return Math.asinh(v / w);
    }
    if (s.kind === "logicle") {
      return logicleFwd(v, s);
    }
    return v;
  }

  function scaleInv(t, s) {
    if (!s || s.kind === "linear" || s.kind === "categorical" || s.kind === "datetime") return t;
    if (s.kind === "log") return Math.pow(s.base || 10, t);
    if (s.kind === "symlog") {
      if (!Number.isFinite(t)) return NaN;
      const lt = Math.max(1e-12, Math.abs(s.linthresh || 1));
      const ls = (Number.isFinite(s.linscale) && s.linscale > 0) ? s.linscale : 1;
      const base = (Number.isFinite(s.base) && s.base > 1 + 1e-9) ? s.base : 10;
      return Math.abs(t) <= ls ? (t / ls) * lt : Math.sign(t) * lt * Math.pow(base, Math.abs(t) - ls);
    }
    if (s.kind === "logit") {
      if (!Number.isFinite(t)) return NaN;
      return 1 / (1 + Math.exp(-t));
    }
    if (s.kind === "power") {
      if (!Number.isFinite(t)) return NaN;
      if (t === 0) return 0;
      const g = (Number.isFinite(s.gamma) && s.gamma > 0) ? s.gamma : 1;
      const eff = s.inverse ? (1 / g) : g;
      return Math.sign(t) * Math.pow(Math.abs(t), 1 / eff);
    }
    if (s.kind === "inverse") {
      return (Number.isFinite(t) && t < 0) ? -1 / t : NaN;
    }
    if (s.kind === "sine_lat") {
      if (!Number.isFinite(t)) return NaN;
      return Math.asin(Math.min(1, Math.max(-1, t))) * 180 / Math.PI;
    }
    if (s.kind === "mercator_lat") {
      if (!Number.isFinite(t)) return NaN;
      return (2 * Math.atan(Math.exp(t)) - Math.PI / 2) * 180 / Math.PI;
    }
    if (s.kind === "exp") {
      const [a, b, c] = expParams(s);
      return s.inverse ? expFwdDirect(t, a, b, c) : expInvDirect(t, a, b, c);
    }
    if (s.kind === "cutoff") {
      if (!Number.isFinite(t)) return NaN;
      const ts = s.ts;
      if (!ts || !ts.length) return t;
      const m = ts.length;
      if (t <= s.ys[0]) return ts[0] + (t - s.ys[0]) / s.pre;
      if (t >= s.ys[m - 1]) return ts[m - 1] + (t - s.ys[m - 1]) / s.post;
      for (let i = 0; i < m - 1; i++) {
        if (s.ys[i + 1] > s.ys[i] && t >= s.ys[i] && t <= s.ys[i + 1]) {
          return ts[i] + (t - s.ys[i]) / s.segs[i];
        }
      }
      return ts[m - 1];
    }
    if (s.kind === "asinh") {
      if (!Number.isFinite(t)) return NaN;
      const w = (Number.isFinite(s.linear_width) && s.linear_width > 0) ? s.linear_width : 1;
      return w * Math.sinh(t);
    }
    if (s.kind === "logicle") {
      return logicleInv(t, s);
    }
    return t;
  }

  function dataToSvg0(ax, dx, dy) {
    const pb = ax.plot_box;
    if (ax.projection === "polar") {
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const minDim = Math.min(pb.width, pb.height);
      const labelMargin = Math.max(12, Math.min(20, minDim * 0.14));
      const maxR = Math.max(8, 0.5 * minDim - labelMargin);
      const r0 = ax.y_bounds[0];
      const r1 = ax.y_bounds[1];
      const span = Math.abs(r1 - r0) < 1e-30 ? 1 : (r1 - r0);
      const frac = (dy - r0) / span;
      return { x: cx + frac * maxR * Math.cos(dx), y: cy - frac * maxR * Math.sin(dx) };
    }
    const fx0 = scaleFwd(ax.x_bounds[0], ax.xscale);
    const fx1 = scaleFwd(ax.x_bounds[1], ax.xscale);
    const fx = scaleFwd(dx, ax.xscale);
    let tx = Math.abs(fx1 - fx0) < 1e-30 ? 0.5 : (fx - fx0) / (fx1 - fx0);
    if (ax.invert_x) tx = 1 - tx;

    const fy0 = scaleFwd(ax.y_bounds[0], ax.yscale);
    const fy1 = scaleFwd(ax.y_bounds[1], ax.yscale);
    const fy = scaleFwd(dy, ax.yscale);
    let ty = Math.abs(fy1 - fy0) < 1e-30 ? 0.5 : (fy - fy0) / (fy1 - fy0);
    if (ax.invert_y) ty = 1 - ty;

    return { x: pb.x + tx * pb.width, y: pb.y + (1 - ty) * pb.height };
  }

  function svg0ToData(ax, sx0, sy0) {
    const pb = ax.plot_box;
    if (ax.projection === "polar") {
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const minDim = Math.min(pb.width, pb.height);
      const labelMargin = Math.max(12, Math.min(20, minDim * 0.14));
      const maxR = Math.max(8, 0.5 * minDim - labelMargin);
      const dx = sx0 - cx;
      const dy = cy - sy0;
      let theta = Math.atan2(dy, dx);
      if (theta < 0) theta += 2 * Math.PI;
      const r = ax.y_bounds[0] + (Math.hypot(dx, dy) / maxR) * (ax.y_bounds[1] - ax.y_bounds[0]);
      return { x: theta, y: r };
    }
    let tx = (sx0 - pb.x) / Math.max(1e-9, pb.width);
    if (ax.invert_x) tx = 1 - tx;
    const fx0 = scaleFwd(ax.x_bounds[0], ax.xscale);
    const fx1 = scaleFwd(ax.x_bounds[1], ax.xscale);
    const dx = scaleInv(fx0 + tx * (fx1 - fx0), ax.xscale);

    let ty = 1 - (sy0 - pb.y) / Math.max(1e-9, pb.height);
    if (ax.invert_y) ty = 1 - ty;
    const fy0 = scaleFwd(ax.y_bounds[0], ax.yscale);
    const fy1 = scaleFwd(ax.y_bounds[1], ax.yscale);
    const dy = scaleInv(fy0 + ty * (fy1 - fy0), ax.yscale);
    return { x: dx, y: dy };
  }

  function twinValueAt(ax, twin, sx0, sy0, isTwinX) {
    const pb = ax.plot_box;
    let t = isTwinX ? (1 - (sy0 - pb.y) / Math.max(1e-9, pb.height)) : ((sx0 - pb.x) / Math.max(1e-9, pb.width));
    if (twin.invert) t = 1 - t;
    const f0 = scaleFwd(twin.bounds[0], twin.scale);
    const f1 = scaleFwd(twin.bounds[1], twin.scale);
    return scaleInv(f0 + t * (f1 - f0), twin.scale);
  }

  function twinToSvg0(ax, twin, dx, dy, isTwinX) {
    if (!isTwinX) {
      const twinAx = { plot_box: ax.plot_box, x_bounds: twin.bounds, y_bounds: ax.y_bounds, xscale: twin.scale, yscale: ax.yscale, invert_x: twin.invert, invert_y: ax.invert_y };
      return dataToSvg0(twinAx, dx, dy);
    }
    const twinAx = { plot_box: ax.plot_box, x_bounds: ax.x_bounds, y_bounds: twin.bounds, xscale: ax.xscale, yscale: twin.scale, invert_x: ax.invert_x, invert_y: twin.invert };
    return dataToSvg0(twinAx, dx, dy);
  }

  const SVG_NS = svg.namespaceURI;
  const MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const DAYS_SHORT = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const SUP_MAP = { "0": "\u2070", "1": "\u00b9", "2": "\u00b2", "3": "\u00b3", "4": "\u2074", "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079", "-": "\u207b" };

  function toSuperscript(n) {
    return String(n).replace(/[0-9-]/g, function(ch) { return SUP_MAP[ch] || ch; });
  }

  function pad2(n) {
    return n < 10 ? ("0" + n) : String(n);
  }

  function pad3(n) {
    return n < 10 ? ("00" + n) : (n < 100 ? ("0" + n) : String(n));
  }

  function niceStep(span, targetTicks) {
    if (!Number.isFinite(span) || span <= 0) return 1;
    const n = Math.max(2, targetTicks || 5);
    const raw = span / n;
    const exp = Math.floor(Math.log10(raw));
    const mag = Math.pow(10, exp);
    const frac = raw / mag;
    let mult;
    if (frac <= 1.4) mult = 1;
    else if (frac <= 3.0) mult = 2;
    else if (frac <= 7.0) mult = 5;
    else mult = 10;
    return mult * mag;
  }

  function fmtNum(v, step) {
    if (!Number.isFinite(v)) return "";
    const tol = 1e-12 * Math.max(1, Math.abs(step || 1));
    if (Math.abs(v) < tol) return "0";
    const av = Math.abs(v);
    if (av >= 1e5 || (av > 0 && av < 1e-3)) {
      const expStr = v.toExponential(2);
      const parts = expStr.split("e");
      let mant = parts[0];
      if (mant.indexOf(".") !== -1) mant = mant.replace(/0+$/, "").replace(/\.$/, "");
      const expNum = parseInt(parts[1], 10);
      return mant + "e" + expNum;
    }
    const dec = (Number.isFinite(step) && step > 0 && step < 1)
      ? Math.min(10, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)))
      : 0;
    let out = v.toFixed(dec);
    if (out.indexOf(".") !== -1) out = out.replace(/0+$/, "").replace(/\.$/, "");
    if (out === "-0") out = "0";
    return out;
  }

  function formatStrftime(dateObj, fmt) {
    if (!dateObj || isNaN(dateObj.getTime())) return "";
    const y = dateObj.getUTCFullYear();
    const m = dateObj.getUTCMonth();
    const d = dateObj.getUTCDate();
    const H = dateObj.getUTCHours();
    const M = dateObj.getUTCMinutes();
    const S = dateObj.getUTCSeconds();
    const w = dateObj.getUTCDay();
    return String(fmt).replace(/%([YymbBdeHMSaFT%])/g, function(_, code) {
      if (code === "Y") return String(y);
      if (code === "y") return pad2(((y % 100) + 100) % 100);
      if (code === "m") return pad2(m + 1);
      if (code === "b") return MONTHS_SHORT[m] || "";
      if (code === "B") return MONTHS_FULL[m] || "";
      if (code === "d") return pad2(d);
      if (code === "e") return String(d);
      if (code === "H") return pad2(H);
      if (code === "M") return pad2(M);
      if (code === "S") return pad2(S);
      if (code === "a") return DAYS_SHORT[w] || "";
      if (code === "F") return String(y) + "-" + pad2(m + 1) + "-" + pad2(d);
      if (code === "T") return pad2(H) + ":" + pad2(M) + ":" + pad2(S);
      if (code === "%") return "%";
      return "%" + code;
    });
  }

