export type FormatView = "all" | "svg" | "pdf" | "png";
export type FormatKind = "svg" | "pdf" | "gpu_png" | "cpu_png" | "png";
export type MarkerShape = "circle" | "square" | "diamond" | "triangle";

export interface WorkloadMeta {
  id: string;
  label: string;
  short: string;
  group: string;
  note: string;
}

export interface GroupMeta {
  id: string;
  label: string;
}

export interface TimingCell {
  ms: number;
  p25: number;
  p75: number;
  build: number;
  render: number;
  bytes: number;
}

export interface RuntimeDistDataset {
  workloads: WorkloadMeta[];
  groups: GroupMeta[];
  results: Record<string, Record<string, TimingCell>>;
}

export interface LanePoint {
  wid: string;
  group: string;
  fmt: FormatKind;
  resKey: string;
  ms: number;
  p25: number;
  p75: number;
  build: number;
  render: number;
  bytes: number;
  logX: number;
}

export interface DodgedPoint extends LanePoint {
  idx: number;
  cx: number;
  cy: number;
  cyOffset: number;
}

export interface CalloutSpec {
  wid: string;
  fmt: FormatKind;
  text: string;
}

export interface RawCallout {
  wid?: string;
  group?: string;
  ax: number;
  ay: number;
  text: string;
  valText: string;
}

export interface PlacedCallout extends RawCallout {
  w: number;
  lx: number;
  ly: number;
}

export interface LaneSpec {
  id: string;
  name: string;
  sub: string;
  color: string;
  points: LanePoint[];
  callouts: CalloutSpec[];
}

export interface RenderedLane extends LaneSpec {
  dodged: DodgedPoint[];
  yRow0: number;
  yRow1: number;
  baseY: number;
  pointLookup: Map<string, DodgedPoint>;
}

export const PALETTE = {
  p09: "var(--rd-p09, #ebb04d)",
  p09Gpu: "var(--rd-p09-gpu, #28b7b4)",
  p09Cpu: "var(--rd-p09-cpu, #e26b4b)",
  p08: "var(--rd-p08, #9e8a78)",
  mpl: "var(--rd-mpl, #60a5fa)",
  uplt: "var(--rd-uplt, #a78bfa)",
} as const;

export const FMT_SHAPES: Record<FormatKind, { label: string; shape: MarkerShape }> = {
  svg: { label: "SVG", shape: "circle" },
  pdf: { label: "PDF", shape: "square" },
  gpu_png: { label: "GPU PNG", shape: "diamond" },
  cpu_png: { label: "CPU PNG", shape: "triangle" },
  png: { label: "Agg PNG", shape: "triangle" },
};

export function fmtMs(v: number): string {
  if (v < 1) return `${v.toFixed(2)} ms`;
  if (v < 10) return `${v.toFixed(1)} ms`;
  if (v < 1000) return `${Math.round(v)} ms`;
  return `${(v / 1000).toFixed(2)} s`;
}

export function fmtShortMs(v: number): string {
  if (v < 1) return `${v.toFixed(2)}ms`;
  if (v < 10) return `${v.toFixed(1)}ms`;
  if (v < 1000) return `${Math.round(v)}ms`;
  return `${(v / 1000).toFixed(1)}s`;
}

export function quantile(sorted: number[], q: number): number {
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return sorted[base + 1] !== undefined
    ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
    : sorted[base];
}

export function silvermanBw(logVals: number[]): number {
  const n = logVals.length;
  if (n < 2) return 0.07;
  const sorted = [...logVals].sort((a, b) => a - b);
  const mean = sorted.reduce((s, v) => s + v, 0) / n;
  const variance = sorted.reduce((s, v) => s + (v - mean) * (v - mean), 0) / (n - 1);
  const sd = Math.sqrt(variance);
  const iqr = quantile(sorted, 0.75) - quantile(sorted, 0.25);
  const sigma = iqr > 0 ? Math.min(sd, iqr / 1.349) : sd;
  // Tighter Silverman rule (0.7x) clamped to [0.055, 0.095] decades
  const h = 0.7 * 0.9 * sigma * Math.pow(n, -0.2);
  return Math.max(0.055, Math.min(0.095, h || 0.07));
}

export function kdeGrid(
  logVals: number[],
  xMin: number,
  xMax: number,
  steps: number,
): { grid: [number, number][]; maxD: number; bw: number } {
  const bw = silvermanBw(logVals);
  const lo = Math.min(...logVals);
  const hi = Math.max(...logVals);
  // Keep support tightly bounded to observed [min, max] with 0.02-decade shoulder
  const shoulder = 0.02;
  const start = Math.max(xMin, lo - shoulder);
  const end = Math.min(xMax, hi + shoulder);
  const out: [number, number][] = [];
  let maxD = 0;
  const invNorm = 1 / (logVals.length * bw * Math.sqrt(2 * Math.PI));

  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const x = start + t * (end - start);
    let sum = 0;
    for (let j = 0; j < logVals.length; j++) {
      const v = logVals[j];
      // Boundary reflection at [lo, hi] preserves mass without bleeding past support
      const z0 = (x - v) / bw;
      const zL = (x - (2 * lo - v)) / bw;
      const zR = (x - (2 * hi - v)) / bw;
      sum += Math.exp(-0.5 * z0 * z0) + Math.exp(-0.5 * zL * zL) + Math.exp(-0.5 * zR * zR);
    }
    let taper = 1;
    if (x < lo) {
      const u = Math.max(0, (x - start) / Math.max(1e-6, lo - start));
      taper = 0.5 - 0.5 * Math.cos(Math.PI * u);
    } else if (x > hi) {
      const u = Math.max(0, (end - x) / Math.max(1e-6, end - hi));
      taper = 0.5 - 0.5 * Math.cos(Math.PI * u);
    }
    const d = sum * invNorm * taper;
    if (d > maxD) maxD = d;
    out.push([x, d]);
  }
  return { grid: out, maxD: maxD || 1, bw };
}

function relaxRow(row: PlacedCallout[], xLeft: number, xRight: number): void {
  const gap = 8;
  for (let pass = 0; pass < 35; pass++) {
    for (let i = 1; i < row.length; i++) {
      const prev = row[i - 1];
      const curr = row[i];
      const minDist = (prev.w + curr.w) / 2 + gap;
      const dx = curr.lx - prev.lx;
      if (dx < minDist) {
        const push = (minDist - dx) / 2;
        prev.lx -= push;
        curr.lx += push;
      }
    }
    for (const p of row) {
      const half = p.w / 2;
      if (p.lx - half < xLeft + 2) p.lx = xLeft + 2 + half;
      if (p.lx + half > xRight - 2) p.lx = xRight - 2 - half;
    }
    for (let i = row.length - 2; i >= 0; i--) {
      const curr = row[i];
      const next = row[i + 1];
      const minDist = (curr.w + next.w) / 2 + gap;
      if (next.lx - curr.lx < minDist) curr.lx = next.lx - minDist;
    }
    if (row.length && row[0].lx - row[0].w / 2 < xLeft + 2) {
      row[0].lx = xLeft + 2 + row[0].w / 2;
      for (let i = 1; i < row.length; i++) {
        const prev = row[i - 1];
        const curr = row[i];
        const minDist = (prev.w + curr.w) / 2 + gap;
        if (curr.lx - prev.lx < minDist) curr.lx = prev.lx + minDist;
      }
    }
  }
}

export function resolveCalloutPositions(
  items: RawCallout[],
  xLeft: number,
  xRight: number,
  yRow0: number,
  yRow1: number,
): PlacedCallout[] {
  const sorted: PlacedCallout[] = items
    .map((it) => {
      const estW = Math.max(46, (it.text.length + it.valText.length + 1) * 5.8 + 12);
      return { ...it, w: estW, lx: it.ax, ly: yRow0 };
    })
    .sort((a, b) => a.ax - b.ax);

  const row0: PlacedCallout[] = [];
  const row1: PlacedCallout[] = [];
  sorted.forEach((it, i) => {
    if (i % 2 === 0) {
      it.ly = yRow0;
      row0.push(it);
    } else {
      it.ly = yRow1;
      row1.push(it);
    }
  });
  relaxRow(row0, xLeft, xRight);
  relaxRow(row1, xLeft, xRight);
  return [...row0, ...row1];
}

export function dodgePoints(
  points: LanePoint[],
  xScale: (lv: number) => number,
  r: number,
): DodgedPoint[] {
  const sorted: DodgedPoint[] = points
    .map((p, idx) => ({ ...p, idx, cx: xScale(p.logX), cy: 0, cyOffset: 0 }))
    .sort((a, b) => a.cx - b.cx);
  const placed: DodgedPoint[] = [];
  const minD = r * 2.15;
  for (const pt of sorted) {
    let bestY = 0;
    for (let row = 0; row < 12; row++) {
      const cand = row * (r * 1.95);
      let collides = false;
      for (let j = placed.length - 1; j >= 0; j--) {
        const o = placed[j];
        if (pt.cx - o.cx > minD) break;
        const dx = pt.cx - o.cx;
        const dy = cand - o.cyOffset;
        if (dx * dx + dy * dy < minD * minD) {
          collides = true;
          break;
        }
      }
      if (!collides) {
        bestY = cand;
        break;
      }
    }
    pt.cyOffset = bestY;
    placed.push(pt);
  }
  return placed;
}

export function markerPath(shape: MarkerShape, cx: number, cy: number, r: number): string {
  if (shape === "square") {
    const s = r * 1.65;
    return `<rect x="${(cx - s / 2).toFixed(1)}" y="${(cy - s / 2).toFixed(1)}" width="${s.toFixed(1)}" height="${s.toFixed(1)}" rx="1" />`;
  }
  if (shape === "diamond") {
    const d = r * 1.25;
    return `<polygon points="${cx.toFixed(1)},${(cy - d).toFixed(1)} ${(cx + d).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + d).toFixed(1)} ${(cx - d).toFixed(1)},${cy.toFixed(1)}" />`;
  }
  if (shape === "triangle") {
    const h = r * 1.3;
    const w = r * 1.25;
    return `<polygon points="${cx.toFixed(1)},${(cy - h).toFixed(1)} ${(cx + w).toFixed(1)},${(cy + h * 0.75).toFixed(1)} ${(cx - w).toFixed(1)},${(cy + h * 0.75).toFixed(1)}" />`;
  }
  return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" />`;
}
