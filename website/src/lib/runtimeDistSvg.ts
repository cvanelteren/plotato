import { buildLanes } from "./runtimeDistLanes";
import {
  FMT_SHAPES,
  PALETTE,
  dodgePoints,
  fmtMs,
  fmtShortMs,
  kdeGrid,
  markerPath,
  quantile,
  resolveCalloutPositions,
  type DodgedPoint,
  type FormatKind,
  type FormatView,
  type PlacedCallout,
  type RawCallout,
  type RenderedLane,
  type RuntimeDistDataset,
} from "./runtimeDistMath";

export type FilterState =
  | null
  | { kind: "workload"; id: string }
  | { kind: "group"; id: string };

export interface ChartGeom {
  xLeft: number;
  xRight: number;
  dotR: number;
}

interface CurveTrack {
  pts: DodgedPoint[];
  dash: string;
  stroke: string;
  opacity: number;
  width: number;
}

const TICKS = [
  { v: 0.2, lbl: "0.2" },
  { v: 0.5, lbl: "0.5" },
  { v: 1, lbl: "1 ms" },
  { v: 3, lbl: "3" },
  { v: 10, lbl: "10" },
  { v: 30, lbl: "30" },
  { v: 100, lbl: "100" },
  { v: 300, lbl: "300" },
  { v: 1000, lbl: "1 s" },
  { v: 3000, lbl: "3 s" },
] as const;

export function renderCalloutSvg(pc: PlacedCallout, color: string, dotR: number): string {
  const bendY = pc.ly + 9;
  const elbow = Math.abs(pc.lx - pc.ax) > 3;
  const pathStr = elbow
    ? `M ${pc.ax.toFixed(1)} ${(pc.ay - dotR - 1).toFixed(1)} L ${pc.ax.toFixed(1)} ${bendY.toFixed(1)} L ${pc.lx.toFixed(1)} ${(pc.ly + 4).toFixed(1)}`
    : `M ${pc.ax.toFixed(1)} ${(pc.ay - dotR - 1).toFixed(1)} L ${pc.lx.toFixed(1)} ${(pc.ly + 4).toFixed(1)}`;
  const attrs = pc.wid ? `data-wid="${pc.wid}" data-group="${pc.group ?? ""}"` : "";
  return (
    `<g class="plt-rd-callout" ${attrs}>` +
    `<path d="${pathStr}" fill="none" stroke="${color}" stroke-opacity="0.6" stroke-width="1" />` +
    `<circle cx="${pc.ax.toFixed(1)}" cy="${(pc.ay - dotR - 1).toFixed(1)}" r="1.5" fill="${color}" />` +
    `<text x="${pc.lx.toFixed(1)}" y="${pc.ly.toFixed(1)}" text-anchor="middle">` +
    `<tspan class="plt-rd-callout-text">${pc.text} </tspan>` +
    `<tspan class="plt-rd-callout-val">${pc.valText}</tspan>` +
    `</text></g>`
  );
}

export function buildBaseChartSvg(
  data: RuntimeDistDataset,
  activeView: FormatView,
): { svgHtml: string; lanes: RenderedLane[]; geom: ChartGeom } {
  const specs = buildLanes(data, activeView);
  const wlById = Object.fromEntries(data.workloads.map((w) => [w.id, w]));

  const W = 920;
  const xLeft = 160;
  const xRight = 898;
  const plotW = xRight - xLeft;
  const topPad = 22;
  const laneH = specs.length >= 5 ? 112 : 124;
  const bottomPad = 46;
  const H = topPad + specs.length * laneH + bottomPad;

  const logMin = Math.log10(0.12);
  const logMax = Math.log10(5500);
  const xScale = (lv: number) => xLeft + ((lv - logMin) / (logMax - logMin)) * plotW;
  const dotR = activeView === "all" ? 3.3 : 4.1;
  const geom: ChartGeom = { xLeft, xRight, dotR };

  const parts: string[] = [];
  parts.push(
    `<svg class="plt-rd-svg" data-rd-svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Annotated runtime distributions by plotting package">`,
  );

  const x1ms = xScale(0);
  parts.push(
    `<rect x="${xLeft}" y="${topPad - 4}" width="${(x1ms - xLeft).toFixed(1)}" height="${(specs.length * laneH + 4).toFixed(1)}" fill="${PALETTE.p09}" fill-opacity="0.06" />`,
  );

  for (const t of TICKS) {
    const x = xScale(Math.log10(t.v));
    const isOne = t.v === 1;
    parts.push(
      `<line x1="${x.toFixed(1)}" y1="${topPad - 4}" x2="${x.toFixed(1)}" y2="${(topPad + specs.length * laneH).toFixed(1)}" ` +
        `stroke="${isOne ? PALETTE.p09 : "var(--rd-border)"}" stroke-opacity="${isOne ? "0.62" : "0.75"}" ` +
        `stroke-width="${isOne ? "1.2" : "1"}" ${isOne ? 'stroke-dasharray="4 3"' : ""} />`,
    );
  }
  parts.push(
    `<text class="plt-rd-subms-label" x="${(x1ms - 6).toFixed(1)}" y="${topPad - 8}" text-anchor="end">Sub-millisecond</text>`,
  );
  parts.push(`<g data-rd-guides pointer-events="none"></g>`);

  const lanes: RenderedLane[] = specs.map((lane, idx) => {
    const yTop = topPad + idx * laneH;
    const baseY = yTop + laneH - 18;
    const ridgeMaxH = 38;
    const yRow0 = yTop + 13;
    const yRow1 = yTop + 27;

    const sortedMs = lane.points.map((p) => p.ms).sort((a, b) => a - b);
    const med = quantile(sortedMs, 0.5);
    const p25 = quantile(sortedMs, 0.25);
    const p75 = quantile(sortedMs, 0.75);

    if (idx > 0) {
      parts.push(
        `<line x1="0" y1="${yTop}" x2="${xRight}" y2="${yTop}" stroke="var(--rd-border)" stroke-opacity="0.65" stroke-width="1" />`,
      );
    }

    parts.push(`<text class="plt-rd-pkg-name" x="2" y="${(baseY - 17).toFixed(1)}">${lane.name}</text>`);
    parts.push(`<text class="plt-rd-pkg-sub" x="2" y="${(baseY - 3).toFixed(1)}">med ${fmtMs(med)}</text>`);
    parts.push(`<text class="plt-rd-pkg-sub" x="2" y="${(baseY + 10).toFixed(1)}">${lane.sub}</text>`);

    const { grid, maxD } = kdeGrid(
      lane.points.map((p) => p.logX),
      logMin,
      logMax,
      128,
    );
    let areaD = `M ${xScale(grid[0][0]).toFixed(1)} ${baseY.toFixed(1)}`;
    let strokeD = "";
    grid.forEach(([lx, d], gi) => {
      const px = xScale(lx);
      const py = baseY - (d / maxD) * ridgeMaxH;
      areaD += ` L ${px.toFixed(1)} ${py.toFixed(1)}`;
      strokeD += `${gi === 0 ? "M " : " L "}${px.toFixed(1)} ${py.toFixed(1)}`;
    });
    areaD += ` L ${xScale(grid[grid.length - 1][0]).toFixed(1)} ${baseY.toFixed(1)} Z`;

    parts.push(`<g class="plt-rd-ridge" data-lane-idx="${idx}">`);
    parts.push(`<path d="${areaD}" fill="${lane.color}" fill-opacity="0.18" />`);
    parts.push(`<path d="${strokeD}" fill="none" stroke="${lane.color}" stroke-width="1.75" stroke-opacity="0.92" />`);
    parts.push(`</g>`);

    parts.push(
      `<line x1="${xLeft}" y1="${baseY.toFixed(1)}" x2="${xRight}" y2="${baseY.toFixed(1)}" stroke="var(--rd-border-strong)" stroke-width="1" />`,
    );
    const x25 = xScale(Math.log10(p25));
    const x75 = xScale(Math.log10(p75));
    const xMed = xScale(Math.log10(med));
    parts.push(
      `<rect x="${x25.toFixed(1)}" y="${(baseY + 3).toFixed(1)}" width="${Math.max(3, x75 - x25).toFixed(1)}" height="5" rx="2.5" fill="${lane.color}" fill-opacity="0.48" />`,
    );
    parts.push(
      `<line x1="${xMed.toFixed(1)}" y1="${(baseY - 4).toFixed(1)}" x2="${xMed.toFixed(1)}" y2="${(baseY + 10).toFixed(1)}" stroke="${lane.color}" stroke-width="2.2" />`,
    );

    const dodged = dodgePoints(lane.points, xScale, dotR);
    const pointLookup = new Map<string, DodgedPoint>();
    for (const pt of dodged) {
      const py = baseY - 3 - pt.cyOffset;
      pt.cy = py;
      pointLookup.set(`${pt.wid}__${pt.fmt}`, pt);
      const shape = FMT_SHAPES[pt.fmt]?.shape || "circle";
      parts.push(
        `<g class="plt-rd-dot" data-lane="${lane.name}" data-wid="${pt.wid}" data-group="${pt.group}" data-fmt="${pt.fmt}" data-ms="${pt.ms}" data-build="${pt.build}" data-render="${pt.render}" ` +
          `fill="${lane.color}" stroke="var(--rd-bg)" stroke-width="1">` +
          markerPath(shape, pt.cx, py, dotR) +
          `</g>`,
      );
    }

    const rawCallouts: RawCallout[] = [];
    for (const c of lane.callouts) {
      const pt = pointLookup.get(`${c.wid}__${c.fmt}`);
      if (!pt) continue;
      rawCallouts.push({
        wid: c.wid,
        group: wlById[c.wid].group,
        ax: pt.cx,
        ay: pt.cy,
        text: c.text,
        valText: fmtShortMs(pt.ms),
      });
    }
    const placed = resolveCalloutPositions(rawCallouts, xLeft, xRight, yRow0, yRow1);
    parts.push(`<g class="plt-rd-default-callouts" data-lane-idx="${idx}">`);
    for (const pc of placed) {
      parts.push(renderCalloutSvg(pc, lane.color, dotR));
    }
    parts.push(`</g>`);

    return { ...lane, dodged, yRow0, yRow1, baseY, pointLookup };
  });

  parts.push(`<g data-rd-dynamic pointer-events="none"></g>`);

  const axisY = topPad + specs.length * laneH;
  parts.push(
    `<line x1="${xLeft}" y1="${axisY}" x2="${xRight}" y2="${axisY}" stroke="var(--rd-ink-2)" stroke-opacity="0.35" stroke-width="1" />`,
  );
  for (const t of TICKS) {
    const x = xScale(Math.log10(t.v));
    parts.push(
      `<line x1="${x.toFixed(1)}" y1="${axisY}" x2="${x.toFixed(1)}" y2="${axisY + 5}" stroke="var(--rd-ink-2)" stroke-opacity="0.4" stroke-width="1" />`,
    );
    parts.push(`<text class="plt-rd-axis-tick" x="${x.toFixed(1)}" y="${axisY + 18}" text-anchor="middle">${t.lbl}</text>`);
  }
  parts.push(
    `<text class="plt-rd-axis-title" x="${((xLeft + xRight) / 2).toFixed(1)}" y="${axisY + 37}" text-anchor="middle">` +
      `End-to-end runtime (<tspan font-style="italic">t</tspan>, ms, log scale)` +
      `</text>`,
  );
  parts.push(`</svg>`);

  return { svgHtml: parts.join(""), lanes, geom };
}

function buildComparisonCurves(
  lanes: RenderedLane[],
  activeView: FormatView,
  flt: NonNullable<FilterState>,
  data: RuntimeDistDataset,
): CurveTrack[] {
  const matchedWids =
    flt.kind === "workload"
      ? [flt.id]
      : data.workloads.filter((w) => w.group === flt.id).map((w) => w.id);

  const curves: CurveTrack[] = [];
  if (activeView === "all" && flt.kind === "workload") {
    const fmtTracks: { fmts: FormatKind[]; dash: string; stroke: string; opacity: number; width: number }[] = [
      { fmts: ["svg"], dash: "", stroke: PALETTE.p09, opacity: 0.9, width: 1.85 },
      { fmts: ["pdf"], dash: "5 3", stroke: PALETTE.mpl, opacity: 0.72, width: 1.45 },
      { fmts: ["cpu_png", "png"], dash: "2 2.5", stroke: PALETTE.p09Cpu, opacity: 0.72, width: 1.45 },
    ];
    for (const tr of fmtTracks) {
      const pts: DodgedPoint[] = [];
      for (const lane of lanes) {
        const pt = lane.dodged.find((p) => p.wid === flt.id && tr.fmts.includes(p.fmt));
        if (pt) pts.push(pt);
      }
      if (pts.length >= 2) curves.push({ pts, ...tr });
    }
    return curves;
  }

  const trackColors = [PALETTE.p09, PALETTE.p09Gpu, PALETTE.uplt];
  matchedWids.forEach((wid, wi) => {
    const pts: DodgedPoint[] = [];
    for (const lane of lanes) {
      const pt =
        activeView === "all"
          ? lane.dodged.find((p) => p.wid === wid && p.fmt === "svg")
          : lane.dodged.find((p) => p.wid === wid);
      if (pt) pts.push(pt);
    }
    if (pts.length >= 2) {
      curves.push({
        pts,
        dash: wi === 0 ? "" : wi === 1 ? "6 3" : "2.5 2.5",
        stroke: trackColors[wi % trackColors.length],
        opacity: 0.88,
        width: 1.8,
      });
    }
  });
  return curves;
}

export function buildOverlaySvg(
  lanes: RenderedLane[],
  geom: ChartGeom,
  activeView: FormatView,
  flt: NonNullable<FilterState>,
  data: RuntimeDistDataset,
  matchesFilter: (wid: string, f: FilterState) => boolean,
): { guidesHtml: string; calloutsHtml: string } {
  const wlById = Object.fromEntries(data.workloads.map((w) => [w.id, w]));
  const guideParts: string[] = [];
  const dynParts: string[] = [];

  for (const cv of buildComparisonCurves(lanes, activeView, flt, data)) {
    let d = `M ${cv.pts[0].cx.toFixed(1)} ${cv.pts[0].cy.toFixed(1)}`;
    for (let i = 1; i < cv.pts.length; i++) {
      const a = cv.pts[i - 1];
      const b = cv.pts[i];
      const midY = (a.cy + b.cy) / 2;
      d += ` C ${a.cx.toFixed(1)} ${midY.toFixed(1)}, ${b.cx.toFixed(1)} ${midY.toFixed(1)}, ${b.cx.toFixed(1)} ${b.cy.toFixed(1)}`;
    }
    guideParts.push(
      `<path d="${d}" fill="none" stroke="var(--rd-bg)" stroke-width="${(cv.width + 2.2).toFixed(1)}" stroke-opacity="0.82" stroke-linecap="round" />`,
    );
    guideParts.push(
      `<path d="${d}" fill="none" stroke="${cv.stroke}" stroke-width="${cv.width.toFixed(1)}" stroke-opacity="${cv.opacity}" ${cv.dash ? `stroke-dasharray="${cv.dash}"` : ""} stroke-linecap="round" />`,
    );
  }

  for (const lane of lanes) {
    const matching = lane.dodged.filter((p) => matchesFilter(p.wid, flt));
    let chosen = matching;
    if (matching.length > 6) {
      const byWid = new Map<string, DodgedPoint[]>();
      for (const p of matching) {
        const bucket = byWid.get(p.wid) || [];
        bucket.push(p);
        byWid.set(p.wid, bucket);
      }
      chosen = [];
      for (const arr of byWid.values()) {
        arr.sort((a, b) => a.ms - b.ms);
        chosen.push(arr[0]);
        if (arr.length > 1) chosen.push(arr[arr.length - 1]);
      }
    }
    const raw: RawCallout[] = chosen.map((p) => ({
      ax: p.cx,
      ay: p.cy,
      text:
        flt.kind === "workload"
          ? activeView === "all"
            ? FMT_SHAPES[p.fmt].label
            : wlById[p.wid].short
          : activeView === "all"
            ? `${wlById[p.wid].short} ${FMT_SHAPES[p.fmt].label.split(" ")[0]}`
            : wlById[p.wid].short,
      valText: fmtShortMs(p.ms),
    }));
    const placed = resolveCalloutPositions(raw, geom.xLeft, geom.xRight, lane.yRow0, lane.yRow1);
    for (const pc of placed) {
      dynParts.push(renderCalloutSvg(pc, lane.color, geom.dotR));
    }
  }

  return { guidesHtml: guideParts.join(""), calloutsHtml: dynParts.join("") };
}
