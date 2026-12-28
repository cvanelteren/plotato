import {
  FMT_SHAPES,
  PALETTE,
  fmtMs,
  markerPath,
  type FormatKind,
  type FormatView,
  type RenderedLane,
  type RuntimeDistDataset,
} from "./runtimeDistMath";
import {
  buildBaseChartSvg,
  buildOverlaySvg,
  type ChartGeom,
  type FilterState,
} from "./runtimeDistSvg";

function renderLegendHtml(activeView: FormatView): string {
  const shapes: FormatKind[] =
    activeView === "all"
      ? ["svg", "pdf", "gpu_png", "cpu_png"]
      : activeView === "png"
        ? ["gpu_png", "cpu_png"]
        : [activeView];
  return shapes
    .map((s) => {
      const meta = FMT_SHAPES[s];
      const svg = `<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><g fill="var(--rd-ink-2)">${markerPath(meta.shape, 5, 5, 3.2)}</g></svg>`;
      const lbl = s === "cpu_png" && activeView === "all" ? "CPU / Agg PNG" : meta.label;
      return `<span class="plt-rd-legend-item">${svg}<span>${lbl}</span></span>`;
    })
    .join("");
}

function renderReadoutHtml(
  data: RuntimeDistDataset,
  lanes: RenderedLane[],
  activeView: FormatView,
  flt: FilterState,
  isPinned: boolean,
): string {
  if (!flt) {
    return (
      `<span class="plt-rd-readout-title">12-workload summary</span>` +
      `<span class="plt-rd-readout-items">` +
      `<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.p09}"></span>Plotato v0.9.0: 0.18 to 21.7 ms (145x SVG, 66x PDF, 63x GPU, 27x CPU vs Matplotlib)</span>` +
      `<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.p08}"></span>2.36x SVG / 2.01x CPU vs v0.8.0</span>` +
      `</span>`
    );
  }

  const wlById = Object.fromEntries(data.workloads.map((w) => [w.id, w]));
  const grpById = Object.fromEntries(data.groups.map((g) => [g.id, g]));
  const pinTag = isPinned ? " (pinned, click to clear)" : "";

  if (flt.kind === "workload") {
    const meta = wlById[flt.id];
    const R = data.results;
    const chips: string[] = [];
    if (activeView === "all") {
      const pSvg = R.plotato_main_svg[flt.id].ms;
      const pGpu = R.plotato_main_gpu_png[flt.id].ms;
      const pCpu = R.plotato_main_cpu_png[flt.id].ms;
      const mSvg = R.matplotlib_svg[flt.id].ms;
      const uSvg = R.ultraplot_svg[flt.id].ms;
      chips.push(
        `<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.p09}"></span>Plotato SVG ${fmtMs(pSvg)} (${Math.round(mSvg / pSvg)}x vs MPL)</span>`,
      );
      chips.push(`<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.p09Gpu}"></span>GPU ${fmtMs(pGpu)}</span>`);
      chips.push(`<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.p09Cpu}"></span>CPU ${fmtMs(pCpu)}</span>`);
      chips.push(`<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.mpl}"></span>Matplotlib ${fmtMs(mSvg)}</span>`);
      chips.push(`<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${PALETTE.uplt}"></span>UltraPlot ${fmtMs(uSvg)}</span>`);
    } else {
      const baseMs = lanes[0]?.points.find((p) => p.wid === flt.id)?.ms || 1;
      for (const lane of lanes) {
        const pt = lane.points.find((p) => p.wid === flt.id);
        if (!pt) continue;
        const ratioStr = lane === lanes[0] ? "" : ` (${(pt.ms / baseMs).toFixed(1)}x)`;
        chips.push(
          `<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${lane.color}"></span>${lane.name}: ${fmtMs(pt.ms)}${ratioStr}</span>`,
        );
      }
    }
    return `<span class="plt-rd-readout-title">${meta.label}${pinTag}</span><span class="plt-rd-readout-items">${chips.join("")}</span>`;
  }

  const grp = grpById[flt.id];
  const chips: string[] = [];
  for (const lane of lanes) {
    const vals = lane.points
      .filter((p) => p.group === flt.id)
      .map((p) => p.ms)
      .sort((a, b) => a - b);
    if (!vals.length) continue;
    const range = vals.length === 1 ? fmtMs(vals[0]) : `${fmtMs(vals[0])} to ${fmtMs(vals[vals.length - 1])}`;
    chips.push(
      `<span class="plt-rd-chip"><span class="plt-rd-swatch" style="background:${lane.color}"></span>${lane.name}: ${range}</span>`,
    );
  }
  return `<span class="plt-rd-readout-title">${grp.label}${pinTag}</span><span class="plt-rd-readout-items">${chips.join("")}</span>`;
}

export function mountRuntimeDistChart(root: HTMLElement, data: RuntimeDistDataset): void {
  const chartHost = root.querySelector<HTMLElement>("[data-rd-host]");
  const groupList = root.querySelector<HTMLElement>("[data-rd-groups]");
  const fmtLegend = root.querySelector<HTMLElement>("[data-rd-legend]");
  const readout = root.querySelector<HTMLElement>("[data-rd-readout]");
  const tooltip = root.querySelector<HTMLElement>("[data-rd-tooltip]");
  const viewButtons = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-rd-view]"));

  if (!chartHost || !groupList || !fmtLegend || !readout || !tooltip) return;

  const wlById = Object.fromEntries(data.workloads.map((w) => [w.id, w]));

  let activeView: FormatView = "all";
  let pinnedFilter: FilterState = null;
  let hoverFilter: FilterState = null;
  let currentLanes: RenderedLane[] = [];
  let currentGeom: ChartGeom = { xLeft: 160, xRight: 898, dotR: 3.3 };

  const currentFilter = (): FilterState => hoverFilter || pinnedFilter;

  const matchesFilter = (wid: string, flt: FilterState): boolean => {
    if (!flt) return true;
    if (flt.kind === "workload") return wid === flt.id;
    return wlById[wid]?.group === flt.id;
  };

  function positionTooltip(ev: MouseEvent): void {
    const pad = 12;
    const tipW = tooltip!.offsetWidth || 240;
    const tipH = tooltip!.offsetHeight || 72;
    const left = Math.max(8, Math.min(window.innerWidth - tipW - 8, ev.clientX + pad));
    const top = Math.max(8, ev.clientY - tipH - 8);
    tooltip!.style.left = `${left}px`;
    tooltip!.style.top = `${top}px`;
  }

  function applyHighlight(): void {
    const flt = currentFilter();
    const svg = chartHost!.querySelector<SVGSVGElement>("svg[data-rd-svg]");
    if (!svg) return;

    svg.querySelectorAll<SVGGElement>(".plt-rd-dot").forEach((el) => {
      const wid = el.dataset.wid || "";
      const on = matchesFilter(wid, flt);
      el.classList.toggle("is-dimmed", Boolean(flt && !on));
      el.setAttribute("stroke", flt && on ? "var(--rd-ink)" : "var(--rd-bg)");
      el.setAttribute("stroke-width", flt && on ? "1.6" : "1");
    });

    svg.querySelectorAll<SVGGElement>(".plt-rd-ridge").forEach((el) => {
      el.classList.toggle("is-soft", Boolean(flt));
    });

    svg.querySelectorAll<SVGGElement>(".plt-rd-default-callouts").forEach((el) => {
      el.style.opacity = flt ? "0" : "1";
      el.style.pointerEvents = pinnedFilter ? "none" : "auto";
    });

    const dynLayer = svg.querySelector<SVGGElement>("[data-rd-dynamic]");
    const guideLayer = svg.querySelector<SVGGElement>("[data-rd-guides]");
    if (dynLayer && guideLayer) {
      if (!flt) {
        dynLayer.innerHTML = "";
        guideLayer.innerHTML = "";
      } else {
        const { guidesHtml, calloutsHtml } = buildOverlaySvg(
          currentLanes,
          currentGeom,
          activeView,
          flt,
          data,
          matchesFilter,
        );
        guideLayer.innerHTML = guidesHtml;
        dynLayer.innerHTML = calloutsHtml;
      }
    }

    groupList!.querySelectorAll<HTMLButtonElement>("[data-rd-gid]").forEach((btn) => {
      const gid = btn.dataset.rdGid || "";
      const isHover = hoverFilter?.kind === "group" && hoverFilter.id === gid;
      const isPin = pinnedFilter?.kind === "group" && pinnedFilter.id === gid;
      const isWlInGroup = flt?.kind === "workload" && wlById[flt.id]?.group === gid;
      btn.classList.toggle("is-active", Boolean(isHover || isWlInGroup));
      btn.classList.toggle("is-pinned", Boolean(isPin));
      btn.setAttribute("aria-pressed", isPin ? "true" : "false");
    });

    readout!.innerHTML = renderReadoutHtml(data, currentLanes, activeView, flt, Boolean(pinnedFilter));
  }

  function wireChartEvents(): void {
    const svg = chartHost!.querySelector<SVGSVGElement>("svg[data-rd-svg]");
    if (!svg) return;

    svg.addEventListener("click", (ev) => {
      const target = ev.target as Element | null;
      if (!target?.closest(".plt-rd-dot") && !target?.closest(".plt-rd-callout")) {
        if (pinnedFilter) {
          pinnedFilter = null;
          applyHighlight();
        }
      }
    });

    svg.querySelectorAll<SVGGElement>(".plt-rd-dot").forEach((el) => {
      el.addEventListener("mouseenter", (ev) => {
        const wid = el.dataset.wid || "";
        const meta = wlById[wid];
        const fmtKey = el.dataset.fmt as FormatKind;
        const fmt = FMT_SHAPES[fmtKey]?.label || fmtKey;
        const ms = parseFloat(el.dataset.ms || "0");
        const b = el.dataset.build;
        const r = el.dataset.render;
        const split =
          b && r
            ? `<div class="plt-rd-tt-mono">build ${fmtMs(parseFloat(b))} + render ${fmtMs(parseFloat(r))}</div>`
            : "";
        tooltip!.innerHTML =
          `<div class="plt-rd-tt-head">${el.dataset.lane} (${fmt})</div>` +
          `<div>${meta.label}</div>` +
          `<div class="plt-rd-tt-mono">median ${fmtMs(ms)}</div>${split}`;
        tooltip!.classList.add("is-visible");
        positionTooltip(ev);
        hoverFilter = { kind: "workload", id: wid };
        applyHighlight();
      });
      el.addEventListener("mousemove", positionTooltip);
      el.addEventListener("mouseleave", () => {
        tooltip!.classList.remove("is-visible");
        hoverFilter = null;
        applyHighlight();
      });
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const wid = el.dataset.wid || "";
        pinnedFilter =
          pinnedFilter?.kind === "workload" && pinnedFilter.id === wid
            ? null
            : { kind: "workload", id: wid };
        applyHighlight();
      });
    });

    svg.querySelectorAll<SVGGElement>(".plt-rd-default-callouts .plt-rd-callout").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        const wid = el.dataset.wid || "";
        if (!wid) return;
        hoverFilter = { kind: "workload", id: wid };
        applyHighlight();
      });
      el.addEventListener("mouseleave", () => {
        hoverFilter = null;
        applyHighlight();
      });
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const wid = el.dataset.wid || "";
        if (!wid) return;
        pinnedFilter =
          pinnedFilter?.kind === "workload" && pinnedFilter.id === wid
            ? null
            : { kind: "workload", id: wid };
        applyHighlight();
      });
    });
  }

  function renderBaseChart(): void {
    const built = buildBaseChartSvg(data, activeView);
    currentLanes = built.lanes;
    currentGeom = built.geom;
    chartHost!.innerHTML = built.svgHtml;
    wireChartEvents();
    fmtLegend!.innerHTML = renderLegendHtml(activeView);
    applyHighlight();
  }

  for (const g of data.groups) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "plt-rd-group-btn";
    btn.textContent = g.label;
    btn.dataset.rdGid = g.id;
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("mouseenter", () => {
      hoverFilter = { kind: "group", id: g.id };
      applyHighlight();
    });
    btn.addEventListener("mouseleave", () => {
      hoverFilter = null;
      applyHighlight();
    });
    btn.addEventListener("click", () => {
      pinnedFilter =
        pinnedFilter?.kind === "group" && pinnedFilter.id === g.id ? null : { kind: "group", id: g.id };
      applyHighlight();
    });
    groupList.appendChild(btn);
  }

  viewButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const view = (btn.dataset.rdView || "all") as FormatView;
      activeView = view;
      viewButtons.forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      });
      renderBaseChart();
    });
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && pinnedFilter) {
      pinnedFilter = null;
      applyHighlight();
    }
  });

  renderBaseChart();
}
