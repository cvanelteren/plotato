import {
  PALETTE,
  type FormatKind,
  type FormatView,
  type LanePoint,
  type LaneSpec,
  type RuntimeDistDataset,
} from "./runtimeDistMath";

export function buildLanes(data: RuntimeDistDataset, view: FormatView): LaneSpec[] {
  const results = data.results;
  const wlById = Object.fromEntries(data.workloads.map((w) => [w.id, w]));
  const wids = data.workloads.map((w) => w.id);

  function collect(pairs: [string, FormatKind][]): LanePoint[] {
    const pts: LanePoint[] = [];
    for (const [resKey, fmt] of pairs) {
      const groupResults = results[resKey];
      if (!groupResults) continue;
      for (const wid of wids) {
        const c = groupResults[wid];
        if (!c) continue;
        pts.push({
          wid,
          group: wlById[wid].group,
          fmt,
          resKey,
          ms: c.ms,
          p25: c.p25,
          p75: c.p75,
          build: c.build,
          render: c.render,
          bytes: c.bytes,
          logX: Math.log10(c.ms),
        });
      }
    }
    return pts;
  }

  if (view === "all") {
    return [
      {
        id: "plotato_main",
        name: "Plotato v0.9.0",
        sub: "SVG, PDF, GPU, CPU",
        color: PALETTE.p09,
        points: collect([
          ["plotato_main_svg", "svg"],
          ["plotato_main_pdf", "pdf"],
          ["plotato_main_gpu_png", "gpu_png"],
          ["plotato_main_cpu_png", "cpu_png"],
        ]),
        callouts: [
          { wid: "polar", fmt: "svg", text: "polar SVG" },
          { wid: "line_simple", fmt: "svg", text: "line SVG" },
          { wid: "geo_robinson", fmt: "svg", text: "geo SVG" },
          { wid: "pub_2x2", fmt: "pdf", text: "2x2 PDF" },
          { wid: "scatter_50k", fmt: "cpu_png", text: "50k CPU" },
          { wid: "datashade_1m", fmt: "svg", text: "1M shade" },
        ],
      },
      {
        id: "plotato_v080",
        name: "Plotato v0.8.0",
        sub: "Prior release",
        color: PALETTE.p08,
        points: collect([
          ["plotato_v080_svg", "svg"],
          ["plotato_v080_pdf", "pdf"],
          ["plotato_v080_gpu_png", "gpu_png"],
          ["plotato_v080_cpu_png", "cpu_png"],
        ]),
        callouts: [
          { wid: "polar", fmt: "svg", text: "polar SVG" },
          { wid: "geo_robinson", fmt: "svg", text: "geo SVG" },
          { wid: "pub_2x2", fmt: "pdf", text: "2x2 PDF" },
          { wid: "geo_orthographic", fmt: "cpu_png", text: "geo CPU" },
          { wid: "contourf_100x100", fmt: "cpu_png", text: "contourf CPU" },
          { wid: "scatter_50k", fmt: "cpu_png", text: "50k CPU" },
        ],
      },
      {
        id: "matplotlib",
        name: "Matplotlib 3.11",
        sub: "SVG, PDF, Agg PNG",
        color: PALETTE.mpl,
        points: collect([
          ["matplotlib_svg", "svg"],
          ["matplotlib_pdf", "pdf"],
          ["matplotlib_png", "png"],
        ]),
        callouts: [
          { wid: "dense_line_100k", fmt: "svg", text: "100k line" },
          { wid: "polar", fmt: "svg", text: "polar" },
          { wid: "pub_2x2", fmt: "png", text: "2x2" },
          { wid: "geo_robinson", fmt: "svg", text: "geo Rob." },
          { wid: "scatter_50k", fmt: "svg", text: "50k SVG" },
          { wid: "scatter_50k", fmt: "pdf", text: "50k PDF" },
        ],
      },
      {
        id: "ultraplot",
        name: "UltraPlot 2.7",
        sub: "SVG, PDF, Agg PNG",
        color: PALETTE.uplt,
        points: collect([
          ["ultraplot_svg", "svg"],
          ["ultraplot_pdf", "pdf"],
          ["ultraplot_png", "png"],
        ]),
        callouts: [
          { wid: "line_simple", fmt: "svg", text: "line" },
          { wid: "geo_orthographic", fmt: "png", text: "geo Ortho" },
          { wid: "polar", fmt: "png", text: "polar" },
          { wid: "grid_3x3", fmt: "png", text: "3x3" },
          { wid: "scatter_50k", fmt: "png", text: "50k PNG" },
          { wid: "scatter_50k", fmt: "pdf", text: "50k PDF" },
        ],
      },
    ];
  }

  if (view === "svg") {
    return [
      {
        id: "plotato_main_svg",
        name: "Plotato v0.9.0 SVG",
        sub: "145x vs Matplotlib",
        color: PALETTE.p09,
        points: collect([["plotato_main_svg", "svg"]]),
        callouts: [
          { wid: "polar", fmt: "svg", text: "polar" },
          { wid: "line_simple", fmt: "svg", text: "line" },
          { wid: "geo_robinson", fmt: "svg", text: "geo" },
          { wid: "surface3d_60x60", fmt: "svg", text: "3D" },
          { wid: "contourf_100x100", fmt: "svg", text: "contourf" },
          { wid: "datashade_1m", fmt: "svg", text: "1M shade" },
        ],
      },
      {
        id: "plotato_v080_svg",
        name: "Plotato v0.8.0 SVG",
        sub: "Prior release",
        color: PALETTE.p08,
        points: collect([["plotato_v080_svg", "svg"]]),
        callouts: [
          { wid: "polar", fmt: "svg", text: "polar" },
          { wid: "pub_2x2", fmt: "svg", text: "2x2" },
          { wid: "geo_orthographic", fmt: "svg", text: "geo" },
          { wid: "surface3d_60x60", fmt: "svg", text: "3D" },
          { wid: "contourf_100x100", fmt: "svg", text: "contourf" },
          { wid: "scatter_50k", fmt: "svg", text: "50k scatter" },
        ],
      },
      {
        id: "matplotlib_svg",
        name: "Matplotlib SVG",
        sub: "v3.11.2",
        color: PALETTE.mpl,
        points: collect([["matplotlib_svg", "svg"]]),
        callouts: [
          { wid: "dense_line_100k", fmt: "svg", text: "100k line" },
          { wid: "polar", fmt: "svg", text: "polar" },
          { wid: "pub_2x2", fmt: "svg", text: "2x2" },
          { wid: "grid_3x3", fmt: "svg", text: "3x3" },
          { wid: "geo_robinson", fmt: "svg", text: "geo Rob." },
          { wid: "scatter_50k", fmt: "svg", text: "50k scatter" },
        ],
      },
      {
        id: "ultraplot_svg",
        name: "UltraPlot SVG",
        sub: "v2.7.1",
        color: PALETTE.uplt,
        points: collect([["ultraplot_svg", "svg"]]),
        callouts: [
          { wid: "line_simple", fmt: "svg", text: "line" },
          { wid: "geo_orthographic", fmt: "svg", text: "geo Ortho" },
          { wid: "polar", fmt: "svg", text: "polar" },
          { wid: "pub_2x2", fmt: "svg", text: "2x2" },
          { wid: "grid_3x3", fmt: "svg", text: "3x3" },
          { wid: "scatter_50k", fmt: "svg", text: "50k scatter" },
        ],
      },
    ];
  }

  if (view === "pdf") {
    return [
      {
        id: "plotato_main_pdf",
        name: "Plotato v0.9.0 PDF",
        sub: "66.4x vs Matplotlib",
        color: PALETTE.p09,
        points: collect([["plotato_main_pdf", "pdf"]]),
        callouts: [
          { wid: "polar", fmt: "pdf", text: "polar" },
          { wid: "grid_3x3", fmt: "pdf", text: "3x3" },
          { wid: "geo_robinson", fmt: "pdf", text: "geo" },
          { wid: "surface3d_60x60", fmt: "pdf", text: "3D" },
          { wid: "contourf_100x100", fmt: "pdf", text: "contourf" },
          { wid: "scatter_50k", fmt: "pdf", text: "50k scatter" },
        ],
      },
      {
        id: "plotato_v080_pdf",
        name: "Plotato v0.8.0 PDF",
        sub: "Prior release",
        color: PALETTE.p08,
        points: collect([["plotato_v080_pdf", "pdf"]]),
        callouts: [
          { wid: "polar", fmt: "pdf", text: "polar" },
          { wid: "geo_robinson", fmt: "pdf", text: "geo" },
          { wid: "surface3d_60x60", fmt: "pdf", text: "3D" },
          { wid: "contourf_100x100", fmt: "pdf", text: "contourf" },
          { wid: "scatter_50k", fmt: "pdf", text: "50k scatter" },
        ],
      },
      {
        id: "matplotlib_pdf",
        name: "Matplotlib PDF",
        sub: "v3.11.2",
        color: PALETTE.mpl,
        points: collect([["matplotlib_pdf", "pdf"]]),
        callouts: [
          { wid: "dense_line_100k", fmt: "pdf", text: "100k line" },
          { wid: "polar", fmt: "pdf", text: "polar" },
          { wid: "geo_orthographic", fmt: "pdf", text: "geo Ortho" },
          { wid: "grid_3x3", fmt: "pdf", text: "3x3" },
          { wid: "geo_robinson", fmt: "pdf", text: "geo Rob." },
          { wid: "scatter_50k", fmt: "pdf", text: "50k scatter" },
        ],
      },
      {
        id: "ultraplot_pdf",
        name: "UltraPlot PDF",
        sub: "v2.7.1",
        color: PALETTE.uplt,
        points: collect([["ultraplot_pdf", "pdf"]]),
        callouts: [
          { wid: "line_simple", fmt: "pdf", text: "line" },
          { wid: "geo_robinson", fmt: "pdf", text: "geo" },
          { wid: "polar", fmt: "pdf", text: "polar" },
          { wid: "pub_2x2", fmt: "pdf", text: "2x2" },
          { wid: "grid_3x3", fmt: "pdf", text: "3x3" },
          { wid: "scatter_50k", fmt: "pdf", text: "50k scatter" },
        ],
      },
    ];
  }

  return [
    {
      id: "plotato_main_gpu_png",
      name: "Plotato v0.9.0 GPU",
      sub: "62.6x vs Matplotlib",
      color: PALETTE.p09Gpu,
      points: collect([["plotato_main_gpu_png", "gpu_png"]]),
      callouts: [
        { wid: "polar", fmt: "gpu_png", text: "polar" },
        { wid: "geo_orthographic", fmt: "gpu_png", text: "geo" },
        { wid: "contourf_100x100", fmt: "gpu_png", text: "contourf" },
        { wid: "scatter_50k", fmt: "gpu_png", text: "50k" },
        { wid: "grid_3x3", fmt: "gpu_png", text: "3x3" },
        { wid: "datashade_1m", fmt: "gpu_png", text: "1M shade" },
      ],
    },
    {
      id: "plotato_main_cpu_png",
      name: "Plotato v0.9.0 CPU",
      sub: "26.8x vs Matplotlib",
      color: PALETTE.p09Cpu,
      points: collect([["plotato_main_cpu_png", "cpu_png"]]),
      callouts: [
        { wid: "geo_orthographic", fmt: "cpu_png", text: "geo" },
        { wid: "polar", fmt: "cpu_png", text: "polar" },
        { wid: "surface3d_60x60", fmt: "cpu_png", text: "3D" },
        { wid: "scatter_50k", fmt: "cpu_png", text: "50k" },
        { wid: "contourf_100x100", fmt: "cpu_png", text: "contourf" },
        { wid: "dense_line_100k", fmt: "cpu_png", text: "100k line" },
      ],
    },
    {
      id: "plotato_v080_cpu_png",
      name: "Plotato v0.8.0 CPU",
      sub: "Prior release CPU",
      color: PALETTE.p08,
      points: collect([["plotato_v080_cpu_png", "cpu_png"]]),
      callouts: [
        { wid: "line_simple", fmt: "cpu_png", text: "line" },
        { wid: "surface3d_60x60", fmt: "cpu_png", text: "3D" },
        { wid: "geo_orthographic", fmt: "cpu_png", text: "geo" },
        { wid: "contourf_100x100", fmt: "cpu_png", text: "contourf" },
        { wid: "scatter_50k", fmt: "cpu_png", text: "50k scatter" },
      ],
    },
    {
      id: "matplotlib_png",
      name: "Matplotlib Agg",
      sub: "v3.11.2 (150 DPI)",
      color: PALETTE.mpl,
      points: collect([["matplotlib_png", "png"]]),
      callouts: [
        { wid: "line_simple", fmt: "png", text: "line" },
        { wid: "contourf_100x100", fmt: "png", text: "contourf" },
        { wid: "taylor", fmt: "png", text: "taylor" },
        { wid: "geo_orthographic", fmt: "png", text: "geo Ortho" },
        { wid: "grid_3x3", fmt: "png", text: "3x3" },
        { wid: "geo_robinson", fmt: "png", text: "geo Rob." },
      ],
    },
    {
      id: "ultraplot_png",
      name: "UltraPlot Agg",
      sub: "v2.7.1 (150 DPI)",
      color: PALETTE.uplt,
      points: collect([["ultraplot_png", "png"]]),
      callouts: [
        { wid: "geo_orthographic", fmt: "png", text: "geo Ortho" },
        { wid: "contourf_100x100", fmt: "png", text: "contourf" },
        { wid: "datashade_1m", fmt: "png", text: "1M hist2d" },
        { wid: "pub_2x2", fmt: "png", text: "2x2" },
        { wid: "grid_3x3", fmt: "png", text: "3x3" },
        { wid: "scatter_50k", fmt: "png", text: "50k scatter" },
      ],
    },
  ];
}
