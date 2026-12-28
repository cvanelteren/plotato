export interface SpotlightRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SpotlightNote {
  x: number;
  y: number;
  text: string;
}

export interface AnatomyBeat {
  id: string;
  title: string;
  description: string;
  viewBox: string;
  dimOpacity: number;
  cutouts: SpotlightRect[];
  notes: SpotlightNote[];
  ariaLabel: string;
}

export interface CodeToken {
  kind?: "kw" | "fn" | "str" | "cm";
  text: string;
}

export type CodeLine = CodeToken[];

export interface AnatomyCodeStep {
  id: string;
  captionHtml: string;
  lines: CodeLine[];
}

export interface MplComparisonRow {
  matplotlib: string[];
  plotato: string;
}

export const ANATOMY_BEATS: AnatomyBeat[] = [
  {
    id: "beat-figure",
    title: "The figure",
    description:
      "The whole sheet holding everything together: its size, the breathing room between panels, and the shared suptitle across the top stating the conclusion.",
    viewBox: "0 0 763.20 313.20",
    dimOpacity: 0.25,
    cutouts: [
      { x: 1.5, y: 1.5, width: 760.2, height: 310.2 },
      { x: 196, y: 2, width: 402, height: 19 },
    ],
    notes: [{ x: 608, y: 14, text: "Suptitle" }],
    ariaLabel:
      "Diagram spotlighting the outer figure canvas and shared suptitle across the top.",
  },
  {
    id: "beat-axes",
    title: "Two axes",
    description:
      "Inside one figure sit two coordinate frames, a and b. Each axes maps its own numbers onto space — month against depth on the left, month against temperature on the right.",
    viewBox: "18 10 742 282",
    dimOpacity: 0.78,
    cutouts: [
      { x: 39.8, y: 21, width: 305.3, height: 256.2 },
      { x: 448.6, y: 21, width: 305.3, height: 256.2 },
    ],
    notes: [
      { x: 42, y: 17, text: "axs[0]" },
      { x: 451, y: 17, text: "axs[1]" },
    ],
    ariaLabel:
      "Diagram spotlighting the two side-by-side axes frames labeled axs[0] and axs[1].",
  },
  {
    id: "beat-marks",
    title: "Data marks",
    description:
      "Inside each frame, measurements become ink: filled contours, white isolines, and a dashed mixed-layer line on the left; three depth curves with shaded uncertainty ribbons on the right.",
    viewBox: "34 34 726 250",
    dimOpacity: 0.8,
    cutouts: [
      { x: 42, y: 42, width: 301, height: 233 },
      { x: 451, y: 95, width: 300, height: 179 },
    ],
    notes: [],
    ariaLabel:
      "Diagram spotlighting the filled contours, isolines, dashed reference line, curves, and uncertainty ribbons.",
  },
  {
    id: "beat-scales",
    title: "Scales and labels",
    description:
      "Spines, tick marks, and unit-bearing axis labels turn position back into exact numbers. Panel a places 0 m at the top so shallow water sits above deep water.",
    viewBox: "0 120 404 193",
    dimOpacity: 0.8,
    cutouts: [
      { x: 2, y: 34, width: 38, height: 250 },
      { x: 55, y: 277, width: 302, height: 34 },
    ],
    notes: [],
    ariaLabel:
      "Diagram spotlighting the inverted depth y-axis and month x-axis ticks and labels on panel a.",
  },
  {
    id: "beat-guides",
    title: "Colorbar, legend, and callout",
    description:
      "A colorbar beside panel a decodes color back into temperature, a frameless legend inside panel b names the three depths, and an annotation points straight at the August peak.",
    viewBox: "336 16 424 276",
    dimOpacity: 0.8,
    cutouts: [
      { x: 352, y: 34, width: 59, height: 250 },
      { x: 451, y: 42, width: 108, height: 50 },
      { x: 624, y: 51, width: 126, height: 52 },
    ],
    notes: [
      { x: 352, y: 28, text: "Colorbar" },
      { x: 454, y: 106, text: "Legend" },
      { x: 658, y: 116, text: "Annotation" },
    ],
    ariaLabel:
      "Diagram spotlighting the temperature colorbar, frameless legend, and summer peak annotation.",
  },
];

export const CODE_BLOCK_1: CodeLine[] = [
  [
    { kind: "kw", text: "import" },
    { text: " plotato " },
    { kind: "kw", text: "as" },
    { text: " plt" },
  ],
  [],
  [
    { text: "fig, axs = plt." },
    { kind: "fn", text: "subplots" },
    { text: "(1, 2, figsize=(10.6, 4.35), sharey=False, wspace=11.5)" },
  ],
  [],
  [
    { text: "cf = axs[0]." },
    { kind: "fn", text: "contourf" },
    { text: "(M, Z, T, levels=12, cmap=" },
    { kind: "str", text: '"plasma"' },
    { text: ", vmin=8, vmax=23)" },
  ],
  [
    { text: "axs[0]." },
    { kind: "fn", text: "contour" },
    { text: "(M, Z, T, levels=[10, 13, 16, 19], colors=" },
    { kind: "str", text: '"#faf4ec"' },
    { text: ", lw=0.6)" },
  ],
  [
    { text: "axs[0]." },
    { kind: "fn", text: "axhline" },
    { text: "(35, color=" },
    { kind: "str", text: '"#faf4ec"' },
    { text: ", linestyle=" },
    { kind: "str", text: '"--"' },
    { text: ", lw=1.05)" },
  ],
  [],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "fill_between" },
    { text: "(m, t_surf - sd, t_surf + sd, color=" },
    { kind: "str", text: '"#ebb04d"' },
    { text: ", alpha=0.18)" },
  ],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "plot" },
    { text: "(m, t_surf, color=" },
    { kind: "str", text: '"#ebb04d"' },
    { text: ", lw=2.2, label=" },
    { kind: "str", text: '"Surface (5 m)"' },
    { text: ")" },
  ],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "plot" },
    { text: "(m, t_mid,  color=" },
    { kind: "str", text: '"#28b7b4"' },
    { text: ", lw=2.0, label=" },
    { kind: "str", text: '"Thermocline (40 m)"' },
    { text: ")" },
  ],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "plot" },
    { text: "(m, t_deep, color=" },
    { kind: "str", text: '"#c9b8a6"' },
    { text: ", lw=1.6, ls=" },
    { kind: "str", text: '"--"' },
    { text: ", label=" },
    { kind: "str", text: '"Deep (100 m)"' },
    { text: ")" },
  ],
];

export const CODE_BLOCK_2: CodeLine[] = [
  [
    { text: "axs[0]." },
    { kind: "fn", text: "colorbar" },
    { text: "(cf, loc=" },
    { kind: "str", text: '"r"' },
    { text: ", label=" },
    { kind: "str", text: '"Temperature ($T$, °C)"' },
    { text: ")" },
  ],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "legend" },
    { text: "(loc=" },
    { kind: "str", text: '"ul"' },
    { text: ", frameon=False)" },
  ],
  [],
  [
    { text: "axs[0]." },
    { kind: "fn", text: "format" },
    { text: "(" },
  ],
  [
    { text: "    title=" },
    { kind: "str", text: '"Depth-season profile"' },
    { text: "," },
  ],
  [
    { text: "    xlabel=" },
    { kind: "str", text: '"Month of year ($m$)"' },
    { text: ", ylabel=" },
    { kind: "str", text: '"Ocean depth ($z$, m)"' },
    { text: "," },
  ],
  [{ text: "    xlim=(1, 12), ylim=(120, 0), xticks=[2, 4, 6, 8, 10, 12]," }],
  [{ text: ")" }],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "format" },
    { text: "(" },
  ],
  [
    { text: "    title=" },
    { kind: "str", text: '"Seasonal cycle by depth"' },
    { text: "," },
  ],
  [
    { text: "    xlabel=" },
    { kind: "str", text: '"Month of year ($m$)"' },
    { text: ", ylabel=" },
    { kind: "str", text: '"Temperature ($T$, °C)"' },
    { text: "," },
  ],
  [{ text: "    xlim=(1, 12), ylim=(7, 25), grid=True," }],
  [{ text: ")" }],
];

export const CODE_BLOCK_3: CodeLine[] = [
  [
    { text: "axs[1]." },
    { kind: "fn", text: "scatter" },
    { text: "([8.0], [21.1], color=" },
    { kind: "str", text: '"#ebb04d"' },
    { text: ", s=36, zorder=6)" },
  ],
  [
    { text: "axs[1]." },
    { kind: "fn", text: "annotate" },
    { text: "(" },
  ],
  [
    { text: "    " },
    { kind: "str", text: '"Summer peak (21.1 °C)"' },
    { text: ", xy=(8.0, 21.1), xytext=(8.55, 22.95)," },
  ],
  [
    { text: "    arrowprops={" },
    { kind: "str", text: '"arrowstyle"' },
    { text: ": " },
    { kind: "str", text: '"->"' },
    { text: ", " },
    { kind: "str", text: '"color"' },
    { text: ": " },
    { kind: "str", text: '"#b8a695"' },
    { text: ", " },
    { kind: "str", text: '"lw"' },
    { text: ": 1.0}," },
  ],
  [{ text: ")" }],
  [
    { text: "fig." },
    { kind: "fn", text: "format" },
    { text: "(" },
  ],
  [
    { text: "    suptitle=" },
    {
      kind: "str",
      text: '"Warming peaks near the surface in late summer and weakens with depth"',
    },
    { text: "," },
  ],
  [
    { text: "    abc=" },
    { kind: "str", text: '"a"' },
    { text: ", abcloc=" },
    { kind: "str", text: '"l"' },
    { text: "," },
  ],
  [{ text: ")" }],
  [
    { text: "fig." },
    { kind: "fn", text: "save" },
    { text: "(" },
    { kind: "str", text: '"thermocline.svg"' },
    { text: ")" },
  ],
];

export const GUIDE_CODE_STEPS: AnatomyCodeStep[] = [
  {
    id: "step-data",
    captionHtml:
      "Open one figure with two axes, then draw the contours in <code>axs[0]</code> and the depth curves with ribbons in <code>axs[1]</code>.",
    lines: CODE_BLOCK_1,
  },
  {
    id: "step-guides",
    captionHtml:
      "Attach the colorbar and legend to their own axes, then set titles, limits, units, and the inverted depth scale.",
    lines: CODE_BLOCK_2,
  },
  {
    id: "step-finish",
    captionHtml:
      "Pin the peak callout, add the shared headline and automatic panel letters, and save.",
    lines: CODE_BLOCK_3,
  },
];

export const MPL_SECTIONS = [
  {
    id: "mpl-figure-axes",
    title: "Figure, axes, and data",
    bodyHtml:
      "<code>plt.subplots()</code> works as expected; <code>wspace</code> is measured in em units so inter-panel colorbars clear neighboring labels cleanly. Plotting verbs carry over unchanged.",
    lines: CODE_BLOCK_1,
  },
  {
    id: "mpl-guides-formatting",
    title: "Guides and formatting",
    bodyHtml:
      'Attach colorbars directly on the axes with <code>ax.colorbar(cf, loc="r")</code>, place legends with compass codes like <code>loc="ul"</code>, and combine labels, limits, ticks, and grid inside <code>ax.format()</code>.',
    lines: CODE_BLOCK_2,
  },
  {
    id: "mpl-annotations-export",
    title: "Annotations, panel letters, and export",
    bodyHtml:
      '<code>fig.format(suptitle=..., abc="a", abcloc="l")</code> adds the headline and journal letters automatically; <code>fig.save()</code> exports matching SVG, PDF, Typst, PNG, or TIFF files.',
    lines: CODE_BLOCK_3,
  },
];

export const MPL_SIDE_BY_SIDE: MplComparisonRow[] = [
  {
    matplotlib: ["set_title", "set_xlabel", "set_xlim", "grid"],
    plotato: "ax.format(title=..., xlabel=..., xlim=..., grid=True)",
  },
  {
    matplotlib: ["fig.colorbar(m, ax=ax)"],
    plotato: 'ax.colorbar(m, loc="r", label=...)',
  },
  {
    matplotlib: ['ax.legend(loc="upper left")'],
    plotato: 'ax.legend(loc="ul")',
  },
  {
    matplotlib: ["fig.suptitle(...)", "ax.text(...)"],
    plotato: 'fig.format(suptitle=..., abc="a", abcloc="l")',
  },
];
