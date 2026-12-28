export type SectionTone = "start" | "guide" | "advanced" | "ref";

export interface NavItem {
  label: string;
  href: string;
}

export interface SidebarSection {
  title: string;
  tone: SectionTone;
  items: NavItem[];
}

export const GUIDE_NAV: NavItem[] = [
  { label: "Cookbook", href: "/cookbook" },
  { label: "Grammar, composition & QA", href: "/grammar" },
  { label: "Interactive & reactive", href: "/interactivity" },
  { label: "Maps & geospatial", href: "/maps" },
  { label: "Projections", href: "/projections" },
  { label: "Chemistry", href: "/chemistry" },
  { label: "Biosciences", href: "/biosciences" },
  { label: "Dynamical systems", href: "/dynamical-systems" },
  { label: "Plot catalog", href: "/plot-types" },
  { label: "Integrations", href: "/how-about" },
];

export const GUIDE_DROPDOWN_ITEMS: NavItem[] = [
  { label: "Why Plotato", href: "/why-plotato" },
  { label: "Anatomy of a figure", href: "/anatomy" },
  ...GUIDE_NAV,
];

export const TOP_NAV: NavItem[] = [
  { label: "Get started", href: "/getting-started" },
  { label: "Showcase", href: "/showcase" },
  { label: "Migration", href: "/migration" },
  { label: "API", href: "/api" },
  { label: "Benchmarks", href: "/benchmarks" },
  { label: "Architecture", href: "/architecture" },
];

export function isGuidePath(currentPath: string): boolean {
  const clean =
    currentPath.length > 1 && currentPath.endsWith("/")
      ? currentPath.slice(0, -1)
      : currentPath;
  return GUIDE_NAV.some(
    (item) => clean === item.href || clean.startsWith(`${item.href}/`),
  );
}

export function isGuideDropdownPath(currentPath: string): boolean {
  const clean =
    currentPath.length > 1 && currentPath.endsWith("/")
      ? currentPath.slice(0, -1)
      : currentPath;
  return GUIDE_DROPDOWN_ITEMS.some(
    (item) => clean === item.href || clean.startsWith(`${item.href}/`),
  );
}

export const SIDEBAR_SECTIONS: SidebarSection[] = [
  {
    title: "Start",
    tone: "start",
    items: [
      { label: "Overview", href: "/" },
      { label: "Why Plotato", href: "/why-plotato" },
      { label: "Anatomy of a figure", href: "/anatomy" },
      { label: "Getting started", href: "/getting-started" },
      { label: "Showcase", href: "/showcase" },
    ],
  },
  {
    title: "Guide",
    tone: "guide",
    items: [
      { label: "Cookbook", href: "/cookbook" },
      { label: "Grammar, composition & QA", href: "/grammar" },
      { label: "Interactive & reactive", href: "/interactivity" },
      { label: "Dynamical systems", href: "/dynamical-systems" },
      { label: "Maps & geospatial", href: "/maps" },
      { label: "Projections", href: "/projections" },
      { label: "Chemistry", href: "/chemistry" },
      { label: "Biosciences", href: "/biosciences" },
      { label: "UltraPlot & Matplotlib migration", href: "/migration" },
      { label: "Plot catalog (89)", href: "/plot-types" },
      { label: "Integrations (Quarto, Sphinx, MCP, Seaborn)", href: "/how-about" },
    ],
  },
  {
    title: "Performance",
    tone: "advanced",
    items: [
      { label: "Multi-backend benchmarks", href: "/benchmarks" },
    ],
  },
  {
    title: "Reference",
    tone: "ref",
    items: [
      { label: "Unified API (Py - Rs - Jl - R - C)", href: "/api" },
      { label: "Architecture & 15 crates", href: "/architecture" },
    ],
  },
];

export const PAGE_ORDER: NavItem[] = [
  { label: "Why Plotato", href: "/why-plotato" },
  { label: "Anatomy of a figure", href: "/anatomy" },
  { label: "Getting started", href: "/getting-started" },
  { label: "Cookbook", href: "/cookbook" },
  { label: "Grammar, composition & QA", href: "/grammar" },
  { label: "Interactive & reactive", href: "/interactivity" },
  { label: "Dynamical systems", href: "/dynamical-systems" },
  { label: "Maps & geospatial", href: "/maps" },
  { label: "Projections", href: "/projections" },
  { label: "Chemistry", href: "/chemistry" },
  { label: "Biosciences", href: "/biosciences" },
  { label: "UltraPlot & Matplotlib migration", href: "/migration" },
  { label: "Plot catalog", href: "/plot-types" },
  { label: "Integrations", href: "/how-about" },
  { label: "API reference", href: "/api" },
  { label: "Multi-backend benchmarks", href: "/benchmarks" },
  { label: "Architecture & 15 crates", href: "/architecture" },
];

export function getSectionTone(currentPath: string): SectionTone {
  if (
    currentPath.startsWith("/showcase") ||
    currentPath.startsWith("/anatomy") ||
    currentPath.startsWith("/why-plotato")
  ) {
    return "start";
  }
  if (
    currentPath.startsWith("/cookbook") ||
    currentPath.startsWith("/grammar") ||
    currentPath.startsWith("/interactivity") ||
    currentPath.startsWith("/dynamical-systems") ||
    currentPath.startsWith("/maps") ||
    currentPath.startsWith("/projections") ||
    currentPath.startsWith("/chemistry") ||
    currentPath.startsWith("/biosciences") ||
    currentPath.startsWith("/migration") ||
    currentPath.startsWith("/plot-types") ||
    currentPath.startsWith("/how-about")
  ) {
    return "guide";
  }
  if (currentPath.startsWith("/benchmarks")) return "advanced";
  if (currentPath.startsWith("/architecture") || currentPath.startsWith("/api")) return "ref";
  return "start";
}

export function getPrevNext(currentPath: string): { prev?: NavItem; next?: NavItem } {
  const idx = PAGE_ORDER.findIndex((item) => item.href === currentPath);
  if (idx === -1) return {};
  return {
    prev: idx > 0 ? PAGE_ORDER[idx - 1] : undefined,
    next: idx < PAGE_ORDER.length - 1 ? PAGE_ORDER[idx + 1] : undefined,
  };
}
