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

export const TOP_NAV: NavItem[] = [
  { label: "Get started", href: "/getting-started" },
  { label: "Cookbook", href: "/cookbook" },
  { label: "Migration", href: "/migration" },
  { label: "Plot catalog", href: "/plot-types" },
  { label: "Integrations", href: "/how-about" },
  { label: "API", href: "/api" },
  { label: "Benchmarks", href: "/benchmarks" },
  { label: "Architecture", href: "/architecture" },
];

export const SIDEBAR_SECTIONS: SidebarSection[] = [
  {
    title: "Start",
    tone: "start",
    items: [
      { label: "Overview", href: "/" },
      { label: "Getting started", href: "/getting-started" },
    ],
  },
  {
    title: "Guide",
    tone: "guide",
    items: [
      { label: "Cookbook", href: "/cookbook" },
      { label: "Dynamical systems", href: "/dynamical-systems" },
      { label: "Maps & geospatial", href: "/maps" },
      { label: "UltraPlot & Matplotlib migration", href: "/migration" },
      { label: "Plot catalog (41)", href: "/plot-types" },
      { label: "Integrations (Seaborn, Cartopy, Astropy)", href: "/how-about" },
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
      { label: "Unified API (Py - Rs - Jl - C)", href: "/api" },
      { label: "Architecture & 13 crates", href: "/architecture" },
    ],
  },
];

export const PAGE_ORDER: NavItem[] = [
  { label: "Getting started", href: "/getting-started" },
  { label: "Cookbook", href: "/cookbook" },
  { label: "Dynamical systems", href: "/dynamical-systems" },
  { label: "Maps & geospatial", href: "/maps" },
  { label: "UltraPlot & Matplotlib migration", href: "/migration" },
  { label: "Plot catalog", href: "/plot-types" },
  { label: "Integrations", href: "/how-about" },
  { label: "API reference", href: "/api" },
  { label: "Multi-backend benchmarks", href: "/benchmarks" },
  { label: "Architecture & 13 crates", href: "/architecture" },
];

export function getSectionTone(currentPath: string): SectionTone {
  if (
    currentPath.startsWith("/cookbook") ||
    currentPath.startsWith("/dynamical-systems") ||
    currentPath.startsWith("/maps") ||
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
