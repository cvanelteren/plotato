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
  { label: "Plot catalog", href: "/plot-types" },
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
      { label: "Plot catalog (32)", href: "/plot-types" },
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
      { label: "Architecture & 13 crates", href: "/architecture" },
    ],
  },
];

export const PAGE_ORDER: NavItem[] = [
  { label: "Getting started", href: "/getting-started" },
  { label: "Plot catalog", href: "/plot-types" },
  { label: "Multi-backend benchmarks", href: "/benchmarks" },
  { label: "Architecture & 13 crates", href: "/architecture" },
];

export function getSectionTone(currentPath: string): SectionTone {
  if (currentPath.startsWith("/plot-types")) return "guide";
  if (currentPath.startsWith("/benchmarks")) return "advanced";
  if (currentPath.startsWith("/architecture")) return "ref";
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
