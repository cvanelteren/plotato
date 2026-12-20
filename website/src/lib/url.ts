export function withBase(path: string): string {
  const base = (import.meta.env.BASE_URL || "/").replace(/\/+$/, "");
  if (!path || path === "/") {
    return base ? `${base}/` : "/";
  }
  if (/^https?:\/\//.test(path) || path.startsWith("#")) {
    return path;
  }
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${base}${normalized}`;
}

export function stripBase(pathname: string): string {
  const base = (import.meta.env.BASE_URL || "/").replace(/\/+$/, "");
  let clean = pathname;
  if (base && clean.startsWith(base)) {
    clean = clean.slice(base.length) || "/";
  }
  if (clean.length > 1 && clean.endsWith("/")) {
    clean = clean.slice(0, -1);
  }
  return clean || "/";
}

export function isActivePath(currentPath: string, href: string): boolean {
  const cleanCurrent = stripBase(currentPath);
  const cleanHref = href.length > 1 && href.endsWith("/") ? href.slice(0, -1) : href;
  if (cleanHref === "/") return cleanCurrent === "/";
  return cleanCurrent === cleanHref || cleanCurrent.startsWith(`${cleanHref}/`);
}
