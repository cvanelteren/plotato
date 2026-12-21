#!/usr/bin/env node
/**
 * Generate dist/sitemap.xml from all built HTML pages in website/dist/.
 * Pure Node ESM, zero external dependencies.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const websiteDir = path.resolve(scriptDir, "..");
const distDir = path.join(websiteDir, "dist");

const siteRaw = (process.env.ASTRO_SITE || "https://plotato.dev").trim();
const baseRaw = (process.env.ASTRO_BASE || "/").trim();

const siteUrl = new URL(siteRaw);
const basePrefix = baseRaw.replace(/\/+$/, "");
const lastmod = new Date().toISOString().slice(0, 10);

const HIGH_PRIORITY_ROUTES = new Set([
  "/getting-started",
  "/migration",
  "/benchmarks",
  "/maps",
  "/projections",
  "/chemistry",
  "/biosciences",
  "/dynamical-systems",
  "/cookbook",
  "/plot-types",
  "/how-about",
  "/api",
  "/architecture",
]);

function xmlEscape(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function collectHtmlFiles(dir, acc = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      collectHtmlFiles(fullPath, acc);
    } else if (entry.isFile() && entry.name.endsWith(".html")) {
      acc.push(fullPath);
    }
  }
  return acc;
}

function toRoute(htmlPath) {
  const rel = path.relative(distDir, htmlPath).split(path.sep).join("/");
  if (rel === "404.html" || rel.endsWith("/404.html")) {
    return null;
  }
  if (rel === "index.html") {
    return "/";
  }
  if (rel.endsWith("/index.html")) {
    return `/${rel.slice(0, -"/index.html".length)}`;
  }
  return `/${rel.slice(0, -".html".length)}`;
}

function getPriority(route) {
  if (route === "/") return "1.0";
  if (HIGH_PRIORITY_ROUTES.has(route)) return "0.9";
  if (route.startsWith("/api/")) return "0.6";
  return "0.5";
}

function routeToUrl(route) {
  const fullPath =
    route === "/"
      ? basePrefix
        ? `${basePrefix}/`
        : "/"
      : `${basePrefix}${route}`;
  return new URL(fullPath, siteUrl).href;
}

if (!fs.existsSync(distDir)) {
  console.error(`Error: dist directory not found at ${distDir}`);
  process.exit(1);
}

const routes = collectHtmlFiles(distDir)
  .map(toRoute)
  .filter((r) => r !== null);

routes.sort((a, b) => {
  const pa = Number(getPriority(a));
  const pb = Number(getPriority(b));
  if (pa !== pb) return pb - pa;
  return a.localeCompare(b);
});

const lines = [
  '<?xml version="1.0" encoding="UTF-8"?>',
  '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
];

for (const route of routes) {
  const loc = xmlEscape(routeToUrl(route));
  const priority = getPriority(route);
  lines.push("  <url>");
  lines.push(`    <loc>${loc}</loc>`);
  lines.push(`    <lastmod>${lastmod}</lastmod>`);
  lines.push(`    <priority>${priority}</priority>`);
  lines.push("  </url>");
}

lines.push("</urlset>", "");

const outPath = path.join(distDir, "sitemap.xml");
fs.writeFileSync(outPath, lines.join("\n"), "utf8");
console.log(`Generated ${outPath} with ${routes.length} URLs (site=${siteUrl.origin}${basePrefix || "/"}).`);
