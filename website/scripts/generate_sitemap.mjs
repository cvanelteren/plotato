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

const DEFAULT_SITE = "https://plotato.readthedocs.io/en/latest/";
const siteRaw = (process.env.ASTRO_SITE || DEFAULT_SITE).trim();
const siteUrl = new URL(siteRaw);
const baseRaw = (process.env.ASTRO_BASE || siteUrl.pathname || "/").trim();

const basePrefix = baseRaw.replace(/\/+$/, "");
const lastmod = new Date().toISOString().slice(0, 10);

const HIGH_PRIORITY_ROUTES = new Set([
  "/why-plotato",
  "/anatomy",
  "/getting-started",
  "/showcase",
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
  if (route.startsWith("/showcase/")) return "0.8";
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

const sitemapUrl = routeToUrl("/sitemap.xml");
const robotsTxt = `User-agent: *\nAllow: /\n\nSitemap: ${sitemapUrl}\n`;
const robotsPath = path.join(distDir, "robots.txt");
fs.writeFileSync(robotsPath, robotsTxt, "utf8");

const llmsSrcPath = path.join(websiteDir, "public", "llms.txt");
const llmsDstPath = path.join(distDir, "llms.txt");
if (fs.existsSync(llmsSrcPath)) {
  const defaultPrefix = DEFAULT_SITE.replace(/\/+$/, "");
  const targetPrefix = `${siteUrl.origin}${basePrefix}`;
  const llmsContent = fs.readFileSync(llmsSrcPath, "utf8");
  fs.writeFileSync(
    llmsDstPath,
    targetPrefix === defaultPrefix
      ? llmsContent
      : llmsContent.replaceAll(defaultPrefix, targetPrefix),
    "utf8",
  );
}

console.log(
  `Generated ${outPath} (${routes.length} URLs) and ${robotsPath} (sitemap=${sitemapUrl}).`,
);
