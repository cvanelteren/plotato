import fs from "node:fs";
import path from "node:path";

/**
 * Dev-only Vite middleware powering Plotato's inline CMS (`pnpm dev` only).
 * Never executes during `pnpm build` (production static output has zero CMS code).
 */
export function plotatoDevCmsPlugin(rootDir) {
  const srcDir = path.resolve(rootDir, "src");

  const ROUTE_TO_FILES = {
    "/": [
      "pages/index.astro",
      "components/HeroIconStage.astro",
      "components/Footer.astro",
      "components/Header.astro",
    ],
    "/architecture": [
      "pages/architecture.astro",
      "components/Header.astro",
      "components/Footer.astro",
    ],
    "/api": [
      "pages/api.astro",
      "components/Header.astro",
      "components/Footer.astro",
    ],
    "/benchmarks": [
      "pages/benchmarks.astro",
      "components/Header.astro",
      "components/Footer.astro",
    ],
    "/getting-started": [
      "pages/getting-started.astro",
      "components/Header.astro",
      "components/Footer.astro",
    ],
    "/how-about": [
      "pages/how-about.astro",
      "components/Header.astro",
      "components/Footer.astro",
    ],
    "/plot-types": [
      "pages/plot-types.astro",
      "data/plot_types.json",
      "components/Header.astro",
      "components/Footer.astro",
    ],
  };

  function normalizeRoute(pathname) {
    if (!pathname) return "/";
    let p = pathname.split("?")[0].split("#")[0];
    if (p.length > 1 && p.endsWith("/")) p = p.slice(0, -1);
    return p || "/";
  }

  function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function buildFlexiblePattern(text) {
    const tokens = text.trim().split(/\s+/).filter(Boolean);
    if (tokens.length === 0) return null;
    // Allow whitespace / newlines / indentation between words in Astro templates
    return new RegExp(tokens.map(escapeRegex).join("\\s+"), "g");
  }

  function tryReplaceInFile(absPath, before, after) {
    if (!fs.existsSync(absPath)) return { matched: false };
    const raw = fs.readFileSync(absPath, "utf-8");

    // 1. Exact literal match (handles JSON strings, frontmatter strings, single-line HTML)
    const exactIdx = raw.indexOf(before);
    if (exactIdx !== -1) {
      // Ensure replacement is inside a JSON string safely if .json
      const isJson = absPath.endsWith(".json");
      const safeAfter = isJson ? JSON.stringify(after).slice(1, -1) : after;
      const updated = raw.slice(0, exactIdx) + safeAfter + raw.slice(exactIdx + before.length);
      fs.writeFileSync(absPath, updated, "utf-8");
      return { matched: true };
    }

    // 2. Whitespace-flexible match for multiline Astro HTML prose
    if (!absPath.endsWith(".json")) {
      const rx = buildFlexiblePattern(before);
      if (rx) {
        const matches = [...raw.matchAll(rx)];
        if (matches.length >= 1) {
          const m = matches[0];
          const start = m.index;
          const end = start + m[0].length;
          const updated = raw.slice(0, start) + after + raw.slice(end);
          fs.writeFileSync(absPath, updated, "utf-8");
          return { matched: true };
        }
      }
    }

    return { matched: false };
  }

  function updateCssTokens(tokensMap) {
    const tokensPath = path.join(srcDir, "styles/tokens.css");
    let raw = fs.readFileSync(tokensPath, "utf-8");
    const updatedKeys = [];

    for (const [key, val] of Object.entries(tokensMap || {})) {
      if (!/^--[a-z0-9-]+$/i.test(key)) continue;
      const cleanVal = String(val).replace(/[;\n\r{}]/g, "").trim();
      if (!cleanVal) continue;
      const rx = new RegExp(`(${escapeRegex(key)}\\s*:\\s*)([^;]+)(;)`);
      if (rx.test(raw)) {
        raw = raw.replace(rx, `$1${cleanVal}$3`);
        updatedKeys.push(key);
      }
    }

    if (updatedKeys.length > 0) {
      fs.writeFileSync(tokensPath, raw, "utf-8");
    }
    return updatedKeys;
  }

  function readBody(req) {
    return new Promise((resolve, reject) => {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        try {
          resolve(JSON.parse(Buffer.concat(chunks).toString("utf-8") || "{}"));
        } catch (err) {
          reject(err);
        }
      });
      req.on("error", reject);
    });
  }

  return {
    name: "plotato-dev-cms",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        if (!req.url || !req.url.startsWith("/__plotato_cms/")) {
          return next();
        }
        if (req.method !== "POST") {
          res.statusCode = 405;
          res.end(JSON.stringify({ ok: false, error: "Method not allowed" }));
          return;
        }

        res.setHeader("Content-Type", "application/json");
        try {
          const payload = await readBody(req);

          if (req.url === "/__plotato_cms/save-text") {
            const route = normalizeRoute(payload.pathname);
            const candidates = ROUTE_TO_FILES[route] || [
              "pages/index.astro",
              "components/Header.astro",
              "components/Footer.astro",
            ];
            const edits = Array.isArray(payload.edits) ? payload.edits : [];
            const saved = [];
            const unmatched = [];

            for (const edit of edits) {
              const before = String(edit.before || "").trim();
              const after = String(edit.after || "").trim();
              if (!before || before === after) continue;

              let hit = null;
              for (const rel of candidates) {
                const abs = path.join(srcDir, rel);
                const r = tryReplaceInFile(abs, before, after);
                if (r.matched) {
                  hit = `src/${rel}`;
                  break;
                }
              }
              if (hit) {
                saved.push({ file: hit, before, after });
              } else {
                unmatched.push({ before, after });
              }
            }

            res.statusCode = 200;
            res.end(JSON.stringify({ ok: true, saved, unmatched }));
            return;
          }

          if (req.url === "/__plotato_cms/save-tokens") {
            const updated = updateCssTokens(payload.tokens);
            res.statusCode = 200;
            res.end(JSON.stringify({ ok: true, file: "src/styles/tokens.css", updated }));
            return;
          }

          res.statusCode = 404;
          res.end(JSON.stringify({ ok: false, error: "Unknown CMS endpoint" }));
        } catch (err) {
          res.statusCode = 500;
          res.end(JSON.stringify({ ok: false, error: String(err?.message || err) }));
        }
      });
    },
  };
}
