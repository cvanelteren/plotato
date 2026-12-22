import { defineConfig } from "astro/config";

const DEFAULT_SITE = "https://plotato.readthedocs.io/en/latest/";
const site = (process.env.ASTRO_SITE || DEFAULT_SITE).trim();
const base = (process.env.ASTRO_BASE || new URL(site).pathname || "/").trim();

export default defineConfig({
  site,
  base,
  trailingSlash: "ignore",
  markdown: {
    shikiConfig: {
      theme: "github-dark-dimmed",
      wrap: false,
    },
  },
  vite: {
    build: {
      assetsInlineLimit: 4096,
    },
  },
});
