import { defineConfig } from "astro/config";

const site = process.env.ASTRO_SITE || "https://plotato.dev";
const base = process.env.ASTRO_BASE || "/";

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
