import { defineConfig } from "astro/config";
import { fileURLToPath } from "node:url";
import { plotatoDevCmsPlugin } from "./src/lib/devCmsPlugin.mjs";

const site = process.env.ASTRO_SITE || "https://plotato.dev";
const base = process.env.ASTRO_BASE || "/";
const rootDir = fileURLToPath(new URL(".", import.meta.url));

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
    plugins: [plotatoDevCmsPlugin(rootDir)],
    build: {
      assetsInlineLimit: 4096,
    },
  },
});
