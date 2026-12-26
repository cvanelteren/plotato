# `@plotato/wasm`

Client-side WebAssembly interactive plotting engine for Plotato, backed by Plotato's pure-Rust layout, SVG, Geo, and Datashader crates with zero WebGPU (`wgpu`) requirement.

## Features

- **Stateful client-side figure handle (`PlotatoCanvas` / `PlotatoFigure`)**: renders publication vector SVG and adaptive interactive HTML embeds directly in the browser.
- **RFC 6902 incremental JSON Patch updates**: `applyPatch(ops)` atomically applies `add`, `remove`, `replace`, `move`, `copy`, and `test` operations to the figure specification and re-renders SVG with low latency.
- **Client-side Datashader aggregation**: `datashadeScatter(xs, ys, width, height, colormap, options)` bins large 2D point clouds into straight RGBA8 pixel buffers ready for `<canvas>` `ImageData`.
- **Bidirectional brushing and interaction callbacks**: `hitTest(x, y)`, `selectBox(x0, y0, x1, y1)`, `selectBoxData(...)`, zoom/pan viewport updates, and `onBrush`, `onHover`, `onClick`, `onViewportChange` hooks.
- **Adaptive Geo, Taylor, and 3D embeds**: geographic `lat`/`lon` hover and zoom (`unprojectGeo`), Taylor diagram correlation/std/RMSD readouts (`taylorReadout`), and 3D azimuth/elevation camera orbit (`orbit3D`).

## Quick Start

```ts
import { mountPlotato } from "@plotato/wasm";

const canvas = await mountPlotato(
  "#plot-root",
  figureSpecJson,
  {
    onBrush: (selection) => console.log("Selected indices:", selection.indices),
    onHover: (hit) => console.log("Hovered:", hit?.data_x, hit?.data_y),
    onClick: (hit) => console.log("Clicked point:", hit?.point_idx),
    onViewportChange: (ev) => console.log("Viewport updated:", ev.axes_id),
  },
  { linkedBrush: true }
);

// Incremental RFC 6902 patch
canvas.applyPatch([
  { op: "replace", path: "/suptitle", value: "Live Updated Figure" },
  { op: "add", path: "/axes/0/series/0/Line/x/-", value: 10.0 },
  { op: "add", path: "/axes/0/series/0/Line/y/-", value: 4.2 },
]);

// Client-side Datashader density raster into a <canvas>
const raster = canvas.datashadeScatter(xs, ys, 512, 384, "viridis", { how: "eq_hist" });
ctx.putImageData(raster.toImageData(), 0, 0);

// 3D camera orbit update
canvas.orbit3D(0, 35, -60, 2.8);
```

## Building the WASM Package

```sh
npm run build:wasm
```

## Running Tests

```sh
npm test
npm run typecheck
```
