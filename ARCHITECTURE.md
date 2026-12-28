# Plotato Architecture and Crate Contracts

This document is the workspace contract for all 15 Rust crates and language frontends in Plotato. It defines the crate dependency DAG, coordinate systems, rendering pipeline, feature isolation invariants, cross-language ABI parity rules, and reactive runtime contract.

## 1. 15-Crate Workspace Hierarchy (Strict Acyclic DAG)

Every crate depends only on crates in strictly lower layers (`L0` through `L4`). Verified directly against `Cargo.toml` and `crates/*/Cargo.toml`:

```text
L0 (Leaf pure Rust, zero internal dependencies)
├── plotato-style          Themes, color spaces, perceptual/editorial/Sanzo Wada palettes,
│                          CVD simulation, WCAG contrast, mathtext/mhchem, font metrics
└── plotato-geo            58 map projections, Natural Earth coastlines/borders/rivers,
                           regional CRSs, pure-Rust GeoTIFF/Shapefile/GeoPackage/GeoParquet,
                           hillshading, WCS astronomy transforms

L1 (Scene graph, scientific compute, DisplayList IR, reactive runtime, grammar)
├── plotato-core           [deps: style, geo]
│                          FigureSpec 1.0 JSON IR, DisplayList (2D paint IR), Scene3D (3D paint IR),
│                          scales, ticks, KDE/contours/hexbin/streamlines/triangulation,
│                          bio/chem/geoscience/dynamical engines, ReactiveRuntime, RenderBackend trait
└── plotato-grammar        [deps: style, core]
                           Arrow-compatible declarative Grammar of Graphics & FacetGrid compiler
                           lowering columnar tables into FigureSpec

L2 (Deterministic geometric layout & publication QA)
└── plotato-layout         [deps: style, geo, core]
                           Single-pass constraint layout solver in typographic points (1 in = 72 pt),
                           shared/spanning labels, patchwork grids, insets, marginal panels,
                           publication & CVD lint engine (`fig.check()`)

L3 (Five render/export backends + interactive HTML/WASM + desktop viewer)
├── plotato-export-svg     [deps: style, geo, core, layout]
│                          Grouped vector SVG emitter + depth-sorted / BVH-split 3D vector export
├── plotato-export-pdf     [deps: style, geo, core, layout]
│                          Native vector PDF emitter via `krilla` + subset fonts (`fontdb`)
├── plotato-export-typst   [deps: style, geo, core, layout, export-svg]
│                          Native Typst figure emitter with LaTeX-to-Typst math conversion
├── plotato-render-wgpu    [deps: style, geo, core, layout, export-svg; optional `wgpu` feature]
│                          GPU raster & 3D/volumetric WGSL pipelines (WgpuFast, WgpuQuality,
│                          GPU compute datashading) + pure-Rust CPU twin (`cpu_direct`,
│                          `raster3d`, Marching Cubes, lossless 300/600 DPI LZW TIFF)
├── plotato-wasm           [deps: style, geo, core, layout, export-svg]
│                          Standalone single-file HTML5 embeds, scoped collision-free embeds,
│                          zero-JS declarative controls, and `wasm32` browser engine (`@plotato/wasm`)
└── plotato-window         [deps: style, geo, core, layout, render-wgpu (wgpu), export-svg,
                            export-pdf, export-typst, wasm]
                           Zed `gpui 0.3` interactive desktop viewer, 1-click journal export,
                           and `--stdio-ipc` bridge

L4 (Rust facade, language bindings & standalone MCP server)
├── plotato                [deps: L0-L3 except window; default = ["wgpu"], optional `polars`]
│                          Idiomatic Rust plotting facade (`subplots`, `Figure`, `AxesHandle`,
│                          `PlotRecipe`, `Grammar`, `StreamPlot`, `fig.save()`)
├── plotato-ffi            [deps: style, geo, core, grammar, layout, export-svg, export-pdf,
│                           render-wgpu, wasm; default = ["wgpu"]]
│                          Stable C99 ABI shared library (`libplotato_ffi`, `include/plotato.h`,
│                          159 `plotato_*` exports) driving Julia (`Plotato.jl`) and R (`r/`)
├── plotato-py             [deps: L0-L3 + grammar; optional `in-process-window` -> plotato-window]
│                          PyO3 `cp310-abi3` native module (`plotato._plotato`) backing
│                          `python/plotato/` with zero-copy NumPy/Arrow buffer extraction
└── plotato-mcp            [deps: plotato, style, core, grammar, layout, wasm; default = ["wgpu"]]
                           Zero-Python standalone Rust MCP JSON-RPC 2.0 stdio server (9 tools)
```

## 2. Core Rendering Pipeline

Plotato separates figure specification, geometric layout, paint IR, and backend encoding into immutable passes so every language frontend and backend shares identical geometry and typography:

```text
Frontends (Python / Rust / Julia / R / C99 / WASM / MCP)
  │
  ▼
FigureSpec (versioned JSON-serializable IR in `plotato-core`)
  │
  ▼
solve_layout(&FigureSpec) -> LayoutResult (`plotato-layout`, single pass in pt)
  │   └── optional publication & CVD QA checks (`fig.check()`)
  │
  ├──► 2D Paint IR: `DisplayList` (`PlotRecipe` & composed series)
  ├──► 3D Paint IR: `Scene3D` (lit meshes, 1M+ point clouds, 256^3 volumes, 4D `ImageCube` slices)
  │
  ▼
Five Core Backends (+ GPUI Desktop Window)
  1. SVG      (`plotato-export-svg`)    Vector SVG + BVH-split 3D vector output
  2. PDF      (`plotato-export-pdf`)    Vector PDF with embedded subset fonts (`krilla`)
  3. Typst    (`plotato-export-typst`)  Native `.typ` source with native Typst math
  4. Raster   (`plotato-render-wgpu`)   Direct WGSL GPU (fast/MSAA/3D/datashade) + deterministic
                                        CPU twin (`cpu_direct`, `raster3d`, PNG, 300/600 DPI LZW TIFF)
  5. Web/HTML (`plotato-wasm`)          Self-contained zero-JS HTML5 interactive file + `@plotato/wasm`
```

### Extensible `PlotRecipe` and `DisplayList`

Custom scientific plot types should implement `plotato::PlotRecipe` (emitting a validated `plotato_core::DisplayList` of `Polyline`, `Polygon`, `Circle`, `Arc`, `Wedge`, `Rect`, `Text`, `Raster`, `PushClip`/`PopClip`, and `Group` commands in `Data`, `AxesFraction`, or `PointsOffsetFromData` coordinates). Because all five backends paint `DisplayList` natively, a recipe renders consistently across SVG, PDF, Typst, CPU/WGPU raster, and interactive HTML without touching backend crates.

## 3. Hard Feature & Target Isolation Invariants

CI enforces three non-negotiable architectural boundaries:

1. **Zero-`wgpu` slim CPU builds (`--no-default-features`)**:
   - `plotato-render-wgpu`, `plotato`, `plotato-ffi`, and `plotato-mcp` gate `wgpu`, `bytemuck`, and `pollster` strictly behind the `wgpu` Cargo feature.
   - Building or running tests with `--no-default-features` must pull **zero** `wgpu`, `naga`, or `gpui` crates in `cargo tree`. The deterministic CPU twin (`cpu_direct`, `raster3d`, Marching Cubes, `tiny-skia` + `resvg`, and LZW TIFF encoder) handles all raster and 3D output in headless servers, containers, and slim wheels.
2. **WebAssembly target (`wasm32-unknown-unknown`)**:
   - `plotato-wasm` (and its transitive `L0`-`L2` + `plotato-export-svg` dependencies) must compile cleanly for `wasm32-unknown-unknown` with zero native GPU, filesystem, or OS window dependencies.
3. **`plotato-window` desktop isolation**:
   - `plotato-window` (Zed `gpui 0.3`) is never a default dependency of `plotato`, `plotato-ffi`, `plotato-mcp`, or `plotato-py`.
   - In `plotato-py`, in-process window support is opt-in behind the `in-process-window` Cargo feature; default Python wheels remain lightweight and invoke the standalone viewer or headless backends cleanly.

## 4. Units and Coordinate Conventions

- **Canonical Layout Unit**: Typographic points (`pt`), where `1 inch = 72.0 pt`.
  - Helpers in `plotato-style`: `inches_to_pt`, `pt_to_inches`, `em_to_pt`, `pt_to_px`.
- **Canvas Coordinates** (`LayoutResult`, SVG, PDF, GPU viewport):
  - Origin `(0.0, 0.0)` is top-left of the figure; `+x` points right, `+y` points down.
  - Every bounding box is `Rect { x, y, width, height }` in `pt` with non-negative extents.
- **2D Data-to-Canvas Mapping**:
  - Normalized axis coordinate `t_x in [0, 1]` maps to `plot_box.x + t_x * plot_box.width`.
  - Normalized axis coordinate `t_y in [0, 1]` maps to `plot_box.y + (1.0 - t_y) * plot_box.height` (data `+y` points upward unless `invert_y = true`).
  - `invert_x = true` replaces `t_x` with `1.0 - t_x`; `invert_y = true` replaces `t_y` with `1.0 - t_y`.
- **3D Coordinate System** (`AxesProjection::ThreeD` and `AxesProjection::Globe3D`):
  - Right-handed world space normalized to `[-0.5, 0.5]^3`, projected by `Camera3D` (elevation, azimuth, roll, perspective/orthographic).
  - Hardware `Depth32Float` Z-buffering runs on GPU (`wgpu`), paired with a deterministic CPU software Z-buffer (`raster3d`) and BVH 3D triangle splitting for vector SVG/PDF output.

## 5. Cross-Language Parity and ABI Contracts

All five language surfaces compile to the same `FigureSpec` 1.0 JSON schema:

- **Rust (`crates/plotato`)**: Authoritative native API (`subplots`, `Figure`, `AxesHandle`, `PlotRecipe`, `Grammar`, `StreamPlot`).
- **Python (`crates/plotato-py` + `python/plotato`)**: PyO3 `cp310-abi3` extension with zero-copy NumPy/Arrow extraction, Matplotlib/UltraPlot ergonomics, immutable `+` grammar, `xarray` CF plotting, and Jupyter `PlotatoWidget`. Type stubs in `python/plotato/_plotato.pyi` are checked against `crates/plotato-py` by `scripts/generate_pyi_stub.py --check`.
- **C99 ABI (`crates/plotato-ffi`)**: Exports 159 `pub [unsafe] extern "C" fn plotato_*` symbols declared in `include/plotato.h` and mirrored byte-for-byte in `r/src/plotato.h`. Exact function name, return type, parameter count, `const` qualification, pointer depth, and R header byte identity are verified by `scripts/check_ffi_header.py`.
- **Julia (`julia/`) and R (`r/`)**: Thin ergonomic wrappers calling `libplotato_ffi` over the verified C99 ABI (`scripts/check_api_parity.py` tracks cross-language parity).
- **WebAssembly / TypeScript (`crates/plotato-wasm`, `packages/plotato-wasm`)**: Browser rendering and RFC 6902 JSON Patch updates driven by the same `FigureSpec` JSON.

## 6. `ReactiveRuntime` Contract (Write-Once Interactivity)

Declarative controls (`InteractiveSpec` with sliders, toggles, dropdowns, linked brushing, and custom plugin controls) are evaluated by a single pure-Rust `ReactiveRuntime` in `plotato-core::reactive`:

- **Single source of truth**: Both the native `gpui` desktop viewer (`plotato-window`) and browser/HTML5 embeds (`plotato-wasm`) consume the same `InteractiveSpec` and parameter bindings (`ParamValue`, `UpdateTier`).
- **Tiered updates (`UpdateTier`)**: Camera/limit-only changes take a uniform-only GPU fast path without re-running `solve_layout()`; data or series visibility changes patch only affected layers.
- **Zero chrome on static exports**: Exporting an interactive figure to static SVG, PDF, Typst, PNG, or 300/600 DPI TIFF strips interactive control chrome cleanly so static exports match non-interactive figures byte-for-byte.

## 7. Default Visual Theme (`Theme::ultraplot()`)

Plotato ships UltraPlot-calibrated defaults in `plotato-style::Theme::ultraplot()` alongside `Theme::dark()`, `Theme::publication()`, curated editorial (`editorial_*`), and Sanzo Wada (`wada_*`) palettes:

| Property | Default (`Theme::ultraplot()`) |
|---|---|
| `figure.facecolor` / `axes.facecolor` | `#FFFFFF` / `#FFFFFF` |
| `axes.edgecolor` / `axes.linewidth` | `#22252A` / `0.7 pt` |
| `axes.spines` | `left: true, bottom: true, top: false, right: false` |
| `axes.grid` | `false` (when enabled: `#000000`, `alpha = 0.10`, `0.7 pt`) |
| `axes.xmargin` / `ymargin` | `0.05` (5% data padding) |
| `font.family` | `["Helvetica", "Arial", "DejaVu Sans", "sans-serif"]` |
| `fontsize` / `axes.titlesize` / `axes.labelsize` | `8.8 pt` / `9.2 pt` / `9.2 pt` |
| `tick.labelsize` / `tick.major` / `tick.minor` | `8.0 pt` / `3.0 pt` (`0.7 pt` width, `Out`) / `1.5 pt` (off) |
| `legend.fontsize` / `frameon` | `7.8 pt` / `false` (`framealpha = 0.8`) |
| `suptitle` / `abc` | `10.56 pt` Bold / `10.0 pt` Bold (`Left`) |
| `lines.linewidth` / `lines.markersize` | `1.45 pt` / `4.0 pt` |
| `subplots.refwidth` / `innerpad` / `outerpad` | `2.7 in` (`194.4 pt`) / `1.0 em` / `0.5 em` |
| `subplots.share` / `subplots.span` | `ShareMode::Auto` / `true` |
| Default cycle / sequential / diverging / cyclic | `nature_minimal` / `Fire` / `BuRd` / `twilight` |
