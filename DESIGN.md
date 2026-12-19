# MegaPlot — Architecture & Design Notes

> Living architecture document — updated for v0.2.0 (Feature Parity + Swappable Fast GPU Backend + Geo/Globe).

## 1. Vision & Motivation

MegaPlot is a clean-slate scientific plotting engine written in **Rust** with Python (`PyO3`) and Web (`wasm32`) targets.

### Why build from scratch instead of wrapping Matplotlib?
1. **Matplotlib's core bottlenecks cannot be patched away**:
   - **3D (`mplot3d`)**: CPU-only 2D projection (`proj3d`) with no hardware Z-buffer; re-projects and sorts every polygon back-to-front in Python/NumPy on every frame, with intersecting-surface depth bugs.
   - **Per-primitive Python overhead**: Creating thousands of Python `Artist` / `Patch` / `Collection` objects makes moderate-to-large plots slow to build and slow to redraw. (Even wrappers like UltraPlot that improve ergonomics still inherit Matplotlib's Python setup cost.)
   - **Fragile layout engine**: Renderer-dependent tight-layout passes, `twinx`/colorbar/legend collisions, and private API churn across Matplotlib versions.
   - **No native interactive web export**: Exporting interactive figures to the web requires switching to D3/JavaScript or Plotly (sacrificing UltraPlot's publication aesthetics and layout).
2. **AI-centric workflow**:
   - What matters is **visual quality, sensible defaults, deterministic layout, fast feedback, and seamless web + paper export**.
   - A strongly typed, serializable scene graph / plot spec (`FigureSpec`) prevents imperative state bugs and lets AI agents and frontends generate, validate, and iterate on figures reliably.

## 2. Core Design Structure (5-Layer Strict Acyclic DAG)

```text
Frontends (L4)       megaplot-py (PyO3 + NumPy)  │  [Future: Rust API, Julia FFI]
                                                 ▼
Renderers (L3)       Swappable RenderBackend trait:
                     render-wgpu (Fast/Quality GPU) │ export-svg │ export-pdf (krilla) │ wasm (Web/HTML)
                     [Future drop-ins: winit live window, vello, tiny-skia CPU fallback]
                                                 ▲
Layout    (L2)                           megaplot-layout
                     (pure single-pass solver: pt coords, shared ticks, spanning guides, panels, twinx)
                                                 ▲
Core+Geo  (L1)                 megaplot-core  ◀──  megaplot-geo (maps, projections, 3D globe)
                     (FigureSpec JSON, 2D/3D/Polar/Geo series, Norms, Scales, Ticks, Stats, Camera3D)
                                                 ▲
Style     (L0)                            megaplot-style
                     (UltraPlot 2.7 Theme, 17 perceptual colormaps, 9 cycles, mathtext, text metrics)
```

### Key Architectural Invariants
1. **Pure-data Scene Graph (`FigureSpec`)**: Frontends mutate a typed, JSON-serializable spec with zero per-primitive Python objects and zero global mutable `pyplot` state.
2. **Deterministic Single-Pass Layout (`megaplot-layout`)**: Computes data bounds, shared-axis tick deduplication, spanning axis labels, marginal `panel()` axes, `twinx`/`twiny`, and outer/spanning colorbars & legends in typographic points (`pt`, `1 in = 72 pt`) with zero renderer callbacks.
3. **Swappable Rendering Backends (`RenderBackend`)**:
   - Every backend implements a uniform contract consuming `(&FigureSpec, &LayoutResult)`.
   - Users can swap backends globally (`mp.set_backend("wgpu-fast")` / `"wgpu-quality"` / `"svg"` / `"pdf"` / `"html"`) or per call (`fig.render(backend=...)`, `fig.to_rgba()`, `fig.save(...)`).
   - **Fast GPU Path (`megaplot-render-wgpu`)**:
     - Cached `wgpu` device, pipelines, and DPI-independent `SceneCache`.
     - **GPU Instanced Scatter & Marker Shaders** with analytical fragment SDF anti-aliasing (zero CPU polygon tessellation for 10k–1M points).
     - **Exact Screen-Space Min/Max Line Decimation** (preserves every vertical peak/trough per pixel column with zero visual loss while accelerating 100k–10M-point line plots by ~5–10×).
     - **True `Depth32Float` Hardware Z-Buffer** for 3D surfaces, meshes, scatter3d, and 3D globes (with automatic multi-subplot depth isolation).
     - **Zero-copy `to_rgba()`** NumPy buffer return for sub-2ms interactive/animation frames bypassing PNG encoding.

## 3. Feature Parity Scope

### Delivered in v0.1.0
- Exact UltraPlot 2.7 visual defaults, 17 perceptual colormaps (`Fire`, `BuRd`, `Ice`, `IceFire`, `Viridis`, … + `_r`), 9 color cycles (`nature_minimal`, `colorblind10`, …).
- 12 2D plot types (`plot`, `scatter`, `bar`/`barh`, `hist`, `boxplot`, `violinplot`, `fill_between`, `errorbar`, `imshow`, `pcolormesh`, `contour`/`contourf`, `quiver`) + 4 3D plot types (`plot_surface`, `scatter3d`, `plot3d`, `mesh3d`).
- Data-aware `data=` + `hue=` dodged grouping (pandas/polars/xarray/dict/NumPy).
- Both UltraPlot `ax.format(...)` / `axs.format(...)` AND Matplotlib setters (`set_title`, `set_xlim`, …).
- 4 outputs: vector SVG, `krilla` PDF, `wgpu` GPU PNG, and `wasm32` + standalone interactive HTML.
- Version-tracked benchmark harness (`benchmarks/run_benchmarks.py` + `benchmarks/history.json`).

### Target in v0.2.0 (Feature Parity + Swappable Turbo GPU + Geo/Globe)
1. **Swappable Backend Architecture & Turbo GPU**:
   - `RenderBackend` trait + `BackendKind` (`WgpuFast`, `WgpuQuality`, `Svg`, `Pdf`, `Html`) + Python `mp.set_backend(...)` / `fig.to_rgba(...)`.
   - GPU-instanced SDF scatter shader + exact screen-space min/max line decimation in `megaplot-render-wgpu`.
2. **Color Normalization (`Norm`)**: `Linear`, `LogNorm`, `TwoSlopeNorm(vcenter)`, `BoundaryNorm(boundaries)`.
3. **Polar Axes (`projection="polar"`)**: circular grid, angular/radial ticks, polar `plot`, `scatter`, `bar`, `fill_between`.
4. **Geographic Maps & 3D Globes (`megaplot-geo`)**:
   - Pure-Rust map projections (`PlateCarree`, `Mercator`, `Robinson`, `Mollweide`, `Orthographic`, `EqualEarth`) with graticules, lon/lat degree ticks, and bundled world continent coastlines (zero Cartopy/GEOS/PROJ dependencies).
   - Hardware-Z-buffered 3D Globe (`projection="globe"`) with coastlines + data overlay in GPU PNG, SVG, PDF, and interactive 3D orbit HTML.
5. **Secondary Axes & Marginal Panels**: `ax.twinx()`, `ax.twiny()`, and UltraPlot `ax.panel("r"|"t"|"l"|"b")` wired cleanly through `megaplot-layout`.
6. **Missing Scientific 2D Artists & Math Text**:
   - `hexbin`, `streamplot`, `stem`, `pie`, `stackplot`.
   - `axhline`, `axvline`, `axhspan`, `axvspan`, arrowed `annotate(xy=..., xytext=..., arrowprops=...)`, and vector patches (`Rectangle`, `Circle`, `Polygon`).
   - Built-in `$...$` scientific mathtext formatter (Greek symbols, operators, superscripts/subscripts) shared across SVG, PDF, and GPU.

## 4. Crate Layout

```text
MegaPlot/
├── Cargo.toml
├── pyproject.toml
├── ARCHITECTURE.md
├── benchmarks/                 # Version-tracked benchmarks & MegaPlot-rendered charts
├── crates/
│   ├── megaplot-style/         # L0: UltraPlot theme, colormaps, cycles, mathtext, text metrics
│   ├── megaplot-geo/           # L0.5: Pure-Rust map projections, Natural Earth coastlines, 3D globe math
│   ├── megaplot-core/          # L1: Scene Graph, Norms, Scales, Ticks, Stats (hexbin/streamplot/KDE/contours), Camera3D
│   ├── megaplot-layout/        # L2: Deterministic grid, panels, twinx/twiny, polar, geo, spanning guides
│   ├── megaplot-render-wgpu/   # L3: Swappable turbo GPU 2D/3D/Globe renderer (instanced SDF, decimation, HW Z-buffer)
│   ├── megaplot-export-svg/    # L3: Publication vector SVG exporter
│   ├── megaplot-export-pdf/    # L3: Publication vector PDF exporter (krilla)
│   ├── megaplot-wasm/          # L3: WebAssembly + standalone interactive HTML exporter
│   └── megaplot-py/            # L4: PyO3 + rust-numpy Python bindings
├── python/megaplot/            # Ergonomic Matplotlib + UltraPlot Python frontend
└── tests/python/               # End-to-end pytest & visual verification suite
```

## 5. Future Roadmap (v0.3.0+)
- **Interactive Desktop Window (`megaplot-window` via Zed's standalone `gpui`)**: GPU-accelerated 120 FPS native desktop viewer (`fig.show()`) with live pan/zoom/3D/globe orbit, crisp native toolbars, legend/layer inspector, and one-click SVG/PDF/Typst/HTML export backed by `SceneCache`.
- **Full Typst Math Backend (`megaplot-export-typst`)**: Publication `.typ` export + direct Typst compilation (`backend="typst"`) translating `$...$` LaTeX equations into native Typst stacked fractions, integrals, roots, and document-matched typography.
- **Multi-Language Frontends**: Idiomatic public Rust crate (`megaplot`) and Julia bindings (`megaplot-ffi` C ABI / `MegaPlot.jl`).
- **Live WASM WebGPU Canvas**: Compiling `megaplot-render-wgpu` directly to browser WebGPU/WebGL2.
