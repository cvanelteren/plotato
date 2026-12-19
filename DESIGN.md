# MegaPlot — Architecture & Design Notes

> Initial design notes distilled from architecture discussions (2026-12-19).

## 1. Vision & Motivation

MegaPlot is a clean-slate scientific plotting engine written in **Rust** with Python (`PyO3`) and Web (`wasm32`) targets.

### Why build from scratch instead of wrapping Matplotlib?
1. **Matplotlib's core bottlenecks cannot be patched away**:
   - **3D (`mplot3d`)**: CPU-only 2D projection (`proj3d`) with no hardware Z-buffer; re-projects and sorts every polygon back-to-front in Python/NumPy on every frame (1–5 FPS on moderate surfaces, plus intersecting-surface depth bugs).
   - **Per-primitive Python overhead**: Creating thousands of Python `Artist` / `Patch` / `Collection` objects makes moderate-to-large plots slow to build and slow to redraw.
   - **Fragile layout engine**: Renderer-dependent tight-layout passes, `twinx`/colorbar/legend collisions, and private API churn across Matplotlib 3.8–3.11+.
   - **No native interactive web export**: Exporting interactive figures to the web requires switching to D3/JavaScript or Plotly (sacrificing UltraPlot's publication aesthetics and layout).
2. **AI-centric workflow**:
   - Hand-writing terse shorthand matters less when AI writes plotting code; what matters is **visual quality, sensible defaults, deterministic layout, fast feedback, and seamless web + paper export**.
   - A strongly typed, serializable scene graph / plot spec prevents imperative state bugs and lets AI agents generate, validate, and iterate on figures reliably.

## 2. Core Design Principles

1. **Fastest plotter in the world (for real-world scientific workloads)**:
   - Zero-copy NumPy/Arrow buffer ingestion via `PyO3`.
   - GPU-native 2D & 3D rendering via `wgpu` (true hardware Z-buffer for 3D, instanced bars/markers/lines, retained GPU display lists).
   - Instant startup and minimal memory footprint.
2. **Visually identical to UltraPlot by default**:
   - Perceptual colormaps and color cycles.
   - Clean spines, subtle grids, balanced margins, crisp typography.
   - Automatic shared-axis tick/label deduplication.
   - First-class outer and spanning colorbars and legends (attached cleanly to subplots or figure edges without overlapping labels).
   - Data-aware grouping & dodged distributions (`hue` / `groupby` / `by` for `bar`, `boxplot`, `violinplot`, `hist`, `plot`, `scatter`).
3. **Matplotlib feature parity, without Matplotlib's internal weaknesses**:
   - Familiar function flow (`subplots`, `plot`, `scatter`, `bar`/`barh`, `boxplot`/`violinplot`, `hist`, `fill_between`, `errorbar`, `imshow`, `pcolormesh`, `contour`/`contourf`, `quiver`, `plot_surface`, `scatter3d`, `line3d`, `mesh3d`, …).
   - **No global mutable `pyplot` state machine** inside the core engine.
   - **No renderer-dependent layout loops**: layout is solved deterministically from measured text/glyph metrics before draw.
   - **No CPU depth-sorting for 3D**: real GPU depth buffer and perspective/orthographic camera matrices.
4. **One Rust core → Multi-language frontends & three rendering outputs**:
   - **Frontends**: **Python (`PyO3`) first** as the primary user-facing API, with clean **Rust** and **Julia** (`megaplot-ffi` C ABI / `jlrs`) interfaces planned later on top of the exact same `megaplot-core` spec & engine.
   - **Interactive Desktop / Notebook** (`wgpu` window / Jupyter widget).
   - **Interactive Web** (`wasm32` + WebGPU / WebGL2 / SVG — standalone HTML or web component with hover, pan/zoom, legend toggle, 3D orbit, zero JS/D3 required).
   - **Publication Vector** (`SVG` and `PDF`, leveraging Rust-native `krilla` and `typst` for exact physical units, font shaping, and math typesetting).

## 3. Open Design Questions

- **`ax.format(...)` vs. Matplotlib setters vs. typed config**:
  - UltraPlot's visual look and defaults are fixed goals; whether to keep `ax.format(...)`, support Matplotlib-style setters (`set_xlabel`, `set_xlim`, …), or offer both as thin sugar over a typed `AxesConfig` struct is still open to decide.
- **Math & text rendering stack**:
  - Interactive GPU: `cosmic-text` + `glyphon` (or `vello` / `parley`).
  - Vector PDF/SVG + TeX/math: evaluate `krilla` + `typst` (Rust-native math layout!) vs. custom mathtext parser.
- **External ecosystem interop (optional future phase)**:
  - Keep v1 focused on the pure Rust engine; optionally explore a `RendererBase` / texture-embed bridge only if Cartopy/WCS/Seaborn interop is needed later.

## 4. Proposed Crate Architecture

```text
MegaPlot/
├── Cargo.toml                 # Rust workspace
├── crates/
│   ├── megaplot-core/         # Typed Scene Graph / Plot Spec, data buffers, scales, ticks, stats
│   ├── megaplot-style/        # UltraPlot theme, perceptual colormaps, cycles, defaults
│   ├── megaplot-layout/       # Deterministic grid, panel, outer colorbar/legend layout solver
│   ├── megaplot-render-wgpu/  # 2D & 3D GPU renderer (wgpu, hardware Z-buffer, instancing, text)
│   ├── megaplot-export-svg/   # Clean vector SVG exporter
│   ├── megaplot-export-pdf/   # Publication PDF + math exporter (krilla / typst)
│   ├── megaplot-wasm/         # WebAssembly + standalone interactive HTML bundle
│   ├── megaplot-py/           # PyO3 Python bindings (primary frontend, Matplotlib-familiar API)
│   └── megaplot-ffi/          # (Future) Stable C ABI for Julia & other language bindings
└── python/                    # Thin Python wrapper & DataFrame/xarray/NumPy adapters
```

## 5. Suggested Phased Roadmap

1. **Phase 1 — Core Spec, Style, Layout & Python Bindings (`PyO3`)**:
   - Define `FigureSpec`, `GridSpec`, `AxesSpec`, `Series`, `Guide`, and `Theme` (UltraPlot defaults).
   - Implement tick locators/formatters (linear, log, symlog, categorical, datetime) and deterministic grid + outer guide layout solver.
   - Expose Python bindings (`megaplot-py` via `maturin`/`PyO3`) from day one with clean SVG export for rapid visual verification & snapshot testing.
2. **Phase 2 — 2D Plot Suite**:
   - `plot`, `scatter`, `bar`/`barh`, `hist`, `boxplot`/`violinplot` (including dodged `hue`), `fill_between`, `errorbar`, `imshow`, `pcolormesh`, `contour`/`contourf`.
   - Zero-copy NumPy/pandas/polars/xarray ingestion.
3. **Phase 3 — GPU 2D & 3D Renderer (`wgpu`)**:
   - Real hardware Z-buffer 3D axes (`surface`, `scatter3d`, `line3d`, `mesh`, 3D box/ticks/grid).
   - Retained GPU display lists for 60–120 FPS pan, zoom, and orbit.
4. **Phase 4 — Web (`wasm32`), Publication PDF & Additional Frontends**:
   - Compile core + `wgpu`/SVG renderer to WASM for single-file interactive HTML exports (tooltips, zoom, orbit, legend toggle).
   - Add PDF + math typesetting export (`krilla` / `typst`) with visual parity tests against UltraPlot.
   - Add idiomatic **Rust** public crate API and **Julia** bindings (via `megaplot-ffi` C ABI / `jlrs`) over the same core.
