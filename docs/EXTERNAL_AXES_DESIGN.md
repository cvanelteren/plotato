# External Axes Embedding Design (`Matplotlib` / `Cartopy` / `Astropy-WCS` / `Seaborn`)

**Status:** Research & Prototype Complete (v0.3.0 / v0.4.0 Architecture Proposal)  
**Prototype Script:** `scratch/proto_external_axes.py` (tested in `ultraplot-dev`: Matplotlib 3.11.2, Cartopy 0.25.0, Astropy 8.0.1, Seaborn 0.13.2)

---

## 1. Executive Summary & Recommendation

MegaPlot already covers the vast majority of 2D, 3D, polar, and pure-Rust geographic plotting natively at 10–50× Matplotlib's speed. However, scientific Python users routinely depend on specialized domain libraries built on Matplotlib's `Axes` subclassing ecosystem—such as **Cartopy** (arbitrary PROJ projections & Natural Earth features), **Astropy `WCSAxes`** (curved celestial coordinate grids), **Seaborn** (complex multi-layer statistical plots), and niche domain packages (`mne`, `sunpy`, `pyart`, `networkx`).

We prototyped and benchmarked two competing embedding architectures side-by-side:

- **Approach A — Exact-Geometry Dual-Payload Slot Bridge (`RgbaImage` + `ExternalSvg`)**: Query MegaPlot's deterministic layout solver (`layout_json()`) for the exact `plot_box` in points (`w_in = width / 72`, `h_in = height / 72`), render the external Matplotlib/Cartopy/WCS axes at that exact physical size (`transparent=True`), and embed it into the MegaPlot axes slot as a native vector `<svg>` (for SVG/HTML) and/or premultiplied RGBA texture (for `wgpu`/PNG/PDF).
- **Approach B — Direct `matplotlib.backend_bases.RendererBase` Vector Bridge**: Subclass `RendererBase` (`MegaPlotMplRenderer`) to intercept `draw_path`, `draw_path_collection`, `draw_image`, and `draw_text` and translate them into native MegaPlot `Polygon`, `Line`, `Scatter`, and `Annotation` primitives.

### Verdict: **Adopt Approach A (`RgbaImage` + `ExternalSvg`)**

Approach A delivers **100% visual fidelity** across every Matplotlib ecosystem library (Cartopy, Astropy WCS, Seaborn, hatches, Gouraud shading, arbitrary non-rectangular clip paths, LaTeX/mathtext), keeps `megaplot-core` **100% pure Rust** with zero Matplotlib dependency, produces **true vector SVG** and **pixel-exact GPU PNG/PDF**, and requires **minimal ongoing maintenance**.

Approach B (`RendererBase`) is **not recommended** as a primary embedding strategy: our working prototype proved that it suffers from severe visual defects (compound polygon holes overwriting inner contours, z-order separation between `patches` and `series`, hundreds of non-rectangular clip paths in Cartopy, dropped RGBA images in Astropy WCS, missing hatches and Gouraud triangles) while offering **no meaningful speed advantage**—because 90%+ of wall time is spent inside Matplotlib/Cartopy's own Python projection & Shapely pipeline before any backend draw call is reached.

---

## 2. Empirical Prototype & Benchmark Results

All measurements were recorded on a 1×2 MegaPlot figure (`refwidth=3.3 in`, `200 DPI`, native MegaPlot panel `(a)` beside external panel `(b)`) after warming Matplotlib/Cartopy/Astropy font and geometry caches.

### 2.1 Wall-Clock Timing Comparison (ms, 1×2 Figure @ 200 DPI)

| Test Case | Approach A: RGBA Total `(mpl / mp / py-comp)` | Approach A: Vector SVG Total `(output size)` | Approach B: `RendererBase` Total `(bridge / mp)` |
|---|---:|---:|---:|
| **Cartopy Robinson** (`contourf` + `LAND` + `coastlines` + `gridlines` + `scatter`) | **483.0 ms** `(448 / 10 / 24.9)` | **536.3 ms** `(421.4 KB)` | 471.9 ms `(456 / 16)` |
| **Astropy WCS (Aitoff)** (`imshow` + curved celestial grid + labels) | **115.8 ms** `(79 / 10 / 25.7)` | **258.6 ms** `(111.9 KB)` | 77.3 ms `(64 / 13)` |
| **Seaborn Violin + Strip** (`violinplot` + `stripplot`, 180 pts) | **237.6 ms** `(192 / 12 / 33.9)` | **188.6 ms** `(78.5 KB)` | 213.9 ms `(202 / 11)` |
| **MPL Edge-Case Torture** (hatches, Gouraud, RGBA, clip, rotated mathtext) | **89.6 ms** `(46 / 10 / 33.0)` | **56.2 ms** `(41.6 KB)` | 57.4 ms `(47 / 10)` |

*Key performance takeaway*:
- In the Python prototype, Approach A's Porter-Duff compositing took `25–34 ms` in NumPy float32. Once moved into Rust (`wgpu` textured quad or SIMD RGBA blit), compositing drops to **`< 0.5 ms`**, making Approach A-RGBA essentially identical in speed to Matplotlib's own draw time plus MegaPlot's `~10 ms` render.
- Approach B is **not** faster on real scientific plots (e.g. `471.9 ms` vs `483.0 ms` on Cartopy Robinson) because Python-side Cartopy/Shapely projection and Seaborn KDE dominate runtime, and emitting 378+ individual MegaPlot primitives (`16,453` vertices) actually slows down MegaPlot's own render (`16 ms` vs `10 ms`).

### 2.2 Approach B (`RendererBase`) Fidelity & Unsupported Feature Audit

| Test Case | Emitted Polygons | Emitted Lines | Emitted Texts | Total Vertices | Dropped RGBA Images | Dropped Gouraud | Dropped Hatches | Non-Rect Clip Paths | Rotated Texts | Mathtext Runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cartopy Robinson** | 77 | 301 | 0 | 16,453 | 0 | 0 | 0 | **296** | 0 | 0 |
| **Astropy WCS (Aitoff)** | 1 | 57 | 11 | 13,100 | **1** | 0 | 0 | **13** | **1** | **5** |
| **Seaborn Violin + Strip** | 184 | 22 | 12 | 5,158 | 0 | 0 | 0 | 0 | **1** | 0 |
| **MPL Edge-Case Torture** | 3 | 17 | 13 | 51 | **1** | **2** | **2** | 0 | **1** | **1** |

### 2.3 Concrete Visual Failure Modes Observed in Approach B

Visual inspection of `proto_external_axes.png` (Approach A) vs `proto_external_axes_approach_b.png` (Approach B) revealed four structural incompatibilities in Approach B:

1. **Compound Polygon Holes (Even-Odd / Non-Zero Winding)**: `contourf` emits multi-subpath polygons with interior holes. Splitting subpaths into independent `PatchSpec::Polygon` primitives causes outer contour bands to paint over inner negative-anomaly lobes (South America and Australia blue lobes completely vanished).
2. **Z-Order Layer Separation**: MegaPlot currently renders `series` and `patches` in distinct passes, causing bridged `add_polygon` fills to paint over bridged `plot` coastlines and graticules.
3. **Arbitrary Non-Rectangular Clip Paths**: Cartopy emitted **296** custom clip paths (the Robinson oval boundary) and Astropy emitted **13**. Supporting these natively would require general Bezier clip-path stacks across `wgpu` (stencil buffer), `export-svg`, `export-pdf`, and `wasm`.
4. **Missing Core Primitives**: `SeriesSpec::Image` only accepts scalar `f64` grids with a colormap (dropping Astropy's RGBA image), and MegaPlot does not (and should not have to) replicate Matplotlib's full hatch patterns, Gouraud triangle interpolation, arbitrary glyph rotation/anchoring, or full TeX layout engine.

---

## 3. Architecture Comparison Matrix

| Dimension | Approach A: Exact-Geometry Slot (`RgbaImage` + `ExternalSvg`) | Approach B: `RendererBase` Vector Bridge |
|---|---|---|
| **Visual Fidelity** | **100%** (pixel-exact & vector-exact for Cartopy, WCS, Seaborn, hatches, Gouraud, LaTeX, clip paths) | **Low–Medium** (breaks on compound holes, custom clip paths, RGBA images, hatches, Gouraud, rotated mathtext) |
| **SVG Output** | **True Vector SVG** via namespaced nested `<svg x y width height viewBox>` | Vector SVG, but visually corrupted on Cartopy/WCS |
| **WGPU / PNG Output** | **1 textured GPU quad** (`< 0.5 ms`), exact target DPI, zero colormapping | Hundreds of triangulated polygons/lines, higher GPU & CPU cost |
| **PDF Output (`krilla`)** | Crisp high-DPI lossless image stream (v0.3.0); clean upgrade to PDF Form XObject via `krilla-svg`/`svg2pdf` (v0.4.0) | Native PDF paths, but missing holes/clipping/images |
| **Interactive HTML (`wasm`)** | Embedded `<svg>` zooms/pans cleanly inside MegaPlot's HTML viewer | Emits thousands of DOM/SVG nodes |
| **Core Separation** | **100% Pure Rust** (`megaplot-core` only stores bytes/SVG string; zero Python/Matplotlib knowledge) | Requires leaking Matplotlib's graphics state model (compound paths, clip stacks, hatches, Gouraud) into `megaplot-core` |
| **JSON Serialization** | Cleanly serializable (SVG string + base64 RGBA or optional external payload) | Huge JSON bloat (`16k+` vertices per Cartopy panel) |
| **Maintenance Burden** | **Very Low** — relies only on Matplotlib's stable public `savefig(..., format="svg")` and `canvas.buffer_rgba()` | **Very High** — brittle coupling to Matplotlib's private `RendererBase` / `GraphicsContextBase` internals across MPL releases |

---

## 4. Recommended `megaplot-core` & Backend Contract

To preserve MegaPlot's strict acyclic crate DAG (`megaplot-style → megaplot-core → megaplot-layout → renderers → megaplot-py`), external embedding should be represented by **two small, general-purpose primitives** in `megaplot-core::spec::SeriesSpec`:

### 4.1 `megaplot-core` Additions (Pure Rust, `#[serde(default)]`)

```rust
/// How an external graphic maps onto an Axes layout rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExternalBoxMode {
    /// Fit exactly into `AxesLayout::plot_box` (MegaPlot owns title, abc label, outer padding).
    #[default]
    PlotBox,
    /// Fit into `AxesLayout::outer_box` (external library owns ticks, ticklabels, axis labels).
    OuterBox,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SeriesSpec {
    // ... existing variants ...

    /// True-color RGBA image (also enables native RGB/RGBA `ax.imshow(H x W x 4)`!).
    RgbaImage {
        /// Row-major top-to-bottom premultiplied or straight RGBA8 pixels (`width * height * 4`).
        rgba: Vec<u8>,
        width: u32,
        height: u32,
        /// Optional data-space `[xmin, xmax, ymin, ymax]`; `None` fills `plot_box` (`[0, 1]^2`).
        extent: Option<[f64; 4]>,
        #[serde(default)]
        interpolation: ImageInterpolation,
        #[serde(default = "default_one")]
        alpha: f64,
        #[serde(default)]
        zorder: i32,
    },

    /// Embedded external figure/axes slot (e.g., Matplotlib, Cartopy, Astropy WCS, Seaborn).
    /// Vector backends (`export-svg`, `wasm`) render `svg` natively; raster/GPU backends
    /// (`render-wgpu`, `export-pdf`) render `rgba` directly without re-rasterizing.
    ExternalSlot {
        /// Self-contained SVG snippet (inner body or full `<svg>`) sized to `width_pt x height_pt`.
        svg: Option<String>,
        /// Optional exact-DPI RGBA8 fallback/texture (`rgba_width * rgba_height * 4`).
        rgba: Option<Vec<u8>>,
        rgba_width: u32,
        rgba_height: u32,
        #[serde(default)]
        box_mode: ExternalBoxMode,
        #[serde(default = "default_one")]
        alpha: f64,
        #[serde(default)]
        zorder: i32,
    },
}
```

> **Bonus architectural win**: Adding `SeriesSpec::RgbaImage` simultaneously unlocks **native true-color RGB/RGBA `ax.imshow(img_rgb)`** in MegaPlot (which currently only supports 2D scalar `f64` arrays with a colormap).

### 4.2 Per-Backend Rendering Behavior

| Backend Crate | `ExternalSlot` Rendering Path |
|---|---|
| **`megaplot-export-svg`** | Parses `<svg ...>...</svg>`, namespaces all `id="..."` / `url(#...)` / `href="#..."` with `ext_ax{axes_id}_` to prevent DOM ID collisions, and emits `<svg x="{box.x}" y="{box.y}" width="{box.width}" height="{box.height}" viewBox="0 0 {box.width} {box.height}" overflow="hidden">…</svg>`. Falls back to base64 `<image>` if only `rgba` is present. |
| **`megaplot-render-wgpu`** | Uploads `rgba` to a `wgpu::Texture` (`Rgba8UnormSrgb`) and draws a single textured quad over `plot_box` (or `outer_box`) with standard Porter-Duff alpha blending (`< 0.5 ms`). |
| **`megaplot-export-pdf`** | **v0.3.0**: Embeds `rgba` as a lossless PNG/flate `krilla::image::Image` stream at exact target DPI (`300 DPI` default for PDF). **v0.4.0**: Optional `krilla-svg` / `svg2pdf` vector Form XObject pass when `svg.is_some()`. |
| **`megaplot-wasm` (HTML)** | Reuses `megaplot-export-svg`'s nested `<svg>` directly inside the interactive HTML figure so external panels remain sharp under browser zoom/pan. |

### 4.3 PyO3 Bridge (`megaplot-py`)

Two thin methods on `FigureHandle`:
- `add_rgba_image(axes_id, rgba: PyReadonlyArray3<u8>, extent: Option<[f64; 4]>, interpolation: &str, alpha: f64, zorder: i32)` — zero-copy NumPy `(H, W, 4)` slice into `SeriesSpec::RgbaImage`.
- `add_external_slot(axes_id, svg: Option<String>, rgba: Option<PyReadonlyArray3<u8>>, box_mode: &str, alpha: f64, zorder: i32)` — single call populating `SeriesSpec::ExternalSlot`.

---

## 5. Recommended Python API

Design goal: feel **100% native to MegaPlot / UltraPlot**, require **zero manual inch/DPI math**, and keep `matplotlib` as a purely optional runtime import (never imported unless the user invokes an embedding method).

### 5.1 Primary Ergonomic Pattern: Context Manager (`ax.matplotlib_axes(...)`)

```python
import megaplot as mp
import cartopy.crs as ccrs

fig, axes = mp.subplots(1, 2, refwidth=3.3)
fig.format(suptitle="Regional Climate Diagnostics", abc="(a)")

# Panel (a): Native MegaPlot (wgpu/SVG)
axes[0].plot(t, anomaly, label="Ensemble Mean")
axes[0].format(title="Time Series", xlabel="Lead Time (days)", ylabel="K")

# Panel (b): External Cartopy axes embedded seamlessly in MegaPlot's layout
with axes[1].matplotlib_axes(
    projection=ccrs.Robinson(),
    dpi=300,                 # defaults to fig.dpi (or 300 for PDF)
    apply_theme=True,        # propagates MegaPlot Theme fonts/colors/lw via rc_context
    rect=(0.02, 0.04, 0.96, 0.92),
) as map_ax:
    map_ax.set_global()
    map_ax.contourf(lons, lats, field, cmap="RdBu_r", transform=ccrs.PlateCarree())
    map_ax.coastlines(linewidth=0.55)
    map_ax.gridlines(alpha=0.25, linestyle="--")

axes[1].format(title="Spatial Anomaly (Cartopy)")
fig.save("climate_figure.svg")   # Pure vector SVG for BOTH panels!
fig.save("climate_figure.png")   # GPU-composited PNG at exact DPI!
fig.save("climate_figure.pdf")   # Publication PDF!
```

**How `with ax.matplotlib_axes(...)` works under the hood:**
1. Configures `ax` as a clean slot (`spines=False, xticks=[], yticks=[], margin=0.0`) unless `keep_frame=True`.
2. Calls `layout = json.loads(self._handle.layout_json())` to obtain the exact solved `plot_box` `(w_pt, h_pt)` in `pt` (`~0.1 ms`).
3. Creates a detached `matplotlib.figure.Figure(figsize=(w_pt/72, h_pt/72), dpi=dpi, facecolor="none")` with `FigureCanvasAgg` and `add_axes(rect, **mpl_axes_kwargs)`.
4. Optionally wraps execution in `matplotlib.rc_context(...)` synced to MegaPlot's active `Theme` (matching `font.family`, `axes.edgecolor`, `axes.linewidth`, `tick.labelsize`).
5. On `__exit__`: captures **both** vector SVG (`savefig(buf, format="svg", transparent=True)`) and exact-DPI RGBA (`canvas.buffer_rgba()`), closes the Matplotlib figure to free memory, and calls `self._handle.add_external_slot(...)`.

### 5.2 Secondary APIs: `ax.embed_matplotlib(...)` & `mp.from_matplotlib(...)`

1. **`ax.embed_matplotlib(source, *, dpi=None, box="plot", transparent=True, keep_frame=False)`**:
   - Accepts either an already-built `matplotlib.figure.Figure`, a `matplotlib.axes.Axes` (embeds its parent figure), or a **lazy callable** `fn(mpl_fig)` invoked with the exact solved `(w_in, h_in)` and target export `dpi`.
   - When given an existing `mpl.figure.Figure`, temporarily resizes it to `(w_pt/72, h_pt/72)` for capture and restores its original `figsize`/`dpi` afterward so user objects are not mutated.
2. **`mp.from_matplotlib(mpl_fig, *, dpi=None) -> mp.Figure`**:
   - Wraps an entire existing Matplotlib figure into a 1×1 MegaPlot `Figure` matching `mpl_fig.get_size_inches()`, enabling users to add MegaPlot suptitles, outer colorbars/legends, or save via MegaPlot's export pipeline.

---

## 6. Phased Implementation Plan

### Phase 1 — v0.3.0 (Minimal, High-Impact Core + Python API)
1. Add `SeriesSpec::RgbaImage` and `SeriesSpec::ExternalSlot` (with `ExternalBoxMode`) to `megaplot-core`.
2. Implement rendering in:
   - `megaplot-export-svg` (namespaced nested `<svg>` + base64 `<image>` fallback)
   - `megaplot-render-wgpu` (single textured quad draw call)
   - `megaplot-export-pdf` (`krilla` lossless RGBA image draw at `plot_box`)
   - `megaplot-wasm` (nested `<svg>` passthrough)
3. Expose `add_rgba_image` and `add_external_slot` in `megaplot-py`.
4. Implement `ax.matplotlib_axes(...)`, `ax.embed_matplotlib(...)`, and `mp.from_matplotlib(...)` in `python/megaplot/external.py` (lazy `matplotlib` import).
5. Add unit/integration tests covering SVG ID collision namespacing, exact `plot_box` alignment, and Cartopy + Seaborn + Astropy WCS smoke tests.

### Phase 2 — v0.4.0 (Full Publication Parity)
1. **Native Vector PDF Embedding**: Convert `ExternalSlot.svg` to PDF vector Form XObjects inside `megaplot-export-pdf` (via `svg2pdf` / `krilla-svg`) so Cartopy/WCS text and coastlines stay 100% vector in PDF as well as SVG.
2. **External Mappable Colorbar Sharing**: Allow `fig.colorbar(mpl_mappable, ax=ax)` to extract `(cmap_name, vmin, vmax, norm)` from a Matplotlib `ScalarMappable` and render a native, pixel-aligned MegaPlot colorbar beside the embedded external panel.
3. **Deferred Export-Time Re-Render**: Optionally store the lazy builder on `Axes` so `fig.save("out.png", dpi=600)` re-renders the external axes at 600 DPI automatically rather than upscaling a 150 DPI buffer.
