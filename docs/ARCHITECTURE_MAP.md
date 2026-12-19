# MegaPlot Architecture & Design Map (`v0.2.0`)

MegaPlot is structured as a **5-layer strict acyclic dependency DAG** with a pure-Rust scene graph and layout engine at its center, feeding a swappable `RenderBackend` trait.

- **Static Vector Diagram**: [`docs/architecture_map.svg`](./architecture_map.svg)
- **Interactive Embeddable Explorer**: [`docs/architecture_map.html`](./architecture_map.html)

---

## 1. Architecture Flowchart (Mermaid)

```mermaid
flowchart TB
    subgraph L4["L4 · Frontends"]
        PY["megaplot-py + python/megaplot<br/>PyO3 + Zero-Copy NumPy + Matplotlib/UltraPlot API"]
        RUST["megaplot (v0.3+ Planned)<br/>Idiomatic Native Rust API"]
        FFI["megaplot-ffi (v0.3+ Planned)<br/>Julia C ABI / MegaPlot.jl"]
    end

    subgraph L3["L3 · Swappable RenderBackend Trait"]
        WGPU["megaplot-render-wgpu<br/>wgpu-fast 0.73ms / 3.11ms 10k scatter / 4x MSAA"]
        SVG["megaplot-export-svg<br/>1.63ms Vector SVG"]
        PDF["megaplot-export-pdf<br/>4.05ms krilla PDF"]
        TYPST["megaplot-export-typst<br/>Typst LaTeX Math (.typ/.pdf/.svg/.png)"]
        WASM["megaplot-wasm<br/>WASM32 + Zero-JS Interactive HTML"]
        WIN["megaplot-window (v0.3+ Planned)<br/>Zed gpui 120 FPS Viewer"]
    end

    subgraph L2["L2 · Deterministic Layout"]
        LAYOUT["megaplot-layout<br/>Single-Pass pt Solver · Shared Ticks · Spanning Guides · twinx/panel · Polar/Geo/3D"]
    end

    subgraph L1["L1 · Core + Geo"]
        CORE["megaplot-core<br/>FigureSpec JSON · 20 Series · ColorNorm · Scales/Ticks · Stats · Camera3D"]
        GEO["megaplot-geo (L0.5)<br/>6 Map Projections · Coastlines · Graticules · 3D Globe"]
    end

    subgraph L0["L0 · Style"]
        STYLE["megaplot-style<br/>UltraPlot 2.7 Theme · 17 Colormaps · 9 Cycles · Mathtext · Text Metrics"]
    end

    PY --> WGPU
    PY --> SVG
    PY --> PDF
    PY --> TYPST
    PY --> WASM
    RUST -.-> L3
    FFI -.-> L3

    WGPU --> LAYOUT
    SVG --> LAYOUT
    PDF --> LAYOUT
    TYPST --> LAYOUT
    TYPST --> SVG
    WASM --> LAYOUT
    WASM --> SVG
    WIN -.-> WGPU
    WIN -.-> LAYOUT

    LAYOUT --> CORE
    LAYOUT --> GEO
    CORE --> GEO
    CORE --> STYLE
    GEO -.-> STYLE
```

---

## 2. Workspace Crates (10 Implemented + 3 Planned)

| Layer | Crate | Status | Path | Internal Dependencies | Responsibility & Highlights |
|---|---|---|---|---|---|
| **L0** | `megaplot-style` | Implemented | `crates/megaplot-style` | *(none)* | UltraPlot 2.7 visual defaults (`ultraplot`, `dark`, `publication`), 17 perceptual colormaps (`Fire`, `BuRd`, `Viridis`, … + `_r`), 9 color cycles (`nature_minimal`, `colorblind10`, …), `$...$` Unicode mathtext, `pt`/`in`/`em`/`px` helpers, deterministic text metrics. |
| **L0.5 / L1** | `megaplot-geo` | Implemented | `crates/megaplot-geo` | *(none)* | Pure-Rust map projections (`PlateCarree`, `Mercator`, `Robinson`, `Mollweide`, `Orthographic`, `EqualEarth`), bundled Natural Earth coastlines, graticules, and 3D globe geometry—zero Cartopy/GEOS/PROJ dependencies. |
| **L1** | `megaplot-core` | Implemented | `crates/megaplot-core` | `megaplot-style`, `megaplot-geo` | Typed JSON scene graph (`FigureSpec`), 20 `SeriesSpec` variants (2D/3D/Polar/Geo/Globe), `ColorNorm` (`Linear`, `Log`, `TwoSlope`, `Boundary`), scales/ticks, stats (`KDE`, contours, hexbin, streamlines), `Camera3D`, `RenderBackend` trait. |
| **L2** | `megaplot-layout` | Implemented | `crates/megaplot-layout` | `megaplot-style`, `megaplot-geo`, `megaplot-core` | Deterministic single-pass `pt` solver (`1 in = 72 pt`, top-left origin): shared ticks & auto-hiding, spanning labels/guides, `twinx`/`twiny`, marginal `panel()` axes, Polar/Geo/3D bounds, zero renderer callbacks. |
| **L3** | `megaplot-render-wgpu` | Implemented | `crates/megaplot-render-wgpu` | `megaplot-style`, `megaplot-geo`, `megaplot-core`, `megaplot-layout` | Swappable `WgpuFastBackend` (`0.73 ms` 100k line via screen-space min/max decimation + 1× SDF markers, `3.11 ms` 10k scatter PNG) & `WgpuQualityBackend` (4× MSAA), `Depth32Float` HW Z-buffer for 3D/Globe, zero-copy `to_rgba()` + PNG export. |
| **L3** | `megaplot-export-svg` | Implemented | `crates/megaplot-export-svg` | `megaplot-style`, `megaplot-geo`, `megaplot-core`, `megaplot-layout` | `SvgBackend` producing pure vector SVG directly in typographic `pt` (`1.63 ms` for 2×2 grid, 167× faster than Matplotlib). |
| **L3** | `megaplot-export-pdf` | Implemented | `crates/megaplot-export-pdf` | `megaplot-style`, `megaplot-geo`, `megaplot-core`, `megaplot-layout` | `PdfBackend` built on `krilla` + `fontdb` with embedded fonts and press-ready vector output (`4.05 ms` for 2×2 grid, 74× faster than Matplotlib). |
| **L3** | `megaplot-export-typst` | Implemented | `crates/megaplot-export-typst` | `megaplot-style`, `megaplot-geo`, `megaplot-core`, `megaplot-layout`, `megaplot-export-svg` | `TypstBackend` with real LaTeX-to-Typst stacked math (`\frac`, `\int`, `\sum`), document-matched fonts, and `.typ`/`.pdf`/`.svg`/`.png` compilation. |
| **L3** | `megaplot-wasm` | Implemented | `crates/megaplot-wasm` | `megaplot-style`, `megaplot-geo`, `megaplot-core`, `megaplot-layout`, `megaplot-export-svg` | `HtmlBackend` + `wasm_bindgen` browser targets producing standalone single-file HTML5 with hover tooltips, pan/zoom, legend toggles, and 3D/Globe orbit with **0 external JS** dependencies. |
| **L4** | `megaplot-py` | Implemented | `crates/megaplot-py` (+ `python/megaplot`) | `L0`–`L3` crates | PyO3 native extension (`_megaplot`) with zero-copy NumPy (`PyReadonlyArray1`/`2`), Matplotlib + UltraPlot Python API (`mp.subplots`, `ax.format`, `data=/hue=`), backend switching (`mp.set_backend`), and Jupyter `_repr_*_`. |
| **L3** | `megaplot-window` | Planned (`v0.3+`) | `crates/megaplot-window` | `L0`–`L2`, `megaplot-render-wgpu` | Zed's standalone `gpui` 120 FPS live desktop viewer (Metal/Vulkan/DX12, native toolbars/inspectors) for `fig.show()` reusing `SceneCache`. |
| **L4** | `megaplot` | Planned (`v0.3+`) | `crates/megaplot` | `L0`–`L3` crates | Idiomatic native Rust plotting API sharing the exact same pure-Rust engine. |
| **L4** | `megaplot-ffi` | Planned (`v0.3+`) | `crates/megaplot-ffi` | `L0`–`L3` crates | C ABI bridge powering Julia bindings (`MegaPlot.jl`) and external native callers. |

---

## 3. Website Embed Snippets

### Interactive Explorer (`<iframe>`)

Drop [`docs/architecture_map.html`](./architecture_map.html) directly into a documentation page or website hero section (zero external scripts or stylesheets required):

```html
<iframe
  src="/docs/architecture_map.html"
  title="MegaPlot v0.2.0 Interactive Architecture Map"
  style="width: 100%; max-width: 1160px; height: 860px; border: 0; border-radius: 10px; overflow: hidden;"
  loading="lazy"
></iframe>
```

### Static Vector Diagram (`<img>` / `<picture>`)

Embed [`docs/architecture_map.svg`](./architecture_map.svg) as a crisp, resolution-independent vector graphic:

```html
<figure style="margin: 0 auto; max-width: 1120px;">
  <img
    src="/docs/architecture_map.svg"
    alt="MegaPlot v0.2.0 5-layer architecture and crate dependency DAG"
    width="1120"
    height="680"
    style="width: 100%; height: auto; display: block;"
  />
</figure>
```
