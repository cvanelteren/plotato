# MegaPlot Architecture & Crate Contracts

This document is the authoritative contract for all crates in the MegaPlot workspace. Every crate and subagent must strictly conform to the coordinate systems, units, UltraPlot defaults, and public API boundaries defined here.

## 1. Crate Hierarchy (Strict Acyclic DAG)

```text
L0: megaplot-style          (no internal deps)
L1: megaplot-core           (depends on: megaplot-style)
L2: megaplot-layout         (depends on: megaplot-style, megaplot-core)
L3: megaplot-export-svg     (depends on: megaplot-style, megaplot-core, megaplot-layout)
    megaplot-export-pdf     (depends on: megaplot-style, megaplot-core, megaplot-layout)
    megaplot-render-wgpu    (depends on: megaplot-style, megaplot-core, megaplot-layout)
    megaplot-wasm           (depends on: megaplot-style, megaplot-core, megaplot-layout, megaplot-export-svg)
L4: megaplot-py             (depends on: style, core, layout, export-svg, export-pdf, render-wgpu, wasm)
    python/megaplot         (thin ergonomic Python package wrapping `_megaplot`)
```

`megaplot-style`, `megaplot-core`, and `megaplot-layout` are 100% pure Rust with no Python, GPU, or JS dependencies so native Rust and future Julia (`megaplot-ffi`) frontends share the exact same engine.

## 2. Units & Coordinate Conventions

- **Canonical Layout Unit**: Typographic **points (`pt`)**, where `1 inch = 72.0 pt`.
  - Conversion helpers in `megaplot-style`: `inches_to_pt(v) = v * 72.0`, `pt_to_inches(v) = v / 72.0`, `em_to_pt(em, fontsize_pt) = em * fontsize_pt`, `pt_to_px(pt, dpi) = pt * dpi / 72.0`.
- **Canvas Coordinate System** (`LayoutResult`, SVG, PDF, GPU viewport):
  - Origin `(0.0, 0.0)` is **top-left** of the figure.
  - `+x` goes right, `+y` goes **down**.
  - Every rectangle is `Rect { x, y, width, height }` in `pt` (`x >= 0, y >= 0, width >= 0, height >= 0`).
- **Data-to-Canvas Mapping** (2D axes):
  - Normalized axis coordinate `t_x in [0, 1]` maps to `plot_box.x + t_x * plot_box.width`.
  - Normalized axis coordinate `t_y in [0, 1]` maps to `plot_box.y + (1.0 - t_y) * plot_box.height` (data `+y` points upward unless `invert_y = true`).
  - If `invert_x = true`, `t_x` is replaced by `1.0 - t_x`; if `invert_y = true`, `t_y` is replaced by `1.0 - t_y`.
- **3D Coordinate System** (`AxesProjection::ThreeD`):
  - Right-handed world space normalized to `[-0.5, 0.5]^3` cube inside the axes volume, projected by `Camera3D` (elevation, azimuth, roll, perspective/orthographic) into clip space and mapped to the axes `plot_box` with true hardware depth buffer in `wgpu` (`[0, 1]` depth range).

## 3. Exact UltraPlot 2.7 Visual Defaults (`Theme::ultraplot()`)

Captured directly from UltraPlot 2.7:

| Property | Value |
|---|---|
| `figure.facecolor` | `#FFFFFF` |
| `axes.facecolor` | `#FFFFFF` |
| `axes.edgecolor` | `#22252A` |
| `axes.linewidth` | `0.7 pt` |
| `axes.spines` | `left: true, bottom: true, top: false, right: false` |
| `axes.grid` | `false` by default (when enabled: `#000000`, `alpha = 0.10`, `linewidth = 0.7 pt`, solid) |
| `axes.xmargin` / `ymargin` | `0.05` (5% data padding) |
| `font.family` | `["Helvetica", "Arial", "DejaVu Sans", "sans-serif"]` |
| `fontsize` (base) | `8.8 pt` |
| `axes.titlesize` | `9.2 pt`, weight `Normal`, `titlepad = 5.0 pt`, color `#000000` |
| `axes.labelsize` | `9.2 pt`, `labelpad = 4.0 pt`, color `#22252A` |
| `tick.labelsize` | `8.0 pt`, color `#22252A` |
| `tick.major` | `size = 3.0 pt`, `width = 0.7 pt`, `pad = 2.0 pt`, direction `Out` |
| `tick.minor` | `size = 1.5 pt`, `width = 0.56 pt`, visible `false` by default |
| `legend.fontsize` | `7.8 pt`, `frameon = false`, `framealpha = 0.8`, `edgecolor = #22252A`, `facecolor = #FFFFFF` |
| `suptitle` | `size = 10.56 pt` (1.2x base), weight `Bold`, `pad = 5.0 pt` |
| `abc` | `size = 10.0 pt`, weight `Bold`, loc `Left` |
| `lines.linewidth` | `1.45 pt` |
| `lines.markersize` | `4.0 pt` (radius `2.0 pt` for circles, diameter `4.0 pt`) |
| `patch.linewidth` | `0.6 pt`, `patch.edgecolor = #22252A` |
| `subplots.refwidth` | `2.7 in` (`194.4 pt`) |
| `subplots.innerpad` | `1.0 em` (`8.8 pt`) |
| `subplots.outerpad` | `0.5 em` (`4.4 pt`) |
| `subplots.panelpad` | `0.5 em` (`4.4 pt`) |
| `subplots.panelwidth` | `0.5 in` (`36.0 pt`) |
| `colorbar.width` | `0.2 in` (`14.4 pt`), `length = 1.0`, `frameon = true` |
| `subplots.share` | `ShareMode::Auto` (shared ticks/labels hidden on interior subplots) |
| `subplots.span` | `true` (spanning x/y labels across rows/cols when labels match) |
| Default color cycle | `nature_minimal`: `["#2b5b84", "#c85a32", "#2a7b76", "#d4a03c", "#7e5a82", "#7a8288"]` |
| Default sequential cmap | `Fire` |
| Default diverging cmap | `BuRd` |
| Default cyclic cmap | `twilight` |
| Default qualitative cycle | `colorblind10` |

## 4. Public API Contracts by Crate

### L0: `megaplot-style`
- `Color { r: f32, g: f32, b: f32, a: f32 }` (sRGB `[0.0, 1.0]`), `from_hex`, `from_rgba8`, `to_hex`, `to_svg_rgb`, `to_rgba8`, `with_alpha`, `lerp`, named color parser (`parse_color`).
- `Colormap`: 256-entry perceptual LUT + linear interpolation `sample(t: f64) -> Color`, `reversed()`, built-in lookup `Colormap::by_name(name)` supporting case-insensitive names and `_r` suffix:
  - Sequential: `Fire`, `Ice`, `Dusk`, `Glacial`, `Viridis`, `Plasma`, `Inferno`, `Magma`, `Cividis`, `Blues`, `Reds`, `Greys`
  - Diverging: `BuRd`, `IceFire`, `RdBu`, `CoolWarm`
  - Cyclic: `twilight`
- `ColorCycle`: named cycles (`nature_minimal`, `colorblind10`, `default`, `538`, `ggplot`, `bmh`, `Set2`, `Dark2`, `okabe_ito`), `color_at(idx: usize) -> Color`.
- `LineStyle` (`Solid`, `Dashed`, `Dotted`, `DashDot`, `None`) with `dash_array(linewidth) -> Vec<f64>`.
- `MarkerShape` (`None`, `Circle`, `Square`, `TriangleUp`, `TriangleDown`, `Diamond`, `Plus`, `Cross`, `Star`, `Hexagon`).
- `FontWeight` (`Normal`, `Medium`, `Bold`), `TextAlign` (`Left`, `Center`, `Right`), `TickDirection` (`Out`, `In`, `InOut`).
- `Theme`: full struct matching UltraPlot 2.7 defaults (`Theme::ultraplot()`, `Theme::dark()`, `Theme::publication()`).
- Text width/height estimator `estimate_text_size(text: &str, font_size_pt: f64, bold: bool) -> (f64, f64)` calibrated for Helvetica/DejaVu Sans so layout is deterministic without requiring a GPU/window.

### L1: `megaplot-core`
- `FigureSpec`: `theme: Theme`, `size_in: Option<(f64, f64)>`, `dpi: f64`, `grid: GridSpec`, `axes: Vec<AxesSpec>`, `guides: Vec<GuideSpec>`, `suptitle: Option<String>`, `abc: Option<AbcConfig>`.
- `GridSpec`: `nrows: usize`, `ncols: usize`, `width_ratios: Vec<f64>`, `height_ratios: Vec<f64>`, `ref_width_in: f64`, `ref_aspect: f64`, `share_x: ShareMode`, `share_y: ShareMode`, `span_x: bool`, `span_y: bool`, `inner_pad_pt: f64`, `outer_pad_pt: f64`.
- `AxesSpec`: `id: usize`, `cell: GridCell { row, col, rowspan, colspan }`, `projection: AxesProjection` (`Cartesian2D` | `ThreeD(Camera3D)`), `config: AxesConfig`, `series: Vec<SeriesSpec>`, `annotations: Vec<AnnotationSpec>`, `panels: Vec<PanelSpec>`.
- `AxesConfig`: title, xlabel, ylabel, zlabel, xlim, ylim, zlim, xscale, yscale, zscale, invert_x, invert_y, aspect, grid_x, grid_y, minor_ticks_x, minor_ticks_y, spines (left/right/top/bottom), xticks/yticks overrides, tick_rotation_x, facecolor, margin_x, margin_y, cycle override.
- `SeriesSpec` enum (all 2D + 3D scientific series):
  - `Line` (`x, y, label, color, linewidth, linestyle, marker, markersize, alpha, step, zorder`)
  - `Scatter` (`x, y, sizes, color, c_values, colormap, vmin, vmax, marker, edgecolor, edgewidth, alpha, label, zorder`)
  - `Bar` (`positions, heights, bottoms, width, horizontal, color, edgecolor, edgewidth, alpha, label, category_labels, zorder`)
  - `Histogram` (`values, bins, density, cumulative, horizontal, color, edgecolor, alpha, label, zorder`)
  - `BoxPlot` (`groups: Vec<BoxGroupData>, positions, width, horizontal, show_fliers, show_means, color, edgecolor, alpha, label, zorder`)
  - `ViolinPlot` (`groups: Vec<ViolinGroupData>, positions, width, horizontal, show_box, show_median, color, edgecolor, alpha, zorder`)
  - `FillBetween` (`x, y1, y2, color, alpha, edgecolor, edgewidth, label, zorder`)
  - `ErrorBar` (`x, y, xerr, yerr, color, linewidth, capsize, marker, markersize, label, zorder`)
  - `Image` (`data: Vec<f64>, nrows, ncols, extent: Option<[f64; 4]>, colormap, vmin, vmax, origin_lower, interpolation, alpha, label, zorder`)
  - `QuadMesh` (`x_edges, y_edges, z, nrows, ncols, colormap, vmin, vmax, alpha, label, zorder`)
  - `Contour` (`x, y, z, nrows, ncols, levels, filled, colormap, vmin, vmax, linewidths, colors, alpha, label, zorder`)
  - `Quiver` (`x, y, u, v, color, scale, linewidth, head_length, head_width, alpha, label, zorder`)
  - `Surface3D` (`x, y, z, nrows, ncols, colormap, vmin, vmax, wireframe, alpha, label`)
  - `Scatter3D` (`x, y, z, sizes, color, c_values, colormap, vmin, vmax, alpha, label`)
  - `Line3D` (`x, y, z, color, linewidth, alpha, label`)
  - `Mesh3D` (`vertices: Vec<[f64; 3]>, indices: Vec<[u32; 3]>, vertex_colors: Option<Vec<Color>>, face_color, colormap, alpha, label`)
- `GuideSpec`:
  - `Colorbar` (`target: GuideTarget`, `side: Side`, `colormap`, `vmin`, `vmax`, `label`, `ticks`, `width_pt`, `pad_pt`, `extend`)
  - `Legend` (`target: GuideTarget`, `loc: LegendLocation`, `entries: Vec<LegendEntry>`, `title`, `ncols`, `frameon`, `fontsize`)
  - `GuideTarget`: `Axes(usize)` | `Figure` | `GridSpan { row_start, row_end, col_start, col_end }`.
- `ScaleKind`: `Linear`, `Log { base: f64 }`, `Symlog { linthresh: f64, base: f64 }`, `Categorical(Vec<String>)`, `DateTime`.
- `TickResult` / `compute_ticks(min, max, scale, target_count)` + `format_tick(val, scale, step)`.
- `stats` module: `compute_histogram`, `compute_box_stats`, `compute_kde`, `compute_contours` (marching squares returning polylines / filled polygons), `compute_dodged_offsets(n_groups, total_width)`.
- `camera` module: `Camera3D` with `view_matrix()`, `proj_matrix(aspect)`, `view_proj(aspect)`, `project_point(p, bounds, viewport)`.

### L2: `megaplot-layout`
- Entry point: `solve_layout(spec: &FigureSpec) -> Result<LayoutResult, LayoutError>`.
- Pure, deterministic, single-pass geometric solver (no renderer callbacks):
  1. Resolves effective data limits `(xlim, ylim, zlim)` for each axes (auto-computed from series + 5% UltraPlot margins, then synchronized across shared x/y groups).
  2. Computes major/minor ticks and tick labels for each axes, automatically hiding tick labels on interior shared axes (`ShareMode::Auto` / `All` / `Row` / `Col`).
  3. Detects spanning x-labels (shared across columns on bottom row) and spanning y-labels (shared across rows on left column) when `grid.span_x / span_y` is true.
  4. Reserves exact margins for ticks, axis labels, titles, abc labels, suptitle, inner/outer colorbars, and outer/spanning legends so NOTHING overlaps.
  5. Outputs `LayoutResult`:
     - `figure_width_pt`, `figure_height_pt`, `dpi`
     - `suptitle: Option<PositionedText>`
     - `axes: Vec<AxesLayout>` (each with `axes_id`, `plot_box: Rect`, `outer_box: Rect`, `x_bounds`, `y_bounds`, `z_bounds`, `x_ticks`, `y_ticks`, `show_x_ticklabels`, `show_y_ticklabels`, `title: Option<PositionedText>`, `abc_label: Option<PositionedText>`, `xlabel: Option<PositionedText>`, `ylabel: Option<PositionedText>`)
     - `span_labels: Vec<PositionedText>`
     - `colorbars: Vec<ColorbarLayout>` (exact bar rect, ticks, label, colormap, vmin/vmax)
     - `legends: Vec<LegendLayout>` (exact box rect, columns, positioned entries with swatch + label).

### L3: Renderers & Exporters
- `megaplot-export-svg`: `render_svg(spec: &FigureSpec) -> Result<String, SvgError>` and `render_svg_with_layout(spec: &FigureSpec, layout: &LayoutResult) -> Result<String, SvgError>`.
- `megaplot-export-pdf`: `render_pdf(spec: &FigureSpec) -> Result<Vec<u8>, PdfError>` using `krilla`.
- `megaplot-render-wgpu`: `render_rgba(spec: &FigureSpec, dpi: f64) -> Result<RgbaImage, WgpuError>` and `render_png(spec: &FigureSpec, dpi: f64) -> Result<Vec<u8>, WgpuError>` using `wgpu` with hardware depth buffer for 3D and instanced GPU rendering for 2D.
- `megaplot-wasm`: `render_interactive_html(spec: &FigureSpec) -> Result<String, WasmError>` (self-contained single-file HTML with interactive hover tooltips, zoom/pan, legend toggle, and 3D orbit canvas with ZERO external JS/D3 dependencies) plus `wasm_bindgen` entrypoints when compiled for `wasm32`.

### L4: `megaplot-py` & `python/megaplot`
- Native PyO3 module `megaplot._megaplot` with zero-copy NumPy slice extraction (`numpy::PyReadonlyArray1`, `PyReadonlyArray2`) for `f64`/`f32`/`i64` arrays.
- Ergonomic Python API in `python/megaplot/`:
  - `mp.subplots(nrows=1, ncols=1, ...)` -> `(Figure, Axes | AxesGrid)`
  - `ax.plot`, `scatter`, `bar`, `barh`, `hist`, `boxplot`, `violinplot`, `fill_between`, `errorbar`, `imshow`, `pcolormesh`, `contour`, `contourf`, `quiver`
  - 3D (`projection="3d"`): `ax.plot_surface`, `scatter3d`, `line3d`, `mesh3d`, `view_init`
  - Data-aware `data=df, x=..., y=..., hue=...` dodged grouping for `bar`, `boxplot`, `violinplot`, `hist`, `plot`, `scatter` (supporting pandas, polars, dict, NumPy)
  - Both UltraPlot `ax.format(...)` AND Matplotlib setters (`set_title`, `set_xlabel`, `set_ylabel`, `set_xlim`, `set_ylim`, `set_xscale`, `set_yscale`, `grid`, `legend`, `colorbar`)
  - Figure-level outer/spanning `fig.colorbar(...)`, `fig.legend(...)`, `fig.suptitle(...)`, `fig.format(...)`
  - Export: `fig.save(path)` (auto-dispatches `.svg`, `.pdf`, `.png`, `.html`, `.json`), `fig.to_svg()`, `fig.to_pdf()`, `fig.to_png()`, `fig.to_html()`, `fig.to_json()`, plus Jupyter `_repr_svg_()` and `_repr_html_()`.

---

## 5. v0.2.0 Contract Extensions (Parity, Geo/Globe & Swappable GPU Backend)

### L0: `megaplot-style::mathtext`
- `pub fn format_mathtext(input: &str) -> String`: converts `$...$` scientific TeX expressions (Greek letters `\alpha`..`\Omega`, operators `\pm`, `\times`, `\cdot`, `\le`, `\ge`, `\neq`, `\approx`, `\infty`, `\degree`, `\rightarrow`, superscripts `^2`, `^{-3}`, subscripts `_0`, `_{max}`) into crisp Unicode runs rendered identically across SVG, PDF, and GPU.

### L0.5: `megaplot-geo` (Pure-Rust Maps & 3D Globes)
- `GeoProjection`: `PlateCarree`, `Mercator`, `Robinson`, `Mollweide`, `Orthographic { center_lon: f64, center_lat: f64 }`, `EqualEarth`.
- `project_lonlat(lon_deg: f64, lat_deg: f64, proj: GeoProjection) -> Option<[f64; 2]>`.
- `projection_bounds(proj: GeoProjection) -> (f64, f64, f64, f64)` (`(xmin, xmax, ymin, ymax)`).
- `projection_boundary(proj: GeoProjection) -> Vec<[f64; 2]>`.
- `graticule_lines(proj: GeoProjection, lon_step_deg: f64, lat_step_deg: f64) -> Vec<Vec<[f64; 2]>>`.
- `world_coastlines() -> &'static [&'static [(f64, f64)]]` (bundled simplified Natural Earth polygons in `(lon_deg, lat_deg)`).
- `lonlat_to_sphere3d(lon_deg: f64, lat_deg: f64, radius: f64) -> [f64; 3]`.

### L1: `megaplot-core` v0.2.0 Additions
- `ColorNorm`: `Linear` (default), `Log`, `TwoSlope { vcenter: f64 }`, `Boundary(Vec<f64>)` with `normalize(v, vmin, vmax) -> f64`.
- `AxesProjection` additions:
  - `Polar`
  - `Geo { projection: GeoProjection, show_coastlines: bool, show_graticules: bool, ocean_color: Option<Color>, land_color: Option<Color> }`
  - `Globe3D { camera: Camera3D, show_coastlines: bool, show_graticules: bool, ocean_color: Color, land_color: Color }`
- `AxesSpec` additions (`#[serde(default)]` for JSON compatibility):
  - `twin_x: Option<Box<AxesSpec>>`
  - `twin_y: Option<Box<AxesSpec>>`
  - `patches: Vec<PatchSpec>` (`HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`, `Circle`, `Polygon`, `Arrow`)
- `SeriesSpec` additions:
  - `HexBin { x, y, gridsize, colormap, vmin, vmax, norm, alpha, label, zorder }`
  - `Stem { x, y, baseline, line_color, marker_color, linewidth, markersize, alpha, label, zorder }`
  - `Pie { values, labels, colors, explode, start_angle_deg, show_pct, alpha, zorder }`
  - `StreamPlot { x, y, u, v, nrows, ncols, density, color, colormap, linewidth, arrow_size, alpha, label, zorder }`
- `stats`: `HexCell`, `compute_hexbin`, `Streamline`, `compute_streamlines`.
- `backend`: `BackendKind`, `RenderOptions`, `RenderOutput`, `RenderBackend` trait for pluggable/swappable rendering backends.

### L2: `megaplot-layout` v0.2.0 Additions
- `AxesLayout` additions (`#[serde(default)]`):
  - `twin_x: Option<Box<TwinAxisLayout>>` (right Y bounds, ticks, label)
  - `twin_y: Option<Box<TwinAxisLayout>>` (top X bounds, ticks, label)
  - `panels: Vec<PanelLayout>` (exact `AxesLayout` for each attached `PanelSpec` carved cleanly from/beside its host axes with `panel_pad_pt`)
- `Polar` axes solve radial `r_max` (`y_bounds = (0.0, r_max)`) and square `plot_box`.
- `Geo` axes solve projection bounds from `megaplot_geo::projection_bounds` and enforce natural map aspect ratio.
- `Globe3D` axes solve `z_bounds = Some((-1.0, 1.0))` and square `plot_box`.

### L3: Swappable Turbo GPU Backend (`megaplot-render-wgpu`)
- Implements `megaplot_core::RenderBackend` for both `WgpuFastBackend` (`BackendKind::WgpuFast`: 1x analytical SDF anti-aliasing + GPU-instanced markers + screen-space min/max line decimation) and `WgpuQualityBackend` (`BackendKind::WgpuQuality`: 4x MSAA + GPU-instanced SDF markers + optional decimation).
- Exposes `render_rgba_with_options(spec, &RenderOptions)` and `render_png_with_options(spec, &RenderOptions)` alongside existing `render_rgba`/`render_png`.

---

## 6. v0.3.0 Contract Extensions (Zed `gpui` Desktop Window + Full Parity)

### L0: `megaplot-style`
- `HatchPattern`: `None` (default), `Slash` (`/`), `BackSlash` (`\`), `Cross` (`x`), `Plus` (`+`), `Horizontal` (`-`), `Vertical` (`|`), `Dots` (`.`) with `from_str_spec(&str)`.

### L0.5: `megaplot-geo`
- `world_borders() -> &'static [&'static [(f64, f64)]]` (simplified major country borders).
- `world_rivers() -> &'static [&'static [(f64, f64)]]` (major world rivers).

### L1: `megaplot-core`
- `AbcLocation::OuterLeft` (shifts `abc` horizontally left of y-tick labels).
- `GridSpec`: `#[serde(default)] pub align_row_titles: bool`.
- `AxesProjection::Geo` & `Globe3D`: `#[serde(default)] show_borders: bool`, `#[serde(default)] show_rivers: bool`.
- `SecondaryAxisSpec { side: Side, tick_values: Vec<f64>, tick_labels: Vec<String>, label: Option<String> }` + `#[serde(default)] pub secondary_axes: Vec<SecondaryAxisSpec>` on `AxesConfig`.
- `InsetSpec { bounds_frac: [f64; 4], indicate_zoom: bool, indicator_color: Color, axes: Box<AxesSpec> }` + `#[serde(default)] pub insets: Vec<InsetSpec>` on `AxesSpec`.
- `HatchPattern` field (`#[serde(default)] pub hatch: HatchPattern`) on `SeriesSpec::{Bar, Histogram, BoxPlot, FillBetween}` and `PatchSpec::{Rect, Circle, Polygon, HSpan, VSpan}`? To keep struct-literal churn minimal while supporting per-series & per-patch hatching cleanly, add `#[serde(default)] pub hatch: HatchPattern` on `AxesConfig` AND dedicated `SeriesSpec::{Barbs, TriColor, TriContour}` + optional `HatchOverlay` or `hatch` field directly on `Bar`, `Histogram`, `FillBetween`, `PatchSpec::{Rect, Polygon, HSpan, VSpan}`!
- New `SeriesSpec` variants:
  - `Barbs { x, y, u, v, color, length_pt, linewidth, alpha, label, zorder }`
  - `TriColor { x, y, z, triangles: Option<Vec<[u32; 3]>>, colormap, vmin, vmax, edgecolor, edgewidth, alpha, label, zorder }`
  - `TriContour { x, y, z, triangles: Option<Vec<[u32; 3]>>, levels, filled, colormap, vmin, vmax, linewidth, alpha, label, zorder }`
- `stats`: `delaunay_triangulate(x, y) -> Vec<[u32; 3]>`, `compute_tricontours(x, y, z, triangles, levels) -> Vec<ContourLevel>`, `compute_tricontour_filled_bands(x, y, z, triangles, levels) -> Vec<(usize, Vec<[[f64; 2]; 3]>)>`.

### L2: `megaplot-layout`
- `InsetLayout { axes: Box<AxesLayout>, indicator_rect: Option<Rect>, connectors: Vec<([f64; 2], [f64; 2])> }` + `#[serde(default)] pub insets: Vec<InsetLayout>` on `AxesLayout`.
- `SecondaryAxisLayout { side: Side, ticks: Vec<(f64, String)>, label: Option<PositionedText> }` + `#[serde(default)] pub secondary_axes: Vec<SecondaryAxisLayout>` on `AxesLayout`.
- Support `AbcLocation::OuterLeft`, `grid.align_row_titles`, and bounds for `Barbs`, `TriColor`, `TriContour`.

### L3: `megaplot-window` (Zed Standalone `gpui 0.3`)
- Pure-Rust testable `ViewerState` (2D zoom/pan, 3D & Globe orbit, Fast/Quality GPU toggle, cursor data readout, save to SVG/PDF/Typst/HTML/PNG).
- `show_figure(spec: FigureSpec, title: Option<&str>) -> Result<(), WindowError>` launching a native `gpui::Application` window displaying live `wgpu-fast` `RenderImage` frames with crisp toolbar & status bar.
- Standalone CLI `megaplot-view <figure.json>`.
