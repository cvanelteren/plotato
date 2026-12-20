//! Ergonomic native Rust plotting facade for Plotato.
//!
//! # Example
//! ```no_run
//! use plotato::{LegendLocation, ScaleKind, Side, subplots};
//!
//! let mut fig = subplots(1, 2);
//! fig.suptitle("Native Rust Plotato");
//! fig.axes(0)
//!     .plot(&[0.0, 1.0, 2.0, 3.0], &[0.5, 1.8, 1.2, 2.9], Some("Signal"))
//!     .scatter(&[0.5, 1.5, 2.5], &[1.1, 1.5, 2.1], Some("Samples"))
//!     .title("Wave")
//!     .xlabel("Time (s)")
//!     .ylabel("Amplitude")
//!     .legend(LegendLocation::UpperLeft);
//! fig.axes(1)
//!     .heatmap(&[0.0, 1.0, 2.0, 3.0], 2, 2, "Viridis")
//!     .title("Field")
//!     .colorbar(Side::Right, "Viridis", 0.0, 3.0, Some("Intensity"));
//! fig.save("output.svg").unwrap();
//! ```

use std::ops::{Bound, Index, IndexMut, RangeBounds};
use std::path::Path;
use thiserror::Error;

pub use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AxesConfig, AxesProjection, AxesSpec, BackendKind,
    BeeswarmConfig, BlandAltmanConfig, BoxGroupData, Camera3D, CardSpec, CelestialFrame,
    ChordConfig, ChordLayout, ChordSector, ColorNorm, ColorbarExtend, ColorbarInset,
    ColorbarInsetLoc, CoreError, CurvedQuiverConfig, CurvedQuiverResult, CurvedQuiverTrajectory,
    FigureSpec, ForestConfig, ForestEntry, FormatterSpec, GeoProjection, GridCell, GridSpec,
    GroupedBoxConfig, GroupedSeriesLayout, GroupedViolinConfig, GuideSpec, GuideTarget, InsetSpec,
    IntegratorKind, Interpolation, LegendEntry, LegendLocation, LegendSwatchKind, LocatorSpec,
    PanelSpec, ParallelCoordsConfig, ParallelCoordsLayout, PatchSpec, PolarConfig, QqPlotConfig,
    RadarConfig, RadarLayout, RaincloudConfig, RenderBackend, RenderOptions, RenderOutput,
    RidgelineConfig, SQRT3_OVER_2, SankeyAlign, SankeyConfig, SankeyFlow, SankeyLayout,
    SankeyNodeLayout, SankeyRibbonLayout, ScaleKind, SecondaryAxisSpec, SeriesSpec, ShareMode,
    Side, StepMode, TernaryConfig, ThemeOverride, TreemapConfig, TreemapRect, ViolinGroupData,
    VolcanoConfig, WcsSpec, add_curved_arrow, add_rounded_rect, apply_beeswarm,
    apply_beeswarm_with_theme, apply_bland_altman, apply_card, apply_chord, apply_curved_quiver,
    apply_forest, apply_grouped_boxplot, apply_grouped_violin, apply_parallel_coords, apply_qqplot,
    apply_radar, apply_raincloud, apply_ridgeline, apply_sankey, apply_ternary_frame,
    apply_treemap, apply_volcano, barycentric_to_cartesian, barycentric_to_cartesian_slice,
    bilinear_sample, cartesian_to_barycentric, cartesian_to_barycentric_slice,
    compute_beeswarm_offsets, compute_beeswarm_offsets_elliptical, compute_curved_quiver,
    compute_dodged_positions, compute_sankey_layout, is_dark_theme, norm_pdf, norm_ppf,
    rounded_rect_points, squarify_treemap,
};
pub use plotato_export_pdf::{PdfBackend, PdfError};
pub use plotato_export_svg::{SvgBackend, SvgError};
pub use plotato_export_typst::{TypstBackend, TypstError};
pub use plotato_layout::{LayoutError, LayoutResult, Rect, solve_layout};
pub use plotato_render_wgpu::{
    CpuRasterBackend, RgbaImage, WgpuError, WgpuFastBackend, WgpuQualityBackend,
};
pub use plotato_style::{
    Color, ColorCycle, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility,
    StyleError, TextAlign, Theme, TickDirection, parse_color, parse_color_with_cycle,
};
pub use plotato_wasm::{HtmlBackend, WasmError};

/// Unified error type returned by the [`plotato`](crate) facade.
#[derive(Debug, Error)]
pub enum PlotatoError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("style error: {0}")]
    Style(#[from] StyleError),
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("svg export error: {0}")]
    Svg(#[from] SvgError),
    #[error("pdf export error: {0}")]
    Pdf(#[from] PdfError),
    #[error("typst export error: {0}")]
    Typst(#[from] TypstError),
    #[error("gpu render error: {0}")]
    Wgpu(#[from] WgpuError),
    #[error("html export error: {0}")]
    Html(#[from] WasmError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unknown axes index {0}")]
    InvalidAxes(usize),
    #[error("unknown axes cell ({row}, {col})")]
    InvalidAxesCell { row: usize, col: usize },
    #[error("unsupported output format: {0}")]
    UnsupportedFormat(String),
}

/// Subplot selector accepted by [`Figure::axes`] and [`Figure::try_axes`].
///
/// Supports both 0-based flat row-major indexing (`usize`) and 0-based 2D
/// `(row, col)` indexing (`(usize, usize)`), including spanning mosaic cells,
/// mirroring Plotato's Python `axs[i]` / `axs[row, col]` interface.
pub trait AxesIndex: Copy + std::fmt::Debug {
    /// Resolve this selector to a concrete axes id within `spec`.
    fn resolve(self, spec: &FigureSpec) -> Result<usize, PlotatoError>;
}

impl AxesIndex for usize {
    fn resolve(self, spec: &FigureSpec) -> Result<usize, PlotatoError> {
        spec.axes
            .get(self)
            .map(|ax| ax.id)
            .ok_or(PlotatoError::InvalidAxes(self))
    }
}

impl AxesIndex for (usize, usize) {
    fn resolve(self, spec: &FigureSpec) -> Result<usize, PlotatoError> {
        let (row, col) = self;
        if row >= spec.grid.nrows || col >= spec.grid.ncols {
            return Err(PlotatoError::InvalidAxesCell { row, col });
        }
        if let Some(ax) = spec.axes.iter().find(|ax| {
            row >= ax.cell.row
                && row < ax.cell.row.saturating_add(ax.cell.rowspan)
                && col >= ax.cell.col
                && col < ax.cell.col.saturating_add(ax.cell.colspan)
        }) {
            return Ok(ax.id);
        }
        Err(PlotatoError::InvalidAxesCell { row, col })
    }
}

/// High-level ergonomic Plotato figure builder and exporter.
#[derive(Debug, Clone, PartialEq)]
pub struct Figure {
    spec: FigureSpec,
}

impl Default for Figure {
    fn default() -> Self {
        subplots(1, 1)
    }
}

impl From<FigureSpec> for Figure {
    fn from(spec: FigureSpec) -> Self {
        Self { spec }
    }
}

impl From<Figure> for FigureSpec {
    fn from(fig: Figure) -> Self {
        fig.spec
    }
}

/// Construct a new `nrows x ncols` [`Figure`] with UltraPlot defaults.
pub fn subplots(nrows: usize, ncols: usize) -> Figure {
    Figure {
        spec: FigureSpec::subplots(nrows, ncols),
    }
}

impl Figure {
    /// Construct a new `nrows x ncols` figure (alias for [`subplots`]).
    pub fn new(nrows: usize, ncols: usize) -> Self {
        subplots(nrows, ncols)
    }

    /// Wrap an existing [`FigureSpec`].
    pub fn from_spec(spec: FigureSpec) -> Self {
        Self { spec }
    }

    /// Deserialize a figure from a JSON [`FigureSpec`].
    pub fn from_json(json: &str) -> Result<Self, PlotatoError> {
        let spec = FigureSpec::from_json(json).map_err(CoreError::from)?;
        spec.validate()?;
        Ok(Self { spec })
    }

    /// Serialize this figure to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, PlotatoError> {
        self.spec
            .to_json()
            .map_err(|e| PlotatoError::Core(CoreError::from(e)))
    }

    /// Borrow the underlying [`FigureSpec`].
    pub fn spec(&self) -> &FigureSpec {
        &self.spec
    }

    /// Mutably borrow the underlying [`FigureSpec`].
    pub fn spec_mut(&mut self) -> &mut FigureSpec {
        &mut self.spec
    }

    /// Consume this wrapper and return the underlying [`FigureSpec`].
    pub fn into_spec(self) -> FigureSpec {
        self.spec
    }

    /// Set the figure theme.
    pub fn theme(&mut self, theme: Theme) -> &mut Self {
        self.spec.theme = theme;
        self
    }

    /// Set an explicit figure size `(width_in, height_in)` in inches.
    pub fn size_in(&mut self, width_in: f64, height_in: f64) -> &mut Self {
        self.spec.size_in = Some((width_in, height_in));
        self
    }

    /// Set the default rasterization DPI used by [`Figure::save`] for `.png` files.
    pub fn dpi(&mut self, dpi: f64) -> &mut Self {
        self.spec.dpi = dpi;
        self
    }

    /// Set the figure suptitle.
    pub fn suptitle(&mut self, s: impl Into<String>) -> &mut Self {
        self.spec.suptitle = Some(s.into());
        self
    }

    /// Enable automatic panel lettering (e.g. `"a"`, `"(a)"`, `"A."`).
    pub fn abc(&mut self, style: impl Into<String>) -> &mut Self {
        self.spec.abc = Some(AbcConfig {
            style: style.into(),
            ..AbcConfig::default()
        });
        self
    }

    /// Obtain a chainable [`AxesHandle`] for subplot `idx` (0-based flat `usize` or 2D `(row, col)`).
    ///
    /// # Example
    /// ```no_run
    /// let mut fig = plotato::subplots(2, 2);
    /// fig.axes(0).title("Top-left");
    /// fig.axes((1, 1)).title("Bottom-right");
    /// ```
    ///
    /// # Panics
    /// Panics if `idx` does not match an axes id or grid cell in this figure.
    /// Use [`Figure::try_axes`] for fallible access.
    pub fn axes<I: AxesIndex>(&mut self, idx: I) -> AxesHandle<'_> {
        let axes_id = idx.resolve(&self.spec).unwrap_or_else(|err| {
            panic!(
                "{err} (figure grid is {}x{} with {} axes)",
                self.spec.grid.nrows,
                self.spec.grid.ncols,
                self.spec.axes.len()
            )
        });
        AxesHandle {
            spec: &mut self.spec,
            axes_id,
        }
    }

    /// Fallibly obtain a chainable [`AxesHandle`] for subplot `idx` (`usize` or `(row, col)`).
    pub fn try_axes<I: AxesIndex>(&mut self, idx: I) -> Result<AxesHandle<'_>, PlotatoError> {
        let axes_id = idx.resolve(&self.spec)?;
        Ok(AxesHandle {
            spec: &mut self.spec,
            axes_id,
        })
    }

    /// Obtain a chainable [`AxesHandle`] by explicit `axes_id` (including nested twins,
    /// panels, and insets).
    ///
    /// # Panics
    /// Panics if no axes with `id` exists in this figure.
    /// Use [`Figure::try_axes_by_id`] for fallible access.
    pub fn axes_by_id(&mut self, id: usize) -> AxesHandle<'_> {
        let (nrows, ncols, count) = (
            self.spec.grid.nrows,
            self.spec.grid.ncols,
            self.spec.axes.len(),
        );
        self.try_axes_by_id(id).unwrap_or_else(|err| {
            panic!("{err} (figure grid is {nrows}x{ncols} with {count} axes)")
        })
    }

    /// Fallibly obtain a chainable [`AxesHandle`] by explicit `axes_id` (including nested
    /// twins, panels, and insets).
    pub fn try_axes_by_id(&mut self, id: usize) -> Result<AxesHandle<'_>, PlotatoError> {
        if self.spec.axes_ref(id).is_some() {
            Ok(AxesHandle {
                spec: &mut self.spec,
                axes_id: id,
            })
        } else {
            Err(PlotatoError::InvalidAxes(id))
        }
    }

    /// Broadcast formatting or plotting operations across every subplot in the figure.
    pub fn all_axes(&mut self) -> AxesGroup<'_> {
        let ids = self.spec.axes.iter().map(|ax| ax.id).collect();
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across all unique subplots intersecting `row` (0-based),
    /// matching Python's `axs[row, :]`.
    pub fn row(&mut self, row: usize) -> AxesGroup<'_> {
        let mut ids = Vec::new();
        for ax in &self.spec.axes {
            if row >= ax.cell.row
                && row < ax.cell.row.saturating_add(ax.cell.rowspan)
                && !ids.contains(&ax.id)
            {
                ids.push(ax.id);
            }
        }
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across all unique subplots intersecting `col` (0-based),
    /// matching Python's `axs[:, col]`.
    pub fn col(&mut self, col: usize) -> AxesGroup<'_> {
        let mut ids = Vec::new();
        for ax in &self.spec.axes {
            if col >= ax.cell.col
                && col < ax.cell.col.saturating_add(ax.cell.colspan)
                && !ids.contains(&ax.id)
            {
                ids.push(ax.id);
            }
        }
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across a 0-based flat slice of subplots (e.g. `fig.axes_slice(0..2)`),
    /// matching Python's `axs[start:stop]`.
    pub fn axes_slice<R: RangeBounds<usize>>(&mut self, range: R) -> AxesGroup<'_> {
        let len = self.spec.axes.len();
        let start = match range.start_bound() {
            Bound::Included(&s) => s.min(len),
            Bound::Excluded(&s) => s.saturating_add(1).min(len),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&e) => e.saturating_add(1).min(len),
            Bound::Excluded(&e) => e.min(len),
            Bound::Unbounded => len,
        };
        let ids = if start < end {
            self.spec.axes[start..end].iter().map(|ax| ax.id).collect()
        } else {
            Vec::new()
        };
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Render this figure to publication vector SVG.
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        Ok(plotato_export_svg::render_svg(&self.spec)?)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via the `wgpu` GPU pipeline.
    pub fn to_png(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_render_wgpu::render_png(&self.spec, dpi)?)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via the pure-Rust CPU rasterizer
    /// (zero GPU initialization overhead).
    pub fn to_png_cpu(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_render_wgpu::render_png_cpu(&self.spec, dpi)?)
    }

    /// Render this figure to straight RGBA8 pixels at `dpi` via the pure-Rust CPU rasterizer
    /// (zero GPU initialization overhead).
    pub fn to_rgba_cpu(&self, dpi: f64) -> Result<RgbaImage, PlotatoError> {
        Ok(plotato_render_wgpu::render_rgba_cpu(&self.spec, dpi)?)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`.
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_export_pdf::render_pdf(&self.spec)?)
    }

    /// Render this figure to a standalone interactive HTML5 document.
    pub fn to_html(&self) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_interactive_html(&self.spec)?)
    }

    /// Render this figure to a self-contained, collision-free embeddable HTML fragment
    /// (with no `<!doctype html>`/`<html>`/`<body>` wrapper) suitable for Jupyter,
    /// Marimo, Quarto, Astro, and multi-figure web pages.
    pub fn to_embed_html(&self) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_embed_html(&self.spec)?)
    }

    /// Render this figure to a self-contained Typst document with native math typesetting.
    pub fn to_typst(&self) -> Result<String, PlotatoError> {
        Ok(plotato_export_typst::render_typst(&self.spec)?)
    }

    /// Save this figure to `path`, auto-dispatching on file extension:
    /// `.png`, `.svg`, `.pdf`, `.html`/`.htm`, `.typ`, or `.json`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PlotatoError> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        match ext.as_str() {
            "svg" => {
                let svg = self.to_svg()?;
                std::fs::write(path, svg)?;
            }
            "png" => {
                let png = self.to_png(self.spec.dpi)?;
                std::fs::write(path, png)?;
            }
            "pdf" => {
                let pdf = self.to_pdf()?;
                std::fs::write(path, pdf)?;
            }
            "html" | "htm" => {
                let html = self.to_html()?;
                std::fs::write(path, html)?;
            }
            "typ" => {
                let typ = self.to_typst()?;
                std::fs::write(path, typ)?;
            }
            "json" => {
                let json = self.to_json()?;
                std::fs::write(path, json)?;
            }
            other => {
                return Err(PlotatoError::UnsupportedFormat(format!(
                    "`.{other}` for `{}` (expected .png, .svg, .pdf, .html, .typ, or .json)",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

/// Chainable mutable handle to a single subplot within a [`Figure`].
pub struct AxesHandle<'a> {
    spec: &'a mut FigureSpec,
    axes_id: usize,
}

impl<'a> AxesHandle<'a> {
    /// Borrow the underlying [`AxesSpec`].
    pub fn spec(&self) -> &AxesSpec {
        self.spec
            .axes_ref(self.axes_id)
            .expect("AxesHandle references valid axes_id")
    }

    /// Mutably borrow the underlying [`AxesSpec`].
    pub fn spec_mut(&mut self) -> &mut AxesSpec {
        self.spec
            .axes_mut(self.axes_id)
            .expect("AxesHandle references valid axes_id")
    }

    /// Add a 2D line series using the next color in the active cycle.
    pub fn plot(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_line(x.as_ref().to_vec(), y.as_ref().to_vec(), label, &theme);
        self
    }

    /// Add a 2D scatter series using the next color in the active cycle.
    pub fn scatter(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_scatter(x.as_ref().to_vec(), y.as_ref().to_vec(), label, &theme);
        self
    }

    /// Add a vertical bar series with default bar width (`0.8`).
    pub fn bar(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.bar_with_width(x, h, 0.8, label)
    }

    /// Add a vertical bar series with an explicit bar `width`.
    pub fn bar_with_width(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        width: f64,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().add_bar(
            x.as_ref().to_vec(),
            h.as_ref().to_vec(),
            width,
            label,
            &theme,
        );
        self
    }

    /// Add a 2D heatmap (`nrows * ncols` row-major values) rendered with colormap `cmap`.
    pub fn heatmap(
        &mut self,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: impl Into<String>,
    ) -> &mut Self {
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data: z.as_ref().to_vec(),
            nrows,
            ncols,
            extent: None,
            colormap: cmap.into(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a histogram series with `bins` bins.
    pub fn histogram(
        &mut self,
        values: impl AsRef<[f64]>,
        bins: usize,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_histogram(values.as_ref().to_vec(), bins, label, &theme);
        self
    }

    /// Add a shaded region between `y1` and `y2`.
    pub fn fill_between(
        &mut self,
        x: impl AsRef<[f64]>,
        y1: impl AsRef<[f64]>,
        y2: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().add_fill_between(
            x.as_ref().to_vec(),
            y1.as_ref().to_vec(),
            y2.as_ref().to_vec(),
            label,
            &theme,
        );
        self
    }

    /// Append a fully customized [`SeriesSpec`] directly to this axes.
    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.spec_mut().add_series(series);
        self
    }

    /// Set the subplot title.
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        self.spec_mut().set_title(title);
        self
    }

    /// Set the x-axis label.
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_xlabel(xlabel);
        self
    }

    /// Set the y-axis label.
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_ylabel(ylabel);
        self
    }

    /// Set explicit x-axis limits `(lo, hi)`.
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_xlim(lo, hi);
        self
    }

    /// Set explicit y-axis limits `(lo, hi)`.
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_ylim(lo, hi);
        self
    }

    /// Set the x-axis scale (e.g. `ScaleKind::Linear`, `ScaleKind::Log { base: 10.0 }`).
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.xscale = scale;
        self
    }

    /// Set the y-axis scale.
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.yscale = scale;
        self
    }

    /// Toggle major grid lines on both x and y axes.
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        let ax = self.spec_mut();
        ax.config.grid_x = Some(visible);
        ax.config.grid_y = Some(visible);
        self
    }

    /// Attach an automatic legend for this subplot at `loc`.
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        let id = self.axes_id;
        self.spec.add_legend(GuideTarget::Axes(id), loc, None, None);
        self
    }

    /// Attach a colorbar to this subplot on `side`.
    pub fn colorbar(
        &mut self,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        let id = self.axes_id;
        self.spec
            .add_colorbar(GuideTarget::Axes(id), side, cmap, vmin, vmax, label);
        self
    }

    /// Configure this subplot as a native ternary simplex diagram using `cfg`.
    pub fn ternary(&mut self, cfg: TernaryConfig) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_ternary_frame(self.spec_mut(), &cfg, dark);
        self
    }

    /// Project barycentric `(t, l, r)` samples onto the equilateral simplex and plot as scatter points.
    pub fn ternary_scatter(
        &mut self,
        t: impl AsRef<[f64]>,
        l: impl AsRef<[f64]>,
        r: impl AsRef<[f64]>,
    ) -> &mut Self {
        let (x, y) = barycentric_to_cartesian_slice(t.as_ref(), l.as_ref(), r.as_ref(), None);
        self.scatter(&x, &y, None)
    }

    /// Project barycentric `(t, l, r)` coordinates onto the equilateral simplex and plot as a line.
    pub fn ternary_plot(
        &mut self,
        t: impl AsRef<[f64]>,
        l: impl AsRef<[f64]>,
        r: impl AsRef<[f64]>,
    ) -> &mut Self {
        let (x, y) = barycentric_to_cartesian_slice(t.as_ref(), l.as_ref(), r.as_ref(), None);
        self.plot(&x, &y, None)
    }

    /// Draw a structured rounded callout card with `title` and `body` at `(x, y, w, h)`.
    pub fn card(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> &mut Self {
        let mut spec = CardSpec::new(x, y, w, h);
        let t = title.into();
        let b = body.into();
        if !t.is_empty() {
            spec.title = Some(t);
        }
        if !b.is_empty() {
            spec.body = Some(b);
        }
        self.card_spec(spec)
    }

    /// Draw a fully customized [`CardSpec`] callout card natively on this subplot.
    pub fn card_spec(&mut self, card: CardSpec) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_card(self.spec_mut(), &card, dark);
        self
    }

    /// Draw a rounded rectangle polygon patch using the next color in the active cycle.
    pub fn rounded_rect(&mut self, x: f64, y: f64, w: f64, h: f64, radius: f64) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let fc = ax.next_cycle_color(&theme);
        add_rounded_rect(
            ax,
            x,
            y,
            w,
            h,
            radius,
            fc,
            Some(theme.patch_edgecolor),
            theme.patch_linewidth,
            0.9,
            12,
        );
        self
    }

    /// Draw a quadratic-Bezier curved arrow from `start` to `end` with curvature `rad`.
    pub fn curved_arrow(&mut self, start: (f64, f64), end: (f64, f64), rad: f64) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        add_curved_arrow(
            ax,
            start,
            end,
            rad,
            color,
            theme.line_width,
            0.0,
            0.0,
            0.95,
            24,
        );
        self
    }

    /// Add a deterministic collision-avoiding beeswarm plot for labeled sample groups.
    pub fn beeswarm(&mut self, groups: &[(&str, &[f64])], cfg: &BeeswarmConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_beeswarm_with_theme(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped boxplot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
    pub fn grouped_boxplot(
        &mut self,
        categories: &[&str],
        hue_groups: &[(&str, &[&[f64]])],
        cfg: &GroupedBoxConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_grouped_boxplot(self.spec_mut(), categories, hue_groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped violin plot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
    pub fn grouped_violin(
        &mut self,
        categories: &[&str],
        hue_groups: &[(&str, &[&[f64]])],
        cfg: &GroupedViolinConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_grouped_violin(self.spec_mut(), categories, hue_groups, cfg, &theme);
        self
    }

    /// Add a publication-grade raincloud plot (half-KDE cloud + compact quartile boxplot + beeswarm rain).
    pub fn raincloud(&mut self, groups: &[(&str, &[f64])], cfg: &RaincloudConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_raincloud(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a stacked overlapping KDE ridgeline (joy) plot.
    pub fn ridgeline(&mut self, groups: &[(&str, &[f64])], cfg: &RidgelineConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        let mut resolved_cfg = cfg.clone();
        if resolved_cfg.colors.is_none()
            && let Some(ref cmap_name) = resolved_cfg.colormap
            && let Ok(cm) = self.spec.resolve_colormap(cmap_name)
            && !groups.is_empty()
        {
            let n = groups.len();
            let cols = (0..n)
                .map(|i| {
                    let t = if n == 1 {
                        0.5
                    } else {
                        0.08 + 0.84 * (i as f64 / (n - 1) as f64)
                    };
                    cm.sample(t)
                })
                .collect();
            resolved_cfg.colors = Some(cols);
        }
        apply_ridgeline(self.spec_mut(), groups, &resolved_cfg, &theme);
        self
    }

    /// Draw a squarified treemap with default styling on this subplot.
    ///
    /// # Panics
    /// Panics if `values` contains negative entries or no positive finite values.
    /// Use [`AxesHandle::try_treemap`] for fallible error handling.
    pub fn treemap(&mut self, labels: &[&str], values: impl AsRef<[f64]>) -> &mut Self {
        self.treemap_config(labels, values, TreemapConfig::default())
    }

    /// Draw a squarified treemap with an explicit [`TreemapConfig`].
    pub fn treemap_config(
        &mut self,
        labels: &[&str],
        values: impl AsRef<[f64]>,
        cfg: TreemapConfig,
    ) -> &mut Self {
        self.try_treemap(labels, values, &cfg)
            .expect("treemap specification must be valid")
    }

    /// Fallibly draw a squarified treemap on this subplot.
    pub fn try_treemap(
        &mut self,
        labels: &[&str],
        values: impl AsRef<[f64]>,
        cfg: &TreemapConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_treemap(self.spec_mut(), labels, values.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a layered Sankey flow diagram with default styling on this subplot.
    ///
    /// # Panics
    /// Panics if `flows` contains negative values, cycles, or no positive edges.
    /// Use [`AxesHandle::try_sankey`] for fallible error handling.
    pub fn sankey(&mut self, flows: &[SankeyFlow]) -> &mut Self {
        self.sankey_config(flows, SankeyConfig::default())
    }

    /// Draw a layered Sankey flow diagram with an explicit [`SankeyConfig`].
    pub fn sankey_config(&mut self, flows: &[SankeyFlow], cfg: SankeyConfig) -> &mut Self {
        self.try_sankey(flows, &cfg)
            .expect("sankey specification must be valid")
    }

    /// Fallibly draw a layered Sankey flow diagram on this subplot.
    pub fn try_sankey(
        &mut self,
        flows: &[SankeyFlow],
        cfg: &SankeyConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_sankey(self.spec_mut(), flows, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a curved quiver vector field (RK4 streamline arrows) with default styling.
    ///
    /// `u` and `v` are row-major slices of length `y.len() * x.len()`.
    ///
    /// # Panics
    /// Panics if grid dimensions are invalid or mismatched.
    /// Use [`AxesHandle::try_curved_quiver`] for fallible error handling.
    pub fn curved_quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.curved_quiver_config(x, y, u, v, CurvedQuiverConfig::default())
    }

    /// Draw a curved quiver vector field with an explicit [`CurvedQuiverConfig`].
    pub fn curved_quiver_config(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: CurvedQuiverConfig,
    ) -> &mut Self {
        self.try_curved_quiver(x, y, u, v, &cfg)
            .expect("curved_quiver specification must be valid")
    }

    /// Fallibly draw a curved quiver vector field on this subplot.
    pub fn try_curved_quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &CurvedQuiverConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_curved_quiver(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            u.as_ref(),
            v.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`).
    ///
    /// # Panics
    /// Panics if inputs have mismatched lengths or invalid thresholds.
    /// Use [`AxesHandle::try_volcano`] for fallible error handling.
    pub fn volcano(
        &mut self,
        log2fc: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &VolcanoConfig,
    ) -> &mut Self {
        self.try_volcano(log2fc, pvalues, labels, cfg)
            .expect("volcano specification must be valid")
    }

    /// Fallibly draw a differential-expression volcano plot on this subplot.
    pub fn try_volcano(
        &mut self,
        log2fc: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &VolcanoConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_volcano(
            self.spec_mut(),
            log2fc.as_ref(),
            pvalues.as_ref(),
            labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a meta-analysis / effect-size forest plot for `entries`.
    ///
    /// # Panics
    /// Panics if `entries` is empty or contains non-finite values.
    /// Use [`AxesHandle::try_forest`] for fallible error handling.
    pub fn forest(&mut self, entries: &[ForestEntry], cfg: &ForestConfig) -> &mut Self {
        self.try_forest(entries, cfg)
            .expect("forest specification must be valid")
    }

    /// Fallibly draw a meta-analysis forest plot on this subplot.
    pub fn try_forest(
        &mut self,
        entries: &[ForestEntry],
        cfg: &ForestConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_forest(self.spec_mut(), entries, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a Normal Q-Q plot with quartile/OLS reference line and optional 95% confidence band.
    ///
    /// # Panics
    /// Panics if fewer than 2 finite samples are provided or `ci_level` is out of `(0, 1)`.
    /// Use [`AxesHandle::try_qqplot`] for fallible error handling.
    pub fn qqplot(&mut self, samples: impl AsRef<[f64]>, cfg: &QqPlotConfig) -> &mut Self {
        self.try_qqplot(samples, cfg)
            .expect("qqplot specification must be valid")
    }

    /// Fallibly draw a Normal Q-Q plot on this subplot.
    pub fn try_qqplot(
        &mut self,
        samples: impl AsRef<[f64]>,
        cfg: &QqPlotConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_qqplot(self.spec_mut(), samples.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a Bland-Altman method-comparison plot (`(m1 + m2) / 2` vs `m1 - m2`).
    ///
    /// # Panics
    /// Panics if `m1` and `m2` have mismatched lengths or fewer than 2 finite pairs.
    /// Use [`AxesHandle::try_bland_altman`] for fallible error handling.
    pub fn bland_altman(
        &mut self,
        m1: impl AsRef<[f64]>,
        m2: impl AsRef<[f64]>,
        cfg: &BlandAltmanConfig,
    ) -> &mut Self {
        self.try_bland_altman(m1, m2, cfg)
            .expect("bland_altman specification must be valid")
    }

    /// Fallibly draw a Bland-Altman method-comparison plot on this subplot.
    pub fn try_bland_altman(
        &mut self,
        m1: impl AsRef<[f64]>,
        m2: impl AsRef<[f64]>,
        cfg: &BlandAltmanConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_bland_altman(self.spec_mut(), m1.as_ref(), m2.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a native circular chord diagram from a row-major `n * n` flow matrix.
    ///
    /// # Panics
    /// Panics if `matrix` length does not match `n * n`, contains negative entries, or `cfg` is invalid.
    /// Use [`AxesHandle::try_chord`] for fallible error handling.
    pub fn chord(
        &mut self,
        matrix: impl AsRef<[f64]>,
        n: usize,
        labels: &[&str],
        cfg: &ChordConfig,
    ) -> &mut Self {
        self.try_chord(matrix, n, labels, cfg)
            .expect("chord specification must be valid")
    }

    /// Fallibly draw a native circular chord diagram on this subplot.
    pub fn try_chord(
        &mut self,
        matrix: impl AsRef<[f64]>,
        n: usize,
        labels: &[&str],
        cfg: &ChordConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_chord(self.spec_mut(), matrix.as_ref(), n, labels, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a native parallel coordinates plot across `columns` and observation `rows`.
    ///
    /// # Panics
    /// Panics if fewer than 2 columns are provided or row/group lengths mismatch.
    /// Use [`AxesHandle::try_parallel_coords`] for fallible error handling.
    pub fn parallel_coords(
        &mut self,
        columns: &[&str],
        rows: &[&[f64]],
        group_ids: &[usize],
        group_labels: &[&str],
        cfg: &ParallelCoordsConfig,
    ) -> &mut Self {
        self.try_parallel_coords(columns, rows, group_ids, group_labels, cfg)
            .expect("parallel_coords specification must be valid")
    }

    /// Fallibly draw a native parallel coordinates plot on this subplot.
    pub fn try_parallel_coords(
        &mut self,
        columns: &[&str],
        rows: &[&[f64]],
        group_ids: &[usize],
        group_labels: &[&str],
        cfg: &ParallelCoordsConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_parallel_coords(
            self.spec_mut(),
            columns,
            rows,
            group_ids,
            group_labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a native radar / spider chart over `axes_labels` and named `series`.
    ///
    /// # Panics
    /// Panics if fewer than 3 axes are provided or any series length mismatches `axes_labels`.
    /// Use [`AxesHandle::try_radar`] for fallible error handling.
    pub fn radar(
        &mut self,
        axes_labels: &[&str],
        series: &[(&str, &[f64])],
        cfg: &RadarConfig,
    ) -> &mut Self {
        self.try_radar(axes_labels, series, cfg)
            .expect("radar specification must be valid")
    }

    /// Fallibly draw a native radar / spider chart on this subplot.
    pub fn try_radar(
        &mut self,
        axes_labels: &[&str],
        series: &[(&str, &[f64])],
        cfg: &RadarConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_radar(self.spec_mut(), axes_labels, series, cfg, &theme)?;
        Ok(self)
    }
}

impl Index<usize> for Figure {
    type Output = AxesSpec;

    fn index(&self, idx: usize) -> &Self::Output {
        let id = idx
            .resolve(&self.spec)
            .unwrap_or_else(|err| panic!("{err} (figure has {} axes)", self.spec.axes.len()));
        self.spec.axes_ref(id).expect("resolved axes id exists")
    }
}

impl IndexMut<usize> for Figure {
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        let id = idx
            .resolve(&self.spec)
            .unwrap_or_else(|err| panic!("{err} (figure has {} axes)", self.spec.axes.len()));
        self.spec.axes_mut(id).expect("resolved axes id exists")
    }
}

impl Index<(usize, usize)> for Figure {
    type Output = AxesSpec;

    fn index(&self, idx: (usize, usize)) -> &Self::Output {
        let id = idx.resolve(&self.spec).unwrap_or_else(|err| {
            panic!(
                "{err} (figure grid is {}x{})",
                self.spec.grid.nrows, self.spec.grid.ncols
            )
        });
        self.spec.axes_ref(id).expect("resolved axes id exists")
    }
}

impl IndexMut<(usize, usize)> for Figure {
    fn index_mut(&mut self, idx: (usize, usize)) -> &mut Self::Output {
        let id = idx.resolve(&self.spec).unwrap_or_else(|err| {
            panic!(
                "{err} (figure grid is {}x{})",
                self.spec.grid.nrows, self.spec.grid.ncols
            )
        });
        self.spec.axes_mut(id).expect("resolved axes id exists")
    }
}

/// Chainable broadcasting handle across a group of subplots (all axes, a row, a column, or a slice).
pub struct AxesGroup<'a> {
    spec: &'a mut FigureSpec,
    axes_ids: Vec<usize>,
}

impl<'a> AxesGroup<'a> {
    /// Number of subplots targeted by this group.
    pub fn len(&self) -> usize {
        self.axes_ids.len()
    }

    /// Returns `true` if no subplots matched the selector.
    pub fn is_empty(&self) -> bool {
        self.axes_ids.is_empty()
    }

    /// Apply a custom closure to each subplot handle in this group.
    pub fn each(&mut self, mut f: impl FnMut(&mut AxesHandle<'_>)) -> &mut Self {
        for &axes_id in &self.axes_ids {
            let mut handle = AxesHandle {
                spec: self.spec,
                axes_id,
            };
            f(&mut handle);
        }
        self
    }

    /// Broadcast a subplot title across all subplots in this group.
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        let title = title.into();
        self.each(|ax| {
            ax.title(title.clone());
        })
    }

    /// Broadcast an x-axis label across all subplots in this group.
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        let xlabel = xlabel.into();
        self.each(|ax| {
            ax.xlabel(xlabel.clone());
        })
    }

    /// Broadcast a y-axis label across all subplots in this group.
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        let ylabel = ylabel.into();
        self.each(|ax| {
            ax.ylabel(ylabel.clone());
        })
    }

    /// Broadcast explicit x-axis limits across all subplots in this group.
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.each(|ax| {
            ax.xlim(lo, hi);
        })
    }

    /// Broadcast explicit y-axis limits across all subplots in this group.
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.each(|ax| {
            ax.ylim(lo, hi);
        })
    }

    /// Broadcast an x-axis scale across all subplots in this group.
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.each(|ax| {
            ax.xscale(scale.clone());
        })
    }

    /// Broadcast a y-axis scale across all subplots in this group.
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.each(|ax| {
            ax.yscale(scale.clone());
        })
    }

    /// Broadcast major grid visibility across all subplots in this group.
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        self.each(|ax| {
            ax.grid(visible);
        })
    }

    /// Broadcast an automatic legend across all subplots in this group.
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        self.each(|ax| {
            ax.legend(loc);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_multi_subplot_figure() -> Figure {
        let mut fig = subplots(2, 2);
        fig.suptitle("Multi-Subplot Facade Verification")
            .size_in(7.5, 5.5)
            .dpi(120.0)
            .abc("(a)");

        // Subplot 0: Line + Scatter + Legend + explicit limits
        fig.axes(0)
            .plot(
                &[0.0, 1.0, 2.0, 3.0, 4.0],
                &[0.4, 1.9, 1.3, 2.8, 2.5],
                Some("Model"),
            )
            .scatter(&[0.5, 1.5, 2.5, 3.5], &[1.1, 1.6, 2.2, 2.7], Some("Data"))
            .title("Signal & Samples")
            .xlabel("Time (s)")
            .ylabel("Amplitude")
            .xlim(0.0, 4.0)
            .ylim(0.0, 3.5)
            .grid(true)
            .legend(LegendLocation::UpperLeft);

        // Subplot 1: Bar chart
        fig.axes(1)
            .bar(&[0.0, 1.0, 2.0, 3.0], &[2.5, 4.2, 3.1, 5.0], Some("Bars"))
            .title("Bar Comparison")
            .xlabel("Category")
            .ylabel("Count");

        // Subplot 2: Heatmap + Colorbar
        let z = vec![
            0.0, 1.0, 2.0, 3.0, //
            1.0, 2.5, 3.5, 4.0, //
            2.0, 3.5, 5.0, 6.0, //
        ];
        fig.axes(2)
            .heatmap(&z, 3, 4, "Viridis")
            .title("2D Field")
            .xlabel("Col")
            .ylabel("Row")
            .colorbar(Side::Right, "Viridis", 0.0, 6.0, Some("Value"));

        // Subplot 3: Log-scale curve
        fig.axes(3)
            .plot(
                &[1.0, 10.0, 100.0, 1000.0],
                &[1.0, 4.0, 25.0, 120.0],
                Some("Scaling"),
            )
            .xscale(ScaleKind::Log { base: 10.0 })
            .yscale(ScaleKind::Log { base: 10.0 })
            .title("Log-Log Scaling")
            .xlabel("N")
            .ylabel("Cost")
            .legend(LegendLocation::LowerRight);

        fig
    }

    #[test]
    fn multi_subplot_exports_svg_png_pdf_html_typst() {
        let fig = build_multi_subplot_figure();

        // SVG
        let svg = fig.to_svg().expect("to_svg should succeed");
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("Multi-Subplot Facade Verification"));
        assert!(svg.contains("(a)"));

        // PNG (GPU + CPU)
        let png = fig.to_png(100.0).expect("to_png should succeed");
        assert!(png.len() > 200);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        let png_cpu = fig.to_png_cpu(100.0).expect("to_png_cpu should succeed");
        assert!(png_cpu.len() > 200);
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");

        let rgba_cpu = fig.to_rgba_cpu(100.0).expect("to_rgba_cpu should succeed");
        assert!(rgba_cpu.width > 0 && rgba_cpu.height > 0);
        assert_eq!(
            rgba_cpu.pixels.len(),
            (rgba_cpu.width * rgba_cpu.height * 4) as usize
        );

        // PDF
        let pdf = fig.to_pdf().expect("to_pdf should succeed");
        assert!(pdf.len() > 200);
        assert!(pdf.starts_with(b"%PDF-"));

        // Interactive HTML
        let html = fig.to_html().expect("to_html should succeed");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("<svg "));

        // Typst
        let typst = fig.to_typst().expect("to_typst should succeed");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("#mp_label("));
        assert!(typst.contains("Multi-Subplot Facade Verification"));
    }

    #[test]
    fn save_auto_dispatches_all_supported_extensions() {
        let fig = build_multi_subplot_figure();
        let unique = format!(
            "plotato_facade_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let svg_path = dir.join("plot.svg");
        let png_path = dir.join("plot.png");
        let pdf_path = dir.join("plot.pdf");
        let html_path = dir.join("plot.html");
        let typ_path = dir.join("plot.typ");

        fig.save(&svg_path).expect("save .svg");
        fig.save(&png_path).expect("save .png");
        fig.save(&pdf_path).expect("save .pdf");
        fig.save(&html_path).expect("save .html");
        fig.save(&typ_path).expect("save .typ");

        assert!(
            std::fs::read_to_string(&svg_path)
                .unwrap()
                .starts_with("<svg ")
        );
        assert_eq!(
            &std::fs::read(&png_path).unwrap()[..8],
            b"\x89PNG\r\n\x1a\n"
        );
        assert!(std::fs::read(&pdf_path).unwrap().starts_with(b"%PDF-"));
        assert!(
            std::fs::read_to_string(&html_path)
                .unwrap()
                .starts_with("<!doctype html>")
        );
        assert!(
            std::fs::read_to_string(&typ_path)
                .unwrap()
                .contains("#set page(")
        );

        // Unsupported extension returns UnsupportedFormat
        let bad_path = dir.join("plot.bmp");
        assert!(matches!(
            fig.save(&bad_path),
            Err(PlotatoError::UnsupportedFormat(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_round_trip_and_try_axes_bounds_check() {
        let mut fig = subplots(1, 2);
        assert!(matches!(fig.try_axes(5), Err(PlotatoError::InvalidAxes(5))));
        fig.try_axes(1)
            .unwrap()
            .plot(&[0.0, 1.0], &[2.0, 3.0], Some("Line"))
            .title("Right");

        let json = fig.to_json().expect("to_json");
        let restored = Figure::from_json(&json).expect("from_json");
        assert_eq!(fig, restored);
    }

    #[test]
    fn ternary_and_card_export_across_all_backends() {
        let mut fig = subplots(1, 2);
        fig.size_in(9.0, 4.2);

        fig.axes(0)
            .ternary(TernaryConfig {
                scale: 100.0,
                nticks: 5,
                tlabel: Some("Clay (%)".to_string()),
                llabel: Some("Silt (%)".to_string()),
                rlabel: Some("Sand (%)".to_string()),
                ..TernaryConfig::default()
            })
            .ternary_scatter(
                &[70.0, 35.0, 20.0, 45.0],
                &[20.0, 45.0, 60.0, 25.0],
                &[10.0, 20.0, 20.0, 30.0],
            )
            .ternary_plot(
                &[80.0, 20.0, 20.0, 80.0],
                &[10.0, 70.0, 10.0, 10.0],
                &[10.0, 10.0, 70.0, 10.0],
            )
            .title("Soil Simplex");

        let mut custom_card = CardSpec::new(0.45, 0.55, 0.48, 0.36);
        custom_card.title = Some("Telemetry".to_string());
        custom_card.subtitle = Some("Batch #12".to_string());
        custom_card.body = Some("All five native renderers draw identical cards.".to_string());
        custom_card.footer = Some("p < 0.001".to_string());
        custom_card.accent = Some(Color::from_srgb_u8(0x2b, 0x5b, 0x84));

        fig.axes(1)
            .xlim(0.0, 1.0)
            .ylim(0.0, 1.0)
            .rounded_rect(0.06, 0.12, 0.28, 0.22, 0.04)
            .curved_arrow((0.34, 0.25), (0.45, 0.65), 0.2)
            .card(0.06, 0.52, 0.32, 0.32, "Summary", "Simple card callout")
            .card_spec(custom_card)
            .title("Cards & Geometry");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Clay (%)"));
        assert!(svg.contains("Silt (%)"));
        assert!(svg.contains("Sand (%)"));
        assert!(svg.contains("Telemetry"));
        assert!(svg.contains("Summary"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Telemetry"));
        assert!(typst.contains("Clay (%)"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Telemetry"));
    }

    #[test]
    fn unified_1d_2d_indexing_bracket_access_and_group_broadcasting() {
        let mut fig = subplots(2, 3);

        // 1D flat and 2D (row, col) selectors resolve to the exact same axes
        fig.axes(0).title("TL");
        fig.axes((0, 2)).title("TR");
        fig.axes((1, 0)).title("BL");
        fig.try_axes((1, 2)).expect("valid (1, 2)").title("BR");

        assert_eq!(fig[0].config.title.as_deref(), Some("TL"));
        assert_eq!(fig[(0, 2)].config.title.as_deref(), Some("TR"));
        assert_eq!(fig[3].config.title.as_deref(), Some("BL"));
        assert_eq!(fig[(1, 2)].config.title.as_deref(), Some("BR"));

        // Mutable bracket access updates AxesSpec directly
        fig[(0, 1)].set_title("TM");
        assert_eq!(fig[1].config.title.as_deref(), Some("TM"));

        // Out-of-bounds returns typed errors
        assert!(matches!(
            fig.try_axes((2, 0)),
            Err(PlotatoError::InvalidAxesCell { row: 2, col: 0 })
        ));
        assert!(matches!(
            fig.try_axes((0, 3)),
            Err(PlotatoError::InvalidAxesCell { row: 0, col: 3 })
        ));

        // Row, column, slice, and all_axes broadcasting
        assert_eq!(fig.row(1).len(), 3);
        fig.row(1).xlabel("Time (s)");
        assert_eq!(fig[(0, 0)].config.xlabel, None);
        assert_eq!(fig[(1, 0)].config.xlabel.as_deref(), Some("Time (s)"));
        assert_eq!(fig[(1, 2)].config.xlabel.as_deref(), Some("Time (s)"));

        assert_eq!(fig.col(0).len(), 2);
        fig.col(0).ylabel("Amplitude");
        assert_eq!(fig[(0, 0)].config.ylabel.as_deref(), Some("Amplitude"));
        assert_eq!(fig[(1, 0)].config.ylabel.as_deref(), Some("Amplitude"));
        assert_eq!(fig[(0, 1)].config.ylabel, None);

        fig.axes_slice(0..2).xlim(-1.0, 1.0);
        assert_eq!(fig[0].config.xlim, Some((-1.0, 1.0)));
        assert_eq!(fig[1].config.xlim, Some((-1.0, 1.0)));
        assert_eq!(fig[2].config.xlim, None);

        fig.all_axes().grid(true);
        for i in 0..6 {
            assert_eq!(fig[i].config.grid_x, Some(true));
            assert_eq!(fig[i].config.grid_y, Some(true));
        }

        // Spanning mosaic cell resolves from every covered (row, col) and positional usize
        let mut mosaic_spec = FigureSpec::subplots(2, 2);
        mosaic_spec.axes.remove(1);
        mosaic_spec.axes[0].cell.colspan = 2;
        let mut mosaic = Figure::from_spec(mosaic_spec);
        mosaic.axes((0, 1)).title("Top Span");
        assert_eq!(mosaic[(0, 0)].config.title.as_deref(), Some("Top Span"));
        assert_eq!(mosaic[(0, 1)].config.title.as_deref(), Some("Top Span"));
        assert_eq!(mosaic.row(0).len(), 1);

        // Positional usize indexing works cleanly on mosaic figures with removed cells
        // (axes ids are [0, 2, 3], so positional index 1 -> id 2, index 2 -> id 3, index 3 -> err)
        mosaic.axes(1).title("Bottom Left Mosaic");
        mosaic.axes(2).title("Bottom Right Mosaic");
        assert_eq!(mosaic[1].id, 2);
        assert_eq!(
            mosaic[1].config.title.as_deref(),
            Some("Bottom Left Mosaic")
        );
        assert_eq!(mosaic[2].id, 3);
        assert_eq!(
            mosaic[2].config.title.as_deref(),
            Some("Bottom Right Mosaic")
        );
        assert!(matches!(
            mosaic.try_axes(3),
            Err(PlotatoError::InvalidAxes(3))
        ));

        // Explicit ID lookup resolves by axes id (and rejects removed id 1)
        assert!(matches!(
            mosaic.try_axes_by_id(1),
            Err(PlotatoError::InvalidAxes(1))
        ));
        mosaic.axes_by_id(2).xlabel("By ID");
        assert_eq!(mosaic[1].config.xlabel.as_deref(), Some("By ID"));
    }

    #[test]
    fn categorical_beeswarm_grouped_box_and_grouped_violin_export() {
        let mut fig = subplots(1, 3);
        fig.size_in(10.5, 3.6);

        let g0 = [1.0, 1.05, 1.1, 1.12, 1.4, 1.9, 2.1];
        let g1 = [2.0, 2.02, 2.04, 2.1, 2.5, 2.7];
        fig.axes(0)
            .beeswarm(&[("Ctrl", &g0), ("Drug", &g1)], &BeeswarmConfig::default())
            .title("Beeswarm");

        let cats = ["Q1", "Q2", "Q3"];
        let b_a0 = [1.0, 1.5, 2.0, 2.5, 3.0];
        let b_a1 = [1.8, 2.2, 2.7, 3.1, 3.6];
        let b_a2 = [2.4, 2.9, 3.3, 3.8, 4.2];
        let b_b0 = [1.4, 1.9, 2.3, 2.8, 3.4];
        let b_b1 = [2.1, 2.6, 3.0, 3.5, 4.0];
        let b_b2 = [2.7, 3.1, 3.6, 4.1, 4.6];
        let h_a: [&[f64]; 3] = [&b_a0, &b_a1, &b_a2];
        let h_b: [&[f64]; 3] = [&b_b0, &b_b1, &b_b2];

        fig.axes(1)
            .grouped_boxplot(
                &cats,
                &[("Run A", &h_a), ("Run B", &h_b)],
                &GroupedBoxConfig::default(),
            )
            .title("Grouped Box")
            .legend(LegendLocation::UpperLeft);

        fig.axes(2)
            .grouped_violin(
                &cats,
                &[("Run A", &h_a), ("Run B", &h_b)],
                &GroupedViolinConfig::default(),
            )
            .title("Grouped Violin")
            .legend(LegendLocation::UpperLeft);

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("Beeswarm"));
        assert!(svg.contains("Grouped Box"));
        assert!(svg.contains("Grouped Violin"));
        assert!(svg.contains("Run A"));
        assert!(svg.contains("Ctrl"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
    }

    #[test]
    fn flow_and_vector_plots_export_svg_pdf_typst_html() {
        let mut fig = subplots(1, 3);
        fig.size_in(12.0, 4.0);

        // 0: Squarified treemap
        fig.axes(0)
            .treemap_config(
                &["Compute", "Storage", "Network", "Cache"],
                [48.0, 26.0, 16.0, 10.0],
                TreemapConfig {
                    show_values: true,
                    ..TreemapConfig::default()
                },
            )
            .title("Treemap");

        // 1: Layered Sankey
        let flows = vec![
            SankeyFlow::new("Budget", "Engineering", 6.0),
            SankeyFlow::new("Budget", "Research", 4.0),
            SankeyFlow::new("Engineering", "Core", 4.0),
            SankeyFlow::new("Engineering", "Tooling", 2.0),
            SankeyFlow::new("Research", "Core", 2.5),
            SankeyFlow::new("Research", "Lab", 1.5),
        ];
        fig.axes(1)
            .sankey_config(
                &flows,
                SankeyConfig {
                    show_flow_labels: true,
                    show_values: true,
                    ..SankeyConfig::default()
                },
            )
            .title("Sankey");

        // 2: Curved quiver vortex
        let n = 10usize;
        let xg: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let yg = xg.clone();
        let mut u = vec![0.0; n * n];
        let mut v = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                u[r * n + c] = -yg[r];
                v[r * n + c] = xg[c];
            }
        }
        fig.axes(2)
            .curved_quiver_config(
                &xg,
                &yg,
                &u,
                &v,
                CurvedQuiverConfig {
                    grains: Some((6, 6)),
                    colormap: Some("Viridis".to_string()),
                    ..CurvedQuiverConfig::default()
                },
            )
            .title("Curved Quiver");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Compute"));
        assert!(svg.contains("Budget"));
        assert!(svg.contains("Curved Quiver"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Compute"));
        assert!(typst.contains("Budget"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Compute"));
        assert!(html.contains("Budget"));
    }

    #[test]
    fn figure_to_embed_html_and_to_html_roundtrip() {
        let mut fig = subplots(1, 1);
        fig.suptitle("Embed Facade Check");
        fig.axes(0)
            .plot(&[0.0, 1.0, 2.0], &[1.0, 3.0, 2.0], Some("Signal"))
            .legend(LegendLocation::UpperLeft);

        let full = fig.to_html().expect("to_html");
        assert!(full.starts_with("<!doctype html>"));
        assert!(full.contains("class=\"plotato-embed\""));

        let embed = fig.to_embed_html().expect("to_embed_html");
        assert!(
            embed
                .trim_start()
                .starts_with("<div class=\"plotato-embed\"")
        );
        assert!(!embed.to_ascii_lowercase().contains("<!doctype"));
        assert!(!embed.to_ascii_lowercase().contains("<html"));
        assert!(embed.contains("data-mp-action=\"download-png\""));
    }

    #[test]
    fn raincloud_and_ridgeline_export_svg_pdf_typst_html_and_cpu_png() {
        let mut fig = subplots(1, 2);
        fig.size_in(10.0, 4.2);

        let g0: Vec<f64> = (0..48)
            .map(|i| -1.2 + 2.4 * (i as f64 / 47.0) + ((i * 5) % 4) as f64 * 0.08)
            .collect();
        let g1: Vec<f64> = (0..48)
            .map(|i| 0.4 + 2.8 * (i as f64 / 47.0) + ((i * 7) % 5) as f64 * 0.07)
            .collect();
        let g2: Vec<f64> = (0..48)
            .map(|i| 1.8 + 2.2 * (i as f64 / 47.0) - ((i * 3) % 4) as f64 * 0.09)
            .collect();
        let groups: [(&str, &[f64]); 3] = [("Baseline", &g0), ("Dose A", &g1), ("Dose B", &g2)];

        fig.axes(0)
            .raincloud(
                &groups,
                &RaincloudConfig {
                    horizontal: true,
                    show_means: true,
                    ..RaincloudConfig::default()
                },
            )
            .title("Raincloud Distribution")
            .xlabel("Response");

        fig.axes(1)
            .ridgeline(
                &groups,
                &RidgelineConfig {
                    overlap: 1.5,
                    show_medians: true,
                    colormap: Some("Viridis".to_string()),
                    ..RidgelineConfig::default()
                },
            )
            .title("Ridgeline Density")
            .xlabel("Response");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Raincloud Distribution"));
        assert!(svg.contains("Ridgeline Density"));
        assert!(svg.contains("Baseline"));
        assert!(svg.contains("Dose B"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 500);

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Raincloud Distribution"));
        assert!(typst.contains("Ridgeline Density"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Raincloud Distribution"));

        let png = fig.to_png_cpu(110.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 500);
    }

    #[test]
    fn stat_pub_plots_export_svg_pdf_typst_html_and_png_cpu() {
        let mut fig = subplots(2, 2);
        fig.size_in(10.0, 8.0)
            .suptitle("Statistical Publication Suite");
        fig.spec_mut().grid.share_x = ShareMode::None;
        fig.spec_mut().grid.share_y = ShareMode::None;

        // 0: Volcano
        let fc = [-2.5, -1.6, -0.4, 0.1, 0.7, 1.8, 3.2];
        let pv = [1e-6, 0.008, 0.02, 0.7, 0.2, 0.003, 1e-8];
        let genes = ["TP53", "BRCA1", "ACTB", "GAPDH", "MYC", "EGFR", "HER2"];
        fig.axes(0)
            .volcano(&fc, &pv, Some(&genes), &VolcanoConfig::default())
            .title("Volcano Plot")
            .legend(LegendLocation::UpperLeft);

        // 1: Forest
        let entries = vec![
            ForestEntry::new("Alpha 2021", 1.35, 1.05, 1.72).with_weight(14.0),
            ForestEntry::new("Beta 2022", 1.18, 0.94, 1.48).with_weight(25.0),
            ForestEntry::new("Gamma 2023", 1.56, 1.15, 2.10).with_weight(10.0),
        ];
        fig.axes(1)
            .forest(
                &entries,
                &ForestConfig {
                    null_value: 1.0,
                    show_pooled: true,
                    ..ForestConfig::default()
                },
            )
            .title("Meta-Analysis Forest");

        // 2: Q-Q Plot
        let samples: Vec<f64> = (0..32)
            .map(|i| {
                let p = (i as f64 + 0.5) / 32.0;
                1.5 * norm_ppf(p) + 0.4
            })
            .collect();
        fig.axes(2)
            .qqplot(&samples, &QqPlotConfig::default())
            .title("Normal Q-Q");

        // 3: Bland-Altman
        let m1 = [10.1, 12.4, 14.8, 17.2, 19.5, 21.8, 24.0, 26.3];
        let m2 = [9.7, 12.1, 14.3, 16.5, 19.0, 21.4, 23.2, 25.7];
        fig.axes(3)
            .bland_altman(&m1, &m2, &BlandAltmanConfig::default())
            .title("Bland-Altman");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("HER2"));
        assert!(svg.contains("Alpha 2021"));
        assert!(svg.contains("Theoretical Quantiles"));
        assert!(svg.contains("Mean:"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Volcano Plot"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Meta-Analysis Forest"));

        let png_cpu = fig.to_png_cpu(100.0).expect("to_png_cpu");
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn circular_and_multidim_plots_export_svg_pdf_typst_html_png_cpu() {
        let mut fig = subplots(1, 3);
        fig.size_in(12.5, 4.2);

        // 0: Native Chord Diagram
        let chord_mat = [
            0.0, 5.0, 2.0, 1.0, //
            3.0, 0.0, 4.0, 2.0, //
            1.0, 6.0, 0.0, 3.0, //
            2.0, 1.0, 3.0, 0.0, //
        ];
        fig.axes(0)
            .chord(
                &chord_mat,
                4,
                &["North", "East", "South", "West"],
                &ChordConfig::default(),
            )
            .title("Trade Flows");

        // 1: Parallel Coordinates (curved)
        let cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"];
        let r0 = [5.1, 3.5, 1.4, 0.2];
        let r1 = [4.9, 3.0, 1.4, 0.2];
        let r2 = [7.0, 3.2, 4.7, 1.4];
        let r3 = [6.3, 3.3, 6.0, 2.5];
        let rows: [&[f64]; 4] = [&r0, &r1, &r2, &r3];
        fig.axes(1)
            .parallel_coords(
                &cols,
                &rows,
                &[0, 0, 1, 2],
                &["Setosa", "Versicolor", "Virginica"],
                &ParallelCoordsConfig {
                    curved: true,
                    ..ParallelCoordsConfig::default()
                },
            )
            .title("Iris Parallel")
            .legend(LegendLocation::UpperRight);

        // 2: Radar / Spider Chart
        let s_a = [0.9, 0.75, 0.85, 0.65, 0.8];
        let s_b = [0.65, 0.92, 0.7, 0.9, 0.72];
        fig.axes(2)
            .radar(
                &["Acc", "Speed", "Mem", "Robust", "Scale"],
                &[("Model A", &s_a), ("Model B", &s_b)],
                &RadarConfig::default(),
            )
            .title("Model Profile")
            .legend(LegendLocation::UpperRight);

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("North"));
        assert!(svg.contains("Sepal L"));
        assert!(svg.contains("Setosa"));
        assert!(svg.contains("Speed"));
        assert!(svg.contains("Model A"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("North"));
        assert!(typst.contains("Model A"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Trade Flows"));

        let png_cpu = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert!(png_cpu.len() > 200);
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");
    }
}
