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

use std::path::Path;
use thiserror::Error;

pub use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AxesConfig, AxesProjection, AxesSpec, BackendKind,
    BoxGroupData, Camera3D, CardSpec, CelestialFrame, ColorNorm, ColorbarExtend, ColorbarInset,
    ColorbarInsetLoc, CoreError, FigureSpec, FormatterSpec, GeoProjection, GridCell, GridSpec,
    GuideSpec, GuideTarget, InsetSpec, Interpolation, LegendEntry, LegendLocation,
    LegendSwatchKind, LocatorSpec, PanelSpec, PatchSpec, PolarConfig, RenderBackend, RenderOptions,
    RenderOutput, SQRT3_OVER_2, ScaleKind, SecondaryAxisSpec, SeriesSpec, ShareMode, Side,
    StepMode, TernaryConfig, ThemeOverride, ViolinGroupData, WcsSpec, add_curved_arrow,
    add_rounded_rect, apply_card, apply_ternary_frame, barycentric_to_cartesian,
    barycentric_to_cartesian_slice, cartesian_to_barycentric, cartesian_to_barycentric_slice,
    is_dark_theme, rounded_rect_points,
};
pub use plotato_export_pdf::{PdfBackend, PdfError};
pub use plotato_export_svg::{SvgBackend, SvgError};
pub use plotato_export_typst::{TypstBackend, TypstError};
pub use plotato_layout::{LayoutError, LayoutResult, Rect, solve_layout};
pub use plotato_render_wgpu::{RgbaImage, WgpuError, WgpuFastBackend, WgpuQualityBackend};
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
    #[error("unsupported output format: {0}")]
    UnsupportedFormat(String),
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

    /// Obtain a chainable [`AxesHandle`] for subplot `idx`.
    ///
    /// # Panics
    /// Panics if `idx` does not match an axes id in this figure. Use [`Figure::try_axes`]
    /// for fallible access.
    pub fn axes(&mut self, idx: usize) -> AxesHandle<'_> {
        assert!(
            self.spec.axes_ref(idx).is_some(),
            "axes index {idx} out of bounds (figure has {} axes)",
            self.spec.axes.len()
        );
        AxesHandle {
            spec: &mut self.spec,
            axes_id: idx,
        }
    }

    /// Fallibly obtain a chainable [`AxesHandle`] for subplot `idx`.
    pub fn try_axes(&mut self, idx: usize) -> Result<AxesHandle<'_>, PlotatoError> {
        if self.spec.axes_ref(idx).is_none() {
            return Err(PlotatoError::InvalidAxes(idx));
        }
        Ok(AxesHandle {
            spec: &mut self.spec,
            axes_id: idx,
        })
    }

    /// Render this figure to publication vector SVG.
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        Ok(plotato_export_svg::render_svg(&self.spec)?)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via the `wgpu` GPU pipeline.
    pub fn to_png(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_render_wgpu::render_png(&self.spec, dpi)?)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`.
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_export_pdf::render_pdf(&self.spec)?)
    }

    /// Render this figure to a standalone interactive HTML5 document.
    pub fn to_html(&self) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_interactive_html(&self.spec)?)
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

        // PNG
        let png = fig.to_png(100.0).expect("to_png should succeed");
        assert!(png.len() > 200);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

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
}
