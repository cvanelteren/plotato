use std::ops::{BitOr, Bound, Div, Index, IndexMut, RangeBounds};
use std::path::Path;

use plotato_core::{
    AbcConfig, AxesSpec, ComposeNode, ComposeOptions, CoreError, FigureSpec, GuideTarget,
    LegendLocation, ShareMode, Side, StreamSeries, StreamSyncReport, TextMode, ThemeOverride,
    compose_grid as core_compose_grid, compose_h as core_compose_h,
    compose_specs as core_compose_specs, compose_v as core_compose_v,
};
use plotato_layout::{CheckOptions, CheckReport};
use plotato_render_wgpu::RgbaImage;
use plotato_style::{Color, CvdType, Theme};

use crate::axes::AxesHandle;
use crate::error::PlotatoError;
use crate::group::AxesGroup;
use crate::index::AxesIndex;

fn side_to_outer_legend_loc(side: Side) -> LegendLocation {
    match side {
        Side::Top => LegendLocation::OuterTop,
        Side::Bottom => LegendLocation::OuterBottom,
        Side::Left => LegendLocation::OuterLeft,
        Side::Right => LegendLocation::OuterRight,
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

    /// Serialize this figure to canonical `FigureSpec` 1.0 JSON (alias for [`Figure::to_json`]).
    pub fn to_spec_json(&self) -> Result<String, PlotatoError> {
        self.to_json()
    }

    /// Deserialize and validate a figure from a `FigureSpec` 1.0 JSON string.
    pub fn from_spec_json(json: &str) -> Result<Self, PlotatoError> {
        Self::from_json(json)
    }

    /// Return the semantic `FigureSpec` version string (e.g. `"1.0"`).
    pub fn spec_version(&self) -> &str {
        &self.spec.spec_version
    }

    /// Export the formal JSON Schema (Draft 2020-12) for `FigureSpec` 1.0 as pretty JSON.
    pub fn spec_schema_json() -> String {
        FigureSpec::json_schema_string()
    }

    /// Atomically apply an RFC 6902 JSON Patch string to this figure's [`FigureSpec`].
    ///
    /// If any operation or post-patch validation fails, the figure is left unchanged.
    pub fn apply_patch(&mut self, patch_json: &str) -> Result<(), PlotatoError> {
        self.spec.apply_patch(patch_json)?;
        Ok(())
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

    /// Clone this figure non-destructively into a [`ComposeNode`] leaf for patchwork composition.
    pub fn to_compose_node(&self) -> ComposeNode {
        ComposeNode::Figure(Box::new(self.spec.clone()))
    }

    /// Compose an arbitrary [`ComposeNode`] tree with [`ComposeOptions`] into a new [`Figure`].
    pub fn try_compose(root: &ComposeNode, opts: &ComposeOptions) -> Result<Self, PlotatoError> {
        let spec = core_compose_specs(root, opts)?;
        Ok(Self { spec })
    }

    /// Fallibly compose figures side-by-side (`figs[0] | figs[1] | ...`) with optional ratios
    /// and [`ComposeOptions`].
    pub fn try_compose_h(
        figs: &[&Figure],
        ratios: Option<&[f64]>,
        opts: &ComposeOptions,
    ) -> Result<Self, PlotatoError> {
        let specs: Vec<&FigureSpec> = figs.iter().map(|f| &f.spec).collect();
        let spec = core_compose_h(&specs, ratios, opts)?;
        Ok(Self { spec })
    }

    /// Fallibly compose figures top-to-bottom (`figs[0] / figs[1] / ...`) with optional ratios
    /// and [`ComposeOptions`].
    pub fn try_compose_v(
        figs: &[&Figure],
        ratios: Option<&[f64]>,
        opts: &ComposeOptions,
    ) -> Result<Self, PlotatoError> {
        let specs: Vec<&FigureSpec> = figs.iter().map(|f| &f.spec).collect();
        let spec = core_compose_v(&specs, ratios, opts)?;
        Ok(Self { spec })
    }

    /// Fallibly compose a 2D grid (rectangular or jagged rows) of optional figures where `None`
    /// acts as an empty spacer cell.
    pub fn try_compose_grid(
        rows: &[Vec<Option<&Figure>>],
        width_ratios: Option<&[f64]>,
        height_ratios: Option<&[f64]>,
        opts: &ComposeOptions,
    ) -> Result<Self, PlotatoError> {
        let spec_rows: Vec<Vec<Option<&FigureSpec>>> = rows
            .iter()
            .map(|r| r.iter().map(|opt| opt.map(|f| &f.spec)).collect())
            .collect();
        let spec = core_compose_grid(&spec_rows, width_ratios, height_ratios, opts)?;
        Ok(Self { spec })
    }

    /// Compose figures horizontally with default [`ComposeOptions`].
    pub fn compose_h(figs: &[&Figure]) -> Result<Self, PlotatoError> {
        Self::try_compose_h(figs, None, &ComposeOptions::default())
    }

    /// Compose figures vertically with default [`ComposeOptions`].
    pub fn compose_v(figs: &[&Figure]) -> Result<Self, PlotatoError> {
        Self::try_compose_v(figs, None, &ComposeOptions::default())
    }

    /// Compose a 2D grid of optional figures with ratios and [`ComposeOptions`].
    pub fn compose_grid(
        rows: &[Vec<Option<&Figure>>],
        width_ratios: Option<&[f64]>,
        height_ratios: Option<&[f64]>,
        opts: &ComposeOptions,
    ) -> Result<Self, PlotatoError> {
        Self::try_compose_grid(rows, width_ratios, height_ratios, opts)
    }

    /// Set the figure theme.
    pub fn theme(&mut self, theme: Theme) -> &mut Self {
        self.spec.theme = theme;
        self
    }

    /// Apply per-figure [`ThemeOverride`] customizations on top of the active theme.
    pub fn theme_override(&mut self, ov: ThemeOverride) -> &mut Self {
        self.spec.theme_override = Some(ov);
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

    /// Set the figure text interpretation mode (`TextMode::MathText`, `TextMode::Typst`, or `TextMode::Plain`).
    pub fn text_mode(&mut self, mode: TextMode) -> &mut Self {
        self.spec.text_mode = mode;
        self
    }

    /// Set an optional Typst preamble injected after `#set page(...)` and `#set text(...)`.
    pub fn typst_preamble(&mut self, preamble: impl Into<String>) -> &mut Self {
        let s = preamble.into();
        self.spec.typst_preamble = if s.trim().is_empty() { None } else { Some(s) };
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

    /// Set x-axis sharing mode across subplots.
    pub fn share_x(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_x = mode;
        self
    }

    /// Set y-axis sharing mode across subplots.
    pub fn share_y(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_y = mode;
        self
    }

    /// Set both x-axis and y-axis sharing modes across subplots.
    pub fn share(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_x = mode;
        self.spec.grid.share_y = mode;
        self
    }

    /// Set horizontal spacing (`wspace`) between subplot columns in typographic points.
    pub fn wspace(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.wspace_pt = Some(pt);
        self
    }

    /// Set vertical spacing (`hspace`) between subplot rows in typographic points.
    pub fn hspace(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.hspace_pt = Some(pt);
        self
    }

    /// Set both horizontal and vertical spacing between subplots in typographic points.
    pub fn space(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.wspace_pt = Some(pt);
        self.spec.grid.hspace_pt = Some(pt);
        self
    }

    /// Set relative column width ratios for the subplot grid.
    pub fn width_ratios(&mut self, ratios: impl Into<Vec<f64>>) -> &mut Self {
        self.spec.grid.width_ratios = ratios.into();
        self
    }

    /// Set relative row height ratios for the subplot grid.
    pub fn height_ratios(&mut self, ratios: impl Into<Vec<f64>>) -> &mut Self {
        self.spec.grid.height_ratios = ratios.into();
        self
    }

    /// Set outer row labels along the left side of the subplot grid.
    pub fn left_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.left_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Set outer row labels along the right side of the subplot grid.
    pub fn right_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.right_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Set outer column labels along the top of the subplot grid.
    pub fn top_labels(&mut self, labels: impl IntoIterator<Item = impl Into<String>>) -> &mut Self {
        self.spec.grid.top_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Set outer column labels along the bottom of the subplot grid.
    pub fn bottom_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.bottom_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Attach a figure-level outer legend on `side` collecting entries across all subplots.
    pub fn legend(&mut self, side: Side) -> &mut Self {
        self.spec.add_legend(
            GuideTarget::Figure,
            side_to_outer_legend_loc(side),
            None,
            None,
        );
        self
    }

    /// Attach a spanning outer legend across grid cells `(row_start..=row_end, col_start..=col_end)`
    /// placed on `side`.
    pub fn legend_span(
        &mut self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        side: Side,
    ) -> &mut Self {
        self.spec.add_legend(
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            },
            side_to_outer_legend_loc(side),
            None,
            None,
        );
        self
    }

    /// Attach a figure-level outer colorbar on `side`.
    pub fn colorbar(
        &mut self,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        self.spec
            .add_colorbar(GuideTarget::Figure, side, cmap, vmin, vmax, label);
        self
    }

    /// Attach a spanning outer colorbar across grid cells `(row_start..=row_end, col_start..=col_end)`
    /// placed on `side`.
    #[allow(clippy::too_many_arguments)]
    pub fn colorbar_span(
        &mut self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        self.spec.add_colorbar(
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            },
            side,
            cmap,
            vmin,
            vmax,
            label,
        );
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

    /// Sync a standalone [`StreamSeries`] created via [`AxesHandle::stream_line`] into this figure
    /// in-place with zero steady-state heap allocations.
    pub fn sync_stream(
        &mut self,
        stream: &mut StreamSeries,
    ) -> Result<StreamSyncReport, PlotatoError> {
        Ok(stream.sync_into_spec(&mut self.spec, None)?)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via `wgpu`, automatically falling back
    /// to the pure-Rust CPU rasterizer when no suitable GPU adapter is available (or when
    /// compiled without the `wgpu` feature).
    pub fn to_png(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        let opts = plotato_core::RenderOptions::quality(dpi);
        Ok(plotato_render_wgpu::render_png_auto_with_options(
            &self.spec, &opts,
        )?)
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

    /// Run Plotato's pure-Rust publication & accessibility linter with default [`CheckOptions`].
    pub fn check(&self) -> CheckReport {
        plotato_layout::check_figure(&self.spec)
    }

    /// Run Plotato's pure-Rust publication & accessibility linter with custom [`CheckOptions`].
    pub fn check_with(&self, opts: &CheckOptions) -> CheckReport {
        plotato_layout::lint::check_figure_or_error(&self.spec, opts)
    }

    /// Fallibly run Plotato's publication & accessibility linter, returning an error on
    /// invalid [`CheckOptions`] (such as an unknown journal preset or out-of-range severity).
    pub fn try_check_with(&self, opts: &CheckOptions) -> Result<CheckReport, PlotatoError> {
        Ok(plotato_layout::check_figure_with(&self.spec, opts)?)
    }

    /// Run Plotato's publication QA engine in strict mode (warnings also fail `report.ok`).
    pub fn check_strict(&self) -> CheckReport {
        let opts = CheckOptions {
            strict: true,
            ..CheckOptions::default()
        };
        plotato_layout::lint::check_figure_or_error(&self.spec, &opts)
    }

    /// Run Plotato's publication QA engine against a named journal or page preset
    /// (e.g. `"nature"`, `"science"`, `"pnas"`, `"a4"`, `"single_col"`, `"double_col"`).
    pub fn check_journal(&self, journal: &str, strict: bool) -> Result<CheckReport, PlotatoError> {
        let opts = CheckOptions {
            journal: Some(journal.to_string()),
            strict,
            ..CheckOptions::default()
        };
        Ok(plotato_layout::check_figure_with(&self.spec, &opts)?)
    }

    /// Render this figure at `dpi` via the pure-Rust CPU rasterizer and apply physiologically
    /// accurate Color Vision Deficiency simulation (`cvd`, `severity` in `[0.0, 1.0]`) directly
    /// to the rendered RGBA pixels before PNG encoding.
    pub fn to_cvd_png(
        &self,
        cvd: CvdType,
        severity: f64,
        dpi: f64,
    ) -> Result<Vec<u8>, PlotatoError> {
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(CoreError::InvalidSpec(format!(
                "CVD severity must be finite and in [0.0, 1.0], got {severity}"
            ))
            .into());
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(
                CoreError::InvalidSpec(format!("dpi must be finite and > 0.0, got {dpi}")).into(),
            );
        }
        let mut img = self.to_rgba_cpu(dpi)?;
        plotato_style::simulate_cvd_rgba_buffer(&mut img.pixels, cvd, severity);
        Ok(plotato_render_wgpu::encode_png(&img)?)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`.
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_export_pdf::render_pdf(&self.spec)?)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`,
    /// optionally disabling Flate content-stream compression (`compress = false`)
    /// for faster export at the cost of larger output size.
    pub fn to_pdf_with_compression(&self, compress: bool) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_export_pdf::render_pdf_with_compression(
            &self.spec, compress,
        )?)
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

    /// Render this figure to an embeddable HTML fragment with explicit options for
    /// omitting/inlining the shared JS runtime and overriding the container background color.
    pub fn to_embed_html_with_options(
        &self,
        include_js: bool,
        facecolor: Option<Color>,
    ) -> Result<String, PlotatoError> {
        let opts = plotato_wasm::EmbedHtmlOptions {
            include_js,
            facecolor,
            linked_brush: false,
            ..plotato_wasm::EmbedHtmlOptions::default()
        };
        Ok(plotato_wasm::render_embed_html_with_options(
            &self.spec, &opts,
        )?)
    }

    /// Render this figure to an embeddable HTML fragment with full [`plotato_wasm::EmbedHtmlOptions`]
    /// (including `linked_brush` cross-panel selection).
    pub fn to_embed_html_configured(
        &self,
        opts: &plotato_wasm::EmbedHtmlOptions,
    ) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_embed_html_with_options(
            &self.spec, opts,
        )?)
    }

    /// Render this figure to a self-contained Typst document with native math typesetting.
    pub fn to_typst(&self) -> Result<String, PlotatoError> {
        Ok(plotato_export_typst::render_typst(&self.spec)?)
    }

    /// Render this figure to Typst source using explicit [`plotato_export_typst::TypstExportOptions`].
    pub fn to_typst_with_options(
        &self,
        options: plotato_export_typst::TypstExportOptions,
    ) -> Result<String, PlotatoError> {
        Ok(plotato_export_typst::render_typst_with_options(
            &self.spec, options,
        )?)
    }

    /// Render this figure as a Typst SVG passthrough fragment (`standalone = false`) or
    /// standalone Typst document (`standalone = true`), preserving Plotato's vector SVG
    /// text and mathtext metrics verbatim.
    pub fn to_typst_svg_passthrough(&self, standalone: bool) -> Result<String, PlotatoError> {
        Ok(plotato_export_typst::render_typst_svg_passthrough(
            &self.spec, standalone,
        )?)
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

/// Extension methods turning a [`ComposeNode`] patchwork tree into a composed [`Figure`].
pub trait ComposeNodeExt {
    /// Fallibly compose this patchwork tree using default [`ComposeOptions`].
    fn try_compose(&self) -> Result<Figure, PlotatoError>;

    /// Fallibly compose this patchwork tree with explicit [`ComposeOptions`].
    fn try_compose_with(&self, opts: &ComposeOptions) -> Result<Figure, PlotatoError>;

    /// Compose this patchwork tree using default [`ComposeOptions`], panicking on invalid layout.
    fn compose(&self) -> Figure {
        self.try_compose()
            .expect("figure composition failed (use `.try_compose()` for fallible handling)")
    }

    /// Compose this patchwork tree with explicit [`ComposeOptions`], panicking on invalid layout.
    fn compose_with(&self, opts: &ComposeOptions) -> Figure {
        self.try_compose_with(opts)
            .expect("figure composition failed (use `.try_compose_with()` for fallible handling)")
    }
}

impl ComposeNodeExt for ComposeNode {
    fn try_compose(&self) -> Result<Figure, PlotatoError> {
        Figure::try_compose(self, &ComposeOptions::default())
    }

    fn try_compose_with(&self, opts: &ComposeOptions) -> Result<Figure, PlotatoError> {
        Figure::try_compose(self, opts)
    }
}

impl From<Figure> for ComposeNode {
    fn from(fig: Figure) -> Self {
        ComposeNode::Figure(Box::new(fig.spec))
    }
}

impl From<&Figure> for ComposeNode {
    fn from(fig: &Figure) -> Self {
        fig.to_compose_node()
    }
}

// Infallible horizontal (`|`) patchwork tree operators returning `ComposeNode`.
impl BitOr<&Figure> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        self.to_compose_node() | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        ComposeNode::from(self) | ComposeNode::from(rhs)
    }
}

impl BitOr<&Figure> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        ComposeNode::from(self) | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        self.to_compose_node() | ComposeNode::from(rhs)
    }
}

impl BitOr<ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> ComposeNode {
        self.to_compose_node() | rhs
    }
}

impl BitOr<&ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> ComposeNode {
        self.to_compose_node() | rhs.clone()
    }
}

impl BitOr<ComposeNode> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> ComposeNode {
        ComposeNode::from(self) | rhs
    }
}

impl BitOr<&ComposeNode> for Figure {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> ComposeNode {
        ComposeNode::from(self) | rhs.clone()
    }
}

impl BitOr<&Figure> for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        self | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        self | ComposeNode::from(rhs)
    }
}

impl BitOr<&Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &Figure) -> ComposeNode {
        self.clone() | rhs.to_compose_node()
    }
}

impl BitOr<Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: Figure) -> ComposeNode {
        self.clone() | ComposeNode::from(rhs)
    }
}

// Infallible vertical (`/`) patchwork tree operators returning `ComposeNode`.
impl Div<&Figure> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        self.to_compose_node() / rhs.to_compose_node()
    }
}

impl Div<Figure> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        ComposeNode::from(self) / ComposeNode::from(rhs)
    }
}

impl Div<&Figure> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        ComposeNode::from(self) / rhs.to_compose_node()
    }
}

impl Div<Figure> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        self.to_compose_node() / ComposeNode::from(rhs)
    }
}

impl Div<ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> ComposeNode {
        self.to_compose_node() / rhs
    }
}

impl Div<&ComposeNode> for &Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> ComposeNode {
        self.to_compose_node() / rhs.clone()
    }
}

impl Div<ComposeNode> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> ComposeNode {
        ComposeNode::from(self) / rhs
    }
}

impl Div<&ComposeNode> for Figure {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> ComposeNode {
        ComposeNode::from(self) / rhs.clone()
    }
}

impl Div<&Figure> for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        self / rhs.to_compose_node()
    }
}

impl Div<Figure> for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        self / ComposeNode::from(rhs)
    }
}

impl Div<&Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &Figure) -> ComposeNode {
        self.clone() / rhs.to_compose_node()
    }
}

impl Div<Figure> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: Figure) -> ComposeNode {
        self.clone() / ComposeNode::from(rhs)
    }
}

/// Return the shared zero-dependency JavaScript runtime defining `window.__plotatoInitEmbed`
/// for pages embedding multiple figures with `include_js = false`.
pub fn embed_html_runtime_js() -> &'static str {
    plotato_wasm::embed_runtime_js()
}
