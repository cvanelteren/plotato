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
///
/// Owns a serializable [`FigureSpec`] grid, provides chainable subplot access via
/// [`Figure::axes`] and [`Figure::all_axes`], and exports to SVG, PDF, Typst, PNG,
/// and interactive HTML.
///
/// # Examples
/// ```
/// use plotato::{Figure, Theme};
///
/// let mut fig = Figure::new(1, 2);
/// fig.theme(Theme::nature()).suptitle("Harmonic Modes");
/// fig.axes(0).plot(&[0.0, 0.5, 1.0, 1.5], &[0.0, 0.84, 0.91, 0.14], Some("Mode 1"));
/// assert_eq!(fig.spec().axes.len(), 2);
/// ```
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
///
/// # Arguments
/// - `nrows`: Number of subplot rows (`>= 1`).
/// - `ncols`: Number of subplot columns (`>= 1`).
///
/// # Examples
/// ```
/// use plotato::subplots;
///
/// let mut fig = subplots(1, 2);
/// fig.suptitle("Coupled Oscillator Diagnostics");
/// assert_eq!(fig.spec().axes.len(), 2);
/// ```
pub fn subplots(nrows: usize, ncols: usize) -> Figure {
    Figure {
        spec: FigureSpec::subplots(nrows, ncols),
    }
}

impl Figure {
    /// Construct a new `nrows x ncols` figure (alias for [`subplots`]).
    ///
    /// # Arguments
    /// - `nrows`: Number of subplot rows (`>= 1`).
    /// - `ncols`: Number of subplot columns (`>= 1`).
    ///
    /// # Examples
    /// ```
    /// use plotato::Figure;
    ///
    /// let mut fig = Figure::new(2, 2);
    /// fig.suptitle("Sensor Grid ($2 \\times 2$)");
    /// assert_eq!(fig.spec().axes.len(), 4);
    /// assert_eq!(fig.spec().grid.nrows, 2);
    /// ```
    pub fn new(nrows: usize, ncols: usize) -> Self {
        subplots(nrows, ncols)
    }

    /// Wrap an existing [`FigureSpec`] in an ergonomic [`Figure`] handle.
    ///
    /// # Arguments
    /// - `spec`: Declarative [`FigureSpec`] to wrap.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Figure, FigureSpec};
    ///
    /// let spec = FigureSpec::subplots(1, 1);
    /// let fig = Figure::from_spec(spec);
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn from_spec(spec: FigureSpec) -> Self {
        Self { spec }
    }

    /// Deserialize and validate a figure from a JSON [`FigureSpec`].
    ///
    /// # Arguments
    /// - `json`: Serialized `FigureSpec` JSON string.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Figure, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let json = fig.to_json().unwrap();
    /// let restored = Figure::from_json(&json).unwrap();
    /// assert_eq!(restored.spec().axes.len(), 1);
    /// ```
    pub fn from_json(json: &str) -> Result<Self, PlotatoError> {
        let spec = FigureSpec::from_json(json).map_err(CoreError::from)?;
        spec.validate()?;
        Ok(Self { spec })
    }

    /// Serialize this figure to pretty-printed JSON.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let json = fig.to_json().unwrap();
    /// assert!(json.contains("\"spec_version\""));
    /// ```
    pub fn to_json(&self) -> Result<String, PlotatoError> {
        self.spec
            .to_json()
            .map_err(|e| PlotatoError::Core(CoreError::from(e)))
    }

    /// Serialize this figure to canonical `FigureSpec` 1.0 JSON (alias for [`Figure::to_json`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let json = fig.to_spec_json().unwrap();
    /// assert!(json.contains("\"schema_version\""));
    /// ```
    pub fn to_spec_json(&self) -> Result<String, PlotatoError> {
        self.to_json()
    }

    /// Deserialize and validate a figure from a `FigureSpec` 1.0 JSON string.
    ///
    /// # Arguments
    /// - `json`: Canonical `FigureSpec` 1.0 JSON document.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Figure, subplots};
    ///
    /// let json = subplots(1, 1).to_spec_json().unwrap();
    /// let restored = Figure::from_spec_json(&json).unwrap();
    /// assert_eq!(restored.spec_version(), "1.0");
    /// ```
    pub fn from_spec_json(json: &str) -> Result<Self, PlotatoError> {
        Self::from_json(json)
    }

    /// Return the semantic `FigureSpec` version string (e.g. `"1.0"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let ver = fig.spec_version();
    /// assert_eq!(ver, "1.0");
    /// assert!(!ver.is_empty());
    /// ```
    pub fn spec_version(&self) -> &str {
        &self.spec.spec_version
    }

    /// Export the formal JSON Schema (Draft 2020-12) for `FigureSpec` 1.0 as pretty JSON.
    ///
    /// # Examples
    /// ```
    /// use plotato::Figure;
    ///
    /// let schema = Figure::spec_schema_json();
    /// assert!(schema.contains("FigureSpec"));
    /// assert!(schema.starts_with('{'));
    /// assert!(schema.len() > 100);
    /// ```
    pub fn spec_schema_json() -> String {
        FigureSpec::json_schema_string()
    }

    /// Atomically apply an RFC 6902 JSON Patch string to this figure's [`FigureSpec`].
    ///
    /// If any operation or post-patch validation fails, the figure is left unchanged.
    ///
    /// # Arguments
    /// - `patch_json`: JSON array of RFC 6902 patch operations (e.g. `[{"op":"replace","path":"/dpi","value":300.0}]`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.apply_patch(r#"[{"op":"replace","path":"/dpi","value":300.0}]"#).unwrap();
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn apply_patch(&mut self, patch_json: &str) -> Result<(), PlotatoError> {
        self.spec.apply_patch(patch_json)?;
        Ok(())
    }

    /// Borrow the underlying [`FigureSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 2);
    /// let spec = fig.spec();
    /// assert_eq!(spec.grid.ncols, 2);
    /// assert_eq!(spec.axes.len(), 2);
    /// ```
    pub fn spec(&self) -> &FigureSpec {
        &self.spec
    }

    /// Mutably borrow the underlying [`FigureSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.spec_mut().dpi = 300.0;
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn spec_mut(&mut self) -> &mut FigureSpec {
        &mut self.spec
    }

    /// Consume this wrapper and return the underlying [`FigureSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.suptitle("Spectrometer Calibration");
    /// let spec = fig.into_spec();
    /// assert_eq!(spec.axes.len(), 1);
    /// ```
    pub fn into_spec(self) -> FigureSpec {
        self.spec
    }

    /// Clone this figure non-destructively into a [`ComposeNode`] leaf for patchwork composition.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ComposeNodeExt, subplots};
    ///
    /// let left = subplots(1, 1);
    /// let right = subplots(1, 1);
    /// let combined = (left.to_compose_node() | right.to_compose_node()).compose();
    /// assert_eq!(combined.spec().axes.len(), 2);
    /// ```
    pub fn to_compose_node(&self) -> ComposeNode {
        ComposeNode::Figure(Box::new(self.spec.clone()))
    }

    /// Compose an arbitrary [`ComposeNode`] tree with [`ComposeOptions`] into a new [`Figure`].
    ///
    /// # Arguments
    /// - `root`: Root patchwork [`ComposeNode`] tree built via `|` and `/`.
    /// - `opts`: Composition layout, spacing, and lettering options.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ComposeOptions, Figure, subplots};
    ///
    /// let a = subplots(1, 1);
    /// let b = subplots(1, 1);
    /// let tree = &a | &b;
    /// let composed = Figure::try_compose(&tree, &ComposeOptions::default()).unwrap();
    /// assert_eq!(composed.spec().axes.len(), 2);
    /// ```
    pub fn try_compose(root: &ComposeNode, opts: &ComposeOptions) -> Result<Self, PlotatoError> {
        let spec = core_compose_specs(root, opts)?;
        Ok(Self { spec })
    }

    /// Fallibly compose figures side-by-side (`figs[0] | figs[1] | ...`) with optional ratios
    /// and [`ComposeOptions`].
    ///
    /// # Arguments
    /// - `figs`: Slice of figure references arranged left to right.
    /// - `ratios`: Optional relative horizontal width weights matching `figs.len()`.
    /// - `opts`: Patchwork [`ComposeOptions`] controlling padding and panel labels.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ComposeOptions, Figure, subplots};
    ///
    /// let a = subplots(1, 1);
    /// let b = subplots(1, 1);
    /// let row = Figure::try_compose_h(&[&a, &b], Some(&[2.0, 1.0]), &ComposeOptions::default()).unwrap();
    /// assert_eq!(row.spec().axes.len(), 2);
    /// ```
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
    ///
    /// # Arguments
    /// - `figs`: Slice of figure references stacked top to bottom.
    /// - `ratios`: Optional relative vertical height weights matching `figs.len()`.
    /// - `opts`: Patchwork [`ComposeOptions`] controlling padding and panel labels.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ComposeOptions, Figure, subplots};
    ///
    /// let top = subplots(1, 1);
    /// let bot = subplots(1, 1);
    /// let col = Figure::try_compose_v(&[&top, &bot], Some(&[1.5, 1.0]), &ComposeOptions::default()).unwrap();
    /// assert_eq!(col.spec().axes.len(), 2);
    /// ```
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
    ///
    /// # Arguments
    /// - `rows`: 2D slice of rows containing `Some(&Figure)` entries or `None` spacers.
    /// - `width_ratios`: Optional relative column width weights.
    /// - `height_ratios`: Optional relative row height weights.
    /// - `opts`: Patchwork [`ComposeOptions`] controlling padding and panel labels.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ComposeOptions, Figure, subplots};
    ///
    /// let a = subplots(1, 1);
    /// let b = subplots(1, 1);
    /// let grid = Figure::try_compose_grid(
    ///     &[vec![Some(&a), None], vec![None, Some(&b)]],
    ///     None,
    ///     None,
    ///     &ComposeOptions::default(),
    /// )
    /// .unwrap();
    /// assert_eq!(grid.spec().axes.len(), 2);
    /// ```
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
    ///
    /// # Arguments
    /// - `figs`: Slice of figure references arranged side by side.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Figure, subplots};
    ///
    /// let a = subplots(1, 1);
    /// let b = subplots(1, 1);
    /// let combined = Figure::compose_h(&[&a, &b]).unwrap();
    /// assert_eq!(combined.spec().axes.len(), 2);
    /// ```
    pub fn compose_h(figs: &[&Figure]) -> Result<Self, PlotatoError> {
        Self::try_compose_h(figs, None, &ComposeOptions::default())
    }

    /// Compose figures vertically with default [`ComposeOptions`].
    ///
    /// # Arguments
    /// - `figs`: Slice of figure references stacked top to bottom.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Figure, subplots};
    ///
    /// let top = subplots(1, 1);
    /// let bottom = subplots(1, 1);
    /// let combined = Figure::compose_v(&[&top, &bottom]).unwrap();
    /// assert_eq!(combined.spec().axes.len(), 2);
    /// ```
    pub fn compose_v(figs: &[&Figure]) -> Result<Self, PlotatoError> {
        Self::try_compose_v(figs, None, &ComposeOptions::default())
    }

    /// Compose a 2D grid of optional figures with ratios and [`ComposeOptions`].
    ///
    /// # Arguments
    /// - `rows`: 2D slice of rows containing `Some(&Figure)` cells or `None` spacers.
    /// - `width_ratios`: Optional relative column width weights.
    /// - `height_ratios`: Optional relative row height weights.
    /// - `opts`: Patchwork [`ComposeOptions`] controlling padding and panel labels.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ComposeOptions, Figure, subplots};
    ///
    /// let a = subplots(1, 1);
    /// let b = subplots(1, 1);
    /// let plate = Figure::compose_grid(&[vec![Some(&a), Some(&b)]], None, None, &ComposeOptions::default()).unwrap();
    /// assert_eq!(plate.spec().axes.len(), 2);
    /// ```
    pub fn compose_grid(
        rows: &[Vec<Option<&Figure>>],
        width_ratios: Option<&[f64]>,
        height_ratios: Option<&[f64]>,
        opts: &ComposeOptions,
    ) -> Result<Self, PlotatoError> {
        Self::try_compose_grid(rows, width_ratios, height_ratios, opts)
    }

    /// Set the figure publication [`Theme`].
    ///
    /// # Arguments
    /// - `theme`: Base [`Theme`] providing typography, colors, ticks, and margins.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Theme, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.theme(Theme::nature());
    /// fig.axes(0).title("Nature Preset");
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn theme(&mut self, theme: Theme) -> &mut Self {
        self.spec.theme = theme;
        self
    }

    /// Apply per-figure [`ThemeOverride`] customizations on top of the active theme.
    ///
    /// # Arguments
    /// - `ov`: Optional field overrides layered over the base theme.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ThemeOverride, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let ov = ThemeOverride { font_size: Some(10.0), ..ThemeOverride::default() };
    /// fig.theme_override(ov);
    /// fig.axes(0).title("Custom Typography");
    /// ```
    pub fn theme_override(&mut self, ov: ThemeOverride) -> &mut Self {
        self.spec.theme_override = Some(ov);
        self
    }

    /// Set an explicit figure canvas size `(width_in, height_in)` in inches.
    ///
    /// # Arguments
    /// - `width_in`: Total figure width in inches.
    /// - `height_in`: Total figure height in inches.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.size_in(7.2, 3.4);
    /// assert_eq!(fig.spec().size_in, Some((7.2, 3.4)));
    /// ```
    pub fn size_in(&mut self, width_in: f64, height_in: f64) -> &mut Self {
        self.spec.size_in = Some((width_in, height_in));
        self
    }

    /// Set the default rasterization DPI used by [`Figure::save`] for `.png` files.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch (e.g. `300.0` for print).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.dpi(300.0);
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn dpi(&mut self, dpi: f64) -> &mut Self {
        self.spec.dpi = dpi;
        self
    }

    /// Set the figure super-title (`suptitle`) displayed above the entire subplot grid.
    ///
    /// # Arguments
    /// - `s`: Super-title text string.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.suptitle("Enzyme Kinetics Across Temperatures ($T$)");
    /// fig.axes(0).xlabel("Substrate ($[S]$, mM)");
    /// assert_eq!(fig.spec().suptitle.as_deref(), Some("Enzyme Kinetics Across Temperatures ($T$)"));
    /// ```
    pub fn suptitle(&mut self, s: impl Into<String>) -> &mut Self {
        self.spec.suptitle = Some(s.into());
        self
    }

    /// Set the figure text interpretation mode (`TextMode::MathText`, `TextMode::Typst`, or `TextMode::Plain`).
    ///
    /// # Arguments
    /// - `mode`: Markup parser used for titles, labels, tick labels, and annotations.
    ///
    /// # Examples
    /// ```
    /// use plotato::{TextMode, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.text_mode(TextMode::MathText);
    /// fig.axes(0).xlabel("Energy ($E$, eV)");
    /// assert_eq!(fig.spec().text_mode, TextMode::MathText);
    /// ```
    pub fn text_mode(&mut self, mode: TextMode) -> &mut Self {
        self.spec.text_mode = mode;
        self
    }

    /// Set an optional Typst preamble injected after `#set page(...)` and `#set text(...)`.
    ///
    /// # Arguments
    /// - `preamble`: Typst header markup (empty/whitespace clears the preamble).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.typst_preamble("#set math.equation(numbering: none)");
    /// fig.axes(0).title("Hamiltonian Spectrum");
    /// assert!(fig.spec().typst_preamble.is_some());
    /// ```
    pub fn typst_preamble(&mut self, preamble: impl Into<String>) -> &mut Self {
        let s = preamble.into();
        self.spec.typst_preamble = if s.trim().is_empty() { None } else { Some(s) };
        self
    }

    /// Enable automatic panel lettering (e.g. `"a"`, `"(a)"`, `"A."`).
    ///
    /// # Arguments
    /// - `style`: Label format template applied sequentially across subplots.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.abc("(a)");
    /// fig.axes(0).title("Control");
    /// assert!(fig.spec().abc.is_some());
    /// ```
    pub fn abc(&mut self, style: impl Into<String>) -> &mut Self {
        self.spec.abc = Some(AbcConfig {
            style: style.into(),
            ..AbcConfig::default()
        });
        self
    }

    /// Set x-axis limit and tick-label sharing mode across subplots.
    ///
    /// # Arguments
    /// - `mode`: Sharing policy ([`ShareMode::None`], `Auto`, `All`, `Row`, or `Col`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ShareMode, subplots};
    ///
    /// let mut fig = subplots(2, 1);
    /// fig.share_x(ShareMode::Col);
    /// fig.axes(1).xlabel("Elapsed Time ($t$, s)");
    /// assert_eq!(fig.spec().grid.share_x, ShareMode::Col);
    /// ```
    pub fn share_x(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_x = mode;
        self
    }

    /// Set y-axis limit and tick-label sharing mode across subplots.
    ///
    /// # Arguments
    /// - `mode`: Sharing policy ([`ShareMode::None`], `Auto`, `All`, `Row`, or `Col`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ShareMode, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.share_y(ShareMode::Row);
    /// fig.axes(0).ylabel("Normalized Yield ($y$)");
    /// assert_eq!(fig.spec().grid.share_y, ShareMode::Row);
    /// ```
    pub fn share_y(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_y = mode;
        self
    }

    /// Set both x-axis and y-axis sharing modes across subplots.
    ///
    /// # Arguments
    /// - `mode`: Sharing policy applied simultaneously to both axes.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ShareMode, subplots};
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.share(ShareMode::All);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.share_x, ShareMode::All);
    /// ```
    pub fn share(&mut self, mode: ShareMode) -> &mut Self {
        self.spec.grid.share_x = mode;
        self.spec.grid.share_y = mode;
        self
    }

    /// Set horizontal spacing (`wspace`) between subplot columns in typographic points.
    ///
    /// # Arguments
    /// - `pt`: Column gutter width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.wspace(18.0);
    /// fig.axes(0).title("Baseline");
    /// assert_eq!(fig.spec().grid.wspace_pt, Some(18.0));
    /// ```
    pub fn wspace(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.wspace_pt = Some(pt);
        self
    }

    /// Set vertical spacing (`hspace`) between subplot rows in typographic points.
    ///
    /// # Arguments
    /// - `pt`: Row gutter height in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 1);
    /// fig.hspace(16.0);
    /// fig.axes(0).title("Upper Band");
    /// assert_eq!(fig.spec().grid.hspace_pt, Some(16.0));
    /// ```
    pub fn hspace(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.hspace_pt = Some(pt);
        self
    }

    /// Set both horizontal and vertical spacing between subplots in typographic points.
    ///
    /// # Arguments
    /// - `pt`: Uniform column and row gutter spacing in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.space(14.0);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.wspace_pt, Some(14.0));
    /// ```
    pub fn space(&mut self, pt: f64) -> &mut Self {
        self.spec.grid.wspace_pt = Some(pt);
        self.spec.grid.hspace_pt = Some(pt);
        self
    }

    /// Set relative column width ratios for the subplot grid.
    ///
    /// # Arguments
    /// - `ratios`: Positive column weights matching `grid.ncols`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.width_ratios([2.0, 1.0]);
    /// fig.axes(0).title("Main Spectrum");
    /// assert_eq!(fig.spec().grid.width_ratios, vec![2.0, 1.0]);
    /// ```
    pub fn width_ratios(&mut self, ratios: impl Into<Vec<f64>>) -> &mut Self {
        self.spec.grid.width_ratios = ratios.into();
        self
    }

    /// Set relative row height ratios for the subplot grid.
    ///
    /// # Arguments
    /// - `ratios`: Positive row weights matching `grid.nrows`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 1);
    /// fig.height_ratios([3.0, 1.0]);
    /// fig.axes(1).ylabel("Residual ($r$)");
    /// assert_eq!(fig.spec().grid.height_ratios, vec![3.0, 1.0]);
    /// ```
    pub fn height_ratios(&mut self, ratios: impl Into<Vec<f64>>) -> &mut Self {
        self.spec.grid.height_ratios = ratios.into();
        self
    }

    /// Set outer row labels along the left side of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Row label strings aligned with grid rows from top to bottom.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.left_labels(["Control", "Treated"]);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.left_labels.len(), 2);
    /// ```
    pub fn left_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.left_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Set outer row labels along the right side of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Row label strings aligned with grid rows from top to bottom.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.right_labels(["298 K", "340 K"]);
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().grid.right_labels.len(), 2);
    /// ```
    pub fn right_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.right_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Set outer column labels along the top of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Column label strings aligned with grid columns from left to right.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.top_labels(["Model A", "Model B"]);
    /// fig.all_axes().xlabel("Time ($t$, s)");
    /// assert_eq!(fig.spec().grid.top_labels.len(), 2);
    /// ```
    pub fn top_labels(&mut self, labels: impl IntoIterator<Item = impl Into<String>>) -> &mut Self {
        self.spec.grid.top_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Set outer column labels along the bottom of the subplot grid.
    ///
    /// # Arguments
    /// - `labels`: Column label strings aligned with grid columns from left to right.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.bottom_labels(["Low Noise", "High Noise"]);
    /// fig.all_axes().ylabel("SNR (dB)");
    /// assert_eq!(fig.spec().grid.bottom_labels.len(), 2);
    /// ```
    pub fn bottom_labels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec.grid.bottom_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Attach a figure-level outer legend on `side` collecting entries across all subplots.
    ///
    /// # Arguments
    /// - `side`: Outer figure edge ([`Side::Top`], `Bottom`, `Left`, or `Right`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.axes(0).plot(&[0.0, 2.5, 5.0], &[1.0, 0.6, 0.35], Some("Decay"));
    /// fig.legend(Side::Bottom);
    /// ```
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
    ///
    /// # Arguments
    /// - `row_start`: First zero-based row covered by the legend span.
    /// - `row_end`: Last zero-based row (inclusive) covered by the legend span.
    /// - `col_start`: First zero-based column covered by the legend span.
    /// - `col_end`: Last zero-based column (inclusive) covered by the legend span.
    /// - `side`: Outer edge along which the spanning legend is docked.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.2, 0.7, 0.5], Some("Run A"));
    /// fig.legend_span(0, 0, 0, 1, Side::Top);
    /// assert_eq!(fig.spec().axes.len(), 4);
    /// ```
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
    ///
    /// # Arguments
    /// - `side`: Outer figure edge where the colorbar is placed.
    /// - `cmap`: Colormap name (e.g. `"Viridis"`, `"IceFire"`).
    /// - `vmin`: Minimum scalar value mapped to the bottom/left of the colorbar.
    /// - `vmax`: Maximum scalar value mapped to the top/right of the colorbar.
    /// - `label`: Optional physical quantity label displayed along the colorbar.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.colorbar(Side::Right, "Viridis", -2.0, 2.0, Some("Anomaly ($\\Delta T$, K)"));
    /// fig.all_axes().xlabel("Longitude ($\\lambda$, deg)");
    /// assert_eq!(fig.spec().axes.len(), 2);
    /// ```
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
    ///
    /// # Arguments
    /// - `row_start`: First zero-based row covered by the colorbar span.
    /// - `row_end`: Last zero-based row (inclusive) covered by the colorbar span.
    /// - `col_start`: First zero-based column covered by the colorbar span.
    /// - `col_end`: Last zero-based column (inclusive) covered by the colorbar span.
    /// - `side`: Outer edge along which the spanning colorbar is docked.
    /// - `cmap`: Colormap name (e.g. `"Magma"`, `"IceFire"`).
    /// - `vmin`: Lower scalar bound of the color mapping.
    /// - `vmax`: Upper scalar bound of the color mapping.
    /// - `label`: Optional physical quantity label displayed alongside the bar.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.colorbar_span(0, 1, 1, 1, Side::Right, "Magma", 0.0, 100.0, Some("Flux ($F$)"));
    /// fig.all_axes().grid(true);
    /// assert_eq!(fig.spec().axes.len(), 4);
    /// ```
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
    /// # Arguments
    /// - `idx`: Zero-based flat index `usize` or `(row, col)` grid coordinate.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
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
    ///
    /// # Arguments
    /// - `idx`: Zero-based flat index `usize` or `(row, col)` grid coordinate.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// assert!(fig.try_axes((0, 1)).is_ok());
    /// assert!(fig.try_axes((2, 0)).is_err());
    /// ```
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
    /// # Arguments
    /// - `id`: Unique numeric axes identifier.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.axes_by_id(1)
    ///     .title("Secondary Panel")
    ///     .xlabel("Frequency ($f$, Hz)");
    /// ```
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
    ///
    /// # Arguments
    /// - `id`: Unique numeric axes identifier.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// assert!(fig.try_axes_by_id(0).is_ok());
    /// assert!(fig.try_axes_by_id(99).is_err());
    /// ```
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
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.all_axes()
    ///     .grid(true)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn all_axes(&mut self) -> AxesGroup<'_> {
        let ids = self.spec.axes.iter().map(|ax| ax.id).collect();
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across all unique subplots intersecting `row` (0-based),
    /// matching Python's `axs[row, :]`.
    ///
    /// # Arguments
    /// - `row`: Zero-based grid row index.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.row(1)
    ///     .xlabel("Frequency ($f$, Hz)")
    ///     .grid(true);
    /// ```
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
    ///
    /// # Arguments
    /// - `col`: Zero-based grid column index.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.col(0)
    ///     .ylabel("Amplitude ($A$)")
    ///     .grid(true);
    /// ```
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
    ///
    /// # Arguments
    /// - `range`: Rust range selecting flat subplot indices.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 3);
    /// fig.axes_slice(0..2)
    ///     .ylim(-1.0, 1.0)
    ///     .grid(true);
    /// ```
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
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t: Vec<f64> = (0..40).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|x| (-0.2 * x).exp() * (2.5 * x).cos()).collect();
    /// fig.axes(0).plot(&t, &y, Some("Oscillator"));
    /// let svg = fig.to_svg().unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        Ok(plotato_export_svg::render_svg(&self.spec)?)
    }

    /// Sync a standalone [`StreamSeries`] created via [`AxesHandle::stream_line`] into this figure
    /// in-place with zero steady-state heap allocations.
    ///
    /// # Arguments
    /// - `stream`: Mutable reference to the standalone [`StreamSeries`] ring buffer.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let mut stream = fig.axes(0).stream_line(512, Some(5.0)).unwrap();
    /// stream.push_batch(&[0.0, 0.5, 1.0, 1.5], &[0.1, 0.6, 0.9, 0.4]).unwrap();
    /// let report = fig.sync_stream(&mut stream).unwrap();
    /// assert!(report.updated);
    /// ```
    pub fn sync_stream(
        &mut self,
        stream: &mut StreamSeries,
    ) -> Result<StreamSyncReport, PlotatoError> {
        Ok(stream.sync_into_spec(&mut self.spec, None)?)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via `wgpu`, automatically falling back
    /// to the pure-Rust CPU rasterizer when no suitable GPU adapter is available (or when
    /// compiled without the `wgpu` feature).
    ///
    /// # Arguments
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let png = fig.to_png(96.0).unwrap();
    /// assert!(png.starts_with(&[137, 80, 78, 71]));
    /// ```
    pub fn to_png(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        let opts = plotato_core::RenderOptions::quality(dpi);
        Ok(plotato_render_wgpu::render_png_auto_with_options(
            &self.spec, &opts,
        )?)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via the pure-Rust CPU rasterizer
    /// (zero GPU initialization overhead).
    ///
    /// # Arguments
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let png = fig.to_png_cpu(96.0).unwrap();
    /// assert!(png.starts_with(&[137, 80, 78, 71]));
    /// ```
    pub fn to_png_cpu(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_render_wgpu::render_png_cpu(&self.spec, dpi)?)
    }

    /// Render this figure to straight RGBA8 pixels at `dpi` via the pure-Rust CPU rasterizer
    /// (zero GPU initialization overhead).
    ///
    /// # Arguments
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let rgba = fig.to_rgba_cpu(96.0).unwrap();
    /// assert!(rgba.width > 0 && rgba.height > 0);
    /// ```
    pub fn to_rgba_cpu(&self, dpi: f64) -> Result<RgbaImage, PlotatoError> {
        Ok(plotato_render_wgpu::render_rgba_cpu(&self.spec, dpi)?)
    }

    /// Run Plotato's pure-Rust publication & accessibility linter with default [`CheckOptions`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).xlabel("Time ($t$, s)").ylabel("Signal ($V$)");
    /// let report = fig.check();
    /// assert!(report.ok);
    /// ```
    pub fn check(&self) -> CheckReport {
        plotato_layout::check_figure(&self.spec)
    }

    /// Run Plotato's pure-Rust publication & accessibility linter with custom [`CheckOptions`].
    ///
    /// # Arguments
    /// - `opts`: Custom [`CheckOptions`] configuring journal targets, font minimums, and contrast limits.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CheckOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let report = fig.check_with(&CheckOptions::default());
    /// assert!(report.ok);
    /// ```
    pub fn check_with(&self, opts: &CheckOptions) -> CheckReport {
        plotato_layout::lint::check_figure_or_error(&self.spec, opts)
    }

    /// Fallibly run Plotato's publication & accessibility linter, returning an error on
    /// invalid [`CheckOptions`] (such as an unknown journal preset or out-of-range severity).
    ///
    /// # Arguments
    /// - `opts`: Custom [`CheckOptions`] validated prior to linting.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CheckOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let report = fig.try_check_with(&CheckOptions::default()).unwrap();
    /// assert!(report.ok);
    /// ```
    pub fn try_check_with(&self, opts: &CheckOptions) -> Result<CheckReport, PlotatoError> {
        Ok(plotato_layout::check_figure_with(&self.spec, opts)?)
    }

    /// Run Plotato's publication QA engine in strict mode (warnings also fail `report.ok`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.5, 1.1, 0.9], Some("Signal"));
    /// let report = fig.check_strict();
    /// assert!(report.errors().is_empty() || !report.findings.is_empty());
    /// ```
    pub fn check_strict(&self) -> CheckReport {
        let opts = CheckOptions {
            strict: true,
            ..CheckOptions::default()
        };
        plotato_layout::lint::check_figure_or_error(&self.spec, &opts)
    }

    /// Run Plotato's publication QA engine against a named journal or page preset
    /// (e.g. `"nature"`, `"science"`, `"pnas"`, `"a4"`, `"single_col"`, `"double_col"`).
    ///
    /// # Arguments
    /// - `journal`: Named journal or page-column preset string.
    /// - `strict`: When `true`, warnings are promoted to failures in `report.ok`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.size_in(3.4, 2.4);
    /// let report = fig.check_journal("nature", false).unwrap();
    /// assert!(report.errors().is_empty() || !report.findings.is_empty());
    /// ```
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
    ///
    /// # Arguments
    /// - `cvd`: Simulated deficiency type ([`CvdType::Deuteranopia`], `Protanopia`, `Tritanopia`, or `Achromatopsia`).
    /// - `severity`: Simulation intensity in `[0.0, 1.0]` (`1.0` = full dichromacy).
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CvdType, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let png = fig.to_cvd_png(CvdType::Deuteranopia, 1.0, 96.0).unwrap();
    /// assert!(png.starts_with(&[137, 80, 78, 71]));
    /// ```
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
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let pdf = fig.to_pdf().unwrap();
    /// assert!(pdf.starts_with(b"%PDF-"));
    /// ```
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_export_pdf::render_pdf(&self.spec)?)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`,
    /// optionally disabling Flate content-stream compression (`compress = false`)
    /// for faster export at the cost of larger output size.
    ///
    /// # Arguments
    /// - `compress`: `true` to Flate-compress PDF streams, `false` for uncompressed fast output.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let pdf = fig.to_pdf_with_compression(false).unwrap();
    /// assert!(pdf.starts_with(b"%PDF-"));
    /// ```
    pub fn to_pdf_with_compression(&self, compress: bool) -> Result<Vec<u8>, PlotatoError> {
        Ok(plotato_export_pdf::render_pdf_with_compression(
            &self.spec, compress,
        )?)
    }

    /// Render this figure to a standalone interactive HTML5 document.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let html = fig.to_html().unwrap();
    /// assert!(html.contains("<svg"));
    /// ```
    pub fn to_html(&self) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_interactive_html(&self.spec)?)
    }

    /// Render this figure to a self-contained, collision-free embeddable HTML fragment
    /// (with no `<!doctype html>`/`<html>`/`<body>` wrapper) suitable for Jupyter,
    /// Marimo, Quarto, Astro, and multi-figure web pages.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let frag = fig.to_embed_html().unwrap();
    /// assert!(frag.contains("<svg"));
    /// ```
    pub fn to_embed_html(&self) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_embed_html(&self.spec)?)
    }

    /// Render this figure to an embeddable HTML fragment with explicit options for
    /// omitting/inlining the shared JS runtime and overriding the container background color.
    ///
    /// # Arguments
    /// - `include_js`: Whether to inline the shared interactive JS runtime script.
    /// - `facecolor`: Optional container background [`Color`] override.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let frag = fig.to_embed_html_with_options(false, None).unwrap();
    /// assert!(frag.contains("<svg"));
    /// ```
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
    ///
    /// # Arguments
    /// - `opts`: Full [`plotato_wasm::EmbedHtmlOptions`] configuration.
    ///
    /// # Examples
    /// ```
    /// use plotato::{EmbedHtmlOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let frag = fig.to_embed_html_configured(&EmbedHtmlOptions::default()).unwrap();
    /// assert!(frag.contains("<svg"));
    /// ```
    pub fn to_embed_html_configured(
        &self,
        opts: &plotato_wasm::EmbedHtmlOptions,
    ) -> Result<String, PlotatoError> {
        Ok(plotato_wasm::render_embed_html_with_options(
            &self.spec, opts,
        )?)
    }

    /// Render this figure to a self-contained Typst document with native math typesetting.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let typ = fig.to_typst().unwrap();
    /// assert!(!typ.is_empty());
    /// ```
    pub fn to_typst(&self) -> Result<String, PlotatoError> {
        Ok(plotato_export_typst::render_typst(&self.spec)?)
    }

    /// Render this figure to Typst source using explicit [`plotato_export_typst::TypstExportOptions`].
    ///
    /// # Arguments
    /// - `options`: Typst document vs fragment and styling [`plotato_export_typst::TypstExportOptions`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TypstExportOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let typ = fig.to_typst_with_options(TypstExportOptions::default()).unwrap();
    /// assert!(!typ.is_empty());
    /// ```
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
    ///
    /// # Arguments
    /// - `standalone`: `true` for a complete `#set page` document, `false` for an inline fragment.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let typ = fig.to_typst_svg_passthrough(false).unwrap();
    /// assert!(!typ.is_empty());
    /// ```
    pub fn to_typst_svg_passthrough(&self, standalone: bool) -> Result<String, PlotatoError> {
        Ok(plotato_export_typst::render_typst_svg_passthrough(
            &self.spec, standalone,
        )?)
    }

    /// Save this figure to `path`, auto-dispatching on file extension:
    /// `.png`, `.svg`, `.pdf`, `.html`/`.htm`, `.typ`, or `.json`.
    ///
    /// # Arguments
    /// - `path`: Destination file path whose extension selects the output format.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|x| (1.5 * x).sin() * (-0.15 * x).exp()).collect();
    /// fig.axes(0).plot(&t, &y, Some("Response")).xlabel("Time ($t$, s)").ylabel("Amplitude ($A$)");
    /// fig.save("response.svg").unwrap();
    /// ```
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
///
/// # Examples
/// ```
/// use plotato::embed_html_runtime_js;
///
/// let js = embed_html_runtime_js();
/// assert!(js.contains("__plotatoInitEmbed"));
/// assert!(js.len() > 100);
/// ```
pub fn embed_html_runtime_js() -> &'static str {
    plotato_wasm::embed_runtime_js()
}
