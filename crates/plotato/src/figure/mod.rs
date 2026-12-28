mod embed;
mod export;
mod guides;
mod layout_cache;

pub use embed::{ComposeNodeExt, embed_html_runtime_js};

use std::fmt;
use std::ops::{BitOr, Bound, Div, Index, IndexMut, RangeBounds};
use std::path::Path;
use std::sync::Arc;

use plotato_core::{
    AbcConfig, AxesSpec, ComposeNode, ComposeOptions, CoreError, FigureSpec, GuideTarget,
    LegendLocation, ShareMode, Side, StreamSeries, StreamSyncReport, TextMode, ThemeOverride,
    compose_grid as core_compose_grid, compose_h as core_compose_h,
    compose_specs as core_compose_specs, compose_v as core_compose_v,
};
use plotato_layout::{CheckOptions, CheckReport, LayoutResult};
use plotato_render_wgpu::RgbaImage;
use plotato_style::{Color, CvdType, Theme};

use self::layout_cache::LayoutCache;

use crate::axes::AxesHandle;
use crate::error::PlotatoError;
use crate::group::AxesGroup;
use crate::index::AxesIndex;

pub(super) fn side_to_outer_legend_loc(side: Side) -> LegendLocation {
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
pub struct Figure {
    pub(super) spec: FigureSpec,
    layout_cache: LayoutCache,
}

impl fmt::Debug for Figure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Figure").field("spec", &self.spec).finish()
    }
}

impl Clone for Figure {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            layout_cache: self.layout_cache.clone_cache(),
        }
    }
}

impl PartialEq for Figure {
    fn eq(&self, other: &Self) -> bool {
        self.spec == other.spec
    }
}

impl Default for Figure {
    fn default() -> Self {
        subplots(1, 1)
    }
}

impl From<FigureSpec> for Figure {
    fn from(spec: FigureSpec) -> Self {
        Self {
            spec,
            layout_cache: LayoutCache::new(),
        }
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
        layout_cache: LayoutCache::new(),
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
        Self {
            spec,
            layout_cache: LayoutCache::new(),
        }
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
        Ok(Self {
            spec,
            layout_cache: LayoutCache::new(),
        })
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

    /// Solve (or reuse the cached) figure layout in the native-fallback text mode used by
    /// SVG, PDF, PNG, and RGBA exporters.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.0], &[0.0, 2.0], None);
    /// let layout = fig.solved_layout().unwrap();
    /// assert!(layout.figure_width_pt > 0.0);
    /// ```
    pub fn solved_layout(&self) -> Result<Arc<LayoutResult>, PlotatoError> {
        self.layout_for_native()
    }

    #[inline]
    pub(super) fn invalidate_layout_cache(&mut self) {
        self.layout_cache.invalidate();
    }

    #[inline]
    pub(super) fn layout_for_native(&self) -> Result<Arc<LayoutResult>, PlotatoError> {
        Ok(self.layout_cache.get_or_solve(&self.spec, true)?)
    }

    #[inline]
    pub(super) fn layout_for_raw(&self) -> Result<Arc<LayoutResult>, PlotatoError> {
        Ok(self.layout_cache.get_or_solve(&self.spec, false)?)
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
        self.invalidate_layout_cache();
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
        self.invalidate_layout_cache();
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
        Ok(Self::from_spec(spec))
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
        Ok(Self::from_spec(spec))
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
        Ok(Self::from_spec(spec))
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
        Ok(Self::from_spec(spec))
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
}
