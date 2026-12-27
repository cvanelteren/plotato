//! Fluent declarative grammar facade (`Grammar`) backed by `plotato-grammar`.
//!
//! # Example
//! ```no_run
//! use plotato::{Aes, FacetScales, Grammar, SmoothMethod, Table};
//!
//! let temp_c = vec![15.0, 20.0, 25.0, 30.0, 15.0, 20.0, 25.0, 30.0];
//! let rate = vec![0.42, 0.78, 1.35, 2.24, 0.58, 1.05, 1.82, 2.91];
//! let catalyst = vec!["Pt", "Pt", "Pt", "Pt", "Pd", "Pd", "Pd", "Pd"];
//!
//! let table = Table::new()
//!     .with_f64("temp_c", temp_c).unwrap()
//!     .with_f64("rate", rate).unwrap()
//!     .with_str("catalyst", catalyst).unwrap();
//!
//! let fig = Grammar::new(table)
//!     .aes(Aes::new().x("temp_c").y("rate"))
//!     .geom_point()
//!     .geom_smooth(SmoothMethod::Ols, true)
//!     .facet_wrap("catalyst", Some(2), FacetScales::Fixed)
//!     .title("Catalytic Reaction Kinetics")
//!     .xlabel("Temperature ($T$, C)")
//!     .ylabel("Reaction rate ($k$, s^-1)")
//!     .render()
//!     .unwrap();
//! fig.save("grammar.svg").unwrap();
//! ```

use std::path::Path;

use plotato_core::FigureSpec;
use plotato_grammar::{
    Aes, AxisScaleSpec, ColorScaleSpec, FacetScales, GrammarBuilder, GrammarSpec, LayerSpec,
    Position, SmoothMethod, Table,
};

use crate::error::PlotatoError;
use crate::figure::Figure;

/// Ergonomic fluent declarative grammar builder returning native Plotato [`Figure`]s.
///
/// Wraps [`plotato_grammar::GrammarBuilder`] to map columnar [`Table`] fields onto
/// layered geometries, facets, and coordinate scales that compile into standard
/// [`FigureSpec`] figures.
///
/// # Examples
/// ```
/// use plotato::{Aes, Grammar, Table};
///
/// let table = Table::new()
///     .with_f64("time_s", vec![0.0, 1.0, 2.0, 3.0]).unwrap()
///     .with_f64("temp_c", vec![20.0, 24.5, 29.1, 31.8]).unwrap();
/// let fig = Grammar::new(table)
///     .aes(Aes::new().x("time_s").y("temp_c"))
///     .geom_line()
///     .render()
///     .unwrap();
/// assert_eq!(fig.spec().axes.len(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct Grammar {
    inner: GrammarBuilder,
}

impl Grammar {
    /// Start a new declarative grammar plot over a columnar [`Table`].
    ///
    /// # Arguments
    /// - `table`: Columnar data table supplying numeric and categorical columns referenced by [`Aes`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("dose_nm", vec![0.1, 1.0, 10.0, 100.0]).unwrap()
    ///     .with_f64("viability", vec![0.98, 0.84, 0.41, 0.12]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("dose_nm").y("viability"))
    ///     .geom_line()
    ///     .geom_point()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn new(table: Table) -> Self {
        Self {
            inner: GrammarBuilder::new(table),
        }
    }

    /// Borrow the underlying columnar [`Table`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Grammar, Table};
    ///
    /// let table = Table::new().with_f64("x", vec![0.0, 1.0, 2.0]).unwrap();
    /// let g = Grammar::new(table);
    /// assert_eq!(g.table().nrows(), 3);
    /// ```
    pub fn table(&self) -> &Table {
        self.inner.table()
    }

    /// Borrow the underlying [`GrammarSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![2.0, 3.5]).unwrap();
    /// let g = Grammar::new(table).aes(Aes::new().x("x").y("y")).geom_point();
    /// assert_eq!(g.spec().layers.len(), 1);
    /// ```
    pub fn spec(&self) -> &GrammarSpec {
        self.inner.spec()
    }

    /// Set the plot-level aesthetic mappings (`x`, `y`, `color`/`hue`, `size`, `shape`, `group`, `ymin`, `ymax`, `label`).
    ///
    /// # Arguments
    /// - `aes`: Column-to-aesthetic mapping specification shared across layers.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("dose", vec![0.5, 1.5, 3.0]).unwrap()
    ///     .with_f64("resp", vec![0.2, 0.6, 0.9]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("dose").y("resp"))
    ///     .geom_point()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn aes(mut self, aes: Aes) -> Self {
        self.inner = self.inner.aes(aes);
        self
    }

    /// Append a custom [`LayerSpec`] to the grammar pipeline.
    ///
    /// # Arguments
    /// - `layer`: Pre-configured mark, statistical transform, and position specification.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, GeomSpec, Grammar, LayerSpec, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 2.0, 4.0]).unwrap()
    ///     .with_f64("y", vec![1.2, 2.8, 2.1]).unwrap();
    /// let layer = LayerSpec {
    ///     geom: GeomSpec::HLine { yintercept: 2.0, color: None, linewidth: None, linestyle: None, alpha: None },
    ///     aes: None,
    ///     label: Some("Threshold".into()),
    /// };
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .layer(layer)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn layer(mut self, layer: LayerSpec) -> Self {
        self.inner = self.inner.layer(layer);
        self
    }

    /// Add a scatter/point mark layer using the active `x` and `y` aesthetics.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("mass_g", vec![10.2, 14.8, 19.3]).unwrap()
    ///     .with_f64("rate", vec![2.4, 3.7, 4.9]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("mass_g").y("rate"))
    ///     .geom_point()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_point(mut self) -> Self {
        self.inner = self.inner.geom_point();
        self
    }

    /// Add a customized scatter/point mark layer with explicit marker styling overrides.
    ///
    /// # Arguments
    /// - `size`: Optional constant marker area in square points.
    /// - `marker`: Optional marker shape name (e.g. `"o"`, `"s"`, `"^"`, `"d"`).
    /// - `alpha`: Optional marker opacity in `[0.0, 1.0]`.
    /// - `color`: Optional fixed hex or named color overriding the hue scale.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.5, 1.5, 2.5]).unwrap()
    ///     .with_f64("y", vec![1.1, 2.4, 3.2]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_point_with(Some(36.0), Some("s"), Some(0.85), Some("#2563eb"))
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_point_with(
        mut self,
        size: Option<f64>,
        marker: Option<&str>,
        alpha: Option<f32>,
        color: Option<&str>,
    ) -> Self {
        self.inner = self.inner.geom_point_with(size, marker, alpha, color);
        self
    }

    /// Add a connected line mark layer ordered along `x`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 0.5, 1.0, 1.5]).unwrap()
    ///     .with_f64("v", vec![0.0, 0.48, 0.84, 0.99]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("v"))
    ///     .geom_line()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_line(mut self) -> Self {
        self.inner = self.inner.geom_line();
        self
    }

    /// Add a bar mark layer using the default identity/dodge position.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_str("assay", vec!["WT", "KO", "Rescue"]).unwrap()
    ///     .with_f64("yield", vec![82.0, 44.0, 79.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("assay").y("yield"))
    ///     .geom_bar()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_bar(mut self) -> Self {
        self.inner = self.inner.geom_bar();
        self
    }

    /// Add a bar mark layer with an explicit position adjustment.
    ///
    /// # Arguments
    /// - `position`: Bar grouping strategy (`Position::Identity`, `Position::Dodge`, or `Position::Stack`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Position, Table};
    ///
    /// let table = Table::new()
    ///     .with_str("site", vec!["North", "North", "South", "South"]).unwrap()
    ///     .with_str("season", vec!["Dry", "Wet", "Dry", "Wet"]).unwrap()
    ///     .with_f64("rain_mm", vec![18.0, 92.0, 24.0, 114.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("site").y("rain_mm").color("season"))
    ///     .geom_bar_position(Position::Dodge)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_bar_position(mut self, position: Position) -> Self {
        self.inner = self.inner.geom_bar_position(position);
        self
    }

    /// Add a filled area mark layer shaded from baseline zero to `y`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("hour", vec![0.0, 6.0, 12.0, 18.0]).unwrap()
    ///     .with_f64("irradiance", vec![0.0, 220.0, 840.0, 150.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("hour").y("irradiance"))
    ///     .geom_area()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_area(mut self) -> Self {
        self.inner = self.inner.geom_area();
        self
    }

    /// Add a ribbon interval mark layer spanning between the `ymin` and `ymax` aesthetics.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("day", vec![1.0, 2.0, 3.0]).unwrap()
    ///     .with_f64("lo", vec![11.2, 12.5, 13.0]).unwrap()
    ///     .with_f64("hi", vec![16.8, 18.1, 19.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("day").ymin("lo").ymax("hi"))
    ///     .geom_ribbon()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_ribbon(mut self) -> Self {
        self.inner = self.inner.geom_ribbon();
        self
    }

    /// Add a histogram mark layer over the `x` aesthetic.
    ///
    /// # Arguments
    /// - `bins`: Number of bins (`0` selects automatic Freedman-Diaconis/Sturges binning).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("latency_ms", vec![11.2, 12.4, 12.9, 13.5, 14.1, 14.8]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("latency_ms"))
    ///     .geom_hist(8)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_hist(mut self, bins: usize) -> Self {
        self.inner = self.inner.geom_hist(bins);
        self
    }

    /// Add a boxplot summary mark layer grouped by categorical `x` or `hue`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_str("arm", vec!["Ctrl", "Ctrl", "Ctrl", "Drug", "Drug", "Drug"]).unwrap()
    ///     .with_f64("score", vec![2.1, 2.6, 3.0, 4.2, 4.8, 5.1]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("arm").y("score"))
    ///     .geom_box()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_box(mut self) -> Self {
        self.inner = self.inner.geom_box();
        self
    }

    /// Add a violin kernel-density mark layer grouped by categorical `x` or `hue`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_str("cohort", vec!["A", "A", "A", "B", "B", "B"]).unwrap()
    ///     .with_f64("expr", vec![1.2, 1.8, 2.3, 3.1, 3.9, 4.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("cohort").y("expr"))
    ///     .geom_violin()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_violin(mut self) -> Self {
        self.inner = self.inner.geom_violin();
        self
    }

    /// Add a statistical trend smoother layer with optional confidence band.
    ///
    /// # Arguments
    /// - `method`: Smoothing estimator (`SmoothMethod::Ols`, `SmoothMethod::Loess`, or `SmoothMethod::Rolling`).
    /// - `se`: Whether to draw the shaded standard-error confidence interval around the fitted curve.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, SmoothMethod, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0, 3.0, 4.0]).unwrap()
    ///     .with_f64("y", vec![0.2, 1.3, 2.1, 3.4, 4.2]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_point()
    ///     .geom_smooth(SmoothMethod::Ols, true)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_smooth(mut self, method: SmoothMethod, se: bool) -> Self {
        self.inner = self.inner.geom_smooth(method, se);
        self
    }

    /// Add a horizontal reference line across all panels.
    ///
    /// # Arguments
    /// - `yintercept`: Vertical data coordinate of the reference line.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("err", vec![-0.4, 0.2, -0.1]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("err"))
    ///     .geom_point()
    ///     .geom_hline(0.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_hline(mut self, yintercept: f64) -> Self {
        self.inner = self.inner.geom_hline(yintercept);
        self
    }

    /// Add a vertical reference line across all panels.
    ///
    /// # Arguments
    /// - `xintercept`: Horizontal data coordinate of the reference line.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 2.5, 5.0]).unwrap()
    ///     .with_f64("sig", vec![0.1, 0.9, 0.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("sig"))
    ///     .geom_line()
    ///     .geom_vline(2.5)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geom_vline(mut self, xintercept: f64) -> Self {
        self.inner = self.inner.geom_vline(xintercept);
        self
    }

    /// Facet into a 2D row/column grid with shared or independent axes.
    ///
    /// # Arguments
    /// - `rows`: Optional column name whose unique levels define subplot rows.
    /// - `cols`: Optional column name whose unique levels define subplot columns.
    /// - `share_x`: Whether subplots in the same column share x-axis limits and tick labels.
    /// - `share_y`: Whether subplots in the same row share y-axis limits and tick labels.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.0, 1.5, 2.8]).unwrap()
    ///     .with_str("phase", vec!["Pre", "Pre", "Post", "Post"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .facet_grid(None, Some("phase"), true, true)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 2);
    /// ```
    pub fn facet_grid(
        mut self,
        rows: Option<&str>,
        cols: Option<&str>,
        share_x: bool,
        share_y: bool,
    ) -> Self {
        self.inner = self.inner.facet_grid(rows, cols, share_x, share_y);
        self
    }

    /// Facet into a wrapped 1D ribbon of panels conditioned on a grouping column.
    ///
    /// # Arguments
    /// - `by`: Column name whose distinct values produce one subplot panel each.
    /// - `ncol`: Optional maximum number of columns per row (`None` chooses a balanced grid).
    /// - `scales`: Axis scaling policy across wrapped panels ([`FacetScales`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, FacetScales, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0, 0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.2, 0.8, 1.9]).unwrap()
    ///     .with_str("catalyst", vec!["Pt", "Pt", "Pd", "Pd"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("y"))
    ///     .geom_line()
    ///     .facet_wrap("catalyst", Some(2), FacetScales::Fixed)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 2);
    /// ```
    pub fn facet_wrap(
        mut self,
        by: impl Into<String>,
        ncol: Option<usize>,
        scales: FacetScales,
    ) -> Self {
        self.inner = self.inner.facet_wrap(by, ncol, scales);
        self
    }

    /// Set the figure super-title (`suptitle`).
    ///
    /// # Arguments
    /// - `title`: Figure title string rendered above the subplot grid.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .title("Reactor Kinetics")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().suptitle.as_deref(), Some("Reactor Kinetics"));
    /// ```
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.inner = self.inner.title(title);
        self
    }

    /// Set the shared horizontal axis label.
    ///
    /// # Arguments
    /// - `label`: X-axis label text (e.g. `"Time ($t$, s)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("c", vec![1.0, 0.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("c"))
    ///     .geom_line()
    ///     .xlabel("Time ($t$, s)")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.xlabel(label);
        self
    }

    /// Set the shared vertical axis label.
    ///
    /// # Arguments
    /// - `label`: Y-axis label text (e.g. `"Concentration ($c$, mM)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("c", vec![1.0, 0.4]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("c"))
    ///     .geom_line()
    ///     .ylabel("Concentration ($c$, mM)")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.ylabel(label);
        self
    }

    /// Configure the x-axis coordinate scale and optional limits.
    ///
    /// # Arguments
    /// - `scale`: Declarative [`AxisScaleSpec`] for the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, AxisScaleSpec, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("freq", vec![1.0, 10.0, 100.0]).unwrap()
    ///     .with_f64("gain", vec![0.0, -3.0, -20.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("freq").y("gain"))
    ///     .geom_line()
    ///     .scale_x(AxisScaleSpec::Log { base: 10.0 })
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_x(mut self, scale: AxisScaleSpec) -> Self {
        self.inner = self.inner.scale_x(scale);
        self
    }

    /// Configure the y-axis coordinate scale and optional limits.
    ///
    /// # Arguments
    /// - `scale`: Declarative [`AxisScaleSpec`] for the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, AxisScaleSpec, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("t", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("counts", vec![10.0, 100.0, 1000.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("t").y("counts"))
    ///     .geom_line()
    ///     .scale_y(AxisScaleSpec::Log { base: 10.0 })
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_y(mut self, scale: AxisScaleSpec) -> Self {
        self.inner = self.inner.scale_y(scale);
        self
    }

    /// Configure the discrete or continuous color scale.
    ///
    /// # Arguments
    /// - `scale`: Palette or colormap [`ColorScaleSpec`] applied to the `hue`/`color` aesthetic.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, ColorScaleSpec, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.1, 2.9]).unwrap()
    ///     .with_f64("temp", vec![280.0, 300.0, 320.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").color("temp"))
    ///     .geom_point()
    ///     .scale_color(ColorScaleSpec { palette: Some("Viridis".into()), ..ColorScaleSpec::default() })
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_color(mut self, scale: ColorScaleSpec) -> Self {
        self.inner = self.inner.scale_color(scale);
        self
    }

    /// Set the marker size mapping range in square points.
    ///
    /// # Arguments
    /// - `min_area`: Minimum marker area in square points corresponding to the lowest data value.
    /// - `max_area`: Maximum marker area in square points corresponding to the highest data value.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![1.0, 2.0, 3.0]).unwrap()
    ///     .with_f64("y", vec![2.0, 3.0, 4.5]).unwrap()
    ///     .with_f64("weight", vec![10.0, 40.0, 90.0]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").size("weight"))
    ///     .geom_point()
    ///     .scale_size_range(12.0, 120.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn scale_size_range(mut self, min_area: f64, max_area: f64) -> Self {
        self.inner = self.inner.scale_size_range(min_area, max_area);
        self
    }

    /// Select a named Plotato publication theme.
    ///
    /// # Arguments
    /// - `name`: Theme preset name (e.g. `"ultraplot"`, `"publication"`, `"nature"`, `"dark"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.5]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .theme("nature")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn theme(mut self, name: impl Into<String>) -> Self {
        self.inner = self.inner.theme(name);
        self
    }

    /// Set explicit figure canvas dimensions in inches.
    ///
    /// # Arguments
    /// - `width_in`: Total figure width in inches.
    /// - `height_in`: Total figure height in inches.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.5]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .size_in(6.5, 4.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.inner = self.inner.size_in(width_in, height_in);
        self
    }

    /// Set explicit raster export resolution in dots per inch.
    ///
    /// # Arguments
    /// - `dpi`: Target dots-per-inch resolution (must be finite and positive).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.5]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .dpi(300.0)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn dpi(mut self, dpi: f64) -> Self {
        self.inner = self.inner.dpi(dpi);
        self
    }

    /// Set the unified figure legend or colorbar location.
    ///
    /// # Arguments
    /// - `loc`: Placement name (`"right"`, `"bottom"`, `"top"`, `"left"`, etc.).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.0, 1.5, 2.5]).unwrap()
    ///     .with_str("group", vec!["A", "A", "B", "B"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").color("group"))
    ///     .geom_line()
    ///     .legend_loc("bottom")
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn legend_loc(mut self, loc: impl Into<String>) -> Self {
        self.inner = self.inner.legend_loc(loc);
        self
    }

    /// Toggle visibility of the unified figure legend or colorbar.
    ///
    /// # Arguments
    /// - `show`: `true` to display the automatic guide, `false` to suppress it.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![1.0, 2.0]).unwrap()
    ///     .with_str("group", vec!["A", "B"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y").color("group"))
    ///     .geom_point()
    ///     .show_legend(false)
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn show_legend(mut self, show: bool) -> Self {
        self.inner = self.inner.show_legend(show);
        self
    }

    /// Enable automatic panel `a`/`b`/`c` labels across faceted subplots.
    ///
    /// # Arguments
    /// - `style`: Label format template (e.g. `"a"`, `"(a)"`, `"A."`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, FacetScales, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 0.0, 1.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.1, 0.7, 1.6]).unwrap()
    ///     .with_str("panel", vec!["P1", "P1", "P2", "P2"]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .facet_wrap("panel", Some(2), FacetScales::Fixed)
    ///     .abc("(a)")
    ///     .render()
    ///     .unwrap();
    /// assert!(fig.spec().abc.is_some());
    /// ```
    pub fn abc(mut self, style: impl Into<String>) -> Self {
        self.inner = self.inner.abc(style);
        self
    }

    /// Compile this declarative grammar specification into a native [`FigureSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.2, 1.9]).unwrap();
    /// let spec = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .build_spec()
    ///     .unwrap();
    /// assert_eq!(spec.axes.len(), 1);
    /// ```
    pub fn build_spec(&self) -> Result<FigureSpec, PlotatoError> {
        Ok(self.inner.build_spec()?)
    }

    /// Compile this declarative grammar specification into an ergonomic [`Figure`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.2, 1.9]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .render()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn render(&self) -> Result<Figure, PlotatoError> {
        Ok(Figure::from_spec(self.inner.build_spec()?))
    }

    /// Alias for [`Grammar::render`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.4, 1.2, 1.9]).unwrap();
    /// let fig = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_point()
    ///     .build()
    ///     .unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn build(&self) -> Result<Figure, PlotatoError> {
        self.render()
    }

    /// Compile and render directly to a vector SVG string.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// let svg = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .to_svg()
    ///     .unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        self.render()?.to_svg()
    }

    /// Compile and render directly to vector PDF bytes.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// let pdf = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .to_pdf()
    ///     .unwrap();
    /// assert!(pdf.starts_with(b"%PDF-"));
    /// ```
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        self.render()?.to_pdf()
    }

    /// Compile and render directly to CPU-rasterized PNG bytes.
    ///
    /// # Arguments
    /// - `dpi`: Output resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// let png = Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .to_png_cpu(96.0)
    ///     .unwrap();
    /// assert!(png.starts_with(b"\x89PNG"));
    /// ```
    pub fn to_png_cpu(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        self.render()?.to_png_cpu(dpi)
    }

    /// Compile and save directly to disk, inferring the format from the file extension.
    ///
    /// # Arguments
    /// - `path`: Output file path ending in `.svg`, `.pdf`, `.png`, `.tiff`, `.html`, or `.typ`.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{Aes, Grammar, Table};
    ///
    /// let table = Table::new()
    ///     .with_f64("x", vec![0.0, 1.0, 2.0]).unwrap()
    ///     .with_f64("y", vec![0.5, 1.4, 1.1]).unwrap();
    /// Grammar::new(table)
    ///     .aes(Aes::new().x("x").y("y"))
    ///     .geom_line()
    ///     .save("kinetics.svg")
    ///     .unwrap();
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PlotatoError> {
        self.render()?.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fluent_rust_grammar_facade_builds_and_exports() {
        let table = Table::new()
            .with_f64("x", vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
            .unwrap()
            .with_f64("y", vec![1.2, 2.3, 3.1, 4.5, 2.0, 3.4, 4.2, 5.6])
            .unwrap()
            .with_str("hue", vec!["A", "A", "B", "B", "A", "A", "B", "B"])
            .unwrap()
            .with_str(
                "panel",
                vec!["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2"],
            )
            .unwrap();

        let fig = Grammar::new(table)
            .aes(Aes::new().x("x").y("y").hue("hue"))
            .geom_point()
            .geom_smooth(SmoothMethod::Ols, true)
            .facet_wrap("panel", Some(2), FacetScales::Fixed)
            .title("Rust Facade Grammar")
            .xlabel("X")
            .ylabel("Y")
            .render()
            .expect("render Grammar");

        assert_eq!(fig.spec().axes.len(), 2);
        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("Rust Facade Grammar"));
        assert!(svg.contains("panel = P1"));
        assert!(svg.contains("panel = P2"));
    }
}
