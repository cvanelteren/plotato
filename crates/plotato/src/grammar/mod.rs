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

mod scales;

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
    pub(super) inner: GrammarBuilder,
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
}

#[cfg(test)]
mod tests;
