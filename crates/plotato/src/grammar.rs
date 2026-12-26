//! Fluent declarative grammar facade (`Grammar`) backed by `plotato-grammar`.
//!
//! # Example
//! ```no_run
//! use plotato::{Aes, FacetScales, Grammar, SmoothMethod, Table};
//!
//! let table = Table::new()
//!     .with_f64("x", vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()
//!     .with_f64("y", vec![1.2, 2.5, 3.8, 2.1, 3.0, 4.4]).unwrap()
//!     .with_str("panel", vec!["A", "A", "A", "B", "B", "B"]).unwrap();
//!
//! let fig = Grammar::new(table)
//!     .aes(Aes::new().x("x").y("y"))
//!     .geom_point()
//!     .geom_smooth(SmoothMethod::Ols, true)
//!     .facet_wrap("panel", Some(2), FacetScales::Fixed)
//!     .title("Declarative FacetGrid")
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
#[derive(Debug, Clone)]
pub struct Grammar {
    inner: GrammarBuilder,
}

impl Grammar {
    /// Start a new declarative grammar plot over a columnar [`Table`].
    pub fn new(table: Table) -> Self {
        Self {
            inner: GrammarBuilder::new(table),
        }
    }

    /// Borrow the underlying columnar [`Table`].
    pub fn table(&self) -> &Table {
        self.inner.table()
    }

    /// Borrow the underlying [`GrammarSpec`].
    pub fn spec(&self) -> &GrammarSpec {
        self.inner.spec()
    }

    /// Set the plot-level aesthetic mappings (`x`, `y`, `color`/`hue`, `size`, `shape`, `group`, `ymin`, `ymax`, `label`).
    pub fn aes(mut self, aes: Aes) -> Self {
        self.inner = self.inner.aes(aes);
        self
    }

    /// Append a custom [`LayerSpec`].
    pub fn layer(mut self, layer: LayerSpec) -> Self {
        self.inner = self.inner.layer(layer);
        self
    }

    /// Add a scatter/point mark layer.
    pub fn geom_point(mut self) -> Self {
        self.inner = self.inner.geom_point();
        self
    }

    /// Add a customized scatter/point mark layer.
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

    /// Add a line mark layer.
    pub fn geom_line(mut self) -> Self {
        self.inner = self.inner.geom_line();
        self
    }

    /// Add a bar mark layer.
    pub fn geom_bar(mut self) -> Self {
        self.inner = self.inner.geom_bar();
        self
    }

    /// Add a bar mark layer with explicit position adjustment (`Identity`, `Dodge`, `Stack`).
    pub fn geom_bar_position(mut self, position: Position) -> Self {
        self.inner = self.inner.geom_bar_position(position);
        self
    }

    /// Add a filled area mark layer.
    pub fn geom_area(mut self) -> Self {
        self.inner = self.inner.geom_area();
        self
    }

    /// Add a ribbon interval mark layer (uses `ymin` and `ymax` aesthetics).
    pub fn geom_ribbon(mut self) -> Self {
        self.inner = self.inner.geom_ribbon();
        self
    }

    /// Add a histogram mark layer (`bins == 0` uses auto Freedman-Diaconis/Sturges binning).
    pub fn geom_hist(mut self, bins: usize) -> Self {
        self.inner = self.inner.geom_hist(bins);
        self
    }

    /// Add a boxplot mark layer.
    pub fn geom_box(mut self) -> Self {
        self.inner = self.inner.geom_box();
        self
    }

    /// Add a violin plot mark layer.
    pub fn geom_violin(mut self) -> Self {
        self.inner = self.inner.geom_violin();
        self
    }

    /// Add a statistical trend smoother layer (`Ols`, `Loess`, or `Rolling`).
    pub fn geom_smooth(mut self, method: SmoothMethod, se: bool) -> Self {
        self.inner = self.inner.geom_smooth(method, se);
        self
    }

    /// Add a horizontal reference line at `yintercept`.
    pub fn geom_hline(mut self, yintercept: f64) -> Self {
        self.inner = self.inner.geom_hline(yintercept);
        self
    }

    /// Add a vertical reference line at `xintercept`.
    pub fn geom_vline(mut self, xintercept: f64) -> Self {
        self.inner = self.inner.geom_vline(xintercept);
        self
    }

    /// Facet into a 2D row/column grid with shared or independent axes.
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

    /// Facet into a wrapped 1D ribbon of panels conditioned on `by`.
    pub fn facet_wrap(
        mut self,
        by: impl Into<String>,
        ncol: Option<usize>,
        scales: FacetScales,
    ) -> Self {
        self.inner = self.inner.facet_wrap(by, ncol, scales);
        self
    }

    /// Set the figure title (`suptitle`).
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.inner = self.inner.title(title);
        self
    }

    /// Set the x-axis label.
    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.xlabel(label);
        self
    }

    /// Set the y-axis label.
    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.ylabel(label);
        self
    }

    /// Set the x-axis scale.
    pub fn scale_x(mut self, scale: AxisScaleSpec) -> Self {
        self.inner = self.inner.scale_x(scale);
        self
    }

    /// Set the y-axis scale.
    pub fn scale_y(mut self, scale: AxisScaleSpec) -> Self {
        self.inner = self.inner.scale_y(scale);
        self
    }

    /// Configure the color scale.
    pub fn scale_color(mut self, scale: ColorScaleSpec) -> Self {
        self.inner = self.inner.scale_color(scale);
        self
    }

    /// Set the size scale range `(min_area, max_area)` in square points.
    pub fn scale_size_range(mut self, min_area: f64, max_area: f64) -> Self {
        self.inner = self.inner.scale_size_range(min_area, max_area);
        self
    }

    /// Set a named Plotato theme (`"ultraplot"`, `"publication"`, `"nature"`, `"dark"`).
    pub fn theme(mut self, name: impl Into<String>) -> Self {
        self.inner = self.inner.theme(name);
        self
    }

    /// Set explicit figure dimensions `(width_in, height_in)` in inches.
    pub fn size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.inner = self.inner.size_in(width_in, height_in);
        self
    }

    /// Set explicit figure DPI.
    pub fn dpi(mut self, dpi: f64) -> Self {
        self.inner = self.inner.dpi(dpi);
        self
    }

    /// Set unified legend location (`"right"`, `"bottom"`, `"top"`, `"left"`, etc.).
    pub fn legend_loc(mut self, loc: impl Into<String>) -> Self {
        self.inner = self.inner.legend_loc(loc);
        self
    }

    /// Toggle visibility of the unified figure legend or colorbar.
    pub fn show_legend(mut self, show: bool) -> Self {
        self.inner = self.inner.show_legend(show);
        self
    }

    /// Enable panel a/b/c labels with the specified style (e.g. `"(a)"`).
    pub fn abc(mut self, style: impl Into<String>) -> Self {
        self.inner = self.inner.abc(style);
        self
    }

    /// Compile this declarative grammar specification into a native [`FigureSpec`].
    pub fn build_spec(&self) -> Result<FigureSpec, PlotatoError> {
        Ok(self.inner.build_spec()?)
    }

    /// Compile this declarative grammar specification into an ergonomic [`Figure`].
    pub fn render(&self) -> Result<Figure, PlotatoError> {
        Ok(Figure::from_spec(self.inner.build_spec()?))
    }

    /// Alias for [`Grammar::render`].
    pub fn build(&self) -> Result<Figure, PlotatoError> {
        self.render()
    }

    /// Compile and render directly to vector SVG.
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        self.render()?.to_svg()
    }

    /// Compile and render directly to vector PDF bytes.
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        self.render()?.to_pdf()
    }

    /// Compile and render directly to CPU-rasterized PNG bytes at `dpi`.
    pub fn to_png_cpu(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        self.render()?.to_png_cpu(dpi)
    }

    /// Compile and save directly to `.svg`, `.pdf`, `.png`, `.html`, or `.typ`.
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
