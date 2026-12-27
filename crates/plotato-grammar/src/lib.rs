//! Rust-native Arrow-compatible declarative grammar of graphics and `FacetGrid` engine.
//!
//! This crate powers Plotato's shared declarative plotting engine across Rust,
//! Python, C99 FFI, and Julia, compiling columnar [`Table`] inputs and typed
//! [`GrammarSpec`] descriptions directly into native [`plotato_core::FigureSpec`]
//! scene graphs.

pub mod arrow_c;
pub mod compiler;
pub mod spec;
pub mod stats;
pub mod table;

#[cfg(test)]
mod tests;

pub use arrow_c::{ArrowArray, ArrowArrayStream, ArrowSchema};
pub use compiler::compile_grammar;
pub use spec::{
    Aes, AxisScaleSpec, ColorScaleSpec, FacetScales, FacetSpec, GeomSpec, GrammarSpec, LabelsSpec,
    LayerSpec, Position, ScaleSpec, SmoothMethod, ThemeSpec,
};
pub use stats::{SmoothResult, compute_smooth};
pub use table::{Column, JsonColumn, Table};

use plotato_core::{CoreError, FigureSpec};
use thiserror::Error;

/// Errors produced while ingesting columnar data or compiling a declarative grammar spec.
#[derive(Debug, Error)]
pub enum GrammarError {
    #[error("column {column:?} has length {len}, expected {expected}")]
    ColumnLengthMismatch {
        column: String,
        len: usize,
        expected: usize,
    },
    #[error("column {column:?} not found in table (available: {available:?})")]
    MissingColumn {
        column: String,
        available: Vec<String>,
    },
    #[error("geom {geom:?} requires aesthetic {aes:?}")]
    MissingAesthetic {
        aes: &'static str,
        geom: &'static str,
    },
    #[error("invalid grammar specification: {0}")]
    InvalidSpec(String),
    #[error("Arrow C Data Interface import failed: {0}")]
    ArrowImport(String),
    #[error("core figure validation error: {0}")]
    Core(#[from] CoreError),
    #[error("JSON serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

/// Fluent builder for constructing a declarative grammar specification over a [`Table`].
#[derive(Debug, Clone)]
pub struct GrammarBuilder {
    table: Table,
    spec: GrammarSpec,
}

impl GrammarBuilder {
    /// Start a new grammar builder backed by `table`.
    pub fn new(table: Table) -> Self {
        Self {
            table,
            spec: GrammarSpec::default(),
        }
    }

    /// Borrow the underlying [`Table`].
    pub fn table(&self) -> &Table {
        &self.table
    }

    /// Borrow the accumulated [`GrammarSpec`].
    pub fn spec(&self) -> &GrammarSpec {
        &self.spec
    }

    /// Replace the plot-level aesthetic mapping.
    pub fn aes(mut self, aes: Aes) -> Self {
        self.spec.aes = aes;
        self
    }

    /// Append a custom [`LayerSpec`].
    pub fn layer(mut self, layer: LayerSpec) -> Self {
        self.spec.layers.push(layer);
        self
    }

    /// Add a scatter/point geom layer.
    pub fn geom_point(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Point {
                size: None,
                marker: None,
                alpha: None,
                color: None,
                edgecolor: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a customized point geom layer.
    pub fn geom_point_with(
        mut self,
        size: Option<f64>,
        marker: Option<&str>,
        alpha: Option<f32>,
        color: Option<&str>,
    ) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Point {
                size,
                marker: marker.map(str::to_string),
                alpha,
                color: color.map(str::to_string),
                edgecolor: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a line geom layer.
    pub fn geom_line(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Line {
                linewidth: None,
                linestyle: None,
                marker: None,
                alpha: None,
                color: None,
                sort_x: false,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a bar geom layer.
    pub fn geom_bar(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Bar {
                width: None,
                position: Position::Identity,
                horizontal: false,
                alpha: None,
                color: None,
                edgecolor: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a bar geom layer with explicit position adjustment (`Identity`, `Dodge`, `Stack`).
    pub fn geom_bar_position(mut self, position: Position) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Bar {
                width: None,
                position,
                horizontal: false,
                alpha: None,
                color: None,
                edgecolor: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a filled area geom layer.
    pub fn geom_area(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Area {
                position: Position::Identity,
                alpha: None,
                color: None,
                outline: true,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a confidence/interval ribbon geom layer (requires `ymin` and `ymax` aesthetics).
    pub fn geom_ribbon(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Ribbon {
                alpha: None,
                color: None,
                edgecolor: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a histogram geom layer (`bins == 0` selects Freedman-Diaconis/Sturges auto bins).
    pub fn geom_hist(mut self, bins: usize) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Hist {
                bins,
                density: false,
                cumulative: false,
                alpha: None,
                color: None,
                edgecolor: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a boxplot geom layer.
    pub fn geom_box(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Box {
                width: None,
                show_fliers: true,
                show_means: false,
                alpha: None,
                color: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a violin plot geom layer.
    pub fn geom_violin(mut self) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Violin {
                width: None,
                show_box: true,
                show_median: true,
                alpha: None,
                color: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a statistical trend smoother layer (`Ols`, `Loess`, or `Rolling`).
    pub fn geom_smooth(mut self, method: SmoothMethod, se: bool) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::Smooth {
                method,
                se,
                linewidth: None,
                alpha: None,
                color: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a horizontal reference line at `yintercept`.
    pub fn geom_hline(mut self, yintercept: f64) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::HLine {
                yintercept,
                color: None,
                linewidth: None,
                linestyle: None,
                alpha: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Add a vertical reference line at `xintercept`.
    pub fn geom_vline(mut self, xintercept: f64) -> Self {
        self.spec.layers.push(LayerSpec {
            geom: GeomSpec::VLine {
                xintercept,
                color: None,
                linewidth: None,
                linestyle: None,
                alpha: None,
            },
            aes: None,
            label: None,
        });
        self
    }

    /// Configure a 2D `FacetGrid` conditioned on optional `rows` and `cols` columns.
    pub fn facet_grid(
        mut self,
        rows: Option<&str>,
        cols: Option<&str>,
        share_x: bool,
        share_y: bool,
    ) -> Self {
        self.spec.facet = FacetSpec::Grid {
            rows: rows.map(str::to_string),
            cols: cols.map(str::to_string),
            share_x,
            share_y,
            row_order: None,
            col_order: None,
            margin_titles: rows.is_some() && cols.is_some(),
        };
        self
    }

    /// Configure a 1D wrapped facet ribbon conditioned on `by`.
    pub fn facet_wrap(
        mut self,
        by: impl Into<String>,
        ncol: Option<usize>,
        scales: FacetScales,
    ) -> Self {
        self.spec.facet = FacetSpec::Wrap {
            by: by.into(),
            ncol,
            scales,
            order: None,
        };
        self
    }

    /// Set the figure title (`suptitle`).
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.spec.labels.title = Some(title.into());
        self
    }

    /// Set the x-axis label.
    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        self.spec.labels.xlabel = Some(label.into());
        self
    }

    /// Set the y-axis label.
    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        self.spec.labels.ylabel = Some(label.into());
        self
    }

    /// Set the x-axis scale.
    pub fn scale_x(mut self, scale: AxisScaleSpec) -> Self {
        self.spec.scales.x = Some(scale);
        self
    }

    /// Set the y-axis scale.
    pub fn scale_y(mut self, scale: AxisScaleSpec) -> Self {
        self.spec.scales.y = Some(scale);
        self
    }

    /// Configure the color scale (palette/colormap, explicit colors, ordering, or continuous limits).
    pub fn scale_color(mut self, scale: ColorScaleSpec) -> Self {
        self.spec.scales.color = Some(scale);
        self
    }

    /// Set the size scale output range `(min_area, max_area)` in square points.
    pub fn scale_size_range(mut self, min_area: f64, max_area: f64) -> Self {
        self.spec.scales.size_range = Some((min_area, max_area));
        self
    }

    /// Set a named Plotato theme (`"ultraplot"`, `"publication"`, `"nature"`, `"dark"`).
    pub fn theme(mut self, name: impl Into<String>) -> Self {
        self.spec.theme.name = Some(name.into());
        self
    }

    /// Set explicit figure size `(width_in, height_in)` in inches.
    pub fn size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.spec.theme.size_in = Some((width_in, height_in));
        self
    }

    /// Set explicit figure DPI.
    pub fn dpi(mut self, dpi: f64) -> Self {
        self.spec.theme.dpi = Some(dpi);
        self
    }

    /// Set legend location (`"right"`, `"bottom"`, `"top"`, `"left"`, etc.).
    pub fn legend_loc(mut self, loc: impl Into<String>) -> Self {
        self.spec.theme.legend_loc = Some(loc.into());
        self
    }

    /// Enable or disable the unified figure legend/colorbar.
    pub fn show_legend(mut self, show: bool) -> Self {
        self.spec.theme.show_legend = show;
        self
    }

    /// Enable panel a/b/c labels with the given style (e.g. `"(a)"`, `"A"`).
    pub fn abc(mut self, style: impl Into<String>) -> Self {
        self.spec.theme.abc = Some(style.into());
        self
    }

    /// Compile this builder directly into a validated [`FigureSpec`].
    pub fn build_spec(&self) -> Result<FigureSpec, GrammarError> {
        compile_grammar(&self.table, &self.spec)
    }
}

/// Compile a JSON-encoded [`GrammarSpec`] with an optional external [`Table`].
///
/// If `external_table` is `None`, the inline `data` field of the JSON spec is parsed as a [`Table`].
pub fn compile_grammar_json(
    spec_json: &str,
    external_table: Option<&Table>,
) -> Result<FigureSpec, GrammarError> {
    let spec: GrammarSpec = serde_json::from_str(spec_json)?;
    if let Some(table) = external_table {
        compile_grammar(table, &spec)
    } else if let Some(ref data_val) = spec.data {
        let table = Table::from_json_value(data_val)?;
        compile_grammar(&table, &spec)
    } else {
        Err(GrammarError::InvalidSpec(
            "grammar spec requires either external columnar data or an inline 'data' object"
                .to_string(),
        ))
    }
}
