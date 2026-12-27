//! Declarative grammar-of-graphics specification types (`GrammarSpec`, `Aes`, `GeomSpec`, `FacetSpec`, `ScaleSpec`).
//!
//! Every struct is `Serialize`/`Deserialize` so Rust, Python, C99 FFI, and Julia
//! share a single strongly-typed grammar IR compiled into `plotato_core::FigureSpec`.

use serde::{Deserialize, Serialize};

/// Aesthetic channel mappings from data columns to visual properties.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Aes {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<String>,
    #[serde(default, alias = "hue", skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ymin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ymax: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl Aes {
    /// Create an empty aesthetic mapping.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn x(mut self, col: impl Into<String>) -> Self {
        self.x = Some(col.into());
        self
    }

    pub fn y(mut self, col: impl Into<String>) -> Self {
        self.y = Some(col.into());
        self
    }

    pub fn color(mut self, col: impl Into<String>) -> Self {
        self.color = Some(col.into());
        self
    }

    /// Alias for [`Aes::color`].
    pub fn hue(self, col: impl Into<String>) -> Self {
        self.color(col)
    }

    pub fn size(mut self, col: impl Into<String>) -> Self {
        self.size = Some(col.into());
        self
    }

    pub fn shape(mut self, col: impl Into<String>) -> Self {
        self.shape = Some(col.into());
        self
    }

    pub fn group(mut self, col: impl Into<String>) -> Self {
        self.group = Some(col.into());
        self
    }

    pub fn ymin(mut self, col: impl Into<String>) -> Self {
        self.ymin = Some(col.into());
        self
    }

    pub fn ymax(mut self, col: impl Into<String>) -> Self {
        self.ymax = Some(col.into());
        self
    }

    pub fn label(mut self, col: impl Into<String>) -> Self {
        self.label = Some(col.into());
        self
    }

    /// Overlay non-`None` fields from `other` onto `self`.
    pub fn merge(&self, other: &Self) -> Self {
        Self {
            x: other.x.clone().or_else(|| self.x.clone()),
            y: other.y.clone().or_else(|| self.y.clone()),
            color: other.color.clone().or_else(|| self.color.clone()),
            size: other.size.clone().or_else(|| self.size.clone()),
            shape: other.shape.clone().or_else(|| self.shape.clone()),
            group: other.group.clone().or_else(|| self.group.clone()),
            ymin: other.ymin.clone().or_else(|| self.ymin.clone()),
            ymax: other.ymax.clone().or_else(|| self.ymax.clone()),
            label: other.label.clone().or_else(|| self.label.clone()),
        }
    }
}

/// Position adjustment for overlapping marks (`bar`, `area`, `hist`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Position {
    #[default]
    Identity,
    Dodge,
    Stack,
}

/// Statistical smoother algorithm for `geom_smooth`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SmoothMethod {
    /// Ordinary least-squares linear regression.
    Ols,
    /// Tricube-weighted local linear regression (LOESS).
    Loess {
        #[serde(default = "default_loess_span")]
        span: f64,
    },
    /// Moving-window rolling mean.
    Rolling {
        #[serde(default = "default_rolling_window")]
        window: usize,
    },
}

fn default_loess_span() -> f64 {
    0.75
}

fn default_rolling_window() -> usize {
    5
}

impl Default for SmoothMethod {
    fn default() -> Self {
        Self::Ols
    }
}

/// Geometric mark specification for a single grammar layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "geom", rename_all = "snake_case")]
pub enum GeomSpec {
    Point {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        marker: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<String>,
    },
    Line {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linestyle: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        marker: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default)]
        sort_x: bool,
    },
    Bar {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<f64>,
        #[serde(default)]
        position: Position,
        #[serde(default)]
        horizontal: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<String>,
    },
    Area {
        #[serde(default)]
        position: Position,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default = "default_true")]
        outline: bool,
    },
    Ribbon {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<String>,
    },
    Hist {
        #[serde(default)]
        bins: usize,
        #[serde(default)]
        density: bool,
        #[serde(default)]
        cumulative: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<String>,
    },
    Box {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<f64>,
        #[serde(default = "default_true")]
        show_fliers: bool,
        #[serde(default)]
        show_means: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
    },
    Violin {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<f64>,
        #[serde(default = "default_true")]
        show_box: bool,
        #[serde(default = "default_true")]
        show_median: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
    },
    Smooth {
        #[serde(default)]
        method: SmoothMethod,
        #[serde(default = "default_true")]
        se: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
    },
    HLine {
        yintercept: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linestyle: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
    },
    VLine {
        xintercept: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linestyle: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha: Option<f32>,
    },
}

fn default_true() -> bool {
    true
}

/// A single layer combining a [`GeomSpec`], optional per-layer [`Aes`] overrides, and optional legend label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerSpec {
    #[serde(flatten)]
    pub geom: GeomSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aes: Option<Aes>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Axis sharing behavior across facet panels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacetScales {
    /// Share both x and y axes across all panels.
    #[default]
    Fixed,
    /// Independent x and y limits per panel.
    Free,
    /// Independent x limits per panel, shared y limits.
    FreeX,
    /// Shared x limits, independent y limits per panel.
    FreeY,
}

impl FacetScales {
    pub fn from_share_flags(share_x: bool, share_y: bool) -> Self {
        match (share_x, share_y) {
            (true, true) => Self::Fixed,
            (false, true) => Self::FreeX,
            (true, false) => Self::FreeY,
            (false, false) => Self::Free,
        }
    }

    pub fn share_x(self) -> bool {
        matches!(self, Self::Fixed | Self::FreeY)
    }

    pub fn share_y(self) -> bool {
        matches!(self, Self::Fixed | Self::FreeX)
    }
}

/// Multi-panel faceting specification.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FacetSpec {
    #[default]
    None,
    /// 2D matrix of panels conditioned on row and/or column variables.
    Grid {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rows: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cols: Option<String>,
        #[serde(default = "default_true")]
        share_x: bool,
        #[serde(default = "default_true")]
        share_y: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        row_order: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        col_order: Option<Vec<String>>,
        #[serde(default)]
        margin_titles: bool,
    },
    /// 1D ribbon of panels wrapped across `ncol` columns.
    Wrap {
        by: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ncol: Option<usize>,
        #[serde(default)]
        scales: FacetScales,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order: Option<Vec<String>>,
    },
}

/// Axis scale specification (`linear`, `log`, `symlog`, `sqrt`, `asinh`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AxisScaleSpec {
    Linear,
    Log {
        #[serde(default = "default_log_base")]
        base: f64,
    },
    Symlog {
        #[serde(default = "default_linthresh")]
        linthresh: f64,
        #[serde(default = "default_linscale")]
        linscale: f64,
        #[serde(default = "default_log_base")]
        base: f64,
    },
    Sqrt,
    Asinh {
        #[serde(default = "default_linthresh")]
        linear_width: f64,
    },
}

fn default_log_base() -> f64 {
    10.0
}

fn default_linthresh() -> f64 {
    1.0
}

fn default_linscale() -> f64 {
    1.0
}

/// Color scale override for categorical or continuous color aesthetics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ColorScaleSpec {
    /// Named Plotato color cycle or colormap (e.g. `"Viridis"`, `"OkabeIto"`, `"tab10"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palette: Option<String>,
    /// Explicit hex/CSS color list for categorical levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colors: Option<Vec<String>>,
    /// Explicit category ordering for categorical hue/color.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<Vec<String>>,
    /// Explicit continuous normalization bounds `[vmin, vmax]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<(f64, f64)>,
    /// Force continuous or discrete interpretation when a numeric column is mapped to `color`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discrete: Option<bool>,
}

/// Collection of scale overrides for x, y, color, and size aesthetics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScaleSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<AxisScaleSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<AxisScaleSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlim: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylim: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<ColorScaleSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_range: Option<(f64, f64)>,
}

/// Figure-level and axis-level text labels.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LabelsSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlabel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylabel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<String>,
}

/// Theme and layout styling overrides for the compiled figure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeSpec {
    /// Named Plotato theme (`"ultraplot"`, `"publication"`, `"nature"`, `"dark"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_in: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_width_in: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_aspect: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpi: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legend_loc: Option<String>,
    #[serde(default = "default_true")]
    pub show_legend: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abc: Option<String>,
}

impl Default for ThemeSpec {
    fn default() -> Self {
        Self {
            name: None,
            grid: None,
            size_in: None,
            ref_width_in: None,
            ref_aspect: None,
            dpi: None,
            legend_loc: None,
            show_legend: true,
            abc: None,
        }
    }
}

/// Complete declarative grammar specification compiled into a `FigureSpec`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GrammarSpec {
    #[serde(default)]
    pub aes: Aes,
    #[serde(default)]
    pub layers: Vec<LayerSpec>,
    #[serde(default)]
    pub facet: FacetSpec,
    #[serde(default)]
    pub scales: ScaleSpec,
    #[serde(default)]
    pub labels: LabelsSpec,
    #[serde(default)]
    pub theme: ThemeSpec,
    /// Optional inline table data (used when FFI/JSON callers embed data inside the spec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}
