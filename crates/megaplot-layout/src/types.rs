use megaplot_core::{ColorNorm, LegendEntry, Side, TickResult};
use megaplot_style::{Color, FontWeight, TextAlign};
use serde::{Deserialize, Serialize};

/// Axis-aligned rectangle in typographic points (`pt`), top-left origin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    #[inline]
    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }

    #[inline]
    pub fn center_x(&self) -> f64 {
        self.x + 0.5 * self.width
    }

    #[inline]
    pub fn center_y(&self) -> f64 {
        self.y + 0.5 * self.height
    }
}

/// Positioned text element in canvas point coordinates (`pt`, top-left origin, `+y` down).
///
/// ## L3 Renderer Positioning Contract
/// All `PositionedText` values emitted by `megaplot-layout` (`suptitle`, `title`, `abc_label`,
/// `xlabel`, `ylabel`, `span_labels`, `colorbar.label`, `legend.title`) use the exact same
/// anchor convention:
/// - `x, y`: horizontal anchor according to `align` (`Left` = left edge, `Center` = horizontal
///   center, `Right` = right edge) and **vertical center** (midline of the text bounding box,
///   i.e., `dominant-baseline="central"` in SVG).
/// - `rotation_deg`: rotation around `(x, y)` in canvas space (matching SVG `rotate(deg, x, y)`,
///   so `-90.0` rotates vertical y-axis / colorbar labels to read bottom-to-top).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionedText {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub font_size: f64,
    pub weight: FontWeight,
    pub color: Color,
    pub align: TextAlign,
    /// Rotation in degrees around `(x, y)` (e.g., `-90.0` for bottom-to-top vertical labels).
    pub rotation_deg: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwinAxisLayout {
    pub bounds: (f64, f64),
    pub ticks: TickResult,
    pub label: Option<PositionedText>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelLayout {
    pub side: Side,
    pub axes: Box<AxesLayout>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesLayout {
    pub axes_id: usize,
    pub plot_box: Rect,
    pub outer_box: Rect,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub z_bounds: Option<(f64, f64)>,
    pub x_ticks: TickResult,
    pub y_ticks: TickResult,
    pub z_ticks: Option<TickResult>,
    pub show_x_ticklabels: bool,
    pub show_y_ticklabels: bool,
    pub title: Option<PositionedText>,
    pub abc_label: Option<PositionedText>,
    pub xlabel: Option<PositionedText>,
    pub ylabel: Option<PositionedText>,
    #[serde(default)]
    pub twin_x: Option<Box<TwinAxisLayout>>,
    #[serde(default)]
    pub twin_y: Option<Box<TwinAxisLayout>>,
    #[serde(default)]
    pub panels: Vec<PanelLayout>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorbarLayout {
    pub bar_rect: Rect,
    pub side: Side,
    pub horizontal: bool,
    pub colormap: String,
    pub vmin: f64,
    pub vmax: f64,
    #[serde(default)]
    pub norm: ColorNorm,
    pub ticks: TickResult,
    pub label: Option<PositionedText>,
}

/// Single legend item layout.
///
/// `label_x` is the left edge of the label (`TextAlign::Left`), and `label_y` is the
/// vertical center (midline) of the label, matching `PositionedText`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendItemLayout {
    pub entry: LegendEntry,
    pub swatch_rect: Rect,
    pub label_x: f64,
    pub label_y: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendLayout {
    pub box_rect: Rect,
    pub title: Option<PositionedText>,
    pub items: Vec<LegendItemLayout>,
    pub frameon: bool,
    pub facecolor: Color,
    pub edgecolor: Color,
    pub framealpha: f32,
    pub fontsize: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutResult {
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
    pub dpi: f64,
    pub suptitle: Option<PositionedText>,
    pub axes: Vec<AxesLayout>,
    pub span_labels: Vec<PositionedText>,
    pub colorbars: Vec<ColorbarLayout>,
    pub legends: Vec<LegendLayout>,
}
