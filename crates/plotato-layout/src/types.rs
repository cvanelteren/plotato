use plotato_core::{
    ColorNorm, ColorbarExtend, LegendEntry, Side, SpineOffset, TickLoc, TickResult, TwinKind,
};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, TextAlign, Theme, TickDirection};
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
    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        Self {
            x: x0,
            y: y0,
            width: (x1 - x0).max(0.0),
            height: (y1 - y0).max(0.0),
        }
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
/// All `PositionedText` values emitted by `plotato-layout` (`suptitle`, `title`, `abc_label`,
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
    #[serde(default)]
    pub axes_id: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<TwinKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<Side>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_pos_pt: Option<f64>,
}

/// Resolve the canvas coordinate (`x` for `Left`/`Right`, `y` for `Top`/`Bottom`)
/// of a spine on `side`, honoring any matching [`SpineOffset`].
pub fn resolve_spine_coord(pb: Rect, side: Side, offsets: &[SpineOffset]) -> f64 {
    if let Some(off) = offsets.iter().rev().find(|o| o.side == side) {
        if let Some(f) = off.axes_frac.filter(|v| v.is_finite()) {
            return match side {
                Side::Left | Side::Right => pb.x + f * pb.width,
                Side::Top | Side::Bottom => pb.bottom() - f * pb.height,
            };
        }
        if let Some(pt) = off.outward_pt.filter(|v| v.is_finite()) {
            return match side {
                Side::Left => pb.x - pt,
                Side::Right => pb.right() + pt,
                Side::Top => pb.y - pt,
                Side::Bottom => pb.bottom() + pt,
            };
        }
    }
    match side {
        Side::Left => pb.x,
        Side::Right => pb.right(),
        Side::Top => pb.y,
        Side::Bottom => pb.bottom(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelLayout {
    pub side: Side,
    pub axes: Box<AxesLayout>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsetLayout {
    pub axes: Box<AxesLayout>,
    /// Highlighted zoom rectangle inside the host axes' `plot_box` (canvas `pt`), when `indicate_zoom` is true.
    pub indicator_rect: Option<Rect>,
    /// Connector line segments `((x0, y0), (x1, y1))` in canvas `pt` linking `indicator_rect` to `axes.plot_box`.
    pub connectors: Vec<([f64; 2], [f64; 2])>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondaryAxisLayout {
    pub side: Side,
    /// `(host_data_value, label)` pairs already mapped into the host axis's coordinate domain.
    pub ticks: Vec<(f64, String)>,
    pub label: Option<PositionedText>,
}

/// A single collision-free, positioned geographic graticule edge label in canvas coordinates (`pt`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoEdgeLabelLayout {
    /// Formatted label text (e.g. `"60°N"`, `"120°W"`, `"45°30'N"`).
    pub text: String,
    /// Anchor x-coordinate of the text in canvas points (`pt`, top-left origin).
    pub x: f64,
    /// Anchor y-coordinate of the text in canvas points (`pt`, top-left origin).
    pub y: f64,
    /// Exact boundary intersection point x-coordinate in canvas points (`pt`).
    pub anchor_x: f64,
    /// Exact boundary intersection point y-coordinate in canvas points (`pt`).
    pub anchor_y: f64,
    /// Outward unit normal `[nx, ny]` in canvas space (`+y` down).
    pub normal: [f64; 2],
    /// Font size in `pt`.
    pub font_size: f64,
    /// Text color.
    pub color: Color,
    /// Horizontal text anchor alignment.
    pub align: TextAlign,
    /// Rotation in degrees around `(x, y)` in canvas space (matching SVG `rotate(deg, x, y)`).
    pub rotation_deg: f64,
    /// `true` for longitude (meridian) labels, `false` for latitude (parallel) labels.
    pub is_lon: bool,
    /// Boundary side (`0 = bottom`, `1 = top`, `2 = left`, `3 = right`).
    pub side: u8,
    /// Underlying geographic coordinate value in degrees.
    pub value_deg: f64,
    /// Whether renderers should emit a short outward tick mark at `(anchor_x, anchor_y)`.
    pub draw_tick_mark: bool,
    /// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in canvas `pt`.
    pub bbox: [f64; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesLayout {
    pub axes_id: usize,
    pub plot_box: Rect,
    pub outer_box: Rect,
    #[serde(default)]
    pub figure_size_pt: (f64, f64),
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub z_bounds: Option<(f64, f64)>,
    pub x_ticks: TickResult,
    pub y_ticks: TickResult,
    pub z_ticks: Option<TickResult>,
    pub show_x_ticklabels: bool,
    pub show_y_ticklabels: bool,
    pub title: Option<PositionedText>,
    #[serde(default)]
    pub extra_titles: Vec<PositionedText>,
    pub abc_label: Option<PositionedText>,
    pub xlabel: Option<PositionedText>,
    pub ylabel: Option<PositionedText>,
    #[serde(default)]
    pub twin_x: Option<Box<TwinAxisLayout>>,
    #[serde(default)]
    pub twin_y: Option<Box<TwinAxisLayout>>,
    #[serde(default)]
    pub extra_twins: Vec<TwinAxisLayout>,
    #[serde(default)]
    pub spine_offsets: Vec<SpineOffset>,
    #[serde(default)]
    pub panels: Vec<PanelLayout>,
    #[serde(default)]
    pub insets: Vec<InsetLayout>,
    #[serde(default)]
    pub secondary_axes: Vec<SecondaryAxisLayout>,
    #[serde(default)]
    pub grid_minor_x: bool,
    #[serde(default)]
    pub grid_minor_y: bool,
    #[serde(default)]
    pub tick_rotation_x: f64,
    #[serde(default)]
    pub tick_rotation_y: f64,
    #[serde(default)]
    pub spine_x_bounds: Option<(f64, f64)>,
    #[serde(default)]
    pub spine_y_bounds: Option<(f64, f64)>,
    #[serde(default)]
    pub x_spine_loc: Option<String>,
    #[serde(default)]
    pub y_spine_loc: Option<String>,
    #[serde(default)]
    pub x_tick_loc: Option<Side>,
    #[serde(default)]
    pub y_tick_loc: Option<Side>,
    #[serde(default)]
    pub xtick_loc: Option<TickLoc>,
    #[serde(default)]
    pub ytick_loc: Option<TickLoc>,
    #[serde(default)]
    pub xtick_label_loc: Option<TickLoc>,
    #[serde(default)]
    pub ytick_label_loc: Option<TickLoc>,
    #[serde(default)]
    pub tick_dir_x: Option<TickDirection>,
    #[serde(default)]
    pub tick_dir_y: Option<TickDirection>,
    #[serde(default)]
    pub tick_label_size_x: Option<f64>,
    #[serde(default)]
    pub tick_label_size_y: Option<f64>,
    #[serde(default)]
    pub tick_label_weight_x: Option<FontWeight>,
    #[serde(default)]
    pub tick_label_weight_y: Option<FontWeight>,
    #[serde(default)]
    pub xtick_len_pt: Option<f64>,
    #[serde(default)]
    pub ytick_len_pt: Option<f64>,
    #[serde(default)]
    pub xtick_minor_len_pt: Option<f64>,
    #[serde(default)]
    pub ytick_minor_len_pt: Option<f64>,
    #[serde(default)]
    pub xtick_width_pt: Option<f64>,
    #[serde(default)]
    pub ytick_width_pt: Option<f64>,
    #[serde(default)]
    pub title_border: bool,
    #[serde(default)]
    pub title_bbox: bool,
    #[serde(default)]
    pub abc_border: bool,
    #[serde(default)]
    pub abc_bbox: bool,
    #[serde(default)]
    pub grid_linestyle: Option<LineStyle>,
    #[serde(default)]
    pub grid_linewidth: Option<f64>,
    #[serde(default)]
    pub grid_alpha: Option<f64>,
    #[serde(default)]
    pub title_weight: Option<FontWeight>,
    #[serde(default)]
    pub title_color: Option<Color>,
    #[serde(default)]
    pub label_pad_x: Option<f64>,
    #[serde(default)]
    pub label_pad_y: Option<f64>,
    #[serde(default)]
    pub abc_size: Option<f64>,
    #[serde(default)]
    pub abc_color: Option<Color>,
    #[serde(default)]
    pub spine_linewidth: Option<f64>,
    #[serde(default)]
    pub spine_lw_bottom: Option<f64>,
    #[serde(default)]
    pub spine_lw_top: Option<f64>,
    #[serde(default)]
    pub spine_lw_left: Option<f64>,
    #[serde(default)]
    pub spine_lw_right: Option<f64>,
    #[serde(default)]
    pub grid_linestyle_x: Option<LineStyle>,
    #[serde(default)]
    pub grid_linestyle_y: Option<LineStyle>,
    #[serde(default)]
    pub grid_linewidth_x: Option<f64>,
    #[serde(default)]
    pub grid_linewidth_y: Option<f64>,
    #[serde(default)]
    pub grid_alpha_x: Option<f64>,
    #[serde(default)]
    pub grid_alpha_y: Option<f64>,
    #[serde(default)]
    pub grid_color_x: Option<Color>,
    #[serde(default)]
    pub grid_color_y: Option<Color>,
    /// Pre-solved collision-free geographic graticule edge labels in canvas coordinates (`pt`).
    #[serde(default)]
    pub geo_labels: Vec<GeoEdgeLabelLayout>,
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
    #[serde(default)]
    pub extend: ColorbarExtend,
    #[serde(default)]
    pub frame_rect: Option<Rect>,
    #[serde(default)]
    pub frame_alpha: f32,
    #[serde(default)]
    pub draw_edges: bool,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default)]
    pub tick_loc: Option<Side>,
    #[serde(default)]
    pub tick_len_pt: Option<f64>,
    #[serde(default)]
    pub tick_dir: Option<TickDirection>,
    #[serde(default)]
    pub minor_ticks: bool,
    #[serde(default)]
    pub extend_size_pt: Option<f64>,
    #[serde(default)]
    pub extend_rect: bool,
    #[serde(default)]
    pub label_size: Option<f64>,
    #[serde(default)]
    pub tick_label_size: Option<f64>,
    #[serde(default)]
    pub explicit_ticks: bool,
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
    #[serde(default)]
    pub markersize: Option<f64>,
    #[serde(default)]
    pub edgecolor: Option<Color>,
    #[serde(default)]
    pub hatch: Option<HatchPattern>,
    /// Resolved per-item text color override (`entry.text_color` or legend `label_color`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_color: Option<Color>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendLayout {
    pub box_rect: Rect,
    pub title: Option<PositionedText>,
    pub items: Vec<LegendItemLayout>,
    pub frameon: bool,
    pub facecolor: Color,
    pub edgecolor: Color,
    /// `true` when the user set the legend `facecolor` explicitly.
    #[serde(default)]
    pub explicit_facecolor: bool,
    /// `true` when the user set the legend `edgecolor` explicitly.
    #[serde(default)]
    pub explicit_edgecolor: bool,
    pub framealpha: f32,
    pub fontsize: f64,
    #[serde(default)]
    pub fancybox: bool,
    #[serde(default)]
    pub shadow: bool,
    #[serde(default)]
    pub columnspacing_pt: Option<f64>,
    #[serde(default)]
    pub pad_pt: Option<f64>,
    #[serde(default)]
    pub bbox_to_anchor: Option<[f64; 2]>,
    #[serde(default)]
    pub bbox_to_anchor_size: Option<[f64; 2]>,
    /// Legend-wide label text color override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_color: Option<Color>,
    /// Legend title text color override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title_color: Option<Color>,
}

impl LegendLayout {
    /// Effective label text color for `item`: per-item override, entry override,
    /// legend-wide `label_color`, then `theme.label_color`.
    #[inline]
    pub fn item_text_color(&self, item: &LegendItemLayout, theme: &Theme) -> Color {
        item.text_color
            .or(item.entry.text_color)
            .or(self.label_color)
            .unwrap_or(theme.label_color)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutResult {
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
    pub dpi: f64,
    #[serde(default)]
    pub theme: Theme,
    pub suptitle: Option<PositionedText>,
    pub axes: Vec<AxesLayout>,
    pub span_labels: Vec<PositionedText>,
    pub colorbars: Vec<ColorbarLayout>,
    pub legends: Vec<LegendLayout>,
}

/// Resolve `(draw_bottom, draw_top)` for X tick marks.
#[inline]
pub fn resolve_x_tick_sides(x_tick_loc: Option<Side>, xtick_loc: Option<TickLoc>) -> (bool, bool) {
    match xtick_loc {
        Some(TickLoc::Neither) => (false, false),
        Some(TickLoc::Top) => (false, true),
        Some(TickLoc::Bottom) => (true, false),
        Some(TickLoc::Both) => (true, true),
        _ => match x_tick_loc {
            Some(Side::Top) => (false, true),
            _ => (true, false),
        },
    }
}

/// Resolve `(draw_left, draw_right)` for Y tick marks.
#[inline]
pub fn resolve_y_tick_sides(y_tick_loc: Option<Side>, ytick_loc: Option<TickLoc>) -> (bool, bool) {
    match ytick_loc {
        Some(TickLoc::Neither) => (false, false),
        Some(TickLoc::Right) => (false, true),
        Some(TickLoc::Left) => (true, false),
        Some(TickLoc::Both) => (true, true),
        _ => match y_tick_loc {
            Some(Side::Right) => (false, true),
            _ => (true, false),
        },
    }
}

/// Resolve `(show_bottom, show_top)` for X tick labels.
#[inline]
pub fn resolve_x_tick_label_sides(
    show_x_ticklabels: bool,
    x_tick_loc: Option<Side>,
    xtick_loc: Option<TickLoc>,
    xtick_label_loc: Option<TickLoc>,
) -> (bool, bool) {
    if !show_x_ticklabels {
        return (false, false);
    }
    match xtick_label_loc {
        Some(TickLoc::Neither) => (false, false),
        Some(TickLoc::Top) => (false, true),
        Some(TickLoc::Bottom) => (true, false),
        Some(TickLoc::Both) => (true, true),
        _ => match xtick_loc {
            Some(TickLoc::Top) => (false, true),
            Some(TickLoc::Bottom) | Some(TickLoc::Both) => (true, false),
            _ => match x_tick_loc {
                Some(Side::Top) => (false, true),
                _ => (true, false),
            },
        },
    }
}

/// Resolve `(show_left, show_right)` for Y tick labels.
#[inline]
pub fn resolve_y_tick_label_sides(
    show_y_ticklabels: bool,
    y_tick_loc: Option<Side>,
    ytick_loc: Option<TickLoc>,
    ytick_label_loc: Option<TickLoc>,
) -> (bool, bool) {
    if !show_y_ticklabels {
        return (false, false);
    }
    match ytick_label_loc {
        Some(TickLoc::Neither) => (false, false),
        Some(TickLoc::Right) => (false, true),
        Some(TickLoc::Left) => (true, false),
        Some(TickLoc::Both) => (true, true),
        _ => match ytick_loc {
            Some(TickLoc::Right) => (false, true),
            Some(TickLoc::Left) | Some(TickLoc::Both) => (true, false),
            _ => match y_tick_loc {
                Some(Side::Right) => (false, true),
                _ => (true, false),
            },
        },
    }
}
