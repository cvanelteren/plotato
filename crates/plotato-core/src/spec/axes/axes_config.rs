use super::super::*;
use super::projection::{default_true_flag, is_true};

/// Complete per-axes formatting, scale, limit, tick, grid, spine, and title configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesConfig {
    /// Primary axes title string.
    pub title: Option<String>,
    /// Horizontal alignment of the primary axes title (`Left`, `Center`, or `Right`).
    pub title_align: TextAlign,
    /// Outer left-aligned title above the axes top spine.
    #[serde(default)]
    pub ltitle: Option<String>,
    /// Outer right-aligned title above the axes top spine.
    #[serde(default)]
    pub rtitle: Option<String>,
    /// Inner upper-left corner title inside the plot box.
    #[serde(default)]
    pub ultitle: Option<String>,
    /// Inner upper-center title inside the plot box.
    #[serde(default)]
    pub uctitle: Option<String>,
    /// Inner upper-right corner title inside the plot box.
    #[serde(default)]
    pub urtitle: Option<String>,
    /// Inner lower-left corner title inside the plot box.
    #[serde(default)]
    pub lltitle: Option<String>,
    /// Inner lower-center title inside the plot box.
    #[serde(default)]
    pub lctitle: Option<String>,
    /// Inner lower-right corner title inside the plot box.
    #[serde(default)]
    pub lrtitle: Option<String>,
    /// X-axis title label.
    pub xlabel: Option<String>,
    /// Y-axis title label.
    pub ylabel: Option<String>,
    /// Z-axis title label for 3D axes.
    pub zlabel: Option<String>,
    /// Optional explicit x-axis data limits `(xmin, xmax)`.
    pub xlim: Option<(f64, f64)>,
    /// Optional explicit y-axis data limits `(ymin, ymax)`.
    pub ylim: Option<(f64, f64)>,
    /// Optional explicit z-axis data limits `(zmin, zmax)` for 3D axes.
    pub zlim: Option<(f64, f64)>,
    /// Coordinate transform scale for the x-axis.
    pub xscale: ScaleKind,
    /// Coordinate transform scale for the y-axis.
    pub yscale: ScaleKind,
    /// Coordinate transform scale for the z-axis in 3D plots.
    pub zscale: ScaleKind,
    /// Whether to invert the x-axis direction (high values on the left).
    pub invert_x: bool,
    /// Whether to invert the y-axis direction (high values at the bottom).
    pub invert_y: bool,
    /// Optional fixed data aspect (`dy / dx` pixel ratio, e.g. `Some(1.0)` for equal aspect).
    pub aspect: Option<f64>,
    /// Override visibility of vertical major gridlines (`None` inherits theme).
    pub grid_x: Option<bool>,
    /// Override visibility of horizontal major gridlines (`None` inherits theme).
    pub grid_y: Option<bool>,
    /// Override visibility of x-axis minor tick marks.
    pub minor_ticks_x: Option<bool>,
    /// Override visibility of y-axis minor tick marks.
    pub minor_ticks_y: Option<bool>,
    /// Per-edge spine visibility override (`None` inherits theme).
    pub spines: Option<SpineVisibility>,
    /// Explicit major x-axis tick positions in data coordinates.
    pub xticks: Option<Vec<f64>>,
    /// Explicit major y-axis tick positions in data coordinates.
    pub yticks: Option<Vec<f64>>,
    /// Explicit custom x-axis tick label strings matching `xticks`.
    pub xticklabels: Option<Vec<String>>,
    /// Explicit custom y-axis tick label strings matching `yticks`.
    pub yticklabels: Option<Vec<String>>,
    /// Counter-clockwise rotation angle in degrees for x-axis tick labels.
    pub tick_rotation_x: f64,
    /// Optional axes plot-box background fill color overriding the theme.
    pub facecolor: Option<Color>,
    /// Optional fractional horizontal data padding added when auto-scaling `xlim`.
    pub margin_x: Option<f64>,
    /// Optional fractional vertical data padding added when auto-scaling `ylim`.
    pub margin_y: Option<f64>,
    /// Optional per-axes color cycle overriding the figure theme cycle.
    pub cycle: Option<ColorCycle>,
    /// Default scalar color normalization shared by colormapped series on this axes.
    #[serde(default)]
    pub color_norm: ColorNorm,
    /// Secondary coordinate axes rendered on opposite edges.
    #[serde(default)]
    pub secondary_axes: Vec<SecondaryAxisSpec>,
    /// Default hatch pattern for filled patches on this axes.
    #[serde(default)]
    pub hatch: HatchPattern,
    /// Override visibility of vertical minor gridlines.
    #[serde(default)]
    pub grid_minor_x: Option<bool>,
    /// Override visibility of horizontal minor gridlines.
    #[serde(default)]
    pub grid_minor_y: Option<bool>,
    /// Counter-clockwise rotation angle in degrees for y-axis tick labels.
    #[serde(default)]
    pub tick_rotation_y: f64,
    /// Legacy single-side override for x-axis ticks (`Top` or `Bottom`).
    #[serde(default)]
    pub x_tick_loc: Option<Side>,
    /// Legacy single-side override for y-axis ticks (`Left` or `Right`).
    #[serde(default)]
    pub y_tick_loc: Option<Side>,
    /// Sides where x-axis tick marks are drawn (`Bottom`, `Top`, `Both`, or `Neither`).
    #[serde(default)]
    pub xtick_loc: Option<TickLoc>,
    /// Sides where y-axis tick marks are drawn (`Left`, `Right`, `Both`, or `Neither`).
    #[serde(default)]
    pub ytick_loc: Option<TickLoc>,
    /// Sides where x-axis tick labels are drawn.
    #[serde(default)]
    pub xtick_label_loc: Option<TickLoc>,
    /// Sides where y-axis tick labels are drawn.
    #[serde(default)]
    pub ytick_label_loc: Option<TickLoc>,
    /// Direction of x-axis tick marks (`In`, `Out`, or `InOut`).
    #[serde(default)]
    pub tick_dir_x: Option<TickDirection>,
    /// Direction of y-axis tick marks (`In`, `Out`, or `InOut`).
    #[serde(default)]
    pub tick_dir_y: Option<TickDirection>,
    /// Optional Tufte-style spine bounds `(lo, hi)` clipping only the drawn X spine line & X ticks
    /// without altering data `xlim`.
    #[serde(default, alias = "x_spine_bounds")]
    pub x_bounds: Option<(f64, f64)>,
    /// Optional Tufte-style spine bounds `(lo, hi)` clipping only the drawn Y spine line & Y ticks
    /// without altering data `ylim`.
    #[serde(default, alias = "y_spine_bounds")]
    pub y_bounds: Option<(f64, f64)>,
    /// Optional x-axis spine placement specifier (e.g. `"bottom"`, `"top"`, `"zero"`, `"center"`).
    #[serde(default)]
    pub x_spine_loc: Option<String>,
    /// Optional y-axis spine placement specifier (e.g. `"left"`, `"right"`, `"zero"`, `"center"`).
    #[serde(default)]
    pub y_spine_loc: Option<String>,
    /// Optional x-axis label font size in points.
    #[serde(default)]
    pub xlabel_size: Option<f64>,
    /// Optional y-axis label font size in points.
    #[serde(default)]
    pub ylabel_size: Option<f64>,
    /// Optional x-axis label ink color.
    #[serde(default)]
    pub xlabel_color: Option<Color>,
    /// Optional y-axis label ink color.
    #[serde(default)]
    pub ylabel_color: Option<Color>,
    /// Optional normalized position along the x-axis `[0.0, 1.0]` for `xlabel`.
    #[serde(default)]
    pub xlabel_pos: Option<f64>,
    /// Optional normalized position along the y-axis `[0.0, 1.0]` for `ylabel`.
    #[serde(default)]
    pub ylabel_pos: Option<f64>,
    /// Optional side placement for `xlabel` (`Bottom` default, or `Top`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlabel_loc: Option<Side>,
    /// Optional side placement for `ylabel` (`Left` default, or `Right`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylabel_loc: Option<Side>,
    /// Optional counter-clockwise rotation angle in degrees for `xlabel`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlabel_rotation: Option<f64>,
    /// Optional counter-clockwise rotation angle in degrees for `ylabel`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylabel_rotation: Option<f64>,
    /// Unified color override applied to x-axis spine, ticks, tick labels, and label.
    #[serde(default)]
    pub x_color: Option<Color>,
    /// Unified color override applied to y-axis spine, ticks, tick labels, and label.
    #[serde(default)]
    pub y_color: Option<Color>,
    /// Optional x-axis tick label font size in points.
    #[serde(default)]
    pub tick_label_size_x: Option<f64>,
    /// Optional y-axis tick label font size in points.
    #[serde(default)]
    pub tick_label_size_y: Option<f64>,
    /// Optional x-axis tick label font weight.
    #[serde(default)]
    pub tick_label_weight_x: Option<FontWeight>,
    /// Optional y-axis tick label font weight.
    #[serde(default)]
    pub tick_label_weight_y: Option<FontWeight>,
    /// Per-axes subplot label string overriding the figure-level `abc` sequence.
    #[serde(default)]
    pub abc_override: Option<String>,
    /// When `true`, treat `abc_override` as a literal label string rather than an auto-increment template.
    #[serde(default)]
    pub abc_literal: bool,
    /// Per-axes placement override for the subplot `abc` label.
    #[serde(default)]
    pub abc_loc_override: Option<AbcLocation>,
    /// Polar-coordinate settings used when `projection` is [`AxesProjection::Polar`].
    #[serde(default)]
    pub polar: PolarConfig,
    /// Declarative major tick locator strategy for the x-axis.
    #[serde(default)]
    pub x_locator: Option<LocatorSpec>,
    /// Declarative major tick locator strategy for the y-axis.
    #[serde(default)]
    pub y_locator: Option<LocatorSpec>,
    /// Declarative tick label formatter for the x-axis.
    #[serde(default)]
    pub x_formatter: Option<FormatterSpec>,
    /// Declarative tick label formatter for the y-axis.
    #[serde(default)]
    pub y_formatter: Option<FormatterSpec>,
    /// Optional major x-axis tick length in points.
    #[serde(default)]
    pub xtick_len_pt: Option<f64>,
    /// Optional major y-axis tick length in points.
    #[serde(default)]
    pub ytick_len_pt: Option<f64>,
    /// Optional minor x-axis tick length in points.
    #[serde(default)]
    pub xtick_minor_len_pt: Option<f64>,
    /// Optional minor y-axis tick length in points.
    #[serde(default)]
    pub ytick_minor_len_pt: Option<f64>,
    /// Optional x-axis tick stroke width in points.
    #[serde(default)]
    pub xtick_width_pt: Option<f64>,
    /// Optional y-axis tick stroke width in points.
    #[serde(default)]
    pub ytick_width_pt: Option<f64>,
    /// Optional per-tickline visibility mask (`[bottom_0, top_0, bottom_1, top_1, ...]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtick_visible: Option<Vec<bool>>,
    /// Optional per-tickline visibility mask (`[left_0, right_0, left_1, right_1, ...]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ytick_visible: Option<Vec<bool>>,
    /// Optional per-tick-label visibility mask (`[tick_0, tick_1, ...]`) for the x-axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtick_label_visible: Option<Vec<bool>>,
    /// Optional per-tick-label visibility mask (`[tick_0, tick_1, ...]`) for the y-axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ytick_label_visible: Option<Vec<bool>>,
    /// Optional vertical padding between the top spine and axes title in points.
    #[serde(default)]
    pub title_pad_pt: Option<f64>,
    /// Whether to place the primary title above the axes top spine (default `true`).
    #[serde(default = "default_true_flag")]
    pub title_above: bool,
    /// Whether to draw a high-contrast halo border around inner axes titles.
    #[serde(default)]
    pub title_border: bool,
    /// Whether to draw a translucent background box behind inner axes titles.
    #[serde(default)]
    pub title_bbox: bool,
    /// Whether to draw a high-contrast halo border around inner `abc` subplot labels.
    #[serde(default)]
    pub abc_border: bool,
    /// Whether to draw a translucent background box behind inner `abc` subplot labels.
    #[serde(default)]
    pub abc_bbox: bool,
    /// Explicit per-side spine offset displacements (axes fraction or outward points).
    #[serde(default)]
    pub spine_offsets: Vec<SpineOffset>,
    /// When `true` and one axis has explicit limits while the other is auto, compute auto bounds
    /// strictly from in-bounds data points.
    #[serde(default)]
    pub inbounds: bool,
    /// Optional per-axes gridline / graticule color override (set e.g. by [`BasemapPreset`]).
    #[serde(default)]
    pub grid_color: Option<Color>,
    /// Optional gridline dash style shared across both axes.
    #[serde(default)]
    pub grid_linestyle: Option<LineStyle>,
    /// Optional custom gridline dash pattern in points shared across both axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_dash_pattern: Option<Vec<f64>>,
    /// Optional custom gridline dash phase offset in points shared across both axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_dash_offset: Option<f64>,
    /// Optional custom x-axis gridline dash pattern in points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_dash_pattern_x: Option<Vec<f64>>,
    /// Optional custom x-axis gridline dash phase offset in points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_dash_offset_x: Option<f64>,
    /// Optional custom y-axis gridline dash pattern in points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_dash_pattern_y: Option<Vec<f64>>,
    /// Optional custom y-axis gridline dash phase offset in points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_dash_offset_y: Option<f64>,
    /// Optional gridline stroke width in points shared across both axes.
    #[serde(default)]
    pub grid_linewidth: Option<f64>,
    /// Optional gridline opacity in `[0.0, 1.0]` shared across both axes.
    #[serde(default)]
    pub grid_alpha: Option<f64>,
    /// Optional font weight override for the axes title.
    #[serde(default)]
    pub title_weight: Option<FontWeight>,
    /// Optional ink color override for the axes title.
    #[serde(default)]
    pub title_color: Option<Color>,
    /// Optional padding in points between x-axis tick labels and `xlabel`.
    #[serde(default)]
    pub label_pad_x: Option<f64>,
    /// Optional padding in points between y-axis tick labels and `ylabel`.
    #[serde(default)]
    pub label_pad_y: Option<f64>,
    /// Optional font size in points for this axes' `abc` subplot label.
    #[serde(default)]
    pub abc_size: Option<f64>,
    /// Optional ink color for this axes' `abc` subplot label.
    #[serde(default)]
    pub abc_color: Option<Color>,
    /// Optional uniform stroke width in points for all four spines.
    #[serde(default)]
    pub spine_linewidth: Option<f64>,
    /// Optional stroke width override in points for the bottom spine.
    #[serde(default)]
    pub spine_lw_bottom: Option<f64>,
    /// Optional stroke width override in points for the top spine.
    #[serde(default)]
    pub spine_lw_top: Option<f64>,
    /// Optional stroke width override in points for the left spine.
    #[serde(default)]
    pub spine_lw_left: Option<f64>,
    /// Optional stroke width override in points for the right spine.
    #[serde(default)]
    pub spine_lw_right: Option<f64>,
    /// Optional dash style override for vertical (x-axis) gridlines.
    #[serde(default)]
    pub grid_linestyle_x: Option<LineStyle>,
    /// Optional dash style override for horizontal (y-axis) gridlines.
    #[serde(default)]
    pub grid_linestyle_y: Option<LineStyle>,
    /// Optional stroke width override in points for vertical (x-axis) gridlines.
    #[serde(default)]
    pub grid_linewidth_x: Option<f64>,
    /// Optional stroke width override in points for horizontal (y-axis) gridlines.
    #[serde(default)]
    pub grid_linewidth_y: Option<f64>,
    /// Optional opacity override in `[0.0, 1.0]` for vertical (x-axis) gridlines.
    #[serde(default)]
    pub grid_alpha_x: Option<f64>,
    /// Optional opacity override in `[0.0, 1.0]` for horizontal (y-axis) gridlines.
    #[serde(default)]
    pub grid_alpha_y: Option<f64>,
    /// Optional color override for vertical (x-axis) gridlines.
    #[serde(default)]
    pub grid_color_x: Option<Color>,
    /// Optional color override for horizontal (y-axis) gridlines.
    #[serde(default)]
    pub grid_color_y: Option<Color>,
    /// Optional stroke color override for the bottom spine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_bottom: Option<Color>,
    /// Optional stroke color override for the top spine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_top: Option<Color>,
    /// Optional stroke color override for the left spine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_left: Option<Color>,
    /// Optional stroke color override for the right spine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_right: Option<Color>,
    /// Optional stroke color override for major x-axis ticks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_color_x: Option<Color>,
    /// Optional stroke color override for major y-axis ticks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_color_y: Option<Color>,
    /// Optional stroke color override for minor x-axis ticks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_minor_color_x: Option<Color>,
    /// Optional stroke color override for minor y-axis ticks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_minor_color_y: Option<Color>,
    /// Optional ink color override for x-axis tick labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_label_color_x: Option<Color>,
    /// Optional ink color override for y-axis tick labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_label_color_y: Option<Color>,
    /// Whether axis chrome (spines, ticks, tick labels, gridlines, xlabel/ylabel, and axes frame)
    /// is visible. Toggling `axis_on` preserves all underlying styling overrides.
    #[serde(default = "default_true_flag", skip_serializing_if = "is_true")]
    pub axis_on: bool,
    /// Whether the axes frame (spines and background patch) is visible.
    #[serde(default = "default_true_flag", skip_serializing_if = "is_true")]
    pub frame_on: bool,
    /// Controls gridline z-order relative to patches and series (`Below`, `Line`, or `Above`).
    #[serde(default, skip_serializing_if = "AxisBelow::is_default")]
    pub axisbelow: AxisBelow,
    /// Internal marker for a hidden implicit backing canvas created by `plt.figure()`
    /// or last-host `delaxes` (excluded from public `Figure.axes` on JSON round-trip).
    #[serde(default, skip_serializing_if = "is_false")]
    pub internal_backing_canvas: bool,
    /// Optional 3D layer lighting and static export rasterization options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene3d: Option<Scene3DOptions>,
}

impl Default for AxesConfig {
    fn default() -> Self {
        Self {
            title: None,
            title_align: TextAlign::Center,
            ltitle: None,
            rtitle: None,
            ultitle: None,
            uctitle: None,
            urtitle: None,
            lltitle: None,
            lctitle: None,
            lrtitle: None,
            xlabel: None,
            ylabel: None,
            zlabel: None,
            xlim: None,
            ylim: None,
            zlim: None,
            xscale: ScaleKind::Linear,
            yscale: ScaleKind::Linear,
            zscale: ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
            aspect: None,
            grid_x: None,
            grid_y: None,
            minor_ticks_x: None,
            minor_ticks_y: None,
            spines: None,
            xticks: None,
            yticks: None,
            xticklabels: None,
            yticklabels: None,
            tick_rotation_x: 0.0,
            facecolor: None,
            margin_x: None,
            margin_y: None,
            cycle: None,
            color_norm: ColorNorm::Linear,
            secondary_axes: Vec::new(),
            hatch: HatchPattern::None,
            grid_minor_x: None,
            grid_minor_y: None,
            tick_rotation_y: 0.0,
            x_tick_loc: None,
            y_tick_loc: None,
            xtick_loc: None,
            ytick_loc: None,
            xtick_label_loc: None,
            ytick_label_loc: None,
            tick_dir_x: None,
            tick_dir_y: None,
            x_bounds: None,
            y_bounds: None,
            x_spine_loc: None,
            y_spine_loc: None,
            xlabel_size: None,
            ylabel_size: None,
            xlabel_color: None,
            ylabel_color: None,
            xlabel_pos: None,
            ylabel_pos: None,
            xlabel_loc: None,
            ylabel_loc: None,
            xlabel_rotation: None,
            ylabel_rotation: None,
            x_color: None,
            y_color: None,
            tick_label_size_x: None,
            tick_label_size_y: None,
            tick_label_weight_x: None,
            tick_label_weight_y: None,
            abc_override: None,
            abc_literal: false,
            abc_loc_override: None,
            polar: PolarConfig::default(),
            x_locator: None,
            y_locator: None,
            x_formatter: None,
            y_formatter: None,
            xtick_len_pt: None,
            ytick_len_pt: None,
            xtick_minor_len_pt: None,
            ytick_minor_len_pt: None,
            xtick_width_pt: None,
            ytick_width_pt: None,
            xtick_visible: None,
            ytick_visible: None,
            xtick_label_visible: None,
            ytick_label_visible: None,
            title_pad_pt: None,
            title_above: true,
            title_border: false,
            title_bbox: false,
            abc_border: false,
            abc_bbox: false,
            spine_offsets: Vec::new(),
            inbounds: false,
            grid_color: None,
            grid_linestyle: None,
            grid_dash_pattern: None,
            grid_dash_offset: None,
            grid_dash_pattern_x: None,
            grid_dash_offset_x: None,
            grid_dash_pattern_y: None,
            grid_dash_offset_y: None,
            grid_linewidth: None,
            grid_alpha: None,
            title_weight: None,
            title_color: None,
            label_pad_x: None,
            label_pad_y: None,
            abc_size: None,
            abc_color: None,
            spine_linewidth: None,
            spine_lw_bottom: None,
            spine_lw_top: None,
            spine_lw_left: None,
            spine_lw_right: None,
            grid_linestyle_x: None,
            grid_linestyle_y: None,
            grid_linewidth_x: None,
            grid_linewidth_y: None,
            grid_alpha_x: None,
            grid_alpha_y: None,
            grid_color_x: None,
            grid_color_y: None,
            spine_color_bottom: None,
            spine_color_top: None,
            spine_color_left: None,
            spine_color_right: None,
            tick_color_x: None,
            tick_color_y: None,
            tick_minor_color_x: None,
            tick_minor_color_y: None,
            tick_label_color_x: None,
            tick_label_color_y: None,
            axis_on: true,
            frame_on: true,
            axisbelow: AxisBelow::Below,
            internal_backing_canvas: false,
            scene3d: None,
        }
    }
}

impl AxesConfig {
    /// Return whether major x-axis tick `major_idx` on side `is_top` is visible.
    #[inline]
    pub fn xtick_line_visible(&self, major_idx: usize, is_top: bool) -> bool {
        self.xtick_visible
            .as_ref()
            .and_then(|mask| mask.get(major_idx * 2 + usize::from(is_top)).copied())
            .unwrap_or(true)
    }

    /// Return whether major y-axis tick `major_idx` on side `is_right` is visible.
    #[inline]
    pub fn ytick_line_visible(&self, major_idx: usize, is_right: bool) -> bool {
        self.ytick_visible
            .as_ref()
            .and_then(|mask| mask.get(major_idx * 2 + usize::from(is_right)).copied())
            .unwrap_or(true)
    }

    /// Return whether major x-axis tick label `major_idx` is visible.
    #[inline]
    pub fn xtick_label_is_visible(&self, major_idx: usize) -> bool {
        self.xtick_label_visible
            .as_ref()
            .and_then(|mask| mask.get(major_idx).copied())
            .unwrap_or(true)
    }

    /// Return whether major y-axis tick label `major_idx` is visible.
    #[inline]
    pub fn ytick_label_is_visible(&self, major_idx: usize) -> bool {
        self.ytick_label_visible
            .as_ref()
            .and_then(|mask| mask.get(major_idx).copied())
            .unwrap_or(true)
    }
}

/// Geometric patch, reference line/span, or arrow annotation on an axes.
pub(in crate::spec) fn is_false(v: &bool) -> bool {
    !*v
}
