//! Shared twin-X and twin-Y axis chrome geometry and styling resolution.

use crate::display_list::DisplayRect;
use crate::{AxesSpec, Side, TwinKind};
use plotato_style::{Color, Theme, TickDirection};

use super::resolve_spine_coord_rect;

/// Host spine visibility flags needed to decide whether a twin spine overlaps a host spine.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostSpinesDrawn {
    /// Whether the host drew a left spine.
    pub left: bool,
    /// Whether the host drew a right spine.
    pub right: bool,
    /// Whether the host drew a top spine.
    pub top: bool,
    /// Whether the host drew a bottom spine.
    pub bottom: bool,
}

/// Resolved twin-axis chrome geometry, colors, and tick metrics.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedTwinChrome {
    /// Side on which the twin spine is drawn.
    pub side: Side,
    /// Primary coordinate of the twin spine (`x` for `TwinX`, `y` for `TwinY`).
    pub spine_pos: f64,
    /// Whether the spine is offset away from the default plot-box edge.
    pub is_offset: bool,
    /// Whether the twin spine is enabled by the twin's spine visibility settings.
    pub draw_spine: bool,
    /// Whether the twin spine should be drawn when suppressing redundant overlap with the host spine.
    pub draw_spine_respecting_host: bool,
    /// Whether an explicit per-side spine color override is present on the twin.
    pub has_side_spine_override: bool,
    /// Resolved spine color.
    pub spine_col: Color,
    /// Resolved major tick color.
    pub tick_col: Color,
    /// Resolved minor tick color.
    pub minor_tick_col: Color,
    /// Resolved tick label color.
    pub tick_label_col: Color,
    /// Resolved tick direction.
    pub tick_dir: TickDirection,
    /// Resolved major tick length in points.
    pub major_len: f64,
    /// Resolved major tick linewidth in points.
    pub major_w: f64,
    /// Resolved minor tick length in points.
    pub minor_len: f64,
    /// Resolved minor tick linewidth in points.
    pub minor_w: f64,
    /// Outward tick projection length used to offset tick labels.
    pub tick_out: f64,
    /// Resolved tick label font size in points.
    pub tick_fs: f64,
    /// Whether outward ticks point toward positive screen coordinates.
    pub positive_outward: bool,
    /// Whether minor ticks are enabled on this twin axis.
    pub minor_ticks_enabled: bool,
    /// Tick label rotation in degrees (spec convention, before sign negation).
    pub tick_rotation_deg: f64,
}

/// Resolve twin-axis spine placement, visibility, colors, and tick sizing for `TwinX` or `TwinY`.
pub fn resolve_twin_chrome(
    pb: DisplayRect,
    twin: &AxesSpec,
    kind: TwinKind,
    layout_side: Option<Side>,
    layout_spine_pos_pt: Option<f64>,
    host_spines: HostSpinesDrawn,
    theme: &Theme,
) -> ResolvedTwinChrome {
    let tc = &twin.config;
    match kind {
        TwinKind::TwinX => {
            let side = layout_side.unwrap_or(Side::Right);
            let is_left = side == Side::Left;
            let default_x = if is_left { pb.x } else { pb.right() };
            let spine_pos = layout_spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord_rect(pb, side, &tc.spine_offsets));
            let is_offset = (spine_pos - default_x).abs() > 1e-6;
            let draw_spine = tc
                .spines
                .map(|s| if is_left { s.left } else { s.right })
                .unwrap_or(true);
            let host_drew_same = if is_left {
                host_spines.left
            } else {
                host_spines.right
            };
            let side_spine_ov = if is_left {
                tc.spine_color_left
            } else {
                tc.spine_color_right
            };
            let spine_col = side_spine_ov.or(tc.y_color).unwrap_or(theme.axes_edgecolor);
            let draw_spine_respecting_host = draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || tc.y_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0;
            let tick_col = tc.tick_color_y.or(tc.y_color).unwrap_or(theme.tick_color);
            let minor_tick_col = tc.tick_minor_color_y.unwrap_or(tick_col);
            let tick_label_col = tc
                .tick_label_color_y
                .or(tc.y_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = tc.tick_dir_y.unwrap_or(theme.tick_direction);
            let major_len = tc
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = tc
                .ytick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len = if let Some(v) = tc.ytick_minor_len_pt.filter(|v| v.is_finite()) {
                v.max(0.0)
            } else if tc.ytick_len_pt.is_some() {
                major_len * 0.6
            } else {
                theme.tick_minor_size
            };
            let minor_w = if tc.ytick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = tc
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            ResolvedTwinChrome {
                side,
                spine_pos,
                is_offset,
                draw_spine,
                draw_spine_respecting_host,
                has_side_spine_override: side_spine_ov.is_some(),
                spine_col,
                tick_col,
                minor_tick_col,
                tick_label_col,
                tick_dir,
                major_len,
                major_w,
                minor_len,
                minor_w,
                tick_out,
                tick_fs,
                positive_outward: !is_left,
                minor_ticks_enabled: tc.minor_ticks_y.unwrap_or(theme.tick_minor_visible),
                tick_rotation_deg: tc.tick_rotation_y,
            }
        }
        TwinKind::TwinY => {
            let side = layout_side.unwrap_or(Side::Top);
            let is_bottom = side == Side::Bottom;
            let default_y = if is_bottom { pb.bottom() } else { pb.y };
            let spine_pos = layout_spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord_rect(pb, side, &tc.spine_offsets));
            let is_offset = (spine_pos - default_y).abs() > 1e-6;
            let draw_spine = tc
                .spines
                .map(|s| if is_bottom { s.bottom } else { s.top })
                .unwrap_or(true);
            let host_drew_same = if is_bottom {
                host_spines.bottom
            } else {
                host_spines.top
            };
            let side_spine_ov = if is_bottom {
                tc.spine_color_bottom
            } else {
                tc.spine_color_top
            };
            let spine_col = side_spine_ov.or(tc.x_color).unwrap_or(theme.axes_edgecolor);
            let draw_spine_respecting_host = draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || tc.x_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0;
            let tick_col = tc.tick_color_x.or(tc.x_color).unwrap_or(theme.tick_color);
            let minor_tick_col = tc.tick_minor_color_x.unwrap_or(tick_col);
            let tick_label_col = tc
                .tick_label_color_x
                .or(tc.x_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = tc.tick_dir_x.unwrap_or(theme.tick_direction);
            let major_len = tc
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = tc
                .xtick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len = if let Some(v) = tc.xtick_minor_len_pt.filter(|v| v.is_finite()) {
                v.max(0.0)
            } else if tc.xtick_len_pt.is_some() {
                major_len * 0.6
            } else {
                theme.tick_minor_size
            };
            let minor_w = if tc.xtick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = tc
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            ResolvedTwinChrome {
                side,
                spine_pos,
                is_offset,
                draw_spine,
                draw_spine_respecting_host,
                has_side_spine_override: side_spine_ov.is_some(),
                spine_col,
                tick_col,
                minor_tick_col,
                tick_label_col,
                tick_dir,
                major_len,
                major_w,
                minor_len,
                minor_w,
                tick_out,
                tick_fs,
                positive_outward: is_bottom,
                minor_ticks_enabled: tc.minor_ticks_x.unwrap_or(theme.tick_minor_visible),
                tick_rotation_deg: tc.tick_rotation_x,
            }
        }
    }
}
