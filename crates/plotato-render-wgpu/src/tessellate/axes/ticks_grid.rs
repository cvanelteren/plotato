//! 2D Cartesian grid lines, major/minor tick marks, and tick labels.

use plotato_core::{AxesSpec, Side, TickLoc, TickResult};
use plotato_layout::render_geometry::clamp_tick_width_pt;
use plotato_layout::{
    Rect, resolve_spine_coord, resolve_x_tick_label_sides, resolve_x_tick_sides,
    resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{FontWeight, LineStyle, TextAlign, Theme, TickDirection, estimate_text_size};

use crate::tessellate::{DataMapper2D, MeshBuilder2D, color_to_arr};
use crate::text::TextLabel;

pub(crate) use plotato_layout::render_geometry::tick_endpoints;

pub(crate) struct CartesianGridParams<'a> {
    pub(crate) pb: Rect,
    pub(crate) ax: &'a AxesSpec,
    pub(crate) x_ticks: &'a TickResult,
    pub(crate) y_ticks: &'a TickResult,
    pub(crate) grid_minor_x: bool,
    pub(crate) grid_minor_y: bool,
    pub(crate) theme: &'a Theme,
    pub(crate) minor_alpha_override: Option<f32>,
    pub(crate) mapper: &'a DataMapper2D<'a>,
}

pub(crate) fn tessellate_cartesian_grid(b2: &mut MeshBuilder2D, params: &CartesianGridParams<'_>) {
    let CartesianGridParams {
        pb,
        ax,
        x_ticks,
        y_ticks,
        grid_minor_x,
        grid_minor_y,
        theme,
        minor_alpha_override,
        mapper,
    } = *params;
    let eff_grid_ls_base = ax.config.grid_linestyle.unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = ax
        .config
        .grid_linewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = ax
        .config
        .grid_alpha
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = ax.config.grid_linestyle_x.unwrap_or(eff_grid_ls_base);
    let grid_lw_x = ax
        .config
        .grid_linewidth_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x = ax
        .config
        .grid_alpha_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = ax.config.grid_color_x.unwrap_or(eff_grid_color_base);

    let grid_ls_y = ax.config.grid_linestyle_y.unwrap_or(eff_grid_ls_base);
    let grid_lw_y = ax
        .config
        .grid_linewidth_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y = ax
        .config
        .grid_alpha_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = ax.config.grid_color_y.unwrap_or(eff_grid_color_base);

    let grid_dash_x = ax
        .config
        .grid_dash_pattern_x
        .as_deref()
        .or(ax.config.grid_dash_pattern.as_deref());
    let grid_dash_off_x = ax.config.grid_dash_offset_x.or(ax.config.grid_dash_offset);
    let grid_dash_y = ax
        .config
        .grid_dash_pattern_y
        .as_deref()
        .or(ax.config.grid_dash_pattern.as_deref());
    let grid_dash_off_y = ax.config.grid_dash_offset_y.or(ax.config.grid_dash_offset);

    let show_grid_x = ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.grid_y.unwrap_or(theme.axes_grid);
    if show_grid_x
        && (grid_ls_x != LineStyle::None || grid_dash_x.is_some())
        && grid_lw_x > 0.0
        && grid_alpha_x > 0.0
    {
        let grid_col = color_to_arr(grid_color_x, grid_alpha_x);
        for t in &x_ticks.major {
            let px = mapper.map_x(t.value);
            if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                b2.push_polyline_styled(
                    &[(px, pb.y), (px, pb.bottom())],
                    grid_lw_x,
                    grid_ls_x,
                    (grid_dash_x, grid_dash_off_x),
                    Some(plotato_style::LineCap::Butt),
                    grid_col,
                );
            }
        }
    }
    if show_grid_y
        && (grid_ls_y != LineStyle::None || grid_dash_y.is_some())
        && grid_lw_y > 0.0
        && grid_alpha_y > 0.0
    {
        let grid_col = color_to_arr(grid_color_y, grid_alpha_y);
        for t in &y_ticks.major {
            let py = mapper.map_y(t.value);
            if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                b2.push_polyline_styled(
                    &[(pb.x, py), (pb.right(), py)],
                    grid_lw_y,
                    grid_ls_y,
                    (grid_dash_y, grid_dash_off_y),
                    Some(plotato_style::LineCap::Butt),
                    grid_col,
                );
            }
        }
    }

    let minor_alpha_x = minor_alpha_override.unwrap_or(grid_alpha_x * 0.55);
    let minor_lw_x = grid_lw_x * 0.75;
    if grid_minor_x
        && (grid_ls_x != LineStyle::None || grid_dash_x.is_some())
        && minor_alpha_x > 0.0
        && minor_lw_x > 0.0
    {
        let minor_col = color_to_arr(grid_color_x, minor_alpha_x);
        for &mv in &x_ticks.minor {
            let px = mapper.map_x(mv);
            if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                b2.push_polyline_styled(
                    &[(px, pb.y), (px, pb.bottom())],
                    minor_lw_x,
                    grid_ls_x,
                    (grid_dash_x, grid_dash_off_x),
                    Some(plotato_style::LineCap::Butt),
                    minor_col,
                );
            }
        }
    }
    let minor_alpha_y = minor_alpha_override.unwrap_or(grid_alpha_y * 0.55);
    let minor_lw_y = grid_lw_y * 0.75;
    if grid_minor_y
        && (grid_ls_y != LineStyle::None || grid_dash_y.is_some())
        && minor_alpha_y > 0.0
        && minor_lw_y > 0.0
    {
        let minor_col = color_to_arr(grid_color_y, minor_alpha_y);
        for &mv in &y_ticks.minor {
            let py = mapper.map_y(mv);
            if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                b2.push_polyline_styled(
                    &[(pb.x, py), (pb.right(), py)],
                    minor_lw_y,
                    grid_ls_y,
                    (grid_dash_y, grid_dash_off_y),
                    Some(plotato_style::LineCap::Butt),
                    minor_col,
                );
            }
        }
    }
}

pub(crate) struct CartesianTicksParams<'a> {
    pub(crate) pb: Rect,
    pub(crate) ax: &'a AxesSpec,
    pub(crate) x_ticks: &'a TickResult,
    pub(crate) y_ticks: &'a TickResult,
    pub(crate) show_x_ticklabels: bool,
    pub(crate) show_y_ticklabels: bool,
    pub(crate) tick_rotation_x: f64,
    pub(crate) tick_rotation_y: f64,
    pub(crate) sx_span: (f64, f64),
    pub(crate) sy_span: (f64, f64),
    pub(crate) x_spine_y: f64,
    pub(crate) y_spine_x: f64,
    pub(crate) x_tick_loc: Option<Side>,
    pub(crate) y_tick_loc: Option<Side>,
    pub(crate) tick_dir_x: Option<TickDirection>,
    pub(crate) tick_dir_y: Option<TickDirection>,
    pub(crate) tick_label_size_x: Option<f64>,
    pub(crate) tick_label_size_y: Option<f64>,
    pub(crate) theme: &'a Theme,
    pub(crate) mapper: &'a DataMapper2D<'a>,
}

pub(crate) fn tessellate_cartesian_ticks(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    params: &CartesianTicksParams<'_>,
) {
    let CartesianTicksParams {
        pb,
        ax,
        x_ticks,
        y_ticks,
        show_x_ticklabels,
        show_y_ticklabels,
        tick_rotation_x,
        tick_rotation_y,
        sx_span,
        sy_span,
        x_spine_y,
        y_spine_x,
        x_tick_loc,
        y_tick_loc,
        tick_dir_x,
        tick_dir_y,
        tick_label_size_x,
        tick_label_size_y,
        theme,
        mapper,
    } = *params;
    let dir_x = tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = ax.config.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = ax.config.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        ax.config
            .xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        ax.config
            .ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = ax
        .config
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = ax
        .config
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let x_major_px: Vec<f64> = x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x(t.value))
        .filter(|px| px.is_finite() && *px >= sx_span.0 - 0.5 && *px <= sx_span.1 + 0.5)
        .collect();
    let y_major_py: Vec<f64> = y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y(t.value))
        .filter(|py| py.is_finite() && *py >= sy_span.0 - 0.5 && *py <= sy_span.1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_px, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_py, pb.height);
    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = ax.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax.config.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = ax.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax.config.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if ax.config.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if ax.config.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let x_minor_px: Vec<f64> = x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x(v))
        .filter(|px| px.is_finite() && *px >= sx_span.0 - 0.5 && *px <= sx_span.1 + 0.5)
        .collect();
    let y_minor_py: Vec<f64> = y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y(v))
        .filter(|py| py.is_finite() && *py >= sy_span.0 - 0.5 && *py <= sy_span.1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_px, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_py, pb.height);
    let fs_x = tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let fs_y = tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_c_x = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let tick_c_y = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let minor_tick_c_x = ax.config.tick_minor_color_x.unwrap_or(tick_c_x);
    let minor_tick_c_y = ax.config.tick_minor_color_y.unwrap_or(tick_c_y);
    let tick_lbl_c_x = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let tick_lbl_c_y = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let tick_col_x = color_to_arr(tick_c_x, 1.0);
    let tick_col_y = color_to_arr(tick_c_y, 1.0);
    let minor_tick_col_x = color_to_arr(minor_tick_c_x, 1.0);
    let minor_tick_col_y = color_to_arr(minor_tick_c_y, 1.0);

    let tick_w_x_font = ax.config.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = ax.config.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;
    let tick_bold_y = tick_w_y_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(x_tick_loc, ax.config.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        show_x_ticklabels,
        x_tick_loc,
        ax.config.xtick_loc,
        ax.config.xtick_label_loc,
    );
    let x_bot_y = x_spine_y;
    let x_top_y = resolve_spine_coord(pb, Side::Top, &ax.config.spine_offsets);

    for (idx, t) in x_ticks.major.iter().enumerate() {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < sx_span.0 - 0.5 || px > sx_span.1 + 0.5 {
            continue;
        }
        if major_len_x > 0.0 && major_w_x > 0.0 {
            if x_ticks_bot && ax.config.xtick_line_visible(idx, false) {
                let (y1, y2) = tick_endpoints(x_bot_y, major_len_x, dir_x, true);
                b2.push_line_segment(px, y1, px, y2, major_w_x, tick_col_x);
            }
            if x_ticks_top && ax.config.xtick_line_visible(idx, true) {
                let (y1, y2) = tick_endpoints(x_top_y, major_len_x, dir_x, false);
                b2.push_line_segment(px, y1, px, y2, major_w_x, tick_col_x);
            }
        }

        if (x_lbls_bot || x_lbls_top)
            && !t.label.is_empty()
            && ax.config.xtick_label_is_visible(idx)
        {
            let (_, th) = estimate_text_size(&t.label, fs_x, tick_bold_x);
            let rot = if tick_rotation_x.is_finite() {
                -tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let ay = x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                let al = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: ay,
                    font_size_pt: fs_x,
                    weight: tick_w_x_font,
                    color: tick_lbl_c_x,
                    align: al,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let ay = x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                let al = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: ay,
                    font_size_pt: fs_x,
                    weight: tick_w_x_font,
                    color: tick_lbl_c_x,
                    align: al,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
        }
    }

    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && (x_ticks_bot || x_ticks_top)
    {
        for &mv in &x_ticks.minor {
            let px = mapper.map_x(mv);
            if !px.is_finite() || px < sx_span.0 - 0.5 || px > sx_span.1 + 0.5 {
                continue;
            }
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, minor_len_x, dir_x, true);
                b2.push_line_segment(px, y1, px, y2, minor_w_x, minor_tick_col_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, minor_len_x, dir_x, false);
                b2.push_line_segment(px, y1, px, y2, minor_w_x, minor_tick_col_x);
            }
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(y_tick_loc, ax.config.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        show_y_ticklabels,
        y_tick_loc,
        ax.config.ytick_loc,
        ax.config.ytick_label_loc,
    );
    let y_left_x = y_spine_x;
    let y_right_x = resolve_spine_coord(pb, Side::Right, &ax.config.spine_offsets);

    for (idx, t) in y_ticks.major.iter().enumerate() {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < sy_span.0 - 0.5 || py > sy_span.1 + 0.5 {
            continue;
        }
        if major_len_y > 0.0 && major_w_y > 0.0 {
            if y_ticks_left && ax.config.ytick_line_visible(idx, false) {
                let (x1, x2) = tick_endpoints(y_left_x, major_len_y, dir_y, false);
                b2.push_line_segment(x1, py, x2, py, major_w_y, tick_col_y);
            }
            if y_ticks_right && ax.config.ytick_line_visible(idx, true) {
                let (x1, x2) = tick_endpoints(y_right_x, major_len_y, dir_y, true);
                b2.push_line_segment(x1, py, x2, py, major_w_y, tick_col_y);
            }
        }

        if (y_lbls_left || y_lbls_right)
            && !t.label.is_empty()
            && ax.config.ytick_label_is_visible(idx)
        {
            let rot = if tick_rotation_y.is_finite() {
                -tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = estimate_text_size(&t.label, fs_y, tick_bold_y);
            let sin_t = rot.to_radians().sin().abs();
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot.abs() - 90.0).abs() < 1.0 {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: fs_y,
                    weight: tick_w_y_font,
                    color: tick_lbl_c_y,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot.abs() - 90.0).abs() < 1.0 {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: fs_y,
                    weight: tick_w_y_font,
                    color: tick_lbl_c_y,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                    font_family: None,
                });
            }
        }
    }

    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && (y_ticks_left || y_ticks_right)
    {
        for &mv in &y_ticks.minor {
            let py = mapper.map_y(mv);
            if !py.is_finite() || py < sy_span.0 - 0.5 || py > sy_span.1 + 0.5 {
                continue;
            }
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, minor_len_y, dir_y, false);
                b2.push_line_segment(x1, py, x2, py, minor_w_y, minor_tick_col_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, minor_len_y, dir_y, true);
                b2.push_line_segment(x1, py, x2, py, minor_w_y, minor_tick_col_y);
            }
        }
    }
}
