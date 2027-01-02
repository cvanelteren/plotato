//! Validation and application helpers for `FigureHandle::format_axes`.

use super::format_axes_types::{
    FormatColorsRaw, FormatLimitsGrid, FormatSpines, FormatTicks, FormatTitlesLabels,
    ParsedFormatColors, parse_colors,
};
use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;
use plotato_style::SpineVisibility;

pub(super) fn parse_tick_loc(raw: &str, name: &str) -> PyResult<TickLoc> {
    TickLoc::from_str_spec(raw).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown {name}={raw:?}; expected 'bottom', 'top', 'left', 'right', 'both', or 'neither'"
        ))
    })
}

fn ensure_finite_pair(pair: Option<(f64, f64)>, name: &str) -> PyResult<()> {
    if let Some((a, b)) = pair
        && (!a.is_finite() || !b.is_finite())
    {
        return Err(PyValueError::new_err(format!(
            "{name} values must be finite"
        )));
    }
    Ok(())
}

fn ensure_unit_alpha(val: Option<f64>, name: &str) -> PyResult<()> {
    if let Some(v) = val
        && (!v.is_finite() || !(0.0..=1.0).contains(&v))
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be in [0.0, 1.0], got {v}"
        )));
    }
    Ok(())
}

fn apply_titles_and_labels(cfg: &mut AxesConfig, t: FormatTitlesLabels) -> PyResult<()> {
    if let Some(v) = t.title {
        cfg.title = Some(v);
    }
    if let Some(ta) = t.title_align {
        cfg.title_align = ta;
    }
    if let Some(xl) = t.xlabel {
        cfg.xlabel = Some(xl);
    }
    if let Some(yl) = t.ylabel {
        cfg.ylabel = Some(yl);
    }
    if let Some(zl) = t.zlabel {
        cfg.zlabel = Some(zl);
    }
    if let Some(xs) = t.xlabel_size {
        cfg.xlabel_size = Some(xs);
    }
    if let Some(ys) = t.ylabel_size {
        cfg.ylabel_size = Some(ys);
    }
    if let Some(xp) = t.xlabel_pos
        && xp.is_finite()
    {
        cfg.xlabel_pos = Some(xp);
    }
    if let Some(yp) = t.ylabel_pos
        && yp.is_finite()
    {
        cfg.ylabel_pos = Some(yp);
    }
    if let Some(xloc) = t.xlabel_loc {
        cfg.xlabel_loc = Some(xloc);
    }
    if let Some(yloc) = t.ylabel_loc {
        cfg.ylabel_loc = Some(yloc);
    }
    if let Some(xr) = t.xlabel_rotation
        && xr.is_finite()
    {
        cfg.xlabel_rotation = Some(xr);
    }
    if let Some(yr) = t.ylabel_rotation
        && yr.is_finite()
    {
        cfg.ylabel_rotation = Some(yr);
    }
    if let Some(abc_str) = t.abc {
        let is_empty = abc_str.is_empty();
        cfg.abc_override = if is_empty { None } else { Some(abc_str) };
        if is_empty && t.abcloc.is_none() {
            cfg.abc_loc_override = None;
        }
        if let Some(lit) = t.abc_literal {
            cfg.abc_literal = lit;
        } else {
            cfg.abc_literal = false;
        }
    } else if let Some(lit) = t.abc_literal {
        cfg.abc_literal = lit;
    }
    if let Some(loc) = t.abcloc {
        cfg.abc_loc_override = Some(loc);
    }
    if let Some(v) = t.title_pad_pt {
        ensure_non_negative_finite(v, "title_pad_pt")?;
        cfg.title_pad_pt = Some(v);
    }
    if let Some(v) = t.title_above {
        cfg.title_above = v;
    }
    if let Some(v) = t.title_border {
        cfg.title_border = v;
    }
    if let Some(v) = t.title_bbox {
        cfg.title_bbox = v;
    }
    if let Some(v) = t.abc_border {
        cfg.abc_border = v;
    }
    if let Some(v) = t.abc_bbox {
        cfg.abc_bbox = v;
    }
    if let Some(tw) = t.title_weight {
        cfg.title_weight = Some(tw);
    }
    if let Some(v) = t.label_pad_x {
        ensure_non_negative_finite(v, "label_pad_x")?;
        cfg.label_pad_x = Some(v);
    }
    if let Some(v) = t.label_pad_y {
        ensure_non_negative_finite(v, "label_pad_y")?;
        cfg.label_pad_y = Some(v);
    }
    if let Some(v) = t.abc_size {
        ensure_positive_finite(v, "abc_size")?;
        cfg.abc_size = Some(v);
    }
    Ok(())
}

fn apply_limits_and_grid(cfg: &mut AxesConfig, lg: FormatLimitsGrid) -> PyResult<()> {
    if let Some(lim) = lg.xlim {
        cfg.xlim = Some(lim);
    }
    if let Some(lim) = lg.ylim {
        cfg.ylim = Some(lim);
    }
    if let Some(lim) = lg.zlim {
        cfg.zlim = Some(lim);
    }
    if let Some(xs) = lg.xscale {
        cfg.xscale = xs;
    }
    if let Some(ys) = lg.yscale {
        cfg.yscale = ys;
    }
    if let Some(zs) = lg.zscale {
        cfg.zscale = zs;
    }
    if let Some(ix) = lg.invert_x {
        cfg.invert_x = ix;
    }
    if let Some(iy) = lg.invert_y {
        cfg.invert_y = iy;
    }
    if let Some(asp) = lg.aspect {
        cfg.aspect = asp;
    }
    if let Some(gx) = lg.grid_x {
        cfg.grid_x = Some(gx);
    }
    if let Some(gy) = lg.grid_y {
        cfg.grid_y = Some(gy);
    }
    if let Some(mx) = lg.margin_x {
        cfg.margin_x = Some(mx);
    }
    if let Some(my) = lg.margin_y {
        cfg.margin_y = Some(my);
    }
    if let Some(c) = lg.cycle {
        cfg.cycle = Some(c);
    }
    if let Some(cn) = lg.color_norm {
        cfg.color_norm = cn;
    }
    if let Some(ht) = lg.hatch {
        cfg.hatch = ht;
    }
    if let Some(gmx) = lg.grid_minor_x {
        cfg.grid_minor_x = Some(gmx);
    }
    if let Some(gmy) = lg.grid_minor_y {
        cfg.grid_minor_y = Some(gmy);
    }
    if let Some(ib) = lg.inbounds {
        cfg.inbounds = ib;
    }
    if let Some(gls) = lg.grid_linestyle {
        cfg.grid_linestyle = Some(gls);
        if lg.grid_dash_pattern.is_none() {
            cfg.grid_dash_pattern = None;
            cfg.grid_dash_offset = None;
        }
    }
    if let Some(pat) = lg.grid_dash_pattern {
        cfg.grid_dash_pattern = Some(pat);
    }
    if let Some(off) = lg.grid_dash_offset {
        cfg.grid_dash_offset = Some(off);
    }
    if let Some(v) = lg.grid_linewidth {
        ensure_non_negative_finite(v, "grid_linewidth")?;
        cfg.grid_linewidth = Some(v);
    }
    ensure_unit_alpha(lg.grid_alpha, "grid_alpha")?;
    if let Some(v) = lg.grid_alpha {
        cfg.grid_alpha = Some(v);
    }
    if let Some(gls) = lg.grid_linestyle_x {
        cfg.grid_linestyle_x = Some(gls);
        if lg.grid_dash_pattern_x.is_none() {
            cfg.grid_dash_pattern_x = None;
            cfg.grid_dash_offset_x = None;
        }
    }
    if let Some(pat) = lg.grid_dash_pattern_x {
        cfg.grid_dash_pattern_x = Some(pat);
    }
    if let Some(off) = lg.grid_dash_offset_x {
        cfg.grid_dash_offset_x = Some(off);
    }
    if let Some(gls) = lg.grid_linestyle_y {
        cfg.grid_linestyle_y = Some(gls);
        if lg.grid_dash_pattern_y.is_none() {
            cfg.grid_dash_pattern_y = None;
            cfg.grid_dash_offset_y = None;
        }
    }
    if let Some(pat) = lg.grid_dash_pattern_y {
        cfg.grid_dash_pattern_y = Some(pat);
    }
    if let Some(off) = lg.grid_dash_offset_y {
        cfg.grid_dash_offset_y = Some(off);
    }
    if let Some(v) = lg.grid_linewidth_x {
        ensure_non_negative_finite(v, "grid_linewidth_x")?;
        cfg.grid_linewidth_x = Some(v);
    }
    if let Some(v) = lg.grid_linewidth_y {
        ensure_non_negative_finite(v, "grid_linewidth_y")?;
        cfg.grid_linewidth_y = Some(v);
    }
    ensure_unit_alpha(lg.grid_alpha_x, "grid_alpha_x")?;
    if let Some(v) = lg.grid_alpha_x {
        cfg.grid_alpha_x = Some(v);
    }
    ensure_unit_alpha(lg.grid_alpha_y, "grid_alpha_y")?;
    if let Some(v) = lg.grid_alpha_y {
        cfg.grid_alpha_y = Some(v);
    }
    Ok(())
}

fn apply_ticks(cfg: &mut AxesConfig, tk: FormatTicks) -> PyResult<()> {
    if let Some(mx) = tk.minor_ticks_x {
        cfg.minor_ticks_x = Some(mx);
    }
    if let Some(my) = tk.minor_ticks_y {
        cfg.minor_ticks_y = Some(my);
    }
    let has_explicit_xticks = tk.xticks.is_some();
    let has_explicit_yticks = tk.yticks.is_some();
    let has_explicit_xticklabels = tk.xticklabels.is_some();
    let has_explicit_yticklabels = tk.yticklabels.is_some();
    if let Some(xt) = tk.xticks {
        cfg.xticks = Some(xt);
        cfg.xtick_visible = None;
        cfg.xtick_label_visible = None;
    }
    if let Some(yt) = tk.yticks {
        cfg.yticks = Some(yt);
        cfg.ytick_visible = None;
        cfg.ytick_label_visible = None;
    }
    if let Some(xtl) = tk.xticklabels {
        cfg.xticklabels = Some(xtl);
        cfg.xtick_label_visible = None;
    }
    if let Some(ytl) = tk.yticklabels {
        cfg.yticklabels = Some(ytl);
        cfg.ytick_label_visible = None;
    }
    if let Some(rot) = tk.tick_rotation_x {
        cfg.tick_rotation_x = rot;
    }
    if let Some(rot_y) = tk.tick_rotation_y {
        cfg.tick_rotation_y = rot_y;
    }
    if let Some(xtl) = tk.x_tick_loc {
        cfg.x_tick_loc = Some(xtl);
        cfg.xtick_visible = None;
    }
    if let Some(ytl) = tk.y_tick_loc {
        cfg.y_tick_loc = Some(ytl);
        cfg.ytick_visible = None;
    }
    if let Some(tl) = tk.xtick_loc {
        cfg.xtick_loc = Some(tl);
        cfg.xtick_visible = None;
        match tl {
            TickLoc::Top => cfg.x_tick_loc = Some(Side::Top),
            TickLoc::Bottom => cfg.x_tick_loc = Some(Side::Bottom),
            _ => {}
        }
    }
    if let Some(tl) = tk.ytick_loc {
        cfg.ytick_loc = Some(tl);
        cfg.ytick_visible = None;
        match tl {
            TickLoc::Right => cfg.y_tick_loc = Some(Side::Right),
            TickLoc::Left => cfg.y_tick_loc = Some(Side::Left),
            _ => {}
        }
    }
    if let Some(tl) = tk.xtick_label_loc {
        cfg.xtick_label_loc = Some(tl);
        cfg.xtick_label_visible = None;
    }
    if let Some(tl) = tk.ytick_label_loc {
        cfg.ytick_label_loc = Some(tl);
        cfg.ytick_label_visible = None;
    }
    if let Some(w) = tk.tick_label_weight_x {
        cfg.tick_label_weight_x = Some(w);
    }
    if let Some(w) = tk.tick_label_weight_y {
        cfg.tick_label_weight_y = Some(w);
    }
    if let Some(tdx) = tk.tick_dir_x {
        cfg.tick_dir_x = Some(tdx);
    }
    if let Some(tdy) = tk.tick_dir_y {
        cfg.tick_dir_y = Some(tdy);
    }
    if let Some(tlsx) = tk.tick_label_size_x {
        cfg.tick_label_size_x = Some(tlsx);
    }
    if let Some(tlsy) = tk.tick_label_size_y {
        cfg.tick_label_size_y = Some(tlsy);
    }
    if let Some(xl) = tk.x_locator {
        cfg.x_locator = Some(xl);
        cfg.xtick_visible = None;
        cfg.xtick_label_visible = None;
        if !has_explicit_xticks {
            cfg.xticks = None;
            if !has_explicit_xticklabels {
                cfg.xticklabels = None;
            }
        }
    }
    if let Some(yl) = tk.y_locator {
        cfg.y_locator = Some(yl);
        cfg.ytick_visible = None;
        cfg.ytick_label_visible = None;
        if !has_explicit_yticks {
            cfg.yticks = None;
            if !has_explicit_yticklabels {
                cfg.yticklabels = None;
            }
        }
    }
    if let Some(xf) = tk.x_formatter {
        cfg.x_formatter = Some(xf);
        cfg.xtick_label_visible = None;
        if !has_explicit_xticklabels {
            cfg.xticklabels = None;
        }
    }
    if let Some(yf) = tk.y_formatter {
        cfg.y_formatter = Some(yf);
        cfg.ytick_label_visible = None;
        if !has_explicit_yticklabels {
            cfg.yticklabels = None;
        }
    }
    if let Some(v) = tk.xtick_len_pt {
        ensure_non_negative_finite(v, "xtick_len_pt")?;
        cfg.xtick_len_pt = Some(v);
    }
    if let Some(v) = tk.ytick_len_pt {
        ensure_non_negative_finite(v, "ytick_len_pt")?;
        cfg.ytick_len_pt = Some(v);
    }
    if let Some(v) = tk.xtick_minor_len_pt {
        ensure_non_negative_finite(v, "xtick_minor_len_pt")?;
        cfg.xtick_minor_len_pt = Some(v);
    }
    if let Some(v) = tk.ytick_minor_len_pt {
        ensure_non_negative_finite(v, "ytick_minor_len_pt")?;
        cfg.ytick_minor_len_pt = Some(v);
    }
    if let Some(v) = tk.xtick_width_pt {
        ensure_positive_finite(v, "xtick_width_pt")?;
        cfg.xtick_width_pt = Some(v);
    }
    if let Some(v) = tk.ytick_width_pt {
        ensure_positive_finite(v, "ytick_width_pt")?;
        cfg.ytick_width_pt = Some(v);
    }
    Ok(())
}

fn apply_spines_and_colors(
    cfg: &mut AxesConfig,
    parsed_spines: Option<SpineVisibility>,
    sp: FormatSpines<'_, '_>,
    cols: ParsedFormatColors,
) -> PyResult<()> {
    if let Some(vis) = parsed_spines {
        cfg.spines = Some(vis);
    }
    if let Some(xb) = sp.x_spine_bounds.or(sp.x_bounds) {
        cfg.x_bounds = Some(xb);
    }
    if let Some(yb) = sp.y_spine_bounds.or(sp.y_bounds) {
        cfg.y_bounds = Some(yb);
    }
    if let Some(xsl) = sp.x_spine_loc {
        cfg.x_spine_loc = Some(xsl);
    }
    if let Some(ysl) = sp.y_spine_loc {
        cfg.y_spine_loc = Some(ysl);
    }
    if let Some(v) = sp.spine_linewidth {
        ensure_non_negative_finite(v, "spine_linewidth")?;
        cfg.spine_linewidth = Some(v);
    }
    if let Some(v) = sp.spine_lw_bottom {
        ensure_non_negative_finite(v, "spine_lw_bottom")?;
        cfg.spine_lw_bottom = Some(v);
    }
    if let Some(v) = sp.spine_lw_top {
        ensure_non_negative_finite(v, "spine_lw_top")?;
        cfg.spine_lw_top = Some(v);
    }
    if let Some(v) = sp.spine_lw_left {
        ensure_non_negative_finite(v, "spine_lw_left")?;
        cfg.spine_lw_left = Some(v);
    }
    if let Some(v) = sp.spine_lw_right {
        ensure_non_negative_finite(v, "spine_lw_right")?;
        cfg.spine_lw_right = Some(v);
    }
    if let Some(fc) = cols.facecolor {
        cfg.facecolor = Some(fc);
    }
    if let Some(xc) = cols.xlabel_color {
        cfg.xlabel_color = Some(xc);
    }
    if let Some(yc) = cols.ylabel_color {
        cfg.ylabel_color = Some(yc);
    }
    if let Some(xc) = cols.x_color {
        cfg.x_color = Some(xc);
    }
    if let Some(yc) = cols.y_color {
        cfg.y_color = Some(yc);
    }
    if let Some(tc) = cols.title_color {
        cfg.title_color = Some(tc);
    }
    if let Some(ac) = cols.abc_color {
        cfg.abc_color = Some(ac);
    }
    if let Some(c) = cols.grid_color_x {
        cfg.grid_color_x = Some(c);
    }
    if let Some(c) = cols.grid_color_y {
        cfg.grid_color_y = Some(c);
    }
    if let Some(c) = cols.spine_color_bottom {
        cfg.spine_color_bottom = Some(c);
    }
    if let Some(c) = cols.spine_color_top {
        cfg.spine_color_top = Some(c);
    }
    if let Some(c) = cols.spine_color_left {
        cfg.spine_color_left = Some(c);
    }
    if let Some(c) = cols.spine_color_right {
        cfg.spine_color_right = Some(c);
    }
    if let Some(c) = cols.tick_color_x {
        cfg.tick_color_x = Some(c);
    }
    if let Some(c) = cols.tick_color_y {
        cfg.tick_color_y = Some(c);
    }
    if let Some(c) = cols.tick_minor_color_x {
        cfg.tick_minor_color_x = Some(c);
    }
    if let Some(c) = cols.tick_minor_color_y {
        cfg.tick_minor_color_y = Some(c);
    }
    if let Some(c) = cols.tick_label_color_x {
        cfg.tick_label_color_x = Some(c);
    }
    if let Some(c) = cols.tick_label_color_y {
        cfg.tick_label_color_y = Some(c);
    }
    Ok(())
}

pub(super) fn apply_format_axes(
    handle: &mut FigureHandle,
    axes_id: usize,
    titles: FormatTitlesLabels,
    limits_grid: FormatLimitsGrid,
    ticks: FormatTicks,
    spines_cfg: FormatSpines<'_, '_>,
    colors_raw: FormatColorsRaw<'_>,
) -> PyResult<()> {
    if let Some(v) = titles.xlabel_size {
        ensure_positive_finite(v, "xlabel_size")?;
    }
    if let Some(v) = titles.ylabel_size {
        ensure_positive_finite(v, "ylabel_size")?;
    }
    if let Some(v) = ticks.tick_label_size_x {
        ensure_positive_finite(v, "tick_label_size_x")?;
    }
    if let Some(v) = ticks.tick_label_size_y {
        ensure_positive_finite(v, "tick_label_size_y")?;
    }
    ensure_finite_pair(spines_cfg.x_bounds, "x_bounds")?;
    ensure_finite_pair(spines_cfg.y_bounds, "y_bounds")?;
    ensure_finite_pair(spines_cfg.x_spine_bounds, "x_spine_bounds")?;
    ensure_finite_pair(spines_cfg.y_spine_bounds, "y_spine_bounds")?;

    let default_spines = if spines_cfg.spines.is_some() {
        Some(handle.spec.effective_theme().axes_spines)
    } else {
        None
    };
    let theme_cycle = if colors_raw.any_some() {
        Some(handle.spec.theme.cycle.clone())
    } else {
        None
    };

    let ax = handle.axes_mut(axes_id)?;
    let cols = if let Some(ref tc) = theme_cycle {
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(tc);
        parse_colors(&colors_raw, active_cycle)?
    } else {
        ParsedFormatColors::default()
    };
    let parsed_spines = match spines_cfg.spines {
        Some(sp) => {
            let fallback =
                default_spines.unwrap_or_else(|| plotato_style::Theme::ultraplot().axes_spines);
            Some(parse_spines(sp, ax.config.spines.unwrap_or(fallback))?)
        }
        None => None,
    };

    ensure_finite_pair(limits_grid.xlim, "xlim")?;
    ensure_finite_pair(limits_grid.ylim, "ylim")?;
    ensure_finite_pair(limits_grid.zlim, "zlim")?;

    apply_titles_and_labels(&mut ax.config, titles)?;
    apply_limits_and_grid(&mut ax.config, limits_grid)?;
    apply_ticks(&mut ax.config, ticks)?;
    apply_spines_and_colors(&mut ax.config, parsed_spines, spines_cfg, cols)?;
    Ok(())
}
