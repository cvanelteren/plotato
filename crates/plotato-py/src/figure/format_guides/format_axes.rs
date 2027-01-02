//! `FigureHandle::format_axes` PyO3 entrypoint.

use super::format_axes_apply::{apply_format_axes, parse_tick_loc};
use super::format_axes_types::{
    FormatColorsRaw, FormatLimitsGrid, FormatSpines, FormatTicks, FormatTitlesLabels,
};
use crate::figure::FigureHandle;
use crate::figure::helpers::ensure_positive_finite;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        title = None,
        title_align = None,
        xlabel = None,
        ylabel = None,
        zlabel = None,
        xlim = None,
        ylim = None,
        zlim = None,
        xscale = None,
        yscale = None,
        zscale = None,
        invert_x = None,
        invert_y = None,
        aspect = None,
        grid_x = None,
        grid_y = None,
        minor_ticks_x = None,
        minor_ticks_y = None,
        spines = None,
        xticks = None,
        yticks = None,
        xticklabels = None,
        yticklabels = None,
        tick_rotation_x = None,
        facecolor = None,
        margin_x = None,
        margin_y = None,
        cycle = None,
        color_norm = None,
        hatch = None,
        grid_minor_x = None,
        grid_minor_y = None,
        tick_rotation_y = None,
        x_tick_loc = None,
        y_tick_loc = None,
        tick_dir_x = None,
        tick_dir_y = None,
        x_bounds = None,
        y_bounds = None,
        x_spine_loc = None,
        y_spine_loc = None,
        xlabel_size = None,
        ylabel_size = None,
        xlabel_color = None,
        ylabel_color = None,
        xlabel_pos = None,
        ylabel_pos = None,
        tick_label_size_x = None,
        tick_label_size_y = None,
        abc = None,
        abcloc = None,
        x_locator = None,
        y_locator = None,
        x_formatter = None,
        y_formatter = None,
        x_color = None,
        y_color = None,
        xtick_len_pt = None,
        ytick_len_pt = None,
        xtick_width_pt = None,
        ytick_width_pt = None,
        title_pad_pt = None,
        title_above = None,
        title_border = None,
        title_bbox = None,
        abc_border = None,
        abc_bbox = None,
        x_spine_bounds = None,
        y_spine_bounds = None,
        inbounds = None,
        xtick_minor_len_pt = None,
        ytick_minor_len_pt = None,
        xtick_loc = None,
        ytick_loc = None,
        xtick_label_loc = None,
        ytick_label_loc = None,
        tick_label_weight_x = None,
        tick_label_weight_y = None,
        grid_linestyle = None,
        grid_linewidth = None,
        grid_alpha = None,
        title_weight = None,
        title_color = None,
        label_pad_x = None,
        label_pad_y = None,
        abc_size = None,
        abc_color = None,
        spine_linewidth = None,
        spine_lw_bottom = None,
        spine_lw_top = None,
        spine_lw_left = None,
        spine_lw_right = None,
        grid_linestyle_x = None,
        grid_linestyle_y = None,
        grid_linewidth_x = None,
        grid_linewidth_y = None,
        grid_alpha_x = None,
        grid_alpha_y = None,
        grid_color_x = None,
        grid_color_y = None,
        xlabel_rotation = None,
        ylabel_rotation = None,
        spine_color_bottom = None,
        spine_color_top = None,
        spine_color_left = None,
        spine_color_right = None,
        tick_color_x = None,
        tick_color_y = None,
        tick_minor_color_x = None,
        tick_minor_color_y = None,
        tick_label_color_x = None,
        tick_label_color_y = None,
        grid_dash_pattern = None,
        grid_dash_offset = None,
        grid_dash_pattern_x = None,
        grid_dash_offset_x = None,
        grid_dash_pattern_y = None,
        grid_dash_offset_y = None,
        xlabel_loc = None,
        ylabel_loc = None,
        abc_literal = None
    ))]
    pub fn format_axes(
        &mut self,
        axes_id: usize,
        title: Option<String>,
        title_align: Option<&str>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zlabel: Option<String>,
        xlim: Option<(f64, f64)>,
        ylim: Option<(f64, f64)>,
        zlim: Option<(f64, f64)>,
        xscale: Option<&Bound<'_, PyAny>>,
        yscale: Option<&Bound<'_, PyAny>>,
        zscale: Option<&Bound<'_, PyAny>>,
        invert_x: Option<bool>,
        invert_y: Option<bool>,
        aspect: Option<&Bound<'_, PyAny>>,
        grid_x: Option<bool>,
        grid_y: Option<bool>,
        minor_ticks_x: Option<bool>,
        minor_ticks_y: Option<bool>,
        spines: Option<&Bound<'_, PyAny>>,
        xticks: Option<&Bound<'_, PyAny>>,
        yticks: Option<&Bound<'_, PyAny>>,
        xticklabels: Option<Vec<String>>,
        yticklabels: Option<Vec<String>>,
        tick_rotation_x: Option<f64>,
        facecolor: Option<&str>,
        margin_x: Option<f64>,
        margin_y: Option<f64>,
        cycle: Option<&Bound<'_, PyAny>>,
        color_norm: Option<&Bound<'_, PyAny>>,
        hatch: Option<&str>,
        grid_minor_x: Option<bool>,
        grid_minor_y: Option<bool>,
        tick_rotation_y: Option<f64>,
        x_tick_loc: Option<&str>,
        y_tick_loc: Option<&str>,
        tick_dir_x: Option<&str>,
        tick_dir_y: Option<&str>,
        x_bounds: Option<(f64, f64)>,
        y_bounds: Option<(f64, f64)>,
        x_spine_loc: Option<String>,
        y_spine_loc: Option<String>,
        xlabel_size: Option<f64>,
        ylabel_size: Option<f64>,
        xlabel_color: Option<&str>,
        ylabel_color: Option<&str>,
        xlabel_pos: Option<f64>,
        ylabel_pos: Option<f64>,
        tick_label_size_x: Option<f64>,
        tick_label_size_y: Option<f64>,
        abc: Option<String>,
        abcloc: Option<&str>,
        x_locator: Option<&Bound<'_, PyAny>>,
        y_locator: Option<&Bound<'_, PyAny>>,
        x_formatter: Option<&Bound<'_, PyAny>>,
        y_formatter: Option<&Bound<'_, PyAny>>,
        x_color: Option<&str>,
        y_color: Option<&str>,
        xtick_len_pt: Option<f64>,
        ytick_len_pt: Option<f64>,
        xtick_width_pt: Option<f64>,
        ytick_width_pt: Option<f64>,
        title_pad_pt: Option<f64>,
        title_above: Option<bool>,
        title_border: Option<bool>,
        title_bbox: Option<bool>,
        abc_border: Option<bool>,
        abc_bbox: Option<bool>,
        x_spine_bounds: Option<(f64, f64)>,
        y_spine_bounds: Option<(f64, f64)>,
        inbounds: Option<bool>,
        xtick_minor_len_pt: Option<f64>,
        ytick_minor_len_pt: Option<f64>,
        xtick_loc: Option<&str>,
        ytick_loc: Option<&str>,
        xtick_label_loc: Option<&str>,
        ytick_label_loc: Option<&str>,
        tick_label_weight_x: Option<&str>,
        tick_label_weight_y: Option<&str>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        grid_alpha: Option<f64>,
        title_weight: Option<&str>,
        title_color: Option<&str>,
        label_pad_x: Option<f64>,
        label_pad_y: Option<f64>,
        abc_size: Option<f64>,
        abc_color: Option<&str>,
        spine_linewidth: Option<f64>,
        spine_lw_bottom: Option<f64>,
        spine_lw_top: Option<f64>,
        spine_lw_left: Option<f64>,
        spine_lw_right: Option<f64>,
        grid_linestyle_x: Option<&str>,
        grid_linestyle_y: Option<&str>,
        grid_linewidth_x: Option<f64>,
        grid_linewidth_y: Option<f64>,
        grid_alpha_x: Option<f64>,
        grid_alpha_y: Option<f64>,
        grid_color_x: Option<&str>,
        grid_color_y: Option<&str>,
        xlabel_rotation: Option<f64>,
        ylabel_rotation: Option<f64>,
        spine_color_bottom: Option<&str>,
        spine_color_top: Option<&str>,
        spine_color_left: Option<&str>,
        spine_color_right: Option<&str>,
        tick_color_x: Option<&str>,
        tick_color_y: Option<&str>,
        tick_minor_color_x: Option<&str>,
        tick_minor_color_y: Option<&str>,
        tick_label_color_x: Option<&str>,
        tick_label_color_y: Option<&str>,
        grid_dash_pattern: Option<Vec<f64>>,
        grid_dash_offset: Option<f64>,
        grid_dash_pattern_x: Option<Vec<f64>>,
        grid_dash_offset_x: Option<f64>,
        grid_dash_pattern_y: Option<Vec<f64>>,
        grid_dash_offset_y: Option<f64>,
        xlabel_loc: Option<&str>,
        ylabel_loc: Option<&str>,
        abc_literal: Option<bool>,
    ) -> PyResult<()> {
        let titles = FormatTitlesLabels {
            title,
            title_align: title_align.map(parse_text_align).transpose()?,
            title_weight: title_weight.map(parse_font_weight).transpose()?,
            title_pad_pt,
            title_above,
            title_border,
            title_bbox,
            xlabel,
            ylabel,
            zlabel,
            xlabel_size,
            ylabel_size,
            xlabel_pos,
            ylabel_pos,
            xlabel_loc: xlabel_loc.map(parse_side).transpose()?,
            ylabel_loc: ylabel_loc.map(parse_side).transpose()?,
            xlabel_rotation,
            ylabel_rotation,
            label_pad_x,
            label_pad_y,
            abc,
            abc_literal,
            abcloc: abcloc.map(parse_abc_location).transpose()?,
            abc_size,
            abc_border,
            abc_bbox,
        };

        let limits_grid = FormatLimitsGrid {
            xlim,
            ylim,
            zlim,
            xscale: xscale.map(parse_scale_kind).transpose()?,
            yscale: yscale.map(parse_scale_kind).transpose()?,
            zscale: zscale.map(parse_scale_kind).transpose()?,
            invert_x,
            invert_y,
            aspect: aspect.map(parse_aspect).transpose()?,
            margin_x,
            margin_y,
            inbounds,
            cycle: cycle.map(parse_cycle).transpose()?,
            color_norm: color_norm.map(parse_color_norm).transpose()?,
            hatch: hatch.map(parse_hatch).transpose()?,
            grid_x,
            grid_y,
            grid_minor_x,
            grid_minor_y,
            grid_linestyle: grid_linestyle.map(parse_linestyle).transpose()?,
            grid_linestyle_x: grid_linestyle_x.map(parse_linestyle).transpose()?,
            grid_linestyle_y: grid_linestyle_y.map(parse_linestyle).transpose()?,
            grid_dash_pattern,
            grid_dash_offset,
            grid_dash_pattern_x,
            grid_dash_offset_x,
            grid_dash_pattern_y,
            grid_dash_offset_y,
            grid_linewidth,
            grid_linewidth_x,
            grid_linewidth_y,
            grid_alpha,
            grid_alpha_x,
            grid_alpha_y,
        };

        let ticks = FormatTicks {
            xticks: xticks.map(extract_1d_f64).transpose()?,
            yticks: yticks.map(extract_1d_f64).transpose()?,
            xticklabels,
            yticklabels,
            minor_ticks_x,
            minor_ticks_y,
            tick_rotation_x,
            tick_rotation_y,
            x_tick_loc: x_tick_loc.map(parse_side).transpose()?,
            y_tick_loc: y_tick_loc.map(parse_side).transpose()?,
            xtick_loc: xtick_loc
                .map(|s| parse_tick_loc(s, "xtick_loc"))
                .transpose()?,
            ytick_loc: ytick_loc
                .map(|s| parse_tick_loc(s, "ytick_loc"))
                .transpose()?,
            xtick_label_loc: xtick_label_loc
                .map(|s| parse_tick_loc(s, "xtick_label_loc"))
                .transpose()?,
            ytick_label_loc: ytick_label_loc
                .map(|s| parse_tick_loc(s, "ytick_label_loc"))
                .transpose()?,
            tick_label_weight_x: tick_label_weight_x.map(parse_font_weight).transpose()?,
            tick_label_weight_y: tick_label_weight_y.map(parse_font_weight).transpose()?,
            tick_dir_x: tick_dir_x.map(parse_tick_direction).transpose()?,
            tick_dir_y: tick_dir_y.map(parse_tick_direction).transpose()?,
            tick_label_size_x,
            tick_label_size_y,
            x_locator: x_locator.map(parse_locator_spec).transpose()?,
            y_locator: y_locator.map(parse_locator_spec).transpose()?,
            x_formatter: x_formatter.map(parse_formatter_spec).transpose()?,
            y_formatter: y_formatter.map(parse_formatter_spec).transpose()?,
            xtick_len_pt,
            ytick_len_pt,
            xtick_minor_len_pt,
            ytick_minor_len_pt,
            xtick_width_pt,
            ytick_width_pt,
        };

        let spines_cfg = FormatSpines {
            spines,
            x_bounds,
            y_bounds,
            x_spine_bounds,
            y_spine_bounds,
            x_spine_loc,
            y_spine_loc,
            spine_linewidth,
            spine_lw_bottom,
            spine_lw_top,
            spine_lw_left,
            spine_lw_right,
        };

        let colors = FormatColorsRaw {
            facecolor,
            xlabel_color,
            ylabel_color,
            x_color,
            y_color,
            title_color,
            abc_color,
            grid_color_x,
            grid_color_y,
            spine_color_bottom,
            spine_color_top,
            spine_color_left,
            spine_color_right,
            tick_color_x,
            tick_color_y,
            tick_minor_color_x,
            tick_minor_color_y,
            tick_label_color_x,
            tick_label_color_y,
        };

        apply_format_axes(
            self,
            axes_id,
            titles,
            limits_grid,
            ticks,
            spines_cfg,
            colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        title = None,
        title_align = None,
        xlabel = None,
        ylabel = None,
        zlabel = None,
        xlim = None,
        ylim = None,
        invert_x = None,
        invert_y = None,
        grid_x = None,
        grid_y = None,
        minor_ticks_x = None,
        minor_ticks_y = None,
        grid_minor_x = None,
        grid_minor_y = None,
        facecolor = None,
        margin_x = None,
        margin_y = None,
        tick_rotation_x = None,
        tick_rotation_y = None,
        xlabel_size = None,
        ylabel_size = None,
        tick_label_size_x = None,
        tick_label_size_y = None,
        abc = None,
        abcloc = None
    ))]
    pub fn format_axes_basic(
        &mut self,
        axes_id: usize,
        title: Option<String>,
        title_align: Option<&str>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zlabel: Option<String>,
        xlim: Option<(f64, f64)>,
        ylim: Option<(f64, f64)>,
        invert_x: Option<bool>,
        invert_y: Option<bool>,
        grid_x: Option<bool>,
        grid_y: Option<bool>,
        minor_ticks_x: Option<bool>,
        minor_ticks_y: Option<bool>,
        grid_minor_x: Option<bool>,
        grid_minor_y: Option<bool>,
        facecolor: Option<&str>,
        margin_x: Option<f64>,
        margin_y: Option<f64>,
        tick_rotation_x: Option<f64>,
        tick_rotation_y: Option<f64>,
        xlabel_size: Option<f64>,
        ylabel_size: Option<f64>,
        tick_label_size_x: Option<f64>,
        tick_label_size_y: Option<f64>,
        abc: Option<String>,
        abcloc: Option<&str>,
    ) -> PyResult<()> {
        if let Some((a, b)) = xlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("xlim values must be finite"));
        }
        if let Some((a, b)) = ylim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("ylim values must be finite"));
        }
        if let Some(v) = xlabel_size {
            ensure_positive_finite(v, "xlabel_size")?;
        }
        if let Some(v) = ylabel_size {
            ensure_positive_finite(v, "ylabel_size")?;
        }
        if let Some(v) = tick_label_size_x {
            ensure_positive_finite(v, "tick_label_size_x")?;
        }
        if let Some(v) = tick_label_size_y {
            ensure_positive_finite(v, "tick_label_size_y")?;
        }
        let parsed_title_align = title_align.map(parse_text_align).transpose()?;
        let parsed_abcloc = abcloc.map(parse_abc_location).transpose()?;
        let theme_cycle = if facecolor.is_some() {
            Some(self.spec.theme.cycle.clone())
        } else {
            None
        };
        let ax = self.axes_mut(axes_id)?;
        let parsed_fc = if let Some(fc_str) = facecolor {
            let active_cycle = ax.config.cycle.as_ref().or(theme_cycle.as_ref());
            Some(parse_color_spec(fc_str, active_cycle)?)
        } else {
            None
        };
        let cfg = &mut ax.config;
        if let Some(v) = title {
            cfg.title = Some(v);
        }
        if let Some(ta) = parsed_title_align {
            cfg.title_align = ta;
        }
        if let Some(xl) = xlabel {
            cfg.xlabel = Some(xl);
        }
        if let Some(yl) = ylabel {
            cfg.ylabel = Some(yl);
        }
        if let Some(zl) = zlabel {
            cfg.zlabel = Some(zl);
        }
        if let Some(lim) = xlim {
            cfg.xlim = Some(lim);
        }
        if let Some(lim) = ylim {
            cfg.ylim = Some(lim);
        }
        if let Some(ix) = invert_x {
            cfg.invert_x = ix;
        }
        if let Some(iy) = invert_y {
            cfg.invert_y = iy;
        }
        if let Some(gx) = grid_x {
            cfg.grid_x = Some(gx);
        }
        if let Some(gy) = grid_y {
            cfg.grid_y = Some(gy);
        }
        if let Some(mx) = minor_ticks_x {
            cfg.minor_ticks_x = Some(mx);
        }
        if let Some(my) = minor_ticks_y {
            cfg.minor_ticks_y = Some(my);
        }
        if let Some(gmx) = grid_minor_x {
            cfg.grid_minor_x = Some(gmx);
        }
        if let Some(gmy) = grid_minor_y {
            cfg.grid_minor_y = Some(gmy);
        }
        if let Some(fc) = parsed_fc {
            cfg.facecolor = Some(fc);
        }
        if let Some(mx) = margin_x {
            cfg.margin_x = Some(mx);
        }
        if let Some(my) = margin_y {
            cfg.margin_y = Some(my);
        }
        if let Some(rx) = tick_rotation_x {
            cfg.tick_rotation_x = rx;
        }
        if let Some(ry) = tick_rotation_y {
            cfg.tick_rotation_y = ry;
        }
        if let Some(xs) = xlabel_size {
            cfg.xlabel_size = Some(xs);
        }
        if let Some(ys) = ylabel_size {
            cfg.ylabel_size = Some(ys);
        }
        if let Some(tlsx) = tick_label_size_x {
            cfg.tick_label_size_x = Some(tlsx);
        }
        if let Some(tlsy) = tick_label_size_y {
            cfg.tick_label_size_y = Some(tlsy);
        }
        if let Some(abc_str) = abc {
            cfg.abc_override = if abc_str.is_empty() {
                None
            } else {
                Some(abc_str)
            };
        }
        if let Some(loc) = parsed_abcloc {
            cfg.abc_loc_override = Some(loc);
        }
        Ok(())
    }

    /// Explicitly clear manual major tick positions, labels, and locators back to automatic.
    #[pyo3(signature = (axes_id, reset_x = false, reset_y = false))]
    pub fn reset_axes_ticks(
        &mut self,
        axes_id: usize,
        reset_x: bool,
        reset_y: bool,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if reset_x {
            ax.config.xticks = None;
            ax.config.xticklabels = None;
            ax.config.x_locator = None;
        }
        if reset_y {
            ax.config.yticks = None;
            ax.config.yticklabels = None;
            ax.config.y_locator = None;
        }
        Ok(())
    }
}
