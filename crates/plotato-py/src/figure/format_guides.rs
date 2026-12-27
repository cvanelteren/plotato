//! Axes formatting, titles, annotations, legends, colorbars, and patches.

use super::FigureHandle;
use super::helpers::prelude::*;
use super::helpers::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        ltitle = None,
        rtitle = None,
        ultitle = None,
        uctitle = None,
        urtitle = None,
        lltitle = None,
        lctitle = None,
        lrtitle = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_extra_titles(
        &mut self,
        axes_id: usize,
        ltitle: Option<String>,
        rtitle: Option<String>,
        ultitle: Option<String>,
        uctitle: Option<String>,
        urtitle: Option<String>,
        lltitle: Option<String>,
        lctitle: Option<String>,
        lrtitle: Option<String>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if let Some(v) = ltitle {
            ax.config.ltitle = Some(v);
        }
        if let Some(v) = rtitle {
            ax.config.rtitle = Some(v);
        }
        if let Some(v) = ultitle {
            ax.config.ultitle = Some(v);
        }
        if let Some(v) = uctitle {
            ax.config.uctitle = Some(v);
        }
        if let Some(v) = urtitle {
            ax.config.urtitle = Some(v);
        }
        if let Some(v) = lltitle {
            ax.config.lltitle = Some(v);
        }
        if let Some(v) = lctitle {
            ax.config.lctitle = Some(v);
        }
        if let Some(v) = lrtitle {
            ax.config.lrtitle = Some(v);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        clear_facecolor = false,
        clear_xticks = false,
        clear_yticks = false,
        clear_grid = false,
        clear_minor_ticks = false
    ))]
    pub fn clear_axes_overrides(
        &mut self,
        axes_id: usize,
        clear_facecolor: bool,
        clear_xticks: bool,
        clear_yticks: bool,
        clear_grid: bool,
        clear_minor_ticks: bool,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if clear_facecolor {
            ax.config.facecolor = None;
        }
        if clear_xticks {
            ax.config.xticks = None;
            ax.config.xticklabels = None;
        }
        if clear_yticks {
            ax.config.yticks = None;
            ax.config.yticklabels = None;
        }
        if clear_grid {
            ax.config.grid_x = None;
            ax.config.grid_y = None;
            ax.config.grid_minor_x = None;
            ax.config.grid_minor_y = None;
        }
        if clear_minor_ticks {
            ax.config.minor_ticks_x = None;
            ax.config.minor_ticks_y = None;
        }
        Ok(())
    }

    #[pyo3(signature = (axes_id, axis_on = None, frame_on = None, internal_backing_canvas = None))]
    pub fn set_axes_visibility(
        &mut self,
        axes_id: usize,
        axis_on: Option<bool>,
        frame_on: Option<bool>,
        internal_backing_canvas: Option<bool>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if let Some(v) = axis_on {
            ax.config.axis_on = v;
        }
        if let Some(v) = frame_on {
            ax.config.frame_on = v;
        }
        if let Some(v) = internal_backing_canvas {
            ax.config.internal_backing_canvas = v;
        }
        Ok(())
    }

    pub fn set_axes_axisbelow(&mut self, axes_id: usize, mode: &str) -> PyResult<()> {
        let parsed = match mode.trim().to_ascii_lowercase().as_str() {
            "below" | "true" => plotato_core::AxisBelow::Below,
            "line" => plotato_core::AxisBelow::Line,
            "above" | "false" => plotato_core::AxisBelow::Above,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "axisbelow must be 'below', 'line', or 'above', got {mode:?}"
                )));
            }
        };
        let ax = self.axes_mut(axes_id)?;
        ax.config.axisbelow = parsed;
        Ok(())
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
        tick_label_color_y = None
    ))]
    #[allow(clippy::too_many_arguments)]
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
    ) -> PyResult<()> {
        let default_spines = self.spec.effective_theme().axes_spines;
        let theme_cycle = self.spec.theme.cycle.clone();

        let parsed_title_align = title_align.map(parse_text_align).transpose()?;
        let parsed_xscale = xscale.map(parse_scale_kind).transpose()?;
        let parsed_yscale = yscale.map(parse_scale_kind).transpose()?;
        let parsed_zscale = zscale.map(parse_scale_kind).transpose()?;
        let parsed_aspect = aspect.map(parse_aspect).transpose()?;
        let parsed_xticks = xticks.map(extract_1d_f64).transpose()?;
        let parsed_yticks = yticks.map(extract_1d_f64).transpose()?;
        let parsed_cycle = cycle.map(parse_cycle).transpose()?;
        let parsed_norm = color_norm.map(parse_color_norm).transpose()?;
        let parsed_hatch = hatch.map(parse_hatch).transpose()?;
        let parsed_x_tick_loc = x_tick_loc.map(parse_side).transpose()?;
        let parsed_y_tick_loc = y_tick_loc.map(parse_side).transpose()?;
        let parse_tick_loc = |raw: &str, name: &str| -> PyResult<TickLoc> {
            TickLoc::from_str_spec(raw).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown {name}={raw:?}; expected 'bottom', 'top', 'left', 'right', 'both', or 'neither'"
                ))
            })
        };
        let parsed_xtick_loc = xtick_loc
            .map(|s| parse_tick_loc(s, "xtick_loc"))
            .transpose()?;
        let parsed_ytick_loc = ytick_loc
            .map(|s| parse_tick_loc(s, "ytick_loc"))
            .transpose()?;
        let parsed_xtick_label_loc = xtick_label_loc
            .map(|s| parse_tick_loc(s, "xtick_label_loc"))
            .transpose()?;
        let parsed_ytick_label_loc = ytick_label_loc
            .map(|s| parse_tick_loc(s, "ytick_label_loc"))
            .transpose()?;
        let parsed_tick_label_weight_x = tick_label_weight_x.map(parse_font_weight).transpose()?;
        let parsed_tick_label_weight_y = tick_label_weight_y.map(parse_font_weight).transpose()?;
        let parsed_grid_linestyle = grid_linestyle.map(parse_linestyle).transpose()?;
        let parsed_grid_linestyle_x = grid_linestyle_x.map(parse_linestyle).transpose()?;
        let parsed_grid_linestyle_y = grid_linestyle_y.map(parse_linestyle).transpose()?;
        let parsed_title_weight = title_weight.map(parse_font_weight).transpose()?;
        let parsed_tick_dir_x = tick_dir_x.map(parse_tick_direction).transpose()?;
        let parsed_tick_dir_y = tick_dir_y.map(parse_tick_direction).transpose()?;
        let parsed_abcloc = abcloc.map(parse_abc_location).transpose()?;
        let parsed_x_locator = x_locator.map(parse_locator_spec).transpose()?;
        let parsed_y_locator = y_locator.map(parse_locator_spec).transpose()?;
        let parsed_x_formatter = x_formatter.map(parse_formatter_spec).transpose()?;
        let parsed_y_formatter = y_formatter.map(parse_formatter_spec).transpose()?;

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
        if let Some((a, b)) = x_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("x_bounds values must be finite"));
        }
        if let Some((a, b)) = y_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("y_bounds values must be finite"));
        }
        if let Some((a, b)) = x_spine_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err(
                "x_spine_bounds values must be finite",
            ));
        }
        if let Some((a, b)) = y_spine_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err(
                "y_spine_bounds values must be finite",
            ));
        }

        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let parsed_facecolor = facecolor
            .map(|fc| parse_color_spec(fc, Some(active_cycle)))
            .transpose()?;
        let parsed_xlabel_color = xlabel_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_ylabel_color = ylabel_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_x_color = x_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_y_color = y_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_title_color = title_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_abc_color = abc_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_grid_color_x = grid_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_grid_color_y = grid_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_bottom = spine_color_bottom
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_top = spine_color_top
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_left = spine_color_left
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_right = spine_color_right
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_color_x = tick_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_color_y = tick_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_minor_color_x = tick_minor_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_minor_color_y = tick_minor_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_label_color_x = tick_label_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_label_color_y = tick_label_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spines = match spines {
            Some(sp) => Some(parse_spines(
                sp,
                ax.config.spines.unwrap_or(default_spines),
            )?),
            None => None,
        };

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
        if let Some((a, b)) = zlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("zlim values must be finite"));
        }

        if let Some(t) = title {
            ax.config.title = Some(t);
        }
        if let Some(ta) = parsed_title_align {
            ax.config.title_align = ta;
        }
        if let Some(xl) = xlabel {
            ax.config.xlabel = Some(xl);
        }
        if let Some(yl) = ylabel {
            ax.config.ylabel = Some(yl);
        }
        if let Some(zl) = zlabel {
            ax.config.zlabel = Some(zl);
        }
        if let Some(lim) = xlim {
            ax.config.xlim = Some(lim);
        }
        if let Some(lim) = ylim {
            ax.config.ylim = Some(lim);
        }
        if let Some(lim) = zlim {
            ax.config.zlim = Some(lim);
        }
        if let Some(xs) = parsed_xscale {
            ax.config.xscale = xs;
        }
        if let Some(ys) = parsed_yscale {
            ax.config.yscale = ys;
        }
        if let Some(zs) = parsed_zscale {
            ax.config.zscale = zs;
        }
        if let Some(ix) = invert_x {
            ax.config.invert_x = ix;
        }
        if let Some(iy) = invert_y {
            ax.config.invert_y = iy;
        }
        if let Some(asp) = parsed_aspect {
            ax.config.aspect = asp;
        }
        if let Some(gx) = grid_x {
            ax.config.grid_x = Some(gx);
        }
        if let Some(gy) = grid_y {
            ax.config.grid_y = Some(gy);
        }
        if let Some(mx) = minor_ticks_x {
            ax.config.minor_ticks_x = Some(mx);
        }
        if let Some(my) = minor_ticks_y {
            ax.config.minor_ticks_y = Some(my);
        }
        if let Some(sp) = parsed_spines {
            ax.config.spines = Some(sp);
        }
        let has_explicit_xticks = parsed_xticks.is_some();
        let has_explicit_yticks = parsed_yticks.is_some();
        let has_explicit_xticklabels = xticklabels.is_some();
        let has_explicit_yticklabels = yticklabels.is_some();
        if let Some(xt) = parsed_xticks {
            ax.config.xticks = Some(xt);
        }
        if let Some(yt) = parsed_yticks {
            ax.config.yticks = Some(yt);
        }
        if let Some(xtl) = xticklabels {
            ax.config.xticklabels = Some(xtl);
        }
        if let Some(ytl) = yticklabels {
            ax.config.yticklabels = Some(ytl);
        }
        if let Some(rot) = tick_rotation_x {
            ax.config.tick_rotation_x = rot;
        }
        if let Some(fc) = parsed_facecolor {
            ax.config.facecolor = Some(fc);
        }
        if let Some(mx) = margin_x {
            ax.config.margin_x = Some(mx);
        }
        if let Some(my) = margin_y {
            ax.config.margin_y = Some(my);
        }
        if let Some(c) = parsed_cycle {
            ax.config.cycle = Some(c);
        }
        if let Some(cn) = parsed_norm {
            ax.config.color_norm = cn;
        }
        if let Some(ht) = parsed_hatch {
            ax.config.hatch = ht;
        }
        if let Some(gmx) = grid_minor_x {
            ax.config.grid_minor_x = Some(gmx);
        }
        if let Some(gmy) = grid_minor_y {
            ax.config.grid_minor_y = Some(gmy);
        }
        if let Some(rot_y) = tick_rotation_y {
            ax.config.tick_rotation_y = rot_y;
        }
        if let Some(xtl) = parsed_x_tick_loc {
            ax.config.x_tick_loc = Some(xtl);
        }
        if let Some(ytl) = parsed_y_tick_loc {
            ax.config.y_tick_loc = Some(ytl);
        }
        if let Some(tl) = parsed_xtick_loc {
            ax.config.xtick_loc = Some(tl);
            match tl {
                TickLoc::Top => ax.config.x_tick_loc = Some(Side::Top),
                TickLoc::Bottom => ax.config.x_tick_loc = Some(Side::Bottom),
                _ => {}
            }
        }
        if let Some(tl) = parsed_ytick_loc {
            ax.config.ytick_loc = Some(tl);
            match tl {
                TickLoc::Right => ax.config.y_tick_loc = Some(Side::Right),
                TickLoc::Left => ax.config.y_tick_loc = Some(Side::Left),
                _ => {}
            }
        }
        if let Some(tl) = parsed_xtick_label_loc {
            ax.config.xtick_label_loc = Some(tl);
        }
        if let Some(tl) = parsed_ytick_label_loc {
            ax.config.ytick_label_loc = Some(tl);
        }
        if let Some(w) = parsed_tick_label_weight_x {
            ax.config.tick_label_weight_x = Some(w);
        }
        if let Some(w) = parsed_tick_label_weight_y {
            ax.config.tick_label_weight_y = Some(w);
        }
        if let Some(tdx) = parsed_tick_dir_x {
            ax.config.tick_dir_x = Some(tdx);
        }
        if let Some(tdy) = parsed_tick_dir_y {
            ax.config.tick_dir_y = Some(tdy);
        }
        if let Some(xb) = x_spine_bounds.or(x_bounds) {
            ax.config.x_bounds = Some(xb);
        }
        if let Some(yb) = y_spine_bounds.or(y_bounds) {
            ax.config.y_bounds = Some(yb);
        }
        if let Some(xsl) = x_spine_loc {
            ax.config.x_spine_loc = Some(xsl);
        }
        if let Some(ysl) = y_spine_loc {
            ax.config.y_spine_loc = Some(ysl);
        }
        if let Some(xs) = xlabel_size {
            ax.config.xlabel_size = Some(xs);
        }
        if let Some(ys) = ylabel_size {
            ax.config.ylabel_size = Some(ys);
        }
        if let Some(xc) = parsed_xlabel_color {
            ax.config.xlabel_color = Some(xc);
        }
        if let Some(yc) = parsed_ylabel_color {
            ax.config.ylabel_color = Some(yc);
        }
        if let Some(xp) = xlabel_pos
            && xp.is_finite()
        {
            ax.config.xlabel_pos = Some(xp);
        }
        if let Some(yp) = ylabel_pos
            && yp.is_finite()
        {
            ax.config.ylabel_pos = Some(yp);
        }
        if let Some(xr) = xlabel_rotation
            && xr.is_finite()
        {
            ax.config.xlabel_rotation = Some(xr);
        }
        if let Some(yr) = ylabel_rotation
            && yr.is_finite()
        {
            ax.config.ylabel_rotation = Some(yr);
        }
        if let Some(xc) = parsed_x_color {
            ax.config.x_color = Some(xc);
        }
        if let Some(yc) = parsed_y_color {
            ax.config.y_color = Some(yc);
        }
        if let Some(tlsx) = tick_label_size_x {
            ax.config.tick_label_size_x = Some(tlsx);
        }
        if let Some(tlsy) = tick_label_size_y {
            ax.config.tick_label_size_y = Some(tlsy);
        }
        if let Some(abc_str) = abc {
            ax.config.abc_override = if abc_str.is_empty() {
                None
            } else {
                Some(abc_str)
            };
        }
        if let Some(loc) = parsed_abcloc {
            ax.config.abc_loc_override = Some(loc);
        }
        if let Some(xl) = parsed_x_locator {
            ax.config.x_locator = Some(xl);
            if !has_explicit_xticks {
                ax.config.xticks = None;
                if !has_explicit_xticklabels {
                    ax.config.xticklabels = None;
                }
            }
        }
        if let Some(yl) = parsed_y_locator {
            ax.config.y_locator = Some(yl);
            if !has_explicit_yticks {
                ax.config.yticks = None;
                if !has_explicit_yticklabels {
                    ax.config.yticklabels = None;
                }
            }
        }
        if let Some(xf) = parsed_x_formatter {
            ax.config.x_formatter = Some(xf);
            if !has_explicit_xticklabels {
                ax.config.xticklabels = None;
            }
        }
        if let Some(yf) = parsed_y_formatter {
            ax.config.y_formatter = Some(yf);
            if !has_explicit_yticklabels {
                ax.config.yticklabels = None;
            }
        }
        if let Some(v) = xtick_len_pt {
            ensure_non_negative_finite(v, "xtick_len_pt")?;
            ax.config.xtick_len_pt = Some(v);
        }
        if let Some(v) = ytick_len_pt {
            ensure_non_negative_finite(v, "ytick_len_pt")?;
            ax.config.ytick_len_pt = Some(v);
        }
        if let Some(v) = xtick_minor_len_pt {
            ensure_non_negative_finite(v, "xtick_minor_len_pt")?;
            ax.config.xtick_minor_len_pt = Some(v);
        }
        if let Some(v) = ytick_minor_len_pt {
            ensure_non_negative_finite(v, "ytick_minor_len_pt")?;
            ax.config.ytick_minor_len_pt = Some(v);
        }
        if let Some(v) = xtick_width_pt {
            ensure_positive_finite(v, "xtick_width_pt")?;
            ax.config.xtick_width_pt = Some(v);
        }
        if let Some(v) = ytick_width_pt {
            ensure_positive_finite(v, "ytick_width_pt")?;
            ax.config.ytick_width_pt = Some(v);
        }
        if let Some(v) = title_pad_pt {
            ensure_non_negative_finite(v, "title_pad_pt")?;
            ax.config.title_pad_pt = Some(v);
        }
        if let Some(v) = title_above {
            ax.config.title_above = v;
        }
        if let Some(v) = title_border {
            ax.config.title_border = v;
        }
        if let Some(v) = title_bbox {
            ax.config.title_bbox = v;
        }
        if let Some(v) = abc_border {
            ax.config.abc_border = v;
        }
        if let Some(v) = abc_bbox {
            ax.config.abc_bbox = v;
        }
        if let Some(ib) = inbounds {
            ax.config.inbounds = ib;
        }
        if let Some(gls) = parsed_grid_linestyle {
            ax.config.grid_linestyle = Some(gls);
        }
        if let Some(v) = grid_linewidth {
            ensure_non_negative_finite(v, "grid_linewidth")?;
            ax.config.grid_linewidth = Some(v);
        }
        if let Some(v) = grid_alpha {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "grid_alpha must be in [0.0, 1.0], got {v}"
                )));
            }
            ax.config.grid_alpha = Some(v);
        }
        if let Some(tw) = parsed_title_weight {
            ax.config.title_weight = Some(tw);
        }
        if let Some(tc) = parsed_title_color {
            ax.config.title_color = Some(tc);
        }
        if let Some(v) = label_pad_x {
            ensure_non_negative_finite(v, "label_pad_x")?;
            ax.config.label_pad_x = Some(v);
        }
        if let Some(v) = label_pad_y {
            ensure_non_negative_finite(v, "label_pad_y")?;
            ax.config.label_pad_y = Some(v);
        }
        if let Some(v) = abc_size {
            ensure_positive_finite(v, "abc_size")?;
            ax.config.abc_size = Some(v);
        }
        if let Some(ac) = parsed_abc_color {
            ax.config.abc_color = Some(ac);
        }
        if let Some(v) = spine_linewidth {
            ensure_non_negative_finite(v, "spine_linewidth")?;
            ax.config.spine_linewidth = Some(v);
        }
        if let Some(v) = spine_lw_bottom {
            ensure_non_negative_finite(v, "spine_lw_bottom")?;
            ax.config.spine_lw_bottom = Some(v);
        }
        if let Some(v) = spine_lw_top {
            ensure_non_negative_finite(v, "spine_lw_top")?;
            ax.config.spine_lw_top = Some(v);
        }
        if let Some(v) = spine_lw_left {
            ensure_non_negative_finite(v, "spine_lw_left")?;
            ax.config.spine_lw_left = Some(v);
        }
        if let Some(v) = spine_lw_right {
            ensure_non_negative_finite(v, "spine_lw_right")?;
            ax.config.spine_lw_right = Some(v);
        }
        if let Some(gls) = parsed_grid_linestyle_x {
            ax.config.grid_linestyle_x = Some(gls);
        }
        if let Some(gls) = parsed_grid_linestyle_y {
            ax.config.grid_linestyle_y = Some(gls);
        }
        if let Some(v) = grid_linewidth_x {
            ensure_non_negative_finite(v, "grid_linewidth_x")?;
            ax.config.grid_linewidth_x = Some(v);
        }
        if let Some(v) = grid_linewidth_y {
            ensure_non_negative_finite(v, "grid_linewidth_y")?;
            ax.config.grid_linewidth_y = Some(v);
        }
        if let Some(v) = grid_alpha_x {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "grid_alpha_x must be in [0.0, 1.0], got {v}"
                )));
            }
            ax.config.grid_alpha_x = Some(v);
        }
        if let Some(v) = grid_alpha_y {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "grid_alpha_y must be in [0.0, 1.0], got {v}"
                )));
            }
            ax.config.grid_alpha_y = Some(v);
        }
        if let Some(c) = parsed_grid_color_x {
            ax.config.grid_color_x = Some(c);
        }
        if let Some(c) = parsed_grid_color_y {
            ax.config.grid_color_y = Some(c);
        }
        if let Some(c) = parsed_spine_color_bottom {
            ax.config.spine_color_bottom = Some(c);
        }
        if let Some(c) = parsed_spine_color_top {
            ax.config.spine_color_top = Some(c);
        }
        if let Some(c) = parsed_spine_color_left {
            ax.config.spine_color_left = Some(c);
        }
        if let Some(c) = parsed_spine_color_right {
            ax.config.spine_color_right = Some(c);
        }
        if let Some(c) = parsed_tick_color_x {
            ax.config.tick_color_x = Some(c);
        }
        if let Some(c) = parsed_tick_color_y {
            ax.config.tick_color_y = Some(c);
        }
        if let Some(c) = parsed_tick_minor_color_x {
            ax.config.tick_minor_color_x = Some(c);
        }
        if let Some(c) = parsed_tick_minor_color_y {
            ax.config.tick_minor_color_y = Some(c);
        }
        if let Some(c) = parsed_tick_label_color_x {
            ax.config.tick_label_color_x = Some(c);
        }
        if let Some(c) = parsed_tick_label_color_y {
            ax.config.tick_label_color_y = Some(c);
        }
        Ok(())
    }

    pub fn get_figure_facecolor_override(&self) -> Option<String> {
        self.spec
            .theme_override
            .as_ref()
            .and_then(|ov| ov.figure_facecolor)
            .map(|c| {
                if c.a <= 0.0 {
                    "none".to_string()
                } else {
                    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
                    if c.a < 0.999 {
                        let a = (c.a.clamp(0.0, 1.0) * 255.0).round() as u8;
                        format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
                    } else {
                        format!("#{r:02x}{g:02x}{b:02x}")
                    }
                }
            })
    }

    pub fn set_figure_facecolor_override(&mut self, color: Option<&str>) -> PyResult<()> {
        let parsed = match color {
            None => None,
            Some(raw) => {
                let low = raw.trim().to_ascii_lowercase();
                if low == "none" || low == "transparent" {
                    Some(Color::TRANSPARENT)
                } else {
                    Some(parse_color_spec(raw, None)?)
                }
            }
        };
        if let Some(existing) = &mut self.spec.theme_override {
            existing.figure_facecolor = parsed;
        } else if let Some(col) = parsed {
            self.spec.theme_override = Some(plotato_core::ThemeOverride {
                figure_facecolor: Some(col),
                ..Default::default()
            });
        }
        Ok(())
    }

    #[pyo3(signature = (
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_figure_annotation(
        &mut self,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
    ) -> PyResult<()> {
        let cycle = &self.spec.theme.cycle;
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_border_color = border_color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_facecolor = bbox_facecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_edgecolor = bbox_edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(plotato_style::TextAlign::Left);
        let tva = valign
            .map(parse_text_valign)
            .transpose()?
            .unwrap_or(plotato_style::TextVAlign::Baseline);
        let fw = font_weight
            .map(parse_font_weight)
            .transpose()?
            .unwrap_or(plotato_style::FontWeight::Normal);

        if let Some(ls) = linespacing {
            ensure_positive_finite(ls, "linespacing")?;
        }
        if let Some(bw) = border_width {
            ensure_non_negative_finite(bw, "border_width")?;
        }
        if let Some(bp) = bbox_pad {
            ensure_non_negative_finite(bp, "bbox_pad")?;
        }
        if let Some(br) = bbox_radius_pt {
            ensure_non_negative_finite(br, "bbox_radius_pt")?;
        }
        if let Some(blw) = bbox_linewidth {
            ensure_non_negative_finite(blw, "bbox_linewidth")?;
        }

        self.spec.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            valign: tva,
            font_weight: fw,
            linespacing,
            in_axes_fraction: true,
            rotation_deg: rotation_deg.unwrap_or(0.0),
            border_color: parsed_border_color,
            border_width: border_width.unwrap_or(0.0),
            bbox_facecolor: parsed_bbox_facecolor,
            bbox_edgecolor: parsed_bbox_edgecolor,
            bbox_pad: bbox_pad.unwrap_or(0.0),
            bbox_radius_pt,
            bbox_linewidth,
            italic,
            clip_on: None,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        in_axes_fraction = false,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false,
        clip_on = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_annotation(
        &mut self,
        axes_id: usize,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        in_axes_fraction: bool,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
        clip_on: Option<bool>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_border_color = border_color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_facecolor = bbox_facecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_edgecolor = bbox_edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(plotato_style::TextAlign::Left);
        let tva = valign
            .map(parse_text_valign)
            .transpose()?
            .unwrap_or(plotato_style::TextVAlign::Center);
        let fw = font_weight
            .map(parse_font_weight)
            .transpose()?
            .unwrap_or(plotato_style::FontWeight::Normal);

        if let Some(ls) = linespacing {
            ensure_positive_finite(ls, "linespacing")?;
        }
        if let Some(bw) = border_width {
            ensure_non_negative_finite(bw, "border_width")?;
        }
        if let Some(bp) = bbox_pad {
            ensure_non_negative_finite(bp, "bbox_pad")?;
        }
        if let Some(br) = bbox_radius_pt {
            ensure_non_negative_finite(br, "bbox_radius_pt")?;
        }
        if let Some(blw) = bbox_linewidth {
            ensure_non_negative_finite(blw, "bbox_linewidth")?;
        }

        let ax = self.axes_mut(axes_id)?;
        ax.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            valign: tva,
            font_weight: fw,
            linespacing,
            in_axes_fraction,
            rotation_deg: rotation_deg.unwrap_or(0.0),
            border_color: parsed_border_color,
            border_width: border_width.unwrap_or(0.0),
            bbox_facecolor: parsed_bbox_facecolor,
            bbox_edgecolor: parsed_bbox_edgecolor,
            bbox_pad: bbox_pad.unwrap_or(0.0),
            bbox_radius_pt,
            bbox_linewidth,
            italic,
            clip_on,
        });
        Ok(())
    }

    #[pyo3(signature = (
        target_kind = "axes",
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        side = "right",
        colormap = None,
        vmin = 0.0,
        vmax = 1.0,
        label = None,
        ticks = None,
        width_pt = None,
        pad_pt = None,
        extend = None,
        length = None,
        frameon = None,
        framealpha = None,
        norm = None,
        length_frac = None,
        draw_edges = None,
        reverse = None,
        tick_loc = None,
        locator = None,
        formatter = None,
        align = None,
        tick_len_pt = None,
        tick_dir = None,
        minor_ticks = None,
        label_loc = None,
        label_weight = None,
        label_rotation = None,
        extend_size_pt = None,
        extend_rect = None,
        label_size = None,
        tick_label_size = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_colorbar(
        &mut self,
        target_kind: &str,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        side: &str,
        colormap: Option<String>,
        vmin: f64,
        vmax: f64,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
        extend: Option<&str>,
        length: Option<f64>,
        frameon: Option<bool>,
        framealpha: Option<f64>,
        norm: Option<&Bound<'_, PyAny>>,
        length_frac: Option<f64>,
        draw_edges: Option<bool>,
        reverse: Option<bool>,
        tick_loc: Option<&str>,
        locator: Option<&Bound<'_, PyAny>>,
        formatter: Option<&Bound<'_, PyAny>>,
        align: Option<&str>,
        tick_len_pt: Option<f64>,
        tick_dir: Option<&str>,
        minor_ticks: Option<bool>,
        label_loc: Option<&str>,
        label_weight: Option<&str>,
        label_rotation: Option<f64>,
        extend_size_pt: Option<f64>,
        extend_rect: Option<bool>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
    ) -> PyResult<()> {
        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(PyValueError::new_err("colorbar vmin/vmax must be finite"));
        }
        if let Some(lf) = length_frac {
            ensure_positive_finite(lf, "length_frac")?;
        }
        if let Some(v) = tick_len_pt {
            ensure_non_negative_finite(v, "tick_len_pt")?;
        }
        if let Some(v) = extend_size_pt {
            ensure_positive_finite(v, "extend_size_pt")?;
        }
        if let Some(v) = label_size {
            ensure_positive_finite(v, "label_size")?;
        }
        if let Some(v) = tick_label_size {
            ensure_positive_finite(v, "tick_label_size")?;
        }
        if let Some(v) = label_rotation
            && !v.is_finite()
        {
            return Err(PyValueError::new_err(
                "colorbar label_rotation must be finite",
            ));
        }
        let target =
            parse_guide_target(target_kind, axes_id, row_start, row_end, col_start, col_end)?;
        let (side_val, inset) = if let Some(loc) = ColorbarInsetLoc::from_name(side) {
            (
                Side::Bottom,
                Some(ColorbarInset {
                    loc,
                    length_frac: length.filter(|v| v.is_finite() && *v > 0.0),
                    frameon: frameon.unwrap_or(true),
                    framealpha: framealpha.unwrap_or(0.85) as f32,
                }),
            )
        } else {
            (parse_side(side)?, None)
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;
        let parsed_norm = norm.map(parse_color_norm).transpose()?;
        let parsed_tick_loc = tick_loc.map(parse_side).transpose()?;
        let parsed_tick_dir = tick_dir.map(parse_tick_direction).transpose()?;
        let parsed_label_loc = label_loc.map(parse_side).transpose()?;
        let parsed_label_weight = label_weight.map(parse_font_weight).transpose()?;
        let parsed_locator = locator.map(parse_locator_spec).transpose()?;
        let parsed_formatter = formatter.map(parse_formatter_spec).transpose()?;
        let is_horizontal = inset.is_some() || matches!(side_val, Side::Top | Side::Bottom);
        let parsed_align = match align {
            Some(a) => GuideAlign::from_name(a, is_horizontal).map_err(PyValueError::new_err)?,
            None => GuideAlign::Center,
        };

        let cb_id = self.next_colorbar_id;
        self.next_colorbar_id = self.next_colorbar_id.saturating_add(1);

        self.spec.guides.push(GuideSpec::Colorbar {
            target,
            side: side_val,
            colormap: cmap,
            vmin,
            vmax,
            label,
            ticks: ticks_vec,
            width_pt,
            pad_pt,
            extend: extend.map(ColorbarExtend::from_name).unwrap_or_default(),
            inset,
            norm: parsed_norm,
            length_frac,
            draw_edges: draw_edges.unwrap_or(false),
            reverse: reverse.unwrap_or(false),
            tick_loc: parsed_tick_loc,
            locator: parsed_locator,
            formatter: parsed_formatter,
            align: parsed_align,
            tick_len_pt,
            tick_dir: parsed_tick_dir,
            minor_ticks: minor_ticks.unwrap_or(false),
            label_loc: parsed_label_loc,
            label_weight: parsed_label_weight,
            label_rotation,
            extend_size_pt,
            extend_rect: extend_rect.unwrap_or(false),
            label_size,
            tick_label_size,
            id: Some(cb_id),
        });
        Ok(())
    }

    #[pyo3(signature = (
        cb_id,
        label = None,
        ticks = None,
        ticklabels = None,
        label_size = None,
        tick_label_size = None,
        minor_ticks = None,
        vmin = None,
        vmax = None,
        colormap = None,
        norm = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_colorbar_by_id(
        &mut self,
        cb_id: u64,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        ticklabels: Option<Vec<String>>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
        minor_ticks: Option<bool>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        colormap: Option<String>,
        norm: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(v) = label_size {
            ensure_positive_finite(v, "label_size")?;
        }
        if let Some(v) = tick_label_size {
            ensure_positive_finite(v, "tick_label_size")?;
        }
        if let Some(v) = vmin
            && !v.is_finite()
        {
            return Err(PyValueError::new_err(format!(
                "vmin must be finite, got {v}"
            )));
        }
        if let Some(v) = vmax
            && !v.is_finite()
        {
            return Err(PyValueError::new_err(format!(
                "vmax must be finite, got {v}"
            )));
        }
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;
        let parsed_norm = match norm {
            Some(n) => Some(parse_color_norm(n)?),
            None => None,
        };
        for guide in &mut self.spec.guides {
            if let GuideSpec::Colorbar {
                id,
                colormap: cb_colormap,
                vmin: cb_vmin,
                vmax: cb_vmax,
                norm: cb_norm,
                label: cb_label,
                ticks: cb_ticks,
                formatter: cb_formatter,
                label_size: cb_label_size,
                tick_label_size: cb_tick_label_size,
                minor_ticks: cb_minor_ticks,
                ..
            } = guide
                && *id == Some(cb_id)
            {
                if let Some(cm) = colormap {
                    *cb_colormap = cm;
                }
                if let Some(lo) = vmin {
                    *cb_vmin = lo;
                }
                if let Some(hi) = vmax {
                    *cb_vmax = hi;
                }
                if let Some(n) = parsed_norm {
                    *cb_norm = Some(n);
                }
                if let Some(lbl) = label {
                    *cb_label = Some(lbl);
                }
                if let Some(t) = ticks_vec {
                    *cb_ticks = Some(t);
                }
                if let Some(tl) = ticklabels {
                    *cb_formatter = Some(FormatterSpec::Fixed(tl));
                }
                if let Some(ls) = label_size {
                    *cb_label_size = Some(ls);
                }
                if let Some(ts) = tick_label_size {
                    *cb_tick_label_size = Some(ts);
                }
                if let Some(mt) = minor_ticks {
                    *cb_minor_ticks = mt;
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[pyo3(signature = (
        index,
        label = None,
        ticks = None,
        ticklabels = None,
        label_size = None,
        tick_label_size = None,
        minor_ticks = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_colorbar(
        &mut self,
        index: usize,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        ticklabels: Option<Vec<String>>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
        minor_ticks: Option<bool>,
    ) -> PyResult<()> {
        if let Some(v) = label_size {
            ensure_positive_finite(v, "label_size")?;
        }
        if let Some(v) = tick_label_size {
            ensure_positive_finite(v, "tick_label_size")?;
        }
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;
        let mut cb_idx = 0usize;
        for guide in &mut self.spec.guides {
            if let GuideSpec::Colorbar {
                label: cb_label,
                ticks: cb_ticks,
                formatter: cb_formatter,
                label_size: cb_label_size,
                tick_label_size: cb_tick_label_size,
                minor_ticks: cb_minor_ticks,
                ..
            } = guide
            {
                if cb_idx == index {
                    if let Some(lbl) = label {
                        *cb_label = Some(lbl);
                    }
                    if let Some(t) = ticks_vec {
                        *cb_ticks = Some(t);
                    }
                    if let Some(tl) = ticklabels {
                        *cb_formatter = Some(FormatterSpec::Fixed(tl));
                    }
                    if let Some(ls) = label_size {
                        *cb_label_size = Some(ls);
                    }
                    if let Some(ts) = tick_label_size {
                        *cb_tick_label_size = Some(ts);
                    }
                    if let Some(mt) = minor_ticks {
                        *cb_minor_ticks = mt;
                    }
                    return Ok(());
                }
                cb_idx += 1;
            }
        }
        Err(PyIndexError::new_err(format!(
            "colorbar index {index} out of range (count: {cb_idx})"
        )))
    }

    #[pyo3(signature = (
        target_kind = "axes",
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = "ur",
        title = None,
        ncols = None,
        frameon = None,
        fontsize = None,
        auto_entries_from_axes_ids = None,
        entries = None,
        order = None,
        center = None,
        alphabetize = None,
        reverse = None,
        facecolor = None,
        edgecolor = None,
        frame_alpha = None,
        align = None,
        fancybox = None,
        shadow = None,
        columnspacing = None,
        pad = None,
        bbox_to_anchor = None,
        bbox_to_anchor_size = None,
        label_color = None,
        title_color = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_legend(
        &mut self,
        target_kind: &str,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: &str,
        title: Option<String>,
        ncols: Option<usize>,
        frameon: Option<bool>,
        fontsize: Option<f64>,
        auto_entries_from_axes_ids: Option<Vec<usize>>,
        entries: Option<&Bound<'_, PyAny>>,
        order: Option<String>,
        center: Option<bool>,
        alphabetize: Option<bool>,
        reverse: Option<bool>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        frame_alpha: Option<f32>,
        align: Option<&str>,
        fancybox: Option<bool>,
        shadow: Option<bool>,
        columnspacing: Option<f64>,
        pad: Option<f64>,
        bbox_to_anchor: Option<(f64, f64)>,
        bbox_to_anchor_size: Option<(f64, f64)>,
        label_color: Option<&str>,
        title_color: Option<&str>,
    ) -> PyResult<()> {
        if let Some(cs) = columnspacing {
            ensure_non_negative_finite(cs, "columnspacing")?;
        }
        if let Some(p) = pad {
            ensure_non_negative_finite(p, "pad")?;
        }
        if let Some((ax_x, ax_y)) = bbox_to_anchor
            && (!ax_x.is_finite() || !ax_y.is_finite())
        {
            return Err(PyValueError::new_err(
                "bbox_to_anchor coordinates must be finite",
            ));
        }
        if let Some((aw, ah)) = bbox_to_anchor_size
            && (!aw.is_finite() || !ah.is_finite())
        {
            return Err(PyValueError::new_err(
                "bbox_to_anchor_size dimensions must be finite",
            ));
        }
        if let Some(fa) = frame_alpha
            && (!fa.is_finite() || !(0.0..=1.0).contains(&fa))
        {
            return Err(PyValueError::new_err(format!(
                "legend frame_alpha must be in [0.0, 1.0], got {fa}"
            )));
        }
        let target =
            parse_guide_target(target_kind, axes_id, row_start, row_end, col_start, col_end)?;
        let loc_val = parse_legend_location(loc)?;
        let active_cycle = match &target {
            GuideTarget::Axes(id) => self
                .axes_ref(*id)?
                .config
                .cycle
                .as_ref()
                .unwrap_or(&self.spec.theme.cycle),
            _ => &self.spec.theme.cycle,
        };
        let parsed_facecolor = facecolor
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_edgecolor = edgecolor
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_label_color = label_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_title_color = title_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let resolved_entries = match entries {
            Some(seq) => parse_legend_entries(seq, active_cycle, self.spec.theme.line_width)?,
            None => match auto_entries_from_axes_ids {
                Some(ids) => {
                    let mut collected = Vec::new();
                    for id in ids {
                        let ax = self.axes_ref(id)?;
                        collected.extend(ax.auto_legend_entries());
                    }
                    collected
                }
                None => match &target {
                    GuideTarget::Axes(id) => self.axes_ref(*id)?.auto_legend_entries(),
                    _ => self.spec.auto_legend_entries(&target),
                },
            },
        };

        let parsed_align = match align {
            Some(a) => {
                let is_horizontal = matches!(
                    loc_val,
                    plotato_core::LegendLocation::OuterTop
                        | plotato_core::LegendLocation::OuterBottom
                );
                let is_vertical = matches!(
                    loc_val,
                    plotato_core::LegendLocation::OuterLeft
                        | plotato_core::LegendLocation::OuterRight
                );
                if is_horizontal || is_vertical {
                    GuideAlign::from_name(a, is_horizontal).map_err(PyValueError::new_err)?
                } else {
                    GuideAlign::from_name(a, true)
                        .or_else(|_| GuideAlign::from_name(a, false))
                        .map_err(PyValueError::new_err)?
                }
            }
            None => GuideAlign::Center,
        };

        self.check_legend_capacity(
            resolved_entries
                .iter()
                .filter(|e| e.entry_id.is_none())
                .count(),
        )?;
        let legend_id = self.alloc_legend_id()?;
        self.spec.guides.push(GuideSpec::Legend {
            target,
            loc: loc_val,
            entries: resolved_entries,
            title,
            ncols,
            frameon,
            fontsize,
            order,
            center: center.unwrap_or(false),
            alphabetize: alphabetize.unwrap_or(false),
            reverse: reverse.unwrap_or(false),
            facecolor: parsed_facecolor,
            edgecolor: parsed_edgecolor,
            frame_alpha,
            align: parsed_align,
            fancybox,
            shadow: shadow.unwrap_or(false),
            columnspacing_pt: columnspacing,
            pad_pt: pad,
            bbox_to_anchor: bbox_to_anchor.map(|(x, y)| [x, y]),
            bbox_to_anchor_size: bbox_to_anchor_size.map(|(w, h)| [w, h]),
            label_color: parsed_label_color,
            title_color: parsed_title_color,
            id: Some(legend_id),
        });
        self.sync_next_legend_id();
        self.assign_entry_ids(self.spec.guides.len() - 1)?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        y,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hline(
        &mut self,
        axes_id: usize,
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vline(
        &mut self,
        axes_id: usize,
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        ymin,
        ymax,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hspan(
        &mut self,
        axes_id: usize,
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            None => None,
            Some(c)
                if c.trim().eq_ignore_ascii_case("none")
                    || c.trim().eq_ignore_ascii_case("transparent") =>
            {
                Some(Color::TRANSPARENT)
            }
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            linewidth,
            label,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        xmin,
        xmax,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vspan(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            None => None,
            Some(c)
                if c.trim().eq_ignore_ascii_case("none")
                    || c.trim().eq_ignore_ascii_case("transparent") =>
            {
                Some(Color::TRANSPARENT)
            }
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            linewidth,
            label,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        cx,
        cy,
        radius,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_circle(
        &mut self,
        axes_id: usize,
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        points,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None,
        exclude_from_bounds = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_polygon(
        &mut self,
        axes_id: usize,
        points: &Bound<'_, PyAny>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
        exclude_from_bounds: bool,
    ) -> PyResult<()> {
        let pts = extract_points_2d(points)?;
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Polygon {
            points: pts,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
            exclude_from_bounds,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        xytext,
        text = None,
        color = None,
        linewidth = None,
        head_length = 6.0,
        head_width = 4.0,
        font_size = None,
        clip_text = None,
        clip_ha = None,
        clip_va = None,
        clip_pad_pt = None,
        zorder = None,
        clip_rotation_deg = None,
        clip_bold = false,
        clip_italic = false,
        clip_linespacing = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_arrow(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
        clip_text: Option<String>,
        clip_ha: Option<&str>,
        clip_va: Option<&str>,
        clip_pad_pt: Option<f64>,
        zorder: Option<i32>,
        clip_rotation_deg: Option<f64>,
        clip_bold: bool,
        clip_italic: bool,
        clip_linespacing: Option<f64>,
    ) -> PyResult<()> {
        let parsed_clip_ha = clip_ha.map(parse_text_align).transpose()?;
        let parsed_clip_va = clip_va.map(parse_text_valign).transpose()?;
        if let Some(pad) = clip_pad_pt {
            ensure_non_negative_finite(pad, "clip_pad_pt")?;
        }
        if let Some(ls) = clip_linespacing {
            ensure_positive_finite(ls, "clip_linespacing")?;
        }
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color: col,
            linewidth: lw,
            head_length,
            head_width,
            font_size,
            clip_text,
            clip_ha: parsed_clip_ha,
            clip_va: parsed_clip_va,
            clip_pad_pt,
            zorder,
            clip_rotation_deg,
            clip_bold,
            clip_italic,
            clip_linespacing,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        title = None,
        body = None,
        subtitle = None,
        footer = None,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        accent = None,
        accent_left = true,
        divider = true,
        shadow = true,
        alpha = 0.96,
        title_size = 10.5,
        body_size = 8.5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_card(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        title: Option<String>,
        body: Option<String>,
        subtitle: Option<String>,
        footer: Option<String>,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        accent: Option<&str>,
        accent_left: bool,
        divider: bool,
        shadow: bool,
        alpha: f32,
        title_size: f32,
        body_size: f32,
    ) -> PyResult<()> {
        let theme = self.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let fc = facecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ac = accent
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let card = CardSpec {
            x,
            y,
            width,
            height,
            title,
            body,
            subtitle,
            footer,
            radius,
            facecolor: fc,
            edgecolor: ec,
            accent: ac,
            accent_left,
            divider,
            shadow,
            alpha,
            title_size,
            body_size,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_card(ax, &card, dark);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        n_arc = 12
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rounded_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        n_arc: usize,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ax = self.axes_mut(axes_id)?;
        add_rounded_rect(ax, x, y, width, height, radius, fc, ec, ew, alpha, n_arc);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        start,
        end,
        rad = 0.2,
        color = None,
        linewidth = None,
        head_length = 0.0,
        head_width = 0.0,
        alpha = 1.0,
        n_steps = 24
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_curved_arrow(
        &mut self,
        axes_id: usize,
        start: [f64; 2],
        end: [f64; 2],
        rad: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        n_steps: usize,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ax = self.axes_mut(axes_id)?;
        add_curved_arrow(
            ax,
            (start[0], start[1]),
            (end[0], end[1]),
            rad,
            col,
            lw,
            head_length,
            head_width,
            alpha,
            n_steps,
        );
        Ok(())
    }

    /// Remove any existing `GuideSpec::Legend` attached to `GuideTarget::Axes(axes_id)`
    /// at the given location string without roundtripping the full spec through JSON.
    pub fn remove_axes_legend_at(&mut self, axes_id: usize, loc: &str) -> PyResult<bool> {
        let Ok(want_loc) = parse_legend_location(loc) else {
            return Ok(false);
        };
        let before = self.spec.guides.len();
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    loc,
                    ..
                } if *id == axes_id && *loc == want_loc
            )
        });
        Ok(self.spec.guides.len() != before)
    }

    /// Remove annotations at the given 0-based indices on `axes_id` in place.
    pub fn remove_axes_annotations_at(
        &mut self,
        axes_id: usize,
        indices: Vec<usize>,
    ) -> PyResult<usize> {
        let ax = self.axes_mut(axes_id)?;
        let mut sorted = indices;
        sorted.sort_unstable();
        sorted.dedup();
        let mut removed = 0usize;
        for idx in sorted.into_iter().rev() {
            if idx < ax.annotations.len() {
                ax.annotations.remove(idx);
                removed += 1;
            }
        }
        Ok(removed)
    }
}

/// Target filter of a [`LegendQuery`].
pub(super) enum LegendTargetFilter {
    Any,
    Exact(GuideTarget),
    /// Figure-level legends: `GuideTarget::Figure` or `GuideTarget::GridSpan`.
    FigureOrSpan,
}

/// Locates a legend guide from Python.
///
/// With `legend_id`, only the legend carrying that stable id matches (no fallback, so a
/// removed legend's proxy becomes a no-op instead of retargeting another legend). With
/// `guide_index`, only a matching legend at that exact index matches. Otherwise the last
/// legend matching the target / `loc` filters is used (discovery).
pub(super) struct LegendQuery {
    pub legend_id: Option<u64>,
    pub guide_index: Option<usize>,
    pub target: LegendTargetFilter,
    pub loc: Option<plotato_core::LegendLocation>,
}

impl LegendQuery {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn parse(
        legend_id: Option<u64>,
        guide_index: Option<usize>,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: Option<&str>,
    ) -> PyResult<Self> {
        let target = match target_kind.map(|k| k.trim().to_ascii_lowercase()) {
            None => LegendTargetFilter::Any,
            Some(k) if matches!(k.as_str(), "figure_or_span" | "figure_any") => {
                LegendTargetFilter::FigureOrSpan
            }
            Some(k) => LegendTargetFilter::Exact(parse_guide_target(
                &k, axes_id, row_start, row_end, col_start, col_end,
            )?),
        };
        let loc = loc.map(parse_legend_location).transpose()?;
        Ok(Self {
            legend_id,
            guide_index,
            target,
            loc,
        })
    }

    pub(super) fn matches_filters(&self, guide: &GuideSpec) -> bool {
        match guide {
            GuideSpec::Legend { target, loc, .. } => {
                let target_ok = match &self.target {
                    LegendTargetFilter::Any => true,
                    LegendTargetFilter::Exact(t) => t == target,
                    LegendTargetFilter::FigureOrSpan => {
                        matches!(target, GuideTarget::Figure | GuideTarget::GridSpan { .. })
                    }
                };
                target_ok && self.loc.is_none_or(|l| l == *loc)
            }
            _ => false,
        }
    }
}

impl FigureHandle {
    /// Index of the legend guide addressed by `q` (see [`LegendQuery`]).
    pub(super) fn find_legend_guide(&self, q: &LegendQuery) -> Option<usize> {
        if let Some(want) = q.legend_id {
            return self
                .spec
                .guides
                .iter()
                .position(|g| matches!(g, GuideSpec::Legend { id: Some(id), .. } if *id == want));
        }
        if let Some(gi) = q.guide_index {
            return self
                .spec
                .guides
                .get(gi)
                .is_some_and(|g| q.matches_filters(g))
                .then_some(gi);
        }
        self.spec.guides.iter().rposition(|g| q.matches_filters(g))
    }

    pub(super) fn impl_legend_text_info(
        &self,
        py: Python<'_>,
        q: &LegendQuery,
    ) -> PyResult<Option<Py<PyAny>>> {
        let Some(gi) = self.find_legend_guide(q) else {
            return Ok(None);
        };
        let GuideSpec::Legend {
            entries,
            title,
            alphabetize,
            reverse,
            label_color,
            title_color,
            id,
            ..
        } = &self.spec.guides[gi]
        else {
            return Ok(None);
        };
        let order = plotato_core::legend_display_order(entries, *alphabetize, *reverse);
        let labels = PyList::empty(py);
        let text_colors = PyList::empty(py);
        let entry_colors = PyList::empty(py);
        let entry_mfcs = PyList::empty(py);
        let entry_edgecolors = PyList::empty(py);
        let entry_kinds = PyList::empty(py);
        let entry_ids = PyList::empty(py);
        let entry_sources = PyList::empty(py);
        for &i in &order {
            let e = &entries[i];
            entry_ids.append(e.entry_id)?;
            entry_sources.append(e.source.clone())?;
            labels.append(&e.label)?;
            text_colors.append(e.text_color.map(|c| c.to_hex()))?;
            entry_colors.append(e.color.to_hex())?;
            entry_mfcs.append(e.markerfacecolor.map(|c| c.to_hex()))?;
            entry_edgecolors.append(e.edgecolor.map(|c| c.to_hex()))?;
            entry_kinds.append(match &e.kind {
                plotato_core::LegendSwatchKind::Line { .. } => "line",
                plotato_core::LegendSwatchKind::Marker { .. } => "marker",
                plotato_core::LegendSwatchKind::Patch => "patch",
                plotato_core::LegendSwatchKind::Tuple(_) => "tuple",
            })?;
        }
        let out = PyDict::new(py);
        out.set_item("guide_index", gi)?;
        out.set_item("legend_id", *id)?;
        out.set_item("labels", labels)?;
        out.set_item("order", order)?;
        out.set_item("title", title.clone())?;
        out.set_item("label_color", label_color.map(|c| c.to_hex()))?;
        out.set_item("title_color", title_color.map(|c| c.to_hex()))?;
        out.set_item("text_colors", text_colors)?;
        out.set_item("entry_colors", entry_colors)?;
        out.set_item("entry_markerfacecolors", entry_mfcs)?;
        out.set_item("entry_edgecolors", entry_edgecolors)?;
        out.set_item("entry_kinds", entry_kinds)?;
        out.set_item("entry_ids", entry_ids)?;
        out.set_item("entry_sources", entry_sources)?;
        Ok(Some(out.into_any().unbind()))
    }

    pub(super) fn impl_set_legend_text_color(
        &mut self,
        color: &str,
        q: &LegendQuery,
        item_index: Option<usize>,
        entry_id: Option<u64>,
        is_title: bool,
    ) -> PyResult<bool> {
        let col = parse_color_spec(color, Some(&self.spec.theme.cycle))?;
        let Some(gi) = self.find_legend_guide(q) else {
            return Ok(false);
        };
        let GuideSpec::Legend {
            entries,
            alphabetize,
            reverse,
            label_color,
            title_color,
            ..
        } = &mut self.spec.guides[gi]
        else {
            return Ok(false);
        };
        if is_title {
            *title_color = Some(col);
            return Ok(true);
        }
        if let Some(want) = entry_id {
            let Some(e) = entries.iter_mut().find(|e| e.entry_id == Some(want)) else {
                return Ok(false);
            };
            e.text_color = Some(col);
            return Ok(true);
        }
        match item_index {
            Some(disp_idx) => {
                let order = plotato_core::legend_display_order(entries, *alphabetize, *reverse);
                let Some(&orig_idx) = order.get(disp_idx) else {
                    return Err(PyIndexError::new_err(format!(
                        "legend item index {disp_idx} out of range for {} entries",
                        order.len()
                    )));
                };
                entries[orig_idx].text_color = Some(col);
            }
            None => *label_color = Some(col),
        }
        Ok(true)
    }
}
#[pymethods]
impl FigureHandle {
    /// Remove the legend with stable id `legend_id`; returns `False` if it no longer exists.
    pub fn remove_legend(&mut self, legend_id: u64) -> bool {
        let before = self.spec.guides.len();
        self.spec
            .guides
            .retain(|g| !matches!(g, GuideSpec::Legend { id: Some(id), .. } if *id == legend_id));
        self.spec.guides.len() != before
    }

    /// Remove all figure-level (`Figure` / grid-span) legends; returns how many were removed.
    pub fn remove_figure_legends(&mut self) -> usize {
        let before = self.spec.guides.len();
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Legend {
                    target: GuideTarget::Figure | GuideTarget::GridSpan { .. },
                    ..
                }
            )
        });
        before - self.spec.guides.len()
    }

    /// Stable id of the most recently added legend still present (`None` if no legend).
    pub fn last_legend_id(&self) -> Option<u64> {
        self.spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend { id, .. } => *id,
                _ => None,
            })
            .max()
    }

    pub fn clear_figure_annotations(&mut self) {
        self.spec.annotations.clear();
    }

    pub fn last_colorbar_id(&self) -> Option<u64> {
        self.spec.guides.iter().rev().find_map(|g| match g {
            GuideSpec::Colorbar { id, .. } => *id,
            _ => None,
        })
    }

    pub fn next_colorbar_id(&self) -> u64 {
        self.next_colorbar_id
    }

    pub fn set_next_colorbar_id(&mut self, min_next: u64) {
        if min_next > self.next_colorbar_id {
            self.next_colorbar_id = min_next;
        }
    }

    pub fn colorbar_count(&self) -> usize {
        self.spec
            .guides
            .iter()
            .filter(|g| matches!(g, GuideSpec::Colorbar { .. }))
            .count()
    }

    /// Text-color metadata for a legend guide (display-ordered labels and color overrides).
    ///
    /// Locates the legend by `guide_index` when it names a matching legend, otherwise the last
    /// legend matching the optional target / `loc` filters. Returns `None` when none matches.
    #[pyo3(signature = (
        guide_index = None,
        target_kind = None,
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = None,
        legend_id = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn legend_text_info(
        &self,
        py: Python<'_>,
        guide_index: Option<usize>,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: Option<&str>,
        legend_id: Option<u64>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let q = LegendQuery::parse(
            legend_id,
            guide_index,
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
            loc,
        )?;
        self.impl_legend_text_info(py, &q)
    }

    /// Set a legend text color: the title (`is_title`), a single entry by stable `entry_id`
    /// or by display index (`item_index`), or the legend-wide label color. Returns `False`
    /// if no legend (or no entry with `entry_id`) matched.
    #[pyo3(signature = (
        color,
        guide_index = None,
        target_kind = None,
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = None,
        item_index = None,
        is_title = false,
        legend_id = None,
        entry_id = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_legend_text_color(
        &mut self,
        color: &str,
        guide_index: Option<usize>,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: Option<&str>,
        item_index: Option<usize>,
        is_title: bool,
        legend_id: Option<u64>,
        entry_id: Option<u64>,
    ) -> PyResult<bool> {
        let q = LegendQuery::parse(
            legend_id,
            guide_index,
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
            loc,
        )?;
        self.impl_set_legend_text_color(color, &q, item_index, entry_id, is_title)
    }

    /// Stable ids of the legends on `axes_id` at `loc` (same matching as
    /// `remove_axes_legend_at`), in guide order.
    pub fn axes_legend_ids_at(&self, axes_id: usize, loc: &str) -> Vec<u64> {
        let Ok(want_loc) = parse_legend_location(loc) else {
            return Vec::new();
        };
        self.spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    loc,
                    id: Some(lid),
                    ..
                } if *id == axes_id && *loc == want_loc => Some(*lid),
                _ => None,
            })
            .collect()
    }

    /// Stable ids of every legend matching the optional target filter (`target_kind` as in
    /// `legend_text_info`, including `"figure_or_span"`), in guide order.
    #[pyo3(signature = (target_kind = None, axes_id = None))]
    pub fn legend_ids(
        &self,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
    ) -> PyResult<Vec<u64>> {
        let q = LegendQuery::parse(
            None,
            None,
            target_kind,
            axes_id,
            None,
            None,
            None,
            None,
            None,
        )?;
        Ok(self
            .spec
            .guides
            .iter()
            .filter(|g| q.matches_filters(g))
            .filter_map(|g| match g {
                GuideSpec::Legend { id, .. } => *id,
                _ => None,
            })
            .collect())
    }
}
