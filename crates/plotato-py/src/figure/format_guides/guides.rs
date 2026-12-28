//! Colorbars and legends.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
}
