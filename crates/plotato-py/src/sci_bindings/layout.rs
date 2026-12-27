use super::*;

impl FigureHandle {
    pub(crate) fn sci_apply_journal_preset(
        &mut self,
        name: &str,
        columns: f64,
        aspect: Option<f64>,
    ) -> PyResult<(f64, f64, f64)> {
        let preset = JournalPreset::from_name(name).ok_or_else(|| {
            val_err(format!(
                "unknown journal preset {name:?}; available: {}",
                JournalPreset::available_names().join(", ")
            ))
        })?;
        let sum_wr: f64 = if self.spec.grid.width_ratios.is_empty() {
            self.spec.grid.ncols.max(1) as f64
        } else {
            self.spec
                .grid
                .width_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let sum_hr: f64 = if self.spec.grid.height_ratios.is_empty() {
            self.spec.grid.nrows.max(1) as f64
        } else {
            self.spec
                .grid
                .height_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let (_, width_in, height_in) = preset
            .validate_dimensions(columns, aspect, sum_hr / sum_wr)
            .map_err(val_err)?;
        let theme = preset.to_theme();
        self.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        self.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        self.spec.theme = theme;
        self.spec.dpi = preset.dpi;
        self.spec.size_in = Some((width_in, height_in));
        Ok((width_in, height_in, preset.dpi))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sci_add_adjusted_labels(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        labels: Vec<String>,
        obstacles: Option<&Bound<'_, PyAny>>,
        pad_pt: f64,
        point_pad_pt: f64,
        max_iter: usize,
        repel_force: f64,
        pull_force: f64,
        min_arrow_len_pt: f64,
        draw_arrows: bool,
        arrow_color: Option<&str>,
        arrow_width: f64,
        text_color: Option<&str>,
        font_size: Option<f64>,
        bold: bool,
        clamp_to_box: bool,
    ) -> PyResult<Py<PyAny>> {
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        if xs.len() != ys.len() || xs.len() != labels.len() {
            return Err(val_err(format!(
                "adjust_text: x ({}), y ({}), and labels ({}) must have identical lengths",
                xs.len(),
                ys.len(),
                labels.len()
            )));
        }
        let obs_pts: Vec<(f64, f64)> = if let Some(obs_obj) = obstacles {
            extract_points_2d(obs_obj)?
                .into_iter()
                .map(|p| (p[0], p[1]))
                .collect()
        } else {
            Vec::new()
        };

        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let parsed_arrow_color = arrow_color
            .map(|s| parse_color_spec(s, Some(&cycle)))
            .transpose()?;
        let parsed_text_color = text_color
            .map(|s| parse_color_spec(s, Some(&cycle)))
            .transpose()?;
        let eff_fs = font_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.font_size);

        let inputs: Vec<LabelPlacementInput> = xs
            .into_iter()
            .zip(ys)
            .zip(labels)
            .map(|((xv, yv), txt)| LabelPlacementInput {
                x: xv,
                y: yv,
                text: txt,
                font_size: Some(eff_fs),
            })
            .collect();

        let cfg = LabelPlacementConfig {
            pad_pt,
            point_pad_pt,
            max_iter,
            repel_force,
            pull_force,
            min_arrow_len_pt,
            draw_arrows,
            arrow_color: parsed_arrow_color,
            arrow_width,
            text_color: parsed_text_color,
            font_size: eff_fs,
            bold,
            clamp_to_box,
        };

        let fallback_size = self
            .spec
            .size_in
            .map(|(w, h)| ((w * 72.0 * 0.78).max(72.0), (h * 72.0 * 0.75).max(72.0)))
            .unwrap_or((240.0, 180.0));

        let spec = &mut self.spec;
        let placed = py
            .detach(|| -> Result<Vec<_>, String> {
                let layout_geom = solve_layout(spec)
                    .ok()
                    .and_then(|layout| find_axes_layout_geom_py(&layout.axes, axes_id));
                let ax = spec
                    .axes
                    .iter_mut()
                    .find_map(|a| Self::axes_mut_recursive(a, axes_id))
                    .ok_or_else(|| format!("unknown axes_id {axes_id}"))?;
                let placed = if let Some((pb, xb, yb)) = layout_geom
                    && pb.width > 1.0
                    && pb.height > 1.0
                {
                    apply_adjust_text_with_bounds(
                        ax, &inputs, &obs_pts, xb, yb, pb.width, pb.height, &cfg,
                    )
                } else {
                    apply_adjust_text(
                        ax,
                        &inputs,
                        &obs_pts,
                        fallback_size.0,
                        fallback_size.1,
                        &cfg,
                    )
                };
                Ok(placed)
            })
            .map_err(val_err)?;

        Ok(py_dict_list!(py, placed, |p| {
            "anchor_x" => p.anchor_x,
            "anchor_y" => p.anchor_y,
            "label_x" => p.label_x,
            "label_y" => p.label_y,
            "text" => p.text,
            "displaced_pt" => p.displaced_pt,
            "needs_arrow" => p.needs_arrow,
        })
        .into_any()
        .unbind())
    }
}

type AxesLayoutGeom = (Rect, (f64, f64), (f64, f64));

fn find_axes_layout_geom_py(axes: &[AxesLayout], target_id: usize) -> Option<AxesLayoutGeom> {
    for al in axes {
        if al.axes_id == target_id {
            return Some((al.plot_box, al.x_bounds, al.y_bounds));
        }
        if let Some(tx) = al.twin_x.as_deref()
            && tx.axes_id == target_id
        {
            return Some((al.plot_box, al.x_bounds, tx.bounds));
        }
        if let Some(ty) = al.twin_y.as_deref()
            && ty.axes_id == target_id
        {
            return Some((al.plot_box, ty.bounds, al.y_bounds));
        }
        for twin in &al.extra_twins {
            if twin.axes_id == target_id {
                return match twin.kind.unwrap_or(plotato_core::TwinKind::TwinX) {
                    plotato_core::TwinKind::TwinX => Some((al.plot_box, al.x_bounds, twin.bounds)),
                    plotato_core::TwinKind::TwinY => Some((al.plot_box, twin.bounds, al.y_bounds)),
                };
            }
        }
        for panel in &al.panels {
            if let Some(found) =
                find_axes_layout_geom_py(std::slice::from_ref(panel.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
        for inset in &al.insets {
            if let Some(found) =
                find_axes_layout_geom_py(std::slice::from_ref(inset.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
    }
    None
}
