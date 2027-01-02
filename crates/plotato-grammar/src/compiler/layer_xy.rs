use super::*;

pub(super) fn compile_xy_layer(
    ax: &mut AxesSpec,
    ctx: &LayerCompileCtx<'_>,
) -> Result<Option<LegendSwatchKind>, GrammarError> {
    let LayerCompileCtx {
        table,
        row_indices,
        layer,
        aes,
        layer_idx,
        base_zorder,
        scales,
        theme,
        shared_groups,
    } = *ctx;
    match &layer.geom {
        GeomSpec::HLine {
            yintercept,
            color,
            linewidth,
            linestyle,
            alpha,
        } => {
            if !yintercept.is_finite() {
                return Err(GrammarError::InvalidSpec(format!(
                    "geom_hline yintercept must be finite, got {yintercept}"
                )));
            }
            let c = parse_opt_color(color.as_deref(), theme).unwrap_or(theme.axes_edgecolor);
            let lw = linewidth.unwrap_or(1.1);
            let ls = parse_opt_linestyle(linestyle.as_deref()).unwrap_or(LineStyle::Dashed);
            ax.patches.push(PatchSpec::HLine {
                y: *yintercept,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: c,
                linewidth: lw,
                linestyle: ls,
                alpha: alpha.unwrap_or(0.85),
                label: layer.label.clone(),
                zorder: Some(base_zorder),
                dash_pattern: None,
                dash_offset: None,
            });
            Ok(Some(LegendSwatchKind::Line {
                linewidth: lw,
                linestyle: ls,
                marker: MarkerShape::None,
            }))
        }
        GeomSpec::VLine {
            xintercept,
            color,
            linewidth,
            linestyle,
            alpha,
        } => {
            if !xintercept.is_finite() {
                return Err(GrammarError::InvalidSpec(format!(
                    "geom_vline xintercept must be finite, got {xintercept}"
                )));
            }
            let c = parse_opt_color(color.as_deref(), theme).unwrap_or(theme.axes_edgecolor);
            let lw = linewidth.unwrap_or(1.1);
            let ls = parse_opt_linestyle(linestyle.as_deref()).unwrap_or(LineStyle::Dashed);
            ax.patches.push(PatchSpec::VLine {
                x: *xintercept,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: c,
                linewidth: lw,
                linestyle: ls,
                alpha: alpha.unwrap_or(0.85),
                label: layer.label.clone(),
                zorder: Some(base_zorder),
                dash_pattern: None,
                dash_offset: None,
            });
            Ok(Some(LegendSwatchKind::Line {
                linewidth: lw,
                linestyle: ls,
                marker: MarkerShape::None,
            }))
        }
        GeomSpec::Point {
            size,
            marker,
            alpha,
            color,
            edgecolor,
        } => {
            let x_name = require_aes(aes.x.as_deref(), "x", "point")?;
            let y_name = require_aes(aes.y.as_deref(), "y", "point")?;
            let x_col = table.require_column(x_name)?;
            let y_col = table.require_column(y_name)?;
            let fixed_marker = parse_opt_marker(marker.as_deref()).unwrap_or(MarkerShape::Circle);
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let edge = parse_opt_color(edgecolor.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.85);
            let default_size = size.unwrap_or(36.0);

            let size_col = scales.size_col.as_deref().and_then(|n| table.column(n));
            let has_size_scale = size_col.is_some() && scales.size_bounds.is_some();

            if !row_indices.is_empty() {
                match (&scales.color_mode, &scales.shape_col) {
                    (
                        ColorMode::Continuous {
                            col: c_name,
                            colormap,
                            vmin,
                            vmax,
                        },
                        None,
                    ) => {
                        let c_col = table.require_column(c_name)?;
                        let mut xs = Vec::with_capacity(row_indices.len());
                        let mut ys = Vec::with_capacity(row_indices.len());
                        let mut cs = Vec::with_capacity(row_indices.len());
                        let mut szs = if has_size_scale {
                            Vec::with_capacity(row_indices.len())
                        } else {
                            vec![default_size]
                        };
                        for &r in row_indices {
                            if let (Some(xv), Some(yv)) =
                                (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                            {
                                xs.push(xv);
                                ys.push(yv);
                                cs.push(c_col.get_f64_or_nan(r));
                                if has_size_scale {
                                    szs.push(read_size_from_col(size_col, r, default_size, scales));
                                }
                            }
                        }
                        if !xs.is_empty() {
                            ax.series.push(SeriesSpec::Scatter {
                                x: xs,
                                y: ys,
                                sizes: szs,
                                color: fixed_color
                                    .unwrap_or_else(|| theme.cycle.color_at(layer_idx)),
                                c_values: Some(cs),
                                colormap: Some(colormap.clone()),
                                vmin: Some(*vmin),
                                vmax: Some(*vmax),
                                marker: fixed_marker,
                                edgecolor: edge,
                                edgewidth: if edge.is_some() { 0.6 } else { 0.0 },
                                alpha: alpha_val,
                                label: layer.label.clone(),
                                zorder: base_zorder,
                                source_len: None,
                                source_indices: None,
                            });
                        }
                    }
                    (
                        ColorMode::Continuous {
                            col: c_name,
                            colormap,
                            vmin,
                            vmax,
                        },
                        Some(s_name),
                    ) => {
                        let c_col = table.require_column(c_name)?;
                        let s_col = table.require_column(s_name)?;
                        let n_shapes = scales.shape_levels.len();
                        let shape_lookup = CategoryLookup::from_levels(&scales.shape_levels);
                        let est = (row_indices.len() / n_shapes.max(1)).saturating_add(16);
                        let mut xs_b: Vec<Vec<f64>> =
                            (0..n_shapes).map(|_| Vec::with_capacity(est)).collect();
                        let mut ys_b: Vec<Vec<f64>> =
                            (0..n_shapes).map(|_| Vec::with_capacity(est)).collect();
                        let mut cs_b: Vec<Vec<f64>> =
                            (0..n_shapes).map(|_| Vec::with_capacity(est)).collect();
                        let mut sz_b: Vec<Vec<f64>> = (0..n_shapes)
                            .map(|_| {
                                if has_size_scale {
                                    Vec::with_capacity(est)
                                } else {
                                    vec![default_size]
                                }
                            })
                            .collect();
                        for &r in row_indices {
                            let Some(scat) = s_col.get_category_cow(r) else {
                                continue;
                            };
                            let Some(si) = shape_lookup.get(scat.as_ref()) else {
                                continue;
                            };
                            if let (Some(xv), Some(yv)) =
                                (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                            {
                                xs_b[si].push(xv);
                                ys_b[si].push(yv);
                                cs_b[si].push(c_col.get_f64_or_nan(r));
                                if has_size_scale {
                                    sz_b[si].push(read_size_from_col(
                                        size_col,
                                        r,
                                        default_size,
                                        scales,
                                    ));
                                }
                            }
                        }
                        for (si, shape_lvl) in scales.shape_levels.iter().enumerate() {
                            if xs_b[si].is_empty() {
                                continue;
                            }
                            let mk = *scales.shape_map.get(shape_lvl).unwrap_or(&fixed_marker);
                            ax.series.push(SeriesSpec::Scatter {
                                x: std::mem::take(&mut xs_b[si]),
                                y: std::mem::take(&mut ys_b[si]),
                                sizes: std::mem::take(&mut sz_b[si]),
                                color: fixed_color
                                    .unwrap_or_else(|| theme.cycle.color_at(layer_idx)),
                                c_values: Some(std::mem::take(&mut cs_b[si])),
                                colormap: Some(colormap.clone()),
                                vmin: Some(*vmin),
                                vmax: Some(*vmax),
                                marker: mk,
                                edgecolor: edge,
                                edgewidth: if edge.is_some() { 0.6 } else { 0.0 },
                                alpha: alpha_val,
                                label: None,
                                zorder: base_zorder,
                                source_len: None,
                                source_indices: None,
                            });
                        }
                    }
                    _ => {
                        let owned_groups;
                        let groups: &[GroupPartition] = if let Some(pre) = shared_groups {
                            pre
                        } else {
                            owned_groups = partition_color_shape_groups(
                                table,
                                row_indices,
                                &scales.color_mode,
                                scales.shape_col.as_deref(),
                                aes.group.as_deref(),
                            )?;
                            &owned_groups
                        };
                        let xy_f64 =
                            match (&scales.x_categories, &scales.y_categories, x_col, y_col) {
                                (None, None, Column::Float64(xs), Column::Float64(ys)) => {
                                    Some((xs.as_ref(), ys.as_ref()))
                                }
                                _ => None,
                            };
                        for grp in groups {
                            let c = fixed_color.unwrap_or_else(|| {
                                grp.color_level
                                    .as_deref()
                                    .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                                    .unwrap_or_else(|| theme.cycle.color_at(layer_idx))
                            });
                            let mk = grp
                                .shape_level
                                .as_deref()
                                .and_then(|lvl| scales.shape_map.get(lvl).copied())
                                .unwrap_or(fixed_marker);
                            let mut xs = Vec::with_capacity(grp.rows.len());
                            let mut ys = Vec::with_capacity(grp.rows.len());
                            let mut szs = if has_size_scale {
                                Vec::with_capacity(grp.rows.len())
                            } else {
                                vec![default_size]
                            };
                            if let Some((x_s, y_s)) = xy_f64
                                && !has_size_scale
                            {
                                for &r in &grp.rows {
                                    let xv = x_s[r];
                                    let yv = y_s[r];
                                    if xv.is_finite() && yv.is_finite() {
                                        xs.push(xv);
                                        ys.push(yv);
                                    }
                                }
                            } else {
                                for &r in &grp.rows {
                                    if let (Some(xv), Some(yv)) =
                                        (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                                    {
                                        xs.push(xv);
                                        ys.push(yv);
                                        if has_size_scale {
                                            szs.push(read_size_from_col(
                                                size_col,
                                                r,
                                                default_size,
                                                scales,
                                            ));
                                        }
                                    }
                                }
                            }
                            if !xs.is_empty() {
                                ax.series.push(SeriesSpec::Scatter {
                                    x: xs,
                                    y: ys,
                                    sizes: szs,
                                    color: c,
                                    c_values: None,
                                    colormap: None,
                                    vmin: None,
                                    vmax: None,
                                    marker: mk,
                                    edgecolor: edge,
                                    edgewidth: if edge.is_some() { 0.6 } else { 0.0 },
                                    alpha: alpha_val,
                                    label: None,
                                    zorder: base_zorder,
                                    source_len: None,
                                    source_indices: None,
                                });
                            }
                        }
                    }
                }

                // Point text labels when `aes.label` is specified.
                if let Some(ref lbl_col_name) = aes.label {
                    let lbl_col = table.require_column(lbl_col_name)?;
                    for &r in row_indices {
                        if let (Some(xv), Some(yv), Some(text)) = (
                            read_x_val(x_col, r, scales),
                            read_y_val(y_col, r, scales),
                            lbl_col.get_category(r),
                        ) {
                            ax.annotations.push(AnnotationSpec {
                                text,
                                x: xv,
                                y: yv,
                                color: Some(theme.label_color),
                                font_size: Some((theme.font_size * 0.85).max(6.5)),
                                align: TextAlign::Left,
                                valign: TextVAlign::Bottom,
                                font_weight: FontWeight::Normal,
                                italic: false,
                                linespacing: None,
                                in_axes_fraction: false,
                                rotation_deg: 0.0,
                                border_color: None,
                                border_width: 0.0,
                                bbox_facecolor: None,
                                bbox_edgecolor: None,
                                bbox_pad: 0.0,
                                bbox_radius_pt: None,
                                bbox_linewidth: None,
                                clip_on: None,
                                font_family: None,
                            });
                        }
                    }
                }
            }

            Ok(Some(LegendSwatchKind::Marker {
                marker: fixed_marker,
            }))
        }
        GeomSpec::Line {
            linewidth,
            linestyle,
            marker,
            alpha,
            color,
            sort_x,
        } => {
            let x_name = require_aes(aes.x.as_deref(), "x", "line")?;
            let y_name = require_aes(aes.y.as_deref(), "y", "line")?;
            let x_col = table.require_column(x_name)?;
            let y_col = table.require_column(y_name)?;
            let lw = linewidth.unwrap_or(theme.line_width);
            let ls = parse_opt_linestyle(linestyle.as_deref()).unwrap_or(LineStyle::Solid);
            let mk = parse_opt_marker(marker.as_deref()).unwrap_or(MarkerShape::None);
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(1.0);

            if !row_indices.is_empty() {
                let owned_groups;
                let groups: &[GroupPartition] = if let Some(pre) = shared_groups {
                    pre
                } else {
                    owned_groups = partition_color_shape_groups(
                        table,
                        row_indices,
                        &scales.color_mode,
                        scales.shape_col.as_deref(),
                        aes.group.as_deref(),
                    )?;
                    &owned_groups
                };
                let xy_f64 = match (&scales.x_categories, &scales.y_categories, x_col, y_col) {
                    (None, None, Column::Float64(xs), Column::Float64(ys)) => {
                        Some((xs.as_ref(), ys.as_ref()))
                    }
                    _ => None,
                };
                for grp in groups {
                    let c = fixed_color.unwrap_or_else(|| {
                        grp.color_level
                            .as_deref()
                            .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                            .unwrap_or_else(|| theme.cycle.color_at(layer_idx))
                    });
                    let grp_mk = grp
                        .shape_level
                        .as_deref()
                        .and_then(|lvl| scales.shape_map.get(lvl).copied())
                        .unwrap_or(mk);
                    let (xs, ys) = if *sort_x {
                        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(grp.rows.len());
                        if let Some((x_s, y_s)) = xy_f64 {
                            for &r in &grp.rows {
                                let xv = x_s[r];
                                let yv = y_s[r];
                                if xv.is_finite() && yv.is_finite() {
                                    pts.push((xv, yv));
                                }
                            }
                        } else {
                            for &r in &grp.rows {
                                if let (Some(xv), Some(yv)) =
                                    (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                                {
                                    pts.push((xv, yv));
                                }
                            }
                        }
                        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let mut xs = Vec::with_capacity(pts.len());
                        let mut ys = Vec::with_capacity(pts.len());
                        for (xv, yv) in pts {
                            xs.push(xv);
                            ys.push(yv);
                        }
                        (xs, ys)
                    } else {
                        let mut xs = Vec::with_capacity(grp.rows.len());
                        let mut ys = Vec::with_capacity(grp.rows.len());
                        if let Some((x_s, y_s)) = xy_f64 {
                            for &r in &grp.rows {
                                let xv = x_s[r];
                                let yv = y_s[r];
                                if xv.is_finite() && yv.is_finite() {
                                    xs.push(xv);
                                    ys.push(yv);
                                }
                            }
                        } else {
                            for &r in &grp.rows {
                                if let (Some(xv), Some(yv)) =
                                    (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                                {
                                    xs.push(xv);
                                    ys.push(yv);
                                }
                            }
                        }
                        (xs, ys)
                    };
                    if !xs.is_empty() {
                        ax.series.push(SeriesSpec::Line {
                            x: xs,
                            y: ys,
                            label: None,
                            color: c,
                            linewidth: lw,
                            linestyle: ls,
                            dash_pattern: None,
                            dash_offset: None,
                            capstyle: None,
                            marker: grp_mk,
                            markersize: if grp_mk == MarkerShape::None {
                                0.0
                            } else {
                                theme.marker_size
                            },
                            markerfacecolor: None,
                            markeredgecolor: None,
                            markeredgewidth: None,
                            alpha: alpha_val,
                            step: StepMode::None,
                            zorder: base_zorder,
                            bounds_override: None,
                            exclude_from_bounds: false,
                        });
                    }
                }
            }

            Ok(Some(LegendSwatchKind::Line {
                linewidth: lw,
                linestyle: ls,
                marker: mk,
            }))
        }
        _ => unreachable!("compile_xy_layer only handles HLine/VLine/Point/Line"),
    }
}
