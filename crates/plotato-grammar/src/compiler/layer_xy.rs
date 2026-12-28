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
                        let mut szs = Vec::with_capacity(row_indices.len());
                        for &r in row_indices {
                            if let (Some(xv), Some(yv)) =
                                (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                            {
                                xs.push(xv);
                                ys.push(yv);
                                cs.push(c_col.get_f64_or_nan(r));
                                szs.push(read_size_val(table, r, default_size, scales));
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
                        for shape_lvl in &scales.shape_levels {
                            let mk = *scales.shape_map.get(shape_lvl).unwrap_or(&fixed_marker);
                            let mut xs = Vec::new();
                            let mut ys = Vec::new();
                            let mut cs = Vec::new();
                            let mut szs = Vec::new();
                            for &r in row_indices {
                                if s_col.get_category(r).as_deref() != Some(shape_lvl.as_str()) {
                                    continue;
                                }
                                if let (Some(xv), Some(yv)) =
                                    (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                                {
                                    xs.push(xv);
                                    ys.push(yv);
                                    cs.push(c_col.get_f64_or_nan(r));
                                    szs.push(read_size_val(table, r, default_size, scales));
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
                    _ => {
                        let groups = partition_color_shape_groups(
                            table,
                            row_indices,
                            &scales.color_mode,
                            scales.shape_col.as_deref(),
                            aes.group.as_deref(),
                        )?;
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
                            let mut szs = Vec::with_capacity(grp.rows.len());
                            for &r in &grp.rows {
                                if let (Some(xv), Some(yv)) =
                                    (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                                {
                                    xs.push(xv);
                                    ys.push(yv);
                                    szs.push(read_size_val(table, r, default_size, scales));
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
                let groups = partition_color_shape_groups(
                    table,
                    row_indices,
                    &scales.color_mode,
                    scales.shape_col.as_deref(),
                    aes.group.as_deref(),
                )?;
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
                    let mut pts: Vec<(f64, f64)> = grp
                        .rows
                        .iter()
                        .filter_map(|&r| {
                            Some((read_x_val(x_col, r, scales)?, read_y_val(y_col, r, scales)?))
                        })
                        .collect();
                    if *sort_x {
                        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    }
                    if !pts.is_empty() {
                        let (xs, ys): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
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
