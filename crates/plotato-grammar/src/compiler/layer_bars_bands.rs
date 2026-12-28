use super::*;

pub(super) fn compile_bars_bands_layer(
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
        shared_groups: _,
    } = *ctx;
    match &layer.geom {
        GeomSpec::Bar {
            width,
            position,
            horizontal,
            alpha,
            color,
            edgecolor,
        } => {
            let x_name = require_aes(aes.x.as_deref(), "x", "bar")?;
            let x_col = table.require_column(x_name)?;
            let y_col = match aes.y.as_deref() {
                Some(yn) => Some(table.require_column(yn)?),
                None => None,
            };
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let edge = parse_opt_color(edgecolor.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.88);
            let base_width = width.unwrap_or(0.75);

            if !row_indices.is_empty() {
                let groups = partition_color_groups(table, row_indices, &scales.color_mode)?;
                let n_groups = groups.len().max(1);
                let eff_pos = if n_groups > 1 && *position == Position::Identity {
                    Position::Dodge
                } else {
                    *position
                };

                // Aggregate heights by x position per group.
                let mut stack_acc: HashMap<i64, f64> = HashMap::new();
                for (g_idx, (hue_lvl, grp_rows)) in groups.iter().enumerate() {
                    let c = fixed_color.unwrap_or_else(|| {
                        hue_lvl
                            .as_deref()
                            .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                            .unwrap_or_else(|| theme.cycle.color_at(layer_idx + g_idx))
                    });

                    // Preserve deterministic x order.
                    let mut x_order: Vec<(i64, f64)> = Vec::new();
                    let mut sums: HashMap<i64, f64> = HashMap::new();
                    for &r in grp_rows {
                        let Some(xv) = read_x_val(x_col, r, scales) else {
                            continue;
                        };
                        let key = (xv * 1e6).round() as i64;
                        let h = match y_col {
                            Some(yc) => {
                                let Some(yv) = read_y_val(yc, r, scales) else {
                                    continue;
                                };
                                yv
                            }
                            None => 1.0,
                        };
                        if !sums.contains_key(&key) {
                            x_order.push((key, xv));
                        }
                        *sums.entry(key).or_insert(0.0) += h;
                    }

                    if x_order.is_empty() {
                        continue;
                    }

                    let mut positions = Vec::with_capacity(x_order.len());
                    let mut heights = Vec::with_capacity(x_order.len());
                    let mut bottoms = Vec::with_capacity(x_order.len());
                    let bar_w = match eff_pos {
                        Position::Dodge if n_groups > 1 => base_width / n_groups as f64,
                        _ => base_width,
                    };
                    let offset = match eff_pos {
                        Position::Dodge if n_groups > 1 => {
                            (g_idx as f64 - 0.5 * (n_groups as f64 - 1.0)) * bar_w
                        }
                        _ => 0.0,
                    };

                    for (key, xv) in x_order {
                        let h = sums[&key];
                        positions.push(xv + offset);
                        heights.push(h);
                        if eff_pos == Position::Stack {
                            let b = *stack_acc.get(&key).unwrap_or(&0.0);
                            bottoms.push(b);
                            stack_acc.insert(key, b + h);
                        }
                    }

                    ax.series.push(SeriesSpec::Bar {
                        positions,
                        heights,
                        bottoms: if eff_pos == Position::Stack {
                            Some(bottoms)
                        } else {
                            None
                        },
                        width: bar_w,
                        horizontal: *horizontal,
                        color: c,
                        edgecolor: edge,
                        edgewidth: if edge.is_some() { 0.6 } else { 0.0 },
                        alpha: alpha_val,
                        label: None,
                        category_labels: None,
                        hatch: HatchPattern::None,
                        zorder: base_zorder,
                    });
                }
            }

            Ok(Some(LegendSwatchKind::Patch))
        }
        GeomSpec::Area {
            position,
            alpha,
            color,
            outline,
        } => {
            let x_name = require_aes(aes.x.as_deref(), "x", "area")?;
            let y_name = require_aes(aes.y.as_deref(), "y", "area")?;
            let x_col = table.require_column(x_name)?;
            let y_col = table.require_column(y_name)?;
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.35);

            if !row_indices.is_empty() {
                let groups = partition_color_groups(table, row_indices, &scales.color_mode)?;
                let mut prev_top: HashMap<i64, f64> = HashMap::new();
                for (g_idx, (hue_lvl, grp_rows)) in groups.iter().enumerate() {
                    let c = fixed_color.unwrap_or_else(|| {
                        hue_lvl
                            .as_deref()
                            .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                            .unwrap_or_else(|| theme.cycle.color_at(layer_idx + g_idx))
                    });
                    let mut pts: Vec<(f64, f64)> = grp_rows
                        .iter()
                        .filter_map(|&r| {
                            Some((read_x_val(x_col, r, scales)?, read_y_val(y_col, r, scales)?))
                        })
                        .collect();
                    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if pts.len() < 2 {
                        continue;
                    }
                    let mut xs = Vec::with_capacity(pts.len());
                    let mut y1 = Vec::with_capacity(pts.len());
                    let mut y2 = Vec::with_capacity(pts.len());
                    for (xv, yv) in pts {
                        let key = (xv * 1e6).round() as i64;
                        let base = if *position == Position::Stack {
                            *prev_top.get(&key).unwrap_or(&0.0)
                        } else {
                            0.0
                        };
                        let top = base + yv;
                        if *position == Position::Stack {
                            prev_top.insert(key, top);
                        }
                        xs.push(xv);
                        y1.push(base);
                        y2.push(top);
                    }
                    ax.series.push(SeriesSpec::FillBetween {
                        x: xs.clone(),
                        y1,
                        y2: y2.clone(),
                        color: c,
                        alpha: alpha_val,
                        edgecolor: None,
                        edgewidth: 0.0,
                        label: None,
                        hatch: HatchPattern::None,
                        zorder: base_zorder,
                    });
                    if *outline {
                        ax.series.push(SeriesSpec::Line {
                            x: xs,
                            y: y2,
                            label: None,
                            color: c,
                            linewidth: theme.line_width,
                            linestyle: LineStyle::Solid,
                            dash_pattern: None,
                            dash_offset: None,
                            capstyle: None,
                            marker: MarkerShape::None,
                            markersize: 0.0,
                            markerfacecolor: None,
                            markeredgecolor: None,
                            markeredgewidth: None,
                            alpha: 1.0,
                            step: StepMode::None,
                            zorder: base_zorder + 1,
                            bounds_override: None,
                            exclude_from_bounds: false,
                        });
                    }
                }
            }

            Ok(Some(LegendSwatchKind::Patch))
        }
        GeomSpec::Ribbon {
            alpha,
            color,
            edgecolor,
        } => {
            let x_name = require_aes(aes.x.as_deref(), "x", "ribbon")?;
            let ymin_name = require_aes(aes.ymin.as_deref(), "ymin", "ribbon")?;
            let ymax_name = require_aes(aes.ymax.as_deref(), "ymax", "ribbon")?;
            let x_col = table.require_column(x_name)?;
            let ymin_col = table.require_column(ymin_name)?;
            let ymax_col = table.require_column(ymax_name)?;
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let edge = parse_opt_color(edgecolor.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.28);

            if !row_indices.is_empty() {
                let groups = partition_color_groups(table, row_indices, &scales.color_mode)?;
                for (g_idx, (hue_lvl, grp_rows)) in groups.iter().enumerate() {
                    let c = fixed_color.unwrap_or_else(|| {
                        hue_lvl
                            .as_deref()
                            .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                            .unwrap_or_else(|| theme.cycle.color_at(layer_idx + g_idx))
                    });
                    let mut pts: Vec<(f64, f64, f64)> = grp_rows
                        .iter()
                        .filter_map(|&r| {
                            Some((
                                read_x_val(x_col, r, scales)?,
                                ymin_col.get_f64(r)?,
                                ymax_col.get_f64(r)?,
                            ))
                        })
                        .collect();
                    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if pts.len() < 2 {
                        continue;
                    }
                    let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
                    let y1: Vec<f64> = pts.iter().map(|p| p.1).collect();
                    let y2: Vec<f64> = pts.iter().map(|p| p.2).collect();
                    ax.series.push(SeriesSpec::FillBetween {
                        x: xs,
                        y1,
                        y2,
                        color: c,
                        alpha: alpha_val,
                        edgecolor: edge,
                        edgewidth: if edge.is_some() { 0.6 } else { 0.0 },
                        label: None,
                        hatch: HatchPattern::None,
                        zorder: base_zorder,
                    });
                }
            }

            Ok(Some(LegendSwatchKind::Patch))
        }
        _ => unreachable!("compile_bars_bands_layer only handles Bar/Area/Ribbon"),
    }
}
