use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_stats_layer(
    ax: &mut AxesSpec,
    table: &Table,
    row_indices: &[usize],
    layer: &LayerSpec,
    aes: &Aes,
    layer_idx: usize,
    base_zorder: i32,
    scales: &ResolvedScales,
    theme: &Theme,
) -> Result<Option<LegendSwatchKind>, GrammarError> {
    match &layer.geom {
        GeomSpec::Hist {
            bins,
            density,
            cumulative,
            alpha,
            color,
            edgecolor,
        } => {
            let val_name =
                aes.x
                    .as_deref()
                    .or(aes.y.as_deref())
                    .ok_or(GrammarError::MissingAesthetic {
                        aes: "x",
                        geom: "hist",
                    })?;
            let val_col = table.require_column(val_name)?;
            let global_range = val_col.finite_bounds();
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let edge = parse_opt_color(edgecolor.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.75);

            if !row_indices.is_empty() {
                let groups = partition_color_groups(table, row_indices, &scales.color_mode)?;
                let eff_bins = if *bins > 0 {
                    *bins
                } else {
                    let all_vals: Vec<f64> = (0..table.nrows())
                        .filter_map(|r| val_col.get_f64(r))
                        .collect();
                    let h = compute_histogram(&all_vals, 0, global_range, false, false);
                    h.counts.len().max(1)
                };
                for (g_idx, (hue_lvl, grp_rows)) in groups.iter().enumerate() {
                    let c = fixed_color.unwrap_or_else(|| {
                        hue_lvl
                            .as_deref()
                            .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                            .unwrap_or_else(|| theme.cycle.color_at(layer_idx + g_idx))
                    });
                    let vals: Vec<f64> = grp_rows
                        .iter()
                        .filter_map(|&r| val_col.get_f64(r))
                        .collect();
                    if vals.is_empty() {
                        continue;
                    }
                    ax.series.push(SeriesSpec::Histogram {
                        values: vals,
                        bins: eff_bins,
                        range: global_range,
                        density: *density,
                        cumulative: *cumulative,
                        horizontal: false,
                        color: c,
                        edgecolor: edge.or(Some(theme.axes_facecolor)),
                        alpha: alpha_val,
                        label: None,
                        hatch: HatchPattern::None,
                        zorder: base_zorder,
                    });
                }
            }

            Ok(Some(LegendSwatchKind::Patch))
        }
        GeomSpec::Box {
            width,
            show_fliers,
            show_means,
            alpha,
            color,
        } => {
            let y_name = require_aes(aes.y.as_deref(), "y", "box")?;
            let y_col = table.require_column(y_name)?;
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.8);

            if !row_indices.is_empty() {
                let cats: Vec<String> = match (&scales.x_categories, aes.x.as_deref()) {
                    (Some(c), _) => c.clone(),
                    (None, Some(xn)) => table.require_column(xn)?.unique_categories(),
                    (None, None) => vec![y_name.to_string()],
                };
                let x_col = aes.x.as_deref().and_then(|n| table.column(n));

                if let ColorMode::Categorical {
                    col: c_name,
                    levels,
                    map,
                } = &scales.color_mode
                {
                    let c_col = table.require_column(c_name)?;
                    let mut per_hue_storage: Vec<Vec<Vec<f64>>> =
                        vec![vec![Vec::new(); cats.len()]; levels.len()];
                    let cat_idx: HashMap<&str, usize> = cats
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.as_str(), i))
                        .collect();
                    let hue_idx: HashMap<&str, usize> = levels
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.as_str(), i))
                        .collect();
                    for &r in row_indices {
                        let Some(yv) = y_col.get_f64(r) else {
                            continue;
                        };
                        let ci = match x_col {
                            Some(xc) => {
                                let Some(cat) = xc.get_category(r) else {
                                    continue;
                                };
                                let Some(&i) = cat_idx.get(cat.as_str()) else {
                                    continue;
                                };
                                i
                            }
                            None => 0,
                        };
                        let Some(hcat) = c_col.get_category(r) else {
                            continue;
                        };
                        if let Some(&hi) = hue_idx.get(hcat.as_str()) {
                            per_hue_storage[hi][ci].push(yv);
                        }
                    }
                    let cat_refs: Vec<&str> = cats.iter().map(|s| s.as_str()).collect();
                    let slice_vecs: Vec<Vec<&[f64]>> = per_hue_storage
                        .iter()
                        .map(|h| h.iter().map(|v| v.as_slice()).collect())
                        .collect();
                    let hue_groups: Vec<(&str, &[&[f64]])> = levels
                        .iter()
                        .zip(slice_vecs.iter())
                        .map(|(lvl, sv)| (lvl.as_str(), sv.as_slice()))
                        .collect();
                    let colors: Vec<Color> = levels
                        .iter()
                        .enumerate()
                        .map(|(i, lvl)| {
                            fixed_color
                                .or_else(|| map.get(lvl).copied())
                                .unwrap_or_else(|| theme.cycle.color_at(i))
                        })
                        .collect();
                    let cfg = GroupedBoxConfig {
                        group_width: width.unwrap_or(0.78),
                        show_fliers: *show_fliers,
                        show_means: *show_means,
                        alpha: alpha_val,
                        colors: Some(colors),
                        ..GroupedBoxConfig::default()
                    };
                    apply_grouped_boxplot(ax, &cat_refs, &hue_groups, &cfg, theme);
                } else {
                    let cat_idx: HashMap<&str, usize> = cats
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.as_str(), i))
                        .collect();
                    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); cats.len()];
                    for &r in row_indices {
                        let Some(yv) = y_col.get_f64(r) else {
                            continue;
                        };
                        let ci = match x_col {
                            Some(xc) => {
                                let Some(cat) = xc.get_category(r) else {
                                    continue;
                                };
                                let Some(&i) = cat_idx.get(cat.as_str()) else {
                                    continue;
                                };
                                i
                            }
                            None => 0,
                        };
                        buckets[ci].push(yv);
                    }
                    let groups: Vec<BoxGroupData> = cats
                        .iter()
                        .zip(buckets)
                        .map(|(label, values)| BoxGroupData {
                            label: Some(label.clone()),
                            values,
                        })
                        .collect();
                    let positions: Vec<f64> = (0..cats.len()).map(|i| i as f64).collect();
                    ax.config.xticks = Some(positions.clone());
                    ax.config.xticklabels = Some(cats);
                    ax.series.push(SeriesSpec::BoxPlot {
                        groups,
                        positions,
                        width: width.unwrap_or(0.55),
                        horizontal: false,
                        show_fliers: *show_fliers,
                        show_means: *show_means,
                        color: fixed_color.unwrap_or_else(|| theme.cycle.color_at(layer_idx)),
                        edgecolor: theme.axes_edgecolor,
                        alpha: alpha_val,
                        label: None,
                        hatch: HatchPattern::None,
                        zorder: base_zorder,
                    });
                }
            }

            Ok(Some(LegendSwatchKind::Patch))
        }
        GeomSpec::Violin {
            width,
            show_box,
            show_median,
            alpha,
            color,
        } => {
            let y_name = require_aes(aes.y.as_deref(), "y", "violin")?;
            let y_col = table.require_column(y_name)?;
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let alpha_val = alpha.unwrap_or(0.75);

            if !row_indices.is_empty() {
                let cats: Vec<String> = match (&scales.x_categories, aes.x.as_deref()) {
                    (Some(c), _) => c.clone(),
                    (None, Some(xn)) => table.require_column(xn)?.unique_categories(),
                    (None, None) => vec![y_name.to_string()],
                };
                let x_col = aes.x.as_deref().and_then(|n| table.column(n));

                if let ColorMode::Categorical {
                    col: c_name,
                    levels,
                    map,
                } = &scales.color_mode
                {
                    let c_col = table.require_column(c_name)?;
                    let mut per_hue_storage: Vec<Vec<Vec<f64>>> =
                        vec![vec![Vec::new(); cats.len()]; levels.len()];
                    let cat_idx: HashMap<&str, usize> = cats
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.as_str(), i))
                        .collect();
                    let hue_idx: HashMap<&str, usize> = levels
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.as_str(), i))
                        .collect();
                    for &r in row_indices {
                        let Some(yv) = y_col.get_f64(r) else {
                            continue;
                        };
                        let ci = match x_col {
                            Some(xc) => {
                                let Some(cat) = xc.get_category(r) else {
                                    continue;
                                };
                                let Some(&i) = cat_idx.get(cat.as_str()) else {
                                    continue;
                                };
                                i
                            }
                            None => 0,
                        };
                        let Some(hcat) = c_col.get_category(r) else {
                            continue;
                        };
                        if let Some(&hi) = hue_idx.get(hcat.as_str()) {
                            per_hue_storage[hi][ci].push(yv);
                        }
                    }
                    let cat_refs: Vec<&str> = cats.iter().map(|s| s.as_str()).collect();
                    let slice_vecs: Vec<Vec<&[f64]>> = per_hue_storage
                        .iter()
                        .map(|h| h.iter().map(|v| v.as_slice()).collect())
                        .collect();
                    let hue_groups: Vec<(&str, &[&[f64]])> = levels
                        .iter()
                        .zip(slice_vecs.iter())
                        .map(|(lvl, sv)| (lvl.as_str(), sv.as_slice()))
                        .collect();
                    let colors: Vec<Color> = levels
                        .iter()
                        .enumerate()
                        .map(|(i, lvl)| {
                            fixed_color
                                .or_else(|| map.get(lvl).copied())
                                .unwrap_or_else(|| theme.cycle.color_at(i))
                        })
                        .collect();
                    let cfg = GroupedViolinConfig {
                        group_width: width.unwrap_or(0.8),
                        show_box: *show_box,
                        show_median: *show_median,
                        alpha: alpha_val,
                        colors: Some(colors),
                        ..GroupedViolinConfig::default()
                    };
                    apply_grouped_violin(ax, &cat_refs, &hue_groups, &cfg, theme);
                } else {
                    let cat_idx: HashMap<&str, usize> = cats
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (s.as_str(), i))
                        .collect();
                    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); cats.len()];
                    for &r in row_indices {
                        let Some(yv) = y_col.get_f64(r) else {
                            continue;
                        };
                        let ci = match x_col {
                            Some(xc) => {
                                let Some(cat) = xc.get_category(r) else {
                                    continue;
                                };
                                let Some(&i) = cat_idx.get(cat.as_str()) else {
                                    continue;
                                };
                                i
                            }
                            None => 0,
                        };
                        buckets[ci].push(yv);
                    }
                    let groups: Vec<ViolinGroupData> = cats
                        .iter()
                        .zip(buckets)
                        .map(|(label, values)| ViolinGroupData {
                            label: Some(label.clone()),
                            values,
                        })
                        .collect();
                    let positions: Vec<f64> = (0..cats.len()).map(|i| i as f64).collect();
                    ax.config.xticks = Some(positions.clone());
                    ax.config.xticklabels = Some(cats);
                    ax.series.push(SeriesSpec::ViolinPlot {
                        groups,
                        positions,
                        width: width.unwrap_or(0.7),
                        horizontal: false,
                        side: ViolinSide::Both,
                        show_box: *show_box,
                        show_median: *show_median,
                        color: fixed_color.unwrap_or_else(|| theme.cycle.color_at(layer_idx)),
                        edgecolor: theme.axes_edgecolor,
                        alpha: alpha_val,
                        label: None,
                        zorder: base_zorder,
                    });
                }
            }

            Ok(Some(LegendSwatchKind::Patch))
        }
        GeomSpec::Smooth {
            method,
            se,
            linewidth,
            alpha,
            color,
        } => {
            let x_name = require_aes(aes.x.as_deref(), "x", "smooth")?;
            let y_name = require_aes(aes.y.as_deref(), "y", "smooth")?;
            let x_col = table.require_column(x_name)?;
            let y_col = table.require_column(y_name)?;
            let lw = linewidth.unwrap_or(theme.line_width * 1.15);
            let fixed_color = parse_opt_color(color.as_deref(), theme);
            let band_alpha = alpha.unwrap_or(0.2);

            if !row_indices.is_empty() {
                let groups = partition_color_groups(table, row_indices, &scales.color_mode)?;
                for (g_idx, (hue_lvl, grp_rows)) in groups.iter().enumerate() {
                    let c = fixed_color.unwrap_or_else(|| {
                        hue_lvl
                            .as_deref()
                            .and_then(|lvl| lookup_cat_color(&scales.color_mode, lvl))
                            .unwrap_or_else(|| theme.cycle.color_at(layer_idx + g_idx))
                    });
                    let mut xs = Vec::with_capacity(grp_rows.len());
                    let mut ys = Vec::with_capacity(grp_rows.len());
                    for &r in grp_rows {
                        if let (Some(xv), Some(yv)) =
                            (read_x_val(x_col, r, scales), read_y_val(y_col, r, scales))
                        {
                            xs.push(xv);
                            ys.push(yv);
                        }
                    }
                    if let Some(res) = compute_smooth(&xs, &ys, method, *se) {
                        if let (Some(lo), Some(hi)) = (res.ymin, res.ymax) {
                            ax.series.push(SeriesSpec::FillBetween {
                                x: res.x.clone(),
                                y1: lo,
                                y2: hi,
                                color: c,
                                alpha: band_alpha,
                                edgecolor: None,
                                edgewidth: 0.0,
                                label: None,
                                hatch: HatchPattern::None,
                                zorder: base_zorder,
                            });
                        }
                        ax.series.push(SeriesSpec::Line {
                            x: res.x,
                            y: res.y,
                            label: None,
                            color: c,
                            linewidth: lw,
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

            Ok(Some(LegendSwatchKind::Line {
                linewidth: lw,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
            }))
        }
        _ => unreachable!("compile_stats_layer only handles Hist/Box/Violin/Smooth"),
    }
}
