use super::*;

pub(super) fn resolve_theme(name: Option<&str>) -> Result<Theme, GrammarError> {
    let Some(name) = name else {
        return Ok(Theme::ultraplot());
    };
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Ok(Theme::ultraplot());
    }
    Theme::by_name(trimmed).ok_or_else(|| {
        GrammarError::InvalidSpec(format!(
            "unknown theme {trimmed:?}; expected 'ultraplot', 'dark', 'publication', or 'nature'"
        ))
    })
}

pub(super) fn to_core_scale(spec: &AxisScaleSpec) -> ScaleKind {
    match spec {
        AxisScaleSpec::Linear => ScaleKind::Linear,
        AxisScaleSpec::Log { base } => ScaleKind::Log { base: *base },
        AxisScaleSpec::Symlog {
            linthresh,
            linscale,
            base,
        } => ScaleKind::Symlog {
            linthresh: *linthresh,
            linscale: *linscale,
            base: *base,
        },
        AxisScaleSpec::Sqrt => ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        },
        AxisScaleSpec::Asinh { linear_width } => ScaleKind::Asinh {
            linear_width: *linear_width,
        },
    }
}

pub(super) fn infer_default_ylabel(spec: &GrammarSpec) -> Option<String> {
    if let Some(ref y) = spec.aes.y {
        return Some(y.clone());
    }
    for layer in &spec.layers {
        if let Some(ref aes) = layer.aes
            && let Some(ref y) = aes.y
        {
            return Some(y.clone());
        }
    }
    for layer in &spec.layers {
        match layer.geom {
            GeomSpec::Hist { density, .. } => {
                return Some(if density { "Density" } else { "Count" }.to_string());
            }
            GeomSpec::Bar { .. } => return Some("Count".to_string()),
            GeomSpec::Ribbon { .. } => {
                if let Some(ref ymax) = spec.aes.ymax {
                    return Some(ymax.clone());
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn resolve_global_scales(
    table: &Table,
    spec: &GrammarSpec,
    theme: &Theme,
) -> Result<ResolvedScales, GrammarError> {
    let color_col_name = spec.aes.color.clone().or_else(|| {
        spec.layers
            .iter()
            .find_map(|l| l.aes.as_ref().and_then(|a| a.color.clone()))
    });

    let color_mode = if let Some(col_name) = color_col_name {
        let col = table.require_column(&col_name)?;
        let cspec = spec.scales.color.as_ref();
        let is_discrete = match cspec.and_then(|c| c.discrete) {
            Some(d) => d,
            None => col.is_categorical() || should_treat_as_discrete_color(spec, col),
        };
        if is_discrete {
            let levels = resolve_ordered_levels(col, cspec.and_then(|c| c.order.as_deref()));
            let palette = resolve_categorical_palette(cspec, theme, levels.len())?;
            let mut map = HashMap::with_capacity(levels.len());
            for (i, lvl) in levels.iter().enumerate() {
                map.insert(lvl.clone(), palette[i % palette.len()]);
            }
            ColorMode::Categorical {
                col: col_name,
                levels,
                map,
            }
        } else {
            let colormap = cspec
                .and_then(|c| c.palette.clone())
                .unwrap_or_else(|| theme.cmap_sequential.clone());
            Colormap::by_name(&colormap).map_err(|e| {
                GrammarError::InvalidSpec(format!("invalid colormap {colormap:?}: {e}"))
            })?;
            let (mut vmin, mut vmax) = cspec
                .and_then(|c| c.limits)
                .or_else(|| col.finite_bounds())
                .unwrap_or((0.0, 1.0));
            if (vmax - vmin).abs() <= 1e-12 {
                vmin -= 0.5;
                vmax += 0.5;
            }
            ColorMode::Continuous {
                col: col_name,
                colormap,
                vmin,
                vmax,
            }
        }
    } else {
        ColorMode::None
    };

    let shape_col = spec.aes.shape.clone().or_else(|| {
        spec.layers
            .iter()
            .find_map(|l| l.aes.as_ref().and_then(|a| a.shape.clone()))
    });
    let mut shape_levels = Vec::new();
    let mut shape_map = HashMap::new();
    if let Some(ref scol) = shape_col {
        let col = table.require_column(scol)?;
        shape_levels = col.unique_categories();
        for (i, lvl) in shape_levels.iter().enumerate() {
            shape_map.insert(lvl.clone(), DEFAULT_SHAPES[i % DEFAULT_SHAPES.len()]);
        }
    }

    let size_col = spec.aes.size.clone().or_else(|| {
        spec.layers
            .iter()
            .find_map(|l| l.aes.as_ref().and_then(|a| a.size.clone()))
    });
    let size_bounds = if let Some(ref sz_col) = size_col {
        let col = table.require_column(sz_col)?;
        col.finite_bounds()
    } else {
        None
    };
    let size_range = spec.scales.size_range.unwrap_or((22.0, 140.0));

    let x_col_name = spec.aes.x.clone().or_else(|| {
        spec.layers
            .iter()
            .find_map(|l| l.aes.as_ref().and_then(|a| a.x.clone()))
    });
    let (x_categories, x_cat_index) = if let Some(ref xn) = x_col_name {
        let col = table.require_column(xn)?;
        if col.is_categorical() {
            let cats = col.unique_categories();
            let idx = cats
                .iter()
                .enumerate()
                .map(|(i, c)| (c.clone(), i))
                .collect();
            (Some(cats), idx)
        } else {
            (None, HashMap::new())
        }
    } else {
        (None, HashMap::new())
    };

    let y_col_name = spec.aes.y.clone().or_else(|| {
        spec.layers
            .iter()
            .find_map(|l| l.aes.as_ref().and_then(|a| a.y.clone()))
    });
    let (y_categories, y_cat_index) = if let Some(ref yn) = y_col_name {
        let col = table.require_column(yn)?;
        if col.is_categorical() {
            let cats = col.unique_categories();
            let idx = cats
                .iter()
                .enumerate()
                .map(|(i, c)| (c.clone(), i))
                .collect();
            (Some(cats), idx)
        } else {
            (None, HashMap::new())
        }
    } else {
        (None, HashMap::new())
    };

    Ok(ResolvedScales {
        color_mode,
        shape_col,
        shape_levels,
        shape_map,
        size_col,
        size_bounds,
        size_range,
        x_categories,
        x_cat_index,
        y_categories,
        y_cat_index,
    })
}

fn should_treat_as_discrete_color(spec: &GrammarSpec, col: &Column) -> bool {
    // Non-scatter geoms (line, bar, area, ribbon, hist, box, violin, smooth) group by color.
    let only_points = spec.layers.iter().all(|l| {
        matches!(
            l.geom,
            GeomSpec::Point { .. } | GeomSpec::HLine { .. } | GeomSpec::VLine { .. }
        )
    });
    if !only_points {
        return true;
    }
    matches!(col, Column::Int64 { .. }) && col.unique_categories().len() <= 8
}

pub(super) fn resolve_ordered_levels(
    col: &Column,
    explicit_order: Option<&[String]>,
) -> Vec<String> {
    if let Some(order) = explicit_order {
        return order.to_vec();
    }
    col.unique_categories()
}

fn resolve_categorical_palette(
    cspec: Option<&ColorScaleSpec>,
    theme: &Theme,
    n_levels: usize,
) -> Result<Vec<Color>, GrammarError> {
    if let Some(spec) = cspec {
        if let Some(ref explicit) = spec.colors
            && !explicit.is_empty()
        {
            let mut out = Vec::with_capacity(explicit.len());
            for c in explicit {
                let parsed = parse_color_with_cycle(c, &theme.cycle)
                    .map_err(|e| GrammarError::InvalidSpec(format!("invalid color {c:?}: {e}")))?;
                out.push(parsed);
            }
            return Ok(out);
        }
        if let Some(ref pal_name) = spec.palette {
            if let Ok(cycle) = ColorCycle::by_name(pal_name) {
                return Ok(cycle.colors);
            }
            if let Ok(cmap) = Colormap::by_name(pal_name) {
                let count = n_levels.max(2);
                return Ok((0..count)
                    .map(|i| {
                        let t = if count <= 1 {
                            0.5
                        } else {
                            0.12 + 0.76 * (i as f64 / (count - 1) as f64)
                        };
                        cmap.sample(t)
                    })
                    .collect());
            }
            return Err(GrammarError::InvalidSpec(format!(
                "unknown palette or colormap {pal_name:?}"
            )));
        }
    }
    Ok(theme.cycle.colors.clone())
}
