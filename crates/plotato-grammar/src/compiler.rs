//! Compiler from declarative [`GrammarSpec`] + [`Table`] to native [`FigureSpec`].

use std::collections::{HashMap, HashSet};

use plotato_core::{
    AbcConfig, AnnotationSpec, AxesSpec, BoxGroupData, ColorbarExtend, FigureSpec, GridCell,
    GroupedBoxConfig, GroupedViolinConfig, GuideAlign, GuideSpec, GuideTarget, LegendEntry,
    LegendLocation, LegendSwatchKind, PatchSpec, ScaleKind, SeriesSpec, ShareMode, Side, StepMode,
    ViolinGroupData, ViolinSide, apply_grouped_boxplot, apply_grouped_violin, compute_histogram,
};
use plotato_style::{
    Color, ColorCycle, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign,
    TextVAlign, Theme, parse_color_with_cycle,
};

use crate::GrammarError;
use crate::spec::{
    Aes, AxisScaleSpec, ColorScaleSpec, FacetScales, FacetSpec, GeomSpec, GrammarSpec, LayerSpec,
    Position,
};
use crate::stats::compute_smooth;
use crate::table::{Column, Table};

const DEFAULT_SHAPES: &[MarkerShape] = &[
    MarkerShape::Circle,
    MarkerShape::Square,
    MarkerShape::TriangleUp,
    MarkerShape::Diamond,
    MarkerShape::TriangleDown,
    MarkerShape::Hexagon,
    MarkerShape::Star,
    MarkerShape::Plus,
    MarkerShape::Cross,
];

/// Global scale resolution across the entire table so colors, shapes, sizes,
/// and categorical axes remain directly comparable across every facet panel.
struct ResolvedScales {
    color_mode: ColorMode,
    shape_col: Option<String>,
    shape_levels: Vec<String>,
    shape_map: HashMap<String, MarkerShape>,
    size_col: Option<String>,
    size_bounds: Option<(f64, f64)>,
    size_range: (f64, f64),
    x_categories: Option<Vec<String>>,
    x_cat_index: HashMap<String, usize>,
    y_categories: Option<Vec<String>>,
    y_cat_index: HashMap<String, usize>,
}

enum ColorMode {
    None,
    Categorical {
        col: String,
        levels: Vec<String>,
        map: HashMap<String, Color>,
    },
    Continuous {
        col: String,
        colormap: String,
        vmin: f64,
        vmax: f64,
    },
}

struct FacetPanel {
    row: usize,
    col: usize,
    title: Option<String>,
    rows: Vec<usize>,
}

struct FacetLayout {
    nrows: usize,
    ncols: usize,
    share_x: ShareMode,
    share_y: ShareMode,
    top_labels: Vec<String>,
    right_labels: Vec<String>,
    panels: Vec<FacetPanel>,
}

/// Compile a declarative [`GrammarSpec`] against a columnar [`Table`] into a validated [`FigureSpec`].
pub fn compile_grammar(table: &Table, spec: &GrammarSpec) -> Result<FigureSpec, GrammarError> {
    if spec.layers.is_empty() {
        return Err(GrammarError::InvalidSpec(
            "grammar specification requires at least one geom layer".to_string(),
        ));
    }

    let theme = resolve_theme(spec.theme.name.as_deref())?;
    let scales = resolve_global_scales(table, spec, &theme)?;
    let facet_layout = resolve_facets(table, &spec.facet)?;

    let mut fig = FigureSpec::subplots(facet_layout.nrows, facet_layout.ncols);
    fig.theme = theme.clone();
    fig.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
    fig.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
    fig.grid.share_x = facet_layout.share_x;
    fig.grid.share_y = facet_layout.share_y;
    fig.grid.span_x = facet_layout.share_x != ShareMode::None;
    fig.grid.span_y = facet_layout.share_y != ShareMode::None;
    fig.grid.top_labels = facet_layout.top_labels;
    fig.grid.right_labels = facet_layout.right_labels;

    if let Some(ref_w) = spec.theme.ref_width_in {
        if !ref_w.is_finite() || ref_w <= 0.0 {
            return Err(GrammarError::InvalidSpec(format!(
                "ref_width_in must be finite and positive, got {ref_w}"
            )));
        }
        fig.grid.ref_width_in = ref_w;
    } else if facet_layout.ncols > 1 {
        fig.grid.ref_width_in = (2.8_f64).min(theme.ref_width_in);
    }

    if let Some(aspect) = spec.theme.ref_aspect {
        if !aspect.is_finite() || aspect <= 0.0 {
            return Err(GrammarError::InvalidSpec(format!(
                "ref_aspect must be finite and positive, got {aspect}"
            )));
        }
        fig.grid.ref_aspect = aspect;
    }

    if let Some((w, h)) = spec.theme.size_in {
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err(GrammarError::InvalidSpec(format!(
                "size_in must be positive finite values, got ({w}, {h})"
            )));
        }
        fig.size_in = Some((w, h));
    }

    if let Some(dpi) = spec.theme.dpi {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(GrammarError::InvalidSpec(format!(
                "dpi must be finite and positive, got {dpi}"
            )));
        }
        fig.dpi = dpi;
    }

    if let Some(ref title) = spec.labels.title {
        fig.suptitle = Some(title.clone());
    }

    if let Some(ref abc_style) = spec.theme.abc
        && !abc_style.trim().is_empty()
    {
        fig.abc = Some(AbcConfig {
            style: abc_style.clone(),
            ..AbcConfig::default()
        });
    }

    // Build exact AxesSpec entries matching the active facet panels (omitting unused trailing cells in Wrap).
    fig.axes.clear();
    let xlabel_default = spec.labels.xlabel.clone().or_else(|| spec.aes.x.clone());
    let ylabel_default = spec
        .labels
        .ylabel
        .clone()
        .or_else(|| infer_default_ylabel(spec));

    let x_scale = spec
        .scales
        .x
        .as_ref()
        .map(to_core_scale)
        .unwrap_or(ScaleKind::Linear);
    let y_scale = spec
        .scales
        .y
        .as_ref()
        .map(to_core_scale)
        .unwrap_or(ScaleKind::Linear);

    let mut legend_swatch_kind: Option<LegendSwatchKind> = None;
    let mut named_layer_entries: Vec<LegendEntry> = Vec::new();
    let mut seen_layer_labels: HashSet<String> = HashSet::new();

    for (panel_idx, panel) in facet_layout.panels.iter().enumerate() {
        let mut ax = AxesSpec::new(
            panel_idx,
            GridCell {
                row: panel.row,
                col: panel.col,
                rowspan: 1,
                colspan: 1,
            },
        );
        if let Some(ref title) = panel.title {
            ax.config.title = Some(title.clone());
        }
        if let Some(ref xl) = xlabel_default {
            ax.config.xlabel = Some(xl.clone());
        }
        if let Some(ref yl) = ylabel_default {
            ax.config.ylabel = Some(yl.clone());
        }
        ax.config.xscale = x_scale.clone();
        ax.config.yscale = y_scale.clone();
        if let Some(xlim) = spec.scales.xlim {
            ax.config.xlim = Some(xlim);
        }
        if let Some(ylim) = spec.scales.ylim {
            ax.config.ylim = Some(ylim);
        }
        if let Some(grid) = spec.theme.grid {
            ax.config.grid_x = Some(grid);
            ax.config.grid_y = Some(grid);
        }
        if let Some(ref cats) = scales.x_categories {
            ax.config.xticks = Some((0..cats.len()).map(|i| i as f64).collect());
            ax.config.xticklabels = Some(cats.clone());
        }
        if let Some(ref cats) = scales.y_categories {
            ax.config.yticks = Some((0..cats.len()).map(|i| i as f64).collect());
            ax.config.yticklabels = Some(cats.clone());
        }

        for (layer_idx, layer) in spec.layers.iter().enumerate() {
            let eff_aes = match &layer.aes {
                Some(override_aes) => spec.aes.merge(override_aes),
                None => spec.aes.clone(),
            };
            let swatch = compile_layer(
                &mut ax,
                table,
                &panel.rows,
                layer,
                &eff_aes,
                layer_idx,
                &scales,
                &theme,
            )?;
            if legend_swatch_kind.is_none()
                && let Some(sw) = swatch.clone()
            {
                legend_swatch_kind = Some(sw);
            }
            if matches!(scales.color_mode, ColorMode::None)
                && scales.shape_col.is_none()
                && let Some(ref lbl) = layer.label
                && seen_layer_labels.insert(lbl.clone())
            {
                let color = layer_fixed_color(&layer.geom, layer_idx, &theme);
                let kind = swatch.unwrap_or(LegendSwatchKind::Line {
                    linewidth: theme.line_width,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                });
                named_layer_entries.push(make_legend_entry(lbl.clone(), color, kind));
            }
        }

        fig.axes.push(ax);
    }

    // Attach unified figure-level legend or continuous colorbar.
    if spec.theme.show_legend {
        attach_unified_guides(
            &mut fig,
            spec,
            &scales,
            legend_swatch_kind,
            named_layer_entries,
        )?;
    }

    fig.validate()?;
    Ok(fig)
}

fn resolve_theme(name: Option<&str>) -> Result<Theme, GrammarError> {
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

fn to_core_scale(spec: &AxisScaleSpec) -> ScaleKind {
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

fn infer_default_ylabel(spec: &GrammarSpec) -> Option<String> {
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

fn resolve_global_scales(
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

fn resolve_ordered_levels(col: &Column, explicit_order: Option<&[String]>) -> Vec<String> {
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

fn resolve_facets(table: &Table, facet: &FacetSpec) -> Result<FacetLayout, GrammarError> {
    match facet {
        FacetSpec::None => Ok(FacetLayout {
            nrows: 1,
            ncols: 1,
            share_x: ShareMode::Auto,
            share_y: ShareMode::Auto,
            top_labels: Vec::new(),
            right_labels: Vec::new(),
            panels: vec![FacetPanel {
                row: 0,
                col: 0,
                title: None,
                rows: (0..table.nrows()).collect(),
            }],
        }),
        FacetSpec::Grid {
            rows,
            cols,
            share_x,
            share_y,
            row_order,
            col_order,
            margin_titles,
        } => {
            if rows.is_none() && cols.is_none() {
                return resolve_facets(table, &FacetSpec::None);
            }
            let row_levels: Vec<Option<String>> = if let Some(rcol) = rows {
                let col = table.require_column(rcol)?;
                let lvls = resolve_ordered_levels(col, row_order.as_deref());
                if lvls.is_empty() {
                    vec![Some("(empty)".to_string())]
                } else {
                    lvls.into_iter().map(Some).collect()
                }
            } else {
                vec![None]
            };
            let col_levels: Vec<Option<String>> = if let Some(ccol) = cols {
                let col = table.require_column(ccol)?;
                let lvls = resolve_ordered_levels(col, col_order.as_deref());
                if lvls.is_empty() {
                    vec![Some("(empty)".to_string())]
                } else {
                    lvls.into_iter().map(Some).collect()
                }
            } else {
                vec![None]
            };

            let nrows = row_levels.len().max(1);
            let ncols = col_levels.len().max(1);

            let mut row_idx_map: HashMap<String, usize> = HashMap::new();
            for (i, lvl) in row_levels.iter().enumerate() {
                if let Some(s) = lvl {
                    row_idx_map.insert(s.clone(), i);
                }
            }
            let mut col_idx_map: HashMap<String, usize> = HashMap::new();
            for (j, lvl) in col_levels.iter().enumerate() {
                if let Some(s) = lvl {
                    col_idx_map.insert(s.clone(), j);
                }
            }

            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nrows * ncols];
            let r_col = rows.as_deref().and_then(|name| table.column(name));
            let c_col = cols.as_deref().and_then(|name| table.column(name));

            for idx in 0..table.nrows() {
                let ri = match r_col {
                    Some(col) => {
                        let Some(cat) = col.get_category(idx) else {
                            continue;
                        };
                        let Some(&i) = row_idx_map.get(&cat) else {
                            continue;
                        };
                        i
                    }
                    None => 0,
                };
                let ci = match c_col {
                    Some(col) => {
                        let Some(cat) = col.get_category(idx) else {
                            continue;
                        };
                        let Some(&j) = col_idx_map.get(&cat) else {
                            continue;
                        };
                        j
                    }
                    None => 0,
                };
                buckets[ri * ncols + ci].push(idx);
            }

            let use_margin = *margin_titles || (rows.is_some() && cols.is_some());
            let top_labels = if use_margin && cols.is_some() {
                let cname = cols.as_deref().unwrap_or("");
                col_levels
                    .iter()
                    .map(|lvl| format!("{cname} = {}", lvl.as_deref().unwrap_or("")))
                    .collect()
            } else {
                Vec::new()
            };
            let right_labels = if use_margin && rows.is_some() {
                let rname = rows.as_deref().unwrap_or("");
                row_levels
                    .iter()
                    .map(|lvl| format!("{rname} = {}", lvl.as_deref().unwrap_or("")))
                    .collect()
            } else {
                Vec::new()
            };

            let mut panels = Vec::with_capacity(nrows * ncols);
            for r in 0..nrows {
                for c in 0..ncols {
                    let title = if use_margin {
                        None
                    } else {
                        match (&rows, &cols, &row_levels[r], &col_levels[c]) {
                            (Some(rn), None, Some(rv), _) => Some(format!("{rn} = {rv}")),
                            (None, Some(cn), _, Some(cv)) => Some(format!("{cn} = {cv}")),
                            (Some(rn), Some(cn), Some(rv), Some(cv)) => {
                                Some(format!("{rn} = {rv} | {cn} = {cv}"))
                            }
                            _ => None,
                        }
                    };
                    panels.push(FacetPanel {
                        row: r,
                        col: c,
                        title,
                        rows: std::mem::take(&mut buckets[r * ncols + c]),
                    });
                }
            }

            Ok(FacetLayout {
                nrows,
                ncols,
                share_x: if *share_x {
                    ShareMode::All
                } else {
                    ShareMode::None
                },
                share_y: if *share_y {
                    ShareMode::All
                } else {
                    ShareMode::None
                },
                top_labels,
                right_labels,
                panels,
            })
        }
        FacetSpec::Wrap {
            by,
            ncol,
            scales,
            order,
        } => {
            let col = table.require_column(by)?;
            let mut levels = resolve_ordered_levels(col, order.as_deref());
            if levels.is_empty() {
                levels.push("(empty)".to_string());
            }
            let n_panels = levels.len();
            let ncols = match ncol {
                Some(n) if *n > 0 => (*n).min(n_panels),
                _ => {
                    if n_panels <= 3 {
                        n_panels
                    } else {
                        (n_panels as f64).sqrt().ceil() as usize
                    }
                }
            }
            .max(1);
            let nrows = n_panels.div_ceil(ncols).max(1);

            let lvl_map: HashMap<String, usize> = levels
                .iter()
                .enumerate()
                .map(|(i, s)| (s.clone(), i))
                .collect();
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_panels];
            for idx in 0..table.nrows() {
                if let Some(cat) = col.get_category(idx)
                    && let Some(&p) = lvl_map.get(&cat)
                {
                    buckets[p].push(idx);
                }
            }

            let mut panels = Vec::with_capacity(n_panels);
            for (p, lvl) in levels.iter().enumerate() {
                panels.push(FacetPanel {
                    row: p / ncols,
                    col: p % ncols,
                    title: Some(format!("{by} = {lvl}")),
                    rows: std::mem::take(&mut buckets[p]),
                });
            }

            let (share_x, share_y) = match scales {
                FacetScales::Fixed => (ShareMode::All, ShareMode::All),
                FacetScales::Free => (ShareMode::None, ShareMode::None),
                FacetScales::FreeX => (ShareMode::None, ShareMode::All),
                FacetScales::FreeY => (ShareMode::All, ShareMode::None),
            };

            Ok(FacetLayout {
                nrows,
                ncols,
                share_x,
                share_y,
                top_labels: Vec::new(),
                right_labels: Vec::new(),
                panels,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_layer(
    ax: &mut AxesSpec,
    table: &Table,
    row_indices: &[usize],
    layer: &LayerSpec,
    aes: &Aes,
    layer_idx: usize,
    scales: &ResolvedScales,
    theme: &Theme,
) -> Result<Option<LegendSwatchKind>, GrammarError> {
    let base_zorder = 2 + (layer_idx as i32) * 2;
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
        GeomSpec::Hist {
            bins,
            density,
            cumulative,
            alpha,
            color,
            edgecolor,
        } => {
            let val_name = aes.x.as_deref().or(aes.y.as_deref()).ok_or_else(|| {
                GrammarError::MissingAesthetic {
                    aes: "x",
                    geom: "hist",
                }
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
                        .zip(buckets.into_iter())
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
                        .zip(buckets.into_iter())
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
    }
}

fn attach_unified_guides(
    fig: &mut FigureSpec,
    spec: &GrammarSpec,
    scales: &ResolvedScales,
    default_swatch: Option<LegendSwatchKind>,
    named_layer_entries: Vec<LegendEntry>,
) -> Result<(), GrammarError> {
    let loc = parse_legend_loc(spec.theme.legend_loc.as_deref())?;
    let swatch_kind = default_swatch.unwrap_or(LegendSwatchKind::Marker {
        marker: MarkerShape::Circle,
    });

    match &scales.color_mode {
        ColorMode::Continuous {
            col,
            colormap,
            vmin,
            vmax,
        } => {
            let side = match loc {
                LegendLocation::OuterBottom => Side::Bottom,
                LegendLocation::OuterTop => Side::Top,
                LegendLocation::OuterLeft => Side::Left,
                _ => Side::Right,
            };
            fig.guides.push(GuideSpec::Colorbar {
                target: GuideTarget::Figure,
                side,
                colormap: colormap.clone(),
                vmin: *vmin,
                vmax: *vmax,
                label: Some(spec.labels.color.clone().unwrap_or_else(|| col.clone())),
                ticks: None,
                width_pt: None,
                pad_pt: None,
                extend: ColorbarExtend::Neither,
                inset: None,
                norm: None,
                length_frac: None,
                draw_edges: false,
                reverse: false,
                tick_loc: None,
                locator: None,
                formatter: None,
                align: GuideAlign::Center,
                tick_len_pt: None,
                tick_dir: None,
                minor_ticks: false,
                label_loc: None,
                label_weight: None,
                label_rotation: None,
                extend_size_pt: None,
                extend_rect: false,
                label_size: None,
                tick_label_size: None,
                id: Some(1),
            });
            if let Some(ref scol) = scales.shape_col
                && !scales.shape_levels.is_empty()
            {
                let entries: Vec<LegendEntry> = scales
                    .shape_levels
                    .iter()
                    .map(|lvl| {
                        let mk = *scales.shape_map.get(lvl).unwrap_or(&MarkerShape::Circle);
                        make_legend_entry(
                            lvl.clone(),
                            fig.theme.axes_edgecolor,
                            LegendSwatchKind::Marker { marker: mk },
                        )
                    })
                    .collect();
                fig.guides.push(make_figure_legend(
                    LegendLocation::OuterBottom,
                    entries,
                    Some(spec.labels.shape.clone().unwrap_or_else(|| scol.clone())),
                    1,
                ));
            }
        }
        ColorMode::Categorical { col, levels, map } => {
            let entries: Vec<LegendEntry> = levels
                .iter()
                .map(|lvl| {
                    let color = map
                        .get(lvl)
                        .copied()
                        .unwrap_or_else(|| fig.theme.cycle.color_at(0));
                    let kind = if scales.shape_col.as_deref() == Some(col.as_str())
                        && let Some(&mk) = scales.shape_map.get(lvl)
                    {
                        LegendSwatchKind::Marker { marker: mk }
                    } else {
                        swatch_kind.clone()
                    };
                    make_legend_entry(lvl.clone(), color, kind)
                })
                .collect();
            if !entries.is_empty() {
                let title = spec.labels.color.clone().unwrap_or_else(|| col.clone());
                fig.guides
                    .push(make_figure_legend(loc, entries, Some(title), 1));
            }
            if let Some(ref scol) = scales.shape_col
                && scol != col
                && !scales.shape_levels.is_empty()
            {
                let shape_loc = if matches!(loc, LegendLocation::OuterBottom) {
                    LegendLocation::OuterRight
                } else {
                    LegendLocation::OuterBottom
                };
                let entries: Vec<LegendEntry> = scales
                    .shape_levels
                    .iter()
                    .map(|lvl| {
                        let mk = *scales.shape_map.get(lvl).unwrap_or(&MarkerShape::Circle);
                        make_legend_entry(
                            lvl.clone(),
                            fig.theme.axes_edgecolor,
                            LegendSwatchKind::Marker { marker: mk },
                        )
                    })
                    .collect();
                let title = spec.labels.shape.clone().unwrap_or_else(|| scol.clone());
                fig.guides
                    .push(make_figure_legend(shape_loc, entries, Some(title), 2));
            }
        }
        ColorMode::None => {
            if let Some(ref scol) = scales.shape_col
                && !scales.shape_levels.is_empty()
            {
                let entries: Vec<LegendEntry> = scales
                    .shape_levels
                    .iter()
                    .map(|lvl| {
                        let mk = *scales.shape_map.get(lvl).unwrap_or(&MarkerShape::Circle);
                        make_legend_entry(
                            lvl.clone(),
                            fig.theme.cycle.color_at(0),
                            LegendSwatchKind::Marker { marker: mk },
                        )
                    })
                    .collect();
                let title = spec.labels.shape.clone().unwrap_or_else(|| scol.clone());
                fig.guides
                    .push(make_figure_legend(loc, entries, Some(title), 1));
            } else if !named_layer_entries.is_empty() {
                fig.guides
                    .push(make_figure_legend(loc, named_layer_entries, None, 1));
            }
        }
    }

    Ok(())
}

fn make_legend_entry(label: String, color: Color, kind: LegendSwatchKind) -> LegendEntry {
    LegendEntry {
        label,
        color,
        kind,
        markersize: None,
        edgecolor: None,
        markerfacecolor: None,
        markeredgewidth: None,
        hatch: None,
        text_color: None,
        entry_id: None,
        source: None,
    }
}

fn make_figure_legend(
    loc: LegendLocation,
    entries: Vec<LegendEntry>,
    title: Option<String>,
    id: u64,
) -> GuideSpec {
    let ncols = if matches!(loc, LegendLocation::OuterTop | LegendLocation::OuterBottom) {
        Some(entries.len().clamp(1, 6))
    } else {
        Some(1)
    };
    GuideSpec::Legend {
        target: GuideTarget::Figure,
        loc,
        entries,
        title,
        ncols,
        frameon: Some(false),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: Some(id),
    }
}

struct GroupPartition {
    color_level: Option<String>,
    shape_level: Option<String>,
    rows: Vec<usize>,
}

fn partition_color_shape_groups(
    table: &Table,
    row_indices: &[usize],
    color_mode: &ColorMode,
    shape_col: Option<&str>,
    group_col: Option<&str>,
) -> Result<Vec<GroupPartition>, GrammarError> {
    let c_col = match color_mode {
        ColorMode::Categorical { col, .. } => Some(table.require_column(col)?),
        _ => None,
    };
    let s_col = match shape_col {
        Some(name) => Some(table.require_column(name)?),
        None => None,
    };
    let g_col = match group_col {
        Some(name) => Some(table.require_column(name)?),
        None => None,
    };

    if c_col.is_none() && s_col.is_none() && g_col.is_none() {
        return Ok(vec![GroupPartition {
            color_level: None,
            shape_level: None,
            rows: row_indices.to_vec(),
        }]);
    }

    let mut order: Vec<(Option<String>, Option<String>, Option<String>)> = Vec::new();
    let mut map: HashMap<(Option<String>, Option<String>, Option<String>), usize> = HashMap::new();
    let mut parts: Vec<GroupPartition> = Vec::new();

    for &r in row_indices {
        let cl = c_col.and_then(|c| c.get_category(r));
        if c_col.is_some() && cl.is_none() {
            continue;
        }
        let sl = s_col.and_then(|c| c.get_category(r));
        if s_col.is_some() && sl.is_none() {
            continue;
        }
        let gl = g_col.and_then(|c| c.get_category(r));
        let key = (cl.clone(), sl.clone(), gl);
        if let Some(&idx) = map.get(&key) {
            parts[idx].rows.push(r);
        } else {
            let idx = parts.len();
            map.insert(key.clone(), idx);
            order.push(key);
            parts.push(GroupPartition {
                color_level: cl,
                shape_level: sl,
                rows: vec![r],
            });
        }
    }

    // Reorder by global categorical color level order when present for consistent layering.
    if let ColorMode::Categorical { levels, .. } = color_mode {
        let rank: HashMap<&str, usize> = levels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        parts.sort_by_key(|p| {
            p.color_level
                .as_deref()
                .and_then(|s| rank.get(s).copied())
                .unwrap_or(usize::MAX)
        });
    }

    Ok(parts)
}

fn partition_color_groups(
    table: &Table,
    row_indices: &[usize],
    color_mode: &ColorMode,
) -> Result<Vec<(Option<String>, Vec<usize>)>, GrammarError> {
    let ColorMode::Categorical { col, levels, .. } = color_mode else {
        return Ok(vec![(None, row_indices.to_vec())]);
    };
    let c_col = table.require_column(col)?;
    let rank: HashMap<&str, usize> = levels
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); levels.len()];
    for &r in row_indices {
        if let Some(cat) = c_col.get_category(r)
            && let Some(&idx) = rank.get(cat.as_str())
        {
            buckets[idx].push(r);
        }
    }
    let mut out = Vec::with_capacity(levels.len());
    for (lvl, rows) in levels.iter().zip(buckets.into_iter()) {
        if !rows.is_empty() {
            out.push((Some(lvl.clone()), rows));
        }
    }
    Ok(out)
}

fn lookup_cat_color(mode: &ColorMode, lvl: &str) -> Option<Color> {
    match mode {
        ColorMode::Categorical { map, .. } => map.get(lvl).copied(),
        _ => None,
    }
}

fn read_x_val(col: &Column, row: usize, scales: &ResolvedScales) -> Option<f64> {
    if scales.x_categories.is_some() {
        col.get_category(row)
            .and_then(|c| scales.x_cat_index.get(&c).map(|&i| i as f64))
    } else {
        col.get_f64(row)
    }
}

fn read_y_val(col: &Column, row: usize, scales: &ResolvedScales) -> Option<f64> {
    if scales.y_categories.is_some() {
        col.get_category(row)
            .and_then(|c| scales.y_cat_index.get(&c).map(|&i| i as f64))
    } else {
        col.get_f64(row)
    }
}

fn read_size_val(table: &Table, row: usize, default_size: f64, scales: &ResolvedScales) -> f64 {
    let (Some(scol_name), Some((lo, hi))) = (&scales.size_col, scales.size_bounds) else {
        return default_size;
    };
    let Some(col) = table.column(scol_name) else {
        return default_size;
    };
    let Some(v) = col.get_f64(row) else {
        return default_size;
    };
    let (smin, smax) = scales.size_range;
    let span = hi - lo;
    if span.abs() <= 1e-12 {
        0.5 * (smin + smax)
    } else {
        let t = ((v - lo) / span).clamp(0.0, 1.0);
        smin + t * (smax - smin)
    }
}

fn require_aes<'a>(
    val: Option<&'a str>,
    aes: &'static str,
    geom: &'static str,
) -> Result<&'a str, GrammarError> {
    val.ok_or(GrammarError::MissingAesthetic { aes, geom })
}

fn parse_opt_color(spec: Option<&str>, theme: &Theme) -> Option<Color> {
    spec.and_then(|s| parse_color_with_cycle(s, &theme.cycle).ok())
}

fn parse_opt_linestyle(spec: Option<&str>) -> Option<LineStyle> {
    spec.and_then(LineStyle::from_str_spec)
}

fn parse_opt_marker(spec: Option<&str>) -> Option<MarkerShape> {
    spec.and_then(MarkerShape::from_str_spec)
}

fn layer_fixed_color(geom: &GeomSpec, idx: usize, theme: &Theme) -> Color {
    let raw = match geom {
        GeomSpec::Point { color, .. }
        | GeomSpec::Line { color, .. }
        | GeomSpec::Bar { color, .. }
        | GeomSpec::Area { color, .. }
        | GeomSpec::Ribbon { color, .. }
        | GeomSpec::Hist { color, .. }
        | GeomSpec::Box { color, .. }
        | GeomSpec::Violin { color, .. }
        | GeomSpec::Smooth { color, .. }
        | GeomSpec::HLine { color, .. }
        | GeomSpec::VLine { color, .. } => color.as_deref(),
    };
    parse_opt_color(raw, theme).unwrap_or_else(|| theme.cycle.color_at(idx))
}

fn parse_legend_loc(loc: Option<&str>) -> Result<LegendLocation, GrammarError> {
    let Some(raw) = loc else {
        return Ok(LegendLocation::OuterRight);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "r" | "right" | "outer right" | "outer_right" => Ok(LegendLocation::OuterRight),
        "l" | "left" | "outer left" | "outer_left" => Ok(LegendLocation::OuterLeft),
        "t" | "top" | "outer top" | "outer_top" => Ok(LegendLocation::OuterTop),
        "b" | "bottom" | "outer bottom" | "outer_bottom" => Ok(LegendLocation::OuterBottom),
        "ur" | "upper right" | "upper_right" => Ok(LegendLocation::UpperRight),
        "ul" | "upper left" | "upper_left" => Ok(LegendLocation::UpperLeft),
        "ll" | "lower left" | "lower_left" => Ok(LegendLocation::LowerLeft),
        "lr" | "lower right" | "lower_right" => Ok(LegendLocation::LowerRight),
        "uc" | "upper center" | "upper_center" => Ok(LegendLocation::UpperCenter),
        "lc" | "lower center" | "lower_center" => Ok(LegendLocation::LowerCenter),
        "c" | "center" => Ok(LegendLocation::Center),
        other => Err(GrammarError::InvalidSpec(format!(
            "unknown legend_loc {other:?}"
        ))),
    }
}
