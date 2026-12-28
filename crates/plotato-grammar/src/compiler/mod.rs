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

pub(super) const DEFAULT_SHAPES: &[MarkerShape] = &[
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
pub(super) struct ResolvedScales {
    pub(super) color_mode: ColorMode,
    pub(super) shape_col: Option<String>,
    pub(super) shape_levels: Vec<String>,
    pub(super) shape_map: HashMap<String, MarkerShape>,
    pub(super) size_col: Option<String>,
    pub(super) size_bounds: Option<(f64, f64)>,
    pub(super) size_range: (f64, f64),
    pub(super) x_categories: Option<Vec<String>>,
    pub(super) x_cat_index: HashMap<String, usize>,
    pub(super) y_categories: Option<Vec<String>>,
    pub(super) y_cat_index: HashMap<String, usize>,
}

pub(super) enum ColorMode {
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

pub(super) struct FacetPanel {
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) title: Option<String>,
    pub(super) rows: Vec<usize>,
}

pub(super) struct FacetLayout {
    pub(super) nrows: usize,
    pub(super) ncols: usize,
    pub(super) share_x: ShareMode,
    pub(super) share_y: ShareMode,
    pub(super) top_labels: Vec<String>,
    pub(super) right_labels: Vec<String>,
    pub(super) panels: Vec<FacetPanel>,
}

mod facets;
mod guides;
mod layer_bars_bands;
mod layer_stats;
mod layer_xy;
mod scales;

use facets::resolve_facets;
use guides::*;
use scales::*;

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

        // Pre-compute the shared (color, shape, group) partition once per panel when multiple
        // layers inherit the plot-level aesthetics, avoiding redundant 50k-row scans.
        let shared_groups = if spec.layers.len() > 1 && !panel.rows.is_empty() {
            let needs_shared = spec
                .layers
                .iter()
                .filter(|l| {
                    l.aes.is_none()
                        && matches!(l.geom, GeomSpec::Point { .. } | GeomSpec::Line { .. })
                })
                .count()
                >= 2;
            if needs_shared {
                Some(partition_color_shape_groups(
                    table,
                    &panel.rows,
                    &scales.color_mode,
                    scales.shape_col.as_deref(),
                    spec.aes.group.as_deref(),
                )?)
            } else {
                None
            }
        } else {
            None
        };

        for (layer_idx, layer) in spec.layers.iter().enumerate() {
            let eff_aes = match &layer.aes {
                Some(override_aes) => spec.aes.merge(override_aes),
                None => spec.aes.clone(),
            };
            let swatch = compile_layer(
                &mut ax,
                &LayerCompileCtx {
                    table,
                    row_indices: &panel.rows,
                    layer,
                    aes: &eff_aes,
                    layer_idx,
                    base_zorder: 2 + (layer_idx as i32) * 2,
                    scales: &scales,
                    theme: &theme,
                    shared_groups: if layer.aes.is_none() {
                        shared_groups.as_deref()
                    } else {
                        None
                    },
                },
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

pub(super) struct LayerCompileCtx<'a> {
    pub(super) table: &'a Table,
    pub(super) row_indices: &'a [usize],
    pub(super) layer: &'a LayerSpec,
    pub(super) aes: &'a Aes,
    pub(super) layer_idx: usize,
    pub(super) base_zorder: i32,
    pub(super) scales: &'a ResolvedScales,
    pub(super) theme: &'a Theme,
    shared_groups: Option<&'a [GroupPartition]>,
}

fn compile_layer(
    ax: &mut AxesSpec,
    ctx: &LayerCompileCtx<'_>,
) -> Result<Option<LegendSwatchKind>, GrammarError> {
    match &ctx.layer.geom {
        GeomSpec::HLine { .. }
        | GeomSpec::VLine { .. }
        | GeomSpec::Point { .. }
        | GeomSpec::Line { .. } => layer_xy::compile_xy_layer(ax, ctx),
        GeomSpec::Bar { .. } | GeomSpec::Area { .. } | GeomSpec::Ribbon { .. } => {
            layer_bars_bands::compile_bars_bands_layer(ax, ctx)
        }
        GeomSpec::Hist { .. }
        | GeomSpec::Box { .. }
        | GeomSpec::Violin { .. }
        | GeomSpec::Smooth { .. } => layer_stats::compile_stats_layer(ax, ctx),
    }
}
