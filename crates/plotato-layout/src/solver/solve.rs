mod alignment;
mod axes;
mod dimensions;
mod guides;
mod labels;
mod overhang;
mod reservations;
mod ticks;

use super::*;
use alignment::align_axes_titles_and_labels;
use axes::{AxesBuildContext, build_all_axes_layouts};
use dimensions::{DimensionInputs, solve_grid_dimensions};
use guides::{GuidePlacementContext, place_all_guides};
use labels::build_figure_labels;
use reservations::{ReservationInputs, compute_reservations};
use ticks::compute_all_ticks;

pub fn solve(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    let (width_ratios, height_ratios) = validate_spec(spec)?;
    let eff_theme = spec.effective_theme();
    let theme = &eff_theme;
    let default_grid_minor = theme.axes_grid_minor;
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let n_axes = spec.axes.len();

    // 1. Bounds & shared axis visibility
    let resolved_bounds = resolve_all_bounds_with_theme(spec, theme);

    // 2. Ticks per axes (plus twin_x / twin_y / extra_twins), sized to estimated axis length
    let (est_col_w, est_row_h) = estimate_track_sizes(spec, &width_ratios, &height_ratios);
    let solved_ticks = compute_all_ticks(spec, &resolved_bounds, &est_col_w, &est_row_h, theme);

    // 3. ABC labels in row-major grid order (plus per-axes overrides)
    let (abc_texts, abc_locs) = resolve_abc_labels(spec);

    // 4. Spanning x/y labels
    let (span_x_text, span_y_text, keep_xlabel, keep_ylabel) =
        detect_span_labels(spec, &resolved_bounds);

    // 5. Measure axes metrics
    let mut metrics: Vec<AxesMetrics> = (0..n_axes)
        .map(|i| {
            compute_axes_metrics(&AxesMetricsInput {
                ax: &spec.axes[i],
                x_bounds: resolved_bounds[i].x_bounds,
                y_bounds: resolved_bounds[i].y_bounds,
                est_w: solved_ticks.est_axes_dims[i].0,
                est_h: solved_ticks.est_axes_dims[i].1,
                x_ticks: &solved_ticks.x_ticks_all[i],
                y_ticks: &solved_ticks.y_ticks_all[i],
                z_ticks: solved_ticks.z_ticks_all[i].as_ref(),
                twin_x_ticks: solved_ticks.twin_x_ticks_all[i].as_ref(),
                twin_y_ticks: solved_ticks.twin_y_ticks_all[i].as_ref(),
                extra_twin_ticks: &solved_ticks.extra_twin_ticks_all[i],
                inset_bounds: &resolved_bounds[i].inset_bounds,
                show_x_ticklabels: resolved_bounds[i].show_x_ticklabels
                    && resolve_wcs_tick_placement(&spec.axes[i]).show_x_ticklabels,
                show_y_ticklabels: resolved_bounds[i].show_y_ticklabels
                    && resolve_wcs_tick_placement(&spec.axes[i]).show_y_ticklabels,
                keep_xlabel: keep_xlabel[i],
                keep_ylabel: keep_ylabel[i],
                abc_text: abc_texts[i].as_deref(),
                abc_loc: abc_locs[i],
                theme,
            })
        })
        .collect();

    // 6-7. Measure guides, pack estimated reservations, and compute per-column/row gutters
    let (measured_guides, grid_reservations) = compute_reservations(
        &ReservationInputs {
            spec,
            resolved_bounds: &resolved_bounds,
            est_col_w: &est_col_w,
            est_row_h: &est_row_h,
            est_axes_dims: &solved_ticks.est_axes_dims,
            abc_locs: &abc_locs,
            theme,
        },
        &mut metrics,
    )?;

    // 8-10. Outer margins, figure sizing/compression, and exact col_x / row_y
    let suptitle_clean = spec
        .suptitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let dims = solve_grid_dimensions(
        &DimensionInputs {
            spec,
            width_ratios: &width_ratios,
            height_ratios: &height_ratios,
            suptitle_clean,
            span_x_text: span_x_text.as_ref(),
            span_y_text: span_y_text.as_ref(),
            theme,
        },
        grid_reservations,
    );
    debug_assert_eq!(dims.col_x.len(), ncols);
    debug_assert_eq!(dims.row_y.len(), nrows);

    // 11. Build AxesLayout for every axes and align row/column titles & labels
    let mut axes_layouts = build_all_axes_layouts(
        &AxesBuildContext {
            spec,
            resolved_bounds: &resolved_bounds,
            metrics: &metrics,
            abc_texts: &abc_texts,
            abc_locs: &abc_locs,
            keep_xlabel: &keep_xlabel,
            keep_ylabel: &keep_ylabel,
            dims: &dims,
            theme,
            default_grid_minor,
        },
        solved_ticks,
    );
    align_axes_titles_and_labels(spec, &mut axes_layouts, &metrics, &abc_locs, theme);

    // 12. Suptitle, spanning labels & row/column super-labels
    let (suptitle, span_labels) =
        build_figure_labels(spec, &dims, suptitle_clean, span_x_text, span_y_text, theme);

    // 13. Final 13a track packing and 13b colorbar/legend placement
    let (colorbars, legends) = place_all_guides(&GuidePlacementContext {
        spec,
        metrics: &metrics,
        axes_layouts: &axes_layouts,
        dims: &dims,
        measured_guides: &measured_guides,
        theme,
    });

    stamp_figure_size(
        &mut axes_layouts,
        (dims.figure_width_pt, dims.figure_height_pt),
    );

    Ok(LayoutResult {
        figure_width_pt: dims.figure_width_pt,
        figure_height_pt: dims.figure_height_pt,
        dpi: spec.dpi,
        theme: eff_theme,
        suptitle,
        axes: axes_layouts,
        span_labels,
        colorbars,
        legends,
    })
}

fn stamp_figure_size_single(al: &mut AxesLayout, size_pt: (f64, f64)) {
    al.figure_size_pt = size_pt;
    for panel in &mut al.panels {
        stamp_figure_size_single(&mut panel.axes, size_pt);
    }
    for inset in &mut al.insets {
        stamp_figure_size_single(&mut inset.axes, size_pt);
    }
}

fn stamp_figure_size(axes_layouts: &mut [AxesLayout], size_pt: (f64, f64)) {
    for al in axes_layouts {
        stamp_figure_size_single(al, size_pt);
    }
}

fn estimate_track_sizes(
    spec: &FigureSpec,
    width_ratios: &[f64],
    height_ratios: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;

    let mut col_left_frac = vec![0.0_f64; ncols];
    let mut col_right_frac = vec![0.0_f64; ncols];
    let mut row_top_frac = vec![0.0_f64; nrows];
    let mut row_bottom_frac = vec![0.0_f64; nrows];
    for ax in &spec.axes {
        let (fl, fr, ft, fb) = max_outward_fracs_for_axes(ax);
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;
        col_left_frac[c_start] = col_left_frac[c_start].max(fl);
        col_right_frac[c_end] = col_right_frac[c_end].max(fr);
        row_top_frac[r_start] = row_top_frac[r_start].max(ft);
        row_bottom_frac[r_end] = row_bottom_frac[r_end].max(fb);
    }
    let col_extra_frac_x: Vec<f64> = (0..ncols)
        .map(|c| col_left_frac[c] + col_right_frac[c])
        .collect();
    let row_extra_frac_y: Vec<f64> = (0..nrows)
        .map(|r| row_top_frac[r] + row_bottom_frac[r])
        .collect();

    if let Some((w_in, h_in)) = spec.size_in {
        let sum_wr: f64 = width_ratios.iter().sum();
        let sum_hr: f64 = height_ratios.iter().sum();
        let outer_p = spec.grid.outer_pad_pt.max(0.0);
        let inner_p = spec.grid.inner_pad_pt.max(0.0);
        let avail_w = (inches_to_pt(w_in)
            - 2.0 * outer_p
            - (ncols.saturating_sub(1) as f64) * inner_p
            - 36.0)
            .max(24.0);
        let avail_h = (inches_to_pt(h_in)
            - 2.0 * outer_p
            - (nrows.saturating_sub(1) as f64) * inner_p
            - 36.0)
            .max(24.0);
        let eff_sum_wr: f64 = width_ratios
            .iter()
            .enumerate()
            .map(|(c, r)| r * (1.0 + col_extra_frac_x[c]))
            .sum::<f64>()
            .max(sum_wr);
        let eff_sum_hr: f64 = height_ratios
            .iter()
            .enumerate()
            .map(|(r, h)| h * (1.0 + row_extra_frac_y[r]))
            .sum::<f64>()
            .max(sum_hr);
        (
            width_ratios
                .iter()
                .map(|r| avail_w * (r / eff_sum_wr))
                .collect(),
            height_ratios
                .iter()
                .map(|r| avail_h * (r / eff_sum_hr))
                .collect(),
        )
    } else {
        let ref_w = inches_to_pt(spec.grid.ref_width_in);
        let ref_h = ref_w / spec.grid.ref_aspect;
        (
            width_ratios.iter().map(|r| ref_w * r).collect(),
            height_ratios.iter().map(|r| ref_h * r).collect(),
        )
    }
}

fn resolve_abc_labels(spec: &FigureSpec) -> (Vec<Option<String>>, Vec<Option<AbcLocation>>) {
    let n_axes = spec.axes.len();
    let mut order: Vec<usize> = (0..n_axes).collect();
    order.sort_by_key(|&i| (spec.axes[i].cell.row, spec.axes[i].cell.col, i));
    let mut seq_idx_of = vec![0usize; n_axes];
    for (seq_idx, &ax_idx) in order.iter().enumerate() {
        seq_idx_of[ax_idx] = seq_idx;
    }

    let mut abc_texts: Vec<Option<String>> = vec![None; n_axes];
    let default_abc_loc = spec.abc.as_ref().map(|a| a.loc);
    if let Some(abc_cfg) = &spec.abc {
        for (seq_idx, &ax_idx) in order.iter().enumerate() {
            abc_texts[ax_idx] = Some(format_abc_label(&abc_cfg.style, seq_idx));
        }
    }
    let mut abc_locs: Vec<Option<AbcLocation>> = vec![default_abc_loc; n_axes];
    for (i, ax) in spec.axes.iter().enumerate() {
        if let Some(ref ov) = ax.config.abc_override {
            let trimmed = ov.trim();
            abc_texts[i] = if trimmed.is_empty() {
                None
            } else if !ax.config.abc_literal && is_abc_style_template(trimmed) {
                Some(format_abc_label(trimmed, seq_idx_of[i]))
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(loc_ov) = ax.config.abc_loc_override {
            abc_locs[i] = Some(loc_ov);
        }
        if abc_texts[i].is_some() && abc_locs[i].is_none() {
            abc_locs[i] = Some(AbcLocation::UpperLeftOuter);
        }
    }

    (abc_texts, abc_locs)
}
