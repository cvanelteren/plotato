use super::series_zorder;
use crate::SvgError;
use crate::hatch::HatchRegistry;
use crate::series2d::{SvgSink, render_series_2d};
use crate::util::DataMapper2D;
use plotato_core::marks::{is_bg_raster_series, try_lower_patch};
use plotato_core::{AxesSpec, FigureSpec, PatchSpec};
use plotato_style::{HatchPattern, Theme};

pub(super) fn render_interleaved_series_and_patches_with_grid<F>(
    out: &mut String,
    target: (&FigureSpec, &AxesSpec, &[usize]),
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
    mut mid_grid: Option<F>,
) -> Result<(), SvgError>
where
    F: FnMut(&mut String),
{
    let (spec, ax, series_order) = target;
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();
    if max_bg_raster_z.is_some() {
        render_span_reference_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    } else {
        render_reference_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    }

    let has_explicit_z_patch = ax.patches.iter().any(|p| p.zorder().is_some());
    let has_mid_grid = mid_grid.is_some();
    if max_bg_raster_z.is_some() || has_explicit_z_patch || has_mid_grid {
        let mut items: Vec<(i32, u8, usize)> =
            Vec::with_capacity(series_order.len() + ax.patches.len() + 1);
        for &idx in series_order {
            if ax.series[idx].is_unclipped_display_list() {
                continue;
            }
            items.push((series_zorder(&ax.series[idx]), 1, idx));
        }
        for (pidx, patch) in ax.patches.iter().enumerate() {
            if let Some(z) = patch.zorder() {
                let kind = if patch.is_reference() { 0 } else { 3 };
                items.push((z, kind, pidx));
            } else if let Some(bg_z) = max_bg_raster_z
                && matches!(patch, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
            {
                items.push((bg_z, 2, pidx));
            }
        }
        if has_mid_grid {
            // `axisbelow == "line"` inserts gridlines after zorder <= 1 (patches) and before
            // zorder >= 2 (lines) without altering the relative draw order of any artists.
            items.push((1, 4, 0));
        }
        items.sort_by_key(|&(z, kind, _)| (z, kind));
        for (_, kind, idx) in items {
            match kind {
                1 => {
                    render_series_2d(
                        out,
                        spec,
                        &ax.series[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    )?;
                }
                4 => {
                    if let Some(ref mut f) = mid_grid {
                        f(out);
                    }
                }
                _ => {
                    render_single_patch(
                        out,
                        &ax.patches[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    );
                }
            }
        }
    } else {
        for &idx in series_order {
            if ax.series[idx].is_unclipped_display_list() {
                continue;
            }
            render_series_2d(
                out,
                spec,
                &ax.series[idx],
                mapper,
                theme,
                ax.config.hatch,
                hatches,
            )?;
        }
    }

    render_shape_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    Ok(())
}

pub(super) fn render_interleaved_series_and_patches(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    series_order: &[usize],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    render_interleaved_series_and_patches_with_grid(
        out,
        (spec, ax, series_order),
        mapper,
        theme,
        hatches,
        None::<fn(&mut String)>,
    )
}

pub(super) fn render_axes_series_and_patches(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    render_interleaved_series_and_patches(out, spec, ax, &order, mapper, theme, hatches)
}

fn render_span_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if matches!(
            patch,
            PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
        ) {
            render_single_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if patch.zorder().is_none() && patch.is_reference() {
            render_single_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_shape_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if patch.zorder().is_none() && !patch.is_reference() {
            render_single_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_single_patch(
    out: &mut String,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    let mut sink = SvgSink::new(out, mapper, theme, hatches);
    try_lower_patch(patch, ax_hatch, theme, &mut sink);
}
