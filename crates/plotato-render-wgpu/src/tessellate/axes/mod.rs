//! 2D Cartesian axes chrome, spines, ticks, grids, annotations, and WCS overlays.

mod annotations;
mod ticks_grid;
mod wcs;

use plotato_core::{AxesProjection, AxesSpec, SeriesSpec, Side, TwinKind};
use plotato_layout::{AxesLayout, Rect, resolve_spine_coord};

use crate::WgpuError;
use crate::scene::Batch2DKind;
use crate::tessellate_v2;
use crate::tessellate_v3;

use super::series_1d::{series_zorder, tessellate_series_2d};
use super::series_2d::emit_external_png_overlay;
use super::{DataMapper2D, SceneBuilder, color_to_arr};

pub(super) use annotations::{collect_annotations, tessellate_single_annotation};
pub(crate) use ticks_grid::{
    CartesianGridParams, CartesianTicksParams, tessellate_cartesian_grid,
    tessellate_cartesian_ticks, tick_endpoints,
};
pub(crate) use wcs::{WcsGraticuleParams, tessellate_wcs_graticules};

use wcs::{tessellate_wcs_beam, tessellate_wcs_scalebar};

fn tessellate_interleaved_series_and_patches_2d_with_grid<F>(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    mut mid_grid: Option<F>,
) -> Result<(), WgpuError>
where
    F: FnMut(&mut SceneBuilder<'_>),
{
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Image { .. }
                    | SeriesSpec::QuadMesh { .. }
                    | SeriesSpec::GeoMesh { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::Contour { filled: true, .. }
            ) && series_zorder(s) <= 1
        })
        .map(series_zorder)
        .max();
    if !ax.patches.is_empty() {
        if max_bg_raster_z.is_some() {
            tessellate_v2::tessellate_span_reference_patches_2d(
                sb,
                &ax.patches,
                mapper,
                ax.config.hatch,
            );
        } else {
            tessellate_v2::tessellate_reference_patches_2d(
                sb,
                &ax.patches,
                mapper,
                ax.config.hatch,
            );
        }
    }
    if !ax.series.is_empty()
        || ax.patches.iter().any(|p| p.zorder().is_some())
        || mid_grid.is_some()
    {
        let mut items: Vec<(i32, u8, usize)> =
            Vec::with_capacity(ax.series.len() + ax.patches.len() + 1);
        for (i, s) in ax.series.iter().enumerate() {
            items.push((series_zorder(s), 1, i));
        }
        for (j, p) in ax.patches.iter().enumerate() {
            if let Some(z) = p.zorder() {
                let kind = if p.is_reference() { 0 } else { 3 };
                items.push((z, kind, j));
            } else if let Some(bg_z) = max_bg_raster_z
                && matches!(
                    p,
                    plotato_core::PatchSpec::HLine { .. } | plotato_core::PatchSpec::VLine { .. }
                )
            {
                items.push((bg_z, 2, j));
            }
        }
        if mid_grid.is_some() {
            items.push((1, 4, 0));
        }
        items.sort_by_key(|&(z, kind, _)| (z, kind));
        for (_, kind, idx) in items {
            if kind == 1 {
                tessellate_series_2d(
                    sb,
                    &ax.series[idx],
                    mapper,
                    &ax.config.color_norm,
                    ax.config.hatch,
                )?;
            } else if kind == 4 {
                if let Some(ref mut f) = mid_grid {
                    f(sb);
                }
            } else {
                tessellate_v2::tessellate_patches_2d(
                    sb,
                    std::slice::from_ref(&ax.patches[idx]),
                    mapper,
                    ax.config.hatch,
                );
            }
        }
    }
    if !ax.patches.is_empty() {
        tessellate_v2::tessellate_shape_patches_2d(sb, &ax.patches, mapper, ax.config.hatch);
    }
    Ok(())
}

fn tessellate_interleaved_series_and_patches_2d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    tessellate_interleaved_series_and_patches_2d_with_grid(
        sb,
        ax,
        mapper,
        None::<fn(&mut SceneBuilder<'_>)>,
    )
}

pub(super) fn tessellate_axes_2d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let is_pie_only = !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }));

    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    // 1. Axes background + clipped grid + clipped data series + patches + twin series
    sb.begin_2d_kind(Some(pb), Batch2DKind::Static);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if ax.config.axis_on && ax.config.frame_on && bg.a > 0.0 {
        sb.b2
            .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    }

    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
    let draw_wgpu_grid = |sb: &mut SceneBuilder<'_>| {
        if ax.config.axis_on && !is_pie_only && !is_wcs {
            let minor_alpha_ov = sb
                .spec
                .theme_override
                .as_ref()
                .and_then(|o| o.grid_minor_alpha);
            let grid_start = sb.b2.idx_pos();
            sb.begin_2d_kind(Some(pb), Batch2DKind::Grid(ax.id));
            tessellate_cartesian_grid(
                &mut sb.b2,
                &CartesianGridParams {
                    pb,
                    ax,
                    x_ticks: &al.x_ticks,
                    y_ticks: &al.y_ticks,
                    grid_minor_x: al.grid_minor_x,
                    grid_minor_y: al.grid_minor_y,
                    theme,
                    minor_alpha_override: minor_alpha_ov,
                    mapper: &mapper,
                },
            );
            if sb.b2.idx_pos() == grid_start {
                sb.begin_2d_kind(Some(pb), Batch2DKind::Static);
            }
        }
    };

    if ax.config.axisbelow == plotato_core::AxisBelow::Below {
        draw_wgpu_grid(sb);
    }

    sb.set_active_data_axes(Some(ax.id), Some(pb));
    let any_wgpu_grid = ax.config.axis_on
        && !is_pie_only
        && !is_wcs
        && (ax.config.grid_x.unwrap_or(theme.axes_grid)
            || ax.config.grid_y.unwrap_or(theme.axes_grid)
            || al.grid_minor_x
            || al.grid_minor_y);
    if ax.config.axisbelow == plotato_core::AxisBelow::Line && any_wgpu_grid {
        tessellate_interleaved_series_and_patches_2d_with_grid(
            sb,
            ax,
            &mapper,
            Some(|sb: &mut SceneBuilder<'_>| {
                sb.set_active_data_axes(None, Some(pb));
                draw_wgpu_grid(sb);
                sb.set_active_data_axes(Some(ax.id), Some(pb));
            }),
        )?;
    } else {
        tessellate_interleaved_series_and_patches_2d(sb, ax, &mapper)?;
    }
    sb.set_active_data_axes(None, Some(pb));

    if ax.config.axisbelow == plotato_core::AxisBelow::Above {
        draw_wgpu_grid(sb);
    }

    if let Some(ext) = &ax.external_image {
        let target_rect = if ext.box_outer { al.outer_box } else { pb };
        emit_external_png_overlay(sb, &ext.png_base64, target_rect, ext.alpha);
    }

    if let AxesProjection::Wcs(wcs) = &ax.projection {
        let has_img = ax.series.iter().any(|s| {
            matches!(
                s,
                SeriesSpec::Image { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::QuadMesh { .. }
                    | SeriesSpec::GeoMesh { .. }
            )
        });
        if (wcs.show_grid && wcs.grid_alpha > 0.0)
            || wcs
                .overlays
                .iter()
                .any(|o| o.show_grid && o.grid_alpha > 0.0)
        {
            sb.begin_2d_kind(Some(pb), Batch2DKind::Grid(ax.id));
            tessellate_wcs_graticules(
                &mut sb.b2,
                &WcsGraticuleParams {
                    wcs,
                    x_bounds: al.x_bounds,
                    y_bounds: al.y_bounds,
                    invert_x: ax.config.invert_x,
                    invert_y: ax.config.invert_y,
                    has_img,
                    theme,
                    mapper: &mapper,
                    need_primary_struct: false,
                },
            );
            sb.begin_2d_kind(Some(pb), Batch2DKind::Static);
        }
        if let Some(beam) = &wcs.beam {
            tessellate_wcs_beam(&mut sb.b2, wcs, beam, ax, al, has_img, theme);
        }
        if let Some(scalebar) = &wcs.scalebar {
            tessellate_wcs_scalebar(
                &mut sb.b2,
                &mut sb.labels,
                wcs,
                scalebar,
                al,
                has_img,
                theme,
            );
        }
    }

    let twin_x_mapper = if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: tl.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        tessellate_interleaved_series_and_patches_2d(sb, tx, &tm)?;
        Some(tm.y_bounds)
    } else {
        None
    };

    let twin_y_mapper = if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: tl.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        tessellate_interleaved_series_and_patches_2d(sb, ty, &tm)?;
        Some(tm.x_bounds)
    } else {
        None
    };

    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let tm = match kind {
            TwinKind::TwinX => DataMapper2D {
                plot_box: pb,
                x_bounds: al.x_bounds,
                y_bounds: tl.bounds,
                xscale: &ax.config.xscale,
                yscale: &twin.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: twin.config.invert_y,
            },
            TwinKind::TwinY => DataMapper2D {
                plot_box: pb,
                x_bounds: tl.bounds,
                y_bounds: al.y_bounds,
                xscale: &twin.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: twin.config.invert_x,
                invert_y: ax.config.invert_y,
            },
        };
        tessellate_interleaved_series_and_patches_2d(sb, twin, &tm)?;
    }

    sb.flush_2d();

    // 2. Spines & ticks (unclipped so outward ticks & spine caps draw cleanly)
    sb.begin_2d(None);
    if !is_pie_only {
        let spines = if ax.config.axis_on && ax.config.frame_on {
            ax.config.spines.unwrap_or(theme.axes_spines)
        } else {
            plotato_style::SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            }
        };
        let x_sb = al.spine_x_bounds.or(ax.config.x_bounds);
        let y_sb = al.spine_y_bounds.or(ax.config.y_bounds);
        let (sx0, sx1, x_bounded) = resolve_spine_x_span(pb, x_sb, &mapper);
        let (sy0, sy1, y_bounded) = resolve_spine_y_span(pb, y_sb, &mapper);
        let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
        let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
        let x_spine_y = if has_bottom_offset {
            resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
        } else {
            resolve_x_spine_y(pb, al.x_spine_loc.as_deref(), &mapper)
        };
        let y_spine_x = if has_left_offset {
            resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
        } else {
            resolve_y_spine_x(pb, al.y_spine_loc.as_deref(), &mapper)
        };
        let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);
        let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);

        let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
        let x_edge_col = color_to_arr(ax.config.x_color.unwrap_or(theme.axes_edgecolor), 1.0);
        let y_edge_col = color_to_arr(ax.config.y_color.unwrap_or(theme.axes_edgecolor), 1.0);
        let uniform_accent = ax.config.x_color.is_some()
            && ax.config.y_color.is_some()
            && ax.config.x_color == ax.config.y_color;
        let x_on_top_spine = al.x_tick_loc == Some(Side::Top);
        let y_on_right_spine = al.y_tick_loc == Some(Side::Right);
        let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
        let raw_spine_lw = al
            .spine_linewidth
            .or(ax.config.spine_linewidth)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.axes_linewidth);
        let resolve_side_lw = |side_ov: Option<f64>| -> f64 {
            let raw = side_ov
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(raw_spine_lw);
            if raw.is_finite() && raw > 0.0 {
                raw.min(max_spine_lw)
            } else {
                0.0
            }
        };
        let lw_left = resolve_side_lw(al.spine_lw_left.or(ax.config.spine_lw_left));
        let lw_right = resolve_side_lw(al.spine_lw_right.or(ax.config.spine_lw_right));
        let lw_bottom = resolve_side_lw(al.spine_lw_bottom.or(ax.config.spine_lw_bottom));
        let lw_top = resolve_side_lw(al.spine_lw_top.or(ax.config.spine_lw_top));

        let lc = ax
            .config
            .spine_color_left
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent {
                y_edge_col
            } else if y_on_right_spine {
                edge_col
            } else {
                y_edge_col
            });
        let bc = ax
            .config
            .spine_color_bottom
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent {
                x_edge_col
            } else if x_on_top_spine {
                edge_col
            } else {
                x_edge_col
            });
        let tc = ax
            .config
            .spine_color_top
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent || x_on_top_spine {
                x_edge_col
            } else {
                edge_col
            });
        let rc = ax
            .config
            .spine_color_right
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent || y_on_right_spine {
                y_edge_col
            } else {
                edge_col
            });

        if spines.left && lw_left > 0.0 && lc[3] > 0.0 {
            let hw = 0.5 * lw_left;
            let sy_d0 = if y_bounded { sy0 } else { sy0 - hw };
            let sy_d1 = if y_bounded { sy1 } else { sy1 + hw };
            if sy_d1 > sy_d0 {
                sb.b2
                    .push_line_segment(y_spine_x, sy_d0, y_spine_x, sy_d1, lw_left, lc);
            }
        }
        if spines.bottom && lw_bottom > 0.0 && bc[3] > 0.0 {
            let hw = 0.5 * lw_bottom;
            let sx_d0 = if x_bounded { sx0 } else { sx0 - hw };
            let sx_d1 = if x_bounded { sx1 } else { sx1 + hw };
            if sx_d1 > sx_d0 {
                sb.b2
                    .push_line_segment(sx_d0, x_spine_y, sx_d1, x_spine_y, lw_bottom, bc);
            }
        }
        if spines.top && lw_top > 0.0 && tc[3] > 0.0 {
            let hw = 0.5 * lw_top;
            let sx_d0 = if x_bounded { sx0 } else { sx0 - hw };
            let sx_d1 = if x_bounded { sx1 } else { sx1 + hw };
            if sx_d1 > sx_d0 {
                sb.b2
                    .push_line_segment(sx_d0, top_spine_y, sx_d1, top_spine_y, lw_top, tc);
            }
        }
        if spines.right && lw_right > 0.0 && rc[3] > 0.0 {
            let hw = 0.5 * lw_right;
            let sy_d0 = if y_bounded { sy0 } else { sy0 - hw };
            let sy_d1 = if y_bounded { sy1 } else { sy1 + hw };
            if sy_d1 > sy_d0 {
                sb.b2
                    .push_line_segment(right_spine_x, sy_d0, right_spine_x, sy_d1, lw_right, rc);
            }
        }

        sb.begin_2d_kind(None, Batch2DKind::Ticks(ax.id));
        let tick_labels_start = sb.labels.len();
        tessellate_cartesian_ticks(
            &mut sb.b2,
            &mut sb.labels,
            &CartesianTicksParams {
                pb,
                ax,
                x_ticks: &al.x_ticks,
                y_ticks: &al.y_ticks,
                show_x_ticklabels: al.show_x_ticklabels,
                show_y_ticklabels: al.show_y_ticklabels,
                tick_rotation_x: al.tick_rotation_x,
                tick_rotation_y: al.tick_rotation_y,
                sx_span: (sx0, sx1),
                sy_span: (sy0, sy1),
                x_spine_y,
                y_spine_x,
                x_tick_loc: al.x_tick_loc,
                y_tick_loc: al.y_tick_loc,
                tick_dir_x: al.tick_dir_x,
                tick_dir_y: al.tick_dir_y,
                tick_label_size_x: al.tick_label_size_x,
                tick_label_size_y: al.tick_label_size_y,
                theme,
                mapper: &mapper,
            },
        );
        let tick_labels_end = sb.labels.len();
        if tick_labels_end > tick_labels_start {
            sb.tick_label_ranges
                .push((ax.id, tick_labels_start..tick_labels_end));
        }
        sb.begin_2d_kind(None, Batch2DKind::Static);
    }

    if let (Some(tx), Some(tl), Some(yb)) =
        (ax.twin_x.as_deref(), al.twin_x.as_deref(), twin_x_mapper)
    {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: yb,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        tessellate_v2::tessellate_twin_x_chrome(sb, pb, tx, tl, &tm);
    }

    if let (Some(ty), Some(tl), Some(xb)) =
        (ax.twin_y.as_deref(), al.twin_y.as_deref(), twin_y_mapper)
    {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: xb,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        tessellate_v2::tessellate_twin_y_chrome(sb, pb, ty, tl, &tm);
    }

    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => {
                let tm = DataMapper2D {
                    plot_box: pb,
                    x_bounds: al.x_bounds,
                    y_bounds: tl.bounds,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                };
                tessellate_v2::tessellate_twin_x_chrome(sb, pb, twin, tl, &tm);
            }
            TwinKind::TwinY => {
                let tm = DataMapper2D {
                    plot_box: pb,
                    x_bounds: tl.bounds,
                    y_bounds: al.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                };
                tessellate_v2::tessellate_twin_y_chrome(sb, pb, twin, tl, &tm);
            }
        }
    }

    tessellate_v3::tessellate_secondary_axes(sb, ax, al);

    sb.flush_2d();

    Ok(())
}

#[inline]
pub(crate) fn resolve_spine_x_span(
    pb: Rect,
    spine_x_bounds: Option<(f64, f64)>,
    mapper: &DataMapper2D<'_>,
) -> (f64, f64, bool) {
    if let Some((bx0, bx1)) = spine_x_bounds {
        let mx0 = mapper.map_x(bx0);
        let mx1 = mapper.map_x(bx1);
        if mx0.is_finite() && mx1.is_finite() {
            let lo = mx0.min(mx1).clamp(pb.x, pb.right());
            let hi = mx0.max(mx1).clamp(pb.x, pb.right());
            return (lo, hi, true);
        }
    }
    (pb.x, pb.right(), false)
}

#[inline]
pub(crate) fn resolve_spine_y_span(
    pb: Rect,
    spine_y_bounds: Option<(f64, f64)>,
    mapper: &DataMapper2D<'_>,
) -> (f64, f64, bool) {
    if let Some((by0, by1)) = spine_y_bounds {
        let my0 = mapper.map_y(by0);
        let my1 = mapper.map_y(by1);
        if my0.is_finite() && my1.is_finite() {
            let lo = my0.min(my1).clamp(pb.y, pb.bottom());
            let hi = my0.max(my1).clamp(pb.y, pb.bottom());
            return (lo, hi, true);
        }
    }
    (pb.y, pb.bottom(), false)
}

#[inline]
pub(crate) fn resolve_x_spine_y(
    pb: Rect,
    x_spine_loc: Option<&str>,
    mapper: &DataMapper2D<'_>,
) -> f64 {
    match x_spine_loc
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("zero") => {
            let py = mapper.map_y(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some("center" | "centre") => pb.center_y(),
        Some("top") => pb.y,
        _ => pb.bottom(),
    }
}

#[inline]
pub(crate) fn resolve_y_spine_x(
    pb: Rect,
    y_spine_loc: Option<&str>,
    mapper: &DataMapper2D<'_>,
) -> f64 {
    match y_spine_loc
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("zero") => {
            let px = mapper.map_x(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some("center" | "centre") => pb.center_x(),
        Some("right") => pb.right(),
        _ => pb.x,
    }
}
