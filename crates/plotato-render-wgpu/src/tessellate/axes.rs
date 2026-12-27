//! 2D Cartesian axes chrome, spines, ticks, grids, annotations, and WCS overlays.

use std::f64::consts::TAU;

use plotato_core::{
    AxesProjection, AxesSpec, ScaleKind, SeriesSpec, Side, TickLoc, TickResult, TwinKind,
};
use plotato_geo::{
    WcsBeamSpec, WcsGridOverlay, WcsScalebarSpec, WcsSpec, format_angular_length,
    project_lonlat_shifted,
};
use plotato_layout::{
    AxesLayout, Rect, resolve_spine_coord, resolve_x_tick_label_sides, resolve_x_tick_sides,
    resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    Color, FontWeight, LineStyle, TextAlign, Theme, TickDirection, estimate_text_size,
};

use crate::WgpuError;
use crate::scene::Batch2DKind;
use crate::tessellate_v2;
use crate::tessellate_v3;
use crate::text::TextLabel;

use super::guides::rounded_rect_pts_2d;
use super::series_1d::{series_zorder, tessellate_series_2d};
use super::series_2d::emit_external_png_overlay;
use super::{DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr};

pub(super) fn collect_annotations(sb: &mut SceneBuilder<'_>, ax: &AxesSpec, al: &AxesLayout) {
    let mut collect_for_axes = |target_ax: &AxesSpec,
                                x_bounds: (f64, f64),
                                y_bounds: (f64, f64)| {
        if target_ax.annotations.is_empty() {
            return;
        }
        let mapper = DataMapper2D {
            plot_box: al.plot_box,
            x_bounds,
            y_bounds,
            xscale: &target_ax.config.xscale,
            yscale: &target_ax.config.yscale,
            invert_x: target_ax.config.invert_x,
            invert_y: target_ax.config.invert_y,
        };
        let polar_mapper =
            tessellate_v2::PolarMapper::from_axes(al.plot_box, al.y_bounds, target_ax);
        for ann in &target_ax.annotations {
            if ann.text.is_empty() {
                continue;
            }
            let pos = if ann.in_axes_fraction {
                Some((
                    al.plot_box.x + ann.x * al.plot_box.width,
                    al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
                ))
            } else {
                match &target_ax.projection {
                    AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                        mapper.map_point(ann.x, ann.y)
                    }
                    AxesProjection::Polar => polar_mapper.map_polar(ann.x, ann.y),
                    AxesProjection::Geo {
                        projection,
                        center_lon,
                        ..
                    } => project_lonlat_shifted(ann.x, ann.y, *projection, *center_lon).and_then(
                        |[mx, my]| {
                            let geo_mapper = DataMapper2D {
                                plot_box: al.plot_box,
                                x_bounds: al.x_bounds,
                                y_bounds: al.y_bounds,
                                xscale: &ScaleKind::Linear,
                                yscale: &ScaleKind::Linear,
                                invert_x: target_ax.config.invert_x,
                                invert_y: target_ax.config.invert_y,
                            };
                            geo_mapper.map_point(mx, my)
                        },
                    ),
                    AxesProjection::Taylor {
                        quadrant, std_max, ..
                    } => {
                        let mut tm =
                            tessellate_v3::TaylorMapper::new(al.plot_box, al.y_bounds, *quadrant);
                        if let Some(smax) = std_max.filter(|v| v.is_finite() && *v > 0.0) {
                            tm.smax = smax;
                        }
                        tm.map_xy(ann.x, ann.y)
                    }
                    AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => None,
                }
            };
            if let Some((px, py)) = pos {
                let clip = if ann.effective_clip_on() {
                    Some(al.plot_box)
                } else {
                    None
                };
                tessellate_single_annotation(sb, ann, px, py, clip);
            }
        }
    };

    collect_for_axes(ax, al.x_bounds, al.y_bounds);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_for_axes(tx, al.x_bounds, tl.bounds);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_for_axes(ty, tl.bounds, al.y_bounds);
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => collect_for_axes(twin, al.x_bounds, tl.bounds),
            TwinKind::TwinY => collect_for_axes(twin, tl.bounds, al.y_bounds),
        }
    }
}

pub(super) fn tessellate_single_annotation(
    sb: &mut SceneBuilder<'_>,
    ann: &plotato_core::AnnotationSpec,
    px: f64,
    py: f64,
    clip: Option<Rect>,
) {
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return;
    }
    let theme = sb.theme;
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let rot = if ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let cy_offset =
        plotato_style::valign_center_y_with_linespacing(0.0, ann.valign, fs, n_lines, ls);
    let (sin_t, cos_t) = rot.to_radians().sin_cos();
    let rotate_pt = |lx: f64, ly: f64| -> (f64, f64) {
        (px + lx * cos_t - ly * sin_t, py + lx * sin_t + ly * cos_t)
    };
    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        let fam_stack = theme.font_family_stack();
        let (tw, th) = crate::text::measure_text_box_pt_styled(
            &ann.text,
            fs,
            ann.font_weight,
            ann.italic,
            ls,
            fam_stack.as_ref(),
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad > 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let (lx0, lx1) = match ann.align {
            TextAlign::Left => (-pad, tw + pad),
            TextAlign::Center => (-0.5 * tw - pad, 0.5 * tw + pad),
            TextAlign::Right => (-tw - pad, pad),
        };
        let ly0 = cy_offset - 0.5 * th - pad;
        let ly1 = cy_offset + 0.5 * th + pad;
        let bbox_lw = ann
            .bbox_linewidth
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.75);
        let rad = ann
            .bbox_radius_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        sb.begin_2d(clip);
        if rad > 0.0 {
            let local_rect = Rect::new(lx0, ly0, (lx1 - lx0).max(0.0), (ly1 - ly0).max(0.0));
            let poly: Vec<(f64, f64)> = rounded_rect_pts_2d(local_rect, rad)
                .into_iter()
                .map(|(lx, ly)| rotate_pt(lx, ly))
                .collect();
            if let Some(fc) = ann.bbox_facecolor {
                let fc_arr = color_to_arr(fc, 1.0);
                if fc_arr[3] > 0.0 {
                    sb.b2.push_convex_poly(&poly, fc_arr);
                }
            }
            if let Some(ec) = ann.bbox_edgecolor
                && bbox_lw > 0.0
            {
                let ec_arr = color_to_arr(ec, 1.0);
                if ec_arr[3] > 0.0 && !poly.is_empty() {
                    let mut closed = poly;
                    closed.push(closed[0]);
                    sb.b2.push_solid_polyline(&closed, bbox_lw, ec_arr);
                }
            }
        } else {
            let c0 = rotate_pt(lx0, ly0);
            let c1 = rotate_pt(lx1, ly0);
            let c2 = rotate_pt(lx1, ly1);
            let c3 = rotate_pt(lx0, ly1);
            if let Some(fc) = ann.bbox_facecolor {
                let fc_arr = color_to_arr(fc, 1.0);
                if fc_arr[3] > 0.0 {
                    sb.b2.push_quad(c0, c1, c2, c3, fc_arr);
                }
            }
            if let Some(ec) = ann.bbox_edgecolor
                && bbox_lw > 0.0
            {
                let ec_arr = color_to_arr(ec, 1.0);
                if ec_arr[3] > 0.0 {
                    sb.b2
                        .push_solid_polyline(&[c0, c1, c2, c3, c0], bbox_lw, ec_arr);
                }
            }
        }
        sb.flush_2d();
    }
    let (label_x, label_y) = rotate_pt(0.0, cy_offset);
    sb.labels.push(TextLabel {
        text: ann.text.clone(),
        x_pt: label_x,
        y_pt: label_y,
        font_size_pt: fs,
        weight: ann.font_weight,
        italic: ann.italic,
        color: ann.color.unwrap_or(theme.label_color),
        align: ann.align,
        rotation_deg: rot,
        border_color: ann.border_color,
        border_width_pt: if ann.border_width.is_finite() && ann.border_width > 0.0 {
            ann.border_width
        } else {
            0.0
        },
        bbox: None,
        linespacing: ann.linespacing,
    });
}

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
                pb,
                ax,
                &al.x_ticks,
                &al.y_ticks,
                al.grid_minor_x,
                al.grid_minor_y,
                theme,
                minor_alpha_ov,
                &mapper,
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

    // Curved celestial graticule + secondary frame overlays + beam/scalebar for FITS WCS axes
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
                wcs,
                al.x_bounds,
                al.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                has_img,
                theme,
                &mapper,
                false,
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

    // Twin X series & patches (shares host X, uses twin Y bounds)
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

    // Twin Y series & patches (shares host Y, uses twin X bounds)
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

    // Extra twins series & patches (independent y_bounds for TwinX, independent x_bounds for TwinY)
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
            pb,
            ax,
            &al.x_ticks,
            &al.y_ticks,
            al.show_x_ticklabels,
            al.show_y_ticklabels,
            al.tick_rotation_x,
            al.tick_rotation_y,
            (sx0, sx1),
            (sy0, sy1),
            x_spine_y,
            y_spine_x,
            al.x_tick_loc,
            al.y_tick_loc,
            al.tick_dir_x,
            al.tick_dir_y,
            al.tick_label_size_x,
            al.tick_label_size_y,
            theme,
            &mapper,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_cartesian_grid(
    b2: &mut MeshBuilder2D,
    pb: Rect,
    ax: &AxesSpec,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    grid_minor_x: bool,
    grid_minor_y: bool,
    theme: &Theme,
    minor_alpha_override: Option<f32>,
    mapper: &DataMapper2D<'_>,
) {
    let eff_grid_ls_base = ax.config.grid_linestyle.unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = ax
        .config
        .grid_linewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = ax
        .config
        .grid_alpha
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = ax.config.grid_linestyle_x.unwrap_or(eff_grid_ls_base);
    let grid_lw_x = ax
        .config
        .grid_linewidth_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x = ax
        .config
        .grid_alpha_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = ax.config.grid_color_x.unwrap_or(eff_grid_color_base);

    let grid_ls_y = ax.config.grid_linestyle_y.unwrap_or(eff_grid_ls_base);
    let grid_lw_y = ax
        .config
        .grid_linewidth_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y = ax
        .config
        .grid_alpha_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = ax.config.grid_color_y.unwrap_or(eff_grid_color_base);

    let show_grid_x = ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.grid_y.unwrap_or(theme.axes_grid);
    if show_grid_x && grid_ls_x != LineStyle::None && grid_lw_x > 0.0 && grid_alpha_x > 0.0 {
        let grid_col = color_to_arr(grid_color_x, grid_alpha_x);
        for t in &x_ticks.major {
            let px = mapper.map_x(t.value);
            if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                b2.push_polyline(
                    &[(px, pb.y), (px, pb.bottom())],
                    grid_lw_x,
                    grid_ls_x,
                    grid_col,
                );
            }
        }
    }
    if show_grid_y && grid_ls_y != LineStyle::None && grid_lw_y > 0.0 && grid_alpha_y > 0.0 {
        let grid_col = color_to_arr(grid_color_y, grid_alpha_y);
        for t in &y_ticks.major {
            let py = mapper.map_y(t.value);
            if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                b2.push_polyline(
                    &[(pb.x, py), (pb.right(), py)],
                    grid_lw_y,
                    grid_ls_y,
                    grid_col,
                );
            }
        }
    }

    let minor_alpha_x = minor_alpha_override.unwrap_or(grid_alpha_x * 0.55);
    let minor_lw_x = grid_lw_x * 0.75;
    if grid_minor_x && grid_ls_x != LineStyle::None && minor_alpha_x > 0.0 && minor_lw_x > 0.0 {
        let minor_col = color_to_arr(grid_color_x, minor_alpha_x);
        for &mv in &x_ticks.minor {
            let px = mapper.map_x(mv);
            if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                b2.push_polyline(
                    &[(px, pb.y), (px, pb.bottom())],
                    minor_lw_x,
                    grid_ls_x,
                    minor_col,
                );
            }
        }
    }
    let minor_alpha_y = minor_alpha_override.unwrap_or(grid_alpha_y * 0.55);
    let minor_lw_y = grid_lw_y * 0.75;
    if grid_minor_y && grid_ls_y != LineStyle::None && minor_alpha_y > 0.0 && minor_lw_y > 0.0 {
        let minor_col = color_to_arr(grid_color_y, minor_alpha_y);
        for &mv in &y_ticks.minor {
            let py = mapper.map_y(mv);
            if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                b2.push_polyline(
                    &[(pb.x, py), (pb.right(), py)],
                    minor_lw_y,
                    grid_ls_y,
                    minor_col,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_cartesian_ticks(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    pb: Rect,
    ax: &AxesSpec,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    show_x_ticklabels: bool,
    show_y_ticklabels: bool,
    tick_rotation_x: f64,
    tick_rotation_y: f64,
    sx_span: (f64, f64),
    sy_span: (f64, f64),
    x_spine_y: f64,
    y_spine_x: f64,
    x_tick_loc: Option<Side>,
    y_tick_loc: Option<Side>,
    tick_dir_x: Option<TickDirection>,
    tick_dir_y: Option<TickDirection>,
    tick_label_size_x: Option<f64>,
    tick_label_size_y: Option<f64>,
    theme: &Theme,
    mapper: &DataMapper2D<'_>,
) {
    let dir_x = tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = ax.config.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = ax.config.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        ax.config
            .xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        ax.config
            .ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = ax
        .config
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = ax
        .config
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let x_major_px: Vec<f64> = x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x(t.value))
        .filter(|px| px.is_finite() && *px >= sx_span.0 - 0.5 && *px <= sx_span.1 + 0.5)
        .collect();
    let y_major_py: Vec<f64> = y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y(t.value))
        .filter(|py| py.is_finite() && *py >= sy_span.0 - 0.5 && *py <= sy_span.1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_px, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_py, pb.height);
    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = ax.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax.config.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = ax.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax.config.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if ax.config.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if ax.config.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let x_minor_px: Vec<f64> = x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x(v))
        .filter(|px| px.is_finite() && *px >= sx_span.0 - 0.5 && *px <= sx_span.1 + 0.5)
        .collect();
    let y_minor_py: Vec<f64> = y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y(v))
        .filter(|py| py.is_finite() && *py >= sy_span.0 - 0.5 && *py <= sy_span.1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_px, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_py, pb.height);
    let fs_x = tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let fs_y = tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_c_x = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let tick_c_y = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let minor_tick_c_x = ax.config.tick_minor_color_x.unwrap_or(tick_c_x);
    let minor_tick_c_y = ax.config.tick_minor_color_y.unwrap_or(tick_c_y);
    let tick_lbl_c_x = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let tick_lbl_c_y = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let tick_col_x = color_to_arr(tick_c_x, 1.0);
    let tick_col_y = color_to_arr(tick_c_y, 1.0);
    let minor_tick_col_x = color_to_arr(minor_tick_c_x, 1.0);
    let minor_tick_col_y = color_to_arr(minor_tick_c_y, 1.0);

    let tick_w_x_font = ax.config.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = ax.config.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;
    let tick_bold_y = tick_w_y_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(x_tick_loc, ax.config.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        show_x_ticklabels,
        x_tick_loc,
        ax.config.xtick_loc,
        ax.config.xtick_label_loc,
    );
    let x_bot_y = x_spine_y;
    let x_top_y = resolve_spine_coord(pb, Side::Top, &ax.config.spine_offsets);

    for t in &x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < sx_span.0 - 0.5 || px > sx_span.1 + 0.5 {
            continue;
        }
        if major_len_x > 0.0 && major_w_x > 0.0 {
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, major_len_x, dir_x, true);
                b2.push_line_segment(px, y1, px, y2, major_w_x, tick_col_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, major_len_x, dir_x, false);
                b2.push_line_segment(px, y1, px, y2, major_w_x, tick_col_x);
            }
        }

        if (x_lbls_bot || x_lbls_top) && !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, fs_x, tick_bold_x);
            let rot = if tick_rotation_x.is_finite() {
                -tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let ay = x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                let al = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: ay,
                    font_size_pt: fs_x,
                    weight: tick_w_x_font,
                    color: tick_lbl_c_x,
                    align: al,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let ay = x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                let al = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: ay,
                    font_size_pt: fs_x,
                    weight: tick_w_x_font,
                    color: tick_lbl_c_x,
                    align: al,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && (x_ticks_bot || x_ticks_top)
    {
        for &mv in &x_ticks.minor {
            let px = mapper.map_x(mv);
            if !px.is_finite() || px < sx_span.0 - 0.5 || px > sx_span.1 + 0.5 {
                continue;
            }
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, minor_len_x, dir_x, true);
                b2.push_line_segment(px, y1, px, y2, minor_w_x, minor_tick_col_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, minor_len_x, dir_x, false);
                b2.push_line_segment(px, y1, px, y2, minor_w_x, minor_tick_col_x);
            }
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(y_tick_loc, ax.config.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        show_y_ticklabels,
        y_tick_loc,
        ax.config.ytick_loc,
        ax.config.ytick_label_loc,
    );
    let y_left_x = y_spine_x;
    let y_right_x = resolve_spine_coord(pb, Side::Right, &ax.config.spine_offsets);

    for t in &y_ticks.major {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < sy_span.0 - 0.5 || py > sy_span.1 + 0.5 {
            continue;
        }
        if major_len_y > 0.0 && major_w_y > 0.0 {
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, major_len_y, dir_y, false);
                b2.push_line_segment(x1, py, x2, py, major_w_y, tick_col_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, major_len_y, dir_y, true);
                b2.push_line_segment(x1, py, x2, py, major_w_y, tick_col_y);
            }
        }

        if (y_lbls_left || y_lbls_right) && !t.label.is_empty() {
            let rot = if tick_rotation_y.is_finite() {
                -tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = estimate_text_size(&t.label, fs_y, tick_bold_y);
            let sin_t = rot.to_radians().sin().abs();
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot.abs() - 90.0).abs() < 1.0 {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: fs_y,
                    weight: tick_w_y_font,
                    color: tick_lbl_c_y,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot.abs() - 90.0).abs() < 1.0 {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: fs_y,
                    weight: tick_w_y_font,
                    color: tick_lbl_c_y,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && (y_ticks_left || y_ticks_right)
    {
        for &mv in &y_ticks.minor {
            let py = mapper.map_y(mv);
            if !py.is_finite() || py < sy_span.0 - 0.5 || py > sy_span.1 + 0.5 {
                continue;
            }
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, minor_len_y, dir_y, false);
                b2.push_line_segment(x1, py, x2, py, minor_w_y, minor_tick_col_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, minor_len_y, dir_y, true);
                b2.push_line_segment(x1, py, x2, py, minor_w_y, minor_tick_col_y);
            }
        }
    }
}

fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

pub(crate) fn tick_endpoints(
    pos: f64,
    size: f64,
    dir: TickDirection,
    positive_outward: bool,
) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_wcs_graticules(
    b2: &mut MeshBuilder2D,
    wcs: &WcsSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    has_img: bool,
    theme: &Theme,
    mapper: &DataMapper2D<'_>,
    need_primary_struct: bool,
) -> Option<WcsGridOverlay> {
    let mut pts = Vec::with_capacity(64);
    let draw_primary = wcs.show_grid && wcs.grid_alpha > 0.0;
    let primary_grid = if draw_primary || need_primary_struct {
        let wcs_grid =
            plotato_geo::compute_wcs_grid(wcs, x_bounds, y_bounds, invert_x, invert_y, 5);
        if draw_primary {
            let ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
            if ls != LineStyle::None {
                let base_col = wcs
                    .grid_color_hex
                    .as_deref()
                    .and_then(|h| Color::from_hex(h).ok())
                    .unwrap_or_else(|| {
                        if has_img {
                            Color::WHITE
                        } else {
                            theme.grid_color
                        }
                    });
                let grid_col = color_to_arr(base_col, wcs.grid_alpha);
                let grid_lw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
                    wcs.grid_linewidth
                } else {
                    theme.grid_linewidth.max(0.55)
                };
                for line in &wcs_grid.grid_polylines {
                    pts.clear();
                    for &(px, py) in line {
                        if let Some(mp) = mapper.map_point(px, py) {
                            pts.push(mp);
                        }
                    }
                    if pts.len() >= 2 {
                        b2.push_polyline(&pts, grid_lw, ls, grid_col);
                    }
                }
            }
        }
        Some(wcs_grid)
    } else {
        None
    };

    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let ov_ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dotted);
        if ov_ls == LineStyle::None {
            continue;
        }
        let ov_base = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| Color::from_hex("#00D4FF").unwrap_or(Color::WHITE));
        let ov_col = color_to_arr(ov_base, overlay.grid_alpha);
        let ov_lw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            0.6
        };
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs, overlay, x_bounds, y_bounds, invert_x, invert_y, 5,
        );
        for line in &og.grid_polylines {
            pts.clear();
            for &(px, py) in line {
                if let Some(mp) = mapper.map_point(px, py) {
                    pts.push(mp);
                }
            }
            if pts.len() >= 2 {
                b2.push_polyline(&pts, ov_lw, ov_ls, ov_col);
            }
        }
    }

    primary_grid
}

fn tessellate_wcs_beam(
    b2: &mut MeshBuilder2D,
    wcs: &WcsSpec,
    beam: &WcsBeamSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    has_img: bool,
    theme: &Theme,
) {
    let pb = al.plot_box;
    if pb.width <= 0.0
        || pb.height <= 0.0
        || !beam.major_deg.is_finite()
        || !beam.minor_deg.is_finite()
        || beam.major_deg <= 0.0
        || beam.minor_deg <= 0.0
    {
        return;
    }

    let x_span_px = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-9);
    let y_span_px = (al.y_bounds.1 - al.y_bounds.0).abs().max(1e-9);
    let pt_per_px_x = pb.width / x_span_px;
    let pt_per_px_y = pb.height / y_span_px;
    let pt_per_px = 0.5 * (pt_per_px_x + pt_per_px_y);

    let mid_px = 0.5 * (al.x_bounds.0 + al.x_bounds.1);
    let mid_py = 0.5 * (al.y_bounds.0 + al.y_bounds.1);
    let (mid_scale, _) = wcs.local_scale_and_north(mid_px, mid_py);
    let est_r = (0.5 * beam.major_deg.max(beam.minor_deg) / mid_scale * pt_per_px)
        .clamp(2.0, 0.35 * pb.width.min(pb.height));

    let corner = beam.corner.trim().to_ascii_lowercase();
    let is_right = corner.contains("right");
    let is_top = corner.contains("top");
    let pad_x = beam.pad_frac.clamp(0.0, 0.4) * pb.width;
    let pad_y = beam.pad_frac.clamp(0.0, 0.4) * pb.height;
    let box_pad = if beam.frame { 4.0 } else { 0.0 };

    let cx_pt = if is_right {
        pb.right() - pad_x - est_r - box_pad
    } else {
        pb.x + pad_x + est_r + box_pad
    };
    let cy_pt = if is_top {
        pb.y + pad_y + est_r + box_pad
    } else {
        pb.bottom() - pad_y - est_r - box_pad
    };

    let tx = ((cx_pt - pb.x) / pb.width).clamp(0.0, 1.0);
    let ty = (1.0 - (cy_pt - pb.y) / pb.height).clamp(0.0, 1.0);
    let tx_d = if ax.config.invert_x { 1.0 - tx } else { tx };
    let ty_d = if ax.config.invert_y { 1.0 - ty } else { ty };
    let cx_px = al.x_bounds.0 + tx_d * (al.x_bounds.1 - al.x_bounds.0);
    let cy_px = al.y_bounds.0 + ty_d * (al.y_bounds.1 - al.y_bounds.0);

    let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(cx_px, cy_px);
    let a_pt =
        (0.5 * beam.major_deg / deg_per_px * pt_per_px).clamp(1.5, 0.35 * pb.width.min(pb.height));
    let b_pt =
        (0.5 * beam.minor_deg / deg_per_px * pt_per_px).clamp(1.5, 0.35 * pb.width.min(pb.height));

    // North direction in canvas space (+x right, +y down)
    let sx_c = if ax.config.invert_x { -1.0 } else { 1.0 } * pt_per_px_x;
    let sy_c = if ax.config.invert_y { 1.0 } else { -1.0 } * pt_per_px_y;
    let vx = nx_px * sx_c;
    let vy = ny_px * sy_c;
    let north_angle = vy.atan2(vx);

    let flip = (if ax.config.invert_x { -1.0 } else { 1.0 })
        * (if ax.config.invert_y { -1.0 } else { 1.0 });
    let det = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
    let pa_sign = if det * flip <= 0.0 { 1.0 } else { -1.0 };
    let rot_angle = north_angle - pa_sign * beam.pa_deg.to_radians();

    let (sin_r, cos_r) = rot_angle.sin_cos();
    let u_maj = (cos_r, sin_r);
    let u_min = (-sin_r, cos_r);

    let segs = 48usize;
    let mut poly = Vec::with_capacity(segs + 1);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..segs {
        let ang = (i as f64 / segs as f64) * TAU;
        let (sa, ca) = ang.sin_cos();
        let ex = a_pt * ca;
        let ey = b_pt * sa;
        let px = cx_pt + ex * u_maj.0 + ey * u_min.0;
        let py = cy_pt + ex * u_maj.1 + ey * u_min.1;
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
        poly.push((px, py));
    }

    if beam.frame {
        let fx = min_x - box_pad;
        let fy = min_y - box_pad;
        let fw = (max_x - min_x) + 2.0 * box_pad;
        let fh = (max_y - min_y) + 2.0 * box_pad;
        let frame_bg = ax.config.facecolor.unwrap_or(Color::WHITE).with_alpha(0.82);
        b2.push_rect(fx, fy, fw, fh, color_to_arr(frame_bg, 1.0));
        b2.push_rect_outline(
            fx,
            fy,
            fw,
            fh,
            0.6,
            color_to_arr(theme.axes_edgecolor, 0.85),
        );
    }

    let default_fill = if beam.frame {
        Color::from_hex("#CBD5E1").unwrap_or(Color::WHITE)
    } else if has_img {
        Color::WHITE.with_alpha(0.75)
    } else {
        Color::from_hex("#94A3B8").unwrap_or(theme.axes_edgecolor)
    };
    let default_edge = if beam.frame || !has_img {
        theme.axes_edgecolor
    } else {
        Color::WHITE
    };

    let fill_col = beam
        .facecolor_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_fill);
    let edge_col = beam
        .edgecolor_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_edge);

    b2.push_convex_poly(&poly, color_to_arr(fill_col, 0.90));
    if let Some(&first) = poly.first() {
        poly.push(first);
    }
    b2.push_solid_polyline(&poly, 0.85, color_to_arr(edge_col, 1.0));
}

fn tessellate_wcs_scalebar(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    wcs: &WcsSpec,
    sb_spec: &WcsScalebarSpec,
    al: &AxesLayout,
    has_img: bool,
    theme: &Theme,
) {
    let pb = al.plot_box;
    if pb.width <= 0.0
        || pb.height <= 0.0
        || !sb_spec.length_deg.is_finite()
        || sb_spec.length_deg <= 0.0
    {
        return;
    }

    let mid_px = 0.5 * (al.x_bounds.0 + al.x_bounds.1);
    let mid_py = 0.5 * (al.y_bounds.0 + al.y_bounds.1);
    let (deg_per_px, _) = wcs.local_scale_and_north(mid_px, mid_py);
    let x_span_px = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-9);
    let pt_per_px_x = pb.width / x_span_px;
    let bar_px = sb_spec.length_deg / deg_per_px;
    let bar_len_pt = (bar_px * pt_per_px_x).clamp(6.0, pb.width * 0.85);

    let lbl_text = sb_spec
        .label
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format_angular_length(sb_spec.length_deg));
    let (tw, th) = estimate_text_size(&lbl_text, theme.tick_label_size, false);

    let corner = sb_spec.corner.trim().to_ascii_lowercase();
    let is_left = corner.contains("left");
    let is_top = corner.contains("top");
    let pad_x = sb_spec.pad_frac.clamp(0.0, 0.4) * pb.width;
    let pad_y = sb_spec.pad_frac.clamp(0.0, 0.4) * pb.height;

    let box_pad_x = 5.0;
    let box_pad_y = 4.0;
    let tick_h = 2.5;
    let gap = 3.0;
    let inner_w = bar_len_pt.max(tw);
    let inner_h = th + gap + tick_h;
    let box_w = inner_w + 2.0 * box_pad_x;
    let box_h = inner_h + 2.0 * box_pad_y;

    let bx = if is_left {
        pb.x + pad_x
    } else {
        pb.right() - pad_x - box_w
    };
    let by = if is_top {
        pb.y + pad_y
    } else {
        pb.bottom() - pad_y - box_h
    };

    if sb_spec.frame {
        let frame_bg = Color::WHITE.with_alpha(0.82);
        b2.push_rect(bx, by, box_w, box_h, color_to_arr(frame_bg, 1.0));
        b2.push_rect_outline(
            bx,
            by,
            box_w,
            box_h,
            0.6,
            color_to_arr(theme.axes_edgecolor, 0.85),
        );
    }

    let default_col = if sb_spec.frame || !has_img {
        theme.axes_edgecolor
    } else {
        Color::WHITE
    };
    let bar_color = sb_spec
        .color_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_col);
    let bar_arr = color_to_arr(bar_color, 1.0);
    let lw = if sb_spec.linewidth.is_finite() && sb_spec.linewidth > 0.0 {
        sb_spec.linewidth
    } else {
        1.8
    };

    let cx = bx + 0.5 * box_w;
    let x0 = cx - 0.5 * bar_len_pt;
    let x1 = cx + 0.5 * bar_len_pt;
    let bar_y = by + box_h - box_pad_y - tick_h;

    b2.push_line_segment(x0, bar_y, x1, bar_y, lw, bar_arr);
    let tick_lw = lw.min(1.2);
    b2.push_line_segment(x0, bar_y - tick_h, x0, bar_y + tick_h, tick_lw, bar_arr);
    b2.push_line_segment(x1, bar_y - tick_h, x1, bar_y + tick_h, tick_lw, bar_arr);

    labels.push(TextLabel {
        text: lbl_text,
        x_pt: cx,
        y_pt: by + box_pad_y + 0.5 * th,
        font_size_pt: theme.tick_label_size,
        weight: FontWeight::Normal,
        color: bar_color,
        align: TextAlign::Center,
        rotation_deg: 0.0,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
    });
}
