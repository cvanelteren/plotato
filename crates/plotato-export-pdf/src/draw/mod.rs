//! Vector and raster PDF drawing primitives for Plotato via `krilla`.

mod axes_2d;
mod display_list;
mod geo;
mod geo_series;
mod guides;
mod patches;
mod polar_taylor;
mod primitives;
mod projection_3d;
mod projection_3d_layers;
mod series_2d;

pub(super) mod prelude {
    pub(crate) use std::borrow::Cow;
    pub(crate) use std::f64::consts::TAU;

    pub(crate) use glam::Vec3;
    pub(crate) use krilla::color::rgb;
    pub(crate) use krilla::geom::{Path, PathBuilder, Rect as KRect, Size, Transform};
    pub(crate) use krilla::image::Image;
    pub(crate) use krilla::num::NormalizedF32;
    pub(crate) use krilla::paint::{Fill, FillRule, LineCap, LineJoin, Stroke, StrokeDash};
    pub(crate) use krilla::surface::Surface;
    pub(crate) use plotato_core::{
        AnnotationSpec, AxesProjection, AxesSpec, Camera3D, ColorNorm, ColorbarExtend, FigureSpec,
        FormatterSpec, Interpolation, LegendSwatchKind, PatchSpec, ScaleKind, SeriesSpec, Side,
        StepMode, TickLoc, build_barb_geometry, compute_box_stats, compute_contours,
        compute_geo_streamlines, compute_hexbin, compute_histogram, compute_streamlines,
        compute_ticks, compute_ticks_with_spec, compute_tricontour_filled_bands,
        compute_tricontours, compute_violin_stats, delaunay_triangulate, format_tick_with_spec,
        resolve_barb_flip, resolve_barb_scalar_bounds, resolve_stream_segment_linewidth,
        sample_regular_grid_2d, scale_forward, scale_inverse, scale_normalize,
        stream_arrow_anchors,
    };
    pub(crate) use plotato_geo::{
        GeoProjection, WcsSpec, graticule_lines, lonlat_to_sphere3d, project_lonlat,
        project_lonlat_shifted, project_polyline_lonlat_shifted, projection_bounds,
        projection_extent_boundary, transform_vector, world_borders, world_coastlines,
        world_innerborders, world_lakes, world_rivers,
    };
    pub(crate) use plotato_layout::{
        AxesLayout, ColorbarLayout, LayoutResult, LegendLayout, Rect, resolve_x_tick_label_sides,
        resolve_x_tick_sides, resolve_y_tick_label_sides, resolve_y_tick_sides,
    };
    pub(crate) use plotato_style::{
        Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign,
        Theme, TickDirection, clip_arrow_tail_to_text_bbox_styled_for_mode, estimate_text_size,
    };

    pub(crate) use crate::PdfError;
    pub(crate) use crate::font::{
        FontPack, draw_annotation_styled, draw_positioned_text, draw_positioned_text_with_halo,
        draw_text_anchored,
    };
}

use axes_2d::render_axes_2d;
use geo::{GeoRenderConfig, render_axes_geo};
use guides::{render_colorbar, render_legend};
use polar_taylor::{render_axes_polar, render_axes_taylor};
use prelude::*;
use primitives::{draw_annotation, fill_rect, fill_stroke_rect, stroke_line};
use projection_3d::{render_axes_3d, render_axes_globe3d};

pub(crate) fn render_page(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    layout: &LayoutResult,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let theme = &layout.theme;

    // 1. Figure background
    if theme.figure_facecolor.a > 0.0 {
        fill_rect(
            surface,
            Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt),
            theme.figure_facecolor,
        );
    }

    // 2. Render each axes (and recursively attached panels and non-figure insets)
    for ax_layout in &layout.axes {
        let Some(ax_spec) = spec.axes_ref(ax_layout.axes_id) else {
            continue;
        };
        render_axes(surface, spec, ax_spec, ax_layout, theme, fonts)?;
    }

    // 2b. Render figure-relative overlays (`bounds_in_figure == true`) AFTER all grid hosts
    // in global monotonic creation order (`inset.axes.id`).
    render_all_figure_insets(surface, spec, layout, theme, fonts)?;

    // 3. Suptitle & spanning labels
    if let Some(ref sup) = layout.suptitle {
        draw_positioned_text(surface, fonts, sup);
    }
    for span in &layout.span_labels {
        draw_positioned_text(surface, fonts, span);
    }

    // 4. Colorbars
    for cb in &layout.colorbars {
        render_colorbar(surface, spec, cb, theme, fonts);
    }

    // 5. Legends
    for leg in &layout.legends {
        render_legend(surface, leg, theme, fonts);
    }

    // 6. Figure-level annotations (`fig.text`)
    for ann in &spec.annotations {
        let px = ann.x * layout.figure_width_pt;
        let py = (1.0 - ann.y) * layout.figure_height_pt;
        draw_annotation(surface, fonts, ann, px, py, theme);
    }

    Ok(())
}

fn render_axes(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ax_layout: &AxesLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    match &ax_spec.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            render_axes_2d(surface, spec, ax_spec, ax_layout, theme, fonts)?;
        }
        AxesProjection::ThreeD(cam) => {
            render_axes_3d(surface, spec, ax_spec, ax_layout, cam, theme, fonts)?;
        }
        AxesProjection::Polar => {
            render_axes_polar(surface, spec, ax_spec, ax_layout, theme, fonts)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
            lon_lines,
            lat_lines,
            ..
        } => {
            let geo_cfg = GeoRenderConfig {
                projection: *projection,
                show_coastlines: *show_coastlines,
                show_graticules: *show_graticules,
                ocean_color: *ocean_color,
                land_color: *land_color,
                show_borders: *show_borders,
                show_rivers: *show_rivers,
                center_lon: *center_lon,
                lonlim: *lonlim,
                latlim: *latlim,
                boundinglat: *boundinglat,
                lon_step: *lon_step,
                lat_step: *lat_step,
                lon_lines: lon_lines.as_deref(),
                lat_lines: lat_lines.as_deref(),
                show_lakes: *show_lakes,
                round_boundary: *round_boundary,
                show_minor_graticules: *show_minor_graticules,
                coast_color: *coast_color,
                border_color: *border_color,
                river_color: *river_color,
                lake_color: *lake_color,
                show_innerborders: *show_innerborders,
                innerborders_color: *innerborders_color,
            };
            render_axes_geo(surface, spec, ax_spec, ax_layout, &geo_cfg, theme, fonts)?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
        } => {
            render_axes_globe3d(
                surface,
                spec,
                ax_spec,
                ax_layout,
                camera,
                *show_coastlines,
                *show_graticules,
                *ocean_color,
                *land_color,
                *show_borders,
                *show_rivers,
                theme,
                fonts,
            )?;
        }
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            render_axes_taylor(
                surface,
                spec,
                ax_spec,
                ax_layout,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
                theme,
                fonts,
            )?;
        }
    }

    for (inset_spec, inset_layout) in ax_spec.insets.iter().zip(ax_layout.insets.iter()) {
        if inset_spec.bounds_in_figure {
            continue;
        }
        render_single_inset_pdf(surface, spec, inset_spec, inset_layout, theme, fonts)?;
    }

    for (panel_spec, panel_layout) in ax_spec.panels.iter().zip(ax_layout.panels.iter()) {
        render_axes(
            surface,
            spec,
            &panel_spec.axes,
            &panel_layout.axes,
            theme,
            fonts,
        )?;
    }

    Ok(())
}

fn render_single_inset_pdf(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    inset_spec: &plotato_core::InsetSpec,
    inset_layout: &plotato_layout::InsetLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let ind_lw = inset_spec
        .indicator_linewidth
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.9);
    let ind_fc = inset_spec.indicator_facecolor.filter(|fc| fc.a > 0.0);
    if let Some(ind_rect) = inset_layout.indicator_rect {
        let stroke =
            (inset_spec.indicator_color.a > 0.0).then_some((inset_spec.indicator_color, ind_lw));
        if ind_fc.is_some() || stroke.is_some() {
            fill_stroke_rect(surface, ind_rect, ind_fc, stroke);
        }
    }
    if !inset_layout.connectors.is_empty() && inset_spec.indicator_color.a > 0.0 {
        let conn_col = inset_spec.indicator_color;
        let dash: Vec<f64> = if inset_spec.indicator_dashed {
            LineStyle::Dashed.dash_array(ind_lw)
        } else {
            Vec::new()
        };
        for &(p0, p1) in &inset_layout.connectors {
            stroke_line(
                surface,
                p0[0],
                p0[1],
                p1[0],
                p1[1],
                conn_col,
                ind_lw,
                &dash,
                LineCap::Butt,
            );
        }
    }
    render_axes(
        surface,
        spec,
        &inset_spec.axes,
        &inset_layout.axes,
        theme,
        fonts,
    )
}

fn render_all_figure_insets(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    layout: &LayoutResult,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    fn collect<'a>(
        ax_spec: &'a AxesSpec,
        ax_layout: &'a AxesLayout,
        out_list: &mut Vec<(
            usize,
            &'a plotato_core::InsetSpec,
            &'a plotato_layout::InsetLayout,
        )>,
    ) {
        for (panel_spec, panel_layout) in ax_spec.panels.iter().zip(ax_layout.panels.iter()) {
            collect(&panel_spec.axes, &panel_layout.axes, out_list);
        }
        for (inset_spec, inset_layout) in ax_spec.insets.iter().zip(ax_layout.insets.iter()) {
            if inset_spec.bounds_in_figure {
                out_list.push((inset_spec.axes.id, inset_spec, inset_layout));
            }
            collect(&inset_spec.axes, &inset_layout.axes, out_list);
        }
    }

    let mut fig_insets = Vec::new();
    for ax_layout in &layout.axes {
        if let Some(ax_spec) = spec.axes_ref(ax_layout.axes_id) {
            collect(ax_spec, ax_layout, &mut fig_insets);
        }
    }
    fig_insets.sort_by_key(|(id, _, _)| *id);
    for (_, inset_spec, inset_layout) in fig_insets {
        render_single_inset_pdf(surface, spec, inset_spec, inset_layout, theme, fonts)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::geo::orthographic_clip_polygon;
    use super::*;

    fn ring_signed_area_2d(pts: &[[f64; 2]]) -> f64 {
        let n = pts.len();
        if n < 3 {
            return 0.0;
        }
        let mut s = 0.0_f64;
        for i in 0..n {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % n];
            s += p0[0] * p1[1] - p1[0] * p0[1];
        }
        0.5 * s
    }

    #[test]
    fn orthographic_clip_polygon_closes_short_limb_without_pole_bridging() {
        let views = [
            (0.0, 20.0),
            (0.0, 45.0),
            (-55.0, 28.0),
            (-20.0, 35.0),
            (60.0, 20.0),
            (100.0, 30.0),
            (-150.0, 45.0),
            (30.0, -30.0),
        ];

        for (clon, clat) in views {
            for (idx, poly) in world_coastlines().iter().enumerate() {
                let clipped = orthographic_clip_polygon(poly, clon, clat);
                for ring in &clipped.fills {
                    assert!(
                        ring.len() >= 3,
                        "view ({clon}, {clat}) poly[{idx}] ring too short"
                    );
                    let area = ring_signed_area_2d(ring);
                    // All Natural Earth polygons are CW (negative signed area in lon/lat).
                    // If a ring accidentally closed along the complementary long limb arc,
                    // its signed area would invert to positive (spanning most of the disc).
                    assert!(
                        area <= 1e-4,
                        "view ({clon}, {clat}) poly[{idx}] inverted winding area={area:.4} (bridged complementary limb!)"
                    );
                }
            }
        }
    }
}
