//! Direct `tiny-skia` CPU rasterization of `AxesProjection::Geo` axes and series,
//! matching `plotato-export-svg/src/geo/` map layers, graticules, and overlays.

mod cache;
mod layers;
mod sink;

use std::sync::Arc;

use plotato_core::geo_plots::marks::{
    GeoCtx, is_cpu_direct_geo_grid, is_cpu_direct_geo_series_supported, try_lower_geo_patch,
    try_lower_geo_series,
};
use plotato_core::{AxesSpec, FigureSpec, GeoProjection, PatchSpec, ScaleKind, SeriesSpec};
use plotato_geo::geo_marks::resolve_graticule_steps;
use plotato_geo::projection_extent_boundary;
use plotato_layout::AxesLayout;
use plotato_style::{Color, Theme};
use resvg::tiny_skia::{FillRule, LineJoin, Mask, Pixmap, Stroke, Transform};

use crate::WgpuError;
use crate::text::TextLabel;

use super::RenderCtx;
use super::primitives::{
    DirectMapper, push_positioned_label, series_zorder, solid_paint, to_skia_color,
};

use cache::{
    CachedStrokeLayer, GeoCpuKey, RleCoverage, lookup_cpu_geo_layers, store_cpu_geo_layers,
};
use layers::{GeoDrawCtx, build_closed_geo_path, render_geo_edge_labels, render_geo_static_layers};
use sink::CpuGeoSink;

#[derive(Debug, Clone, Copy)]
pub(super) struct GeoDirectOptions<'a> {
    pub projection: GeoProjection,
    pub show_coastlines: bool,
    pub show_graticules: bool,
    pub show_borders: bool,
    pub show_rivers: bool,
    pub ocean_color: Option<Color>,
    pub land_color: Option<Color>,
    pub center_lon: f64,
    pub lonlim: Option<(f64, f64)>,
    pub latlim: Option<(f64, f64)>,
    pub boundinglat: Option<f64>,
    pub lon_step: Option<f64>,
    pub lat_step: Option<f64>,
    pub lon_lines: Option<&'a [f64]>,
    pub lat_lines: Option<&'a [f64]>,
    pub show_lakes: bool,
    pub round_boundary: bool,
    pub show_minor_graticules: Option<bool>,
    pub coast_color: Option<Color>,
    pub border_color: Option<Color>,
    pub river_color: Option<Color>,
    pub lake_color: Option<Color>,
    pub show_innerborders: bool,
    pub innerborders_color: Option<Color>,
}

pub(super) struct GeoAxesInput<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) ax: &'a AxesSpec,
    pub(super) al: &'a AxesLayout,
    pub(super) opts: &'a GeoDirectOptions<'a>,
}

pub(super) fn is_geo_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    is_cpu_direct_geo_series_supported(spec, theme, series)
}

pub(super) fn is_geo_patch_supported(patch: &PatchSpec) -> bool {
    matches!(patch, PatchSpec::Polygon { .. } | PatchSpec::Circle { .. })
}

pub(super) fn render_axes_geo_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    input: &GeoAxesInput<'_>,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let (spec, ax, al, opts) = (input.spec, input.ax, input.al, input.opts);
    let theme = ctx.theme;
    let mapper = DirectMapper::new(
        al.plot_box,
        (al.x_bounds, al.y_bounds),
        (&ScaleKind::Linear, &ScaleKind::Linear),
        (ax.config.invert_x, ax.config.invert_y),
        &ax.config.color_norm,
        (ctx.sx, ctx.sy),
    );

    let projection = opts.projection;
    let center_lon = opts.center_lon;
    let max_jump_px =
        ((al.plot_box.width.max(al.plot_box.height) * ctx.sx.max(ctx.sy)) * 0.45) as f32;
    let pixmap_wh = (pixmap.width(), pixmap.height());

    let cache_key = GeoCpuKey::from_inputs(opts, &mapper, max_jump_px, pixmap_wh);
    let mut layers = lookup_cpu_geo_layers(&cache_key);
    let mut dirty = false;

    let boundary_arc = if let Some(ref cached) = layers.boundary_path {
        Arc::clone(cached)
    } else {
        let boundary = projection_extent_boundary(
            projection,
            center_lon,
            opts.lonlim,
            opts.latlim,
            opts.boundinglat,
            opts.round_boundary,
        );
        let arc = Arc::new(build_closed_geo_path(&boundary, &mapper));
        layers.boundary_path = Some(Arc::clone(&arc));
        dirty = true;
        arc
    };
    let Some(boundary_path) = boundary_arc.as_ref() else {
        if dirty {
            store_cpu_geo_layers(cache_key, &layers);
        }
        return Ok(());
    };

    let geo = GeoCtx {
        projection,
        center_lon,
        lonlim: opts.lonlim,
        latlim: opts.latlim,
        boundinglat: opts.boundinglat,
        round_boundary: opts.round_boundary,
        extent_clip: false,
    };

    if let Some(ref rle) = layers.boundary_rle {
        rle.write_to_mask(clip_mask);
    } else {
        clip_mask.data_mut().fill(0);
        clip_mask.fill_path(
            boundary_path,
            FillRule::Winding,
            true,
            Transform::identity(),
        );
        if let Some(rle) = RleCoverage::from_mask(clip_mask) {
            layers.boundary_rle = Some(Arc::new(rle));
            dirty = true;
        }
    }

    // 1. Ocean fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let ocean = opts.ocean_color.unwrap_or(bg);
    if ocean.a > 0.0 {
        if let Some(ref rle) = layers.boundary_rle {
            rle.composite_over_unclipped(pixmap, to_skia_color(ocean, 1.0));
        } else {
            let paint = solid_paint(ocean, 1.0, true);
            pixmap.fill_path(
                boundary_path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    let (lon_step, lat_step) = resolve_graticule_steps(
        projection,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
        opts.lon_step,
        opts.lat_step,
    );

    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    // 2. Filled 2D gridded overlays underneath land polygons
    for &idx in &series_order {
        if is_cpu_direct_geo_grid(&ax.series[idx]) {
            let mut sink =
                CpuGeoSink::new(pixmap, &mapper, ctx, projection, max_jump_px, clip_mask);
            try_lower_geo_series(
                spec,
                &ax.series[idx],
                geo,
                &ax.config.color_norm,
                ax.config.hatch,
                theme,
                &mut sink,
            )
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        }
    }

    let gctx = GeoDrawCtx {
        geo,
        opts,
        mapper: &mapper,
        ctx,
        max_jump_px,
        clip_mask,
    };

    // 3-6. Land, lakes, vector features (rivers, borders, innerborders, coastlines), graticules
    render_geo_static_layers(
        pixmap,
        (bg, ocean),
        (lon_step, lat_step),
        &gctx,
        &mut layers,
        &mut dirty,
    );

    // 7. Projected polygon patches
    for patch in &ax.patches {
        if matches!(patch, PatchSpec::Polygon { .. }) {
            let mut sink =
                CpuGeoSink::new(pixmap, &mapper, ctx, projection, max_jump_px, clip_mask);
            try_lower_geo_patch(patch, geo, theme, &mut sink);
        }
    }

    // 8. Non-filled overlays on top of coastlines
    for &idx in &series_order {
        if !is_cpu_direct_geo_grid(&ax.series[idx]) {
            let mut sink =
                CpuGeoSink::new(pixmap, &mapper, ctx, projection, max_jump_px, clip_mask);
            try_lower_geo_series(
                spec,
                &ax.series[idx],
                geo,
                &ax.config.color_norm,
                ax.config.hatch,
                theme,
                &mut sink,
            )
            .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
        }
    }

    // 9. Non-polygon patches
    for patch in &ax.patches {
        if !matches!(patch, PatchSpec::Polygon { .. }) {
            let mut sink =
                CpuGeoSink::new(pixmap, &mapper, ctx, projection, max_jump_px, clip_mask);
            try_lower_geo_patch(patch, geo, theme, &mut sink);
        }
    }

    // 10. Projection boundary outline
    let edge_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.axes_edgecolor);
    if theme.axes_linewidth > 0.0 && edge_col.a > 0.0 {
        let edge_w_px = (theme.axes_linewidth as f32) * ctx.scale;
        let edge_w_bits = edge_w_px.to_bits();
        let stroke = Stroke {
            width: edge_w_px,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        let layer = if let Some((w_bits, ref cached)) = layers.boundary_stroke
            && w_bits == edge_w_bits
        {
            cached.clone()
        } else {
            let built = CachedStrokeLayer::from_path_opt(
                Some(boundary_path.clone()),
                &stroke,
                pixmap_wh.0,
                pixmap_wh.1,
            );
            layers.boundary_stroke = Some((edge_w_bits, built.clone()));
            dirty = true;
            built
        };
        layer.draw(pixmap, None, edge_col, &stroke);
    }

    if dirty {
        store_cpu_geo_layers(cache_key, &layers);
    }

    // 11. Pre-solved collision-free Geo lon/lat edge labels and outward tick marks
    render_geo_edge_labels(pixmap, labels, al, ctx);

    // 12. Titles & ABC labels
    if let Some(title) = &al.title {
        push_positioned_label(labels, title);
    }
    for t in &al.extra_titles {
        push_positioned_label(labels, t);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned_label(labels, abc);
    }

    Ok(())
}
