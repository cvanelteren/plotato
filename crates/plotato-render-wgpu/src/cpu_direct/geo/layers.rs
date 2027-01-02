//! Geographic base layers, vector features, graticules, and boundary labels for `cpu_direct`.

use std::sync::Arc;

use plotato_core::GeoProjection;
use plotato_core::geo_plots::marks::GeoCtx;
use plotato_geo::geo_marks::{
    project_geo_coastline_strokes, project_geo_feature_lines, project_geo_polygon,
    project_geo_polyline,
};
use plotato_geo::{
    graticule_lines_with_explicit, has_non_meridian_seam, minor_graticule_lines_with_explicit,
    world_borders, world_coastlines, world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, LineStyle};
use resvg::tiny_skia::{LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::primitives::{DashSpec, DirectMapper, make_stroke_custom, solid_paint};
use crate::text::TextLabel;

use super::GeoDirectOptions;
use super::cache::{CachedFillLayer, CachedStrokeLayer, CpuGratKey, GeoCpuLayers};

type GeoArcList = Arc<Vec<Vec<[f64; 2]>>>;

pub(super) struct GeoDrawCtx<'a> {
    pub(super) geo: GeoCtx,
    pub(super) opts: &'a GeoDirectOptions<'a>,
    pub(super) mapper: &'a DirectMapper<'a>,
    pub(super) ctx: &'a RenderCtx<'a>,
    pub(super) max_jump_px: f32,
    pub(super) clip_mask: &'a Mask,
}

pub(super) fn build_closed_geo_path(pts: &[[f64; 2]], mapper: &DirectMapper<'_>) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let mut count = 0usize;
    for &[x, y] in pts {
        if let Some((px, py)) = mapper.map_point_px(x, y) {
            if count == 0 {
                pb.move_to(px, py);
            } else {
                pb.line_to(px, py);
            }
            count += 1;
        }
    }
    if count >= 3 {
        pb.close();
        pb.finish()
    } else {
        None
    }
}

pub(super) fn append_mapped_polyline(
    pb: &mut PathBuilder,
    pts: &[[f64; 2]],
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
) -> bool {
    let mut any = false;
    let mut prev: Option<(f32, f32)> = None;
    for &[x, y] in pts {
        if let Some((px, py)) = mapper.map_point_px(x, y) {
            if let Some((lx, ly)) = prev {
                if (px - lx).hypot(py - ly) <= max_jump_px {
                    pb.line_to(px, py);
                    any = true;
                } else {
                    pb.move_to(px, py);
                }
            } else {
                pb.move_to(px, py);
            }
            prev = Some((px, py));
        } else {
            prev = None;
        }
    }
    any
}

pub(super) fn append_projected_rings_to_pb(
    pb: &mut PathBuilder,
    rings: &[Vec<[f64; 2]>],
    projection: GeoProjection,
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
) -> bool {
    let check_jump = !matches!(projection, GeoProjection::Orthographic { .. })
        && has_non_meridian_seam(projection);
    let mut added = false;
    let mut mapped: Vec<(f32, f32)> = Vec::new();
    for ring in rings {
        mapped.clear();
        mapped.extend(ring.iter().filter_map(|&[x, y]| mapper.map_point_px(x, y)));
        if mapped.len() < 3 {
            continue;
        }
        if check_jump {
            let mut has_huge_jump = false;
            for w in mapped.windows(2) {
                if (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) > max_jump_px {
                    has_huge_jump = true;
                    break;
                }
            }
            let first = mapped[0];
            let last = mapped[mapped.len() - 1];
            if has_huge_jump || (last.0 - first.0).hypot(last.1 - first.1) > max_jump_px {
                continue;
            }
        }
        pb.move_to(mapped[0].0, mapped[0].1);
        for &(px, py) in &mapped[1..] {
            pb.line_to(px, py);
        }
        pb.close();
        added = true;
    }
    added
}

fn round_stroke(width_px: f32) -> Stroke {
    Stroke {
        width: width_px,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    }
}

fn build_polylines_path(
    segs: &[Vec<[f64; 2]>],
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let mut has_any = false;
    for seg in segs {
        if append_mapped_polyline(&mut pb, seg, mapper, max_jump_px) {
            has_any = true;
        }
    }
    if has_any { pb.finish() } else { None }
}

fn build_land_layer(
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
    wh: (u32, u32),
) -> (CachedFillLayer, Option<GeoArcList>) {
    let mut pb = PathBuilder::new();
    let mut has_land = false;
    let is_ortho = matches!(projection, GeoProjection::Orthographic { .. });
    let mut ortho_arcs = if is_ortho { Some(Vec::new()) } else { None };
    for poly in world_coastlines() {
        let projected = project_geo_polygon(poly, projection, center_lon, None, true);
        if append_projected_rings_to_pb(&mut pb, &projected.fills, projection, mapper, max_jump_px)
        {
            has_land = true;
        }
        if let Some(ref mut arcs) = ortho_arcs {
            arcs.extend(projected.ortho_arcs);
        }
    }
    let path_opt = if has_land { pb.finish() } else { None };
    (
        CachedFillLayer::from_path_opt(path_opt, wh.0, wh.1),
        ortho_arcs.map(Arc::new),
    )
}

fn build_lakes_layer(
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DirectMapper<'_>,
    max_jump_px: f32,
    wh: (u32, u32),
) -> CachedFillLayer {
    let mut pb = PathBuilder::new();
    let mut has_lakes = false;
    for lake in world_lakes() {
        let projected = project_geo_polygon(lake, projection, center_lon, None, true);
        if append_projected_rings_to_pb(&mut pb, &projected.fills, projection, mapper, max_jump_px)
        {
            has_lakes = true;
        }
    }
    let path_opt = if has_lakes { pb.finish() } else { None };
    CachedFillLayer::from_path_opt(path_opt, wh.0, wh.1)
}

fn build_feature_stroke_layer(
    lines: &[&[(f64, f64)]],
    lw_pt: f64,
    gctx: &GeoDrawCtx<'_>,
    wh: (u32, u32),
) -> CachedStrokeLayer {
    let segs = project_geo_feature_lines(lines, gctx.geo.projection, gctx.geo.center_lon, None);
    let path_opt = build_polylines_path(&segs, gctx.mapper, gctx.max_jump_px);
    let stroke = round_stroke((lw_pt as f32) * gctx.ctx.scale);
    CachedStrokeLayer::from_path_opt(path_opt, &stroke, wh.0, wh.1)
}

fn build_coastline_stroke_layer(
    gctx: &GeoDrawCtx<'_>,
    ortho_arcs: Option<&[Vec<[f64; 2]>]>,
    wh: (u32, u32),
) -> CachedStrokeLayer {
    let projection = gctx.geo.projection;
    let center_lon = gctx.geo.center_lon;
    let show_lakes = gctx.opts.show_lakes;
    let path_opt = if let Some(arcs) = ortho_arcs
        && matches!(projection, GeoProjection::Orthographic { .. })
    {
        let mut pb = PathBuilder::new();
        let mut has_any = false;
        for seg in arcs {
            if append_mapped_polyline(&mut pb, seg, gctx.mapper, gctx.max_jump_px) {
                has_any = true;
            }
        }
        if show_lakes {
            for &lake in world_lakes() {
                for seg in project_geo_polyline(lake, projection, center_lon) {
                    if append_mapped_polyline(&mut pb, &seg, gctx.mapper, gctx.max_jump_px) {
                        has_any = true;
                    }
                }
            }
        }
        if has_any { pb.finish() } else { None }
    } else {
        let segs = project_geo_coastline_strokes(projection, center_lon, show_lakes, None);
        build_polylines_path(&segs, gctx.mapper, gctx.max_jump_px)
    };
    let stroke = round_stroke(0.55 * gctx.ctx.scale);
    CachedStrokeLayer::from_path_opt(path_opt, &stroke, wh.0, wh.1)
}

fn build_minor_grat_layer(
    lon_step: f64,
    lat_step: f64,
    gctx: &GeoDrawCtx<'_>,
    wh: (u32, u32),
) -> CachedStrokeLayer {
    let opts = gctx.opts;
    let minor_grat = minor_graticule_lines_with_explicit(
        gctx.geo.projection,
        gctx.geo.center_lon,
        lon_step,
        lat_step,
        opts.lon_lines,
        opts.lat_lines,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
    );
    let path_opt = build_polylines_path(&minor_grat, gctx.mapper, gctx.max_jump_px);
    let stroke = Stroke {
        width: 0.4 * gctx.ctx.scale,
        ..Stroke::default()
    };
    CachedStrokeLayer::from_path_opt(path_opt, &stroke, wh.0, wh.1)
}

fn build_major_grat_layer(
    lon_step: f64,
    lat_step: f64,
    gctx: &GeoDrawCtx<'_>,
    wh: (u32, u32),
) -> CachedStrokeLayer {
    let opts = gctx.opts;
    let grat = graticule_lines_with_explicit(
        gctx.geo.projection,
        gctx.geo.center_lon,
        lon_step,
        lat_step,
        opts.lon_lines,
        opts.lat_lines,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
    );
    let path_opt = build_polylines_path(&grat, gctx.mapper, gctx.max_jump_px);
    let stroke = make_stroke_custom(
        0.45 * gctx.ctx.scale,
        LineCap::Butt,
        LineJoin::Miter,
        DashSpec {
            linestyle: LineStyle::Dashed,
            linewidth_pt: 0.45,
            pattern: Some(&[2.0, 2.0]),
            offset: None,
        },
        gctx.ctx.scale,
    );
    CachedStrokeLayer::from_path_opt(path_opt, &stroke, wh.0, wh.1)
}

fn resolve_land_color(bg: Color, opts: &GeoDirectOptions<'_>) -> Color {
    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    opts.land_color.unwrap_or_else(|| {
        if bg_lum < 0.35 {
            bg.lerp(Color::WHITE, 0.35)
        } else {
            Color::BLACK
        }
    })
}

fn resolve_coast_color(gctx: &GeoDrawCtx<'_>) -> Option<Color> {
    let opts = gctx.opts;
    let coast_col = opts.coast_color.unwrap_or(gctx.ctx.theme.axes_edgecolor);
    let coast_alpha = if opts.coast_color.is_some() {
        coast_col.a
    } else {
        (coast_col.a * 0.78).clamp(0.0, 1.0)
    };
    if coast_alpha > 0.0 {
        let mut cc = coast_col;
        cc.a = coast_alpha;
        Some(cc)
    } else {
        None
    }
}

fn make_grat_key(lon_step: f64, lat_step: f64, gctx: &GeoDrawCtx<'_>) -> CpuGratKey {
    CpuGratKey {
        lon_step: lon_step.to_bits(),
        lat_step: lat_step.to_bits(),
        lon_lines: gctx
            .opts
            .lon_lines
            .map(|s| s.iter().copied().map(f64::to_bits).collect()),
        lat_lines: gctx
            .opts
            .lat_lines
            .map(|s| s.iter().copied().map(f64::to_bits).collect()),
        scale_bits: gctx.ctx.scale.to_bits(),
    }
}

/// Populate any cache-missing static geo layers (in parallel on native targets when 2+ layers miss)
/// and composite land, lakes, vector features, and graticules in exact painter's order.
pub(super) fn render_geo_static_layers(
    pixmap: &mut Pixmap,
    base_colors: (Color, Color),
    grat_steps: (f64, f64),
    gctx: &GeoDrawCtx<'_>,
    layers: &mut GeoCpuLayers,
    dirty: &mut bool,
) {
    let (bg, ocean) = base_colors;
    let (lon_step, lat_step) = grat_steps;
    let opts = gctx.opts;
    let wh = (pixmap.width(), pixmap.height());
    let scale = gctx.ctx.scale;
    let scale_bits = scale.to_bits();

    let land_col = if opts.land_color.is_some() || opts.show_coastlines {
        let c = resolve_land_color(bg, opts);
        (c.a > 0.0).then_some(c)
    } else {
        None
    };
    let lake_col = if opts.show_lakes {
        let c = opts.lake_color.unwrap_or(ocean);
        (c.a > 0.0).then_some(c)
    } else {
        None
    };
    let river_col = if opts.show_rivers {
        let c = opts
            .river_color
            .unwrap_or_else(|| Color::from_rgba8(0x4a, 0x90, 0xd9, 255));
        (c.a > 0.0).then_some(c)
    } else {
        None
    };
    let border_col = if opts.show_borders {
        let c = opts
            .border_color
            .unwrap_or_else(|| Color::from_rgba8(0x64, 0x74, 0x8b, 255));
        (c.a > 0.0).then_some(c)
    } else {
        None
    };
    let inner_col = if opts.show_innerborders {
        let c = opts
            .innerborders_color
            .unwrap_or_else(|| Color::from_rgba8(0x80, 0x80, 0x80, 255));
        (c.a > 0.0).then_some(c)
    } else {
        None
    };
    let coast_col = if opts.show_coastlines {
        resolve_coast_color(gctx)
    } else {
        None
    };
    let grat_key = opts
        .show_graticules
        .then(|| make_grat_key(lon_step, lat_step, gctx));
    let need_minor_grat = opts.show_graticules && opts.show_minor_graticules.unwrap_or(true);
    let need_major_grat = opts.show_graticules;

    let miss_land = land_col.is_some() && layers.land.is_none();
    let miss_lakes = lake_col.is_some() && layers.lakes.is_none();
    let miss_rivers = river_col.is_some()
        && !layers
            .rivers
            .as_ref()
            .is_some_and(|(s, _)| *s == scale_bits);
    let miss_borders = border_col.is_some()
        && !layers
            .borders
            .as_ref()
            .is_some_and(|(s, _)| *s == scale_bits);
    let miss_inner = inner_col.is_some()
        && !layers
            .innerborders
            .as_ref()
            .is_some_and(|(s, _)| *s == scale_bits);
    let miss_coast = coast_col.is_some()
        && !layers
            .coastlines
            .as_ref()
            .is_some_and(|(lakes, s, _)| *lakes == opts.show_lakes && *s == scale_bits);
    let miss_minor_grat = need_minor_grat
        && grat_key
            .as_ref()
            .is_some_and(|gk| !layers.minor_grat.as_ref().is_some_and(|(k, _)| k == gk));
    let miss_major_grat = need_major_grat
        && grat_key
            .as_ref()
            .is_some_and(|gk| !layers.major_grat.as_ref().is_some_and(|(k, _)| k == gk));

    let missing_count = usize::from(miss_land)
        + usize::from(miss_lakes)
        + usize::from(miss_rivers)
        + usize::from(miss_borders)
        + usize::from(miss_inner)
        + usize::from(miss_coast)
        + usize::from(miss_minor_grat)
        + usize::from(miss_major_grat);

    if missing_count > 0 {
        *dirty = true;
        let mut built_land: Option<(CachedFillLayer, Option<GeoArcList>)> = None;
        let mut built_lakes: Option<CachedFillLayer> = None;
        let mut built_rivers: Option<CachedStrokeLayer> = None;
        let mut built_borders: Option<CachedStrokeLayer> = None;
        let mut built_inner: Option<CachedStrokeLayer> = None;
        let mut built_coast: Option<CachedStrokeLayer> = None;
        let mut built_minor_grat: Option<CachedStrokeLayer> = None;
        let mut built_major_grat: Option<CachedStrokeLayer> = None;
        let existing_ortho = layers.ortho_coast_arcs.as_deref().map(Vec::as_slice);
        let is_ortho = matches!(gctx.geo.projection, GeoProjection::Orthographic { .. });

        #[cfg(not(target_arch = "wasm32"))]
        let run_parallel = missing_count >= 2;
        #[cfg(target_arch = "wasm32")]
        let run_parallel = false;

        if run_parallel {
            #[cfg(not(target_arch = "wasm32"))]
            rayon::scope(|s| {
                if is_ortho {
                    if miss_land || miss_coast {
                        let out_land = &mut built_land;
                        let out_coast = &mut built_coast;
                        s.spawn(move |_| {
                            if miss_land {
                                *out_land = Some(build_land_layer(
                                    gctx.geo.projection,
                                    gctx.geo.center_lon,
                                    gctx.mapper,
                                    gctx.max_jump_px,
                                    wh,
                                ));
                            }
                            if miss_coast {
                                let arcs = out_land
                                    .as_ref()
                                    .and_then(|(_, a)| a.as_deref().map(Vec::as_slice))
                                    .or(existing_ortho);
                                *out_coast = Some(build_coastline_stroke_layer(gctx, arcs, wh));
                            }
                        });
                    }
                } else {
                    if miss_coast {
                        let out_coast = &mut built_coast;
                        s.spawn(move |_| {
                            *out_coast = Some(build_coastline_stroke_layer(gctx, None, wh));
                        });
                    }
                    if miss_land {
                        let out_land = &mut built_land;
                        s.spawn(move |_| {
                            *out_land = Some(build_land_layer(
                                gctx.geo.projection,
                                gctx.geo.center_lon,
                                gctx.mapper,
                                gctx.max_jump_px,
                                wh,
                            ));
                        });
                    }
                }
                if miss_lakes || miss_rivers || miss_borders || miss_inner {
                    let out_lakes = &mut built_lakes;
                    let out_rivers = &mut built_rivers;
                    let out_borders = &mut built_borders;
                    let out_inner = &mut built_inner;
                    s.spawn(move |_| {
                        if miss_lakes {
                            *out_lakes = Some(build_lakes_layer(
                                gctx.geo.projection,
                                gctx.geo.center_lon,
                                gctx.mapper,
                                gctx.max_jump_px,
                                wh,
                            ));
                        }
                        if miss_rivers {
                            *out_rivers =
                                Some(build_feature_stroke_layer(world_rivers(), 0.50, gctx, wh));
                        }
                        if miss_borders {
                            *out_borders =
                                Some(build_feature_stroke_layer(world_borders(), 0.40, gctx, wh));
                        }
                        if miss_inner {
                            *out_inner = Some(build_feature_stroke_layer(
                                world_innerborders(),
                                0.45,
                                gctx,
                                wh,
                            ));
                        }
                    });
                }
                if miss_minor_grat || miss_major_grat {
                    let out_minor = &mut built_minor_grat;
                    let out_major = &mut built_major_grat;
                    s.spawn(move |_| {
                        if miss_minor_grat {
                            *out_minor = Some(build_minor_grat_layer(lon_step, lat_step, gctx, wh));
                        }
                        if miss_major_grat {
                            *out_major = Some(build_major_grat_layer(lon_step, lat_step, gctx, wh));
                        }
                    });
                }
            });
        } else {
            if miss_land {
                built_land = Some(build_land_layer(
                    gctx.geo.projection,
                    gctx.geo.center_lon,
                    gctx.mapper,
                    gctx.max_jump_px,
                    wh,
                ));
            }
            if miss_lakes {
                built_lakes = Some(build_lakes_layer(
                    gctx.geo.projection,
                    gctx.geo.center_lon,
                    gctx.mapper,
                    gctx.max_jump_px,
                    wh,
                ));
            }
            if miss_rivers {
                built_rivers = Some(build_feature_stroke_layer(world_rivers(), 0.50, gctx, wh));
            }
            if miss_borders {
                built_borders = Some(build_feature_stroke_layer(world_borders(), 0.40, gctx, wh));
            }
            if miss_inner {
                built_inner = Some(build_feature_stroke_layer(
                    world_innerborders(),
                    0.45,
                    gctx,
                    wh,
                ));
            }
            if miss_coast {
                let arcs = if is_ortho {
                    built_land
                        .as_ref()
                        .and_then(|(_, a)| a.as_deref().map(Vec::as_slice))
                        .or(existing_ortho)
                } else {
                    None
                };
                built_coast = Some(build_coastline_stroke_layer(gctx, arcs, wh));
            }
            if miss_minor_grat {
                built_minor_grat = Some(build_minor_grat_layer(lon_step, lat_step, gctx, wh));
            }
            if miss_major_grat {
                built_major_grat = Some(build_major_grat_layer(lon_step, lat_step, gctx, wh));
            }
        }

        if let Some((land_layer, ortho_arcs)) = built_land {
            layers.land = Some(land_layer);
            if let Some(a) = ortho_arcs {
                layers.ortho_coast_arcs = Some(a);
            }
        }
        if let Some(l) = built_lakes {
            layers.lakes = Some(l);
        }
        if let Some(r) = built_rivers {
            layers.rivers = Some((scale_bits, r));
        }
        if let Some(b) = built_borders {
            layers.borders = Some((scale_bits, b));
        }
        if let Some(ib) = built_inner {
            layers.innerborders = Some((scale_bits, ib));
        }
        if let Some(c) = built_coast {
            layers.coastlines = Some((opts.show_lakes, scale_bits, c));
        }
        if let (Some(gk), Some(mg)) = (grat_key.as_ref(), built_minor_grat) {
            layers.minor_grat = Some((gk.clone(), mg));
        }
        if let (Some(gk), Some(mg)) = (grat_key, built_major_grat) {
            layers.major_grat = Some((gk, mg));
        }
    }

    // Composite all static layers in exact painter's order.
    if let (Some(col), Some(layer)) = (land_col, layers.land.as_ref()) {
        layer.draw_masked(pixmap, gctx.clip_mask, col);
    }
    if let (Some(col), Some(layer)) = (lake_col, layers.lakes.as_ref()) {
        layer.draw_masked(pixmap, gctx.clip_mask, col);
    }
    if let (Some(col), Some((_, layer))) = (river_col, layers.rivers.as_ref()) {
        layer.draw(
            pixmap,
            Some(gctx.clip_mask),
            col,
            &round_stroke(0.50 * scale),
        );
    }
    if let (Some(col), Some((_, layer))) = (border_col, layers.borders.as_ref()) {
        layer.draw(
            pixmap,
            Some(gctx.clip_mask),
            col,
            &round_stroke(0.40 * scale),
        );
    }
    if let (Some(col), Some((_, layer))) = (inner_col, layers.innerborders.as_ref()) {
        layer.draw(
            pixmap,
            Some(gctx.clip_mask),
            col,
            &round_stroke(0.45 * scale),
        );
    }
    if let (Some(col), Some((_, _, layer))) = (coast_col, layers.coastlines.as_ref()) {
        layer.draw(
            pixmap,
            Some(gctx.clip_mask),
            col,
            &round_stroke(0.55 * scale),
        );
    }
    if need_minor_grat && let Some((_, layer)) = layers.minor_grat.as_ref() {
        let mut gc = gctx.ctx.theme.grid_color;
        gc.a = 0.14;
        let stroke = Stroke {
            width: 0.4 * scale,
            ..Stroke::default()
        };
        layer.draw(pixmap, Some(gctx.clip_mask), gc, &stroke);
    }
    if need_major_grat && let Some((_, layer)) = layers.major_grat.as_ref() {
        let gcol = gctx.ctx.theme.grid_color;
        let galpha = (gcol.a * 0.24).clamp(0.05, 0.45);
        let mut gc = gcol;
        gc.a = galpha;
        let stroke = Stroke {
            width: 0.45 * scale,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            ..Stroke::default()
        };
        layer.draw(pixmap, Some(gctx.clip_mask), gc, &stroke);
    }
}

pub(super) fn render_geo_edge_labels(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    al: &AxesLayout,
    ctx: &RenderCtx<'_>,
) {
    if al.geo_labels.is_empty() {
        return;
    }
    let tick_len = 2.5;
    let tick_w = ctx.theme.tick_major_width;
    for lbl in &al.geo_labels {
        if lbl.draw_tick_mark && tick_w > 0.0 && lbl.color.a > 0.0 {
            let mut tpb = PathBuilder::new();
            tpb.move_to(
                (lbl.anchor_x * ctx.sx) as f32,
                (lbl.anchor_y * ctx.sy) as f32,
            );
            tpb.line_to(
                ((lbl.anchor_x + lbl.normal[0] * tick_len) * ctx.sx) as f32,
                ((lbl.anchor_y + lbl.normal[1] * tick_len) * ctx.sy) as f32,
            );
            if let Some(tpath) = tpb.finish() {
                let paint = solid_paint(lbl.color, 1.0, true);
                let stroke = Stroke {
                    width: (tick_w as f32) * ctx.scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&tpath, &paint, &stroke, Transform::identity(), None);
            }
        }
        labels.push(TextLabel {
            text: lbl.text.clone(),
            x_pt: lbl.x,
            y_pt: lbl.y,
            font_size_pt: lbl.font_size,
            weight: FontWeight::Normal,
            color: lbl.color,
            align: lbl.align,
            rotation_deg: lbl.rotation_deg,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        });
    }
}
