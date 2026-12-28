//! Geographic base layers, vector features, graticules, and boundary labels for `cpu_direct`.

use plotato_core::GeoProjection;
use plotato_core::geo_plots::marks::GeoCtx;
use plotato_geo::geo_marks::{
    project_geo_coastline_strokes, project_geo_feature_lines, project_geo_polygon,
};
use plotato_geo::{
    graticule_lines_with_explicit, has_non_meridian_seam, minor_graticule_lines_with_explicit,
    world_borders, world_coastlines, world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, LineStyle};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::primitives::{DashSpec, DirectMapper, make_stroke_custom, solid_paint};
use crate::text::TextLabel;

use super::GeoDirectOptions;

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

fn render_geo_feature_lines_direct(
    pixmap: &mut Pixmap,
    lines: &[&[(f64, f64)]],
    style: (Color, f64),
    gctx: &GeoDrawCtx<'_>,
) {
    let (color, lw_pt) = style;
    if color.a <= 0.0 || lw_pt <= 0.0 {
        return;
    }
    let mut pb = PathBuilder::new();
    let mut has_any = false;
    for seg in project_geo_feature_lines(lines, gctx.geo.projection, gctx.geo.center_lon, None) {
        if append_mapped_polyline(&mut pb, &seg, gctx.mapper, gctx.max_jump_px) {
            has_any = true;
        }
    }
    if has_any && let Some(path) = pb.finish() {
        let paint = solid_paint(color, 1.0, true);
        let stroke = Stroke {
            width: (lw_pt as f32) * gctx.ctx.scale,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(
            &path,
            &paint,
            &stroke,
            Transform::identity(),
            Some(gctx.clip_mask),
        );
    }
}

pub(super) fn render_geo_land_and_lakes(
    pixmap: &mut Pixmap,
    bg: Color,
    ocean: Color,
    gctx: &GeoDrawCtx<'_>,
) {
    let opts = gctx.opts;
    let projection = gctx.geo.projection;
    let center_lon = gctx.geo.center_lon;
    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;

    if opts.land_color.is_some() || opts.show_coastlines {
        let land = opts.land_color.unwrap_or_else(|| {
            if bg_lum < 0.35 {
                bg.lerp(Color::WHITE, 0.35)
            } else {
                Color::BLACK
            }
        });
        if land.a > 0.0 {
            let mut pb = PathBuilder::new();
            let mut has_land = false;
            for poly in world_coastlines() {
                let projected = project_geo_polygon(poly, projection, center_lon, None, true);
                if append_projected_rings_to_pb(
                    &mut pb,
                    &projected.fills,
                    projection,
                    gctx.mapper,
                    gctx.max_jump_px,
                ) {
                    has_land = true;
                }
            }
            if has_land && let Some(path) = pb.finish() {
                let paint = solid_paint(land, 1.0, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(gctx.clip_mask),
                );
            }
        }
    }

    if opts.show_lakes {
        let lake_col = opts.lake_color.unwrap_or(ocean);
        if lake_col.a > 0.0 {
            let mut pb = PathBuilder::new();
            let mut has_lakes = false;
            for lake in world_lakes() {
                let projected = project_geo_polygon(lake, projection, center_lon, None, true);
                if append_projected_rings_to_pb(
                    &mut pb,
                    &projected.fills,
                    projection,
                    gctx.mapper,
                    gctx.max_jump_px,
                ) {
                    has_lakes = true;
                }
            }
            if has_lakes && let Some(path) = pb.finish() {
                let paint = solid_paint(lake_col, 1.0, true);
                pixmap.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(gctx.clip_mask),
                );
            }
        }
    }
}

pub(super) fn render_geo_vector_features(pixmap: &mut Pixmap, gctx: &GeoDrawCtx<'_>) {
    let opts = gctx.opts;
    if opts.show_rivers {
        let river_col = opts
            .river_color
            .unwrap_or_else(|| Color::from_rgba8(0x4a, 0x90, 0xd9, 255));
        render_geo_feature_lines_direct(pixmap, world_rivers(), (river_col, 0.50), gctx);
    }
    if opts.show_borders {
        let border_col = opts
            .border_color
            .unwrap_or_else(|| Color::from_rgba8(0x64, 0x74, 0x8b, 255));
        render_geo_feature_lines_direct(pixmap, world_borders(), (border_col, 0.40), gctx);
    }
    if opts.show_innerborders {
        let inner_col = opts
            .innerborders_color
            .unwrap_or_else(|| Color::from_rgba8(0x80, 0x80, 0x80, 255));
        render_geo_feature_lines_direct(pixmap, world_innerborders(), (inner_col, 0.45), gctx);
    }
    if opts.show_coastlines {
        let coast_col = opts.coast_color.unwrap_or(gctx.ctx.theme.axes_edgecolor);
        let coast_alpha = if opts.coast_color.is_some() {
            coast_col.a
        } else {
            (coast_col.a * 0.78).clamp(0.0, 1.0)
        };
        if coast_alpha > 0.0 {
            let mut pb = PathBuilder::new();
            let mut has_any = false;
            for seg in project_geo_coastline_strokes(
                gctx.geo.projection,
                gctx.geo.center_lon,
                opts.show_lakes,
                None,
            ) {
                if append_mapped_polyline(&mut pb, &seg, gctx.mapper, gctx.max_jump_px) {
                    has_any = true;
                }
            }
            if has_any && let Some(path) = pb.finish() {
                let mut cc = coast_col;
                cc.a = coast_alpha;
                let paint = solid_paint(cc, 1.0, true);
                let stroke = Stroke {
                    width: 0.55 * gctx.ctx.scale,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                pixmap.stroke_path(
                    &path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(gctx.clip_mask),
                );
            }
        }
    }
}

pub(super) fn render_geo_graticules(
    pixmap: &mut Pixmap,
    lon_step: f64,
    lat_step: f64,
    gctx: &GeoDrawCtx<'_>,
) {
    let opts = gctx.opts;
    if !opts.show_graticules {
        return;
    }
    let projection = gctx.geo.projection;
    let center_lon = gctx.geo.center_lon;
    let theme = gctx.ctx.theme;
    let scale = gctx.ctx.scale;

    if opts.show_minor_graticules.unwrap_or(true) {
        let minor_grat = minor_graticule_lines_with_explicit(
            projection,
            center_lon,
            lon_step,
            lat_step,
            opts.lon_lines,
            opts.lat_lines,
            opts.lonlim,
            opts.latlim,
            opts.boundinglat,
        );
        let mut pb = PathBuilder::new();
        let mut has_any = false;
        for seg in &minor_grat {
            if append_mapped_polyline(&mut pb, seg, gctx.mapper, gctx.max_jump_px) {
                has_any = true;
            }
        }
        if has_any && let Some(path) = pb.finish() {
            let mut gc = theme.grid_color;
            gc.a = 0.14;
            let paint = solid_paint(gc, 1.0, true);
            let stroke = Stroke {
                width: 0.4 * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(
                &path,
                &paint,
                &stroke,
                Transform::identity(),
                Some(gctx.clip_mask),
            );
        }
    }

    let grat = graticule_lines_with_explicit(
        projection,
        center_lon,
        lon_step,
        lat_step,
        opts.lon_lines,
        opts.lat_lines,
        opts.lonlim,
        opts.latlim,
        opts.boundinglat,
    );
    let mut pb = PathBuilder::new();
    let mut has_any = false;
    for seg in &grat {
        if append_mapped_polyline(&mut pb, seg, gctx.mapper, gctx.max_jump_px) {
            has_any = true;
        }
    }
    if has_any && let Some(path) = pb.finish() {
        let gcol = theme.grid_color;
        let galpha = (gcol.a * 0.24).clamp(0.05, 0.45);
        let mut gc = gcol;
        gc.a = galpha;
        let paint = solid_paint(gc, 1.0, true);
        let stroke = make_stroke_custom(
            0.45 * scale,
            LineCap::Butt,
            LineJoin::Miter,
            DashSpec {
                linestyle: LineStyle::Dashed,
                linewidth_pt: 0.45,
                pattern: Some(&[2.0, 2.0]),
                offset: None,
            },
            scale,
        );
        pixmap.stroke_path(
            &path,
            &paint,
            &stroke,
            Transform::identity(),
            Some(gctx.clip_mask),
        );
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
        });
    }
}
