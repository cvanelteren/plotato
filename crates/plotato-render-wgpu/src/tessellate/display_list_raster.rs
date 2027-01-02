//! High-resolution offscreen `tiny-skia` rasterizer for WGPU [`plotato_core::DisplayList`]
//! features requiring exact pixel-level compositing: `fill-rule="evenodd"` / multi-subpath
//! vector paths and isolated opacity groups (`opacity < 1.0`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use plotato_core::display_list::{
    FillStyle, LineJoin as DlLineJoin, MappedRect, PathFillRule, PathSeg, StrokeStyle,
};
use plotato_layout::Rect;
use plotato_style::{Color, LineCap as StyleLineCap};
use resvg::tiny_skia::{
    BlendMode, Color as SkiaColor, FillRule, FilterQuality, LineCap, LineJoin, Paint, PathBuilder,
    Pixmap, PixmapPaint, Rect as SkiaRect, Shader, Stroke, StrokeDash, Transform,
};

use crate::scene::DrawBatchImage;

pub(super) struct RecordedGroup {
    pub(super) opacity: f32,
    pub(super) cmds: Vec<RecordedCmd>,
}

pub(super) enum RecordedCmd {
    Polyline {
        points: Vec<[f64; 2]>,
        stroke: StrokeStyle,
        closed: bool,
    },
    Polygon {
        exterior: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    },
    Circle {
        center: [f64; 2],
        radii: [f64; 2],
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    },
    Rect {
        rect: MappedRect,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    },
    Path {
        segments: Vec<PathSeg>,
        fill: Option<FillStyle>,
        fill_rule: PathFillRule,
        stroke: Option<StrokeStyle>,
    },
    Group(RecordedGroup),
}

#[derive(Clone, Copy)]
struct BoundsAcc {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    pad: f64,
}

impl BoundsAcc {
    fn new() -> Self {
        Self {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            pad: 2.0,
        }
    }

    #[inline]
    fn add_pt(&mut self, p: [f64; 2]) {
        if p[0].is_finite() && p[1].is_finite() {
            self.min_x = self.min_x.min(p[0]);
            self.min_y = self.min_y.min(p[1]);
            self.max_x = self.max_x.max(p[0]);
            self.max_y = self.max_y.max(p[1]);
        }
    }

    #[inline]
    fn add_stroke(&mut self, stroke: Option<&StrokeStyle>) {
        if let Some(st) = stroke
            && st.is_visible()
            && st.width_pt.is_finite()
        {
            self.pad = self.pad.max(st.width_pt * 0.6 + 2.0);
        }
    }

    fn collect(&mut self, cmds: &[RecordedCmd]) {
        for cmd in cmds {
            match cmd {
                RecordedCmd::Polyline { points, stroke, .. } => {
                    for &p in points {
                        self.add_pt(p);
                    }
                    self.add_stroke(Some(stroke));
                }
                RecordedCmd::Polygon {
                    exterior,
                    holes,
                    stroke,
                    ..
                } => {
                    for &p in exterior {
                        self.add_pt(p);
                    }
                    for h in holes {
                        for &p in h {
                            self.add_pt(p);
                        }
                    }
                    self.add_stroke(stroke.as_ref());
                }
                RecordedCmd::Circle {
                    center,
                    radii,
                    stroke,
                    ..
                } => {
                    self.add_pt([center[0] - radii[0], center[1] - radii[1]]);
                    self.add_pt([center[0] + radii[0], center[1] + radii[1]]);
                    self.add_stroke(stroke.as_ref());
                }
                RecordedCmd::Rect { rect, stroke, .. } => {
                    self.add_pt([rect.x, rect.y]);
                    self.add_pt([rect.x + rect.width, rect.y + rect.height]);
                    self.add_stroke(stroke.as_ref());
                }
                RecordedCmd::Path {
                    segments, stroke, ..
                } => {
                    for &seg in segments {
                        match seg {
                            PathSeg::MoveTo(p) | PathSeg::LineTo(p) => self.add_pt(p),
                            PathSeg::QuadTo(c, p) => {
                                self.add_pt(c);
                                self.add_pt(p);
                            }
                            PathSeg::CubicTo(c1, c2, p) => {
                                self.add_pt(c1);
                                self.add_pt(c2);
                                self.add_pt(p);
                            }
                            PathSeg::Close => {}
                        }
                    }
                    self.add_stroke(stroke.as_ref());
                }
                RecordedCmd::Group(g) => self.collect(&g.cmds),
            }
        }
    }
}

#[inline]
fn to_skia_paint(color: Color, alpha: f32) -> Paint<'static> {
    let eff_a = plotato_core::render_math::effective_alpha(f64::from(color.a), f64::from(alpha))
        .clamp(0.0, 1.0) as f32;
    let sc = SkiaColor::from_rgba(
        color.r.clamp(0.0, 1.0),
        color.g.clamp(0.0, 1.0),
        color.b.clamp(0.0, 1.0),
        eff_a,
    )
    .unwrap_or(SkiaColor::TRANSPARENT);
    Paint {
        shader: Shader::SolidColor(sc),
        blend_mode: BlendMode::SourceOver,
        anti_alias: true,
        force_hq_pipeline: false,
        ..Paint::default()
    }
}

fn to_skia_stroke(stroke: &StrokeStyle, scale: f64) -> Option<Stroke> {
    if !stroke.is_visible() {
        return None;
    }
    let dashes: Vec<f32> = stroke
        .normalized_dashes()
        .into_iter()
        .map(|d| (d * scale) as f32)
        .filter(|d| d.is_finite() && *d > 0.0)
        .collect();
    let dash = if dashes.len() >= 2 {
        StrokeDash::new(dashes, 0.0)
    } else {
        None
    };
    let cap = match stroke.cap {
        StyleLineCap::Butt => LineCap::Butt,
        StyleLineCap::Round => LineCap::Round,
        StyleLineCap::Square => LineCap::Square,
    };
    let join = match stroke.join {
        DlLineJoin::Miter => LineJoin::Miter,
        DlLineJoin::Round => LineJoin::Round,
        DlLineJoin::Bevel => LineJoin::Bevel,
    };
    Some(Stroke {
        width: ((stroke.width_pt * scale) as f32).max(0.25),
        line_cap: cap,
        line_join: join,
        miter_limit: 10.0,
        dash,
    })
}

fn push_ring_px(pb: &mut PathBuilder, pts: &[[f64; 2]], ox: f64, oy: f64, sx: f64, sy: f64) {
    if pts.len() < 2 {
        return;
    }
    pb.move_to(
        ((pts[0][0] - ox) * sx) as f32,
        ((pts[0][1] - oy) * sy) as f32,
    );
    for &[x, y] in &pts[1..] {
        pb.line_to(((x - ox) * sx) as f32, ((y - oy) * sy) as f32);
    }
    pb.close();
}

fn build_ellipse(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<resvg::tiny_skia::Path> {
    if rx <= 0.0 || ry <= 0.0 || !rx.is_finite() || !ry.is_finite() {
        return None;
    }
    const K: f32 = 0.552_284_8;
    let kx = rx * K;
    let ky = ry * K;
    let mut pb = PathBuilder::new();
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    pb.close();
    pb.finish()
}

fn paint_path_fill_stroke(
    pm: &mut Pixmap,
    path: &resvg::tiny_skia::Path,
    rule: FillRule,
    fill: Option<&FillStyle>,
    stroke: Option<&StrokeStyle>,
    stroke_scale: f64,
) {
    if let Some(f) = fill
        && f.effective_alpha() > 0.0
    {
        let paint = to_skia_paint(f.color, f.alpha);
        pm.fill_path(path, &paint, rule, Transform::identity(), None);
    }
    if let Some(st) = stroke
        && let Some(sk) = to_skia_stroke(st, stroke_scale)
    {
        let paint = to_skia_paint(st.color, st.alpha);
        pm.stroke_path(path, &paint, &sk, Transform::identity(), None);
    }
}

fn paint_cmds(
    pm: &mut Pixmap,
    cmds: &[RecordedCmd],
    ox: f64,
    oy: f64,
    sx: f64,
    sy: f64,
    stroke_scale: f64,
) {
    for cmd in cmds {
        match cmd {
            RecordedCmd::Polyline {
                points,
                stroke,
                closed,
            } => {
                if points.len() < 2 {
                    continue;
                }
                let Some(sk) = to_skia_stroke(stroke, stroke_scale) else {
                    continue;
                };
                let mut pb = PathBuilder::new();
                pb.move_to(
                    ((points[0][0] - ox) * sx) as f32,
                    ((points[0][1] - oy) * sy) as f32,
                );
                for &[x, y] in &points[1..] {
                    pb.line_to(((x - ox) * sx) as f32, ((y - oy) * sy) as f32);
                }
                if *closed {
                    pb.close();
                }
                if let Some(path) = pb.finish() {
                    let paint = to_skia_paint(stroke.color, stroke.alpha);
                    pm.stroke_path(&path, &paint, &sk, Transform::identity(), None);
                }
            }
            RecordedCmd::Polygon {
                exterior,
                holes,
                fill,
                stroke,
            } => {
                if exterior.len() < 3 {
                    continue;
                }
                let mut pb = PathBuilder::new();
                push_ring_px(&mut pb, exterior, ox, oy, sx, sy);
                for h in holes {
                    if h.len() >= 3 {
                        push_ring_px(&mut pb, h, ox, oy, sx, sy);
                    }
                }
                if let Some(path) = pb.finish() {
                    let rule = if holes.is_empty() {
                        FillRule::Winding
                    } else {
                        FillRule::EvenOdd
                    };
                    paint_path_fill_stroke(
                        pm,
                        &path,
                        rule,
                        fill.as_ref(),
                        stroke.as_ref(),
                        stroke_scale,
                    );
                }
            }
            RecordedCmd::Circle {
                center,
                radii,
                fill,
                stroke,
            } => {
                let cx = ((center[0] - ox) * sx) as f32;
                let cy = ((center[1] - oy) * sy) as f32;
                let rx = (radii[0] * sx) as f32;
                let ry = (radii[1] * sy) as f32;
                if let Some(path) = build_ellipse(cx, cy, rx, ry) {
                    paint_path_fill_stroke(
                        pm,
                        &path,
                        FillRule::Winding,
                        fill.as_ref(),
                        stroke.as_ref(),
                        stroke_scale,
                    );
                }
            }
            RecordedCmd::Rect { rect, fill, stroke } => {
                let rx = ((rect.x - ox) * sx) as f32;
                let ry = ((rect.y - oy) * sy) as f32;
                let rw = (rect.width * sx) as f32;
                let rh = (rect.height * sy) as f32;
                if let Some(sr) = SkiaRect::from_xywh(rx, ry, rw, rh) {
                    let mut pb = PathBuilder::new();
                    pb.push_rect(sr);
                    if let Some(path) = pb.finish() {
                        paint_path_fill_stroke(
                            pm,
                            &path,
                            FillRule::Winding,
                            fill.as_ref(),
                            stroke.as_ref(),
                            stroke_scale,
                        );
                    }
                }
            }
            RecordedCmd::Path {
                segments,
                fill,
                fill_rule,
                stroke,
            } => {
                let mut pb = PathBuilder::new();
                for &seg in segments {
                    match seg {
                        PathSeg::MoveTo([x, y]) => {
                            pb.move_to(((x - ox) * sx) as f32, ((y - oy) * sy) as f32);
                        }
                        PathSeg::LineTo([x, y]) => {
                            pb.line_to(((x - ox) * sx) as f32, ((y - oy) * sy) as f32);
                        }
                        PathSeg::QuadTo([cx, cy], [x, y]) => {
                            pb.quad_to(
                                ((cx - ox) * sx) as f32,
                                ((cy - oy) * sy) as f32,
                                ((x - ox) * sx) as f32,
                                ((y - oy) * sy) as f32,
                            );
                        }
                        PathSeg::CubicTo([c1x, c1y], [c2x, c2y], [x, y]) => {
                            pb.cubic_to(
                                ((c1x - ox) * sx) as f32,
                                ((c1y - oy) * sy) as f32,
                                ((c2x - ox) * sx) as f32,
                                ((c2y - oy) * sy) as f32,
                                ((x - ox) * sx) as f32,
                                ((y - oy) * sy) as f32,
                            );
                        }
                        PathSeg::Close => pb.close(),
                    }
                }
                if let Some(path) = pb.finish() {
                    let rule = match fill_rule {
                        PathFillRule::NonZero => FillRule::Winding,
                        PathFillRule::EvenOdd => FillRule::EvenOdd,
                    };
                    paint_path_fill_stroke(
                        pm,
                        &path,
                        rule,
                        fill.as_ref(),
                        stroke.as_ref(),
                        stroke_scale,
                    );
                }
            }
            RecordedCmd::Group(sub) => {
                let op = sub.opacity.clamp(0.0, 1.0);
                if op <= 0.0 || sub.cmds.is_empty() {
                    continue;
                }
                if op < 0.9999 {
                    if let Some(mut sub_pm) = Pixmap::new(pm.width(), pm.height()) {
                        paint_cmds(&mut sub_pm, &sub.cmds, ox, oy, sx, sy, stroke_scale);
                        let paint = PixmapPaint {
                            opacity: op,
                            blend_mode: BlendMode::SourceOver,
                            quality: FilterQuality::Nearest,
                        };
                        pm.draw_pixmap(0, 0, sub_pm.as_ref(), &paint, Transform::identity(), None);
                    }
                } else {
                    paint_cmds(pm, &sub.cmds, ox, oy, sx, sy, stroke_scale);
                }
            }
        }
    }
}

pub(super) fn rasterize_group_to_image(
    group: &RecordedGroup,
    scissor: Option<Rect>,
) -> Option<DrawBatchImage> {
    let root_op = group.opacity.clamp(0.0, 1.0);
    if root_op <= 0.0 || group.cmds.is_empty() {
        return None;
    }
    let mut acc = BoundsAcc::new();
    acc.collect(&group.cmds);
    if !acc.min_x.is_finite() || !acc.max_x.is_finite() {
        return None;
    }
    let min_x = acc.min_x - acc.pad;
    let min_y = acc.min_y - acc.pad;
    let bw = (acc.max_x - acc.min_x) + 2.0 * acc.pad;
    let bh = (acc.max_y - acc.min_y) + 2.0 * acc.pad;
    if !bw.is_finite() || !bh.is_finite() || bw <= 1e-4 || bh <= 1e-4 {
        return None;
    }

    const SS: f64 = 4.0;
    const MAX_DIM: f64 = 2048.0;
    let scale = SS.min(MAX_DIM / bw).min(MAX_DIM / bh).max(1.0);
    let pix_w = (bw * scale).ceil().clamp(1.0, MAX_DIM) as u32;
    let pix_h = (bh * scale).ceil().clamp(1.0, MAX_DIM) as u32;
    let sx = f64::from(pix_w) / bw;
    let sy = f64::from(pix_h) / bh;
    let stroke_scale = 0.5 * (sx + sy);

    let mut pm = Pixmap::new(pix_w, pix_h)?;
    paint_cmds(&mut pm, &group.cmds, min_x, min_y, sx, sy, stroke_scale);

    // Unpremultiply into straight RGBA8 while applying root group opacity;
    // `GpuContext::get_or_upload_image` premultiplies once on texture upload.
    let mut straight = vec![0u8; (pix_w as usize) * (pix_h as usize) * 4];
    for (src, dst) in pm
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(straight.as_chunks_mut::<4>().0.iter_mut())
    {
        let pa = src[3];
        if pa == 0 {
            continue;
        }
        let pa32 = u32::from(pa);
        let half = pa32 / 2;
        dst[0] = ((u32::from(src[0]) * 255 + half) / pa32).min(255) as u8;
        dst[1] = ((u32::from(src[1]) * 255 + half) / pa32).min(255) as u8;
        dst[2] = ((u32::from(src[2]) * 255 + half) / pa32).min(255) as u8;
        dst[3] = (f32::from(pa) * root_op).round().clamp(0.0, 255.0) as u8;
    }

    let mut h = DefaultHasher::new();
    0x5747_5055_4752_u64.hash(&mut h);
    pix_w.hash(&mut h);
    pix_h.hash(&mut h);
    straight.hash(&mut h);
    let texture_key = h.finish();

    Some(DrawBatchImage {
        scissor,
        data_axes_id: None,
        rect_pt: Rect::new(min_x, min_y, bw, bh),
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        nearest: false,
        preserve_coverage: false,
        texture_key,
        width: pix_w,
        height: pix_h,
        rgba_pixels: Some(Arc::new(straight)),
        rotation_deg: 0.0,
    })
}

pub(super) fn rasterize_path_to_image(
    segments: &[PathSeg],
    fill: Option<&FillStyle>,
    fill_rule: PathFillRule,
    stroke: Option<&StrokeStyle>,
    scissor: Option<Rect>,
) -> Option<DrawBatchImage> {
    let group = RecordedGroup {
        opacity: 1.0,
        cmds: vec![RecordedCmd::Path {
            segments: segments.to_vec(),
            fill: fill.cloned(),
            fill_rule,
            stroke: stroke.cloned(),
        }],
    };
    rasterize_group_to_image(&group, scissor)
}
