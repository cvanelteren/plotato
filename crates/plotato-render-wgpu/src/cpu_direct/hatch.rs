//! Repeating `tiny-skia` pattern hatch fills matching `plotato-export-svg/src/hatch.rs`.

use plotato_style::{Color, HatchPattern, Theme};
use resvg::tiny_skia::{
    BlendMode, FillRule, FilterQuality, LineCap, Mask, Paint, Path, PathBuilder, Pattern, Pixmap,
    Rect as SkiaRect, SpreadMode, Stroke, Transform,
};

use super::primitives::solid_paint;

#[inline]
pub(super) fn resolve_hatch(primary: HatchPattern, fallback: HatchPattern) -> HatchPattern {
    if primary.is_none() { fallback } else { primary }
}

#[inline]
pub(super) fn resolve_hatch_color(
    fill: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    theme: &Theme,
) -> Color {
    match edgecolor {
        Some(ec) if ec.a > 0.0 => ec,
        _ if fill_alpha > 0.25 => fill.contrasting_text_color(),
        _ => theme.axes_edgecolor,
    }
}

/// Build a repeating `6 pt × 6 pt` (scaled by `scale` px/pt) `tiny_skia::Pixmap` hatch tile
/// matching `plotato-export-svg/src/hatch.rs` geometry, stroke width (`0.75 pt`), and dot radius
/// (`0.85 pt`).
fn build_hatch_tile(
    hatch: HatchPattern,
    color: Color,
    alpha: f32,
    scale: f32,
) -> Option<(Pixmap, f32)> {
    if hatch.is_none() {
        return None;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return None;
    }

    let tile_pt = 6.0_f32;
    let tile_px_f = (tile_pt * scale).round().max(4.0);
    let tile_px = tile_px_f as u32;
    let s = tile_px_f / tile_pt;

    let mut tile = Pixmap::new(tile_px, tile_px)?;
    let paint = solid_paint(color, alpha, true);
    let stroke = Stroke {
        width: (0.75 * s).max(0.75),
        line_cap: LineCap::Square,
        ..Stroke::default()
    };

    let stroke_lines = |tile: &mut Pixmap, segs: &[(f32, f32, f32, f32)]| {
        let mut pb = PathBuilder::new();
        for &(x0, y0, x1, y1) in segs {
            pb.move_to(x0 * s, y0 * s);
            pb.line_to(x1 * s, y1 * s);
        }
        if let Some(path) = pb.finish() {
            tile.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    };

    match hatch {
        HatchPattern::None => return None,
        HatchPattern::Slash => {
            stroke_lines(
                &mut tile,
                &[
                    (-1.5, 7.5, 7.5, -1.5),
                    (-1.5, 1.5, 1.5, -1.5),
                    (4.5, 7.5, 7.5, 4.5),
                ],
            );
        }
        HatchPattern::BackSlash => {
            stroke_lines(
                &mut tile,
                &[
                    (-1.5, -1.5, 7.5, 7.5),
                    (-1.5, 4.5, 1.5, 7.5),
                    (4.5, -1.5, 7.5, 1.5),
                ],
            );
        }
        HatchPattern::Cross => {
            stroke_lines(
                &mut tile,
                &[
                    (-1.5, 7.5, 7.5, -1.5),
                    (-1.5, 1.5, 1.5, -1.5),
                    (4.5, 7.5, 7.5, 4.5),
                    (-1.5, -1.5, 7.5, 7.5),
                    (-1.5, 4.5, 1.5, 7.5),
                    (4.5, -1.5, 7.5, 1.5),
                ],
            );
        }
        HatchPattern::Horizontal => {
            stroke_lines(&mut tile, &[(0.0, 3.0, 6.0, 3.0)]);
        }
        HatchPattern::Vertical => {
            stroke_lines(&mut tile, &[(3.0, 0.0, 3.0, 6.0)]);
        }
        HatchPattern::Plus => {
            stroke_lines(&mut tile, &[(0.0, 3.0, 6.0, 3.0), (3.0, 0.0, 3.0, 6.0)]);
        }
        HatchPattern::Dots => {
            let r = (0.85 * s).max(0.6);
            for (cx, cy) in [(1.5 * s, 1.5 * s), (4.5 * s, 4.5 * s)] {
                if let Some(circle) = PathBuilder::from_circle(cx, cy, r) {
                    tile.fill_path(
                        &circle,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }
            }
        }
        HatchPattern::Custom { .. } => {
            let c = hatch.counts();
            let max_d = c.max_density().max(1) as f32;
            let lw_pt = (0.75 / max_d.powf(0.35)).clamp(0.40, 0.75);
            let custom_stroke = Stroke {
                width: (lw_pt * s).max(0.6),
                line_cap: LineCap::Square,
                ..Stroke::default()
            };
            let mut segs: Vec<(f32, f32, f32, f32)> = Vec::new();
            if c.slash > 0 {
                let k = c.slash.min(6) as i32;
                let step = 6.0_f32 / k as f32;
                for m in 0..=(2 * k) {
                    let s_sum = m as f32 * step;
                    let x0 = (-1.5_f32).max(s_sum - 7.5);
                    let x1 = (7.5_f32).min(s_sum + 1.5);
                    if x1 > x0 + 1e-4 {
                        segs.push((x0, s_sum - x0, x1, s_sum - x1));
                    }
                }
            }
            if c.backslash > 0 {
                let k = c.backslash.min(6) as i32;
                let step = 6.0_f32 / k as f32;
                for m in -k..=k {
                    let diff = m as f32 * step;
                    let x0 = (-1.5_f32).max(-1.5 - diff);
                    let x1 = (7.5_f32).min(7.5 - diff);
                    if x1 > x0 + 1e-4 {
                        segs.push((x0, x0 + diff, x1, x1 + diff));
                    }
                }
            }
            if c.horizontal > 0 {
                let k = c.horizontal.min(6) as usize;
                let step = 6.0_f32 / k as f32;
                for m in 0..k {
                    let y = (m as f32 + 0.5) * step;
                    segs.push((0.0, y, 6.0, y));
                }
            }
            if c.vertical > 0 {
                let k = c.vertical.min(6) as usize;
                let step = 6.0_f32 / k as f32;
                for m in 0..k {
                    let x = (m as f32 + 0.5) * step;
                    segs.push((x, 0.0, x, 6.0));
                }
            }
            if !segs.is_empty() {
                let mut pb = PathBuilder::new();
                for &(x0, y0, x1, y1) in &segs {
                    pb.move_to(x0 * s, y0 * s);
                    pb.line_to(x1 * s, y1 * s);
                }
                if let Some(path) = pb.finish() {
                    tile.stroke_path(&path, &paint, &custom_stroke, Transform::identity(), None);
                }
            }
            if c.dots > 0 {
                let k = c.dots.min(4) as usize;
                let step = 6.0_f32 / k as f32;
                let r = ((0.85 / (k as f32).sqrt()).max(0.42) * s).max(0.5);
                for ry in 0..k {
                    for rx in 0..k {
                        let bx = rx as f32 * step;
                        let by = ry as f32 * step;
                        for (ox, oy) in [(0.25_f32, 0.25_f32), (0.75, 0.75)] {
                            if let Some(circle) = PathBuilder::from_circle(
                                (bx + ox * step) * s,
                                (by + oy * step) * s,
                                r,
                            ) {
                                tile.fill_path(
                                    &circle,
                                    &paint,
                                    FillRule::Winding,
                                    Transform::identity(),
                                    None,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    Some((tile, s))
}

/// Overlay a repeating `HatchPattern` inside `path`.
pub(super) fn fill_path_with_hatch(
    pixmap: &mut Pixmap,
    path: &Path,
    hatch: HatchPattern,
    hatch_color: Color,
    alpha: f32,
    scale: f32,
    mask: Option<&Mask>,
) {
    let Some((tile, _)) = build_hatch_tile(hatch, hatch_color, alpha, scale) else {
        return;
    };
    let shader = Pattern::new(
        tile.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Bilinear,
        1.0,
        Transform::identity(),
    );
    let paint = Paint {
        shader,
        blend_mode: BlendMode::SourceOver,
        anti_alias: true,
        force_hq_pipeline: false,
        ..Paint::default()
    };
    pixmap.fill_path(path, &paint, FillRule::Winding, Transform::identity(), mask);
}

/// Overlay a repeating `HatchPattern` inside an axis-aligned rectangle `[x, y, w, h]` in pixels.
pub(super) fn fill_rect_with_hatch(
    pixmap: &mut Pixmap,
    rect: [f32; 4],
    hatch: HatchPattern,
    hatch_color: Color,
    alpha: f32,
    scale: f32,
    mask: Option<&Mask>,
) {
    let [x, y, w, h] = rect;
    if hatch.is_none() || w <= 0.0 || h <= 0.0 {
        return;
    }
    if let Some(skia_rect) = SkiaRect::from_xywh(x, y, w, h) {
        let path = PathBuilder::from_rect(skia_rect);
        fill_path_with_hatch(pixmap, &path, hatch, hatch_color, alpha, scale, mask);
    }
}
