//! Vector hatch pattern rendering clipped to rectangles or arbitrary paths.

use super::super::prelude::*;
use super::{make_fill, make_stroke, push_circle_path, with_path_clip, with_rect_clip};

const MAX_HATCH_LINES: usize = 4_096;
const MAX_HATCH_DOTS: usize = 25_000;

#[inline]
pub(in super::super) fn effective_hatch(
    item: HatchPattern,
    axes_hatch: HatchPattern,
) -> HatchPattern {
    if !item.is_none() { item } else { axes_hatch }
}

#[inline]
pub(in super::super) fn hatch_stroke_color(
    edgecolor: Option<Color>,
    alpha: f32,
    theme: &Theme,
) -> Color {
    let base = edgecolor
        .filter(|c| c.a > 0.0)
        .unwrap_or(theme.patch_edgecolor);
    base.with_alpha(base.a * alpha * 0.85)
}

pub(in super::super) fn polygon_bounds(pts: &[[f64; 2]]) -> Option<Rect> {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &[x, y] in pts {
        if x.is_finite() && y.is_finite() {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite() {
        Some(Rect::new(
            xmin,
            ymin,
            (xmax - xmin).max(0.0),
            (ymax - ymin).max(0.0),
        ))
    } else {
        None
    }
}

fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    if !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
        || x1 <= x0
        || y1 <= y0
    {
        return None;
    }
    Some(Rect::new(x0, y0, x1 - x0, y1 - y0))
}

fn draw_hatch_primitives(
    surface: &mut Surface<'_>,
    bounds: Rect,
    clip_bounds: Option<Rect>,
    hatch: HatchPattern,
    color: Color,
) {
    if hatch.is_none() || color.a <= 0.0 || bounds.width <= 0.0 || bounds.height <= 0.0 {
        return;
    }
    let bounds = match clip_bounds {
        Some(clip) => match intersect_rect(bounds, clip) {
            Some(clamped) => clamped,
            None => return,
        },
        None => bounds,
    };
    if !bounds.x.is_finite()
        || !bounds.y.is_finite()
        || !bounds.width.is_finite()
        || !bounds.height.is_finite()
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return;
    }

    let base_step = 5.0_f64;
    let x0 = bounds.x;
    let y0 = bounds.y;
    let x1 = bounds.right();
    let y1 = bounds.bottom();
    let w = bounds.width;
    let h = bounds.height;
    let counts = hatch.counts();

    if counts.dots > 0 {
        let dot_k = counts.dots.min(4) as f64;
        let dot_step = (base_step / dot_k).max(1.25);
        let est_dots = ((w / dot_step) + 2.0) * ((h / dot_step) + 2.0);
        let eff_step = if est_dots > MAX_HATCH_DOTS as f64 {
            dot_step * (est_dots / MAX_HATCH_DOTS as f64).sqrt()
        } else {
            dot_step
        };
        let mut pb = PathBuilder::new();
        let r = (0.65_f32 / (dot_k as f32).sqrt()).max(0.38);
        let mut row = 0usize;
        let mut count = 0usize;
        let mut cy = y0 + 0.5 * eff_step;
        while cy < y1 + eff_step && count < MAX_HATCH_DOTS {
            let x_off = if row.is_multiple_of(2) {
                0.0
            } else {
                0.5 * eff_step
            };
            let mut cx = x0 + 0.5 * eff_step + x_off;
            while cx < x1 + eff_step && count < MAX_HATCH_DOTS {
                push_circle_path(&mut pb, cx as f32, cy as f32, r);
                cx += eff_step;
                count += 1;
            }
            cy += eff_step;
            row += 1;
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(Some(make_fill(color)));
            surface.set_stroke(None);
            surface.draw_path(&path);
        }
    }

    let mut pb = PathBuilder::new();
    let mut has_segments = false;

    if counts.slash > 0 {
        let step = (base_step / counts.slash.min(6) as f64).max(0.9);
        let diag_span = w + 2.0 * h;
        let eff_step = step.max(diag_span / MAX_HATCH_LINES as f64);
        let mut d = -h;
        let mut count = 0usize;
        while d <= w + h && count < MAX_HATCH_LINES {
            pb.move_to((x0 + d) as f32, y1 as f32);
            pb.line_to((x0 + d + h) as f32, y0 as f32);
            has_segments = true;
            d += eff_step;
            count += 1;
        }
    }
    if counts.backslash > 0 {
        let step = (base_step / counts.backslash.min(6) as f64).max(0.9);
        let diag_span = w + 2.0 * h;
        let eff_step = step.max(diag_span / MAX_HATCH_LINES as f64);
        let mut d = -h;
        let mut count = 0usize;
        while d <= w + h && count < MAX_HATCH_LINES {
            pb.move_to((x0 + d) as f32, y0 as f32);
            pb.line_to((x0 + d + h) as f32, y1 as f32);
            has_segments = true;
            d += eff_step;
            count += 1;
        }
    }
    if counts.horizontal > 0 {
        let step = (base_step / counts.horizontal.min(6) as f64).max(0.9);
        let eff_step = step.max(h / MAX_HATCH_LINES as f64);
        let mut y = y0 + 0.5 * eff_step;
        let mut count = 0usize;
        while y < y1 && count < MAX_HATCH_LINES {
            pb.move_to(x0 as f32, y as f32);
            pb.line_to(x1 as f32, y as f32);
            has_segments = true;
            y += eff_step;
            count += 1;
        }
    }
    if counts.vertical > 0 {
        let step = (base_step / counts.vertical.min(6) as f64).max(0.9);
        let eff_step = step.max(w / MAX_HATCH_LINES as f64);
        let mut x = x0 + 0.5 * eff_step;
        let mut count = 0usize;
        while x < x1 && count < MAX_HATCH_LINES {
            pb.move_to(x as f32, y0 as f32);
            pb.line_to(x as f32, y1 as f32);
            has_segments = true;
            x += eff_step;
            count += 1;
        }
    }

    let line_max_d = counts
        .slash
        .max(counts.backslash)
        .max(counts.horizontal)
        .max(counts.vertical)
        .max(1) as f64;
    let stroke_w = if line_max_d <= 1.0 {
        0.55
    } else {
        (0.55 / line_max_d.powf(0.30)).clamp(0.32, 0.55)
    };
    if has_segments
        && let Some(path) = pb.finish()
        && let Some(stroke) = make_stroke(color, stroke_w, &[], LineCap::Butt, LineJoin::Miter)
    {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(in super::super) fn draw_hatch_in_rect(
    surface: &mut Surface<'_>,
    rect: Rect,
    clip_bounds: Rect,
    hatch: HatchPattern,
    color: Color,
) -> Result<(), PdfError> {
    if hatch.is_none() || color.a <= 0.0 || rect.width <= 0.0 || rect.height <= 0.0 {
        return Ok(());
    }
    let Some(clamped) = intersect_rect(rect, clip_bounds) else {
        return Ok(());
    };
    with_rect_clip(surface, clamped, |surface| {
        draw_hatch_primitives(surface, clamped, None, hatch, color);
        Ok(())
    })
}

pub(in super::super) fn draw_hatch_in_path(
    surface: &mut Surface<'_>,
    path: Option<&Path>,
    bounds: Rect,
    clip_bounds: Rect,
    hatch: HatchPattern,
    color: Color,
) -> Result<(), PdfError> {
    if hatch.is_none()
        || path.is_none()
        || color.a <= 0.0
        || bounds.width <= 0.0
        || bounds.height <= 0.0
    {
        return Ok(());
    }
    let Some(clamped) = intersect_rect(bounds, clip_bounds) else {
        return Ok(());
    };
    with_path_clip(surface, path, |surface| {
        draw_hatch_primitives(surface, clamped, None, hatch, color);
        Ok(())
    })
}
