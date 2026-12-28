//! PDF text, mathtext, halo, and anchored-text rendering routines for `krilla`.

use krilla::color::rgb;
use krilla::geom::{PathBuilder, Point, Transform};
use krilla::num::NormalizedF32;
use krilla::paint::{Fill, FillRule, LineCap, LineJoin, Stroke};
use krilla::surface::Surface;
use krilla::text::{GlyphId, KrillaGlyph, TextDirection};
use plotato_core::TextMode;
use plotato_layout::PositionedText;
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, MathFontStyle, MathPrimitive, MathRun, MathRunStyle,
    TextAlign, is_combining_mark, layout_mathtext_with_linespacing,
};
use std::cell::RefCell;

use super::{FontPack, LoadedFont, active_pdf_text_mode, pdf_has_rich_mathtext, pdf_parse_lines};

struct AsciiShapeScratch {
    raw: Vec<(u16, f32, usize)>,
    glyphs: Vec<KrillaGlyph>,
}

thread_local! {
    static ASCII_SHAPE_SCRATCH: RefCell<AsciiShapeScratch> = const {
        RefCell::new(AsciiShapeScratch {
            raw: Vec::new(),
            glyphs: Vec::new(),
        })
    };
}

/// Draw a single-font run, bypassing `krilla`'s per-call `rustybuzz::Face::from_slice` +
/// HarfBuzz shaping via precomputed exact ASCII GID/advance/GPOS-kern tables whenever safe.
#[inline]
fn draw_single_font_run(
    surface: &mut Surface<'_>,
    face: &LoadedFont,
    start_x: f64,
    baseline_y: f64,
    font_size: f64,
    text: &str,
) {
    let pt = Point::from_xy(start_x as f32, baseline_y as f32);
    if text.is_ascii()
        && let Some(shaper) = face.ascii_shaper.as_deref()
    {
        let drawn = ASCII_SHAPE_SCRATCH.with(|cell| {
            let Ok(mut scratch) = cell.try_borrow_mut() else {
                return false;
            };
            let AsciiShapeScratch { raw, glyphs } = &mut *scratch;
            if !shaper.shape_ascii(text, raw) {
                return false;
            }
            glyphs.clear();
            glyphs.reserve(raw.len());
            for &(gid, x_adv, idx) in raw.iter() {
                glyphs.push(KrillaGlyph::new(
                    GlyphId::new(u32::from(gid)),
                    x_adv,
                    0.0,
                    0.0,
                    0.0,
                    idx..(idx + 1),
                    None,
                ));
            }
            surface.draw_glyphs(pt, glyphs, face.font.clone(), text, font_size as f32, false);
            true
        });
        if drawn {
            return;
        }
    }
    surface.draw_text(
        pt,
        face.font.clone(),
        font_size as f32,
        text,
        false,
        TextDirection::Auto,
    );
}

#[derive(Clone, Copy)]
pub(super) struct GlyphRunStyle {
    pub(super) font_size: f64,
    pub(super) bold: bool,
    pub(super) italic: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct AnchoredTextStyle {
    pub(crate) font_size: f64,
    pub(crate) weight: FontWeight,
    pub(crate) color: Color,
    pub(crate) align: TextAlign,
    pub(crate) rotation_deg: f64,
}

/// Draw text without returning its measured advance (skips redundant width measurement
/// when the caller already aligned the anchor).
fn draw_text_with_fallback_void(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    primary: &LoadedFont,
    text: &str,
    pos: [f64; 2],
    style: GlyphRunStyle,
) {
    let [start_x, baseline_y] = pos;
    if text.is_empty() {
        return;
    }
    if text.is_ascii() && text.as_bytes().iter().all(|&b| primary.has_char(b as char)) {
        draw_single_font_run(surface, primary, start_x, baseline_y, style.font_size, text);
        return;
    }
    if !text.chars().any(is_combining_mark) && text.chars().all(|c| primary.has_char(c)) {
        draw_single_font_run(surface, primary, start_x, baseline_y, style.font_size, text);
        return;
    }
    let _ = draw_text_with_fallback(surface, fonts, primary, text, pos, style);
}

pub(super) fn draw_text_with_fallback(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    primary: &LoadedFont,
    text: &str,
    pos: [f64; 2],
    style: GlyphRunStyle,
) -> f64 {
    let [start_x, baseline_y] = pos;
    if text.is_empty() {
        return 0.0;
    }
    if text.is_ascii() && text.as_bytes().iter().all(|&b| primary.has_char(b as char)) {
        draw_single_font_run(surface, primary, start_x, baseline_y, style.font_size, text);
        return primary.measure_width(text, style.font_size, style.bold);
    }
    if !text.chars().any(is_combining_mark) && text.chars().all(|c| primary.has_char(c)) {
        draw_single_font_run(surface, primary, start_x, baseline_y, style.font_size, text);
        return primary.measure_width(text, style.font_size, style.bold);
    }

    let mut pen_x = start_x;
    for (face, seg) in fonts.split_fallback_runs(primary, text, style.italic) {
        if seg.is_empty() {
            continue;
        }
        draw_single_font_run(surface, face, pen_x, baseline_y, style.font_size, &seg);
        pen_x += face.measure_width(&seg, style.font_size, style.bold);
    }
    pen_x - start_x
}

pub(super) fn draw_rich_mathtext_pdf(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    layout: &plotato_style::MathLayout,
    pos: [f64; 2],
    align: TextAlign,
    color: Color,
    halo: Option<(Color, f64)>,
) {
    let [x, y] = pos;
    let draw_all_spans = |surface: &mut Surface<'_>| {
        for (line_idx, line) in layout.lines.iter().enumerate() {
            let base_y = y + layout.line_baselines_pt[line_idx];
            let start_x = match align {
                TextAlign::Left => x,
                TextAlign::Center => x - 0.5 * line.width_pt,
                TextAlign::Right => x - line.width_pt,
            };
            for span in &line.spans {
                if span.text.is_empty() {
                    continue;
                }
                let face = fonts.select_math_style(span.font_style);
                draw_text_with_fallback(
                    surface,
                    fonts,
                    face,
                    &span.text,
                    [start_x + span.x_pt, base_y + span.baseline_y_pt],
                    GlyphRunStyle {
                        font_size: span.font_size_pt,
                        bold: span.font_style.is_bold(),
                        italic: span.font_style.is_italic(),
                    },
                );
            }
        }
    };

    if let Some((hc, hw)) = halo
        && hc.a > 0.0
        && hw.is_finite()
        && hw > 0.0
    {
        let [r8, g8, b8, _] = hc.to_rgba8();
        surface.set_fill(None);
        surface.set_stroke(Some(Stroke {
            paint: rgb::Color::new(r8, g8, b8).into(),
            width: hw as f32,
            miter_limit: 10.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            opacity: NormalizedF32::new(hc.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            dash: None,
        }));
        draw_all_spans(surface);
    }

    if color.a <= 0.0 {
        return;
    }

    let [r8, g8, b8, _] = color.to_rgba8();
    let opacity = NormalizedF32::new(color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE);

    surface.set_stroke(None);
    surface.set_fill(Some(Fill {
        paint: rgb::Color::new(r8, g8, b8).into(),
        opacity,
        rule: FillRule::NonZero,
    }));
    draw_all_spans(surface);

    for (line_idx, line) in layout.lines.iter().enumerate() {
        let base_y = y + layout.line_baselines_pt[line_idx];
        let start_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * line.width_pt,
            TextAlign::Right => x - line.width_pt,
        };
        for prim in &line.primitives {
            match prim {
                MathPrimitive::Rule {
                    x0,
                    y: py,
                    x1,
                    thickness,
                } => {
                    let mut pb = PathBuilder::new();
                    pb.move_to((start_x + x0) as f32, (base_y + py) as f32);
                    pb.line_to((start_x + x1) as f32, (base_y + py) as f32);
                    if let Some(path) = pb.finish() {
                        surface.set_fill(None);
                        surface.set_stroke(Some(Stroke {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            width: *thickness as f32,
                            miter_limit: 10.0,
                            line_cap: LineCap::Butt,
                            line_join: LineJoin::Miter,
                            opacity,
                            dash: None,
                        }));
                        surface.draw_path(&path);
                    }
                }
                MathPrimitive::Polyline {
                    points,
                    stroke_width,
                } => {
                    if points.len() < 2 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    for (idx, (px, py)) in points.iter().enumerate() {
                        if idx == 0 {
                            pb.move_to((start_x + px) as f32, (base_y + py) as f32);
                        } else {
                            pb.line_to((start_x + px) as f32, (base_y + py) as f32);
                        }
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(None);
                        surface.set_stroke(Some(Stroke {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            width: *stroke_width as f32,
                            miter_limit: 10.0,
                            line_cap: LineCap::Round,
                            line_join: LineJoin::Round,
                            opacity,
                            dash: None,
                        }));
                        surface.draw_path(&path);
                    }
                }
                MathPrimitive::Dot { cx, cy, radius } => {
                    let x0 = (start_x + cx) as f32;
                    let y0 = (base_y + cy) as f32;
                    let r = *radius as f32;
                    let c = r * 0.5522848_f32;
                    let mut pb = PathBuilder::new();
                    pb.move_to(x0 + r, y0);
                    pb.cubic_to(x0 + r, y0 + c, x0 + c, y0 + r, x0, y0 + r);
                    pb.cubic_to(x0 - c, y0 + r, x0 - r, y0 + c, x0 - r, y0);
                    pb.cubic_to(x0 - r, y0 - c, x0 - c, y0 - r, x0, y0 - r);
                    pb.cubic_to(x0 + c, y0 - r, x0 + r, y0 - c, x0 + r, y0);
                    pb.close();
                    if let Some(path) = pb.finish() {
                        surface.set_stroke(None);
                        surface.set_fill(Some(Fill {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            opacity,
                            rule: FillRule::NonZero,
                        }));
                        surface.draw_path(&path);
                    }
                }
            }
        }
    }
}

pub(super) fn draw_math_runs_line(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    runs: &[MathRun],
    pos: [f64; 2],
    font_size: f64,
    weight: FontWeight,
    base_italic: bool,
) {
    let [start_x, baseline_y] = pos;
    let bold = weight == FontWeight::Bold;
    let mut pen_x = start_x;
    for run in runs {
        if run.text.is_empty() {
            continue;
        }
        let eff_italic = run.effective_italic(base_italic);
        let loaded = if eff_italic {
            fonts.select_math_style(if bold {
                MathFontStyle::BoldItalic
            } else {
                MathFontStyle::Italic
            })
        } else {
            fonts.select(weight)
        };
        let (run_fs, y_off) = match run.style {
            MathRunStyle::Normal => (font_size, 0.0),
            MathRunStyle::Superscript => ((font_size * 0.70).max(1.0), -0.32 * font_size),
            MathRunStyle::Subscript => ((font_size * 0.70).max(1.0), 0.24 * font_size),
        };
        pen_x += draw_text_with_fallback(
            surface,
            fonts,
            loaded,
            &run.text,
            [pen_x, baseline_y + y_off],
            GlyphRunStyle {
                font_size: run_fs,
                bold,
                italic: eff_italic,
            },
        );
    }
}

/// Draw a `PositionedText` honoring the `plotato-layout` anchor contract.
pub(crate) fn draw_positioned_text(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    pt: &PositionedText,
) {
    draw_text_anchored(
        surface,
        fonts,
        &pt.text,
        [pt.x, pt.y],
        AnchoredTextStyle {
            font_size: pt.font_size,
            weight: pt.weight,
            color: pt.color,
            align: pt.align,
            rotation_deg: pt.rotation_deg,
        },
    );
}

/// Draw a `PositionedText` with a stroke halo behind the glyph fill (used for inner `abc` labels).
pub(crate) fn draw_positioned_text_with_halo(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    pt: &PositionedText,
    halo_color: Color,
    halo_width: f64,
) {
    let lines = pdf_parse_lines(&pt.text);
    if lines.is_empty()
        || !pt.x.is_finite()
        || !pt.y.is_finite()
        || !pt.font_size.is_finite()
        || pt.font_size <= 0.0
        || pt.color.a <= 0.0
    {
        return;
    }

    let rotated = pt.rotation_deg.is_finite() && pt.rotation_deg.abs() > 1e-4;
    if rotated {
        surface.push_transform(&Transform::from_rotate_at(
            pt.rotation_deg as f32,
            pt.x as f32,
            pt.y as f32,
        ));
    }

    if pdf_has_rich_mathtext(&pt.text) {
        let layout = layout_mathtext_with_linespacing(
            &pt.text,
            pt.font_size,
            pt.weight == FontWeight::Bold,
            DEFAULT_LINESPACING,
            &fonts.family_spec,
        );
        draw_rich_mathtext_pdf(
            surface,
            fonts,
            &layout,
            [pt.x, pt.y],
            pt.align,
            pt.color,
            Some((halo_color, halo_width)),
        );
        if rotated {
            surface.pop();
        }
        return;
    }

    let n_lines = lines.len().max(1);
    let line_height = pt.font_size * 1.22;
    let total_offset = (n_lines.saturating_sub(1) as f64) * 0.5 * line_height;

    let draw_lines = |surface: &mut Surface<'_>| {
        for (idx, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let w = fonts.measure_runs_width(line, pt.font_size, pt.weight);
            let start_x = match pt.align {
                TextAlign::Left => pt.x,
                TextAlign::Center => pt.x - 0.5 * w,
                TextAlign::Right => pt.x - w,
            };
            let line_center_y = pt.y - total_offset + idx as f64 * line_height;
            let baseline_y = line_center_y + 0.34 * pt.font_size;
            draw_math_runs_line(
                surface,
                fonts,
                line,
                [start_x, baseline_y],
                pt.font_size,
                pt.weight,
                false,
            );
        }
    };

    if halo_color.a > 0.0 && halo_width.is_finite() && halo_width > 0.0 {
        let [r8, g8, b8, _] = halo_color.to_rgba8();
        surface.set_fill(None);
        surface.set_stroke(Some(Stroke {
            paint: rgb::Color::new(r8, g8, b8).into(),
            width: halo_width as f32,
            miter_limit: 10.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            opacity: NormalizedF32::new(halo_color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            dash: None,
        }));
        draw_lines(surface);
    }

    let [r8, g8, b8, _] = pt.color.to_rgba8();
    surface.set_stroke(None);
    surface.set_fill(Some(Fill {
        paint: rgb::Color::new(r8, g8, b8).into(),
        opacity: NormalizedF32::new(pt.color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
        rule: FillRule::NonZero,
    }));
    draw_lines(surface);

    if rotated {
        surface.pop();
    }
}

/// Draw text anchored at `pos = [x, y]` where `x` respects `align` and `y` is the vertical center,
/// matching SVG `dominant-baseline="central"` via `y + 0.34 * font_size` baseline offset,
/// rotated by `rotation_deg` around `(x, y)`.
pub(crate) fn draw_text_anchored(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    text: &str,
    pos: [f64; 2],
    style: AnchoredTextStyle,
) {
    let [x, y] = pos;
    if text.is_empty()
        || !x.is_finite()
        || !y.is_finite()
        || !style.font_size.is_finite()
        || style.font_size <= 0.0
        || style.color.a <= 0.0
    {
        return;
    }

    // Fast path for plain single-line strings (ticks, plain titles/labels): skips
    // `parse_mathtext_lines` Vec/String allocation completely.
    let plain_mode = active_pdf_text_mode() == TextMode::Plain;
    let is_simple_single_line = if plain_mode {
        !text.as_bytes().iter().any(|&b| b == b'\n' || b == b'\r')
    } else {
        !text
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'$' | b'\\' | b'\n' | b'\r'))
    };
    if is_simple_single_line {
        let [r8, g8, b8, _] = style.color.to_rgba8();
        let opacity =
            NormalizedF32::new(style.color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE);
        let rotated = style.rotation_deg.is_finite() && style.rotation_deg.abs() > 1e-4;
        if rotated {
            surface.push_transform(&Transform::from_rotate_at(
                style.rotation_deg as f32,
                x as f32,
                y as f32,
            ));
        }
        surface.set_stroke(None);
        surface.set_fill(Some(Fill {
            paint: rgb::Color::new(r8, g8, b8).into(),
            opacity,
            rule: FillRule::NonZero,
        }));
        let primary = fonts.select(style.weight);
        let bold = style.weight == FontWeight::Bold;
        let start_x = match style.align {
            TextAlign::Left => x,
            TextAlign::Center => {
                let w = fonts.measure_line_width_styled(text, style.font_size, style.weight, false);
                x - 0.5 * w
            }
            TextAlign::Right => {
                let w = fonts.measure_line_width_styled(text, style.font_size, style.weight, false);
                x - w
            }
        };
        let baseline_y = y + 0.34 * style.font_size;
        draw_text_with_fallback_void(
            surface,
            fonts,
            primary,
            text,
            [start_x, baseline_y],
            GlyphRunStyle {
                font_size: style.font_size,
                bold,
                italic: false,
            },
        );
        if rotated {
            surface.pop();
        }
        return;
    }

    let lines = pdf_parse_lines(text);
    if lines.is_empty() {
        return;
    }

    let [r8, g8, b8, _] = style.color.to_rgba8();
    let opacity = NormalizedF32::new(style.color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE);

    let rotated = style.rotation_deg.is_finite() && style.rotation_deg.abs() > 1e-4;
    if rotated {
        surface.push_transform(&Transform::from_rotate_at(
            style.rotation_deg as f32,
            x as f32,
            y as f32,
        ));
    }

    if pdf_has_rich_mathtext(text) {
        let layout = layout_mathtext_with_linespacing(
            text,
            style.font_size,
            style.weight == FontWeight::Bold,
            DEFAULT_LINESPACING,
            &fonts.family_spec,
        );
        draw_rich_mathtext_pdf(
            surface,
            fonts,
            &layout,
            [x, y],
            style.align,
            style.color,
            None,
        );
        if rotated {
            surface.pop();
        }
        return;
    }

    surface.set_stroke(None);
    surface.set_fill(Some(Fill {
        paint: rgb::Color::new(r8, g8, b8).into(),
        opacity,
        rule: FillRule::NonZero,
    }));

    let n_lines = lines.len().max(1);
    let line_height = style.font_size * 1.22;
    let total_offset = (n_lines.saturating_sub(1) as f64) * 0.5 * line_height;

    for (idx, line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        let w = fonts.measure_runs_width(line, style.font_size, style.weight);
        let start_x = match style.align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * w,
            TextAlign::Right => x - w,
        };
        let line_center_y = y - total_offset + idx as f64 * line_height;
        let baseline_y = line_center_y + 0.34 * style.font_size;

        draw_math_runs_line(
            surface,
            fonts,
            line,
            [start_x, baseline_y],
            style.font_size,
            style.weight,
            false,
        );
    }

    if rotated {
        surface.pop();
    }
}
