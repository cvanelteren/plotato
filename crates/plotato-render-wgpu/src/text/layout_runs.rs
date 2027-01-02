//! Per-label glyph and math primitive placement in local pixel coordinates.

use plotato_style::{
    FontWeight, MathFontStyle, MathPrimitive, MathRun, MathRunStyle, TextAlign, is_combining_mark,
    layout_mathtext_with_linespacing_styled,
};

use super::TextLabel;
use super::cache::{GlyphRef, GlyphStore, is_printable_ascii, is_tick_ascii};
use super::fonts::{ASCII_MIN, FontPack, measure_line_width_px_styled};

pub(super) struct PlacedGlyph {
    pub lx: i32,
    pub ly: i32,
    pub width: usize,
    pub height: usize,
    pub glyph_ref: GlyphRef,
}

pub(super) struct PlacedLabel {
    pub placed: Vec<PlacedGlyph>,
    pub px_primitives: Vec<MathPrimitive>,
    pub min_lx: i32,
    pub min_ly: i32,
    pub max_lx: i32,
    pub max_ly: i32,
}

impl PlacedLabel {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            placed: Vec::with_capacity(capacity),
            px_primitives: Vec::new(),
            min_lx: i32::MAX,
            min_ly: i32::MAX,
            max_lx: i32::MIN,
            max_ly: i32::MIN,
        }
    }

    pub(super) fn clear(&mut self) {
        self.placed.clear();
        self.px_primitives.clear();
        self.min_lx = i32::MAX;
        self.min_ly = i32::MAX;
        self.max_lx = i32::MIN;
        self.max_ly = i32::MIN;
    }

    pub(super) fn is_empty(&self) -> bool {
        (self.placed.is_empty() && self.px_primitives.is_empty())
            || self.min_lx >= self.max_lx
            || self.min_ly >= self.max_ly
    }

    fn expand_bounds(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        self.min_lx = self.min_lx.min(x0);
        self.min_ly = self.min_ly.min(y0);
        self.max_lx = self.max_lx.max(x1);
        self.max_ly = self.max_ly.max(y1);
    }

    fn place_text_run(
        &mut self,
        fonts: &FontPack,
        glyph_cache: &mut GlyphStore,
        text: &str,
        style_px: (MathFontStyle, f32),
        pen_x: &mut f32,
        baseline_y: f32,
    ) {
        let (style, run_px) = style_px;
        let run_size_key = (run_px * 16.0).round() as u32;
        let bytes = text.as_bytes();
        if let Some((font_slot, font, meta)) = fonts.ascii_meta_for_style(style)
            && meta.all_present
            && is_printable_ascii(bytes)
            && let Some(page_idx) =
                glyph_cache.try_get_or_create_ascii_page(font_slot, run_size_key, run_px.to_bits())
        {
            let skip_kern = meta.tick_chars_no_kern && is_tick_ascii(bytes);
            let mut prev_idx: Option<u16> = None;
            for &b in bytes {
                let ai = (b - ASCII_MIN) as usize;
                let gidx = meta.glyph_ids[ai];
                if !skip_kern
                    && let Some(pidx) = prev_idx
                    && let Some(kern) = font.horizontal_kern_indexed(pidx, gidx, run_px)
                {
                    *pen_x += kern;
                }
                let (metrics, _) = glyph_cache.ensure_ascii_glyph(page_idx, ai, font, gidx, run_px);
                if metrics.width > 0 && metrics.height > 0 {
                    let gx = (*pen_x + metrics.xmin as f32).round() as i32;
                    let gy =
                        (baseline_y - (metrics.ymin + metrics.height as i32) as f32).round() as i32;
                    self.expand_bounds(
                        gx,
                        gy,
                        gx + metrics.width as i32,
                        gy + metrics.height as i32,
                    );
                    self.placed.push(PlacedGlyph {
                        lx: gx,
                        ly: gy,
                        width: metrics.width,
                        height: metrics.height,
                        glyph_ref: GlyphRef::Ascii {
                            page: page_idx as u8,
                            idx: ai as u8,
                        },
                    });
                }
                *pen_x += metrics.advance_width;
                prev_idx = Some(gidx);
            }
            return;
        }

        let mut prev_ch: Option<(u8, char)> = None;
        let mut last_base_box: Option<(f32, f32)> = None;

        for ch in text.chars() {
            let (font_slot, font) = fonts.font_for_char_styled(style, ch);
            if is_combining_mark(ch) {
                let key = (font_slot, ch, run_size_key);
                let (glyph_ref, (metrics, _)) =
                    glyph_cache.ensure_general_glyph(key, font, ch, run_px);
                if metrics.width > 0 && metrics.height > 0 {
                    let (gx, gy) = if let Some((bcx, btop)) = last_base_box {
                        let x = (bcx - 0.5 * metrics.width as f32).round() as i32;
                        let gap = (run_px * 0.08).clamp(1.0, 3.0);
                        let y = (btop - metrics.height as f32 - gap).round() as i32;
                        (x, y)
                    } else {
                        let x = (*pen_x + metrics.xmin as f32).round() as i32;
                        let y = (baseline_y - (metrics.ymin + metrics.height as i32) as f32).round()
                            as i32;
                        (x, y)
                    };
                    self.expand_bounds(
                        gx,
                        gy,
                        gx + metrics.width as i32,
                        gy + metrics.height as i32,
                    );
                    self.placed.push(PlacedGlyph {
                        lx: gx,
                        ly: gy,
                        width: metrics.width,
                        height: metrics.height,
                        glyph_ref,
                    });
                }
                continue;
            }
            if let Some((prev_slot, prev)) = prev_ch
                && prev_slot == font_slot
                && let Some(kern) = font.horizontal_kern(prev, ch, run_px)
            {
                *pen_x += kern;
            }
            let key = (font_slot, ch, run_size_key);
            let (glyph_ref, (metrics, _)) = glyph_cache.ensure_general_glyph(key, font, ch, run_px);
            if metrics.width > 0 && metrics.height > 0 {
                let gx = (*pen_x + metrics.xmin as f32).round() as i32;
                let gy =
                    (baseline_y - (metrics.ymin + metrics.height as i32) as f32).round() as i32;
                self.expand_bounds(
                    gx,
                    gy,
                    gx + metrics.width as i32,
                    gy + metrics.height as i32,
                );
                last_base_box = Some((gx as f32 + 0.5 * metrics.width as f32, gy as f32));
                self.placed.push(PlacedGlyph {
                    lx: gx,
                    ly: gy,
                    width: metrics.width,
                    height: metrics.height,
                    glyph_ref,
                });
            } else {
                last_base_box = None;
            }
            *pen_x += metrics.advance_width;
            prev_ch = Some((font_slot, ch));
        }
    }
}

fn measure_line_width_cached(
    fonts: &FontPack,
    glyph_cache: &GlyphStore,
    style: MathFontStyle,
    line: &str,
    px_size: f32,
) -> f32 {
    let bytes = line.as_bytes();
    if let Some((font_slot, font, meta)) = fonts.ascii_meta_for_style(style)
        && meta.all_present
        && is_printable_ascii(bytes)
    {
        let size_key = (px_size * 16.0).round() as u32;
        let px_bits = px_size.to_bits();
        let skip_kern = meta.tick_chars_no_kern && is_tick_ascii(bytes);
        let mut w = 0.0_f32;
        let mut prev_idx: Option<u16> = None;
        for &b in bytes {
            let ai = (b - ASCII_MIN) as usize;
            let gidx = meta.glyph_ids[ai];
            if !skip_kern
                && let Some(pidx) = prev_idx
                && let Some(kern) = font.horizontal_kern_indexed(pidx, gidx, px_size)
            {
                w += kern;
            }
            let adv = glyph_cache
                .lookup_ascii_advance(font_slot, size_key, px_bits, ai)
                .unwrap_or_else(|| font.metrics_indexed(gidx, px_size).advance_width);
            w += adv;
            prev_idx = Some(gidx);
        }
        return w;
    }
    measure_line_width_px_styled(fonts, style, line, px_size)
}

fn measure_runs_width_cached(
    fonts: &FontPack,
    glyph_cache: &GlyphStore,
    weight: FontWeight,
    base_italic: bool,
    runs: &[MathRun],
    px_size: f32,
) -> f32 {
    let bold = matches!(weight, FontWeight::Bold);
    let mut w = 0.0_f32;
    for run in runs {
        let run_px = match run.style {
            MathRunStyle::Normal => px_size,
            MathRunStyle::Superscript | MathRunStyle::Subscript => {
                (px_size * 0.70).clamp(1.0, 512.0)
            }
        };
        let eff_italic = run.effective_italic(base_italic);
        let style = match (bold, eff_italic) {
            (false, false) => MathFontStyle::Normal,
            (true, false) => MathFontStyle::Bold,
            (false, true) => MathFontStyle::Italic,
            (true, true) => MathFontStyle::BoldItalic,
        };
        w += measure_line_width_cached(fonts, glyph_cache, style, &run.text, run_px);
    }
    w
}

pub(super) fn place_rich_mathtext_label_into(
    out: &mut PlacedLabel,
    label: &TextLabel,
    fonts: &FontPack,
    glyph_cache: &mut GlyphStore,
    scale: f32,
    linespacing: f32,
    font_family: &str,
) {
    let layout = layout_mathtext_with_linespacing_styled(
        &label.text,
        label.font_size_pt,
        matches!(label.weight, FontWeight::Bold),
        label.italic,
        linespacing as f64,
        font_family,
    );
    for (line_idx, line) in layout.lines.iter().enumerate() {
        let base_y_px = (layout.line_baselines_pt[line_idx] as f32) * scale;
        let line_w_px = (line.width_pt as f32) * scale;
        let start_x = match label.align {
            TextAlign::Left => 0.0,
            TextAlign::Center => -0.5 * line_w_px,
            TextAlign::Right => -line_w_px,
        };

        for span in &line.spans {
            if span.text.is_empty() {
                continue;
            }
            let run_px = (span.font_size_pt as f32 * scale).clamp(1.0, 512.0);
            let mut pen_x = start_x + (span.x_pt as f32) * scale;
            let baseline_y = base_y_px + (span.baseline_y_pt as f32) * scale;
            out.place_text_run(
                fonts,
                glyph_cache,
                &span.text,
                (span.font_style, run_px),
                &mut pen_x,
                baseline_y,
            );
        }

        let sf = scale as f64;
        let ox_f = start_x as f64;
        let oy_f = base_y_px as f64;
        for prim in &line.primitives {
            match prim {
                MathPrimitive::Rule {
                    x0,
                    y: py,
                    x1,
                    thickness,
                } => {
                    let px0 = ox_f + x0 * sf;
                    let px1 = ox_f + x1 * sf;
                    let py0 = oy_f + py * sf;
                    let t = (thickness * sf).max(1.0);
                    out.expand_bounds(
                        px0.min(px1).floor() as i32 - 1,
                        (py0 - 0.5 * t).floor() as i32 - 1,
                        px0.max(px1).ceil() as i32 + 1,
                        (py0 + 0.5 * t).ceil() as i32 + 1,
                    );
                    out.px_primitives.push(MathPrimitive::Rule {
                        x0: px0,
                        y: py0,
                        x1: px1,
                        thickness: t,
                    });
                }
                MathPrimitive::Polyline {
                    points,
                    stroke_width,
                } => {
                    let sw = (stroke_width * sf).max(1.0);
                    let r = (0.5 * sw).ceil() as i32 + 1;
                    let mut pts = Vec::with_capacity(points.len());
                    for &(px, py) in points {
                        let sx = ox_f + px * sf;
                        let sy = oy_f + py * sf;
                        out.expand_bounds(
                            sx.floor() as i32 - r,
                            sy.floor() as i32 - r,
                            sx.ceil() as i32 + r,
                            sy.ceil() as i32 + r,
                        );
                        pts.push((sx, sy));
                    }
                    out.px_primitives.push(MathPrimitive::Polyline {
                        points: pts,
                        stroke_width: sw,
                    });
                }
                MathPrimitive::Dot { cx, cy, radius } => {
                    let sx = ox_f + cx * sf;
                    let sy = oy_f + cy * sf;
                    let rad = (radius * sf).max(0.8);
                    let r = rad.ceil() as i32 + 1;
                    out.expand_bounds(
                        sx.floor() as i32 - r,
                        sy.floor() as i32 - r,
                        sx.ceil() as i32 + r,
                        sy.ceil() as i32 + r,
                    );
                    out.px_primitives.push(MathPrimitive::Dot {
                        cx: sx,
                        cy: sy,
                        radius: rad,
                    });
                }
            }
        }
    }
}

pub(super) fn place_plain_single_line_into(
    out: &mut PlacedLabel,
    label: &TextLabel,
    fonts: &FontPack,
    glyph_cache: &mut GlyphStore,
    px_size: f32,
) {
    let style = match (matches!(label.weight, FontWeight::Bold), label.italic) {
        (false, false) => MathFontStyle::Normal,
        (true, false) => MathFontStyle::Bold,
        (false, true) => MathFontStyle::Italic,
        (true, true) => MathFontStyle::BoldItalic,
    };
    let line_w = measure_line_width_cached(fonts, glyph_cache, style, &label.text, px_size);
    let mut pen_x = match label.align {
        TextAlign::Left => 0.0,
        TextAlign::Center => -0.5 * line_w,
        TextAlign::Right => -line_w,
    };
    let baseline_y = 0.34 * px_size;
    out.place_text_run(
        fonts,
        glyph_cache,
        &label.text,
        (style, px_size),
        &mut pen_x,
        baseline_y,
    );
}

pub(super) fn place_plain_lines_label_into(
    out: &mut PlacedLabel,
    label: &TextLabel,
    lines: &[Vec<MathRun>],
    fonts: &FontPack,
    glyph_cache: &mut GlyphStore,
    px_size: f32,
    linespacing: f32,
) {
    let n_lines = lines.len().max(1);
    let line_height = px_size * linespacing;
    let total_offset = (n_lines.saturating_sub(1) as f32) * 0.5 * line_height;

    for (line_idx, line_runs) in lines.iter().enumerate() {
        if line_runs.is_empty() {
            continue;
        }
        let line_w = measure_runs_width_cached(
            fonts,
            glyph_cache,
            label.weight,
            label.italic,
            line_runs,
            px_size,
        );
        let start_x = match label.align {
            TextAlign::Left => 0.0,
            TextAlign::Center => -0.5 * line_w,
            TextAlign::Right => -line_w,
        };
        let line_center_y = -total_offset + (line_idx as f32) * line_height;
        let base_baseline_y = line_center_y + 0.34 * px_size;

        let mut pen_x = start_x;
        for run in line_runs {
            let (run_px, y_off_px) = match run.style {
                MathRunStyle::Normal => (px_size, 0.0_f32),
                MathRunStyle::Superscript => ((px_size * 0.70).clamp(1.0, 512.0), -0.32 * px_size),
                MathRunStyle::Subscript => ((px_size * 0.70).clamp(1.0, 512.0), 0.24 * px_size),
            };
            let eff_italic = run.effective_italic(label.italic);
            let run_math_style = match (matches!(label.weight, FontWeight::Bold), eff_italic) {
                (false, false) => MathFontStyle::Normal,
                (true, false) => MathFontStyle::Bold,
                (false, true) => MathFontStyle::Italic,
                (true, true) => MathFontStyle::BoldItalic,
            };
            let baseline_y = base_baseline_y + y_off_px;
            out.place_text_run(
                fonts,
                glyph_cache,
                &run.text,
                (run_math_style, run_px),
                &mut pen_x,
                baseline_y,
            );
        }
    }
}

#[inline]
pub(crate) fn push_positioned_label(
    labels: &mut Vec<TextLabel>,
    pt: &plotato_layout::PositionedText,
) {
    if pt.text.is_empty() {
        return;
    }
    labels.push(TextLabel {
        text: pt.text.clone(),
        x_pt: pt.x,
        y_pt: pt.y,
        font_size_pt: pt.font_size,
        weight: pt.weight,
        color: pt.color,
        align: pt.align,
        rotation_deg: pt.rotation_deg,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
        font_family: None,
    });
}
