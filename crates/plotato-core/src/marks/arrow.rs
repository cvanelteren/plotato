//! Shared 2D Cartesian arrow patch lowering (`PatchSpec::Arrow`).

use super::{ArrowDialect, Ink, MarkSink};
use plotato_style::{
    Color, FontWeight, TextAlign, TextMetricsMode, TextVAlign, Theme,
    clip_arrow_tail_to_text_bbox_styled_for_mode,
};

/// Borrowed parameters for lowering a Cartesian `PatchSpec::Arrow`.
pub struct ArrowMark<'a> {
    pub x: f64,
    pub y: f64,
    pub xytext: [f64; 2],
    pub text: Option<&'a str>,
    pub color: Color,
    pub linewidth: f64,
    pub head_length: f64,
    pub head_width: f64,
    pub font_size: Option<f64>,
    pub clip_text: Option<&'a str>,
    pub clip_ha: Option<TextAlign>,
    pub clip_va: Option<TextVAlign>,
    pub clip_pad_pt: Option<f64>,
    pub clip_rotation_deg: Option<f64>,
    pub clip_bold: bool,
    pub clip_italic: bool,
    pub clip_linespacing: Option<f64>,
}

/// Lower a Cartesian `PatchSpec::Arrow` into `k`.
pub fn lower_arrow<K: MarkSink>(m: &ArrowMark<'_>, theme: &Theme, k: &mut K) {
    let (Some((tx, ty)), Some((sx, sy))) = (k.map_pt(m.x, m.y), k.map_pt(m.xytext[0], m.xytext[1]))
    else {
        return;
    };
    let dx = tx - sx;
    let dy = ty - sy;
    let len = dx.hypot(dy);
    let has_shaft = m.linewidth > 0.0;
    let fs = m.font_size.unwrap_or(theme.font_size);

    match K::PROFILE.arrow_dialect {
        ArrowDialect::SvgCpu => {
            let lw = m.linewidth.max(0.6);
            if len > 1e-3 && len.is_finite() && m.color.a > 0.0 {
                let ux = dx / len;
                let uy = dy / len;
                let (perp_x, perp_y) = (-uy, ux);
                let hl = if has_shaft {
                    m.head_length.max(2.0).min(len * 0.7)
                } else {
                    m.head_length.max(2.0)
                };
                let hw = 0.5 * m.head_width.max(1.5);
                let shaft_x = tx - ux * hl;
                let shaft_y = ty - uy * hl;
                let (csx, csy) = clip_tail_svg_wgpu(
                    m,
                    sx,
                    sy,
                    tx,
                    ty,
                    dx,
                    len,
                    hl,
                    shaft_x,
                    shaft_y,
                    fs,
                    theme,
                    k.text_metrics_mode(),
                );
                if has_shaft && (shaft_x - csx).hypot(shaft_y - csy) > 0.25 {
                    k.arrow_shaft(
                        (csx, csy),
                        (shaft_x, shaft_y),
                        Ink {
                            color: m.color,
                            alpha: 1.0,
                            width_pt: lw,
                        },
                        true,
                    );
                }
                k.arrow_head(
                    (tx, ty),
                    (shaft_x + perp_x * hw, shaft_y + perp_y * hw),
                    (shaft_x - perp_x * hw, shaft_y - perp_y * hw),
                    m.color,
                );
            }
            if let Some(lbl) = m.text.map(str::trim).filter(|s| !s.is_empty()) {
                let align = if dx > 2.0 {
                    TextAlign::Right
                } else if dx < -2.0 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                let (ox, oy) = if len > 1e-3 {
                    (-2.5 * dx / len, -2.5 * dy / len)
                } else {
                    (0.0, 0.0)
                };
                k.label(
                    lbl,
                    sx + ox,
                    sy + oy,
                    fs,
                    FontWeight::Normal,
                    theme.label_color,
                    align,
                );
            }
        }
        ArrowDialect::Pdf => {
            if len.is_finite() && len >= 1e-3 {
                let ux = dx / len;
                let uy = dy / len;
                let (nx, ny) = (-uy, ux);
                let hl_cap = if has_shaft { 0.65 } else { f64::INFINITY };
                let hl = m.head_length.max(1.5).min(len * hl_cap);
                let hw = 0.5 * m.head_width.max(1.5);
                let base_x = tx - ux * hl;
                let base_y = ty - uy * hl;
                k.arrow_head(
                    (tx, ty),
                    (base_x + nx * hw, base_y + ny * hw),
                    (base_x - nx * hw, base_y - ny * hw),
                    m.color,
                );
                if has_shaft {
                    let lw = m.linewidth.max(0.5);
                    let (mut tail_x, mut tail_y) = (sx, sy);
                    if let Some(ctext) = m
                        .clip_text
                        .or(m.text)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        let len_c = len.max(1.0);
                        let ux_c = dx / len_c;
                        let eff_ha = m.clip_ha.unwrap_or_else(|| {
                            if m.clip_text.is_none() {
                                if ux_c > 0.25 {
                                    TextAlign::Right
                                } else if ux_c < -0.25 {
                                    TextAlign::Left
                                } else {
                                    TextAlign::Center
                                }
                            } else {
                                TextAlign::Left
                            }
                        });
                        let eff_va = m.clip_va.unwrap_or(TextVAlign::Center);
                        let eff_pad = m.clip_pad_pt.map(|p| p + 1.5).unwrap_or(2.5);
                        let font_stack = theme.font_family_stack();
                        let (cx, cy) = clip_arrow_tail_to_text_bbox_styled_for_mode(
                            sx,
                            sy,
                            tx,
                            ty,
                            ctext,
                            fs,
                            m.clip_bold,
                            m.clip_italic,
                            m.clip_linespacing,
                            m.clip_rotation_deg.unwrap_or(0.0),
                            eff_ha,
                            eff_va,
                            eff_pad,
                            font_stack.as_ref(),
                            k.text_metrics_mode(),
                        );
                        let max_move = (base_x - sx).hypot(base_y - sy);
                        if (cx - sx).hypot(cy - sy) < max_move {
                            (tail_x, tail_y) = (cx, cy);
                        } else {
                            (tail_x, tail_y) = (base_x, base_y);
                        }
                    }
                    if (base_x - tail_x).hypot(base_y - tail_y) > 0.25 {
                        k.arrow_shaft(
                            (tail_x, tail_y),
                            (base_x, base_y),
                            Ink {
                                color: m.color,
                                alpha: 1.0,
                                width_pt: lw,
                            },
                            false,
                        );
                    }
                }
            }
            if let Some(txt) = m.text.filter(|s| !s.is_empty()) {
                let len_c = len.max(1.0);
                let ux = dx / len_c;
                let uy = dy / len_c;
                let align = if ux > 0.25 {
                    TextAlign::Right
                } else if ux < -0.25 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                k.label(
                    txt,
                    sx - ux * 3.0,
                    sy - uy * 3.0,
                    fs,
                    FontWeight::Normal,
                    theme.label_color,
                    align,
                );
            }
        }
        ArrowDialect::Wgpu => {
            if m.color.a > 0.0 && len.is_finite() && len >= 1e-4 {
                let ux = dx / len;
                let uy = dy / len;
                let (px, py) = (-uy, ux);
                let eff_hl = if m.head_length.is_finite() {
                    let base = m.head_length.max(1.5);
                    if has_shaft { base.min(len * 0.7) } else { base }
                } else if has_shaft {
                    4.5_f64.min(len * 0.7)
                } else {
                    4.5
                };
                let eff_hw = if m.head_width.is_finite() {
                    m.head_width.max(1.0)
                } else {
                    3.0
                };
                let hw = 0.5 * eff_hw;
                let ex = tx - ux * eff_hl;
                let ey = ty - uy * eff_hl;
                let (tail_x, tail_y) = clip_tail_svg_wgpu(
                    m,
                    sx,
                    sy,
                    tx,
                    ty,
                    dx,
                    len,
                    eff_hl,
                    ex,
                    ey,
                    fs,
                    theme,
                    k.text_metrics_mode(),
                );
                if has_shaft && (ex - tail_x).hypot(ey - tail_y) > 0.25 {
                    k.arrow_shaft(
                        (tail_x, tail_y),
                        (ex, ey),
                        Ink {
                            color: m.color,
                            alpha: 1.0,
                            width_pt: m.linewidth,
                        },
                        false,
                    );
                }
                k.arrow_head(
                    (tx, ty),
                    (ex + px * hw, ey + py * hw),
                    (ex - px * hw, ey - py * hw),
                    m.color,
                );
            }
            if let Some(txt) = m.text.filter(|s| !s.is_empty()) {
                let rev_dx = sx - tx;
                let (align, x_off) = if rev_dx > 2.0 {
                    (TextAlign::Left, 2.5)
                } else if rev_dx < -2.0 {
                    (TextAlign::Right, -2.5)
                } else {
                    (TextAlign::Center, 0.0)
                };
                let y_off = if rev_dx.abs() <= 2.0 {
                    if sy < ty { -6.0 } else { 6.0 }
                } else {
                    0.0
                };
                k.label(
                    txt,
                    sx + x_off,
                    sy + y_off,
                    fs,
                    FontWeight::Normal,
                    theme.label_color,
                    align,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn clip_tail_svg_wgpu(
    m: &ArrowMark<'_>,
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    dx: f64,
    len: f64,
    hl: f64,
    shaft_x: f64,
    shaft_y: f64,
    fs: f64,
    theme: &Theme,
    mode: TextMetricsMode,
) -> (f64, f64) {
    if m.linewidth > 0.0
        && let Some(ctext) = m
            .clip_text
            .or(m.text)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let eff_ha = m.clip_ha.unwrap_or_else(|| {
            if m.clip_text.is_none() {
                if dx > 2.0 {
                    TextAlign::Right
                } else if dx < -2.0 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                }
            } else {
                TextAlign::Left
            }
        });
        let eff_va = m.clip_va.unwrap_or(TextVAlign::Center);
        let eff_pad = m.clip_pad_pt.map(|p| p + 1.5).unwrap_or(2.5);
        let font_stack = theme.font_family_stack();
        let (nx, ny) = clip_arrow_tail_to_text_bbox_styled_for_mode(
            sx,
            sy,
            tx,
            ty,
            ctext,
            fs,
            m.clip_bold,
            m.clip_italic,
            m.clip_linespacing,
            m.clip_rotation_deg.unwrap_or(0.0),
            eff_ha,
            eff_va,
            eff_pad,
            font_stack.as_ref(),
            mode,
        );
        let max_move = (len - hl).max(0.0);
        if (nx - sx).hypot(ny - sy) < max_move {
            return (nx, ny);
        }
        return (shaft_x, shaft_y);
    }
    (sx, sy)
}
