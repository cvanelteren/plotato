//! Plotato styling, UltraPlot 2.7 visual defaults, perceptual colormaps, and color cycles.

pub(crate) mod catalog;
pub mod color;
pub mod colormap;
pub mod cycle;
pub mod fonts;
pub mod journal;
pub mod mathtext;
pub mod mhchem;
pub mod theme;

pub use color::{Color, StyleError, parse_color, parse_color_with_cycle};
pub use colormap::Colormap;
pub use cycle::ColorCycle;
pub use fonts::{
    clear_registered_fonts, font_registry_generation, register_font_bytes, register_font_dir,
    register_font_file, registered_font_bytes, registered_font_paths,
};
pub use journal::{JOURNAL_PRESET_NAMES, JournalPreset, MM_PER_INCH};
pub use mathtext::{
    MathRun, MathRunStyle, format_mathtext, is_combining_mark, parse_mathtext_lines,
    parse_mathtext_runs,
};
pub use mhchem::{expand_mhchem_in_text, format_chem_formula};
pub use theme::{
    DEFAULT_LINESPACING, FontWeight, HatchPattern, LineCap, LineStyle, MarkerShape,
    SpineVisibility, TextAlign, TextVAlign, Theme, TickDirection, normalize_dash_pattern,
    valign_center_y, valign_center_y_with_linespacing,
};

/// Convert inches to typographic points (`1 in = 72 pt`).
#[inline]
pub fn inches_to_pt(inches: f64) -> f64 {
    inches * 72.0
}

/// Convert typographic points to inches (`1 in = 72 pt`).
#[inline]
pub fn pt_to_inches(pt: f64) -> f64 {
    pt / 72.0
}

/// Convert em units to points given a base font size in points.
#[inline]
pub fn em_to_pt(em: f64, fontsize_pt: f64) -> f64 {
    em * fontsize_pt
}

/// Convert points to pixels at a given DPI.
#[inline]
pub fn pt_to_px(pt: f64, dpi: f64) -> f64 {
    pt * dpi / 72.0
}

/// Deterministic text bounding box estimation `(width_pt, height_pt)` calibrated for
/// Helvetica / Arial / TeX Gyre Heros so layout never depends on a GPU or renderer callback.
///
/// Strings containing `$` are measured after [`format_mathtext`] conversion so layout
/// reserves the exact rendered width rather than raw LaTeX command length.
pub fn estimate_text_size(text: &str, font_size_pt: f64, bold: bool) -> (f64, f64) {
    estimate_text_size_with_linespacing(text, font_size_pt, bold, DEFAULT_LINESPACING)
}

/// Horizontal width scale factor for a requested primary font family relative to
/// Helvetica / TeX Gyre Heros (`1.0`).
#[inline]
pub fn font_family_width_scale(font_family: &str) -> f64 {
    let primary = font_family
        .split(',')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .to_ascii_lowercase();
    if primary.starts_with("dejavu sans mono") || primary.starts_with("dejavu serif") {
        1.08
    } else if primary.starts_with("dejavu sans") {
        1.10
    } else {
        1.0
    }
}

/// Font-family-aware text bounding box estimation `(width_pt, height_pt)`.
///
/// Returns identical dimensions to [`estimate_text_size`] for Helvetica / TeX Gyre Heros /
/// Arial / sans-serif (`1.0×`), while scaling wider metrics such as `DejaVu Sans` (`1.10×`)
/// and `DejaVu Serif` / `DejaVu Sans Mono` (`1.08×`).
pub fn estimate_text_size_for_family(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> (f64, f64) {
    estimate_text_size_for_family_with_linespacing(
        text,
        font_size_pt,
        bold,
        DEFAULT_LINESPACING,
        font_family,
    )
}

pub fn estimate_text_size_for_family_with_linespacing(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    let (w, h) = estimate_text_size_with_linespacing(text, font_size_pt, bold, linespacing);
    let scale = font_family_width_scale(font_family);
    if scale == 1.0 { (w, h) } else { (w * scale, h) }
}

pub fn estimate_text_size_with_linespacing(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
) -> (f64, f64) {
    if text.is_empty() {
        return (0.0, font_size_pt);
    }
    let bold_factor = if bold { 1.06 } else { 1.0 };
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let lines = mathtext::parse_mathtext_lines(text);
    if lines.is_empty() {
        return (0.0, font_size_pt);
    }
    let mut max_line_w = 0.0_f64;
    for line_runs in &lines {
        let mut w = 0.0_f64;
        for run in line_runs {
            let run_scale = match run.style {
                mathtext::MathRunStyle::Normal => 1.0,
                mathtext::MathRunStyle::Superscript | mathtext::MathRunStyle::Subscript => 0.70,
            };
            for ch in run.text.chars() {
                if mathtext::is_combining_mark(ch) {
                    continue;
                }
                let adv = match ch {
                    'i' | 'l' | 'I' | '!' | '|' | '.' | ',' | ':' | ';' | '\'' => 0.28,
                    'f' | 'j' | 'r' | 't' | '(' | ')' | '[' | ']' | '-' => 0.36,
                    ' ' => 0.28,
                    '°' | '¹' | '²' | '³' | '⁰'..='ⁿ' | '₀'..='ₜ' => 0.38,
                    'm' | 'w' | 'M' | 'W' => 0.84,
                    'A'..='Z' => 0.68,
                    '0'..='9' => 0.56,
                    _ => 0.55,
                };
                w += adv * font_size_pt * run_scale * bold_factor;
            }
        }
        if w > max_line_w {
            max_line_w = w;
        }
    }
    let height = (lines.len().max(1) as f64) * font_size_pt * ls;
    (max_line_w, height)
}

/// Clip an arrow's tail `(sx, sy)` against the padded bounding box of text anchored at `(sx, sy)`
/// so the arrow shaft exits cleanly from the text box perimeter toward `(tx, ty)`.
#[allow(clippy::too_many_arguments)]
pub fn clip_arrow_tail_to_text_bbox(
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    text: &str,
    font_size: f64,
    ha: TextAlign,
    va: TextVAlign,
    pad_pt: f64,
) -> (f64, f64) {
    if text.trim().is_empty()
        || !sx.is_finite()
        || !sy.is_finite()
        || !tx.is_finite()
        || !ty.is_finite()
    {
        return (sx, sy);
    }
    let dx = tx - sx;
    let dy = ty - sy;
    let len = dx.hypot(dy);
    if !len.is_finite() || len <= 1e-6 {
        return (sx, sy);
    }

    let fs = if font_size.is_finite() && font_size > 0.0 {
        font_size
    } else {
        9.0
    };
    let pad = if pad_pt.is_finite() && pad_pt >= 0.0 {
        pad_pt
    } else {
        2.5
    };
    let (tw, th) = estimate_text_size(text, fs, false);
    let n_lines = text.split('\n').count().max(1);
    let (x0, x1) = match ha {
        TextAlign::Left => (sx, sx + tw),
        TextAlign::Center => (sx - 0.5 * tw, sx + 0.5 * tw),
        TextAlign::Right => (sx - tw, sx),
    };
    let cy = valign_center_y(sy, va, fs, n_lines);
    let y0 = cy - 0.5 * th;
    let y1 = cy + 0.5 * th;

    let min_x = x0 - pad;
    let max_x = x1 + pad;
    let min_y = y0 - pad;
    let max_y = y1 + pad;

    let (t_enter_x, t_exit_x) = if dx.abs() > 1e-12 {
        let a = (min_x - sx) / dx;
        let b = (max_x - sx) / dx;
        (a.min(b), a.max(b))
    } else if sx < min_x || sx > max_x {
        return (sx, sy);
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };

    let (t_enter_y, t_exit_y) = if dy.abs() > 1e-12 {
        let a = (min_y - sy) / dy;
        let b = (max_y - sy) / dy;
        (a.min(b), a.max(b))
    } else if sy < min_y || sy > max_y {
        return (sx, sy);
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };

    let t_enter = t_enter_x.max(t_enter_y);
    let t_exit = t_exit_x.min(t_exit_y);
    if !t_exit.is_finite() || t_exit < t_enter.max(0.0) || t_exit <= 0.0 {
        return (sx, sy);
    }

    let t_clip = t_exit.clamp(0.0, 1.0);
    (sx + t_clip * dx, sy + t_clip * dy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversions_match_contract() {
        assert!((inches_to_pt(1.0) - 72.0).abs() < 1e-12);
        assert!((inches_to_pt(2.7) - 194.4).abs() < 1e-12);
        assert!((pt_to_inches(72.0) - 1.0).abs() < 1e-12);
        assert!((em_to_pt(1.0, 8.8) - 8.8).abs() < 1e-12);
        assert!((em_to_pt(0.5, 8.8) - 4.4).abs() < 1e-12);
        assert!((pt_to_px(72.0, 300.0) - 300.0).abs() < 1e-12);
        assert!((pt_to_px(36.0, 144.0) - 72.0).abs() < 1e-12);
    }

    #[test]
    fn text_size_estimation_is_deterministic_and_monotonic() {
        let (w_empty, h_empty) = estimate_text_size("", 10.0, false);
        assert_eq!(w_empty, 0.0);
        assert_eq!(h_empty, 10.0);

        let (w_short, h_short) = estimate_text_size("Time (s)", 9.2, false);
        let (w_long, _) = estimate_text_size("Time (seconds)", 9.2, false);
        let (w_bold, _) = estimate_text_size("Time (s)", 9.2, true);
        assert!(w_short > 0.0);
        assert!(w_long > w_short);
        assert!(w_bold > w_short);

        let (w_multi, h_multi) = estimate_text_size("Line 1\nLonger Line 2", 10.0, false);
        let (w_line2, _) = estimate_text_size("Longer Line 2", 10.0, false);
        assert!((w_multi - w_line2).abs() < 1e-12);
        assert!(h_multi > h_short * 1.5);
    }

    #[test]
    fn text_size_estimation_uses_formatted_mathtext() {
        let raw = r"Signal ($\mu$V) vs Time ($10^{-3}$ s)";
        let formatted = format_mathtext(raw);
        assert_eq!(formatted, "Signal (μV) vs Time (10⁻³ s)");
        assert_eq!(
            estimate_text_size(raw, 9.2, false),
            estimate_text_size(&formatted, 9.2, false)
        );
        let (w_raw_est, _) = estimate_text_size(raw, 9.2, false);
        let (w_unformatted, _) =
            estimate_text_size("Signal (muV) vs Time (10^-3 s) extra", 9.2, false);
        assert!(w_raw_est < w_unformatted);
    }

    #[test]
    fn clip_arrow_tail_exits_padded_text_bbox_along_ray() {
        let (tw, th) = estimate_text_size("Peak Value", 10.0, false);
        let pad = 3.0;
        // Horizontal arrow pointing right from centered text at (100, 100) to (200, 100)
        let (cx, cy) = clip_arrow_tail_to_text_bbox(
            100.0,
            100.0,
            200.0,
            100.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Center,
            pad,
        );
        assert!((cx - (100.0 + 0.5 * tw + pad)).abs() < 1e-6);
        assert!((cy - 100.0).abs() < 1e-6);

        // Vertical arrow pointing down from centered text at (100, 100) to (100, 200)
        let (vx, vy) = clip_arrow_tail_to_text_bbox(
            100.0,
            100.0,
            100.0,
            200.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Center,
            pad,
        );
        assert!((vx - 100.0).abs() < 1e-6);
        assert!((vy - (100.0 + 0.5 * th + pad)).abs() < 1e-6);

        // Left-aligned text pointing right exits at sx + tw + pad
        let (lx, ly) = clip_arrow_tail_to_text_bbox(
            50.0,
            50.0,
            200.0,
            50.0,
            "Peak Value",
            10.0,
            TextAlign::Left,
            TextVAlign::Center,
            pad,
        );
        assert!((lx - (50.0 + tw + pad)).abs() < 1e-6);
        assert!((ly - 50.0).abs() < 1e-6);

        // Right-aligned text pointing left exits at sx - tw - pad
        let (rx, ry) = clip_arrow_tail_to_text_bbox(
            200.0,
            50.0,
            10.0,
            50.0,
            "Peak Value",
            10.0,
            TextAlign::Right,
            TextVAlign::Center,
            pad,
        );
        assert!((rx - (200.0 - tw - pad)).abs() < 1e-6);
        assert!((ry - 50.0).abs() < 1e-6);

        // Top-aligned text pointing down exits at sy + th + pad; Bottom-aligned pointing up exits at sy - th - pad
        let (_, ty) = clip_arrow_tail_to_text_bbox(
            100.0,
            50.0,
            100.0,
            200.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Top,
            pad,
        );
        assert!((ty - (50.0 + th + pad)).abs() < 1e-6);

        let (_, by) = clip_arrow_tail_to_text_bbox(
            100.0,
            200.0,
            100.0,
            50.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Bottom,
            pad,
        );
        assert!((by - (200.0 - th - pad)).abs() < 1e-6);

        // Empty text leaves tail unchanged
        assert_eq!(
            clip_arrow_tail_to_text_bbox(
                10.0,
                20.0,
                100.0,
                20.0,
                "",
                10.0,
                TextAlign::Center,
                TextVAlign::Center,
                2.5
            ),
            (10.0, 20.0)
        );
    }

    #[test]
    fn font_family_aware_text_metrics_scales_dejavu_without_changing_default() {
        let base = estimate_text_size("Perturbation Response", 10.0, false);
        assert_eq!(
            estimate_text_size_for_family("Perturbation Response", 10.0, false, "TeX Gyre Heros"),
            base
        );
        assert_eq!(
            estimate_text_size_for_family("Perturbation Response", 10.0, false, "Helvetica"),
            base
        );
        let dejavu_sans =
            estimate_text_size_for_family("Perturbation Response", 10.0, false, "DejaVu Sans");
        assert!((dejavu_sans.0 - base.0 * 1.10).abs() < 1e-9);
        assert!((dejavu_sans.1 - base.1).abs() < 1e-9);

        let dejavu_serif =
            estimate_text_size_for_family("Perturbation Response", 10.0, false, "DejaVu Serif");
        assert!((dejavu_serif.0 - base.0 * 1.08).abs() < 1e-9);

        let dejavu_mono =
            estimate_text_size_for_family("Perturbation Response", 10.0, false, "DejaVu Sans Mono");
        assert!((dejavu_mono.0 - base.0 * 1.08).abs() < 1e-9);
    }
}
