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
    DEFAULT_LINESPACING, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility,
    TextAlign, TextVAlign, Theme, TickDirection, valign_center_y, valign_center_y_with_linespacing,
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
/// Helvetica / Arial / DejaVu Sans so layout never depends on a GPU or renderer callback.
///
/// Strings containing `$` are measured after [`format_mathtext`] conversion so layout
/// reserves the exact rendered width rather than raw LaTeX command length.
pub fn estimate_text_size(text: &str, font_size_pt: f64, bold: bool) -> (f64, f64) {
    estimate_text_size_with_linespacing(text, font_size_pt, bold, DEFAULT_LINESPACING)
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
}
