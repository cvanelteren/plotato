use super::push_simple_line;
use crate::hatch::{HatchRegistry, resolve_hatch_color};
use crate::markers::push_marker;
use crate::util::{DataMapper2D, push_custom_dash_attr, push_opacity_attr};
use plotato_core::StepMode;
use plotato_style::{Color, HatchPattern, LineCap, LineStyle, MarkerShape, Theme};
use std::fmt::Write as _;

const DENSE_LINE_POINT_THRESHOLD: usize = 2_000;

/// Fast 4-decimal fixed-point formatter for dense SVG polylines (`>= 2,000` points).
///
/// Uses scaled `i64` arithmetic for `|v| <= 1e11` (avoiding `std::fmt` float formatting
/// overhead and eliminating 2-decimal staircase quantization), normalizing `-0.0` to
/// `"0.0000"`, and falling back safely to `write!("{v:.4}")` for very large or non-finite values.
#[inline]
fn push_fixed4(out: &mut String, v: f64) {
    if !v.is_finite() || v.abs() > 1e11 {
        let _ = write!(out, "{v:.4}");
        return;
    }
    let scaled = (v * 10_000.0).round() as i64;
    if scaled == 0 {
        out.push_str("0.0000");
        return;
    }
    if scaled < 0 {
        out.push('-');
    }
    let abs = scaled.unsigned_abs();
    let int_part = abs / 10_000;
    let frac_part = (abs % 10_000) as u32;

    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    if int_part == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        let mut n = int_part;
        while n > 0 {
            pos -= 1;
            buf[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    // SAFETY: `buf[pos..]` contains only ASCII digits `b'0'..=b'9'`.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[pos..]) });

    let frac_bytes = [
        b'.',
        b'0' + (frac_part / 1_000) as u8,
        b'0' + ((frac_part / 100) % 10) as u8,
        b'0' + ((frac_part / 10) % 10) as u8,
        b'0' + (frac_part % 10) as u8,
    ];
    // SAFETY: `frac_bytes` contains only `'.'` and ASCII digits.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&frac_bytes) });
}

#[inline]
fn push_cmd_xy4(out: &mut String, prefix: &str, x: f64, y: f64) {
    out.push_str(prefix);
    push_fixed4(out, x);
    out.push(' ');
    push_fixed4(out, y);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_line(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    capstyle: Option<LineCap>,
    marker: MarkerShape,
    markersize: f64,
    markerfacecolor: Option<Color>,
    markeredgecolor: Option<Color>,
    markeredgewidth: Option<f64>,
    alpha: f32,
    step: StepMode,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && eff_alpha > 0.0 {
        let use_dense_fixed4 = n >= DENSE_LINE_POINT_THRESHOLD;
        let cap = if use_dense_fixed4 {
            let per_pt = match step {
                StepMode::None => 22,
                StepMode::Pre | StepMode::Post => 44,
                StepMode::Mid => 66,
            };
            n.saturating_mul(per_pt)
        } else {
            0
        };
        let mut path_d = String::with_capacity(cap);
        let mut prev_pt: Option<(f64, f64)> = None;
        let mut seg_len = 0usize;
        let mut seg_start_pt: Option<(f64, f64)> = None;

        if use_dense_fixed4 {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    if let Some((ax, ay)) = prev_pt {
                        if seg_len == 1
                            && let Some((sx, sy)) = seg_start_pt
                        {
                            push_cmd_xy4(&mut path_d, "M ", sx, sy);
                        }
                        match step {
                            StepMode::None => {
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                            StepMode::Pre => {
                                push_cmd_xy4(&mut path_d, " L ", ax, py);
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                            StepMode::Post => {
                                push_cmd_xy4(&mut path_d, " L ", px, ay);
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                push_cmd_xy4(&mut path_d, " L ", mx, ay);
                                push_cmd_xy4(&mut path_d, " L ", mx, py);
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                        }
                        seg_len += 1;
                    } else {
                        if !path_d.is_empty() {
                            path_d.push(' ');
                        }
                        seg_start_pt = Some((px, py));
                        seg_len = 1;
                    }
                    prev_pt = Some((px, py));
                } else {
                    prev_pt = None;
                    seg_start_pt = None;
                    seg_len = 0;
                }
            }
        } else {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    if let Some((ax, ay)) = prev_pt {
                        if seg_len == 1
                            && let Some((sx, sy)) = seg_start_pt
                        {
                            let _ = write!(path_d, "M {sx:.2} {sy:.2}");
                        }
                        match step {
                            StepMode::None => {
                                let _ = write!(path_d, " L {px:.2} {py:.2}");
                            }
                            StepMode::Pre => {
                                let _ = write!(path_d, " L {ax:.2} {py:.2} L {px:.2} {py:.2}");
                            }
                            StepMode::Post => {
                                let _ = write!(path_d, " L {px:.2} {ay:.2} L {px:.2} {py:.2}");
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                let _ = write!(
                                    path_d,
                                    " L {mx:.2} {ay:.2} L {mx:.2} {py:.2} L {px:.2} {py:.2}"
                                );
                            }
                        }
                        seg_len += 1;
                    } else {
                        if !path_d.is_empty() {
                            path_d.push(' ');
                        }
                        seg_start_pt = Some((px, py));
                        seg_len = 1;
                    }
                    prev_pt = Some((px, py));
                } else {
                    prev_pt = None;
                    seg_start_pt = None;
                    seg_len = 0;
                }
            }
        }

        if !path_d.is_empty() {
            let is_dashed = has_custom_dash || !linestyle.dash_array(linewidth).is_empty();
            let linecap = capstyle.map_or(
                if is_dashed { "butt" } else { "round" },
                LineCap::as_svg_str,
            );
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"{linecap}\" stroke-linejoin=\"round\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", eff_alpha);
            push_custom_dash_attr(out, linestyle, linewidth, dash_pattern, dash_offset);
            out.push_str("/>\n");
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let mfc = markerfacecolor.unwrap_or(color);
        let mec = markeredgecolor;
        let mew = markeredgewidth
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                push_marker(out, marker, px, py, markersize, mfc, mec, mew, alpha);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_fill_between(
    out: &mut String,
    x: &[f64],
    y1: &[f64],
    y2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }

    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();

    let flush_run = |out: &mut String, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            let mut path_d = String::new();
            let _ = write!(path_d, "M {:.2} {:.2}", top[0].0, top[0].1);
            for &(px, py) in &top[1..] {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            for &(px, py) in bot.iter().rev() {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            path_d.push_str(" Z");

            if let Some(pat_id) = hatch_id.as_deref() {
                if fill_alpha > 0.0 {
                    let _ = write!(out, "<path d=\"{path_d}\" fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    out.push_str(" stroke=\"none\"/>\n");
                }
                let _ = write!(out, "<path d=\"{path_d}\" fill=\"url(#{pat_id})\"");
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            } else {
                let _ = write!(out, "<path d=\"{path_d}\"");
                if fill_alpha > 0.0 {
                    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                } else {
                    out.push_str(" fill=\"none\"");
                }
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        if let (Some(p1), Some(p2)) = (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i]))
        {
            run_top.push(p1);
            run_bot.push(p2);
        } else {
            flush_run(out, &mut run_top, &mut run_bot);
        }
    }
    flush_run(out, &mut run_top, &mut run_bot);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_errorbar(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    xerr_low: Option<&[f64]>,
    yerr_low: Option<&[f64]>,
    color: Color,
    ecolor: Option<Color>,
    linewidth: f64,
    elinewidth: Option<f64>,
    capsize: f64,
    capthick: Option<f64>,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let err_col = ecolor.unwrap_or(color);
    let err_alpha = (err_col.a * alpha).clamp(0.0, 1.0);
    let stem_lw = elinewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| linewidth.max(0.8));
    let cap_lw = capthick
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(stem_lw);

    // Connecting data line (split on NaN/Inf)
    if linewidth > 0.0 && eff_alpha > 0.0 {
        render_line(
            out,
            x,
            y,
            color,
            linewidth,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            alpha,
            StepMode::None,
            mapper,
        );
    }

    // Error bars + perpendicular end caps
    if err_alpha > 0.0 {
        for i in 0..n {
            let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
                continue;
            };

            let x_up = xerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let x_dn = match xerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => x_up,
            };
            if (x_up.is_some() || x_dn.is_some())
                && let (Some((x_lo, _)), Some((x_hi, _))) = (
                    mapper.map_point(x[i] - x_dn.unwrap_or(0.0), y[i]),
                    mapper.map_point(x[i] + x_up.unwrap_or(0.0), y[i]),
                )
            {
                if stem_lw > 0.0 {
                    push_simple_line(out, x_lo, py, x_hi, py, err_col, stem_lw, err_alpha);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if x_dn.is_some() {
                        push_simple_line(
                            out,
                            x_lo,
                            py - capsize,
                            x_lo,
                            py + capsize,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                    if x_up.is_some() {
                        push_simple_line(
                            out,
                            x_hi,
                            py - capsize,
                            x_hi,
                            py + capsize,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                }
            }

            let y_up = yerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let y_dn = match yerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => y_up,
            };
            if (y_up.is_some() || y_dn.is_some())
                && let (Some((_, y_lo)), Some((_, y_hi))) = (
                    mapper.map_point(x[i], y[i] - y_dn.unwrap_or(0.0)),
                    mapper.map_point(x[i], y[i] + y_up.unwrap_or(0.0)),
                )
            {
                if stem_lw > 0.0 {
                    push_simple_line(out, px, y_lo, px, y_hi, err_col, stem_lw, err_alpha);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if y_dn.is_some() {
                        push_simple_line(
                            out,
                            px - capsize,
                            y_lo,
                            px + capsize,
                            y_lo,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                    if y_up.is_some() {
                        push_simple_line(
                            out,
                            px - capsize,
                            y_hi,
                            px + capsize,
                            y_hi,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                }
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                push_marker(out, marker, px, py, markersize, color, None, 0.0, alpha);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_stem(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    baseline: f64,
    line_color: Color,
    marker_color: Color,
    linewidth: f64,
    markersize: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let lw = linewidth.max(0.5);
    let line_alpha = (line_color.a * alpha).clamp(0.0, 1.0);

    // Horizontal baseline across the stem data x-span
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            min_x = min_x.min(x[i]);
            max_x = max_x.max(x[i]);
        }
    }
    if min_x.is_finite()
        && max_x.is_finite()
        && baseline.is_finite()
        && let (Some((bx0, by0)), Some((bx1, _))) = (
            mapper.map_point(min_x, baseline),
            mapper.map_point(max_x, baseline),
        )
    {
        let (x_start, x_end) = if (bx1 - bx0).abs() < 1.0 {
            (mapper.plot_box.x, mapper.plot_box.right())
        } else {
            (bx0, bx1)
        };
        push_simple_line(
            out,
            x_start,
            by0,
            x_end,
            by0,
            line_color,
            (lw * 0.85).max(0.5),
            (line_alpha * 0.75).clamp(0.0, 1.0),
        );
    }

    // Stems & head markers
    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let Some((bx, by)) = mapper.map_point(x[i], baseline) else {
            continue;
        };
        push_simple_line(out, bx, by, px, py, line_color, lw, line_alpha);
        if markersize > 0.0 {
            push_marker(
                out,
                MarkerShape::Circle,
                px,
                py,
                markersize,
                marker_color,
                None,
                0.0,
                alpha,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_layout::Rect;

    fn fmt4(v: f64) -> String {
        let mut s = String::new();
        push_fixed4(&mut s, v);
        s
    }

    #[test]
    fn push_fixed4_handles_zero_negatives_rounding_and_large_values() {
        assert_eq!(fmt4(0.0), "0.0000");
        assert_eq!(fmt4(-0.0), "0.0000");
        assert_eq!(fmt4(-0.00001), "0.0000");
        assert_eq!(fmt4(-0.00006), "-0.0001");
        assert_eq!(fmt4(0.00006), "0.0001");
        assert_eq!(fmt4(-12.34567), "-12.3457");
        assert_eq!(fmt4(123.45674), "123.4567");
        assert_eq!(fmt4(9.99999), "10.0000");
        assert_eq!(fmt4(-9.99999), "-10.0000");
        assert_eq!(fmt4(100000.0), "100000.0000");
        // Overflow fallback for |v| > 1e11
        assert_eq!(fmt4(1.5e12), format!("{:.4}", 1.5e12_f64));
        assert_eq!(fmt4(-2.25e12), format!("{:.4}", -2.25e12_f64));
        // Non-finite fallback never panics
        assert_eq!(fmt4(f64::NAN), "NaN");
        assert_eq!(fmt4(f64::INFINITY), "inf");
    }

    #[test]
    fn dense_line_uses_4_decimal_precision_while_ordinary_line_stays_2_decimal() {
        let scale = ScaleKind::Linear;
        let norm = ColorNorm::Linear;
        let mapper = DataMapper2D {
            plot_box: Rect::new(10.0, 20.0, 200.0, 100.0),
            x_bounds: (0.0, 1.0),
            y_bounds: (0.0, 1.0),
            xscale: &scale,
            yscale: &scale,
            invert_x: false,
            invert_y: false,
            color_norm: &norm,
        };

        // Ordinary (< 2,000 points) stays 2-decimal
        let xs_small: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
        let ys_small: Vec<f64> = xs_small.iter().map(|&x| x * x).collect();
        let mut svg_small = String::new();
        render_line(
            &mut svg_small,
            &xs_small,
            &ys_small,
            Color::BLACK,
            1.2,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            1.0,
            StepMode::None,
            &mapper,
        );
        assert!(svg_small.contains("M 10.00 120.00"));
        assert!(!svg_small.contains("M 10.0000 120.0000"));

        // Dense (>= 2,000 points) uses 4-decimal formatting and handles NaN gap cleanly
        let n = 2_500usize;
        let mut xs_dense: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let mut ys_dense: Vec<f64> = xs_dense
            .iter()
            .map(|&x| (x * 6.28).sin() * 0.5 + 0.5)
            .collect();
        xs_dense[1000] = f64::NAN;
        ys_dense[1000] = f64::NAN;
        let mut svg_dense = String::new();
        render_line(
            &mut svg_dense,
            &xs_dense,
            &ys_dense,
            Color::BLACK,
            1.2,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            1.0,
            StepMode::None,
            &mapper,
        );
        assert!(svg_dense.contains("M 10.0000 "));
        // Two M subpaths due to NaN gap at index 1000
        assert_eq!(svg_dense.matches("M ").count(), 2);
        // Verify 4 decimal places on L coordinates
        let l_idx = svg_dense.find(" L ").expect("L segment present");
        let token = svg_dense[l_idx + 3..]
            .split_whitespace()
            .next()
            .expect("x token");
        let frac = token.split('.').nth(1).expect("decimal part");
        assert_eq!(frac.len(), 4, "expected 4 decimal digits, got {token:?}");
    }
}
