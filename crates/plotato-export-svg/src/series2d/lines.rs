use crate::markers::{MarkerStyle, push_marker};
use crate::util::{DataMapper2D, push_custom_dash_attr, push_opacity_attr, push_svg_cmd_xy};
use plotato_core::StepMode;
use plotato_core::marks::LineMark;
use plotato_style::fmt_fast::{push_fixed2, push_fixed4_dense as push_fixed4, push_svg_rgb};
use plotato_style::{Color, LineCap, LineStyle, MarkerShape};

const DENSE_LINE_POINT_THRESHOLD: usize = 2_000;

#[inline]
fn push_cmd_xy4(out: &mut String, prefix: &str, x: f64, y: f64) {
    out.push_str(prefix);
    push_fixed4(out, x);
    out.push(' ');
    push_fixed4(out, y);
}

#[derive(Clone, Copy)]
pub(super) struct SvgLineStyle<'a> {
    pub color: Color,
    pub linewidth: f64,
    pub linestyle: LineStyle,
    pub dash_pattern: Option<&'a [f64]>,
    pub dash_offset: Option<f64>,
    pub capstyle: Option<LineCap>,
    pub marker: MarkerShape,
    pub markersize: f64,
    pub markerfacecolor: Option<Color>,
    pub markeredgecolor: Option<Color>,
    pub markeredgewidth: Option<f64>,
    pub alpha: f32,
    pub step: StepMode,
}

impl<'a> SvgLineStyle<'a> {
    pub(super) fn solid(color: Color, linewidth: f64, alpha: f32) -> Self {
        Self {
            color,
            linewidth,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha,
            step: StepMode::None,
        }
    }
}

pub(super) fn render_line(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    style: SvgLineStyle<'_>,
    mapper: &DataMapper2D<'_>,
) {
    let SvgLineStyle {
        color,
        linewidth,
        linestyle,
        dash_pattern,
        dash_offset,
        capstyle,
        marker,
        markersize,
        markerfacecolor,
        markeredgecolor,
        markeredgewidth,
        alpha,
        step,
    } = style;
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && eff_alpha > 0.0 {
        let use_dense_fixed4 = n >= DENSE_LINE_POINT_THRESHOLD;
        let per_pt = match step {
            StepMode::None => {
                if use_dense_fixed4 {
                    22
                } else {
                    16
                }
            }
            StepMode::Pre | StepMode::Post => {
                if use_dense_fixed4 {
                    44
                } else {
                    32
                }
            }
            StepMode::Mid => {
                if use_dense_fixed4 {
                    66
                } else {
                    48
                }
            }
        };
        let mut path_d = String::with_capacity(n.saturating_mul(per_pt));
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
                            push_svg_cmd_xy(&mut path_d, "M ", sx, sy);
                        }
                        match step {
                            StepMode::None => {
                                push_svg_cmd_xy(&mut path_d, " L ", px, py);
                            }
                            StepMode::Pre => {
                                push_svg_cmd_xy(&mut path_d, " L ", ax, py);
                                push_svg_cmd_xy(&mut path_d, " L ", px, py);
                            }
                            StepMode::Post => {
                                push_svg_cmd_xy(&mut path_d, " L ", px, ay);
                                push_svg_cmd_xy(&mut path_d, " L ", px, py);
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                push_svg_cmd_xy(&mut path_d, " L ", mx, ay);
                                push_svg_cmd_xy(&mut path_d, " L ", mx, py);
                                push_svg_cmd_xy(&mut path_d, " L ", px, py);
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
            out.push_str("<path d=\"");
            out.push_str(&path_d);
            out.push_str("\" fill=\"none\" stroke=\"");
            push_svg_rgb(out, color);
            out.push_str("\" stroke-width=\"");
            push_fixed2(out, linewidth);
            out.push_str("\" stroke-linecap=\"");
            out.push_str(linecap);
            out.push_str("\" stroke-linejoin=\"round\"");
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
                push_marker(
                    out,
                    marker,
                    (px, py),
                    MarkerStyle {
                        size_pt: markersize,
                        fill: mfc,
                        edgecolor: mec,
                        edgewidth: mew,
                        alpha,
                    },
                );
            }
        }
    }
}

pub(super) fn render_line_stroke_svg(
    out: &mut String,
    m: &LineMark<'_>,
    mapper: &DataMapper2D<'_>,
) {
    render_line(
        out,
        m.x,
        m.y,
        SvgLineStyle {
            color: m.color,
            linewidth: m.linewidth,
            linestyle: m.linestyle,
            dash_pattern: m.dash_pattern,
            dash_offset: m.dash_offset,
            capstyle: m.capstyle,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: m.alpha,
            step: m.step,
        },
        mapper,
    );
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
            SvgLineStyle::solid(Color::BLACK, 1.2, 1.0),
            &mapper,
        );
        assert!(svg_small.contains("M 10.00 120.00"));
        assert!(!svg_small.contains("M 10.0000 120.0000"));

        // Dense (>= 2,000 points) uses 4-decimal formatting and handles NaN gap cleanly
        let n = 2_500usize;
        let mut xs_dense: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let mut ys_dense: Vec<f64> = xs_dense
            .iter()
            .map(|&x| (x * std::f64::consts::TAU).sin() * 0.5 + 0.5)
            .collect();
        xs_dense[1000] = f64::NAN;
        ys_dense[1000] = f64::NAN;
        let mut svg_dense = String::new();
        render_line(
            &mut svg_dense,
            &xs_dense,
            &ys_dense,
            SvgLineStyle::solid(Color::BLACK, 1.2, 1.0),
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
