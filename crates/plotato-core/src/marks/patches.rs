//! Shared 2D Cartesian patch lowering helpers and entry points.
//!
//! Covers all 8 Cartesian patch types (`HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`,
//! `Circle`, `Polygon`, and `Arrow`).

use std::f64::consts::TAU;

use super::arrow::{ArrowMark, lower_arrow};
use super::{Ink, MarkSink, Scalar, ShapeStyle, StrokeJoin};
use crate::PatchSpec;
use plotato_style::{HatchPattern, Theme};

/// Resolve a series/patch hatch pattern against the enclosing axes default hatch.
#[inline]
pub const fn effective_hatch(primary: HatchPattern, fallback: HatchPattern) -> HatchPattern {
    if matches!(primary, HatchPattern::None) {
        fallback
    } else {
        primary
    }
}

/// Normalize two opposite corner points into `[x, y, width, height]`.
#[inline]
pub fn rect_from_corners<S: Scalar>(a: (S, S), b: (S, S)) -> [S; 4] {
    [
        a.0.min_of(b.0),
        a.1.min_of(b.1),
        (b.0 - a.0).abs_of(),
        (b.1 - a.1).abs_of(),
    ]
}

/// Lower any Cartesian patch (`HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`, `Circle`, `Polygon`,
/// or `Arrow`) into `k`.
///
/// Always returns `true` for all current `PatchSpec` variants.
pub fn try_lower_patch<K: MarkSink>(
    patch: &PatchSpec,
    axes_hatch: HatchPattern,
    theme: &Theme,
    k: &mut K,
) -> bool {
    if lower_patch(patch, axes_hatch, theme, k) {
        return true;
    }
    if let PatchSpec::Arrow {
        x,
        y,
        xytext,
        text,
        color,
        linewidth,
        head_length,
        head_width,
        font_size,
        clip_text,
        clip_ha,
        clip_va,
        clip_pad_pt,
        clip_rotation_deg,
        clip_bold,
        clip_italic,
        clip_linespacing,
        ..
    } = patch
    {
        lower_arrow(
            &ArrowMark {
                x: *x,
                y: *y,
                xytext: *xytext,
                text: text.as_deref(),
                color: *color,
                linewidth: *linewidth,
                head_length: *head_length,
                head_width: *head_width,
                font_size: *font_size,
                clip_text: clip_text.as_deref(),
                clip_ha: *clip_ha,
                clip_va: *clip_va,
                clip_pad_pt: *clip_pad_pt,
                clip_rotation_deg: *clip_rotation_deg,
                clip_bold: *clip_bold,
                clip_italic: *clip_italic,
                clip_linespacing: *clip_linespacing,
            },
            theme,
            k,
        );
        return true;
    }
    false
}

/// Lower a Tier-1 Cartesian patch (`HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`, `Circle`, or
/// `Polygon`) into `k`.
///
/// Returns `true` when the patch variant was handled (even if non-finite coordinates skipped
/// emission) and `false` for `Arrow` (use [`try_lower_patch`] to handle all variants including `Arrow`).
pub fn lower_patch<K: MarkSink>(
    patch: &PatchSpec,
    axes_hatch: HatchPattern,
    theme: &Theme,
    k: &mut K,
) -> bool {
    match patch {
        PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            dash_pattern,
            dash_offset,
            ..
        } => {
            if let Some(py) = k.map_y(*y) {
                let x0 = k.axis_x(*xmin_frac);
                let x1 = k.axis_x(*xmax_frac);
                if x0.is_finite_scalar() && x1.is_finite_scalar() {
                    k.ref_line_custom(
                        (x0, py),
                        (x1, py),
                        Ink {
                            color: *color,
                            alpha: *alpha,
                            width_pt: *linewidth,
                        },
                        *linestyle,
                        dash_pattern.as_deref(),
                        *dash_offset,
                    );
                }
            }
            true
        }
        PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            dash_pattern,
            dash_offset,
            ..
        } => {
            if let Some(px) = k.map_x(*x) {
                let y0 = k.axis_y(*ymin_frac);
                let y1 = k.axis_y(*ymax_frac);
                if y0.is_finite_scalar() && y1.is_finite_scalar() {
                    k.ref_line_custom(
                        (px, y0),
                        (px, y1),
                        Ink {
                            color: *color,
                            alpha: *alpha,
                            width_pt: *linewidth,
                        },
                        *linestyle,
                        dash_pattern.as_deref(),
                        *dash_offset,
                    );
                }
            }
            true
        }
        PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color,
            alpha,
            edgecolor,
            linewidth,
            hatch,
            ..
        } => {
            if let (Some(y0), Some(y1)) = (k.map_y(*ymin), k.map_y(*ymax)) {
                let x0 = k.axis_x(*xmin_frac);
                let x1 = k.axis_x(*xmax_frac);
                if x0.is_finite_scalar() && x1.is_finite_scalar() {
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    let edge = if lw > 0.0 {
                        edgecolor.map(|c| (c, lw))
                    } else {
                        None
                    };
                    k.hatched_rect(
                        rect_from_corners((x0, y0), (x1, y1)),
                        ShapeStyle::new(*color, edge, *alpha, effective_hatch(*hatch, axes_hatch)),
                    );
                }
            }
            true
        }
        PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color,
            alpha,
            edgecolor,
            linewidth,
            hatch,
            ..
        } => {
            if let (Some(x0), Some(x1)) = (k.map_x(*xmin), k.map_x(*xmax)) {
                let y0 = k.axis_y(*ymin_frac);
                let y1 = k.axis_y(*ymax_frac);
                if y0.is_finite_scalar() && y1.is_finite_scalar() {
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    let edge = if lw > 0.0 {
                        edgecolor.map(|c| (c, lw))
                    } else {
                        None
                    };
                    k.hatched_rect(
                        rect_from_corners((x0, y0), (x1, y1)),
                        ShapeStyle::new(*color, edge, *alpha, effective_hatch(*hatch, axes_hatch)),
                    );
                }
            }
            true
        }
        PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            if let (Some(p0), Some(p1)) = (k.map(*x, *y), k.map(*x + *width, *y + *height)) {
                k.hatched_rect(
                    rect_from_corners(p0, p1),
                    ShapeStyle::new(
                        *facecolor,
                        edgecolor.map(|c| (c, *edgewidth)),
                        *alpha,
                        effective_hatch(*hatch, axes_hatch),
                    ),
                );
            }
            true
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            let style = ShapeStyle::new(
                *facecolor,
                edgecolor.map(|c| (c, *edgewidth)),
                *alpha,
                effective_hatch(*hatch, axes_hatch),
            );
            if K::PROFILE.circle_map_perimeter {
                if cx.is_finite() && cy.is_finite() && radius.is_finite() && *radius > 0.0 {
                    const SEGS: usize = 48;
                    let mut pts = Vec::with_capacity(SEGS);
                    let mut ok = true;
                    for s in 0..SEGS {
                        let ang = (s as f64 / SEGS as f64) * TAU;
                        let (sin_a, cos_a) = ang.sin_cos();
                        if let Some(p) = k.map(cx + radius * cos_a, cy + radius * sin_a) {
                            pts.push(p);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        k.polygon(&pts, style, StrokeJoin::Default);
                    }
                }
            } else if let (Some(pc), Some((rx_pt, _)), Some((_, ry_pt))) = (
                k.map(*cx, *cy),
                k.map(*cx + *radius, *cy),
                k.map(*cx, *cy + *radius),
            ) {
                let rx = (rx_pt - pc.0).abs_of();
                let ry = (ry_pt - pc.1).abs_of();
                k.ellipse(pc, rx, ry, style);
            }
            true
        }
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            let mapped: Vec<(K::S, K::S)> = points
                .iter()
                .filter_map(|&[px, py]| k.map(px, py))
                .collect();
            if mapped.len() >= 3 {
                k.polygon(
                    &mapped,
                    ShapeStyle::new(
                        *facecolor,
                        edgecolor.map(|c| (c, *edgewidth)),
                        *alpha,
                        effective_hatch(*hatch, axes_hatch),
                    ),
                    StrokeJoin::Round,
                );
            }
            true
        }
        PatchSpec::Arrow { .. } => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marks::Role;
    use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, TextAlign};

    type Pt = (f64, f64);
    type PolyRecord = (Vec<Pt>, ShapeStyle, StrokeJoin);
    type RefLineRecord = (Pt, Pt, Ink, LineStyle);

    #[derive(Default)]
    struct MockSink {
        rects: Vec<([f64; 4], ShapeStyle)>,
        ellipses: Vec<(Pt, f64, f64, ShapeStyle)>,
        polygons: Vec<PolyRecord>,
        ref_lines: Vec<RefLineRecord>,
        segments: Vec<(Pt, Pt, Ink)>,
        labels: Vec<(String, f64, f64)>,
    }

    impl MarkSink for MockSink {
        type S = f64;

        fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
            (x.is_finite() && y.is_finite()).then_some((10.0 + x * 10.0, 200.0 - y * 10.0))
        }

        fn map_x(&self, x: f64) -> Option<f64> {
            x.is_finite().then_some(10.0 + x * 10.0)
        }

        fn map_y(&self, y: f64) -> Option<f64> {
            y.is_finite().then_some(200.0 - y * 10.0)
        }

        fn axis_x(&self, frac: f64) -> f64 {
            10.0 + frac * 100.0
        }

        fn axis_y(&self, frac: f64) -> f64 {
            200.0 - frac * 100.0
        }

        fn len(&self, pt: f64) -> f64 {
            pt
        }

        fn data_line(&mut self, _: &[f64], _: &[f64], _: Ink) {}
        fn segment(&mut self, _: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
            self.segments.push((a, b, ink));
        }
        fn marker(
            &mut self,
            _: MarkerShape,
            _: (f64, f64),
            _: f64,
            _: Color,
            _: Option<(Color, f64)>,
            _: f32,
        ) {
        }
        fn hatched_rect(&mut self, r: [f64; 4], style: ShapeStyle) {
            self.rects.push((r, style));
        }
        fn band(&mut self, _: &[(f64, f64)], _: &[(f64, f64)], _: ShapeStyle) {}
        fn polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle, join: StrokeJoin) {
            self.polygons.push((pts.to_vec(), style, join));
        }
        fn ellipse(&mut self, center: (f64, f64), rx: f64, ry: f64, style: ShapeStyle) {
            self.ellipses.push((center, rx, ry, style));
        }
        fn ref_line(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, style: LineStyle) {
            self.ref_lines.push((a, b, ink, style));
        }
        fn label(
            &mut self,
            text: &str,
            x_pt: f64,
            y_pt: f64,
            _: f64,
            _: FontWeight,
            _: Color,
            _: TextAlign,
        ) {
            self.labels.push((text.to_string(), x_pt, y_pt));
        }
    }

    #[test]
    fn lowers_all_eight_patches_via_try_lower_patch() {
        let theme = Theme::default();
        let mut sink = MockSink::default();

        let patches = [
            PatchSpec::HLine {
                y: 3.0,
                xmin_frac: 0.1,
                xmax_frac: 0.9,
                color: Color::BLACK,
                linewidth: 1.2,
                linestyle: LineStyle::Dashed,
                alpha: 0.8,
                label: None,
                zorder: None,
                dash_pattern: None,
                dash_offset: None,
            },
            PatchSpec::VLine {
                x: 4.0,
                ymin_frac: 0.2,
                ymax_frac: 0.8,
                color: Color::BLACK,
                linewidth: 1.5,
                linestyle: LineStyle::Dotted,
                alpha: 0.7,
                label: None,
                zorder: None,
                dash_pattern: None,
                dash_offset: None,
            },
            PatchSpec::HSpan {
                ymin: 2.0,
                ymax: 5.0,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: Color::WHITE,
                alpha: 0.5,
                edgecolor: Some(Color::BLACK),
                label: None,
                hatch: HatchPattern::None,
                linewidth: None,
                zorder: None,
            },
            PatchSpec::VSpan {
                xmin: 1.0,
                xmax: 3.0,
                ymin_frac: 0.1,
                ymax_frac: 0.9,
                color: Color::WHITE,
                alpha: 0.4,
                edgecolor: Some(Color::BLACK),
                label: None,
                hatch: HatchPattern::Dots,
                linewidth: Some(0.0),
                zorder: None,
            },
            PatchSpec::Rect {
                x: 1.0,
                y: 2.0,
                width: 3.0,
                height: 4.0,
                facecolor: Color::WHITE,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.9,
                alpha: 0.6,
                hatch: HatchPattern::Slash,
                zorder: None,
            },
            PatchSpec::Circle {
                cx: 5.0,
                cy: 6.0,
                radius: 2.0,
                facecolor: Color::WHITE,
                edgecolor: Some(Color::BLACK),
                edgewidth: 1.0,
                alpha: 0.9,
                hatch: HatchPattern::Cross,
                zorder: None,
            },
            PatchSpec::Polygon {
                points: vec![[0.0, 0.0], [2.0, 0.0], [1.0, 2.0], [f64::NAN, 1.0]],
                facecolor: Color::WHITE,
                edgecolor: Some(Color::BLACK),
                edgewidth: 1.1,
                alpha: 0.75,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            },
        ];

        for p in &patches {
            assert!(lower_patch(p, HatchPattern::BackSlash, &theme, &mut sink));
        }

        assert_eq!(sink.ref_lines.len(), 2);
        assert_eq!(sink.rects.len(), 3);
        assert_eq!(sink.ellipses.len(), 1);
        assert_eq!(sink.polygons.len(), 1);

        let arrow = PatchSpec::Arrow {
            x: 5.0,
            y: 5.0,
            xytext: [1.0, 1.0],
            text: Some("Peak".into()),
            color: Color::BLACK,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            font_size: None,
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: None,
        };
        assert!(!lower_patch(&arrow, HatchPattern::None, &theme, &mut sink));
        assert!(try_lower_patch(
            &arrow,
            HatchPattern::None,
            &theme,
            &mut sink
        ));
        assert_eq!(sink.segments.len(), 1);
        assert_eq!(sink.polygons.len(), 2);
        assert_eq!(sink.labels.len(), 1);
        assert_eq!(sink.labels[0].0, "Peak");
    }
}
