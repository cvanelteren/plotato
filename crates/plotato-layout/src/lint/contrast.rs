use super::*;

#[inline]
pub(super) fn color_rgb8(c: Color) -> [u8; 3] {
    let [r, g, b, _] = c.to_rgba8();
    [r, g, b]
}

#[inline]
pub(super) fn composite_over(fg: Color, bg: [u8; 3]) -> [u8; 3] {
    let a = fg.a.clamp(0.0, 1.0) as f64;
    let inv = 1.0 - a;
    let fr = fg.r.clamp(0.0, 1.0) as f64 * 255.0;
    let fg_g = fg.g.clamp(0.0, 1.0) as f64 * 255.0;
    let fb = fg.b.clamp(0.0, 1.0) as f64 * 255.0;
    [
        (a * fr + inv * bg[0] as f64).round().clamp(0.0, 255.0) as u8,
        (a * fg_g + inv * bg[1] as f64).round().clamp(0.0, 255.0) as u8,
        (a * fb + inv * bg[2] as f64).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
pub(super) fn rgb_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

#[inline]
pub(super) fn rect_intersection_area(a: Rect, b: Rect) -> f64 {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    w * h
}

#[inline]
pub(super) fn rotate_local_rect(
    px: f64,
    py: f64,
    lx0: f64,
    lx1: f64,
    ly0: f64,
    ly1: f64,
    rot_deg: f64,
) -> Rect {
    if rot_deg.abs() <= 1e-6 {
        return Rect::new(
            px + lx0,
            py + ly0,
            (lx1 - lx0).max(0.0),
            (ly1 - ly0).max(0.0),
        );
    }
    let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
    let corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (cx, cy) in corners {
        let rx = px + cx * cos_r - cy * sin_r;
        let ry = py + cx * sin_r + cy * cos_r;
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
    }
    Rect::new(
        min_x,
        min_y,
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
    )
}

pub(super) fn positioned_text_bbox(
    pt: &PositionedText,
    font_stack: &str,
    mode: plotato_core::TextMode,
) -> Rect {
    let bold = matches!(pt.weight, FontWeight::Bold);
    let (tw, th) = measure_text_for_mode(&pt.text, pt.font_size, bold, font_stack, mode);
    let (lx0, lx1) = match pt.align {
        TextAlign::Left => (0.0, tw),
        TextAlign::Center => (-0.5 * tw, 0.5 * tw),
        TextAlign::Right => (-tw, 0.0),
    };
    let ly0 = -0.5 * th;
    let ly1 = 0.5 * th;
    rotate_local_rect(pt.x, pt.y, lx0, lx1, ly0, ly1, pt.rotation_deg)
}

pub(super) fn annotation_bbox(
    ann: &AnnotationSpec,
    px: f64,
    py: f64,
    theme: &plotato_style::Theme,
    font_stack: &str,
    mode: plotato_core::TextMode,
) -> Rect {
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let bold = matches!(ann.font_weight, FontWeight::Bold);
    let (tw, th) = measure_text_for_mode(&ann.text, fs, bold, font_stack, mode);
    let pad = if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        ann.bbox_pad.max(0.0)
    } else {
        0.0
    };
    let (lx0, lx1) = match ann.align {
        TextAlign::Left => (-pad, tw + pad),
        TextAlign::Center => (-0.5 * tw - pad, 0.5 * tw + pad),
        TextAlign::Right => (-tw - pad, pad),
    };
    let (ly0, ly1) = match ann.valign {
        TextVAlign::Top => (-pad, th + pad),
        TextVAlign::Center => (-0.5 * th - pad, 0.5 * th + pad),
        TextVAlign::Bottom | TextVAlign::Baseline => (-th - pad, pad),
    };
    rotate_local_rect(px, py, lx0, lx1, ly0, ly1, ann.rotation_deg)
}

pub(super) fn map_axes_annotation_point(
    ann: &AnnotationSpec,
    ax_spec: &AxesSpec,
    ax_l: &AxesLayout,
) -> Option<(f64, f64)> {
    if !ann.x.is_finite() || !ann.y.is_finite() {
        return None;
    }
    if ann.in_axes_fraction {
        return Some((
            ax_l.plot_box.x + ann.x * ax_l.plot_box.width,
            ax_l.plot_box.y + (1.0 - ann.y) * ax_l.plot_box.height,
        ));
    }
    if matches!(
        ax_spec.projection,
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
    ) {
        let mut fx = scale_normalize(
            ann.x,
            ax_l.x_bounds.0,
            ax_l.x_bounds.1,
            &ax_spec.config.xscale,
        );
        let mut fy = scale_normalize(
            ann.y,
            ax_l.y_bounds.0,
            ax_l.y_bounds.1,
            &ax_spec.config.yscale,
        );
        if !fx.is_finite() || !fy.is_finite() {
            return None;
        }
        if ax_spec.config.invert_x {
            fx = 1.0 - fx;
        }
        if ax_spec.config.invert_y {
            fy = 1.0 - fy;
        }
        return Some((
            ax_l.plot_box.x + fx * ax_l.plot_box.width,
            ax_l.plot_box.bottom() - fy * ax_l.plot_box.height,
        ));
    }
    None
}

pub(super) fn rect_canvas_escape(rect: Rect, fig_w: f64, fig_h: f64) -> f64 {
    let left = (-rect.x).max(0.0);
    let top = (-rect.y).max(0.0);
    let right = (rect.right() - fig_w).max(0.0);
    let bottom = (rect.bottom() - fig_h).max(0.0);
    left.max(top).max(right).max(bottom)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QaBoxKind {
    Suptitle,
    SpanLabel,
    FigureAnnotation,
    Title,
    ExtraTitle,
    AbcLabel,
    AxisLabel,
    Annotation,
    Legend,
}

#[derive(Debug, Clone)]
pub(super) struct QaPositionedBox {
    pub(super) label: String,
    pub(super) rect: Rect,
    pub(super) axes_index: Option<usize>,
    pub(super) axes_id: Option<usize>,
    pub(super) kind: QaBoxKind,
}

#[derive(Debug, Clone)]
pub(super) struct SeriesColorItem {
    pub(super) name: String,
    pub(super) rgb: [u8; 3],
    pub(super) linestyle: Option<LineStyle>,
    pub(super) marker: Option<MarkerShape>,
    pub(super) hatch: Option<HatchPattern>,
    pub(super) is_pie_slice: bool,
    pub(super) is_translucent_band: bool,
}

pub(super) fn check_font(
    findings: &mut Vec<CheckFinding>,
    min_font_pt: f64,
    fs: f64,
    element: String,
    axes_index: Option<usize>,
) {
    if fs.is_finite() && fs < min_font_pt - 1e-6 {
        let rounded_fs = (fs * 100.0).round() / 100.0;
        findings.push(CheckFinding {
            code: "font_too_small".to_string(),
            severity: CheckSeverity::Warning,
            category: "typography".to_string(),
            message: format!(
                "{element} font size ({fs:.1} pt) is below the minimum {min_font_pt:.1} pt."
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "font_size_pt": rounded_fs,
                "min_font_pt": min_font_pt,
            })),
            suggestion: Some(format!(
                "Increase {element} font size to at least {min_font_pt:.1} pt."
            )),
            details: json!({
                "element": element,
                "font_size_pt": rounded_fs,
                "min_font_pt": min_font_pt,
            }),
        });
    }
}

pub(super) fn check_contrast(
    findings: &mut Vec<CheckFinding>,
    min_contrast: f64,
    fg_color: Color,
    bg_rgb: [u8; 3],
    element: String,
    axes_index: Option<usize>,
) {
    if fg_color.a < 0.01 {
        return;
    }
    let fg_rgb = composite_over(fg_color, bg_rgb);
    let ratio = wcag_contrast_ratio(fg_rgb, bg_rgb);
    if ratio < min_contrast {
        let severity = if ratio < 2.0 {
            CheckSeverity::Error
        } else {
            CheckSeverity::Warning
        };
        let rounded_ratio = (ratio * 100.0).round() / 100.0;
        findings.push(CheckFinding {
            code: "low_text_contrast".to_string(),
            severity,
            category: "accessibility".to_string(),
            message: format!(
                "{element} has low WCAG 2.1 contrast ratio ({ratio:.2}:1 < {:.1}:1) for {} on {}.",
                min_contrast,
                rgb_hex(fg_rgb),
                rgb_hex(bg_rgb)
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "contrast_ratio": rounded_ratio,
                "min_contrast": min_contrast,
            })),
            suggestion: Some(
                "Darken text color on light backgrounds (or lighten text on dark backgrounds) to meet WCAG contrast guidelines."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "contrast_ratio": rounded_ratio,
                "min_contrast": min_contrast,
                "fg_hex": rgb_hex(fg_rgb),
                "bg_hex": rgb_hex(bg_rgb),
            }),
        });
    }
}

pub(super) fn check_series_contrast(
    findings: &mut Vec<CheckFinding>,
    min_series_contrast: f64,
    item: &SeriesColorItem,
    bg_rgb: [u8; 3],
    prefix: &str,
    axes_index: Option<usize>,
) {
    if item.is_translucent_band {
        return;
    }
    let ratio = wcag_contrast_ratio(item.rgb, bg_rgb);
    if ratio < min_series_contrast {
        let severity = if ratio < 1.25 {
            CheckSeverity::Error
        } else {
            CheckSeverity::Warning
        };
        let rounded_ratio = (ratio * 100.0).round() / 100.0;
        let element = format!("{prefix}.series[{}]", item.name);
        findings.push(CheckFinding {
            code: "low_series_contrast".to_string(),
            severity,
            category: "accessibility".to_string(),
            message: format!(
                "{element} ({}) has low WCAG 2.1 contrast ({ratio:.2}:1 < {:.2}:1) against axes background {}.",
                rgb_hex(item.rgb),
                min_series_contrast,
                rgb_hex(bg_rgb)
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "contrast_ratio": rounded_ratio,
                "min_series_contrast": min_series_contrast,
            })),
            suggestion: Some(
                "Choose a darker or more saturated series color on light backgrounds (or lighter on dark backgrounds), or add a distinct edge/outline."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "series": item.name,
                "contrast_ratio": rounded_ratio,
                "min_series_contrast": min_series_contrast,
                "fg_hex": rgb_hex(item.rgb),
                "bg_hex": rgb_hex(bg_rgb),
            }),
        });
    }
}

pub(super) fn check_clip(
    findings: &mut Vec<CheckFinding>,
    fig_w: f64,
    fig_h: f64,
    rect: Rect,
    element: String,
    axes_index: Option<usize>,
    is_plot_box: bool,
) {
    if fig_w <= 0.0 || fig_h <= 0.0 {
        return;
    }
    let escape = rect_canvas_escape(rect, fig_w, fig_h);
    if escape > 2.5 {
        let severity = if is_plot_box || escape > 8.0 {
            CheckSeverity::Error
        } else {
            CheckSeverity::Warning
        };
        let rounded_escape = (escape * 10.0).round() / 10.0;
        findings.push(CheckFinding {
            code: "canvas_clipping".to_string(),
            severity,
            category: "layout".to_string(),
            message: format!(
                "{element} extends {escape:.1} pt outside the figure canvas ({fig_w:.1}x{fig_h:.1} pt)."
            ),
            axes_index,
            element: Some(element.clone()),
            metric: Some(json!({
                "escape_pt": rounded_escape,
                "canvas_width_pt": (fig_w * 10.0).round() / 10.0,
                "canvas_height_pt": (fig_h * 10.0).round() / 10.0,
            })),
            suggestion: Some(
                "Increase figure size, shorten text, or adjust outer padding so all elements fit inside the canvas."
                    .to_string(),
            ),
            details: json!({
                "element": element,
                "escape_pt": rounded_escape,
                "rect": { "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height },
                "canvas": { "width_pt": fig_w, "height_pt": fig_h },
            }),
        });
    }
}

pub(super) fn check_box_overlap(
    findings: &mut Vec<CheckFinding>,
    a: &QaPositionedBox,
    b: &QaPositionedBox,
) {
    let area = rect_intersection_area(a.rect, b.rect);
    if area <= 4.0 {
        return;
    }
    let min_area = (a.rect.width * a.rect.height).min(b.rect.width * b.rect.height);
    if min_area <= 1e-6 {
        return;
    }
    let ratio = area / min_area;
    if ratio <= 0.12 {
        return;
    }
    let severity = if ratio >= 0.5 {
        CheckSeverity::Error
    } else {
        CheckSeverity::Warning
    };
    let rounded_area = (area * 10.0).round() / 10.0;
    let rounded_ratio = (ratio * 1000.0).round() / 1000.0;
    let element = format!("{} / {}", a.label, b.label);
    findings.push(CheckFinding {
        code: "text_overlap".to_string(),
        severity,
        category: "layout".to_string(),
        message: format!(
            "{} and {} bounding boxes overlap by {area:.1} pt^2 ({:.0}% of smaller box).",
            a.label,
            b.label,
            ratio * 100.0
        ),
        axes_index: a.axes_index.or(b.axes_index),
        element: Some(element),
        metric: Some(json!({
            "overlap_area_pt2": rounded_area,
            "overlap_ratio": rounded_ratio,
        })),
        suggestion: Some(
            "Reposition overlapping annotations/legends, use `adjust_text`, shorten titles, or increase subplot padding."
                .to_string(),
        ),
        details: json!({
            "elements": [a.label, b.label],
            "overlap_area_pt2": rounded_area,
            "overlap_ratio": rounded_ratio,
            "rect_a": { "x": a.rect.x, "y": a.rect.y, "width": a.rect.width, "height": a.rect.height },
            "rect_b": { "x": b.rect.x, "y": b.rect.y, "width": b.rect.width, "height": b.rect.height },
        }),
    });
}
