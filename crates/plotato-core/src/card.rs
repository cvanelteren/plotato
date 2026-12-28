//! Rounded-rectangle geometry, curved Bezier arrows, and structured card callouts.
//!
//! All primitives emit native [`PatchSpec`], [`SeriesSpec`], and [`AnnotationSpec`]
//! elements into [`AxesSpec`], so every Plotato backend (`wgpu`, SVG, PDF, Typst, HTML)
//! renders them identically.

use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign};
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI};

/// Specification for a rounded callout card with optional shadow, accent pill bar,
/// hairline divider, title, subtitle, wrapped body text, and footer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardSpec {
    /// Bottom-left x coordinate in data space.
    pub x: f64,
    /// Bottom-left y coordinate in data space.
    pub y: f64,
    /// Card width in data units.
    pub width: f64,
    /// Card height in data units.
    pub height: f64,
    /// Optional primary heading displayed near the top of the card.
    pub title: Option<String>,
    /// Optional body copy (supports explicit `\n` breaks and automatic word wrapping).
    pub body: Option<String>,
    /// Optional muted subtitle rendered below the title.
    pub subtitle: Option<String>,
    /// Optional muted footer caption anchored near the bottom edge.
    pub footer: Option<String>,
    /// Corner radius in data units (`<= 0.0` derives a proportional default; clamped to `0.45 * min(w, h)`).
    pub radius: f64,
    /// Optional card surface fill color.
    pub facecolor: Option<Color>,
    /// Optional card border stroke color.
    pub edgecolor: Option<Color>,
    /// Optional accent pill bar color.
    pub accent: Option<Color>,
    /// When `true` (default), draw the accent pill vertically on the left; otherwise horizontally along the top.
    pub accent_left: bool,
    /// Whether to draw a hairline divider separating the header from the body.
    pub divider: bool,
    /// Whether to draw a soft drop shadow behind the card surface.
    pub shadow: bool,
    /// Surface opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Title font size in pt.
    pub title_size: f32,
    /// Body font size in pt.
    pub body_size: f32,
}

impl Default for CardSpec {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 0.5,
            title: None,
            body: None,
            subtitle: None,
            footer: None,
            radius: 0.0,
            facecolor: None,
            edgecolor: None,
            accent: None,
            accent_left: true,
            divider: true,
            shadow: true,
            alpha: 0.96,
            title_size: 10.5,
            body_size: 8.5,
        }
    }
}

impl CardSpec {
    /// Construct a [`CardSpec`] at `(x, y)` with dimensions `(width, height)` and clean defaults.
    pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
            radius: 0.08 * width.abs().min(height.abs()),
            ..Self::default()
        }
    }
}

/// Generate smooth counterclockwise polygon vertices for a rounded rectangle.
///
/// The corner radius is clamped safely to `[0.0, 0.45 * min(|width|, |height|)]`.
/// Returns an empty `Vec` if `width` or `height` is zero or non-finite.
pub fn rounded_rect_points(
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    radius: f64,
    n_arc: usize,
) -> Vec<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() || !width.is_finite() || !height.is_finite() {
        return Vec::new();
    }
    let (x0, w) = if width >= 0.0 {
        (x, width)
    } else {
        (x + width, -width)
    };
    let (y0, h) = if height >= 0.0 {
        (y, height)
    } else {
        (y + height, -height)
    };
    if w <= 0.0 || h <= 0.0 {
        return Vec::new();
    }

    let r = if radius.is_finite() {
        radius.clamp(0.0, 0.45 * w.min(h))
    } else {
        0.0
    };

    if r <= 1e-12 || n_arc == 0 {
        return vec![(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)];
    }

    let segs = n_arc.max(2);
    let mut pts = Vec::with_capacity(4 * (segs + 1));

    // Four circular-arc corners traced counterclockwise in standard (+x right, +y up) data space.
    let corners = [
        (x0 + w - r, y0 + r, -FRAC_PI_2, 0.0),    // bottom-right
        (x0 + w - r, y0 + h - r, 0.0, FRAC_PI_2), // top-right
        (x0 + r, y0 + h - r, FRAC_PI_2, PI),      // top-left
        (x0 + r, y0 + r, PI, 3.0 * FRAC_PI_2),    // bottom-left
    ];

    for (cx, cy, a0, a1) in corners {
        for i in 0..=segs {
            let frac = i as f64 / segs as f64;
            let theta = a0 + frac * (a1 - a0);
            pts.push((cx + r * theta.cos(), cy + r * theta.sin()));
        }
    }

    pts
}

/// Emit a rounded rectangle polygon patch natively into `axes`.
#[allow(clippy::too_many_arguments)]
pub fn add_rounded_rect(
    axes: &mut AxesSpec,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    radius: f64,
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    n_arc: usize,
) {
    let pts = rounded_rect_points(x, y, width, height, radius, n_arc);
    if pts.len() < 3 {
        return;
    }
    axes.patches.push(PatchSpec::Polygon {
        points: pts.into_iter().map(|(px, py)| [px, py]).collect(),
        facecolor,
        edgecolor,
        edgewidth,
        alpha: alpha.clamp(0.0, 1.0),
        hatch: HatchPattern::None,
        zorder: None,
        exclude_from_bounds: false,
    });
}

/// Emit a quadratic-Bezier curved arrow shaft plus tangent-aligned arrowhead polygon into `axes`.
///
/// `rad` controls the perpendicular bow of the control point relative to the chord length
/// (e.g. `0.2` curves gently to one side, `-0.2` to the other, `0.0` draws a straight arrow).
/// Passing `head_length <= 0.0` or `head_width <= 0.0` derives balanced proportions from the chord.
#[allow(clippy::too_many_arguments)]
pub fn add_curved_arrow(
    axes: &mut AxesSpec,
    start: (f64, f64),
    end: (f64, f64),
    rad: f64,
    color: Color,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    n_steps: usize,
) {
    if !start.0.is_finite() || !start.1.is_finite() || !end.0.is_finite() || !end.1.is_finite() {
        return;
    }
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    let dist = dx.hypot(dy);
    if dist <= 1e-12 {
        return;
    }

    let rad_clean = if rad.is_finite() { rad } else { 0.0 };
    let mx = 0.5 * (start.0 + end.0);
    let my = 0.5 * (start.1 + end.1);
    let ctrl = (mx - rad_clean * dy, my + rad_clean * dx);

    // Exact tangent at t = 1 is B'(1) = 2 * (P1 - C)
    let raw_tx = end.0 - ctrl.0;
    let raw_ty = end.1 - ctrl.1;
    let t_norm = raw_tx.hypot(raw_ty);
    let (tx, ty) = if t_norm > 1e-12 {
        (raw_tx / t_norm, raw_ty / t_norm)
    } else {
        (dx / dist, dy / dist)
    };
    let (nx, ny) = (-ty, tx);

    let hl = if head_length.is_finite() && head_length > 0.0 {
        head_length.min(0.45 * dist)
    } else {
        (0.08 * dist).min(0.45 * dist)
    };
    let hw = if head_width.is_finite() && head_width > 0.0 {
        head_width
    } else {
        0.60 * hl
    };

    let steps = n_steps.max(8);
    let eval_bezier = |t: f64| -> (f64, f64) {
        let omt = 1.0 - t;
        let x = omt * omt * start.0 + 2.0 * omt * t * ctrl.0 + t * t * end.0;
        let y = omt * omt * start.1 + 2.0 * omt * t * ctrl.1 + t * t * end.1;
        (x, y)
    };

    // Trim shaft slightly inside the arrowhead base so line endcaps never protrude past the tip
    let trim_dist = 0.72 * hl;
    let mut xs = Vec::with_capacity(steps + 2);
    let mut ys = Vec::with_capacity(steps + 2);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let (px, py) = eval_bezier(t);
        if i > 0 && (end.0 - px).hypot(end.1 - py) <= trim_dist {
            break;
        }
        xs.push(px);
        ys.push(py);
    }
    let base_x = end.0 - tx * trim_dist;
    let base_y = end.1 - ty * trim_dist;
    xs.push(base_x);
    ys.push(base_y);

    let clamped_alpha = alpha.clamp(0.0, 1.0);
    let lw = if linewidth.is_finite() && linewidth > 0.0 {
        linewidth
    } else {
        1.4
    };

    axes.series.push(SeriesSpec::Line {
        x: xs,
        y: ys,
        label: None,
        color,
        linewidth: lw,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: clamped_alpha,
        step: StepMode::None,
        zorder: 15,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });

    // Tangent-aligned arrowhead triangle polygon (rendered above series in all backends)
    let tip = [end.0, end.1];
    let left_barb = [
        end.0 - tx * hl + nx * (0.5 * hw),
        end.1 - ty * hl + ny * (0.5 * hw),
    ];
    let right_barb = [
        end.0 - tx * hl - nx * (0.5 * hw),
        end.1 - ty * hl - ny * (0.5 * hw),
    ];
    axes.patches.push(PatchSpec::Polygon {
        points: vec![tip, left_barb, right_barb],
        facecolor: color,
        edgecolor: Some(color),
        edgewidth: 0.4,
        alpha: clamped_alpha,
        hatch: HatchPattern::None,
        zorder: None,
        exclude_from_bounds: false,
    });
}

fn wrap_card_text(text: &str, max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(12);
    let mut lines = Vec::new();
    for para in text.split('\n') {
        let trimmed = para.trim();
        if trimmed.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in trimmed.split_whitespace() {
            if current.is_empty() {
                current.push_str(word);
            } else if current.chars().count() + 1 + word.chars().count() <= limit {
                current.push(' ');
                current.push_str(word);
            } else {
                lines.push(std::mem::take(&mut current));
                current.push_str(word);
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

fn push_card_annotation(
    axes: &mut AxesSpec,
    text: String,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
) {
    axes.annotations.push(AnnotationSpec {
        text,
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align: TextAlign::Left,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    });
}

/// Emit a structured rounded callout card (shadow, surface polygon, accent pill bar,
/// hairline divider, title, subtitle, wrapped multi-line body, and footer) natively into `axes`.
pub fn apply_card(axes: &mut AxesSpec, card: &CardSpec, dark: bool) {
    if !card.x.is_finite()
        || !card.y.is_finite()
        || !card.width.is_finite()
        || !card.height.is_finite()
    {
        return;
    }
    let (x0, w) = if card.width >= 0.0 {
        (card.x, card.width)
    } else {
        (card.x + card.width, -card.width)
    };
    let (y0, h) = if card.height >= 0.0 {
        (card.y, card.height)
    } else {
        (card.y + card.height, -card.height)
    };
    if w <= 0.0 || h <= 0.0 {
        return;
    }

    let fc = card.facecolor.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x21, 0x1b, 0x17)
        } else {
            Color::from_srgb_u8(0xfa, 0xf8, 0xf5)
        }
    });
    let ec = card.edgecolor.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x3d, 0x31, 0x29)
        } else {
            Color::from_srgb_u8(0xd6, 0xcf, 0xc7)
        }
    });
    let shadow_col = Color::BLACK;
    let shadow_alpha: f32 = if dark { 0.24 } else { 0.14 };
    let divider_col = if dark {
        Color::from_srgb_u8(0x4b, 0x3d, 0x33)
    } else {
        Color::from_srgb_u8(0xe3, 0xdb, 0xd2)
    };
    let title_col = if dark {
        Color::from_srgb_u8(0xf6, 0xef, 0xe7)
    } else {
        Color::from_srgb_u8(0x19, 0x14, 0x11)
    };
    let subtitle_col = if dark {
        Color::from_srgb_u8(0xa8, 0x98, 0x8b)
    } else {
        Color::from_srgb_u8(0x7c, 0x6e, 0x63)
    };
    let body_col = if dark {
        Color::from_srgb_u8(0xd6, 0xca, 0xbf)
    } else {
        Color::from_srgb_u8(0x44, 0x3a, 0x33)
    };
    let footer_col = subtitle_col;

    let radius = if card.radius.is_finite() && card.radius > 0.0 {
        card.radius
    } else {
        0.08 * w.min(h)
    };
    let alpha = card.alpha.clamp(0.0, 1.0);

    // 1. Soft drop shadow beneath the card surface
    if card.shadow {
        let dx = 0.014 * w;
        let dy = -0.022 * h;
        add_rounded_rect(
            axes,
            x0 + dx,
            y0 + dy,
            w,
            h,
            radius,
            shadow_col,
            None,
            0.0,
            shadow_alpha,
            10,
        );
    }

    // 2. Rounded card surface polygon
    add_rounded_rect(axes, x0, y0, w, h, radius, fc, Some(ec), 0.9, alpha, 12);

    // 3. Optional accent pill bar (drawn over the card surface)
    if let Some(accent_col) = card.accent {
        if card.accent_left {
            let bar_w = (0.026 * w).max(0.008 * w.min(h));
            let bar_x = x0 + 0.032 * w;
            let bar_y = y0 + 0.10 * h;
            let bar_h = 0.80 * h;
            add_rounded_rect(
                axes,
                bar_x,
                bar_y,
                bar_w,
                bar_h,
                0.45 * bar_w,
                accent_col,
                None,
                0.0,
                alpha,
                6,
            );
        } else {
            let bar_h = (0.045 * h).max(0.008 * w.min(h));
            let bar_x = x0 + 0.06 * w;
            let bar_w = 0.88 * w;
            let bar_y = y0 + h - 0.055 * h - bar_h;
            add_rounded_rect(
                axes,
                bar_x,
                bar_y,
                bar_w,
                bar_h,
                0.45 * bar_h,
                accent_col,
                None,
                0.0,
                alpha,
                6,
            );
        }
    }

    // 4. Typography layout
    let pad_left = if card.accent.is_some() && card.accent_left {
        0.095 * w
    } else {
        0.065 * w
    };
    let text_x = x0 + pad_left;
    let right_x = x0 + w - 0.065 * w;
    let mut cursor_y = if card.accent.is_some() && !card.accent_left {
        y0 + h - 0.17 * h
    } else {
        y0 + h - 0.14 * h
    };

    let title_size = if card.title_size.is_finite() && card.title_size > 0.0 {
        card.title_size as f64
    } else {
        10.5
    };
    let body_size = if card.body_size.is_finite() && card.body_size > 0.0 {
        card.body_size as f64
    } else {
        8.5
    };

    let has_title = card.title.as_deref().is_some_and(|s| !s.is_empty());
    let has_subtitle = card.subtitle.as_deref().is_some_and(|s| !s.is_empty());
    let has_body = card.body.as_deref().is_some_and(|s| !s.is_empty());
    let has_footer = card.footer.as_deref().is_some_and(|s| !s.is_empty());

    if let Some(ref title) = card.title
        && !title.is_empty()
    {
        push_card_annotation(axes, title.clone(), text_x, cursor_y, title_col, title_size);
        cursor_y -= 0.15 * h;
    }

    if let Some(ref subtitle) = card.subtitle
        && !subtitle.is_empty()
    {
        push_card_annotation(
            axes,
            subtitle.clone(),
            text_x,
            cursor_y,
            subtitle_col,
            (body_size * 0.92).max(6.0),
        );
        cursor_y -= 0.12 * h;
    }

    // 5. Hairline divider rendered as a thin polygon patch so it sits above the card surface
    if card.divider && (has_title || has_subtitle) && (has_body || has_footer) {
        let div_h = (0.008 * h).max(1e-6);
        let div_y = cursor_y + 0.035 * h;
        let div_w = (right_x - text_x).max(0.0);
        if div_w > 0.0 {
            axes.patches.push(PatchSpec::Polygon {
                points: vec![
                    [text_x, div_y],
                    [text_x + div_w, div_y],
                    [text_x + div_w, div_y + div_h],
                    [text_x, div_y + div_h],
                ],
                facecolor: divider_col,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 0.85,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }
        cursor_y -= 0.06 * h;
    }

    // 6. Wrapped multi-line body copy
    if let Some(ref body) = card.body
        && !body.is_empty()
    {
        let approx_chars = ((w / h.max(1e-9)) * 22.0).clamp(24.0, 56.0) as usize;
        let lines = wrap_card_text(body, approx_chars);
        let bottom_guard = y0 + if has_footer { 0.19 * h } else { 0.09 * h };
        cursor_y = cursor_y.max(bottom_guard);
        let avail_h = (cursor_y - bottom_guard).max(0.0);
        let n_lines = lines.len().max(1) as f64;
        let line_step = (avail_h / n_lines).min(0.14 * h);
        let ref_step = 0.08 * h;
        let eff_body_size = if line_step < ref_step && ref_step > 0.0 {
            let scale = (line_step / ref_step).clamp(0.0, 1.0);
            (body_size * scale).max(body_size.min(4.0))
        } else {
            body_size
        };

        for line in lines {
            if !line.is_empty() {
                push_card_annotation(axes, line, text_x, cursor_y, body_col, eff_body_size);
            }
            cursor_y -= line_step;
        }
    }

    // 7. Optional footer anchored near bottom of card
    if let Some(ref footer) = card.footer
        && !footer.is_empty()
    {
        push_card_annotation(
            axes,
            footer.clone(),
            text_x,
            y0 + 0.085 * h,
            footer_col,
            (body_size * 0.85).max(6.0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    #[test]
    fn rounded_rect_points_clamps_radius_and_stays_in_bounds() {
        let pts = rounded_rect_points(1.0, 2.0, 4.0, 2.0, 99.0, 8);
        assert_eq!(pts.len(), 4 * (8 + 1));
        for &(px, py) in &pts {
            assert!((1.0 - 1e-12..=5.0 + 1e-12).contains(&px), "px={px}");
            assert!((2.0 - 1e-12..=4.0 + 1e-12).contains(&py), "py={py}");
        }

        // Zero radius falls back to exact 4 rectangle corners
        let sharp = rounded_rect_points(0.0, 0.0, 2.0, 3.0, 0.0, 8);
        assert_eq!(sharp.len(), 4);
    }

    #[test]
    fn curved_arrow_emits_bezier_shaft_and_arrowhead() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        add_curved_arrow(
            &mut ax,
            (0.0, 0.0),
            (2.0, 1.0),
            0.25,
            Color::from_srgb_u8(0xe8, 0xa3, 0x55),
            1.5,
            0.0,
            0.0,
            0.95,
            24,
        );

        assert_eq!(ax.series.len(), 1);
        assert_eq!(ax.patches.len(), 1);
        match &ax.patches[0] {
            PatchSpec::Polygon { points, .. } => {
                assert_eq!(points.len(), 3);
                assert!((points[0][0] - 2.0).abs() < 1e-12);
                assert!((points[0][1] - 1.0).abs() < 1e-12);
            }
            other => panic!("expected arrowhead polygon, got {other:?}"),
        }
    }

    #[test]
    fn apply_card_emits_shadow_surface_accent_divider_and_text() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        let mut card = CardSpec::new(0.1, 0.2, 0.7, 0.45);
        card.title = Some("Peak Signal".to_string());
        card.subtitle = Some("Run #42".to_string());
        card.body =
            Some("Measured latency dropped by 38% after enabling batch rendering.".to_string());
        card.footer = Some("n = 1,024 samples".to_string());
        card.accent = Some(Color::from_srgb_u8(0x3b, 0x82, 0xf6));

        apply_card(&mut ax, &card, false);

        // Patches: shadow + card surface + accent pill + hairline divider = 4
        assert_eq!(ax.patches.len(), 4);
        assert!(matches!(ax.patches[0], PatchSpec::Polygon { .. }));
        assert!(matches!(ax.patches[1], PatchSpec::Polygon { .. }));
        assert!(matches!(ax.patches[2], PatchSpec::Polygon { .. }));
        assert!(matches!(ax.patches[3], PatchSpec::Polygon { .. }));

        // Text: title + subtitle + >= 2 wrapped body lines + footer
        assert!(ax.annotations.len() >= 5);
        assert!(ax.annotations.iter().any(|a| a.text == "Peak Signal"));
        assert!(ax.annotations.iter().any(|a| a.text == "Run #42"));
        assert!(ax.annotations.iter().any(|a| a.text == "n = 1,024 samples"));
    }

    #[test]
    fn apply_card_many_wrapped_lines_stay_above_footer_and_y0() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        let y0 = 1.0;
        let h = 2.0;
        let mut card = CardSpec::new(0.0, y0, 2.0, h);
        card.title = Some("Long Card".to_string());
        card.subtitle = Some("Dense Diagnostics".to_string());
        card.body = Some(
            (1..=10)
                .map(|i| format!("Line {i}: diagnostic telemetry value"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
        card.footer = Some("Footer Caption".to_string());

        apply_card(&mut ax, &card, false);

        let footer = ax
            .annotations
            .iter()
            .find(|a| a.text == "Footer Caption")
            .expect("footer annotation present");
        let body_lines: Vec<_> = ax
            .annotations
            .iter()
            .filter(|a| a.text.starts_with("Line "))
            .collect();
        assert_eq!(body_lines.len(), 10);
        for line in &body_lines {
            assert!(
                line.y > footer.y + 0.05 * h,
                "body line {:?} at y={} collided with footer at y={}",
                line.text,
                line.y,
                footer.y
            );
            assert!(
                line.y > y0,
                "body line {:?} spilled below y0={y0}",
                line.text
            );
            assert!(
                line.font_size.unwrap() < card.body_size as f64,
                "dense body text should scale font size down smoothly"
            );
        }
    }
}
