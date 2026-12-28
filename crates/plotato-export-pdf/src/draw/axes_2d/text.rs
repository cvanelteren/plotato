//! Axes titles, labels, rounded-rectangle outlines, and 2D annotation dispatch.

use super::super::prelude::*;
use super::super::primitives::{draw_annotation, fill_stroke_polygon};
use super::DataMapper2D;

pub(in super::super) fn draw_styled_positioned_text(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    t: &plotato_layout::PositionedText,
    border: bool,
    bbox: bool,
) {
    if bbox {
        let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
            &t.text,
            t.font_size,
            t.weight == FontWeight::Bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            &fonts.family_spec,
            crate::font::active_pdf_text_mode().into(),
        );
        let pad_x = 2.5;
        let pad_y = 1.5;
        let bx = match t.align {
            TextAlign::Left => t.x - pad_x,
            TextAlign::Center => t.x - 0.5 * tw - pad_x,
            TextAlign::Right => t.x - tw - pad_x,
        };
        let by = t.y - 0.5 * th - pad_y;
        let r = Rect::new(bx, by, tw + 2.0 * pad_x, th + 2.0 * pad_y);
        let pts = rounded_rect_points(r, 1.5);
        fill_stroke_polygon(
            surface,
            &pts,
            Some(Color::WHITE.with_alpha(0.82)),
            Some((Color::BLACK.with_alpha(0.65), 0.5)),
        );
    }
    if border {
        draw_positioned_text_with_halo(surface, fonts, t, Color::WHITE, 2.5);
    } else {
        draw_positioned_text(surface, fonts, t);
    }
}

pub(in super::super) fn rounded_rect_points(r: Rect, radius: f64) -> Vec<[f64; 2]> {
    let rx = radius.clamp(0.0, 0.5 * r.width.min(r.height));
    if rx <= 1e-4 {
        return vec![
            [r.x, r.y],
            [r.right(), r.y],
            [r.right(), r.bottom()],
            [r.x, r.bottom()],
        ];
    }
    let segs = 6usize;
    let mut pts = Vec::with_capacity(4 * (segs + 1));
    let corners = [
        (r.right() - rx, r.y + rx, -std::f64::consts::FRAC_PI_2, 0.0),
        (
            r.right() - rx,
            r.bottom() - rx,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ),
        (
            r.x + rx,
            r.bottom() - rx,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ),
        (
            r.x + rx,
            r.y + rx,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
    ];
    for (cx, cy, a0, a1) in corners {
        for k in 0..=segs {
            let a = a0 + (a1 - a0) * (k as f64) / (segs as f64);
            pts.push([cx + rx * a.cos(), cy + rx * a.sin()]);
        }
    }
    pts
}

pub(in super::super) fn draw_axes_texts(
    surface: &mut Surface<'_>,
    ax_layout: &AxesLayout,
    fonts: &FontPack,
) {
    if let Some(ref t) = ax_layout.title {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    for t in &ax_layout.extra_titles {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    if let Some(ref abc) = ax_layout.abc_label {
        let pb = ax_layout.plot_box;
        let inside_plot =
            abc.x >= pb.x && abc.x <= pb.right() && abc.y >= pb.y && abc.y <= pb.bottom();
        draw_styled_positioned_text(
            surface,
            fonts,
            abc,
            ax_layout.abc_border || inside_plot,
            ax_layout.abc_bbox,
        );
    }
    if let Some(ref xl) = ax_layout.xlabel {
        draw_positioned_text(surface, fonts, xl);
    }
    if let Some(ref yl) = ax_layout.ylabel {
        draw_positioned_text(surface, fonts, yl);
    }
}

pub(in super::super) fn render_annotations_2d_filtered(
    surface: &mut Surface<'_>,
    annotations: &[plotato_core::AnnotationSpec],
    mapper: &DataMapper2D<'_>,
    pb: Rect,
    theme: &Theme,
    fonts: &FontPack,
    clipped: bool,
) {
    for ann in annotations {
        if ann.effective_clip_on() != clipped {
            continue;
        }
        let pos = if ann.in_axes_fraction {
            Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
        } else {
            mapper.map_point(ann.x, ann.y)
        };
        if let Some([ax_x, ax_y]) = pos {
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }
}
