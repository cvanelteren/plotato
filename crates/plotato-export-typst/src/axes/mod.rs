mod cartesian;
mod secondary;
mod series;

use super::guides::{collect_axes_annotations, collect_colorbar_labels, collect_legend_labels};
use super::helpers::{
    TypstBbox, TypstLabel, annotation_typst_bbox, push_positioned, rotated_annotation_center,
};
use super::projections::{
    collect_axes_3d_labels, collect_axes_geo_labels, collect_axes_polar_labels,
    collect_axes_taylor_labels,
};
use cartesian::collect_axes_2d_labels;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, FormatterSpec, GuideSpec, SeriesSpec};
use plotato_layout::{AxesLayout, LayoutResult};
use plotato_style::Theme;
use secondary::collect_secondary_axes_labels;
use std::borrow::Cow;

pub(crate) fn collect_figure_labels<'a>(
    spec: &'a FigureSpec,
    layout: &'a LayoutResult,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    let theme = &layout.theme;
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            collect_axes_labels(ax, al, theme, out, bboxes);
        }
    }
    let cb_fixed_flags: Vec<bool> = spec
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Colorbar { formatter, .. } => {
                Some(matches!(formatter, Some(FormatterSpec::Fixed(_))))
            }
            _ => None,
        })
        .collect();
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        let user_ticks = cb_fixed_flags.get(idx).copied().unwrap_or(false);
        collect_colorbar_labels(cb, theme, !user_ticks, out);
    }
    for leg in &layout.legends {
        collect_legend_labels(leg, theme, out);
    }
    for span_lbl in &layout.span_labels {
        push_positioned(out, span_lbl);
    }
    if let Some(suptitle) = &layout.suptitle {
        push_positioned(out, suptitle);
    }
    for ann in &spec.annotations {
        if ann.text.is_empty() {
            continue;
        }
        let px = ann.x * layout.figure_width_pt;
        let py = (1.0 - ann.y) * layout.figure_height_pt;
        if px.is_finite() && py.is_finite() {
            let fs = ann.font_size.unwrap_or(theme.font_size);
            let n_lines = ann.text.split('\n').count().max(1);
            let ls = ann
                .linespacing
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(plotato_style::DEFAULT_LINESPACING);
            let cy =
                plotato_style::valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
            let rot = if ann.rotation_deg.is_finite() {
                ann.rotation_deg
            } else {
                0.0
            };
            let (lx, ly) = rotated_annotation_center(px, py, cy, rot);
            if let Some(bb) = annotation_typst_bbox(ann, theme) {
                bboxes.insert(out.len(), bb);
            }
            out.push(TypstLabel {
                text: Cow::Borrowed(&ann.text),
                x: lx,
                y: ly,
                font_size: fs,
                weight: ann.font_weight,
                italic: ann.italic,
                color: ann.color.unwrap_or(theme.label_color),
                align: ann.align,
                rotation_deg: rot,
                is_auto_tick: false,
            });
        }
    }
}

fn collect_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            collect_axes_2d_labels(ax, al, theme, out);
        }
        AxesProjection::ThreeD(cam) => {
            collect_axes_3d_labels(ax, al, cam, theme, out);
        }
        AxesProjection::Polar => {
            collect_axes_polar_labels(ax, al, theme, out);
        }
        AxesProjection::Geo { .. } => {
            collect_axes_geo_labels(al, out);
        }
        AxesProjection::Globe3D { .. } => {}
        AxesProjection::Taylor { .. } => {
            collect_axes_taylor_labels(ax, al, theme, out);
        }
    }

    collect_axes_annotations(ax, al, theme, out, bboxes);
    collect_secondary_axes_labels(ax, al, theme, out);

    if let Some(title) = &al.title {
        push_positioned(out, title);
    }
    for extra in &al.extra_titles {
        push_positioned(out, extra);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned(out, abc);
    }
    if let Some(xlabel) = &al.xlabel {
        push_positioned(out, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned(out, ylabel);
    }

    for (panel_spec, panel_layout) in ax.panels.iter().zip(al.panels.iter()) {
        collect_axes_labels(&panel_spec.axes, &panel_layout.axes, theme, out, bboxes);
    }

    for (inset_spec, inset_layout) in ax.insets.iter().zip(al.insets.iter()) {
        collect_axes_labels(&inset_spec.axes, &inset_layout.axes, theme, out, bboxes);
    }
}

pub(super) fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}
