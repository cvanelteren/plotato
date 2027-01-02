//! 2D annotation placement and bounding-box tessellation.

use plotato_core::{AxesProjection, AxesSpec, ScaleKind, TwinKind};
use plotato_geo::project_lonlat_shifted;
use plotato_layout::{AxesLayout, Rect};
use plotato_style::TextAlign;

use crate::tessellate::guides::rounded_rect_pts_2d;
use crate::tessellate::{DataMapper2D, SceneBuilder, color_to_arr};
use crate::tessellate_v2;
use crate::tessellate_v3;
use crate::text::TextLabel;

pub(in crate::tessellate) fn collect_annotations(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) {
    let mut collect_for_axes = |target_ax: &AxesSpec,
                                x_bounds: (f64, f64),
                                y_bounds: (f64, f64)| {
        if target_ax.annotations.is_empty() {
            return;
        }
        let mapper = DataMapper2D {
            plot_box: al.plot_box,
            x_bounds,
            y_bounds,
            xscale: &target_ax.config.xscale,
            yscale: &target_ax.config.yscale,
            invert_x: target_ax.config.invert_x,
            invert_y: target_ax.config.invert_y,
        };
        let polar_mapper =
            tessellate_v2::PolarMapper::from_axes(al.plot_box, al.y_bounds, target_ax);
        for ann in &target_ax.annotations {
            if ann.text.is_empty() {
                continue;
            }
            let pos = if ann.in_axes_fraction {
                Some((
                    al.plot_box.x + ann.x * al.plot_box.width,
                    al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
                ))
            } else {
                match &target_ax.projection {
                    AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                        mapper.map_point(ann.x, ann.y)
                    }
                    AxesProjection::Polar => polar_mapper.map_polar(ann.x, ann.y),
                    AxesProjection::Geo {
                        projection,
                        center_lon,
                        ..
                    } => project_lonlat_shifted(ann.x, ann.y, *projection, *center_lon).and_then(
                        |[mx, my]| {
                            let geo_mapper = DataMapper2D {
                                plot_box: al.plot_box,
                                x_bounds: al.x_bounds,
                                y_bounds: al.y_bounds,
                                xscale: &ScaleKind::Linear,
                                yscale: &ScaleKind::Linear,
                                invert_x: target_ax.config.invert_x,
                                invert_y: target_ax.config.invert_y,
                            };
                            geo_mapper.map_point(mx, my)
                        },
                    ),
                    AxesProjection::Taylor {
                        quadrant, std_max, ..
                    } => {
                        let mut tm =
                            tessellate_v3::TaylorMapper::new(al.plot_box, al.y_bounds, *quadrant);
                        if let Some(smax) = std_max.filter(|v| v.is_finite() && *v > 0.0) {
                            tm.smax = smax;
                        }
                        tm.map_xy(ann.x, ann.y)
                    }
                    AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => None,
                }
            };
            if let Some((px, py)) = pos {
                let clip = if ann.effective_clip_on() {
                    Some(al.plot_box)
                } else {
                    None
                };
                tessellate_single_annotation(sb, ann, px, py, clip);
            }
        }
    };

    collect_for_axes(ax, al.x_bounds, al.y_bounds);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_for_axes(tx, al.x_bounds, tl.bounds);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_for_axes(ty, tl.bounds, al.y_bounds);
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => collect_for_axes(twin, al.x_bounds, tl.bounds),
            TwinKind::TwinY => collect_for_axes(twin, tl.bounds, al.y_bounds),
        }
    }
}

pub(in crate::tessellate) fn tessellate_single_annotation(
    sb: &mut SceneBuilder<'_>,
    ann: &plotato_core::AnnotationSpec,
    px: f64,
    py: f64,
    clip: Option<Rect>,
) {
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return;
    }
    let theme = sb.theme;
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let rot = if ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let cy_offset =
        plotato_style::valign_center_y_with_linespacing(0.0, ann.valign, fs, n_lines, ls);
    let (sin_t, cos_t) = rot.to_radians().sin_cos();
    let rotate_pt = |lx: f64, ly: f64| -> (f64, f64) {
        (px + lx * cos_t - ly * sin_t, py + lx * sin_t + ly * cos_t)
    };
    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        let fam_stack = theme.font_family_stack();
        let eff_family = ann
            .font_family
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fam_stack.as_ref());
        let (tw, th) = crate::text::measure_text_box_pt_styled(
            &ann.text,
            fs,
            ann.font_weight,
            ann.italic,
            ls,
            eff_family,
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad > 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let (lx0, lx1) = match ann.align {
            TextAlign::Left => (-pad, tw + pad),
            TextAlign::Center => (-0.5 * tw - pad, 0.5 * tw + pad),
            TextAlign::Right => (-tw - pad, pad),
        };
        let ly0 = cy_offset - 0.5 * th - pad;
        let ly1 = cy_offset + 0.5 * th + pad;
        let bbox_lw = ann
            .bbox_linewidth
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.75);
        let rad = ann
            .bbox_radius_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        sb.begin_2d(clip);
        if rad > 0.0 {
            let local_rect = Rect::new(lx0, ly0, (lx1 - lx0).max(0.0), (ly1 - ly0).max(0.0));
            let poly: Vec<(f64, f64)> = rounded_rect_pts_2d(local_rect, rad)
                .into_iter()
                .map(|(lx, ly)| rotate_pt(lx, ly))
                .collect();
            if let Some(fc) = ann.bbox_facecolor {
                let fc_arr = color_to_arr(fc, 1.0);
                if fc_arr[3] > 0.0 {
                    sb.b2.push_convex_poly(&poly, fc_arr);
                }
            }
            if let Some(ec) = ann.bbox_edgecolor
                && bbox_lw > 0.0
            {
                let ec_arr = color_to_arr(ec, 1.0);
                if ec_arr[3] > 0.0 && !poly.is_empty() {
                    let mut closed = poly;
                    closed.push(closed[0]);
                    sb.b2.push_solid_polyline(&closed, bbox_lw, ec_arr);
                }
            }
        } else {
            let c0 = rotate_pt(lx0, ly0);
            let c1 = rotate_pt(lx1, ly0);
            let c2 = rotate_pt(lx1, ly1);
            let c3 = rotate_pt(lx0, ly1);
            if let Some(fc) = ann.bbox_facecolor {
                let fc_arr = color_to_arr(fc, 1.0);
                if fc_arr[3] > 0.0 {
                    sb.b2.push_quad(c0, c1, c2, c3, fc_arr);
                }
            }
            if let Some(ec) = ann.bbox_edgecolor
                && bbox_lw > 0.0
            {
                let ec_arr = color_to_arr(ec, 1.0);
                if ec_arr[3] > 0.0 {
                    sb.b2
                        .push_solid_polyline(&[c0, c1, c2, c3, c0], bbox_lw, ec_arr);
                }
            }
        }
        sb.flush_2d();
    }
    let (label_x, label_y) = rotate_pt(0.0, cy_offset);
    sb.labels.push(TextLabel {
        text: ann.text.clone(),
        x_pt: label_x,
        y_pt: label_y,
        font_size_pt: fs,
        weight: ann.font_weight,
        italic: ann.italic,
        color: ann.color.unwrap_or(theme.label_color),
        align: ann.align,
        rotation_deg: rot,
        border_color: ann.border_color,
        border_width_pt: if ann.border_width.is_finite() && ann.border_width > 0.0 {
            ann.border_width
        } else {
            0.0
        },
        bbox: None,
        linespacing: ann.linespacing,
        font_family: ann.font_family.clone(),
    });
}
