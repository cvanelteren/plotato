//! FITS WCS celestial graticules, synthesized beam ellipse, and angular scalebar.

use std::f64::consts::TAU;

use plotato_core::AxesSpec;
use plotato_geo::{WcsBeamSpec, WcsGridOverlay, WcsScalebarSpec, WcsSpec, format_angular_length};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, Theme, estimate_text_size};

use crate::tessellate::{DataMapper2D, MeshBuilder2D, color_to_arr};
use crate::text::TextLabel;

pub(crate) struct WcsGraticuleParams<'a> {
    pub(crate) wcs: &'a WcsSpec,
    pub(crate) x_bounds: (f64, f64),
    pub(crate) y_bounds: (f64, f64),
    pub(crate) invert_x: bool,
    pub(crate) invert_y: bool,
    pub(crate) has_img: bool,
    pub(crate) theme: &'a Theme,
    pub(crate) mapper: &'a DataMapper2D<'a>,
    pub(crate) need_primary_struct: bool,
}

pub(crate) fn tessellate_wcs_graticules(
    b2: &mut MeshBuilder2D,
    params: &WcsGraticuleParams<'_>,
) -> Option<WcsGridOverlay> {
    let WcsGraticuleParams {
        wcs,
        x_bounds,
        y_bounds,
        invert_x,
        invert_y,
        has_img,
        theme,
        mapper,
        need_primary_struct,
    } = *params;
    let mut pts = Vec::with_capacity(64);
    let draw_primary = wcs.show_grid && wcs.grid_alpha > 0.0;
    let primary_grid = if draw_primary || need_primary_struct {
        let wcs_grid =
            plotato_geo::compute_wcs_grid(wcs, x_bounds, y_bounds, invert_x, invert_y, 5);
        if draw_primary {
            let ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
            if ls != LineStyle::None {
                let base_col = wcs
                    .grid_color_hex
                    .as_deref()
                    .and_then(|h| Color::from_hex(h).ok())
                    .unwrap_or(if has_img {
                        Color::WHITE
                    } else {
                        theme.grid_color
                    });
                let grid_col = color_to_arr(base_col, wcs.grid_alpha);
                let grid_lw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
                    wcs.grid_linewidth
                } else {
                    theme.grid_linewidth.max(0.55)
                };
                for line in &wcs_grid.grid_polylines {
                    pts.clear();
                    for &(px, py) in line {
                        if let Some(mp) = mapper.map_point(px, py) {
                            pts.push(mp);
                        }
                    }
                    if pts.len() >= 2 {
                        b2.push_polyline(&pts, grid_lw, ls, grid_col);
                    }
                }
            }
        }
        Some(wcs_grid)
    } else {
        None
    };

    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let ov_ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dotted);
        if ov_ls == LineStyle::None {
            continue;
        }
        let ov_base = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| Color::from_hex("#00D4FF").unwrap_or(Color::WHITE));
        let ov_col = color_to_arr(ov_base, overlay.grid_alpha);
        let ov_lw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            0.6
        };
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs, overlay, x_bounds, y_bounds, invert_x, invert_y, 5,
        );
        for line in &og.grid_polylines {
            pts.clear();
            for &(px, py) in line {
                if let Some(mp) = mapper.map_point(px, py) {
                    pts.push(mp);
                }
            }
            if pts.len() >= 2 {
                b2.push_polyline(&pts, ov_lw, ov_ls, ov_col);
            }
        }
    }

    primary_grid
}

pub(super) fn tessellate_wcs_beam(
    b2: &mut MeshBuilder2D,
    wcs: &WcsSpec,
    beam: &WcsBeamSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    has_img: bool,
    theme: &Theme,
) {
    let pb = al.plot_box;
    if pb.width <= 0.0
        || pb.height <= 0.0
        || !beam.major_deg.is_finite()
        || !beam.minor_deg.is_finite()
        || beam.major_deg <= 0.0
        || beam.minor_deg <= 0.0
    {
        return;
    }

    let x_span_px = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-9);
    let y_span_px = (al.y_bounds.1 - al.y_bounds.0).abs().max(1e-9);
    let pt_per_px_x = pb.width / x_span_px;
    let pt_per_px_y = pb.height / y_span_px;
    let pt_per_px = 0.5 * (pt_per_px_x + pt_per_px_y);

    let mid_px = 0.5 * (al.x_bounds.0 + al.x_bounds.1);
    let mid_py = 0.5 * (al.y_bounds.0 + al.y_bounds.1);
    let (mid_scale, _) = wcs.local_scale_and_north(mid_px, mid_py);
    let est_r = (0.5 * beam.major_deg.max(beam.minor_deg) / mid_scale * pt_per_px)
        .clamp(2.0, 0.35 * pb.width.min(pb.height));

    let corner = beam.corner.trim().to_ascii_lowercase();
    let is_right = corner.contains("right");
    let is_top = corner.contains("top");
    let pad_x = beam.pad_frac.clamp(0.0, 0.4) * pb.width;
    let pad_y = beam.pad_frac.clamp(0.0, 0.4) * pb.height;
    let box_pad = if beam.frame { 4.0 } else { 0.0 };

    let cx_pt = if is_right {
        pb.right() - pad_x - est_r - box_pad
    } else {
        pb.x + pad_x + est_r + box_pad
    };
    let cy_pt = if is_top {
        pb.y + pad_y + est_r + box_pad
    } else {
        pb.bottom() - pad_y - est_r - box_pad
    };

    let tx = ((cx_pt - pb.x) / pb.width).clamp(0.0, 1.0);
    let ty = (1.0 - (cy_pt - pb.y) / pb.height).clamp(0.0, 1.0);
    let tx_d = if ax.config.invert_x { 1.0 - tx } else { tx };
    let ty_d = if ax.config.invert_y { 1.0 - ty } else { ty };
    let cx_px = al.x_bounds.0 + tx_d * (al.x_bounds.1 - al.x_bounds.0);
    let cy_px = al.y_bounds.0 + ty_d * (al.y_bounds.1 - al.y_bounds.0);

    let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(cx_px, cy_px);
    let a_pt =
        (0.5 * beam.major_deg / deg_per_px * pt_per_px).clamp(1.5, 0.35 * pb.width.min(pb.height));
    let b_pt =
        (0.5 * beam.minor_deg / deg_per_px * pt_per_px).clamp(1.5, 0.35 * pb.width.min(pb.height));

    let sx_c = if ax.config.invert_x { -1.0 } else { 1.0 } * pt_per_px_x;
    let sy_c = if ax.config.invert_y { 1.0 } else { -1.0 } * pt_per_px_y;
    let vx = nx_px * sx_c;
    let vy = ny_px * sy_c;
    let north_angle = vy.atan2(vx);

    let flip = (if ax.config.invert_x { -1.0 } else { 1.0 })
        * (if ax.config.invert_y { -1.0 } else { 1.0 });
    let det = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
    let pa_sign = if det * flip <= 0.0 { 1.0 } else { -1.0 };
    let rot_angle = north_angle - pa_sign * beam.pa_deg.to_radians();

    let (sin_r, cos_r) = rot_angle.sin_cos();
    let u_maj = (cos_r, sin_r);
    let u_min = (-sin_r, cos_r);

    let segs = 48usize;
    let mut poly = Vec::with_capacity(segs + 1);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..segs {
        let ang = (i as f64 / segs as f64) * TAU;
        let (sa, ca) = ang.sin_cos();
        let ex = a_pt * ca;
        let ey = b_pt * sa;
        let px = cx_pt + ex * u_maj.0 + ey * u_min.0;
        let py = cy_pt + ex * u_maj.1 + ey * u_min.1;
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
        poly.push((px, py));
    }

    if beam.frame {
        let fx = min_x - box_pad;
        let fy = min_y - box_pad;
        let fw = (max_x - min_x) + 2.0 * box_pad;
        let fh = (max_y - min_y) + 2.0 * box_pad;
        let frame_bg = ax.config.facecolor.unwrap_or(Color::WHITE).with_alpha(0.82);
        b2.push_rect(fx, fy, fw, fh, color_to_arr(frame_bg, 1.0));
        b2.push_rect_outline(
            fx,
            fy,
            fw,
            fh,
            0.6,
            color_to_arr(theme.axes_edgecolor, 0.85),
        );
    }

    let default_fill = if beam.frame {
        Color::from_hex("#CBD5E1").unwrap_or(Color::WHITE)
    } else if has_img {
        Color::WHITE.with_alpha(0.75)
    } else {
        Color::from_hex("#94A3B8").unwrap_or(theme.axes_edgecolor)
    };
    let default_edge = if beam.frame || !has_img {
        theme.axes_edgecolor
    } else {
        Color::WHITE
    };

    let fill_col = beam
        .facecolor_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_fill);
    let edge_col = beam
        .edgecolor_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_edge);

    b2.push_convex_poly(&poly, color_to_arr(fill_col, 0.90));
    if let Some(&first) = poly.first() {
        poly.push(first);
    }
    b2.push_solid_polyline(&poly, 0.85, color_to_arr(edge_col, 1.0));
}

pub(super) fn tessellate_wcs_scalebar(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    wcs: &WcsSpec,
    sb_spec: &WcsScalebarSpec,
    al: &AxesLayout,
    has_img: bool,
    theme: &Theme,
) {
    let pb = al.plot_box;
    if pb.width <= 0.0
        || pb.height <= 0.0
        || !sb_spec.length_deg.is_finite()
        || sb_spec.length_deg <= 0.0
    {
        return;
    }

    let mid_px = 0.5 * (al.x_bounds.0 + al.x_bounds.1);
    let mid_py = 0.5 * (al.y_bounds.0 + al.y_bounds.1);
    let (deg_per_px, _) = wcs.local_scale_and_north(mid_px, mid_py);
    let x_span_px = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-9);
    let pt_per_px_x = pb.width / x_span_px;
    let bar_px = sb_spec.length_deg / deg_per_px;
    let bar_len_pt = (bar_px * pt_per_px_x).clamp(6.0, pb.width * 0.85);

    let lbl_text = sb_spec
        .label
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format_angular_length(sb_spec.length_deg));
    let (tw, th) = estimate_text_size(&lbl_text, theme.tick_label_size, false);

    let corner = sb_spec.corner.trim().to_ascii_lowercase();
    let is_left = corner.contains("left");
    let is_top = corner.contains("top");
    let pad_x = sb_spec.pad_frac.clamp(0.0, 0.4) * pb.width;
    let pad_y = sb_spec.pad_frac.clamp(0.0, 0.4) * pb.height;

    let box_pad_x = 5.0;
    let box_pad_y = 4.0;
    let tick_h = 2.5;
    let gap = 3.0;
    let inner_w = bar_len_pt.max(tw);
    let inner_h = th + gap + tick_h;
    let box_w = inner_w + 2.0 * box_pad_x;
    let box_h = inner_h + 2.0 * box_pad_y;

    let bx = if is_left {
        pb.x + pad_x
    } else {
        pb.right() - pad_x - box_w
    };
    let by = if is_top {
        pb.y + pad_y
    } else {
        pb.bottom() - pad_y - box_h
    };

    if sb_spec.frame {
        let frame_bg = Color::WHITE.with_alpha(0.82);
        b2.push_rect(bx, by, box_w, box_h, color_to_arr(frame_bg, 1.0));
        b2.push_rect_outline(
            bx,
            by,
            box_w,
            box_h,
            0.6,
            color_to_arr(theme.axes_edgecolor, 0.85),
        );
    }

    let default_col = if sb_spec.frame || !has_img {
        theme.axes_edgecolor
    } else {
        Color::WHITE
    };
    let bar_color = sb_spec
        .color_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_col);
    let bar_arr = color_to_arr(bar_color, 1.0);
    let lw = if sb_spec.linewidth.is_finite() && sb_spec.linewidth > 0.0 {
        sb_spec.linewidth
    } else {
        1.8
    };

    let cx = bx + 0.5 * box_w;
    let x0 = cx - 0.5 * bar_len_pt;
    let x1 = cx + 0.5 * bar_len_pt;
    let bar_y = by + box_h - box_pad_y - tick_h;

    b2.push_line_segment(x0, bar_y, x1, bar_y, lw, bar_arr);
    let tick_lw = lw.min(1.2);
    b2.push_line_segment(x0, bar_y - tick_h, x0, bar_y + tick_h, tick_lw, bar_arr);
    b2.push_line_segment(x1, bar_y - tick_h, x1, bar_y + tick_h, tick_lw, bar_arr);

    labels.push(TextLabel {
        text: lbl_text,
        x_pt: cx,
        y_pt: by + box_pad_y + 0.5 * th,
        font_size_pt: theme.tick_label_size,
        weight: FontWeight::Normal,
        color: bar_color,
        align: TextAlign::Center,
        rotation_deg: 0.0,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
        font_family: None,
    });
}
