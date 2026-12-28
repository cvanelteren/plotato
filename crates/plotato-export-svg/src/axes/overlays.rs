use super::taylor_diagram_geometry;
use crate::geo::globe_disc_rect;
use crate::polar::PolarMapper;
use crate::util::{
    DataMapper2D, SvgTextStyle, push_dash_attr, push_opacity_attr, push_text, text_anchor_str,
};
use plotato_core::{AxesProjection, AxesSpec, ScaleKind, TwinKind};
use plotato_geo::{GeoProjection, WcsGridOverlay, WcsSpec, project_lonlat, project_lonlat_shifted};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, Theme, estimate_text_size};
use std::fmt::Write as _;

pub(super) fn render_annotations(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
) {
    let host_mapper = DataMapper2D {
        plot_box: al.plot_box,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };
    render_axes_annotations_with_transform(out, ax, al, &host_mapper, theme, clip_id);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = DataMapper2D {
            plot_box: al.plot_box,
            x_bounds: al.x_bounds,
            y_bounds: tl.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
            color_norm: &tx.config.color_norm,
        };
        render_axes_annotations_with_transform(out, tx, al, &twin_mapper, theme, clip_id);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = DataMapper2D {
            plot_box: al.plot_box,
            x_bounds: tl.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
            color_norm: &ty.config.color_norm,
        };
        render_axes_annotations_with_transform(out, ty, al, &twin_mapper, theme, clip_id);
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let twin_mapper = match kind {
            TwinKind::TwinX => DataMapper2D {
                plot_box: al.plot_box,
                x_bounds: al.x_bounds,
                y_bounds: tl.bounds,
                xscale: &ax.config.xscale,
                yscale: &twin.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: twin.config.invert_y,
                color_norm: &twin.config.color_norm,
            },
            TwinKind::TwinY => DataMapper2D {
                plot_box: al.plot_box,
                x_bounds: tl.bounds,
                y_bounds: al.y_bounds,
                xscale: &twin.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: twin.config.invert_x,
                invert_y: ax.config.invert_y,
                color_norm: &twin.config.color_norm,
            },
        };
        render_axes_annotations_with_transform(out, twin, al, &twin_mapper, theme, clip_id);
    }
}

fn render_axes_annotations_with_transform(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    cart_mapper: &DataMapper2D<'_>,
    theme: &Theme,
    clip_id: &str,
) {
    if ax.annotations.is_empty() {
        return;
    }
    let polar_mapper =
        matches!(ax.projection, AxesProjection::Polar).then(|| PolarMapper::from_axes(ax, al));

    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            match &ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    cart_mapper.map_point(ann.x, ann.y)
                }
                AxesProjection::ThreeD(_) => None,
                AxesProjection::Polar => polar_mapper
                    .as_ref()
                    .and_then(|pm| pm.map_point(ann.x, ann.y)),
                AxesProjection::Geo {
                    projection,
                    center_lon,
                    ..
                } => project_lonlat_shifted(ann.x, ann.y, *projection, *center_lon).and_then(|p| {
                    let gm = DataMapper2D {
                        plot_box: al.plot_box,
                        x_bounds: al.x_bounds,
                        y_bounds: al.y_bounds,
                        xscale: &ScaleKind::Linear,
                        yscale: &ScaleKind::Linear,
                        invert_x: ax.config.invert_x,
                        invert_y: ax.config.invert_y,
                        color_norm: &ax.config.color_norm,
                    };
                    gm.map_point(p[0], p[1])
                }),
                AxesProjection::Globe3D { camera, .. } => {
                    let proj = GeoProjection::Orthographic {
                        center_lon: camera.azim_deg,
                        center_lat: camera.elev_deg,
                    };
                    project_lonlat(ann.x, ann.y, proj).and_then(|p| {
                        let gm = DataMapper2D {
                            plot_box: globe_disc_rect(al.plot_box),
                            x_bounds: (-1.0, 1.0),
                            y_bounds: (-1.0, 1.0),
                            xscale: &ScaleKind::Linear,
                            yscale: &ScaleKind::Linear,
                            invert_x: false,
                            invert_y: false,
                            color_norm: &ax.config.color_norm,
                        };
                        gm.map_point(p[0], p[1])
                    })
                }
                AxesProjection::Taylor { quadrant, .. } => {
                    let (diagram_rect, _, _, _) = taylor_diagram_geometry(al.plot_box, *quadrant);
                    let smax = al.y_bounds.1.abs().max(1e-9);
                    let x_bounds = if *quadrant == 1 {
                        (0.0, smax)
                    } else {
                        (-smax, smax)
                    };
                    let y_bounds = if *quadrant >= 3 {
                        (-smax, smax)
                    } else {
                        (0.0, smax)
                    };
                    let tm = DataMapper2D {
                        plot_box: diagram_rect,
                        x_bounds,
                        y_bounds,
                        xscale: &ScaleKind::Linear,
                        yscale: &ScaleKind::Linear,
                        invert_x: false,
                        invert_y: false,
                        color_norm: &ax.config.color_norm,
                    };
                    tm.map_point(ann.x, ann.y)
                }
            }
        };
        if let Some((px, py)) = pos {
            if ann.effective_clip_on() {
                let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
                render_single_annotation(out, ann, px, py, theme);
                out.push_str("</g>\n");
            } else {
                render_single_annotation(out, ann, px, py, theme);
            }
        }
    }
}

pub(crate) fn render_single_annotation(
    out: &mut String,
    ann: &plotato_core::AnnotationSpec,
    px: f64,
    py: f64,
    theme: &Theme,
) {
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return;
    }
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let col = ann.color.unwrap_or(theme.label_color);
    let rot = if ann.rotation_deg.abs() > 1e-6 && ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let cy = plotato_style::valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);

    let explicit_font_family = ann
        .font_family
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let font_stack: std::borrow::Cow<'_, str> = match explicit_font_family {
        Some(ff) => std::borrow::Cow::Borrowed(ff),
        None => theme.font_family_stack(),
    };
    if !crate::util::skip_annotation_bbox()
        && (ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some())
    {
        let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
            &ann.text,
            fs,
            matches!(ann.font_weight, FontWeight::Bold),
            ann.italic,
            ls,
            font_stack.as_ref(),
            crate::util::active_svg_text_mode().into(),
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad >= 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let rx = match ann.align {
            TextAlign::Left => px - pad,
            TextAlign::Center => px - 0.5 * tw - pad,
            TextAlign::Right => px - tw - pad,
        };
        let ry = cy - 0.5 * th - pad;
        let rw = tw + 2.0 * pad;
        let rh = th + 2.0 * pad;
        let _ = write!(
            out,
            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\""
        );
        match ann.bbox_radius_pt.filter(|v| v.is_finite() && *v >= 0.0) {
            None => out.push_str(" rx=\"1.5\""),
            Some(r) => {
                let rr = r.min(0.5 * rw.min(rh));
                if rr > 0.0 {
                    let _ = write!(out, " rx=\"{rr:.2}\" ry=\"{rr:.2}\"");
                }
            }
        }
        if let Some(fc) = ann.bbox_facecolor {
            let _ = write!(out, " fill=\"{}\"", fc.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fc.a);
        } else {
            out.push_str(" fill=\"none\"");
        }
        let bbox_lw = ann
            .bbox_linewidth
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or_else(|| theme.axes_linewidth.max(0.6));
        if let Some(ec) = ann.bbox_edgecolor
            && bbox_lw > 0.0
        {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{bbox_lw:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", ec.a);
        } else {
            out.push_str(" stroke=\"none\"");
        }
        if rot != 0.0 {
            let _ = write!(out, " transform=\"rotate({rot:.2}, {px:.2}, {py:.2})\"");
        }
        out.push_str("/>\n");
    }

    let ann_style = SvgTextStyle::plain(fs, ann.font_weight, col, ann.align, rot)
        .with_italic(ann.italic)
        .with_linespacing(ann.linespacing)
        .with_font_family_attr(explicit_font_family);

    if crate::util::svg_has_rich_mathtext(&ann.text) {
        let halo = ann
            .border_color
            .filter(|bc| bc.a > 0.0 && ann.border_width > 0.0)
            .map(|bc| (bc, ann.border_width));
        crate::util::push_rich_mathtext_svg(
            out,
            &ann.text,
            (px, cy),
            (px, py),
            ann_style
                .with_halo(halo)
                .with_font_family(font_stack.as_ref()),
        );
    } else if crate::util::svg_text_needs_chunk_isolation(&ann.text) {
        let halo = ann
            .border_color
            .filter(|bc| bc.a > 0.0 && ann.border_width > 0.0)
            .map(|bc| (bc, ann.border_width));
        crate::util::push_chunk_isolated_text(
            out,
            &ann.text,
            (px, cy),
            (px, py),
            ann_style
                .with_halo(halo)
                .with_font_family(font_stack.as_ref()),
        );
    } else if let Some(bc) = ann.border_color
        && ann.border_width > 0.0
        && bc.a > 0.0
    {
        let anchor = text_anchor_str(ann.align);
        let baseline_y = crate::util::svg_baseline_y(cy, fs);
        let _ = write!(
            out,
            "<text x=\"{px:.2}\" y=\"{baseline_y:.2}\" font-size=\"{fs:.2}\""
        );
        crate::util::push_font_family_attr(out, explicit_font_family);
        if let Some(w) = crate::util::font_weight_str(ann.font_weight) {
            let _ = write!(out, " font-weight=\"{w}\"");
        }
        if ann.italic {
            out.push_str(" font-style=\"italic\"");
        }
        let _ = write!(out, " fill=\"{}\"", col.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", col.a);
        let _ = write!(
            out,
            " text-anchor=\"{anchor}\" paint-order=\"stroke\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linejoin=\"round\"",
            bc.to_svg_rgb(),
            ann.border_width
        );
        push_opacity_attr(out, "stroke-opacity", bc.a);
        if rot != 0.0 {
            let _ = write!(out, " transform=\"rotate({rot:.2}, {px:.2}, {py:.2})\"");
        }
        out.push('>');
        crate::util::write_svg_text_body_with_linespacing_styled(
            out,
            &ann.text,
            px,
            fs,
            ann.linespacing,
            ann.italic,
        );
        out.push_str("</text>\n");
    } else if ann.linespacing.is_some() || (rot != 0.0 && (cy - py).abs() > 1e-6) {
        let anchor = text_anchor_str(ann.align);
        let baseline_y = crate::util::svg_baseline_y(cy, fs);
        let _ = write!(
            out,
            "<text x=\"{px:.2}\" y=\"{baseline_y:.2}\" font-size=\"{fs:.2}\""
        );
        crate::util::push_font_family_attr(out, explicit_font_family);
        if let Some(w) = crate::util::font_weight_str(ann.font_weight) {
            let _ = write!(out, " font-weight=\"{w}\"");
        }
        if ann.italic {
            out.push_str(" font-style=\"italic\"");
        }
        let _ = write!(out, " fill=\"{}\"", col.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", col.a);
        let _ = write!(out, " text-anchor=\"{anchor}\"");
        if rot != 0.0 {
            let _ = write!(out, " transform=\"rotate({rot:.2}, {px:.2}, {py:.2})\"");
        }
        out.push('>');
        crate::util::write_svg_text_body_with_linespacing_styled(
            out,
            &ann.text,
            px,
            fs,
            ann.linespacing,
            ann.italic,
        );
        out.push_str("</text>\n");
    } else {
        push_text(
            out,
            &ann.text,
            (px, cy),
            SvgTextStyle::plain(fs, ann.font_weight, col, ann.align, rot)
                .with_italic(ann.italic)
                .with_font_family_attr(explicit_font_family),
        );
    }
}

fn emit_wcs_grid_polylines(
    out: &mut String,
    grid: &WcsGridOverlay,
    mapper: &DataMapper2D<'_>,
    stroke_col: &str,
    stroke_lw: f64,
    stroke_alpha: f32,
    linestyle: LineStyle,
) {
    for line in &grid.grid_polylines {
        let mut d = String::new();
        let mut first = true;
        for &(px, py) in line {
            if let Some((sx, sy)) = mapper.map_point(px, py) {
                if first {
                    let _ = write!(d, "M {sx:.2} {sy:.2}");
                    first = false;
                } else {
                    let _ = write!(d, " L {sx:.2} {sy:.2}");
                }
            }
        }
        if !first {
            let _ = write!(
                out,
                "<path d=\"{d}\" fill=\"none\" stroke=\"{stroke_col}\" stroke-width=\"{stroke_lw:.2}\""
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            push_dash_attr(out, linestyle, stroke_lw);
            out.push_str("/>\n");
        }
    }
}

fn wcs_corner_flags(corner: &str) -> (bool, bool) {
    let c = corner.trim().to_ascii_lowercase();
    (c.contains("right"), c.contains("top"))
}

pub(super) fn render_wcs_overlays(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    wcs: &WcsSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    clip_id: &str,
) {
    let has_img = ax.has_raster_backdrop();
    let grid_ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
    let draw_primary = wcs.show_grid && wcs.grid_alpha > 0.0 && grid_ls != LineStyle::None;
    let draw_overlays = wcs.overlays.iter().any(|o| {
        o.show_grid
            && o.grid_alpha > 0.0
            && LineStyle::from_str_spec(&o.grid_linestyle).unwrap_or(LineStyle::Dashed)
                != LineStyle::None
    });

    if !draw_primary && !draw_overlays && wcs.beam.is_none() && wcs.scalebar.is_none() {
        return;
    }

    let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");

    if draw_primary {
        let base_col = wcs
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or(if has_img {
                Color::WHITE
            } else {
                theme.grid_color
            });
        let grid_col = base_col.to_svg_rgb();
        let grid_alpha = (base_col.a * wcs.grid_alpha).clamp(0.0, 1.0);
        let grid_lw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
            wcs.grid_linewidth
        } else {
            theme.grid_linewidth.max(0.55)
        };
        let wcs_grid = plotato_geo::compute_wcs_grid(
            wcs,
            al.x_bounds,
            al.y_bounds,
            ax.config.invert_x,
            ax.config.invert_y,
            5,
        );
        emit_wcs_grid_polylines(
            out, &wcs_grid, mapper, &grid_col, grid_lw, grid_alpha, grid_ls,
        );
    }

    let default_overlay_col = Color::from_hex("#00D4FF").unwrap_or(Color::WHITE);
    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let o_ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dashed);
        if o_ls == LineStyle::None {
            continue;
        }
        let base_col = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or(default_overlay_col);
        let o_col = base_col.to_svg_rgb();
        let o_alpha = (base_col.a * overlay.grid_alpha).clamp(0.0, 1.0);
        let o_lw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            theme.grid_linewidth.max(0.55)
        };
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs,
            overlay,
            al.x_bounds,
            al.y_bounds,
            ax.config.invert_x,
            ax.config.invert_y,
            5,
        );
        emit_wcs_grid_polylines(out, &og, mapper, &o_col, o_lw, o_alpha, o_ls);
    }

    let pb = al.plot_box;
    let x0 = al.x_bounds.0.min(al.x_bounds.1);
    let x1 = al.x_bounds.0.max(al.x_bounds.1);
    let y0 = al.y_bounds.0.min(al.y_bounds.1);
    let y1 = al.y_bounds.0.max(al.y_bounds.1);
    let pt_per_px = 0.5 * (pb.width / (x1 - x0).max(1e-9) + pb.height / (y1 - y0).max(1e-9));

    if let Some(beam) = &wcs.beam
        && beam.major_deg.is_finite()
        && beam.minor_deg.is_finite()
        && beam.major_deg > 0.0
        && beam.minor_deg > 0.0
    {
        let (is_right, is_top) = wcs_corner_flags(&beam.corner);
        let pad = beam.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height);
        let fx = if is_right ^ ax.config.invert_x {
            0.9
        } else {
            0.1
        };
        let fy = if is_top ^ ax.config.invert_y {
            0.9
        } else {
            0.1
        };
        let px_eval = x0 + fx * (x1 - x0);
        let py_eval = y0 + fy * (y1 - y0);
        let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(px_eval, py_eval);

        let rx = ((0.5 * beam.minor_deg / deg_per_px.max(1e-12)) * pt_per_px)
            .clamp(1.2, 0.35 * pb.width.min(pb.height));
        let ry = ((0.5 * beam.major_deg / deg_per_px.max(1e-12)) * pt_per_px)
            .clamp(1.2, 0.35 * pb.width.min(pb.height));

        let sx_sign = if ax.config.invert_x { -1.0 } else { 1.0 };
        let sy_sign = if ax.config.invert_y { 1.0 } else { -1.0 };
        let nx_svg = nx_px * sx_sign;
        let ny_svg = ny_px * sy_sign;
        let north_cw_deg = nx_svg.atan2(-ny_svg).to_degrees();
        let det_cd = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
        let mut parity = if det_cd < 0.0 { -1.0 } else { 1.0 };
        if ax.config.invert_x {
            parity = -parity;
        }
        if ax.config.invert_y {
            parity = -parity;
        }
        let rot_deg = north_cw_deg + parity * beam.pa_deg;

        let a = rot_deg.to_radians();
        let half_w = (rx * a.cos()).hypot(ry * a.sin());
        let half_h = (rx * a.sin()).hypot(ry * a.cos());
        let frame_pad = if beam.frame { 3.5 } else { 0.0 };
        let box_w = 2.0 * (half_w + frame_pad);
        let box_h = 2.0 * (half_h + frame_pad);
        let bx = if is_right {
            pb.right() - pad - box_w
        } else {
            pb.x + pad
        };
        let by = if is_top {
            pb.y + pad
        } else {
            pb.bottom() - pad - box_h
        };
        let cx = bx + 0.5 * box_w;
        let cy = by + 0.5 * box_h;

        if beam.frame {
            let _ = writeln!(
                out,
                "<rect x=\"{bx:.2}\" y=\"{by:.2}\" width=\"{box_w:.2}\" height=\"{box_h:.2}\" rx=\"1.50\" fill=\"#FFFFFF\" fill-opacity=\"0.88\" stroke=\"{}\" stroke-width=\"0.60\"/>",
                theme.axes_edgecolor.to_svg_rgb()
            );
        }

        let fc = beam
            .facecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| Color::from_rgba8(180, 208, 232, 220));
        let ec = beam
            .edgecolor_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or(theme.axes_edgecolor);
        let _ = write!(
            out,
            "<ellipse cx=\"{cx:.2}\" cy=\"{cy:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\" transform=\"rotate({rot_deg:.2} {cx:.2} {cy:.2})\" fill=\"{}\"",
            fc.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", fc.a);
        let _ = write!(out, " stroke=\"{}\" stroke-width=\"0.80\"", ec.to_svg_rgb());
        push_opacity_attr(out, "stroke-opacity", ec.a);
        out.push_str("/>\n");
    }

    if let Some(sb) = &wcs.scalebar
        && sb.length_deg.is_finite()
        && sb.length_deg > 0.0
    {
        let (is_right, is_top) = wcs_corner_flags(&sb.corner);
        let pad = sb.pad_frac.clamp(0.01, 0.25) * pb.width.min(pb.height);
        let fx = if is_right ^ ax.config.invert_x {
            0.9
        } else {
            0.1
        };
        let fy = if is_top ^ ax.config.invert_y {
            0.9
        } else {
            0.1
        };
        let px_eval = x0 + fx * (x1 - x0);
        let py_eval = y0 + fy * (y1 - y0);
        let (deg_per_px, _) = wcs.local_scale_and_north(px_eval, py_eval);

        let bar_len = ((sb.length_deg / deg_per_px.max(1e-12)) * pt_per_px)
            .clamp(4.0, (pb.width - 2.0 * pad).max(4.0));
        let lbl = sb
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| plotato_geo::format_angular_length(sb.length_deg));
        let font_sz = (theme.tick_label_size * 0.95).max(6.5);
        let (tw, th) = estimate_text_size(&lbl, font_sz, false);
        let inner_pad = if sb.frame { 4.0 } else { 0.0 };
        let gap = 2.5;
        let lw = if sb.linewidth.is_finite() && sb.linewidth > 0.0 {
            sb.linewidth
        } else {
            1.5
        };
        let box_w = bar_len.max(tw) + 2.0 * inner_pad;
        let box_h = th + gap + lw + 2.0 * inner_pad;
        let bx = if is_right {
            pb.right() - pad - box_w
        } else {
            pb.x + pad
        };
        let by = if is_top {
            pb.y + pad
        } else {
            pb.bottom() - pad - box_h
        };
        let col = sb
            .color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or(if sb.frame || !has_img {
                theme.axes_edgecolor
            } else {
                Color::WHITE
            });

        if sb.frame {
            let _ = writeln!(
                out,
                "<rect x=\"{bx:.2}\" y=\"{by:.2}\" width=\"{box_w:.2}\" height=\"{box_h:.2}\" rx=\"1.50\" fill=\"#FFFFFF\" fill-opacity=\"0.88\" stroke=\"{}\" stroke-width=\"0.60\"/>",
                theme.axes_edgecolor.to_svg_rgb()
            );
        }

        let bar_x0 = bx + 0.5 * (box_w - bar_len);
        let bar_x1 = bar_x0 + bar_len;
        let bar_y = by + inner_pad + th + gap + 0.5 * lw;
        let _ = write!(
            out,
            "<line x1=\"{bar_x0:.2}\" y1=\"{bar_y:.2}\" x2=\"{bar_x1:.2}\" y2=\"{bar_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"butt\"",
            col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", col.a);
        out.push_str("/>\n");

        push_text(
            out,
            &lbl,
            (bx + 0.5 * box_w, by + inner_pad + 0.5 * th),
            SvgTextStyle::plain(font_sz, FontWeight::Normal, col, TextAlign::Center, 0.0),
        );
    }

    out.push_str("</g>\n");
}
