use crate::SvgError;
use crate::util::{
    SvgTextStyle, push_custom_dash_attr, push_opacity_attr, push_svg_point_pair, push_text,
};
use glam::Vec3;
use plotato_core::scene3d::Frame3D;
use plotato_core::scene3d::frame_draw::{
    CubeOctant, TickLabelInputs, back_grid_segments, compute_3d_ticks_and_labels,
};
use plotato_core::scene3d::painter_3d::{Prim3dKind, Vector3dProfile, collect_sorted_3d_prims};
use plotato_core::{AxesSpec, Camera3D, DisplayRect, FigureSpec};
use plotato_layout::AxesLayout;
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use plotato_style::{Color, FontWeight, Theme};
use std::fmt::Write as _;

pub(crate) fn render_axes_3d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    clip_id: &str,
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    if ax.config.axis_on || ax.config.facecolor.is_some() {
        let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
        let _ = write!(
            out,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
            pb.x,
            pb.y,
            pb.width,
            pb.height,
            bg.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", bg.a);
        out.push_str("/>\n");
    }

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let frame = Frame3D::from_axes_spec(
        cam.clone(),
        DisplayRect::new(pb.x, pb.y, pb.width, pb.height),
        ax,
        al.x_bounds,
        al.y_bounds,
        z_bounds,
    );
    let oct = CubeOctant::from_camera(cam);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;

    if ax.config.axis_on {
        // 1. Back grid planes + faint grid lines
        let pane_fill = bg.lerp(theme.axes_edgecolor, 0.035);
        for face in oct.back_pane_quads() {
            let pts = face.map(|p| frame.project_pt(p));
            let _ = write!(
                out,
                "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
                pts[0][0],
                pts[0][1],
                pts[1][0],
                pts[1][1],
                pts[2][0],
                pts[2][1],
                pts[3][0],
                pts[3][1],
                pane_fill.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", pane_fill.a);
            out.push_str("/>\n");
        }

        let grid_alpha = theme.grid_alpha.max(0.08);
        let grid_lw = (theme.grid_linewidth * 0.85).max(0.45);
        let grid_col = theme.grid_color;
        let x_vals: Vec<f64> = al.x_ticks.major.iter().map(|t| t.value).collect();
        let y_vals: Vec<f64> = al.y_ticks.major.iter().map(|t| t.value).collect();
        let z_vals: Option<Vec<f64>> = al
            .z_ticks
            .as_ref()
            .map(|zt| zt.major.iter().map(|t| t.value).collect());
        for (a, b) in back_grid_segments(&frame, &oct, &x_vals, &y_vals, z_vals.as_deref()) {
            push_3d_line(out, &frame, a, b, grid_col, grid_lw, grid_alpha);
        }

        // 2. Wireframe bounding cube (9 back edges full + 3 front edges subtle)
        for (a, b) in oct.back_cube_edges() {
            push_3d_line(out, &frame, a, b, edge_col, edge_lw, edge_col.a);
        }
    }

    // 3. Collect and depth-sort all 3D series primitives.
    if crate::scene3d_layers::has_layer_series(ax) {
        crate::scene3d_layers::render_axes_3d_layers(out, spec, ax, al, cam, theme, clip_id)?;
    } else {
        let prims = collect_sorted_3d_prims(spec, ax, &frame, theme, &Vector3dProfile::SVG)?;
        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        for prim in &prims {
            match &prim.kind {
                Prim3dKind::Quad {
                    pts,
                    fill,
                    stroke,
                    alpha,
                } => {
                    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
                    out.push_str("<polygon points=\"");
                    push_svg_point_pair(out, pts[0][0], pts[0][1]);
                    out.push(' ');
                    push_svg_point_pair(out, pts[1][0], pts[1][1]);
                    out.push(' ');
                    push_svg_point_pair(out, pts[2][0], pts[2][1]);
                    out.push(' ');
                    push_svg_point_pair(out, pts[3][0], pts[3][1]);
                    out.push_str("\" fill=\"");
                    push_svg_rgb(out, *fill);
                    out.push('"');
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    if let Some((sc, sw)) = stroke {
                        let sa = (sc.a * alpha).clamp(0.0, 1.0);
                        out.push_str(" stroke=\"");
                        push_svg_rgb(out, *sc);
                        out.push_str("\" stroke-width=\"");
                        push_fixed2(out, *sw);
                        out.push_str("\" stroke-linejoin=\"round\"");
                        push_opacity_attr(out, "stroke-opacity", sa);
                    } else {
                        out.push_str(" stroke=\"none\"");
                    }
                    out.push_str("/>\n");
                }
                Prim3dKind::Tri {
                    pts,
                    fill,
                    stroke,
                    alpha,
                } => {
                    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
                    out.push_str("<polygon points=\"");
                    push_svg_point_pair(out, pts[0][0], pts[0][1]);
                    out.push(' ');
                    push_svg_point_pair(out, pts[1][0], pts[1][1]);
                    out.push(' ');
                    push_svg_point_pair(out, pts[2][0], pts[2][1]);
                    out.push_str("\" fill=\"");
                    push_svg_rgb(out, *fill);
                    out.push('"');
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    if let Some((sc, sw)) = stroke {
                        let sa = (sc.a * alpha).clamp(0.0, 1.0);
                        out.push_str(" stroke=\"");
                        push_svg_rgb(out, *sc);
                        out.push_str("\" stroke-width=\"");
                        push_fixed2(out, *sw);
                        out.push_str("\" stroke-linejoin=\"round\"");
                        push_opacity_attr(out, "stroke-opacity", sa);
                    } else {
                        out.push_str(" stroke=\"none\"");
                    }
                    out.push_str("/>\n");
                }
                Prim3dKind::Line {
                    p0,
                    p1,
                    color,
                    width,
                    alpha,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                } => {
                    let sa = (color.a * alpha).clamp(0.0, 1.0);
                    let is_dashed =
                        *linestyle != plotato_style::LineStyle::Solid || dash_pattern.is_some();
                    out.push_str("<line x1=\"");
                    push_fixed2(out, p0[0]);
                    out.push_str("\" y1=\"");
                    push_fixed2(out, p0[1]);
                    out.push_str("\" x2=\"");
                    push_fixed2(out, p1[0]);
                    out.push_str("\" y2=\"");
                    push_fixed2(out, p1[1]);
                    out.push_str("\" stroke=\"");
                    push_svg_rgb(out, *color);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, *width);
                    out.push_str(if is_dashed {
                        "\" stroke-linecap=\"butt\""
                    } else {
                        "\" stroke-linecap=\"round\""
                    });
                    push_opacity_attr(out, "stroke-opacity", sa);
                    if is_dashed {
                        push_custom_dash_attr(
                            out,
                            *linestyle,
                            *width,
                            dash_pattern.as_deref(),
                            *dash_offset,
                        );
                    }
                    out.push_str("/>\n");
                }
                Prim3dKind::Point {
                    p,
                    radius,
                    color,
                    stroke,
                    alpha,
                } => {
                    let fa = (color.a * alpha).clamp(0.0, 1.0);
                    out.push_str("<circle cx=\"");
                    push_fixed2(out, p[0]);
                    out.push_str("\" cy=\"");
                    push_fixed2(out, p[1]);
                    out.push_str("\" r=\"");
                    push_fixed2(out, *radius);
                    out.push_str("\" fill=\"");
                    push_svg_rgb(out, *color);
                    out.push('"');
                    push_opacity_attr(out, "fill-opacity", fa);
                    if let Some((sc, sw)) = stroke {
                        out.push_str(" stroke=\"");
                        push_svg_rgb(out, *sc);
                        out.push_str("\" stroke-width=\"");
                        push_fixed2(out, *sw);
                        out.push('"');
                        push_opacity_attr(out, "stroke-opacity", sc.a.clamp(0.0, 1.0));
                    }
                    out.push_str("/>\n");
                }
            }
        }
        out.push_str("</g>\n");
    }

    if ax.config.axis_on {
        // 4. Subtle front wireframe edges so bounding volume reads cleanly
        for (a, b) in oct.front_cube_edges() {
            push_3d_line(out, &frame, a, b, edge_col, edge_lw * 0.7, 0.35);
        }

        // 5. Tick marks, tick labels, and X/Y/Z axis labels along 3D cube edges
        let x_ticks: Vec<(f64, &str)> = al
            .x_ticks
            .major
            .iter()
            .map(|t| (t.value, t.label.as_str()))
            .collect();
        let y_ticks: Vec<(f64, &str)> = al
            .y_ticks
            .major
            .iter()
            .map(|t| (t.value, t.label.as_str()))
            .collect();
        let z_ticks: Option<Vec<(f64, &str)>> = al.z_ticks.as_ref().map(|zt| {
            zt.major
                .iter()
                .map(|t| (t.value, t.label.as_str()))
                .collect()
        });
        let ticks_layout = compute_3d_ticks_and_labels(
            &frame,
            &oct,
            &TickLabelInputs {
                x_ticks: &x_ticks,
                show_x: al.show_x_ticklabels,
                y_ticks: &y_ticks,
                show_y: al.show_y_ticklabels,
                z_ticks: z_ticks.as_deref(),
                xlabel: ax.config.xlabel.as_deref(),
                ylabel: ax.config.ylabel.as_deref(),
                zlabel: ax.config.zlabel.as_deref(),
            },
            theme,
        );
        let tick_lw = theme.tick_major_width;
        let tick_col = theme.tick_color;
        for (mark, lbl) in &ticks_layout.ticks {
            let _ = writeln!(
                out,
                "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_lw:.2}\"/>",
                mark.a[0],
                mark.a[1],
                mark.b[0],
                mark.b[1],
                tick_col.to_svg_rgb()
            );
            push_text(
                out,
                &lbl.text,
                (lbl.x_pt, lbl.y_pt),
                SvgTextStyle::plain(
                    lbl.font_size_pt,
                    FontWeight::Normal,
                    lbl.color,
                    lbl.align,
                    lbl.rotation_deg,
                ),
            );
        }
        for lbl in [
            ticks_layout.x_axis_label.as_ref(),
            ticks_layout.y_axis_label.as_ref(),
            ticks_layout.z_axis_label.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            push_text(
                out,
                &lbl.text,
                (lbl.x_pt, lbl.y_pt),
                SvgTextStyle::plain(
                    lbl.font_size_pt,
                    FontWeight::Normal,
                    lbl.color,
                    lbl.align,
                    lbl.rotation_deg,
                ),
            );
        }
    }

    Ok(())
}

fn push_3d_line(
    out: &mut String,
    frame: &Frame3D,
    a: Vec3,
    b: Vec3,
    color: Color,
    width: f64,
    alpha: f32,
) {
    let pa = frame.project_pt(a);
    let pb = frame.project_pt(b);
    let _ = write!(
        out,
        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"",
        pa[0],
        pa[1],
        pb[0],
        pb[1],
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", alpha);
    out.push_str("/>\n");
}
