use crate::SvgError;
use crate::geo::{GeoRenderOptions, globe_disc_rect, render_axes_geo, render_axes_globe_3d};
use crate::hatch::{HatchRegistry, resolve_hatch, resolve_hatch_color};
use crate::polar::{PolarMapper, render_axes_polar};
use crate::scene3d::render_axes_3d;
use crate::series2d::render_series_2d;
use crate::util::{
    DataMapper2D, push_dash_attr, push_opacity_attr, push_positioned_text,
    push_positioned_text_halo, push_text, text_anchor_str,
};
use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, PatchSpec, ScaleKind, SeriesSpec, Side, TickLoc,
    TwinKind, compute_ticks,
};
use plotato_geo::{GeoProjection, WcsGridOverlay, WcsSpec, project_lonlat, project_lonlat_shifted};
use plotato_layout::{
    AxesLayout, Rect, TwinAxisLayout, resolve_spine_coord, resolve_x_tick_label_sides,
    resolve_x_tick_sides, resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, SpineVisibility, TextAlign, TextVAlign, Theme,
    TickDirection, clip_arrow_tail_to_text_bbox_styled_for_mode, estimate_text_size,
};
use std::f64::consts::{FRAC_PI_4, TAU};
use std::fmt::Write as _;

pub fn render_axes(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let clip_id = format!("clip-ax-{}", al.axes_id);
    render_axes_with_clip(out, spec, ax, al, theme, &clip_id, false, hatches)
}

#[allow(clippy::too_many_arguments)]
pub fn render_axes_with_clip(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    is_inset: bool,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            render_axes_2d(
                out,
                spec,
                ax,
                al,
                theme,
                clip_id,
                is_inset,
                &series_order,
                hatches,
            )?;
        }
        AxesProjection::ThreeD(cam) => {
            render_axes_3d(out, spec, ax, al, cam, theme, clip_id)?;
        }
        AxesProjection::Polar => {
            render_axes_polar(out, spec, ax, al, theme, clip_id, &series_order, hatches)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            show_borders,
            show_rivers,
            ocean_color,
            land_color,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
        } => {
            let geo_opts = GeoRenderOptions {
                projection: *projection,
                show_coastlines: *show_coastlines,
                show_graticules: *show_graticules,
                show_borders: *show_borders,
                show_rivers: *show_rivers,
                ocean_color: *ocean_color,
                land_color: *land_color,
                center_lon: *center_lon,
                lonlim: *lonlim,
                latlim: *latlim,
                boundinglat: *boundinglat,
                lon_step: *lon_step,
                lat_step: *lat_step,
                show_labels: *show_labels,
                show_lon_labels: *show_lon_labels,
                show_lat_labels: *show_lat_labels,
                dms: *dms,
                show_lakes: *show_lakes,
                round_boundary: *round_boundary,
                show_minor_graticules: *show_minor_graticules,
                coast_color: *coast_color,
                border_color: *border_color,
                river_color: *river_color,
                lake_color: *lake_color,
                show_innerborders: *show_innerborders,
                innerborders_color: *innerborders_color,
            };
            render_axes_geo(out, spec, ax, al, &geo_opts, theme, clip_id, &series_order)?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            show_borders,
            show_rivers,
            ocean_color,
            land_color,
        } => {
            render_axes_globe_3d(
                out,
                spec,
                ax,
                al,
                camera,
                *show_coastlines,
                *show_graticules,
                *show_borders,
                *show_rivers,
                *ocean_color,
                *land_color,
                theme,
                clip_id,
                &series_order,
            )?;
        }
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            render_axes_taylor(
                out,
                spec,
                ax,
                al,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
                theme,
                clip_id,
                &series_order,
                hatches,
            )?;
        }
    }

    // Annotations
    render_annotations(out, ax, al, theme);

    // Positioned text elements from LayoutResult (outer labels first, inner titles/abc last on top)
    let pb = al.plot_box;
    let is_inside_plot = |t: &plotato_layout::PositionedText| -> bool {
        t.x >= pb.x && t.x <= pb.right() && t.y >= pb.y && t.y <= pb.bottom()
    };
    let push_styled_text = |out: &mut String,
                            t: &plotato_layout::PositionedText,
                            border: bool,
                            bbox: bool| {
        if t.text.is_empty() {
            return;
        }
        if bbox {
            let font_stack = theme.font_family_stack();
            let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
                &t.text,
                t.font_size,
                t.weight == FontWeight::Bold,
                false,
                plotato_style::DEFAULT_LINESPACING,
                font_stack.as_ref(),
                crate::util::active_svg_text_mode().into(),
            );
            let pad_x = 3.0;
            let pad_y = 1.8;
            let bx = match t.align {
                TextAlign::Left => t.x - pad_x,
                TextAlign::Center => t.x - 0.5 * tw - pad_x,
                TextAlign::Right => t.x - tw - pad_x,
            };
            let by = t.y - 0.5 * th - pad_y;
            let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
            let _ = writeln!(
                out,
                "<rect x=\"{bx:.2}\" y=\"{by:.2}\" width=\"{:.2}\" height=\"{:.2}\" rx=\"1.5\" fill=\"{}\" fill-opacity=\"0.92\" stroke=\"{}\" stroke-width=\"0.5\"/>",
                tw + 2.0 * pad_x,
                th + 2.0 * pad_y,
                bg.to_svg_rgb(),
                theme.axes_edgecolor.to_svg_rgb(),
            );
        }
        if border {
            let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
            push_positioned_text_halo(out, t, bg, 2.5);
        } else {
            push_positioned_text(out, t);
        }
    };
    if let Some(xlabel) = &al.xlabel {
        push_positioned_text(out, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned_text(out, ylabel);
    }
    // Outer titles and outer abc first
    if let Some(title) = &al.title
        && !is_inside_plot(title)
    {
        push_styled_text(out, title, al.title_border, al.title_bbox);
    }
    for t in &al.extra_titles {
        if !is_inside_plot(t) {
            push_styled_text(out, t, al.title_border, al.title_bbox);
        }
    }
    if let Some(abc) = &al.abc_label
        && !is_inside_plot(abc)
    {
        push_styled_text(out, abc, al.abc_border, al.abc_bbox);
    }
    // Inner titles and inner abc drawn LAST so they sit cleanly above all series & annotations
    if let Some(title) = &al.title
        && is_inside_plot(title)
    {
        push_styled_text(out, title, al.title_border || !al.title_bbox, al.title_bbox);
    }
    for t in &al.extra_titles {
        if is_inside_plot(t) {
            push_styled_text(out, t, al.title_border || !al.title_bbox, al.title_bbox);
        }
    }
    if let Some(abc) = &al.abc_label
        && is_inside_plot(abc)
    {
        push_styled_text(out, abc, true, al.abc_bbox);
    }

    // Attached panels rendered recursively alongside their host axes
    for (p_idx, (panel_spec, panel_layout)) in ax.panels.iter().zip(al.panels.iter()).enumerate() {
        let panel_clip = format!("{clip_id}-p{p_idx}");
        render_axes_with_clip(
            out,
            spec,
            &panel_spec.axes,
            &panel_layout.axes,
            theme,
            &panel_clip,
            false,
            hatches,
        )?;
    }

    // Inset zoom indicators, connectors, and recursive inset axes
    for (i_idx, (inset_spec, inset_layout)) in ax.insets.iter().zip(al.insets.iter()).enumerate() {
        let ind_col = inset_spec.indicator_color;
        let ind_lw = inset_spec
            .indicator_linewidth
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.9);
        let ind_fc = inset_spec.indicator_facecolor.filter(|fc| fc.a > 0.0);
        if let Some(ind) = inset_layout.indicator_rect {
            if ind_fc.is_some() || ind_col.a > 0.0 {
                let _ = write!(
                    out,
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    ind.x, ind.y, ind.width, ind.height
                );
                if let Some(fc) = ind_fc {
                    let _ = write!(out, " fill=\"{}\"", fc.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fc.a);
                } else {
                    out.push_str(" fill=\"none\"");
                }
                if ind_col.a > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{ind_lw:.2}\"",
                        ind_col.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", ind_col.a);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            }
        }
        if ind_col.a > 0.0 {
            for &(p0, p1) in &inset_layout.connectors {
                let _ = write!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{ind_lw:.2}\"",
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    ind_col.to_svg_rgb()
                );
                if inset_spec.indicator_dashed {
                    out.push_str(" stroke-dasharray=\"2.50,2.00\"");
                }
                push_opacity_attr(out, "stroke-opacity", ind_col.a);
                out.push_str("/>\n");
            }
        }
        let inset_clip = format!("{clip_id}-i{i_idx}");
        render_axes_with_clip(
            out,
            spec,
            &inset_spec.axes,
            &inset_layout.axes,
            theme,
            &inset_clip,
            true,
            hatches,
        )?;
    }

    Ok(())
}

fn render_annotations(out: &mut String, ax: &AxesSpec, al: &AxesLayout, theme: &Theme) {
    render_axes_annotations_with_transform(
        out,
        ax,
        al,
        al.x_bounds,
        al.y_bounds,
        &ax.config.xscale,
        &ax.config.yscale,
        ax.config.invert_x,
        ax.config.invert_y,
        theme,
    );
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_axes_annotations_with_transform(
            out,
            tx,
            al,
            al.x_bounds,
            tl.bounds,
            &ax.config.xscale,
            &tx.config.yscale,
            ax.config.invert_x,
            tx.config.invert_y,
            theme,
        );
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_axes_annotations_with_transform(
            out,
            ty,
            al,
            tl.bounds,
            al.y_bounds,
            &ty.config.xscale,
            &ax.config.yscale,
            ty.config.invert_x,
            ax.config.invert_y,
            theme,
        );
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => {
                render_axes_annotations_with_transform(
                    out,
                    twin,
                    al,
                    al.x_bounds,
                    tl.bounds,
                    &ax.config.xscale,
                    &twin.config.yscale,
                    ax.config.invert_x,
                    twin.config.invert_y,
                    theme,
                );
            }
            TwinKind::TwinY => {
                render_axes_annotations_with_transform(
                    out,
                    twin,
                    al,
                    tl.bounds,
                    al.y_bounds,
                    &twin.config.xscale,
                    &ax.config.yscale,
                    twin.config.invert_x,
                    ax.config.invert_y,
                    theme,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_axes_annotations_with_transform(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    invert_x: bool,
    invert_y: bool,
    theme: &Theme,
) {
    if ax.annotations.is_empty() {
        return;
    }
    let cart_mapper = DataMapper2D {
        plot_box: al.plot_box,
        x_bounds,
        y_bounds,
        xscale,
        yscale,
        invert_x,
        invert_y,
        color_norm: &ax.config.color_norm,
    };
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
            render_single_annotation(out, ann, px, py, theme);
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

    let font_stack = theme.font_family_stack();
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

    if crate::util::svg_has_rich_mathtext(&ann.text) {
        let halo = ann
            .border_color
            .filter(|bc| bc.a > 0.0 && ann.border_width > 0.0)
            .map(|bc| (bc, ann.border_width));
        crate::util::push_rich_mathtext_svg_with_pivot_styled(
            out,
            &ann.text,
            px,
            cy,
            px,
            py,
            fs,
            ann.font_weight,
            ann.italic,
            col,
            ann.align,
            rot,
            ann.linespacing,
            halo,
            font_stack.as_ref(),
        );
    } else if crate::util::svg_text_needs_chunk_isolation(&ann.text) {
        let halo = ann
            .border_color
            .filter(|bc| bc.a > 0.0 && ann.border_width > 0.0)
            .map(|bc| (bc, ann.border_width));
        crate::util::push_chunk_isolated_text_with_pivot_styled(
            out,
            &ann.text,
            px,
            cy,
            px,
            py,
            fs,
            ann.font_weight,
            ann.italic,
            col,
            ann.align,
            rot,
            ann.linespacing,
            halo,
            font_stack.as_ref(),
        );
    } else if let Some(bc) = ann.border_color
        && ann.border_width > 0.0
        && bc.a > 0.0
    {
        let anchor = text_anchor_str(ann.align);
        let _ = write!(
            out,
            "<text x=\"{px:.2}\" y=\"{cy:.2}\" font-size=\"{fs:.2}\""
        );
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
            " text-anchor=\"{anchor}\" dominant-baseline=\"central\" paint-order=\"stroke\" stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linejoin=\"round\"",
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
        let _ = write!(
            out,
            "<text x=\"{px:.2}\" y=\"{cy:.2}\" font-size=\"{fs:.2}\""
        );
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
            " text-anchor=\"{anchor}\" dominant-baseline=\"central\""
        );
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
        crate::util::push_text_styled(
            out,
            &ann.text,
            px,
            cy,
            fs,
            ann.font_weight,
            ann.italic,
            col,
            ann.align,
            rot,
        );
    }
}

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

#[allow(clippy::too_many_arguments)]
fn render_axes_2d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    is_inset: bool,
    series_order: &[usize],
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    let pie_only = is_pie_only(ax);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };

    // 1. Axes background rect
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

    if pie_only {
        for &idx in series_order {
            render_series_2d(
                out,
                spec,
                &ax.series[idx],
                &mapper,
                theme,
                ax.config.hatch,
                hatches,
            )?;
        }
        return Ok(());
    }

    // 2. Subtle major & minor grid lines behind data (skipped for WCS, which draws curved celestial grid on top)
    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
    let show_grid_x = !is_wcs && ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = !is_wcs && ax.config.grid_y.unwrap_or(theme.axes_grid);
    let show_minor_grid_x = !is_wcs && al.grid_minor_x;
    let show_minor_grid_y = !is_wcs && al.grid_minor_y;
    let eff_grid_ls_base = al
        .grid_linestyle
        .or(ax.config.grid_linestyle)
        .unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = al
        .grid_linewidth
        .or(ax.config.grid_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = al
        .grid_alpha
        .or(ax.config.grid_alpha)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = al
        .grid_linestyle_x
        .or(ax.config.grid_linestyle_x)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_x = al
        .grid_linewidth_x
        .or(ax.config.grid_linewidth_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x_val = al
        .grid_alpha_x
        .or(ax.config.grid_alpha_x)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = al
        .grid_color_x
        .or(ax.config.grid_color_x)
        .unwrap_or(eff_grid_color_base);

    let grid_ls_y = al
        .grid_linestyle_y
        .or(ax.config.grid_linestyle_y)
        .unwrap_or(eff_grid_ls_base);
    let grid_lw_y = al
        .grid_linewidth_y
        .or(ax.config.grid_linewidth_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y_val = al
        .grid_alpha_y
        .or(ax.config.grid_alpha_y)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = al
        .grid_color_y
        .or(ax.config.grid_color_y)
        .unwrap_or(eff_grid_color_base);

    let draw_any_x_grid = (show_grid_x || show_minor_grid_x)
        && grid_ls_x != LineStyle::None
        && grid_alpha_x_val > 0.0
        && grid_lw_x > 0.0;
    let draw_any_y_grid = (show_grid_y || show_minor_grid_y)
        && grid_ls_y != LineStyle::None
        && grid_alpha_y_val > 0.0
        && grid_lw_y > 0.0;
    if draw_any_x_grid || draw_any_y_grid {
        let grid_alpha_x = (grid_color_x.a * grid_alpha_x_val).clamp(0.0, 1.0);
        let grid_col_x = grid_color_x.to_svg_rgb();
        let minor_alpha_x = (grid_alpha_x * 0.45).clamp(0.0, 1.0);
        let minor_lw_x = (grid_lw_x * 0.75).max(0.25);

        let grid_alpha_y = (grid_color_y.a * grid_alpha_y_val).clamp(0.0, 1.0);
        let grid_col_y = grid_color_y.to_svg_rgb();
        let minor_alpha_y = (grid_alpha_y * 0.45).clamp(0.0, 1.0);
        let minor_lw_y = (grid_lw_y * 0.75).max(0.25);

        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        if draw_any_x_grid && show_minor_grid_x && minor_alpha_x > 0.0 {
            for &mv in &al.x_ticks.minor {
                let px = mapper.map_x(mv);
                if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                    let _ = write!(
                        out,
                        "<line x1=\"{px:.2}\" y1=\"{:.2}\" x2=\"{px:.2}\" y2=\"{:.2}\" stroke=\"{grid_col_x}\" stroke-width=\"{minor_lw_x:.2}\"",
                        pb.y,
                        pb.bottom()
                    );
                    push_opacity_attr(out, "stroke-opacity", minor_alpha_x);
                    push_dash_attr(out, grid_ls_x, minor_lw_x);
                    out.push_str("/>\n");
                }
            }
        }
        if draw_any_y_grid && show_minor_grid_y && minor_alpha_y > 0.0 {
            for &mv in &al.y_ticks.minor {
                let py = mapper.map_y(mv);
                if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{py:.2}\" x2=\"{:.2}\" y2=\"{py:.2}\" stroke=\"{grid_col_y}\" stroke-width=\"{minor_lw_y:.2}\"",
                        pb.x,
                        pb.right()
                    );
                    push_opacity_attr(out, "stroke-opacity", minor_alpha_y);
                    push_dash_attr(out, grid_ls_y, minor_lw_y);
                    out.push_str("/>\n");
                }
            }
        }
        if draw_any_x_grid && show_grid_x {
            for t in &al.x_ticks.major {
                let px = mapper.map_x(t.value);
                if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                    let _ = write!(
                        out,
                        "<line x1=\"{px:.2}\" y1=\"{:.2}\" x2=\"{px:.2}\" y2=\"{:.2}\" stroke=\"{grid_col_x}\" stroke-width=\"{grid_lw_x:.2}\"",
                        pb.y,
                        pb.bottom()
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha_x);
                    push_dash_attr(out, grid_ls_x, grid_lw_x);
                    out.push_str("/>\n");
                }
            }
        }
        if draw_any_y_grid && show_grid_y {
            for t in &al.y_ticks.major {
                let py = mapper.map_y(t.value);
                if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{py:.2}\" x2=\"{:.2}\" y2=\"{py:.2}\" stroke=\"{grid_col_y}\" stroke-width=\"{grid_lw_y:.2}\"",
                        pb.x,
                        pb.right()
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha_y);
                    push_dash_attr(out, grid_ls_y, grid_lw_y);
                    out.push_str("/>\n");
                }
            }
        }
        out.push_str("</g>\n");
    }

    // 3. Host series + patches + twin_x/twin_y/extra_twins series inside host plot_box clipPath
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
    let has_extra_twins = !ax.extra_twins.is_empty() && !al.extra_twins.is_empty();
    if !ax.series.is_empty()
        || !ax.patches.is_empty()
        || has_twin_x
        || has_twin_y
        || has_extra_twins
    {
        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        render_interleaved_series_and_patches(
            out,
            spec,
            ax,
            series_order,
            &mapper,
            theme,
            hatches,
        )?;

        if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: al.x_bounds,
                y_bounds: tx_layout.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
                color_norm: &tx.config.color_norm,
            };
            render_axes_series_and_patches(out, spec, tx, &twin_mapper, theme, hatches)?;
        }
        if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ty_layout.bounds,
                y_bounds: al.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
                color_norm: &ty.config.color_norm,
            };
            render_axes_series_and_patches(out, spec, ty, &twin_mapper, theme, hatches)?;
        }
        for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
            let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
            let twin_mapper = match kind {
                TwinKind::TwinX => DataMapper2D {
                    plot_box: pb,
                    x_bounds: al.x_bounds,
                    y_bounds: tl.bounds,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                    color_norm: &twin.config.color_norm,
                },
                TwinKind::TwinY => DataMapper2D {
                    plot_box: pb,
                    x_bounds: tl.bounds,
                    y_bounds: al.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                    color_norm: &twin.config.color_norm,
                },
            };
            render_axes_series_and_patches(out, spec, twin, &twin_mapper, theme, hatches)?;
        }
        out.push_str("</g>\n");
    }

    // 3b. Curved vector celestial graticule, frame overlays, beam, and scalebar for native FITS WCS axes
    if let AxesProjection::Wcs(wcs) = &ax.projection {
        render_wcs_overlays(out, ax, al, wcs, &mapper, theme, clip_id);
    }

    // 4. Clean UltraPlot spines (honoring spine bounds, zero/center spine loc, insets, and twins)
    let default_spines = if is_inset {
        SpineVisibility {
            left: true,
            right: true,
            top: true,
            bottom: true,
        }
    } else {
        theme.axes_spines
    };
    let spines = ax.config.spines.unwrap_or(default_spines);
    let twin_x_on_default_right = has_twin_x
        && al.twin_x.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Right) == Side::Right
                && tl
                    .spine_pos_pt
                    .is_none_or(|p| (p - pb.right()).abs() <= 1e-6)
        });
    let twin_y_on_default_top = has_twin_y
        && al.twin_y.as_deref().is_some_and(|tl| {
            tl.side.unwrap_or(Side::Top) == Side::Top
                && tl.spine_pos_pt.is_none_or(|p| (p - pb.y).abs() <= 1e-6)
        });
    let draw_right = spines.right
        || (twin_x_on_default_right
            && ax
                .twin_x
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.right)
                .unwrap_or(true));
    let draw_top = spines.top
        || (twin_y_on_default_top
            && ax
                .twin_y
                .as_deref()
                .and_then(|t| t.config.spines)
                .map(|s| s.top)
                .unwrap_or(true));

    let x_sb = al.spine_x_bounds.or(ax.config.x_bounds);
    let y_sb = al.spine_y_bounds.or(ax.config.y_bounds);
    let (sx0, sx1) = if let Some((bx0, bx1)) = x_sb {
        let mx0 = mapper.map_x(bx0);
        let mx1 = mapper.map_x(bx1);
        if mx0.is_finite() && mx1.is_finite() {
            (
                mx0.min(mx1).clamp(pb.x, pb.right()),
                mx0.max(mx1).clamp(pb.x, pb.right()),
            )
        } else {
            (pb.x, pb.right())
        }
    } else {
        (pb.x, pb.right())
    };
    let (sy0, sy1) = if let Some((by0, by1)) = y_sb {
        let my0 = mapper.map_y(by0);
        let my1 = mapper.map_y(by1);
        if my0.is_finite() && my1.is_finite() {
            (
                my0.min(my1).clamp(pb.y, pb.bottom()),
                my0.max(my1).clamp(pb.y, pb.bottom()),
            )
        } else {
            (pb.y, pb.bottom())
        }
    } else {
        (pb.y, pb.bottom())
    };

    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = mapper.map_y(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = mapper.map_x(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let edge_col = theme.axes_edgecolor;
    let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
    let raw_spine_lw = al
        .spine_linewidth
        .or(ax.config.spine_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.axes_linewidth);
    let resolve_side_lw = |side_ov: Option<f64>| -> f64 {
        let raw = side_ov
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(raw_spine_lw);
        if raw.is_finite() && raw > 0.0 {
            raw.min(max_spine_lw)
        } else {
            0.0
        }
    };
    let lw_left = resolve_side_lw(al.spine_lw_left.or(ax.config.spine_lw_left));
    let lw_right = resolve_side_lw(al.spine_lw_right.or(ax.config.spine_lw_right));
    let lw_bottom = resolve_side_lw(al.spine_lw_bottom.or(ax.config.spine_lw_bottom));
    let lw_top = resolve_side_lw(al.spine_lw_top.or(ax.config.spine_lw_top));
    let all_spines_col = if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
        ax.config.x_color
    } else {
        None
    };
    let x_edge_col = ax.config.x_color.unwrap_or(edge_col);
    let y_edge_col = ax.config.y_color.unwrap_or(edge_col);
    let x_tick_col = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_col = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_minor_tick_col = ax.config.tick_minor_color_x.unwrap_or(x_tick_col);
    let y_minor_tick_col = ax.config.tick_minor_color_y.unwrap_or(y_tick_col);
    let x_tick_label_col = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let y_tick_label_col = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let y_on_right = al.y_tick_loc == Some(Side::Right);

    let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let left_spine_x = if has_left_offset {
        resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
    } else if y_spine_centered {
        y_spine_x
    } else {
        pb.x
    };
    let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);
    let bottom_spine_y = if has_bottom_offset {
        resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
    } else if x_spine_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);

    {
        let left_c = ax.config.spine_color_left.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if y_on_right { edge_col } else { y_edge_col })
        });
        let right_c = ax.config.spine_color_right.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if y_on_right { y_edge_col } else { edge_col })
        });
        let bottom_c = ax.config.spine_color_bottom.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if x_on_top { edge_col } else { x_edge_col })
        });
        let top_c = ax.config.spine_color_top.unwrap_or_else(|| {
            all_spines_col.unwrap_or(if x_on_top { x_edge_col } else { edge_col })
        });
        if sy1 > sy0 && lw_left > 0.0 {
            if y_spine_centered && !has_left_offset {
                let c = ax.config.spine_color_left.unwrap_or(y_edge_col);
                if spines.left && c.a > 0.0 {
                    push_spine_line(out, y_spine_x, sy0, y_spine_x, sy1, c, lw_left);
                }
            } else if spines.left && left_c.a > 0.0 {
                push_spine_line(out, left_spine_x, sy0, left_spine_x, sy1, left_c, lw_left);
            }
        }
        if sx1 > sx0 {
            if lw_bottom > 0.0 {
                if x_spine_centered && !has_bottom_offset {
                    let c = ax.config.spine_color_bottom.unwrap_or(x_edge_col);
                    if spines.bottom && c.a > 0.0 {
                        push_spine_line(out, sx0, x_spine_y, sx1, x_spine_y, c, lw_bottom);
                    }
                } else if spines.bottom && bottom_c.a > 0.0 {
                    push_spine_line(
                        out,
                        sx0,
                        bottom_spine_y,
                        sx1,
                        bottom_spine_y,
                        bottom_c,
                        lw_bottom,
                    );
                }
            }
            if draw_top && lw_top > 0.0 && top_c.a > 0.0 {
                push_spine_line(out, sx0, top_spine_y, sx1, top_spine_y, top_c, lw_top);
            }
        }
        if sy1 > sy0 && draw_right && lw_right > 0.0 && right_c.a > 0.0 {
            push_spine_line(
                out,
                right_spine_x,
                sy0,
                right_spine_x,
                sy1,
                right_c,
                lw_right,
            );
        }
    }

    // 5. Major & minor ticks + tick labels (honoring tick_dir_x/y, tick_label_size_x/y, x/y_tick_loc, tick_rotation_y, x/y_spine_loc, xtick/ytick len & width)
    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = al.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = al.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        al.xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        al.ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = al
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = al
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let x_major_px: Vec<f64> = al
        .x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x(t.value))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_major_py: Vec<f64> = al
        .y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y(t.value))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_px, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_py, pb.height);
    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = al.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = al.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if al.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if al.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let x_minor_px: Vec<f64> = al
        .x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x(v))
        .filter(|px| px.is_finite() && *px >= sx0 - 0.5 && *px <= sx1 + 0.5)
        .collect();
    let y_minor_py: Vec<f64> = al
        .y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y(v))
        .filter(|py| py.is_finite() && *py >= sy0 - 0.5 && *py <= sy1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_px, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_py, pb.height);
    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_w_x_font = al.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = al.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        al.show_x_ticklabels,
        al.x_tick_loc,
        al.xtick_loc,
        al.xtick_label_loc,
    );
    let x_bot_y = if al.x_tick_loc.is_none() && x_spine_centered && !has_bottom_offset {
        x_spine_y
    } else {
        bottom_spine_y
    };
    let x_top_y = top_spine_y;

    // X major ticks
    for t in &al.x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < sx0 - 0.5 || px > sx1 + 0.5 {
            continue;
        }
        if major_len_x > 0.0 && major_w_x > 0.0 {
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, major_len_x, dir_x, true);
                push_tick_line(out, px, y1, px, y2, x_tick_col, major_w_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, major_len_x, dir_x, false);
                push_tick_line(out, px, y1, px, y2, x_tick_col, major_w_x);
            }
        }

        if (x_lbls_bot || x_lbls_top) && !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, tick_bold_x);
            let rot = al.tick_rotation_x;
            let cos_t = rot.to_radians().cos().abs();
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let ay = x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                push_text(
                    out,
                    &t.label,
                    px,
                    ay,
                    tick_fs_x,
                    tick_w_x_font,
                    x_tick_label_col,
                    aln,
                    rot,
                );
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let ay = x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                push_text(
                    out,
                    &t.label,
                    px,
                    ay,
                    tick_fs_x,
                    tick_w_x_font,
                    x_tick_label_col,
                    aln,
                    rot,
                );
            }
        }
    }

    // X minor ticks
    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && (x_ticks_bot || x_ticks_top)
    {
        for &mv in &al.x_ticks.minor {
            let px = mapper.map_x(mv);
            if !px.is_finite() || px < sx0 - 0.5 || px > sx1 + 0.5 {
                continue;
            }
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, minor_len_x, dir_x, true);
                push_tick_line(out, px, y1, px, y2, x_minor_tick_col, minor_w_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, minor_len_x, dir_x, false);
                push_tick_line(out, px, y1, px, y2, x_minor_tick_col, minor_w_x);
            }
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(al.y_tick_loc, al.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        al.show_y_ticklabels,
        al.y_tick_loc,
        al.ytick_loc,
        al.ytick_label_loc,
    );
    let y_left_x = if al.y_tick_loc.is_none() && y_spine_centered && !has_left_offset {
        y_spine_x
    } else {
        left_spine_x
    };
    let y_right_x = right_spine_x;

    // Y major ticks
    for t in &al.y_ticks.major {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < sy0 - 0.5 || py > sy1 + 0.5 {
            continue;
        }
        if major_len_y > 0.0 && major_w_y > 0.0 {
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, major_len_y, dir_y, false);
                push_tick_line(out, x1, py, x2, py, y_tick_col, major_w_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, major_len_y, dir_y, true);
                push_tick_line(out, x1, py, x2, py, y_tick_col, major_w_y);
            }
        }

        if (y_lbls_left || y_lbls_right) && !t.label.is_empty() {
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                push_text(
                    out,
                    &t.label,
                    y_left_x - out_off - theme.tick_major_pad,
                    py,
                    tick_fs_y,
                    tick_w_y_font,
                    y_tick_label_col,
                    TextAlign::Right,
                    al.tick_rotation_y,
                );
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                push_text(
                    out,
                    &t.label,
                    y_right_x + out_off + theme.tick_major_pad,
                    py,
                    tick_fs_y,
                    tick_w_y_font,
                    y_tick_label_col,
                    TextAlign::Left,
                    al.tick_rotation_y,
                );
            }
        }
    }

    // Y minor ticks
    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && (y_ticks_left || y_ticks_right)
    {
        for &mv in &al.y_ticks.minor {
            let py = mapper.map_y(mv);
            if !py.is_finite() || py < sy0 - 0.5 || py > sy1 + 0.5 {
                continue;
            }
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, minor_len_y, dir_y, false);
                push_tick_line(out, x1, py, x2, py, y_minor_tick_col, minor_w_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, minor_len_y, dir_y, true);
                push_tick_line(out, x1, py, x2, py, y_minor_tick_col, minor_w_y);
            }
        }
    }

    // 6. Twin-X, Twin-Y, and extra_twins spines, ticks, tick labels & axis labels
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_twin_chrome(
            out,
            ax,
            al,
            tx,
            tx_layout,
            TwinKind::TwinX,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
        );
    }

    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_twin_chrome(
            out,
            ax,
            al,
            ty,
            ty_layout,
            TwinKind::TwinY,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
        );
    }

    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        render_twin_chrome(
            out,
            ax,
            al,
            twin,
            tl,
            kind,
            theme,
            spines.left,
            draw_right,
            draw_top,
            spines.bottom,
        );
    }

    // 8. Secondary axes (spines if hidden, outward ticks, tick labels, and positioned label)
    if !al.secondary_axes.is_empty() {
        render_secondary_axes(
            out,
            ax,
            al,
            &mapper,
            theme,
            spines.left,
            spines.bottom,
            draw_top,
            draw_right,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_twin_chrome(
    out: &mut String,
    host_ax: &AxesSpec,
    al: &AxesLayout,
    twin: &AxesSpec,
    tl: &TwinAxisLayout,
    kind: TwinKind,
    theme: &Theme,
    host_left_drawn: bool,
    host_right_drawn: bool,
    host_top_drawn: bool,
    host_bottom_drawn: bool,
) {
    let pb = al.plot_box;
    match kind {
        TwinKind::TwinX => {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: al.x_bounds,
                y_bounds: tl.bounds,
                xscale: &host_ax.config.xscale,
                yscale: &twin.config.yscale,
                invert_x: host_ax.config.invert_x,
                invert_y: twin.config.invert_y,
                color_norm: &twin.config.color_norm,
            };
            let side = tl.side.unwrap_or(Side::Right);
            let is_left = side == Side::Left;
            let default_x = if is_left { pb.x } else { pb.right() };
            let spine_x = tl
                .spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord(pb, side, &twin.config.spine_offsets));
            let is_offset = (spine_x - default_x).abs() > 1e-6;
            let draw_spine = twin
                .config
                .spines
                .map(|s| if is_left { s.left } else { s.right })
                .unwrap_or(true);
            let host_drew_same = if is_left {
                host_left_drawn
            } else {
                host_right_drawn
            };
            let side_spine_ov = if is_left {
                twin.config.spine_color_left
            } else {
                twin.config.spine_color_right
            };
            let spine_col = side_spine_ov
                .or(twin.config.y_color)
                .unwrap_or(theme.axes_edgecolor);
            if draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || twin.config.y_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0
            {
                push_spine_line(
                    out,
                    spine_x,
                    pb.y,
                    spine_x,
                    pb.bottom(),
                    spine_col,
                    theme.axes_linewidth,
                );
            }
            let tick_col = twin
                .config
                .tick_color_y
                .or(twin.config.y_color)
                .unwrap_or(theme.tick_color);
            let minor_tick_col = twin.config.tick_minor_color_y.unwrap_or(tick_col);
            let tick_label_col = twin
                .config
                .tick_label_color_y
                .or(twin.config.y_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = twin.config.tick_dir_y.unwrap_or(theme.tick_direction);
            let major_len = twin
                .config
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = twin
                .config
                .ytick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len =
                if let Some(v) = twin.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
                    v.max(0.0)
                } else if twin.config.ytick_len_pt.is_some() {
                    major_len * 0.6
                } else {
                    theme.tick_minor_size
                };
            let minor_w = if twin.config.ytick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = twin
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let positive_outward = !is_left;
            for t in &tl.ticks.major {
                let py = twin_mapper.map_y(t.value);
                if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                    continue;
                }
                if major_len > 0.0 && major_w > 0.0 {
                    let (x1, x2) = tick_endpoints(spine_x, major_len, tick_dir, positive_outward);
                    push_tick_line(out, x1, py, x2, py, tick_col, major_w);
                }
                if !t.label.is_empty() {
                    let (label_x, align) = if is_left {
                        (spine_x - tick_out - theme.tick_major_pad, TextAlign::Right)
                    } else {
                        (spine_x + tick_out + theme.tick_major_pad, TextAlign::Left)
                    };
                    push_text(
                        out,
                        &t.label,
                        label_x,
                        py,
                        tick_fs,
                        FontWeight::Normal,
                        tick_label_col,
                        align,
                        twin.config.tick_rotation_y,
                    );
                }
            }
            if twin
                .config
                .minor_ticks_y
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
            {
                for &mv in &tl.ticks.minor {
                    let py = twin_mapper.map_y(mv);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) = tick_endpoints(spine_x, minor_len, tick_dir, positive_outward);
                    push_tick_line(out, x1, py, x2, py, minor_tick_col, minor_w);
                }
            }
            if let Some(lbl) = &tl.label {
                push_positioned_text(out, lbl);
            }
        }
        TwinKind::TwinY => {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: tl.bounds,
                y_bounds: al.y_bounds,
                xscale: &twin.config.xscale,
                yscale: &host_ax.config.yscale,
                invert_x: twin.config.invert_x,
                invert_y: host_ax.config.invert_y,
                color_norm: &twin.config.color_norm,
            };
            let side = tl.side.unwrap_or(Side::Top);
            let is_bottom = side == Side::Bottom;
            let default_y = if is_bottom { pb.bottom() } else { pb.y };
            let spine_y = tl
                .spine_pos_pt
                .unwrap_or_else(|| resolve_spine_coord(pb, side, &twin.config.spine_offsets));
            let is_offset = (spine_y - default_y).abs() > 1e-6;
            let draw_spine = twin
                .config
                .spines
                .map(|s| if is_bottom { s.bottom } else { s.top })
                .unwrap_or(true);
            let host_drew_same = if is_bottom {
                host_bottom_drawn
            } else {
                host_top_drawn
            };
            let side_spine_ov = if is_bottom {
                twin.config.spine_color_bottom
            } else {
                twin.config.spine_color_top
            };
            let spine_col = side_spine_ov
                .or(twin.config.x_color)
                .unwrap_or(theme.axes_edgecolor);
            if draw_spine
                && (is_offset
                    || side_spine_ov.is_some()
                    || twin.config.x_color.is_some()
                    || !host_drew_same)
                && theme.axes_linewidth > 0.0
                && spine_col.a > 0.0
            {
                push_spine_line(
                    out,
                    pb.x,
                    spine_y,
                    pb.right(),
                    spine_y,
                    spine_col,
                    theme.axes_linewidth,
                );
            }
            let tick_col = twin
                .config
                .tick_color_x
                .or(twin.config.x_color)
                .unwrap_or(theme.tick_color);
            let minor_tick_col = twin.config.tick_minor_color_x.unwrap_or(tick_col);
            let tick_label_col = twin
                .config
                .tick_label_color_x
                .or(twin.config.x_color)
                .unwrap_or(theme.tick_color);
            let tick_dir = twin.config.tick_dir_x.unwrap_or(theme.tick_direction);
            let major_len = twin
                .config
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size);
            let major_w = twin
                .config
                .xtick_width_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_width);
            let minor_len =
                if let Some(v) = twin.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
                    v.max(0.0)
                } else if twin.config.xtick_len_pt.is_some() {
                    major_len * 0.6
                } else {
                    theme.tick_minor_size
                };
            let minor_w = if twin.config.xtick_width_pt.is_some() {
                (major_w * 0.75).max(0.25)
            } else {
                theme.tick_minor_width
            };
            let tick_out = match tick_dir {
                TickDirection::Out | TickDirection::InOut => major_len,
                TickDirection::In => 0.0,
            };
            let tick_fs = twin
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let positive_outward = is_bottom;
            for t in &tl.ticks.major {
                let px = twin_mapper.map_x(t.value);
                if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                    continue;
                }
                if major_len > 0.0 && major_w > 0.0 {
                    let (y1, y2) = tick_endpoints(spine_y, major_len, tick_dir, positive_outward);
                    push_tick_line(out, px, y1, px, y2, tick_col, major_w);
                }
                if !t.label.is_empty() {
                    let (_, th) = estimate_text_size(&t.label, tick_fs, false);
                    let anchor_y = if is_bottom {
                        spine_y + tick_out + theme.tick_major_pad + 0.5 * th
                    } else {
                        spine_y - tick_out - theme.tick_major_pad - 0.5 * th
                    };
                    push_text(
                        out,
                        &t.label,
                        px,
                        anchor_y,
                        tick_fs,
                        FontWeight::Normal,
                        tick_label_col,
                        TextAlign::Center,
                        twin.config.tick_rotation_x,
                    );
                }
            }
            if twin
                .config
                .minor_ticks_x
                .unwrap_or(theme.tick_minor_visible)
                && minor_len > 0.0
                && minor_w > 0.0
            {
                for &mv in &tl.ticks.minor {
                    let px = twin_mapper.map_x(mv);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) = tick_endpoints(spine_y, minor_len, tick_dir, positive_outward);
                    push_tick_line(out, px, y1, px, y2, minor_tick_col, minor_w);
                }
            }
            if let Some(lbl) = &tl.label {
                push_positioned_text(out, lbl);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_secondary_axes(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    host_left_drawn: bool,
    host_bottom_drawn: bool,
    host_top_drawn: bool,
    host_right_drawn: bool,
) {
    let pb = al.plot_box;
    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;

    let mut top_off = if let Some(ty) = al.twin_y.as_deref() {
        let ts = if !ty.ticks.major.is_empty() {
            let max_h = ty
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_out + theme.tick_major_pad + max_h
        } else {
            0.0
        };
        let ls = ty
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut right_off = if let Some(tx) = al.twin_x.as_deref() {
        let ts = if !tx.ticks.major.is_empty() {
            let max_w = tx
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_out + theme.tick_major_pad + max_w
        } else {
            0.0
        };
        let ls = tx
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut bottom_off = if let Some(lbl) = &al.xlabel {
        let (_, lh) = estimate_text_size(&lbl.text, lbl.font_size, false);
        (lbl.y + 0.5 * lh - pb.bottom()).max(0.0)
    } else if al.show_x_ticklabels && !al.x_ticks.major.is_empty() {
        let rot_rad = ax.config.tick_rotation_x.to_radians();
        let sin_t = rot_rad.sin().abs();
        let cos_t = rot_rad.cos().abs();
        let max_h = al
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_out + theme.tick_major_pad + max_h
    } else if !al.x_ticks.major.is_empty() {
        tick_out
    } else {
        0.0
    };

    let mut left_off = if let Some(lbl) = &al.ylabel {
        let (lw, lh) = estimate_text_size(&lbl.text, lbl.font_size, false);
        let (sr, cr) = lbl.rotation_deg.to_radians().sin_cos();
        let ext_x = lw * cr.abs() + lh * sr.abs();
        (pb.x - (lbl.x - 0.5 * ext_x)).max(0.0)
    } else if al.show_y_ticklabels && !al.y_ticks.major.is_empty() {
        let max_w = al
            .y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_out + theme.tick_major_pad + max_w
    } else if !al.y_ticks.major.is_empty() {
        tick_out
    } else {
        0.0
    };

    for sec in &al.secondary_axes {
        let sec_tick_space = if !sec.ticks.is_empty() {
            match sec.side {
                Side::Top | Side::Bottom => {
                    let max_h = sec
                        .ticks
                        .iter()
                        .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                        .fold(0.0_f64, f64::max);
                    tick_out + theme.tick_major_pad + max_h
                }
                Side::Left | Side::Right => {
                    let max_w = sec
                        .ticks
                        .iter()
                        .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                        .fold(0.0_f64, f64::max);
                    tick_out + theme.tick_major_pad + max_w
                }
            }
        } else {
            0.0
        };
        let sec_label_space = sec
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);

        match sec.side {
            Side::Top => {
                let spine_y = pb.y - top_off;
                if (top_off > 1e-6 || !host_top_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    push_spine_line(out, pb.x, spine_y, pb.right(), spine_y, edge_col, edge_lw);
                }
                for (val, lbl) in &sec.ticks {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(spine_y, theme.tick_major_size, theme.tick_direction, false);
                    push_tick_line(
                        out,
                        px,
                        y1,
                        px,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    if !lbl.is_empty() {
                        let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                        let anchor_y = spine_y - tick_out - theme.tick_major_pad - 0.5 * th;
                        push_text(
                            out,
                            lbl,
                            px,
                            anchor_y,
                            theme.tick_label_size,
                            FontWeight::Normal,
                            theme.tick_color,
                            TextAlign::Center,
                            0.0,
                        );
                    }
                }
                top_off += sec_tick_space + sec_label_space;
            }
            Side::Bottom => {
                let spine_y = pb.bottom() + bottom_off;
                if (bottom_off > 1e-6 || !host_bottom_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    push_spine_line(out, pb.x, spine_y, pb.right(), spine_y, edge_col, edge_lw);
                }
                for (val, lbl) in &sec.ticks {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(spine_y, theme.tick_major_size, theme.tick_direction, true);
                    push_tick_line(
                        out,
                        px,
                        y1,
                        px,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    if !lbl.is_empty() {
                        let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                        let anchor_y = spine_y + tick_out + theme.tick_major_pad + 0.5 * th;
                        push_text(
                            out,
                            lbl,
                            px,
                            anchor_y,
                            theme.tick_label_size,
                            FontWeight::Normal,
                            theme.tick_color,
                            TextAlign::Center,
                            0.0,
                        );
                    }
                }
                bottom_off += sec_tick_space + sec_label_space;
            }
            Side::Right => {
                let spine_x = pb.right() + right_off;
                if (right_off > 1e-6 || !host_right_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    push_spine_line(out, spine_x, pb.y, spine_x, pb.bottom(), edge_col, edge_lw);
                }
                for (val, lbl) in &sec.ticks {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(spine_x, theme.tick_major_size, theme.tick_direction, true);
                    push_tick_line(
                        out,
                        x1,
                        py,
                        x2,
                        py,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    if !lbl.is_empty() {
                        let label_x = spine_x + tick_out + theme.tick_major_pad;
                        push_text(
                            out,
                            lbl,
                            label_x,
                            py,
                            theme.tick_label_size,
                            FontWeight::Normal,
                            theme.tick_color,
                            TextAlign::Left,
                            0.0,
                        );
                    }
                }
                right_off += sec_tick_space + sec_label_space;
            }
            Side::Left => {
                let spine_x = pb.x - left_off;
                if (left_off > 1e-6 || !host_left_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    push_spine_line(out, spine_x, pb.y, spine_x, pb.bottom(), edge_col, edge_lw);
                }
                for (val, lbl) in &sec.ticks {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(spine_x, theme.tick_major_size, theme.tick_direction, false);
                    push_tick_line(
                        out,
                        x1,
                        py,
                        x2,
                        py,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    if !lbl.is_empty() {
                        let label_x = spine_x - tick_out - theme.tick_major_pad;
                        push_text(
                            out,
                            lbl,
                            label_x,
                            py,
                            theme.tick_label_size,
                            FontWeight::Normal,
                            theme.tick_color,
                            TextAlign::Right,
                            0.0,
                        );
                    }
                }
                left_off += sec_tick_space + sec_label_space;
            }
        }

        if let Some(lbl) = &sec.label {
            push_positioned_text(out, lbl);
        }
    }
}

fn render_interleaved_series_and_patches(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    series_order: &[usize],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();
    if max_bg_raster_z.is_some() {
        render_span_reference_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    } else {
        render_reference_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    }

    let has_explicit_z_patch = ax.patches.iter().any(|p| p.zorder().is_some());
    if max_bg_raster_z.is_some() || has_explicit_z_patch {
        let mut items: Vec<(i32, u8, usize)> =
            Vec::with_capacity(series_order.len() + ax.patches.len());
        for &idx in series_order {
            items.push((series_zorder(&ax.series[idx]), 1, idx));
        }
        for (pidx, patch) in ax.patches.iter().enumerate() {
            if let Some(z) = patch.zorder() {
                let kind = if patch.is_reference() { 0 } else { 3 };
                items.push((z, kind, pidx));
            } else if let Some(bg_z) = max_bg_raster_z
                && matches!(patch, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
            {
                items.push((bg_z, 2, pidx));
            }
        }
        items.sort_by_key(|&(z, kind, _)| (z, kind));
        for (_, kind, idx) in items {
            match kind {
                1 => {
                    render_series_2d(
                        out,
                        spec,
                        &ax.series[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    )?;
                }
                0 | 2 => {
                    render_single_ref_patch(
                        out,
                        &ax.patches[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    );
                }
                _ => {
                    render_single_shape_patch(
                        out,
                        &ax.patches[idx],
                        mapper,
                        theme,
                        ax.config.hatch,
                        hatches,
                    );
                }
            }
        }
    } else {
        for &idx in series_order {
            render_series_2d(
                out,
                spec,
                &ax.series[idx],
                mapper,
                theme,
                ax.config.hatch,
                hatches,
            )?;
        }
    }

    render_shape_patches(out, &ax.patches, mapper, theme, ax.config.hatch, hatches);
    Ok(())
}

fn render_axes_series_and_patches(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    render_interleaved_series_and_patches(out, spec, ax, &order, mapper, theme, hatches)
}

#[inline]
fn is_bg_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

fn render_span_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if matches!(
            patch,
            PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
        ) {
            render_single_ref_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        match patch {
            PatchSpec::HSpan { zorder: None, .. }
            | PatchSpec::VSpan { zorder: None, .. }
            | PatchSpec::HLine { zorder: None, .. }
            | PatchSpec::VLine { zorder: None, .. } => {
                render_single_ref_patch(out, patch, mapper, theme, ax_hatch, hatches);
            }
            _ => {}
        }
    }
}

fn render_single_ref_patch(
    out: &mut String,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    let pb = mapper.plot_box;
    match patch {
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
            let y0 = mapper.map_y(*ymin);
            let y1 = mapper.map_y(*ymax);
            let x0 = pb.x + xmin_frac * pb.width;
            let x1 = pb.x + xmax_frac * pb.width;
            if y0.is_finite() && y1.is_finite() && x0.is_finite() && x1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                emit_patch_rect(
                    out,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *color,
                    eff_ec,
                    lw,
                    *alpha,
                    resolve_hatch(*hatch, ax_hatch),
                    theme,
                    hatches,
                );
            }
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
            let x0 = mapper.map_x(*xmin);
            let x1 = mapper.map_x(*xmax);
            let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
            let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
            if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                let lw = linewidth.unwrap_or(theme.patch_linewidth);
                let eff_ec = if lw > 0.0 { *edgecolor } else { None };
                emit_patch_rect(
                    out,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *color,
                    eff_ec,
                    lw,
                    *alpha,
                    resolve_hatch(*hatch, ax_hatch),
                    theme,
                    hatches,
                );
            }
        }
        PatchSpec::HLine { .. } | PatchSpec::VLine { .. } => {
            render_single_ref_line(out, patch, mapper);
        }
        _ => {}
    }
}

fn render_single_ref_line(out: &mut String, patch: &PatchSpec, mapper: &DataMapper2D<'_>) {
    let pb = mapper.plot_box;
    match patch {
        PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let py = mapper.map_y(*y);
            let x0 = pb.x + xmin_frac * pb.width;
            let x1 = pb.x + xmax_frac * pb.width;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if py.is_finite()
                && x0.is_finite()
                && x1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let _ = write!(
                    out,
                    "<line x1=\"{x0:.2}\" y1=\"{py:.2}\" x2=\"{x1:.2}\" y2=\"{py:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
        }
        PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let px = mapper.map_x(*x);
            let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
            let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if px.is_finite()
                && y0.is_finite()
                && y1.is_finite()
                && *linestyle != LineStyle::None
                && *linewidth > 0.0
                && sa > 0.0
            {
                let _ = write!(
                    out,
                    "<line x1=\"{px:.2}\" y1=\"{y0:.2}\" x2=\"{px:.2}\" y2=\"{y1:.2}\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
        }
        _ => {}
    }
}

fn render_shape_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    for patch in patches {
        if patch.zorder().is_none() && !patch.is_reference() {
            render_single_shape_patch(out, patch, mapper, theme, ax_hatch, hatches);
        }
    }
}

fn render_single_shape_patch(
    out: &mut String,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) {
    match patch {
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
            if let (Some((x0, y0)), Some((x1, y1))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(*x + *width, *y + *height),
            ) {
                emit_patch_rect(
                    out,
                    x0.min(x1),
                    y0.min(y1),
                    (x1 - x0).abs(),
                    (y1 - y0).abs(),
                    *facecolor,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    resolve_hatch(*hatch, ax_hatch),
                    theme,
                    hatches,
                );
            }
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
            if let (Some((px, py)), Some((rx_pt, _)), Some((_, ry_pt))) = (
                mapper.map_point(*cx, *cy),
                mapper.map_point(*cx + *radius, *cy),
                mapper.map_point(*cx, *cy + *radius),
            ) {
                let rx = (rx_pt - px).abs();
                let ry = (ry_pt - py).abs();
                if rx > 0.0 && ry > 0.0 {
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                    let eff_hatch = resolve_hatch(*hatch, ax_hatch);
                    let hatch_col = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                    let hatch_id = hatches.register(eff_hatch, hatch_col, *alpha);
                    let is_circle = (rx - ry).abs() < 0.05;

                    let write_shape_tag = |buf: &mut String| {
                        if is_circle {
                            let _ =
                                write!(buf, "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{rx:.2}\"");
                        } else {
                            let _ = write!(
                                buf,
                                "<ellipse cx=\"{px:.2}\" cy=\"{py:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\""
                            );
                        }
                    };

                    if let Some(pat_id) = hatch_id.as_deref() {
                        if fill_alpha > 0.0 {
                            write_shape_tag(out);
                            let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                            push_opacity_attr(out, "fill-opacity", fill_alpha);
                            out.push_str(" stroke=\"none\"/>\n");
                        }
                        write_shape_tag(out);
                        let _ = write!(out, " fill=\"url(#{pat_id})\"");
                        if let Some(ec) = edgecolor
                            && *edgewidth > 0.0
                        {
                            let sa = (ec.a * alpha).clamp(0.0, 1.0);
                            if sa > 0.0 {
                                let _ = write!(
                                    out,
                                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                                    ec.to_svg_rgb()
                                );
                                push_opacity_attr(out, "stroke-opacity", sa);
                            }
                        }
                        out.push_str("/>\n");
                    } else {
                        write_shape_tag(out);
                        if fill_alpha > 0.0 {
                            let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                            push_opacity_attr(out, "fill-opacity", fill_alpha);
                        } else {
                            out.push_str(" fill=\"none\"");
                        }
                        if let Some(ec) = edgecolor
                            && *edgewidth > 0.0
                        {
                            let sa = (ec.a * alpha).clamp(0.0, 1.0);
                            if sa > 0.0 {
                                let _ = write!(
                                    out,
                                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                                    ec.to_svg_rgb()
                                );
                                push_opacity_attr(out, "stroke-opacity", sa);
                            }
                        }
                        out.push_str("/>\n");
                    }
                }
            }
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
            let mapped: Vec<(f64, f64)> = points
                .iter()
                .filter_map(|&[px, py]| mapper.map_point(px, py))
                .collect();
            if mapped.len() >= 3 {
                let mut pts_attr = String::new();
                for (idx, &(mx, my)) in mapped.iter().enumerate() {
                    if idx > 0 {
                        pts_attr.push(' ');
                    }
                    let _ = write!(pts_attr, "{mx:.2},{my:.2}");
                }
                let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
                let eff_hatch = resolve_hatch(*hatch, ax_hatch);
                let hatch_col = resolve_hatch_color(*facecolor, fill_alpha, *edgecolor, theme);
                let hatch_id = hatches.register(eff_hatch, hatch_col, *alpha);

                if let Some(pat_id) = hatch_id.as_deref() {
                    if fill_alpha > 0.0 {
                        let _ = write!(
                            out,
                            "<polygon points=\"{pts_attr}\" fill=\"{}\"",
                            facecolor.to_svg_rgb()
                        );
                        push_opacity_attr(out, "fill-opacity", fill_alpha);
                        out.push_str(" stroke=\"none\"/>\n");
                    }
                    let _ = write!(
                        out,
                        "<polygon points=\"{pts_attr}\" fill=\"url(#{pat_id})\""
                    );
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let _ = write!(
                                out,
                                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                                ec.to_svg_rgb()
                            );
                            push_opacity_attr(out, "stroke-opacity", sa);
                        }
                    }
                    out.push_str("/>\n");
                } else {
                    let _ = write!(out, "<polygon points=\"{pts_attr}\"");
                    if fill_alpha > 0.0 {
                        let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                        push_opacity_attr(out, "fill-opacity", fill_alpha);
                    } else {
                        out.push_str(" fill=\"none\"");
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let sa = (ec.a * alpha).clamp(0.0, 1.0);
                        if sa > 0.0 {
                            let _ = write!(
                                out,
                                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                                ec.to_svg_rgb()
                            );
                            push_opacity_attr(out, "stroke-opacity", sa);
                        }
                    }
                    out.push_str("/>\n");
                }
            }
        }
        PatchSpec::Arrow {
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
        } => {
            if let (Some((tx, ty)), Some((sx, sy))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(xytext[0], xytext[1]),
            ) {
                let dx = tx - sx;
                let dy = ty - sy;
                let len = dx.hypot(dy);
                let has_shaft = *linewidth > 0.0;
                let lw = linewidth.max(0.6);
                if len > 1e-3 && len.is_finite() && color.a > 0.0 {
                    let ux = dx / len;
                    let uy = dy / len;
                    let perp_x = -uy;
                    let perp_y = ux;
                    let hl = if has_shaft {
                        head_length.max(2.0).min(len * 0.7)
                    } else {
                        head_length.max(2.0)
                    };
                    let hw = 0.5 * head_width.max(1.5);
                    let shaft_x = tx - ux * hl;
                    let shaft_y = ty - uy * hl;

                    let (mut csx, mut csy) = (sx, sy);
                    if has_shaft
                        && let Some(ctext) = clip_text
                            .as_deref()
                            .or(text.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        let eff_ha = clip_ha.unwrap_or_else(|| {
                            if clip_text.is_none() {
                                if dx > 2.0 {
                                    TextAlign::Right
                                } else if dx < -2.0 {
                                    TextAlign::Left
                                } else {
                                    TextAlign::Center
                                }
                            } else {
                                TextAlign::Left
                            }
                        });
                        let eff_va = clip_va.unwrap_or(TextVAlign::Center);
                        let eff_pad = clip_pad_pt.map(|p| p + 1.5).unwrap_or(2.5);
                        let font_stack = theme.font_family_stack();
                        let (nx, ny) = clip_arrow_tail_to_text_bbox_styled_for_mode(
                            sx,
                            sy,
                            tx,
                            ty,
                            ctext,
                            font_size.unwrap_or(theme.font_size),
                            *clip_bold,
                            *clip_italic,
                            *clip_linespacing,
                            clip_rotation_deg.unwrap_or(0.0),
                            eff_ha,
                            eff_va,
                            eff_pad,
                            font_stack.as_ref(),
                            crate::util::active_svg_text_mode().into(),
                        );
                        let max_move = (len - hl).max(0.0);
                        if (nx - sx).hypot(ny - sy) < max_move {
                            csx = nx;
                            csy = ny;
                        } else {
                            csx = shaft_x;
                            csy = shaft_y;
                        }
                    }

                    if has_shaft && (shaft_x - csx).hypot(shaft_y - csy) > 0.25 {
                        let _ = write!(
                            out,
                            "<line x1=\"{csx:.2}\" y1=\"{csy:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
                            color.to_svg_rgb()
                        );
                        push_opacity_attr(out, "stroke-opacity", color.a);
                        out.push_str("/>\n");
                    }

                    let bx1 = shaft_x + perp_x * hw;
                    let by1 = shaft_y + perp_y * hw;
                    let bx2 = shaft_x - perp_x * hw;
                    let by2 = shaft_y - perp_y * hw;
                    let _ = write!(
                        out,
                        "<polygon points=\"{tx:.2},{ty:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "fill-opacity", color.a);
                    out.push_str("/>\n");
                }

                if let Some(lbl) = text.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    let align = if dx > 2.0 {
                        TextAlign::Right
                    } else if dx < -2.0 {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };
                    let (ox, oy) = if len > 1e-3 {
                        (-2.5 * dx / len, -2.5 * dy / len)
                    } else {
                        (0.0, 0.0)
                    };
                    push_text(
                        out,
                        lbl,
                        sx + ox,
                        sy + oy,
                        font_size.unwrap_or(theme.font_size),
                        FontWeight::Normal,
                        *color,
                        align,
                        0.0,
                    );
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_patch_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(facecolor, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    if let Some(pat_id) = hatch_id.as_deref() {
        if fill_alpha > 0.0 {
            let _ = write!(
                out,
                "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{}\"",
                facecolor.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(
            out,
            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"url(#{pat_id})\""
        );
        if let Some(ec) = edgecolor
            && edgewidth > 0.0
        {
            let sa = (ec.a * alpha).clamp(0.0, 1.0);
            if sa > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                    ec.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
            }
        }
        out.push_str("/>\n");
        return;
    }

    let _ = write!(
        out,
        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\""
    );
    if fill_alpha > 0.0 {
        let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", fill_alpha);
    } else {
        out.push_str(" fill=\"none\"");
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let sa = (ec.a * alpha).clamp(0.0, 1.0);
        if sa > 0.0 {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", sa);
        }
    }
    out.push_str("/>\n");
}

fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

fn tick_endpoints(pos: f64, size: f64, dir: TickDirection, positive_outward: bool) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

fn push_spine_line(out: &mut String, x1: f64, y1: f64, x2: f64, y2: f64, color: Color, width: f64) {
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"square\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", color.a);
    out.push_str("/>\n");
}

fn push_tick_line(out: &mut String, x1: f64, y1: f64, x2: f64, y2: f64, color: Color, width: f64) {
    if width <= 0.0 || color.a <= 0.0 {
        return;
    }
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", color.a);
    out.push_str("/>\n");
}

fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

/// Compute the inner Cartesian `diagram_rect`, origin `(ox, oy)`, and `radius` in points
/// for a Taylor diagram inside `plot_box`, leaving room for std & outer correlation labels.
pub fn taylor_diagram_geometry(pb: Rect, quadrant: u8) -> (Rect, f64, f64, f64) {
    if quadrant == 2 {
        let pad_x = (pb.width * 0.05).clamp(10.0, 18.0);
        let pad_bottom = (pb.height * 0.07).clamp(10.0, 16.0);
        let pad_top = (pb.height * 0.07).clamp(10.0, 18.0);
        let radius = ((pb.width - 2.0 * pad_x) * 0.5)
            .min(pb.height - pad_top - pad_bottom)
            .max(12.0);
        let ox = pb.center_x();
        let avail_h = pb.height - pad_top - pad_bottom;
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - radius).max(0.0);
        let rect = Rect::new(ox - radius, oy - radius, 2.0 * radius, radius);
        (rect, ox, oy, radius)
    } else if quadrant >= 3 {
        let pad_x = (pb.width * 0.095).clamp(16.0, 26.0);
        let pad_y = (pb.height * 0.095).clamp(16.0, 26.0);
        let avail_w = pb.width - 2.0 * pad_x;
        let avail_h = pb.height - 2.0 * pad_y;
        let radius = (0.5 * avail_w.min(avail_h)).max(12.0);
        let ox = pb.center_x();
        let oy = pb.center_y();
        let rect = Rect::new(ox - radius, oy - radius, 2.0 * radius, 2.0 * radius);
        (rect, ox, oy, radius)
    } else {
        let pad_left = (pb.width * 0.095).clamp(18.0, 26.0);
        let pad_bottom = (pb.height * 0.065).clamp(12.0, 18.0);
        let pad_top = (pb.height * 0.055).clamp(10.0, 15.0);
        let pad_right = (pb.width * 0.095).clamp(18.0, 28.0);
        let avail_w = pb.width - pad_left - pad_right;
        let avail_h = pb.height - pad_top - pad_bottom;
        let radius = avail_w.min(avail_h).max(12.0);
        let ox = pb.x + pad_left + 0.5 * (avail_w - radius).max(0.0);
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - radius).max(0.0);
        let rect = Rect::new(ox, oy - radius, radius, radius);
        (rect, ox, oy, radius)
    }
}

/// Inner Cartesian `plot_box` used by Taylor diagram series and interactive tooltips.
pub fn taylor_diagram_rect(pb: Rect, quadrant: u8) -> Rect {
    taylor_diagram_geometry(pb, quadrant).0
}

fn format_corr_label(r: f64) -> String {
    if r.abs() < 1e-9 {
        "0.0".to_string()
    } else if (r * 10.0 - (r * 10.0).round()).abs() < 1e-6 {
        format!("{r:.1}")
    } else if (r * 100.0 - (r * 100.0).round()).abs() < 1e-6 {
        format!("{r:.2}")
    } else {
        let s = format!("{r:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn format_taylor_theta_tick(theta_rad: f64, corr_val: f64, theta_unit: Option<&str>) -> String {
    match theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("deg" | "degree" | "degrees") => {
            let deg = theta_rad.to_degrees();
            if (deg - deg.round()).abs() < 0.05 {
                format!("{}°", deg.round() as i64)
            } else {
                format!("{deg:.1}°")
            }
        }
        Some("rad" | "radian" | "radians") => {
            if theta_rad.abs() < 1e-6 {
                "0".to_string()
            } else {
                format!("{theta_rad:.2}")
            }
        }
        _ => format_corr_label(corr_val),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_axes_taylor(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&str>,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let q = quadrant.clamp(1, 4);
    let (diagram_rect, ox, oy, radius) = taylor_diagram_geometry(al.plot_box, q);
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| al.y_bounds.1.abs().max(al.x_bounds.1.abs()).max(1e-9));
    let x_bounds = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let y_bounds = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    let mapper = DataMapper2D {
        plot_box: diagram_rect,
        x_bounds,
        y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
        color_norm: &ax.config.color_norm,
    };

    let taylor_clip_id = format!("{clip_id}-taylor");
    let ox_r = ox + radius;
    let ox_l = ox - radius;
    let oy_t = oy - radius;
    let oy_b = oy + radius;

    let arc_closed_d = match q {
        2 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2} Z"
        ),
        3 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_b:.2} L {ox:.2} {oy:.2} Z"
        ),
        4 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_r:.2} {oy:.2} Z"
        ),
        _ => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} L {ox:.2} {oy:.2} Z"
        ),
    };
    let arc_stroke_d = match q {
        2 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2}"
        ),
        3 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_b:.2}"
        ),
        4 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_r:.2} {oy:.2} Z"
        ),
        _ => format!("M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2}"),
    };

    let _ = writeln!(
        out,
        "<defs><clipPath id=\"{taylor_clip_id}\"><path d=\"{arc_closed_d}\"/></clipPath></defs>"
    );

    // 1. Arc background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let _ = write!(
        out,
        "<path d=\"{arc_closed_d}\" fill=\"{}\"",
        bg.to_svg_rgb()
    );
    push_opacity_attr(out, "fill-opacity", bg.a);
    out.push_str("/>\n");

    // 2. Concentric std grid arcs, radial correlation spokes, and dashed RMSD arcs clipped to arc
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);
    let has_rmsd = show_rmsd && ref_std.is_some_and(|v| v.is_finite() && v > 0.0);
    const CORR_Q1: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    const CORR_Q2: &[f64] = &[
        -0.99, -0.95, -0.9, -0.8, -0.7, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95,
        0.99,
    ];
    let is_deg_or_rad = matches!(
        theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("deg" | "degree" | "degrees" | "rad" | "radian" | "radians")
    );
    let mut corr_samples: Vec<(f64, f64)> = Vec::new();
    if !corr_ticks.is_empty() {
        for &r in corr_ticks {
            if !r.is_finite() || !(-1.0..=1.0).contains(&r) {
                continue;
            }
            if q == 1 && r < -1e-9 {
                continue;
            }
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && (-1.0 + 1e-6..=1e-6).contains(&r) {
                corr_samples.push((TAU - theta, r));
            } else if q == 4 && r.abs() < 1.0 - 1e-6 {
                corr_samples.push((TAU - theta, r));
            }
        }
    } else if is_deg_or_rad {
        let degs: &[f64] = match q {
            1 => &[0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
            2 => &[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
            3 => &[
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0,
            ],
            _ => &[
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0,
            ],
        };
        for &deg in degs {
            let th = deg.to_radians();
            corr_samples.push((th, th.cos()));
        }
    } else {
        let base = if q == 1 { CORR_Q1 } else { CORR_Q2 };
        for &r in base {
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && r <= 1e-6 {
                corr_samples.push((TAU - theta, r));
            } else if q == 4 {
                corr_samples.push((TAU - theta, r));
            }
        }
    }

    let grid_visible = theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0;
    if (grid_visible && (show_rings || show_spokes)) || has_rmsd {
        let _ = writeln!(
            out,
            "<g class=\"taylor-grid\" clip-path=\"url(#{taylor_clip_id})\">"
        );
        if grid_visible {
            let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
            let grid_col = theme.grid_color.to_svg_rgb();
            let grid_lw = theme.grid_linewidth;

            if show_rings {
                for t in &al.y_ticks.major {
                    if !t.value.is_finite() || t.value <= 1e-9 || t.value >= smax - 1e-9 {
                        continue;
                    }
                    let r_px = (t.value / smax) * radius;
                    if r_px <= 1.0 {
                        continue;
                    }
                    let ring_d = match q {
                        2 => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2} A {r_px:.2} {r_px:.2} 0 0 0 {:.2} {oy:.2}",
                            ox + r_px,
                            oy - r_px,
                            ox - r_px
                        ),
                        3 => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2} A {r_px:.2} {r_px:.2} 0 0 0 {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2}",
                            ox + r_px,
                            oy - r_px,
                            ox - r_px,
                            oy + r_px
                        ),
                        4 => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 1 0 {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 1 0 {:.2} {oy:.2}",
                            ox + r_px,
                            ox - r_px,
                            ox + r_px
                        ),
                        _ => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2}",
                            ox + r_px,
                            oy - r_px
                        ),
                    };
                    let _ = write!(
                        out,
                        "<path d=\"{ring_d}\" fill=\"none\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }

            if show_spokes {
                for &(theta, _) in &corr_samples {
                    if q == 1 && (theta.cos().abs() < 1e-9 || theta.sin().abs() < 1e-9) {
                        continue;
                    }
                    let ex = ox + radius * theta.cos();
                    let ey = oy - radius * theta.sin();
                    let _ = write!(
                        out,
                        "<line x1=\"{ox:.2}\" y1=\"{oy:.2}\" x2=\"{ex:.2}\" y2=\"{ey:.2}\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }
        }

        if let Some(r_ref) = ref_std.filter(|v| show_rmsd && v.is_finite() && *v > 0.0) {
            let ref_px = ox + (r_ref / smax) * radius;
            let max_rmsd = if q >= 2 {
                smax + r_ref
            } else {
                smax.hypot(r_ref)
            };
            let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
            let rmsd_col = Color::from_hex("#2a7b76")
                .unwrap_or(theme.axes_edgecolor)
                .to_svg_rgb();
            let rmsd_lw = theme.grid_linewidth.max(0.70);
            for t in &rmsd_ticks.major {
                if !t.value.is_finite() || t.value <= 1e-9 {
                    continue;
                }
                let r_px = (t.value / smax) * radius;
                if r_px <= 1.0 {
                    continue;
                }
                let _ = write!(
                    out,
                    "<circle cx=\"{ref_px:.2}\" cy=\"{oy:.2}\" r=\"{r_px:.2}\" fill=\"none\" stroke=\"{rmsd_col}\" stroke-width=\"{rmsd_lw:.2}\" stroke-opacity=\"0.55\""
                );
                push_dash_attr(out, LineStyle::Dashed, rmsd_lw);
                out.push_str("/>\n");
            }
        }
        out.push_str("</g>\n");
    }

    // 3. Series & patches in Cartesian (x, y) space clipped to the arc
    if !ax.series.is_empty() || !ax.patches.is_empty() {
        let _ = writeln!(out, "<g clip-path=\"url(#{taylor_clip_id})\">");
        render_interleaved_series_and_patches(
            out,
            spec,
            ax,
            series_order,
            &mapper,
            theme,
            hatches,
        )?;
        out.push_str("</g>\n");
    }

    // 4. Outer arc border & straight spines
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        let _ = write!(
            out,
            "<path d=\"{arc_stroke_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
            edge_col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", edge_col.a);
        out.push_str("/>\n");
        match q {
            1 => {
                push_spine_line(out, ox, oy, ox, oy_t, edge_col, edge_lw);
                push_spine_line(out, ox, oy, ox_r, oy, edge_col, edge_lw);
            }
            2 => {
                push_spine_line(out, ox_l, oy, ox_r, oy, edge_col, edge_lw);
            }
            3 => {
                push_spine_line(out, ox, oy, ox_r, oy, edge_col, edge_lw);
                push_spine_line(out, ox, oy, ox, oy_b, edge_col, edge_lw);
            }
            _ => {
                push_spine_line(out, ox_l, oy, ox_r, oy, edge_col, edge_lw);
                push_spine_line(out, ox, oy_t, ox, oy_b, edge_col, edge_lw);
            }
        }
    }

    // 5. Outer correlation ticks & labels
    let tick_fs = (theme.tick_label_size * 0.92).max(6.0);
    for &(theta, r) in &corr_samples {
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let tx1 = ox + radius * cos_t;
        let ty1 = oy - radius * sin_t;
        let tx2 = ox + (radius + theme.tick_major_size) * cos_t;
        let ty2 = oy - (radius + theme.tick_major_size) * sin_t;
        push_tick_line(
            out,
            tx1,
            ty1,
            tx2,
            ty2,
            theme.tick_color,
            theme.tick_major_width,
        );

        let lbl = format_taylor_theta_tick(theta, r, theta_unit);
        let (_, th) = estimate_text_size(&lbl, tick_fs, false);
        let r_lbl = radius + theme.tick_major_size + theme.tick_major_pad + 1.5;
        let lx = ox + r_lbl * cos_t;
        let ly = oy - r_lbl * sin_t - sin_t * 0.35 * th;
        let align = if cos_t > 0.25 {
            TextAlign::Left
        } else if cos_t < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        push_text(
            out,
            &lbl,
            lx,
            ly,
            tick_fs,
            FontWeight::Normal,
            theme.tick_color,
            align,
            0.0,
        );
    }

    // 5b. Correlation arc title (corr_label) along the outer correlation arc
    if let Some(clbl) = corr_label.map(str::trim).filter(|s| !s.is_empty()) {
        if q == 1 {
            let r_title = radius + theme.tick_major_size + theme.tick_major_pad + tick_fs * 1.9;
            let lx = ox + r_title * FRAC_PI_4.cos();
            let ly = oy - r_title * FRAC_PI_4.sin();
            push_text(
                out,
                clbl,
                lx,
                ly,
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                45.0,
            );
        } else {
            let ly = (oy - radius - theme.tick_major_size - theme.tick_major_pad - tick_fs * 1.45)
                .max(al.outer_box.y + 4.0);
            push_text(
                out,
                clbl,
                ox,
                ly,
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                0.0,
            );
        }
    }

    // 6. Bottom & left std ticks and labels
    let left_x_bound = if q >= 2 { ox_l } else { ox };
    for t in &al.x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < left_x_bound - 0.5 || px > ox_r + 0.5 {
            continue;
        }
        if q == 3 && px < ox - 0.5 {
            continue;
        }
        let (y1, y2) = tick_endpoints(oy, theme.tick_major_size, theme.tick_direction, true);
        push_tick_line(
            out,
            px,
            y1,
            px,
            y2,
            theme.tick_color,
            theme.tick_major_width,
        );
        if !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let tick_out = match theme.tick_direction {
                TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
                TickDirection::In => 0.0,
            };
            push_text(
                out,
                &t.label,
                px,
                oy + tick_out + theme.tick_major_pad + 0.5 * th,
                theme.tick_label_size,
                FontWeight::Normal,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        }
    }

    if q == 1 || q == 3 {
        let top_y_bound = if q == 3 { oy } else { oy_t };
        let bot_y_bound = if q == 3 { oy_b } else { oy };
        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < top_y_bound - 0.5 || py > bot_y_bound + 0.5 {
                continue;
            }
            if q == 3 && (py - oy).abs() < 0.5 {
                continue;
            }
            let (x1, x2) = tick_endpoints(ox, theme.tick_major_size, theme.tick_direction, false);
            push_tick_line(
                out,
                x1,
                py,
                x2,
                py,
                theme.tick_color,
                theme.tick_major_width,
            );
            if !t.label.is_empty() {
                let tick_out = match theme.tick_direction {
                    TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
                    TickDirection::In => 0.0,
                };
                push_text(
                    out,
                    &t.label,
                    ox - tick_out - theme.tick_major_pad,
                    py,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Right,
                    0.0,
                );
            }
        }
    }

    Ok(())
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

fn render_wcs_overlays(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    wcs: &WcsSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    clip_id: &str,
) {
    let has_img = ax.series.iter().any(|s| {
        matches!(
            s,
            SeriesSpec::Image { .. } | SeriesSpec::GeoRaster { .. } | SeriesSpec::QuadMesh { .. }
        )
    });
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
            .unwrap_or_else(|| {
                if has_img {
                    Color::WHITE
                } else {
                    theme.grid_color
                }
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
            .unwrap_or_else(|| {
                if sb.frame || !has_img {
                    theme.axes_edgecolor
                } else {
                    Color::WHITE
                }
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
            bx + 0.5 * box_w,
            by + inner_pad + 0.5 * th,
            font_sz,
            FontWeight::Normal,
            col,
            TextAlign::Center,
            0.0,
        );
    }

    out.push_str("</g>\n");
}
