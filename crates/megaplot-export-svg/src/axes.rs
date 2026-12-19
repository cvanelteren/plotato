use crate::SvgError;
use crate::geo::{globe_disc_rect, render_axes_geo, render_axes_globe_3d};
use crate::polar::{PolarMapper, render_axes_polar};
use crate::scene3d::render_axes_3d;
use crate::series2d::render_series_2d;
use crate::util::{
    DataMapper2D, push_dash_attr, push_opacity_attr, push_positioned_text, push_text,
};
use megaplot_core::{AxesProjection, AxesSpec, PatchSpec, ScaleKind, SeriesSpec};
use megaplot_geo::{GeoProjection, project_lonlat};
use megaplot_layout::AxesLayout;
use megaplot_style::{
    Color, FontWeight, LineStyle, TextAlign, Theme, TickDirection, estimate_text_size,
};
use std::fmt::Write as _;

pub fn render_axes(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
) -> Result<(), SvgError> {
    let clip_id = format!("clip-ax-{}", al.axes_id);
    render_axes_with_clip(out, ax, al, theme, &clip_id)
}

pub fn render_axes_with_clip(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
) -> Result<(), SvgError> {
    let mut series_order: Vec<usize> = (0..ax.series.len()).collect();
    series_order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    match &ax.projection {
        AxesProjection::Cartesian2D => {
            render_axes_2d(out, ax, al, theme, clip_id, &series_order)?;
        }
        AxesProjection::ThreeD(cam) => {
            render_axes_3d(out, ax, al, cam, theme, clip_id)?;
        }
        AxesProjection::Polar => {
            render_axes_polar(out, ax, al, theme, clip_id, &series_order)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
        } => {
            render_axes_geo(
                out,
                ax,
                al,
                *projection,
                *show_coastlines,
                *show_graticules,
                *ocean_color,
                *land_color,
                theme,
                clip_id,
                &series_order,
            )?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
        } => {
            render_axes_globe_3d(
                out,
                ax,
                al,
                camera,
                *show_coastlines,
                *show_graticules,
                *ocean_color,
                *land_color,
                theme,
                clip_id,
                &series_order,
            )?;
        }
    }

    // Annotations
    render_annotations(out, ax, al, theme);

    // Positioned text elements from LayoutResult
    if let Some(title) = &al.title {
        push_positioned_text(out, title);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned_text(out, abc);
    }
    if let Some(xlabel) = &al.xlabel {
        push_positioned_text(out, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned_text(out, ylabel);
    }

    // Attached panels rendered recursively alongside their host axes
    for (p_idx, (panel_spec, panel_layout)) in ax.panels.iter().zip(al.panels.iter()).enumerate() {
        let panel_clip = format!("{clip_id}-p{p_idx}");
        render_axes_with_clip(out, &panel_spec.axes, &panel_layout.axes, theme, &panel_clip)?;
    }

    Ok(())
}

fn render_annotations(out: &mut String, ax: &AxesSpec, al: &AxesLayout, theme: &Theme) {
    render_axes_annotations_with_bounds(out, ax, al, al.x_bounds, al.y_bounds, theme);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        render_axes_annotations_with_bounds(out, tx, al, al.x_bounds, tl.bounds, theme);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        render_axes_annotations_with_bounds(out, ty, al, tl.bounds, al.y_bounds, theme);
    }
}

fn render_axes_annotations_with_bounds(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    theme: &Theme,
) {
    if ax.annotations.is_empty() {
        return;
    }
    let cart_mapper = DataMapper2D {
        plot_box: al.plot_box,
        x_bounds,
        y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };
    let polar_mapper = matches!(ax.projection, AxesProjection::Polar)
        .then(|| PolarMapper::from_layout(al));

    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            match &ax.projection {
                AxesProjection::Cartesian2D => cart_mapper.map_point(ann.x, ann.y),
                AxesProjection::ThreeD(_) => None,
                AxesProjection::Polar => polar_mapper
                    .as_ref()
                    .and_then(|pm| pm.map_point(ann.x, ann.y)),
                AxesProjection::Geo { projection, .. } => {
                    project_lonlat(ann.x, ann.y, *projection).and_then(|p| {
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
                    })
                }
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
            }
        };
        if let Some((px, py)) = pos {
            push_text(
                out,
                &ann.text,
                px,
                py,
                ann.font_size.unwrap_or(theme.font_size),
                FontWeight::Normal,
                ann.color.unwrap_or(theme.label_color),
                ann.align,
                0.0,
            );
        }
    }
}

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty() && ax.series.iter().all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

fn render_axes_2d(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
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
            render_series_2d(out, &ax.series[idx], &mapper, theme)?;
        }
        return Ok(());
    }

    // 2. Subtle grid lines behind data
    let show_grid_x = ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.grid_y.unwrap_or(theme.axes_grid);
    if (show_grid_x || show_grid_y)
        && theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0
    {
        let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
        let grid_col = theme.grid_color.to_svg_rgb();
        let grid_lw = theme.grid_linewidth;
        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        if show_grid_x {
            for t in &al.x_ticks.major {
                let px = mapper.map_x(t.value);
                if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                    let _ = write!(
                        out,
                        "<line x1=\"{px:.2}\" y1=\"{:.2}\" x2=\"{px:.2}\" y2=\"{:.2}\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\"",
                        pb.y,
                        pb.bottom()
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }
        }
        if show_grid_y {
            for t in &al.y_ticks.major {
                let py = mapper.map_y(t.value);
                if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{py:.2}\" x2=\"{:.2}\" y2=\"{py:.2}\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\"",
                        pb.x,
                        pb.right()
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }
        }
        out.push_str("</g>\n");
    }

    // 3. Host series + patches + twin_x/twin_y series inside host plot_box clipPath
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
    if !ax.series.is_empty() || !ax.patches.is_empty() || has_twin_x || has_twin_y {
        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        render_reference_patches(out, &ax.patches, &mapper, theme);
        for &idx in series_order {
            render_series_2d(out, &ax.series[idx], &mapper, theme)?;
        }
        render_shape_patches(out, &ax.patches, &mapper, theme);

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
            render_axes_series_and_patches(out, tx, &twin_mapper, theme)?;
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
            render_axes_series_and_patches(out, ty, &twin_mapper, theme)?;
        }
        out.push_str("</g>\n");
    }

    // 4. Clean UltraPlot spines (plus twin right/top spines when twin axes exist)
    let spines = ax.config.spines.unwrap_or(theme.axes_spines);
    let draw_right =
        spines.right || (has_twin_x && ax.twin_x.as_deref().and_then(|t| t.config.spines).map(|s| s.right).unwrap_or(true));
    let draw_top =
        spines.top || (has_twin_y && ax.twin_y.as_deref().and_then(|t| t.config.spines).map(|s| s.top).unwrap_or(true));

    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        if spines.left {
            push_spine_line(out, pb.x, pb.y, pb.x, pb.bottom(), edge_col, edge_lw);
        }
        if spines.bottom {
            push_spine_line(
                out,
                pb.x,
                pb.bottom(),
                pb.right(),
                pb.bottom(),
                edge_col,
                edge_lw,
            );
        }
        if draw_top {
            push_spine_line(out, pb.x, pb.y, pb.right(), pb.y, edge_col, edge_lw);
        }
        if draw_right {
            push_spine_line(
                out,
                pb.right(),
                pb.y,
                pb.right(),
                pb.bottom(),
                edge_col,
                edge_lw,
            );
        }
    }

    // 5. Major & minor ticks + tick labels
    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };

    // X major ticks
    for t in &al.x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
            continue;
        }
        let (y1, y2) = tick_endpoints(pb.bottom(), theme.tick_major_size, theme.tick_direction, true);
        push_tick_line(out, px, y1, px, y2, theme.tick_color, theme.tick_major_width);

        if al.show_x_ticklabels && !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let rot = ax.config.tick_rotation_x;
            let cos_t = rot.to_radians().cos().abs();
            let anchor_y = pb.bottom() + tick_out + theme.tick_major_pad + 0.5 * th * cos_t;
            let align = if rot > 1e-6 {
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
                anchor_y,
                theme.tick_label_size,
                FontWeight::Normal,
                theme.tick_color,
                align,
                rot,
            );
        }
    }

    // X minor ticks
    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
        for &mv in &al.x_ticks.minor {
            let px = mapper.map_x(mv);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) =
                tick_endpoints(pb.bottom(), theme.tick_minor_size, theme.tick_direction, true);
            push_tick_line(out, px, y1, px, y2, theme.tick_color, theme.tick_minor_width);
        }
    }

    // Y major ticks
    for t in &al.y_ticks.major {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
            continue;
        }
        let (x1, x2) = tick_endpoints(pb.x, theme.tick_major_size, theme.tick_direction, false);
        push_tick_line(out, x1, py, x2, py, theme.tick_color, theme.tick_major_width);

        if al.show_y_ticklabels && !t.label.is_empty() {
            let label_x = pb.x - tick_out - theme.tick_major_pad;
            push_text(
                out,
                &t.label,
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

    // Y minor ticks
    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
        for &mv in &al.y_ticks.minor {
            let py = mapper.map_y(mv);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) = tick_endpoints(pb.x, theme.tick_minor_size, theme.tick_direction, false);
            push_tick_line(out, x1, py, x2, py, theme.tick_color, theme.tick_minor_width);
        }
    }

    // 6. Twin-X right ticks, labels & axis label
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
        for t in &tx_layout.ticks.major {
            let py = twin_mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) =
                tick_endpoints(pb.right(), theme.tick_major_size, theme.tick_direction, true);
            push_tick_line(out, x1, py, x2, py, theme.tick_color, theme.tick_major_width);
            if !t.label.is_empty() {
                let label_x = pb.right() + tick_out + theme.tick_major_pad;
                push_text(
                    out,
                    &t.label,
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
        if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
            for &mv in &tx_layout.ticks.minor {
                let py = twin_mapper.map_y(mv);
                if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                    continue;
                }
                let (x1, x2) =
                    tick_endpoints(pb.right(), theme.tick_minor_size, theme.tick_direction, true);
                push_tick_line(out, x1, py, x2, py, theme.tick_color, theme.tick_minor_width);
            }
        }
        if let Some(lbl) = &tx_layout.label {
            push_positioned_text(out, lbl);
        }
    }

    // 7. Twin-Y top ticks, labels & axis label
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
        for t in &ty_layout.ticks.major {
            let px = twin_mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) =
                tick_endpoints(pb.y, theme.tick_major_size, theme.tick_direction, false);
            push_tick_line(out, px, y1, px, y2, theme.tick_color, theme.tick_major_width);
            if !t.label.is_empty() {
                let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                let anchor_y = pb.y - tick_out - theme.tick_major_pad - 0.5 * th;
                push_text(
                    out,
                    &t.label,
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
        if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
            for &mv in &ty_layout.ticks.minor {
                let px = twin_mapper.map_x(mv);
                if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                    continue;
                }
                let (y1, y2) =
                    tick_endpoints(pb.y, theme.tick_minor_size, theme.tick_direction, false);
                push_tick_line(out, px, y1, px, y2, theme.tick_color, theme.tick_minor_width);
            }
        }
        if let Some(lbl) = &ty_layout.label {
            push_positioned_text(out, lbl);
        }
    }

    Ok(())
}

fn render_axes_series_and_patches(
    out: &mut String,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), SvgError> {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    render_reference_patches(out, &ax.patches, mapper, theme);
    for idx in order {
        render_series_2d(out, &ax.series[idx], mapper, theme)?;
    }
    render_shape_patches(out, &ax.patches, mapper, theme);
    Ok(())
}

fn render_reference_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let pb = mapper.plot_box;
    for patch in patches {
        match patch {
            PatchSpec::HSpan {
                ymin,
                ymax,
                xmin_frac,
                xmax_frac,
                color,
                alpha,
                edgecolor,
                ..
            } => {
                let y0 = mapper.map_y(*ymin);
                let y1 = mapper.map_y(*ymax);
                let x0 = pb.x + xmin_frac * pb.width;
                let x1 = pb.x + xmax_frac * pb.width;
                if y0.is_finite() && y1.is_finite() && x0.is_finite() && x1.is_finite() {
                    emit_patch_rect(
                        out,
                        x0.min(x1),
                        y0.min(y1),
                        (x1 - x0).abs(),
                        (y1 - y0).abs(),
                        *color,
                        *edgecolor,
                        theme.patch_linewidth,
                        *alpha,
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
                ..
            } => {
                let x0 = mapper.map_x(*xmin);
                let x1 = mapper.map_x(*xmax);
                let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
                let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
                if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                    emit_patch_rect(
                        out,
                        x0.min(x1),
                        y0.min(y1),
                        (x1 - x0).abs(),
                        (y1 - y0).abs(),
                        *color,
                        *edgecolor,
                        theme.patch_linewidth,
                        *alpha,
                    );
                }
            }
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
}

fn render_shape_patches(
    out: &mut String,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    for patch in patches {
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
                        if (rx - ry).abs() < 0.05 {
                            let _ = write!(
                                out,
                                "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{rx:.2}\""
                            );
                        } else {
                            let _ = write!(
                                out,
                                "<ellipse cx=\"{px:.2}\" cy=\"{py:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\""
                            );
                        }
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
            PatchSpec::Polygon {
                points,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
            } => {
                let mapped: Vec<(f64, f64)> = points
                    .iter()
                    .filter_map(|&[px, py]| mapper.map_point(px, py))
                    .collect();
                if mapped.len() >= 3 {
                    out.push_str("<polygon points=\"");
                    for (idx, &(mx, my)) in mapped.iter().enumerate() {
                        if idx > 0 {
                            out.push(' ');
                        }
                        let _ = write!(out, "{mx:.2},{my:.2}");
                    }
                    out.push('"');
                    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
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
            } => {
                if let (Some((tx, ty)), Some((sx, sy))) = (
                    mapper.map_point(*x, *y),
                    mapper.map_point(xytext[0], xytext[1]),
                ) {
                    let dx = tx - sx;
                    let dy = ty - sy;
                    let len = dx.hypot(dy);
                    let lw = linewidth.max(0.6);
                    if len > 1e-3 && len.is_finite() && color.a > 0.0 {
                        let ux = dx / len;
                        let uy = dy / len;
                        let perp_x = -uy;
                        let perp_y = ux;
                        let hl = head_length.max(2.0).min(len * 0.7);
                        let hw = 0.5 * head_width.max(1.5);
                        let shaft_x = tx - ux * hl;
                        let shaft_y = ty - uy * hl;

                        if len > hl {
                            let _ = write!(
                                out,
                                "<line x1=\"{sx:.2}\" y1=\"{sy:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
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
) {
    let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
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

fn tick_endpoints(pos: f64, size: f64, dir: TickDirection, positive_outward: bool) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

fn push_spine_line(
    out: &mut String,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    color: Color,
    width: f64,
) {
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"square\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", color.a);
    out.push_str("/>\n");
}

fn push_tick_line(
    out: &mut String,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    color: Color,
    width: f64,
) {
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
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}
