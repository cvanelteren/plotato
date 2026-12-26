use super::overlays::render_wcs_overlays;
use super::patches::{
    render_axes_series_and_patches, render_interleaved_series_and_patches_with_grid,
};
use super::{clamp_tick_width_pt, push_spine_line, push_tick_line, tick_endpoints};
use crate::SvgError;
use crate::hatch::HatchRegistry;
use crate::series2d::render_series_2d;
use crate::util::{
    ChromeKind, DataMapper2D, adaptive_chrome_ctx, chrome_mark, chrome_tag_since, push_dash_attr,
    push_opacity_attr, push_positioned_text, push_text,
};
use plotato_core::{
    AxesProjection, AxesSpec, AxisBelow, FigureSpec, SeriesSpec, Side, TickLoc, TwinKind,
};
use plotato_layout::{
    AxesLayout, TwinAxisLayout, resolve_spine_coord, resolve_x_tick_label_sides,
    resolve_x_tick_sides, resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    FontWeight, LineStyle, SpineVisibility, TextAlign, Theme, TickDirection, estimate_text_size,
};
use std::fmt::Write as _;

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_2d(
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
    if ax.config.axis_on && ax.config.frame_on && bg.a > 0.0 {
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

    // 2. Subtle major & minor grid lines (ordered by `axisbelow`, skipped when `!axis_on` or WCS)
    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
    let show_grid_x = ax.config.axis_on && !is_wcs && ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.axis_on && !is_wcs && ax.config.grid_y.unwrap_or(theme.axes_grid);
    let show_minor_grid_x = ax.config.axis_on && !is_wcs && al.grid_minor_x;
    let show_minor_grid_y = ax.config.axis_on && !is_wcs && al.grid_minor_y;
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
    let emit_grid_lines = |out: &mut String, wrap_clip: bool| {
        if draw_any_x_grid || draw_any_y_grid {
            let grid_alpha_x = (grid_color_x.a * grid_alpha_x_val).clamp(0.0, 1.0);
            let grid_col_x = grid_color_x.to_svg_rgb();
            let minor_alpha_x = (grid_alpha_x * 0.45).clamp(0.0, 1.0);
            let minor_lw_x = (grid_lw_x * 0.75).max(0.25);

            let grid_alpha_y = (grid_color_y.a * grid_alpha_y_val).clamp(0.0, 1.0);
            let grid_col_y = grid_color_y.to_svg_rgb();
            let minor_alpha_y = (grid_alpha_y * 0.45).clamp(0.0, 1.0);
            let minor_lw_y = (grid_lw_y * 0.75).max(0.25);

            if wrap_clip {
                let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
            }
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
            if wrap_clip {
                out.push_str("</g>\n");
            }
        }
    };

    if ax.config.axisbelow == AxisBelow::Below {
        emit_grid_lines(out, true);
    }

    // 3. Host series + patches + twin_x/twin_y/extra_twins series inside host plot_box clipPath
    let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
    let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
    let has_extra_twins = !ax.extra_twins.is_empty() && !al.extra_twins.is_empty();
    let need_mid_grid =
        ax.config.axisbelow == AxisBelow::Line && (draw_any_x_grid || draw_any_y_grid);
    if !ax.series.is_empty()
        || !ax.patches.is_empty()
        || has_twin_x
        || has_twin_y
        || has_extra_twins
        || need_mid_grid
    {
        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        if need_mid_grid {
            render_interleaved_series_and_patches_with_grid(
                out,
                spec,
                ax,
                series_order,
                &mapper,
                theme,
                hatches,
                Some(|o: &mut String| emit_grid_lines(o, false)),
            )?;
        } else {
            render_interleaved_series_and_patches_with_grid(
                out,
                spec,
                ax,
                series_order,
                &mapper,
                theme,
                hatches,
                None::<fn(&mut String)>,
            )?;
        }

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

    if ax.config.axisbelow == AxisBelow::Above {
        emit_grid_lines(out, true);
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
    let spines = if ax.config.axis_on && ax.config.frame_on {
        ax.config.spines.unwrap_or(default_spines)
    } else {
        SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        }
    };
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

    // Adaptive embed chrome decisions (outer default-ink elements only; see `crate::chrome`).
    let chrome = adaptive_chrome_ctx()
        .map(|ctx| crate::chrome::cartesian_chrome_flags(&ctx, theme, ax, al, is_inset))
        .unwrap_or_default();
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
                    // Centered/zero spine: adaptive only when clamped to the face edge.
                    let cm = chrome_mark(out, chrome.spine_left);
                    push_spine_line(out, y_spine_x, sy0, y_spine_x, sy1, c, lw_left);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            } else if spines.left && left_c.a > 0.0 {
                let cm = chrome_mark(out, chrome.spine_left);
                push_spine_line(out, left_spine_x, sy0, left_spine_x, sy1, left_c, lw_left);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
        if sx1 > sx0 {
            if lw_bottom > 0.0 {
                if x_spine_centered && !has_bottom_offset {
                    let c = ax.config.spine_color_bottom.unwrap_or(x_edge_col);
                    if spines.bottom && c.a > 0.0 {
                        let cm = chrome_mark(out, chrome.spine_bottom);
                        push_spine_line(out, sx0, x_spine_y, sx1, x_spine_y, c, lw_bottom);
                        chrome_tag_since(out, cm, ChromeKind::Stroke);
                    }
                } else if spines.bottom && bottom_c.a > 0.0 {
                    let cm = chrome_mark(out, chrome.spine_bottom);
                    push_spine_line(
                        out,
                        sx0,
                        bottom_spine_y,
                        sx1,
                        bottom_spine_y,
                        bottom_c,
                        lw_bottom,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            }
            if draw_top && lw_top > 0.0 && top_c.a > 0.0 {
                let cm = chrome_mark(out, chrome.spine_top);
                push_spine_line(out, sx0, top_spine_y, sx1, top_spine_y, top_c, lw_top);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }
        if sy1 > sy0 && draw_right && lw_right > 0.0 && right_c.a > 0.0 {
            let cm = chrome_mark(out, chrome.spine_right);
            push_spine_line(
                out,
                right_spine_x,
                sy0,
                right_spine_x,
                sy1,
                right_c,
                lw_right,
            );
            chrome_tag_since(out, cm, ChromeKind::Stroke);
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
                let cm = chrome_mark(out, chrome.x_ticks);
                push_tick_line(out, px, y1, px, y2, x_tick_col, major_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, major_len_x, dir_x, false);
                let cm = chrome_mark(out, chrome.x_ticks_top);
                push_tick_line(out, px, y1, px, y2, x_tick_col, major_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }

        if (x_lbls_bot || x_lbls_top) && !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, tick_bold_x);
            let rot = if al.tick_rotation_x.is_finite() {
                -al.tick_rotation_x
            } else {
                0.0
            };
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
                let cm = chrome_mark(out, chrome.x_labels);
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
                chrome_tag_since(out, cm, ChromeKind::Text);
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
                let cm = chrome_mark(out, chrome.x_labels_top);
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
                chrome_tag_since(out, cm, ChromeKind::Text);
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
                let cm = chrome_mark(out, chrome.x_minor_ticks);
                push_tick_line(out, px, y1, px, y2, x_minor_tick_col, minor_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, minor_len_x, dir_x, false);
                let cm = chrome_mark(out, chrome.x_minor_ticks_top);
                push_tick_line(out, px, y1, px, y2, x_minor_tick_col, minor_w_x);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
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
                let cm = chrome_mark(out, chrome.y_ticks);
                push_tick_line(out, x1, py, x2, py, y_tick_col, major_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, major_len_y, dir_y, true);
                let cm = chrome_mark(out, chrome.y_ticks_right);
                push_tick_line(out, x1, py, x2, py, y_tick_col, major_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
        }

        if (y_lbls_left || y_lbls_right) && !t.label.is_empty() {
            let rot_y = if al.tick_rotation_y.is_finite() {
                -al.tick_rotation_y
            } else {
                0.0
            };
            let (_, th) =
                estimate_text_size(&t.label, tick_fs_y, tick_w_y_font == FontWeight::Bold);
            let sin_t = rot_y.to_radians().sin().abs();
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                };
                let cm = chrome_mark(out, chrome.y_labels);
                push_text(
                    out,
                    &t.label,
                    label_x,
                    py,
                    tick_fs_y,
                    tick_w_y_font,
                    y_tick_label_col,
                    align,
                    rot_y,
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                let cm = chrome_mark(out, chrome.y_labels_right);
                push_text(
                    out,
                    &t.label,
                    label_x,
                    py,
                    tick_fs_y,
                    tick_w_y_font,
                    y_tick_label_col,
                    align,
                    rot_y,
                );
                chrome_tag_since(out, cm, ChromeKind::Text);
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
                let cm = chrome_mark(out, chrome.y_minor_ticks);
                push_tick_line(out, x1, py, x2, py, y_minor_tick_col, minor_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, minor_len_y, dir_y, true);
                let cm = chrome_mark(out, chrome.y_minor_ticks_right);
                push_tick_line(out, x1, py, x2, py, y_minor_tick_col, minor_w_y);
                chrome_tag_since(out, cm, ChromeKind::Stroke);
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
    // Adaptive embed chrome flags for this twin (explicit colors / inward ticks stay fixed).
    let tc = &twin.config;
    let (twin_axis_col, twin_tick_ov, twin_minor_ov, twin_lbl_ov, twin_axlabel_ov, twin_dir) =
        match kind {
            TwinKind::TwinX => (
                tc.y_color,
                tc.tick_color_y,
                tc.tick_minor_color_y,
                tc.tick_label_color_y,
                tc.ylabel_color,
                tc.tick_dir_y,
            ),
            TwinKind::TwinY => (
                tc.x_color,
                tc.tick_color_x,
                tc.tick_minor_color_x,
                tc.tick_label_color_x,
                tc.xlabel_color,
                tc.tick_dir_x,
            ),
        };
    let chrome_ctx = adaptive_chrome_ctx();
    let twin_edge_ok = twin_axis_col.is_none()
        && chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let twin_ticks_ok = chrome_ctx.is_some()
        && twin_axis_col.is_none()
        && twin_tick_ov.is_none()
        && twin_dir.unwrap_or(theme.tick_direction) == TickDirection::Out
        && crate::chrome::tick_ink_adaptive(theme);
    let twin_minor_ok = twin_ticks_ok && twin_minor_ov.is_none();
    let twin_labels_ok = chrome_ctx.is_some()
        && twin_axis_col.is_none()
        && twin_lbl_ov.is_none()
        && crate::chrome::tick_ink_adaptive(theme);
    let twin_axlabel_ok = chrome_ctx.is_some()
        && twin_axis_col.is_none()
        && twin_axlabel_ov.is_none()
        && chrome_ctx.is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));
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
                let cm = chrome_mark(out, twin_edge_ok && side_spine_ov.is_none());
                push_spine_line(
                    out,
                    spine_x,
                    pb.y,
                    spine_x,
                    pb.bottom(),
                    spine_col,
                    theme.axes_linewidth,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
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
                    let cm = chrome_mark(out, twin_ticks_ok);
                    push_tick_line(out, x1, py, x2, py, tick_col, major_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                if !t.label.is_empty() {
                    let rot_y = if twin.config.tick_rotation_y.is_finite() {
                        -twin.config.tick_rotation_y
                    } else {
                        0.0
                    };
                    let (_, th) = estimate_text_size(&t.label, tick_fs, false);
                    let sin_t = rot_y.to_radians().sin().abs();
                    let (label_x, align) = if is_left {
                        if (rot_y.abs() - 90.0).abs() < 1.0 {
                            (
                                spine_x - tick_out - theme.tick_major_pad - 0.5 * th,
                                TextAlign::Center,
                            )
                        } else {
                            (
                                spine_x - tick_out - theme.tick_major_pad - 0.5 * th * sin_t,
                                TextAlign::Right,
                            )
                        }
                    } else if (rot_y.abs() - 90.0).abs() < 1.0 {
                        (
                            spine_x + tick_out + theme.tick_major_pad + 0.5 * th,
                            TextAlign::Center,
                        )
                    } else {
                        (
                            spine_x + tick_out + theme.tick_major_pad + 0.5 * th * sin_t,
                            TextAlign::Left,
                        )
                    };
                    let cm = chrome_mark(out, twin_labels_ok);
                    push_text(
                        out,
                        &t.label,
                        label_x,
                        py,
                        tick_fs,
                        FontWeight::Normal,
                        tick_label_col,
                        align,
                        rot_y,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Text);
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
                    let cm = chrome_mark(out, twin_minor_ok);
                    push_tick_line(out, x1, py, x2, py, minor_tick_col, minor_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            }
            if let Some(lbl) = &tl.label {
                let cm = chrome_mark(out, twin_axlabel_ok);
                push_positioned_text(out, lbl);
                chrome_tag_since(out, cm, ChromeKind::Text);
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
                let cm = chrome_mark(out, twin_edge_ok && side_spine_ov.is_none());
                push_spine_line(
                    out,
                    pb.x,
                    spine_y,
                    pb.right(),
                    spine_y,
                    spine_col,
                    theme.axes_linewidth,
                );
                chrome_tag_since(out, cm, ChromeKind::Stroke);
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
                    let cm = chrome_mark(out, twin_ticks_ok);
                    push_tick_line(out, px, y1, px, y2, tick_col, major_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                if !t.label.is_empty() {
                    let rot_x = if twin.config.tick_rotation_x.is_finite() {
                        -twin.config.tick_rotation_x
                    } else {
                        0.0
                    };
                    let (_, th) = estimate_text_size(&t.label, tick_fs, false);
                    let cos_t = rot_x.to_radians().cos().abs();
                    let (anchor_y, align) = if is_bottom {
                        let ay = spine_y + tick_out + theme.tick_major_pad + 0.5 * th * cos_t;
                        let aln = if rot_x > 1e-6 {
                            TextAlign::Left
                        } else if rot_x < -1e-6 {
                            TextAlign::Right
                        } else {
                            TextAlign::Center
                        };
                        (ay, aln)
                    } else {
                        let ay = spine_y - tick_out - theme.tick_major_pad - 0.5 * th * cos_t;
                        let aln = if rot_x > 1e-6 {
                            TextAlign::Right
                        } else if rot_x < -1e-6 {
                            TextAlign::Left
                        } else {
                            TextAlign::Center
                        };
                        (ay, aln)
                    };
                    let cm = chrome_mark(out, twin_labels_ok);
                    push_text(
                        out,
                        &t.label,
                        px,
                        anchor_y,
                        tick_fs,
                        FontWeight::Normal,
                        tick_label_col,
                        align,
                        rot_x,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Text);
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
                    let cm = chrome_mark(out, twin_minor_ok);
                    push_tick_line(out, px, y1, px, y2, minor_tick_col, minor_w);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
            }
            if let Some(lbl) = &tl.label {
                let cm = chrome_mark(out, twin_axlabel_ok);
                push_positioned_text(out, lbl);
                chrome_tag_since(out, cm, ChromeKind::Text);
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
    // Secondary axes always use theme ink: adapt when the roles are default and outward.
    let chrome_ctx = adaptive_chrome_ctx();
    let sec_edge_ok = chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let sec_ticks_ok = chrome_ctx.is_some()
        && theme.tick_direction == TickDirection::Out
        && crate::chrome::tick_ink_adaptive(theme);
    let sec_labels_ok = chrome_ctx.is_some() && crate::chrome::tick_ink_adaptive(theme);
    let sec_axlabel_ok =
        chrome_ctx.is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));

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
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, pb.x, spine_y, pb.right(), spine_y, edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(spine_y, theme.tick_major_size, theme.tick_direction, false);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        px,
                        y1,
                        px,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                        let anchor_y = spine_y - tick_out - theme.tick_major_pad - 0.5 * th;
                        let cm = chrome_mark(out, sec_labels_ok);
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
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                top_off += sec_tick_space + sec_label_space;
            }
            Side::Bottom => {
                let spine_y = pb.bottom() + bottom_off;
                if (bottom_off > 1e-6 || !host_bottom_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, pb.x, spine_y, pb.right(), spine_y, edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let (y1, y2) =
                        tick_endpoints(spine_y, theme.tick_major_size, theme.tick_direction, true);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        px,
                        y1,
                        px,
                        y2,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                        let anchor_y = spine_y + tick_out + theme.tick_major_pad + 0.5 * th;
                        let cm = chrome_mark(out, sec_labels_ok);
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
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                bottom_off += sec_tick_space + sec_label_space;
            }
            Side::Right => {
                let spine_x = pb.right() + right_off;
                if (right_off > 1e-6 || !host_right_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, spine_x, pb.y, spine_x, pb.bottom(), edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(spine_x, theme.tick_major_size, theme.tick_direction, true);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        x1,
                        py,
                        x2,
                        py,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let label_x = spine_x + tick_out + theme.tick_major_pad;
                        let cm = chrome_mark(out, sec_labels_ok);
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
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                right_off += sec_tick_space + sec_label_space;
            }
            Side::Left => {
                let spine_x = pb.x - left_off;
                if (left_off > 1e-6 || !host_left_drawn) && edge_lw > 0.0 && edge_col.a > 0.0 {
                    let cm = chrome_mark(out, sec_edge_ok);
                    push_spine_line(out, spine_x, pb.y, spine_x, pb.bottom(), edge_col, edge_lw);
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                }
                for (val, lbl) in &sec.ticks {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let (x1, x2) =
                        tick_endpoints(spine_x, theme.tick_major_size, theme.tick_direction, false);
                    let cm = chrome_mark(out, sec_ticks_ok);
                    push_tick_line(
                        out,
                        x1,
                        py,
                        x2,
                        py,
                        theme.tick_color,
                        theme.tick_major_width,
                    );
                    chrome_tag_since(out, cm, ChromeKind::Stroke);
                    if !lbl.is_empty() {
                        let label_x = spine_x - tick_out - theme.tick_major_pad;
                        let cm = chrome_mark(out, sec_labels_ok);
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
                        chrome_tag_since(out, cm, ChromeKind::Text);
                    }
                }
                left_off += sec_tick_space + sec_label_space;
            }
        }

        if let Some(lbl) = &sec.label {
            let cm = chrome_mark(out, sec_axlabel_ok);
            push_positioned_text(out, lbl);
            chrome_tag_since(out, cm, ChromeKind::Text);
        }
    }
}
