use super::guides::{collect_axes_annotations, collect_colorbar_labels, collect_legend_labels};
use super::helpers::{
    Mapper2D, TypstBbox, TypstLabel, annotation_typst_bbox, has_user_x_ticklabels,
    has_user_y_ticklabels, push_positioned, rotated_annotation_center,
};
use super::projections::{
    collect_axes_3d_labels, collect_axes_geo_labels, collect_axes_polar_labels,
    collect_axes_taylor_labels,
};
use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, FormatterSpec, GuideSpec, PatchSpec, SeriesSpec, Side,
};
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};
use std::borrow::Cow;

pub(super) fn collect_figure_labels<'a>(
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
        AxesProjection::Geo {
            projection,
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
            ..
        } => {
            collect_axes_geo_labels(
                ax,
                al,
                *projection,
                *center_lon,
                *lonlim,
                *latlim,
                *boundinglat,
                *lon_step,
                *lat_step,
                *show_labels,
                *show_lon_labels,
                *show_lat_labels,
                *dms,
                theme,
                out,
            );
        }
        AxesProjection::Globe3D { .. } => {}
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            collect_axes_taylor_labels(
                al,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
                theme,
                out,
            );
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

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

fn collect_pie_labels<'a>(
    ax: &'a AxesSpec,
    pb: Rect,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let cx = pb.center_x();
    let cy = pb.center_y();
    let min_dim = pb.width.min(pb.height);
    if min_dim <= 2.0 {
        return;
    }

    for idx in order {
        let SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            ..
        } = &ax.series[idx]
        else {
            continue;
        };

        let total: f64 = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if total <= 0.0 || !total.is_finite() {
            continue;
        }

        let has_labels = labels.iter().any(|l| !l.trim().is_empty());
        let max_explode = explode
            .iter()
            .copied()
            .filter(|e| e.is_finite() && *e > 0.0)
            .fold(0.0_f64, f64::max);
        let base_r = (if has_labels {
            min_dim * 0.34
        } else {
            min_dim * 0.42
        }) / (1.0 + max_explode * 0.5).max(1.0);

        let mut cur_deg = if start_angle_deg.is_finite() {
            *start_angle_deg
        } else {
            0.0
        };

        for (i, &val) in values.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                continue;
            }
            let frac = val / total;
            let sweep_deg = frac * 360.0;
            let amid = (cur_deg + 0.5 * sweep_deg).to_radians();
            let exp_dist = explode
                .get(i)
                .copied()
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(0.0)
                * base_r;
            let wcx = cx + exp_dist * amid.cos();
            let wcy = cy - exp_dist * amid.sin();

            let col = colors
                .get(i)
                .copied()
                .unwrap_or_else(|| theme.cycle.color_at(i));

            if *show_pct && frac >= 0.02 {
                let pct_str = format!("{:.1}%", frac * 100.0);
                let px = wcx + 0.62 * base_r * amid.cos();
                let py = wcy - 0.62 * base_r * amid.sin();
                out.push(TypstLabel {
                    text: Cow::Owned(pct_str),
                    x: px,
                    y: py,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Medium,
                    color: col.contrasting_text_color(),
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: true,
                });
            }

            if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                let lx = wcx + 1.14 * base_r * amid.cos();
                let ly = wcy - 1.14 * base_r * amid.sin();
                let cos_m = amid.cos();
                let align = if cos_m > 0.2 {
                    TextAlign::Left
                } else if cos_m < -0.2 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                out.push(TypstLabel {
                    text: Cow::Borrowed(lbl),
                    x: lx,
                    y: ly,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.label_color,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: false,
                });
            }

            cur_deg += sweep_deg;
        }
    }
}

fn collect_arrow_patch_labels<'a>(
    patches: &'a [PatchSpec],
    mapper: &Mapper2D<'_>,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    for patch in patches {
        if let PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            font_size,
            ..
        } = patch
            && let (Some((tx, ty)), Some((sx, sy))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(xytext[0], xytext[1]),
            )
            && let Some(lbl) = text.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            let dx = tx - sx;
            let dy = ty - sy;
            let len = dx.hypot(dy);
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
            out.push(TypstLabel {
                text: Cow::Borrowed(lbl),
                x: sx + ox,
                y: sy + oy,
                font_size: font_size.unwrap_or(theme.font_size),
                weight: FontWeight::Normal,
                color: *color,
                align,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}

fn collect_axes_2d_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let mapper = Mapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    if is_pie_only(ax) {
        collect_pie_labels(ax, pb, theme, out);
        return;
    }

    collect_pie_labels(ax, pb, theme, out);
    collect_arrow_patch_labels(&ax.patches, &mapper, theme, out);

    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let major_len_x = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_len_y = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_out_x = match dir_x {
        TickDirection::Out | TickDirection::InOut => major_len_x,
        TickDirection::In => 0.0,
    };
    let tick_out_y = match dir_y {
        TickDirection::Out | TickDirection::InOut => major_len_y,
        TickDirection::In => 0.0,
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);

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

    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let x_tick_y = if al.x_tick_loc.is_none() && x_spine_centered {
        x_spine_y
    } else if x_on_top {
        pb.y
    } else {
        pb.bottom()
    };

    // X major tick labels
    if al.show_x_ticklabels {
        for t in &al.x_ticks.major {
            let px = mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, false);
            let rot = if al.tick_rotation_x.is_finite() {
                -al.tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            let (anchor_y, align) = if x_on_top {
                let ay = x_tick_y - tick_out_x - theme.tick_major_pad - 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            } else {
                let ay = x_tick_y + tick_out_x + theme.tick_major_pad + 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            };
            let x_tick_label_col = ax
                .config
                .tick_label_color_x
                .or(ax.config.x_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: anchor_y,
                font_size: tick_fs_x,
                weight: FontWeight::Normal,
                color: x_tick_label_col,
                align,
                rotation_deg: rot,
                italic: false,
                is_auto_tick: !has_user_x_ticklabels(ax),
            });
        }
    }

    let y_on_right = al.y_tick_loc == Some(Side::Right);
    let y_tick_x = if al.y_tick_loc.is_none() && y_spine_centered {
        y_spine_x
    } else if y_on_right {
        pb.right()
    } else {
        pb.x
    };

    // Y major tick labels
    if al.show_y_ticklabels {
        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty() {
                continue;
            }
            let rot_y = if al.tick_rotation_y.is_finite() {
                -al.tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = estimate_text_size(&t.label, tick_fs_y, false);
            let sin_t = rot_y.to_radians().sin().abs();
            let (label_x, align) = if y_on_right {
                if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        y_tick_x + tick_out_y + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_tick_x + tick_out_y + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                }
            } else if (rot_y.abs() - 90.0).abs() < 1.0 {
                (
                    y_tick_x - tick_out_y - theme.tick_major_pad - 0.5 * th,
                    TextAlign::Center,
                )
            } else {
                (
                    y_tick_x - tick_out_y - theme.tick_major_pad - 0.5 * th * sin_t,
                    TextAlign::Right,
                )
            };
            let y_tick_label_col = ax
                .config
                .tick_label_color_y
                .or(ax.config.y_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: label_x,
                y: py,
                font_size: tick_fs_y,
                weight: FontWeight::Normal,
                color: y_tick_label_col,
                align,
                rotation_deg: rot_y,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(ax),
            });
        }
    }

    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };

    // Twin-X right ticks & label
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = Mapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: tx_layout.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        collect_arrow_patch_labels(&tx.patches, &twin_mapper, theme, out);
        for t in &tx_layout.ticks.major {
            let py = twin_mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty() {
                continue;
            }
            let tx_tick_label_col = tx
                .config
                .tick_label_color_y
                .or(tx.config.y_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: pb.right() + tick_out + theme.tick_major_pad,
                y: py,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: tx_tick_label_col,
                align: TextAlign::Left,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(tx),
            });
        }
        if let Some(lbl) = &tx_layout.label {
            push_positioned(out, lbl);
        }
    }

    // Twin-Y top ticks & label
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = Mapper2D {
            plot_box: pb,
            x_bounds: ty_layout.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        collect_arrow_patch_labels(&ty.patches, &twin_mapper, theme, out);
        for t in &ty_layout.ticks.major {
            let px = twin_mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let ty_tick_label_col = ty
                .config
                .tick_label_color_x
                .or(ty.config.x_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: pb.y - tick_out - theme.tick_major_pad - 0.5 * th,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: ty_tick_label_col,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_x_ticklabels(ty),
            });
        }
        if let Some(lbl) = &ty_layout.label {
            push_positioned(out, lbl);
        }
    }
}

fn collect_secondary_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let mapper = Mapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let hides_cartesian = matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || is_pie_only(ax);

    let xtick_space = if al.show_x_ticklabels && !al.x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = al
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else if !hides_cartesian && !al.x_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let xlabel_space = al
        .xlabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let ytick_space = if al.show_y_ticklabels && !al.y_ticks.major.is_empty() {
        let max_w = al
            .y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else if !hides_cartesian && !al.y_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let ylabel_space = al
        .ylabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let twin_x_space = al
        .twin_x
        .as_deref()
        .map(|tx| {
            let ts = if !tx.ticks.major.is_empty() {
                let max_w = tx
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_w
            } else {
                0.0
            };
            let ls = tx
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let twin_y_space = al
        .twin_y
        .as_deref()
        .map(|ty| {
            let ts = if !ty.ticks.major.is_empty() {
                let max_h = ty
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_h
            } else {
                0.0
            };
            let ls = ty
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let mut top_off = twin_y_space;
    let mut right_off = twin_x_space;
    let mut bottom_off = xtick_space + xlabel_space;
    let mut left_off = ytick_space + ylabel_space;

    for sec in &al.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let sec_tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };

        for (val, tick_lbl) in &sec.ticks {
            if tick_lbl.is_empty() || !val.is_finite() {
                continue;
            }
            let (_, th) = estimate_text_size(tick_lbl, theme.tick_label_size, false);
            match sec.side {
                Side::Top => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: px,
                        y: pb.y - top_off - tick_mark - theme.tick_major_pad - 0.5 * th,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Bottom => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: px,
                        y: pb.bottom() + bottom_off + tick_mark + theme.tick_major_pad + 0.5 * th,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Right => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: pb.right() + right_off + tick_mark + theme.tick_major_pad,
                        y: py,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Left => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: pb.x - left_off - tick_mark - theme.tick_major_pad,
                        y: py,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
            }
        }

        let sec_label_space = sec
            .label
            .as_ref()
            .map(|lbl| {
                push_positioned(out, lbl);
                let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                theme.label_pad + h
            })
            .unwrap_or(0.0);

        let total = sec_tick_space + sec_label_space;
        match sec.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }
    }
}
