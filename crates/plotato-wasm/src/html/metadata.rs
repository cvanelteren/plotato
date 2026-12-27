use super::interactive::compile_interactive_html;
use super::payload::{
    AxesMeta, CameraMeta, GeoAxesMeta, InteractionPayload, LegendItemMeta, LegendMeta,
    MAX_HOVER_POINTS, ProjectionKindMeta, ScaleMeta, SecondaryAxisMeta, SeriesHoverMeta,
    SeriesTargetMeta, TaylorAxesMeta, TickGeomMeta, TickInkMeta, Ticks3DMeta, TwinAxisMeta,
};
use super::scene3d::{
    extract_3d_series, extract_globe_3d_scene, extract_ticks_3d, sampled_indices,
};
use crate::WasmError;
use plotato_core::{
    AxesProjection, AxesSpec, FigureSpec, FormatterSpec, GuideSpec, GuideTarget, ScaleKind,
    SeriesSpec, Side, compute_box_stats, compute_hexbin, compute_histogram, compute_streamlines,
    compute_violin_stats, scale_normalize,
};
use plotato_export_svg::AdaptiveChromeCtx;
use plotato_export_svg::chrome::cartesian_chrome_flags;
use plotato_geo::{GeoProjection, project_lonlat_shifted};
use plotato_layout::{AxesLayout, LayoutResult, Rect, resolve_spine_coord};
use plotato_style::{Color, LineStyle, Theme, TickDirection};
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Metadata Extraction
// ---------------------------------------------------------------------------

pub(super) fn extract_metadata(
    spec: &FigureSpec,
    layout: &LayoutResult,
    uid: &str,
    linked_brush: bool,
    chrome_ctx: Option<AdaptiveChromeCtx>,
) -> Result<InteractionPayload, WasmError> {
    let mut axes_meta = Vec::with_capacity(layout.axes.len());

    for al in &layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        axes_meta.push(extract_axes_meta(
            spec,
            ax,
            al,
            &layout.theme,
            chrome_ctx,
            false,
        )?);
    }

    let legends = extract_legend_bindings(spec, layout);
    let interactive = compile_interactive_html(spec, uid, chrome_ctx.is_some())?;
    let eff_linked_brush = linked_brush
        || spec
            .interactive
            .as_ref()
            .is_some_and(|i| i.brushes.iter().any(|b| b.linked));

    Ok(InteractionPayload {
        container_id: uid.to_string(),
        figure_width_pt: layout.figure_width_pt,
        figure_height_pt: layout.figure_height_pt,
        figure_facecolor: png_download_background(layout.theme.figure_facecolor),
        linked_brush: eff_linked_brush,
        adaptive_theme: chrome_ctx.is_some(),
        axes: axes_meta,
        legends,
        interactive,
    })
}

pub(super) fn is_pie_only_axes(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

fn extract_datetime_fmt(fmt: Option<&FormatterSpec>) -> (Option<String>, i32) {
    match fmt {
        Some(FormatterSpec::DateTime {
            format,
            tz_offset_secs,
        }) => (format.clone(), *tz_offset_secs),
        _ => (None, 0),
    }
}

fn tick_dir_str(dir: TickDirection) -> &'static str {
    match dir {
        TickDirection::In => "in",
        TickDirection::Out => "out",
        TickDirection::InOut => "inout",
    }
}

pub(super) fn map_x_pt(
    x: f64,
    pb: Rect,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
) -> f64 {
    let mut tx = scale_normalize(x, bounds.0, bounds.1, scale);
    if invert {
        tx = 1.0 - tx;
    }
    pb.x + tx * pb.width
}

pub(super) fn map_y_pt(
    y: f64,
    pb: Rect,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
) -> f64 {
    let mut ty = scale_normalize(y, bounds.0, bounds.1, scale);
    if invert {
        ty = 1.0 - ty;
    }
    pb.y + (1.0 - ty) * pb.height
}

fn resolve_font_family(theme: &Theme) -> String {
    if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    }
}

fn extract_tick_geom(ax: &AxesSpec, al: &AxesLayout, theme: &Theme) -> TickGeomMeta {
    let pb = al.plot_box;
    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let y_on_right = al.y_tick_loc == Some(Side::Right);
    let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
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
            let py = map_y_pt(0.0, pb, al.y_bounds, &ax.config.yscale, ax.config.invert_y);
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
            let px = map_x_pt(0.0, pb, al.x_bounds, &ax.config.xscale, ax.config.invert_x);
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

    let x_tick_y = if al.x_tick_loc.is_none() && x_spine_centered && !has_bottom_offset {
        x_spine_y
    } else if x_on_top {
        top_spine_y
    } else {
        bottom_spine_y
    };
    let y_tick_x = if al.y_tick_loc.is_none() && y_spine_centered && !has_left_offset {
        y_spine_x
    } else if y_on_right {
        right_spine_x
    } else {
        left_spine_x
    };

    let x_tick_col = ax.config.x_color.unwrap_or(theme.tick_color);
    let y_tick_col = ax.config.y_color.unwrap_or(theme.tick_color);
    let x_tick_len = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let y_tick_len = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let x_tick_width = if x_tick_col.a > 0.0 {
        al.xtick_width_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_width)
            .min(8.0)
    } else {
        0.0
    };
    let y_tick_width = if y_tick_col.a > 0.0 {
        al.ytick_width_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_width)
            .min(8.0)
    } else {
        0.0
    };

    let grid_visible = theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0;
    let grid_x = grid_visible && ax.config.grid_x.unwrap_or(theme.axes_grid);
    let grid_y = grid_visible && ax.config.grid_y.unwrap_or(theme.axes_grid);
    let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
    let dashes = theme.grid_linestyle.dash_array(theme.grid_linewidth);
    let grid_dasharray = if dashes.is_empty() {
        None
    } else {
        let mut s = String::new();
        for (i, d) in dashes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{d:.2}");
        }
        Some(s)
    };

    TickGeomMeta {
        x_tick_y,
        y_tick_x,
        x_tick_len,
        y_tick_len,
        x_tick_width,
        y_tick_width,
        x_tick_dir: tick_dir_str(al.tick_dir_x.unwrap_or(theme.tick_direction)),
        y_tick_dir: tick_dir_str(al.tick_dir_y.unwrap_or(theme.tick_direction)),
        tick_pad: theme.tick_major_pad,
        tick_rotation_x: al.tick_rotation_x,
        tick_rotation_y: al.tick_rotation_y,
        grid_x,
        grid_y,
        grid_color: theme.grid_color.to_svg_rgb(),
        grid_alpha,
        grid_linewidth: theme.grid_linewidth,
        grid_dasharray,
    }
}

/// PNG download canvas fill: the figure facecolor, but white (never opaque black) when the
/// figure background is transparent so exported PNGs stay readable.
fn png_download_background(fc: Color) -> String {
    if fc.a <= 0.0 {
        "#ffffff".to_string()
    } else {
        fc.to_svg_rgb()
    }
}

fn tick_ink_meta(
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    chrome_ctx: Option<AdaptiveChromeCtx>,
    is_inset: bool,
) -> TickInkMeta {
    let c = &ax.config;
    let flags = chrome_ctx
        .map(|ctx| cartesian_chrome_flags(&ctx, theme, ax, al, is_inset))
        .unwrap_or_default();
    let x_top = al.x_tick_loc == Some(Side::Top);
    let y_right = al.y_tick_loc == Some(Side::Right);
    TickInkMeta {
        x_tick_color: c
            .tick_color_x
            .or(c.x_color)
            .unwrap_or(theme.tick_color)
            .to_svg_rgb(),
        y_tick_color: c
            .tick_color_y
            .or(c.y_color)
            .unwrap_or(theme.tick_color)
            .to_svg_rgb(),
        x_tick_label_color: c
            .tick_label_color_x
            .or(c.x_color)
            .unwrap_or(theme.tick_color)
            .to_svg_rgb(),
        y_tick_label_color: c
            .tick_label_color_y
            .or(c.y_color)
            .unwrap_or(theme.tick_color)
            .to_svg_rgb(),
        // The runtime regenerates ticks on one side per axis (`x_tick_side` / `y_tick_side`),
        // so report that side's independent decision.
        adaptive_x_ticks: if x_top {
            flags.x_ticks_top
        } else {
            flags.x_ticks
        },
        adaptive_x_labels: if x_top {
            flags.x_labels_top
        } else {
            flags.x_labels
        },
        adaptive_y_ticks: if y_right {
            flags.y_ticks_right
        } else {
            flags.y_ticks
        },
        adaptive_y_labels: if y_right {
            flags.y_labels_right
        } else {
            flags.y_labels
        },
    }
}

fn extract_axes_meta(
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    chrome_ctx: Option<AdaptiveChromeCtx>,
    is_inset: bool,
) -> Result<AxesMeta, WasmError> {
    let (x_date_fmt, x_tz_offset) = extract_datetime_fmt(ax.config.x_formatter.as_ref());
    let (y_date_fmt, y_tz_offset) = extract_datetime_fmt(ax.config.y_formatter.as_ref());
    let tick_ink = tick_ink_meta(ax, al, theme, chrome_ctx, is_inset);
    let x_tick_font_size = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let y_tick_font_size = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_tick_font_family = resolve_font_family(theme);
    let x_tick_side = if al.x_tick_loc == Some(Side::Top) {
        "top"
    } else {
        "bottom"
    };
    let y_tick_side = if al.y_tick_loc == Some(Side::Right) {
        "right"
    } else {
        "left"
    };
    let show_x_ticklabels = al.show_x_ticklabels;
    let show_y_ticklabels = al.show_y_ticklabels;
    let twin_x = match (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        (Some(tx), Some(tx_l)) => {
            let mut s2d = Vec::new();
            for (idx, s) in tx.series.iter().enumerate() {
                if let Some(m) = extract_2d_hover_series(spec, idx, s, theme)? {
                    s2d.push(m);
                }
            }
            Some(TwinAxisMeta {
                axes_id: tx.id,
                bounds: [tx_l.bounds.0, tx_l.bounds.1],
                scale: ScaleMeta::from(&tx.config.yscale),
                invert: tx.config.invert_y,
                label: tx.config.ylabel.clone(),
                series_2d: s2d,
            })
        }
        _ => None,
    };

    let twin_y = match (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        (Some(ty), Some(ty_l)) => {
            let mut s2d = Vec::new();
            for (idx, s) in ty.series.iter().enumerate() {
                if let Some(m) = extract_2d_hover_series(spec, idx, s, theme)? {
                    s2d.push(m);
                }
            }
            Some(TwinAxisMeta {
                axes_id: ty.id,
                bounds: [ty_l.bounds.0, ty_l.bounds.1],
                scale: ScaleMeta::from(&ty.config.xscale),
                invert: ty.config.invert_x,
                label: ty.config.xlabel.clone(),
                series_2d: s2d,
            })
        }
        _ => None,
    };

    let mut panels = Vec::with_capacity(al.panels.len());
    for (p_ax, p_al) in ax.panels.iter().zip(al.panels.iter()) {
        panels.push(extract_axes_meta(
            spec, &p_ax.axes, &p_al.axes, theme, chrome_ctx, is_inset,
        )?);
    }

    let mut insets = Vec::with_capacity(al.insets.len());
    for (i_spec, i_al) in ax.insets.iter().zip(al.insets.iter()) {
        insets.push(extract_axes_meta(
            spec,
            &i_spec.axes,
            &i_al.axes,
            theme,
            chrome_ctx,
            true,
        )?);
    }

    let secondary_axes: Vec<SecondaryAxisMeta> = al
        .secondary_axes
        .iter()
        .map(|sec| SecondaryAxisMeta {
            side: sec.side,
            ticks: sec.ticks.clone(),
            label: sec.label.as_ref().map(|l| l.text.clone()),
        })
        .collect();

    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    series_2d.push(meta);
                }
            }
            let dynamic_ticks =
                matches!(ax.projection, AxesProjection::Cartesian2D) && !is_pie_only_axes(ax);
            let tick_geom = dynamic_ticks.then(|| extract_tick_geom(ax, al, theme));
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Cartesian,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: None,
                xscale: ScaleMeta::from(&ax.config.xscale),
                yscale: ScaleMeta::from(&ax.config.yscale),
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                tick_ink: tick_ink.clone(),
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks,
                tick_geom,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: false,
                is_globe: false,
                camera: None,
                geo: None,
                taylor: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Polar => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    series_2d.push(meta);
                }
            }
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Polar,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: None,
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::from(&ax.config.yscale),
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                tick_ink: tick_ink.clone(),
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: false,
                is_globe: false,
                camera: None,
                geo: None,
                taylor: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            theta_unit,
            ..
        } => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    series_2d.push(meta);
                }
            }
            let q = (*quadrant).clamp(1, 4);
            let diagram_rect = plotato_export_svg::taylor_diagram_rect(al.plot_box, q);
            let smax = std_max
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or_else(|| al.y_bounds.1.abs().max(al.x_bounds.1.abs()).max(1e-9));
            let x_bounds = if q == 1 { [0.0, smax] } else { [-smax, smax] };
            let y_bounds = if q >= 3 { [-smax, smax] } else { [0.0, smax] };
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Taylor,
                plot_box: diagram_rect.into(),
                x_bounds,
                y_bounds,
                z_bounds: None,
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::Linear,
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                tick_ink: tick_ink.clone(),
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: false,
                invert_y: false,
                is_3d: false,
                is_globe: false,
                camera: None,
                geo: None,
                taylor: Some(TaylorAxesMeta {
                    quadrant: q,
                    std_max: smax,
                    ref_std: *ref_std,
                    show_rmsd: *show_rmsd,
                    theta_unit: theta_unit.clone(),
                }),
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            dms,
            ..
        } => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(mut meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    project_geo_hover_meta(&mut meta, *projection, *center_lon);
                    series_2d.push(meta);
                }
            }
            let (eff_center_lon, center_lat) = match *projection {
                GeoProjection::Orthographic {
                    center_lon: clon,
                    center_lat: clat,
                }
                | GeoProjection::LambertConformal {
                    center_lon: clon,
                    center_lat: clat,
                    ..
                }
                | GeoProjection::AlbersEqualArea {
                    center_lon: clon,
                    center_lat: clat,
                    ..
                }
                | GeoProjection::LambertAzimuthalEqualArea {
                    center_lon: clon,
                    center_lat: clat,
                }
                | GeoProjection::AzimuthalEquidistant {
                    center_lon: clon,
                    center_lat: clat,
                }
                | GeoProjection::Stereographic {
                    center_lon: clon,
                    center_lat: clat,
                }
                | GeoProjection::Gnomonic {
                    center_lon: clon,
                    center_lat: clat,
                }
                | GeoProjection::TransverseMercator {
                    center_lon: clon,
                    center_lat: clat,
                }
                | GeoProjection::EquidistantConic {
                    center_lon: clon,
                    center_lat: clat,
                    ..
                } => (clon, Some(clat)),
                GeoProjection::NorthPolarStereo { center_lon: clon }
                | GeoProjection::NorthPolarAeqd { center_lon: clon }
                | GeoProjection::NorthPolarLaea { center_lon: clon }
                | GeoProjection::NorthPolarGnomonic { center_lon: clon } => (clon, Some(90.0)),
                GeoProjection::SouthPolarStereo { center_lon: clon }
                | GeoProjection::SouthPolarAeqd { center_lon: clon }
                | GeoProjection::SouthPolarLaea { center_lon: clon }
                | GeoProjection::SouthPolarGnomonic { center_lon: clon } => (clon, Some(-90.0)),
                _ => (*center_lon, None),
            };
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Geo,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: None,
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::Linear,
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                tick_ink: tick_ink.clone(),
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: false,
                is_globe: false,
                camera: None,
                geo: Some(GeoAxesMeta {
                    projection_name: projection.canonical_name().to_string(),
                    center_lon: eff_center_lon,
                    center_lat,
                    lonlim: lonlim.map(|(a, b)| [a, b]),
                    latlim: latlim.map(|(a, b)| [a, b]),
                    boundinglat: *boundinglat,
                    dms: *dms,
                }),
                taylor: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::ThreeD(cam) => {
            let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
            let ticks_3d = extract_ticks_3d(ax, al, z_bounds, theme);
            let mut series_3d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    series_3d.push(meta);
                }
            }
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::ThreeD,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: Some([z_bounds.0, z_bounds.1]),
                xscale: ScaleMeta::from(&ax.config.xscale),
                yscale: ScaleMeta::from(&ax.config.yscale),
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                tick_ink: tick_ink.clone(),
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: true,
                is_globe: false,
                camera: Some(CameraMeta::from(cam)),
                geo: None,
                taylor: None,
                series_2d: Vec::new(),
                ticks_3d: Some(ticks_3d),
                series_3d,
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
        } => {
            let z_bounds = al.z_bounds.unwrap_or((-1.0, 1.0));
            let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
            let ticks_3d = Ticks3DMeta {
                x: Vec::new(),
                y: Vec::new(),
                z: Vec::new(),
                xlabel: ax.config.xlabel.clone(),
                ylabel: ax.config.ylabel.clone(),
                zlabel: ax.config.zlabel.clone(),
                facecolor: bg.to_svg_rgb(),
                edgecolor: theme.axes_edgecolor.to_svg_rgb(),
                grid_color: theme.grid_color.to_svg_rgb(),
                grid_alpha: theme.grid_alpha.max(0.08),
            };
            let series_3d = extract_globe_3d_scene(
                spec,
                ax,
                al,
                z_bounds,
                *show_coastlines,
                *show_graticules,
                *show_borders,
                *show_rivers,
                *ocean_color,
                *land_color,
                theme,
            )?;
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Globe3d,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: Some([z_bounds.0, z_bounds.1]),
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::Linear,
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                tick_ink: tick_ink.clone(),
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: true,
                is_globe: true,
                camera: Some(CameraMeta::from(camera)),
                geo: None,
                taylor: None,
                series_2d: Vec::new(),
                ticks_3d: Some(ticks_3d),
                series_3d,
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
    }
}

fn project_geo_hover_meta(meta: &mut SeriesHoverMeta, proj: GeoProjection, center_lon: f64) {
    let mut new_pts = Vec::with_capacity(meta.points.len());
    let mut new_lonlat = Vec::with_capacity(meta.points.len());
    let mut new_idx = Vec::with_capacity(meta.points.len());
    let mut any_dropped = false;
    for (pos, &[lon, lat]) in meta.points.iter().enumerate() {
        let orig_i = meta
            .point_indices
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(pos);
        if let Some(p) = project_lonlat_shifted(lon, lat, proj, center_lon) {
            new_pts.push(p);
            new_lonlat.push([lon, lat]);
            new_idx.push(orig_i);
        } else {
            any_dropped = true;
        }
    }
    if any_dropped || meta.point_indices.is_some() {
        meta.point_indices = Some(new_idx);
    }
    meta.points = new_pts;
    meta.lonlat = (!new_lonlat.is_empty()).then_some(new_lonlat);
}

fn sample_xy_pairs_with_indices(
    x: &[f64],
    y: &[f64],
    max_pts: usize,
) -> (Vec<[f64; 2]>, Option<Vec<usize>>, Option<usize>) {
    let n = x.len().min(y.len());
    if n == 0 || max_pts == 0 {
        return (Vec::new(), None, None);
    }
    if n <= max_pts {
        let mut pts = Vec::with_capacity(n);
        let mut idxs = Vec::with_capacity(n);
        let mut skipped = false;
        for i in 0..n {
            if x[i].is_finite() && y[i].is_finite() {
                pts.push([x[i], y[i]]);
                idxs.push(i);
            } else {
                skipped = true;
            }
        }
        if skipped {
            let total = pts.len();
            return (pts, Some(idxs), Some(total));
        }
        return (pts, None, None);
    }

    let total_finite = (0..n)
        .filter(|&i| x[i].is_finite() && y[i].is_finite())
        .count();
    let mut pts = Vec::with_capacity(max_pts);
    let mut idxs = Vec::with_capacity(max_pts);
    for idx in sampled_indices(n, max_pts) {
        if x[idx].is_finite() && y[idx].is_finite() {
            pts.push([x[idx], y[idx]]);
            idxs.push(idx);
        }
    }
    (pts, Some(idxs), Some(total_finite))
}

fn make_hover_meta_xy(
    series_idx: usize,
    label: &Option<String>,
    color: String,
    x: &[f64],
    y: &[f64],
) -> SeriesHoverMeta {
    let n = x.len().min(y.len());
    let (points, point_indices, total_points) =
        sample_xy_pairs_with_indices(x, y, MAX_HOVER_POINTS);
    let orig_len = (n != points.len()).then_some(n);
    SeriesHoverMeta {
        series_idx,
        label: label.clone(),
        color,
        points,
        lonlat: None,
        point_indices,
        total_points,
        orig_len,
    }
}

fn extract_2d_hover_series(
    spec: &FigureSpec,
    series_idx: usize,
    series: &SeriesSpec,
    theme: &Theme,
) -> Result<Option<SeriesHoverMeta>, WasmError> {
    let meta = match series {
        SeriesSpec::Line {
            x, y, label, color, ..
        } => Some(make_hover_meta_xy(
            series_idx,
            label,
            color.to_svg_rgb(),
            x,
            y,
        )),
        SeriesSpec::Scatter {
            x,
            y,
            label,
            color,
            source_len,
            source_indices,
            ..
        } => {
            let mut meta = make_hover_meta_xy(series_idx, label, color.to_svg_rgb(), x, y);
            if let Some(src_idxs) = source_indices {
                let mapped: Vec<usize> = match meta.point_indices {
                    Some(local_idxs) => local_idxs
                        .into_iter()
                        .map(|i| src_idxs.get(i).copied().unwrap_or(i))
                        .collect(),
                    None => (0..meta.points.len())
                        .map(|i| src_idxs.get(i).copied().unwrap_or(i))
                        .collect(),
                };
                meta.point_indices = Some(mapped);
            }
            let eff_orig_len = source_len.unwrap_or_else(|| x.len().min(y.len()));
            meta.orig_len = (eff_orig_len != meta.points.len()).then_some(eff_orig_len);
            Some(meta)
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            horizontal,
            color,
            label,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let mut pts = Vec::with_capacity(n.min(MAX_HOVER_POINTS));
            let mut idxs = Vec::with_capacity(n.min(MAX_HOVER_POINTS));
            let ids = sampled_indices(n, MAX_HOVER_POINTS);
            let mut skipped = n > MAX_HOVER_POINTS;
            for i in ids {
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + heights[i];
                let p = positions[i];
                if p.is_finite() && top.is_finite() {
                    pts.push(if *horizontal { [top, p] } else { [p, top] });
                    idxs.push(i);
                } else {
                    skipped = true;
                }
            }
            let orig_len = (n != pts.len()).then_some(n);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: skipped.then_some(idxs),
                total_points: skipped.then_some(n),
                orig_len,
            })
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            label,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let mut pts = Vec::with_capacity(hist.counts.len());
            for (i, &v) in hist.counts.iter().enumerate() {
                let c = 0.5 * (hist.edges[i] + hist.edges[i + 1]);
                if c.is_finite() && v.is_finite() {
                    pts.push(if *horizontal { [v, c] } else { [c, v] });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: None,
                total_points: None,
                orig_len: None,
            })
        }
        SeriesSpec::BoxPlot {
            groups,
            positions,
            horizontal,
            color,
            label,
            ..
        } => {
            let mut pts = Vec::with_capacity(groups.len());
            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let stats = compute_box_stats(&g.values);
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                if pos.is_finite() && stats.median.is_finite() {
                    pts.push(if *horizontal {
                        [stats.median, pos]
                    } else {
                        [pos, stats.median]
                    });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: None,
                total_points: None,
                orig_len: None,
            })
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            horizontal,
            color,
            label,
            ..
        } => {
            let mut pts = Vec::with_capacity(groups.len());
            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let stats = compute_violin_stats(&g.values, 64);
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                if pos.is_finite() && stats.box_stats.median.is_finite() {
                    pts.push(if *horizontal {
                        [stats.box_stats.median, pos]
                    } else {
                        [pos, stats.box_stats.median]
                    });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: None,
                total_points: None,
                orig_len: None,
            })
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            label,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let mut ym = Vec::with_capacity(n);
            for i in 0..n {
                ym.push(0.5 * (y1[i] + y2[i]));
            }
            Some(make_hover_meta_xy(
                series_idx,
                label,
                color.to_svg_rgb(),
                x,
                &ym,
            ))
        }
        SeriesSpec::ErrorBar {
            x, y, color, label, ..
        }
        | SeriesSpec::Quiver {
            x, y, color, label, ..
        }
        | SeriesSpec::Barbs {
            x, y, color, label, ..
        } => Some(make_hover_meta_xy(
            series_idx,
            label,
            color.to_svg_rgb(),
            x,
            y,
        )),
        SeriesSpec::TriColor {
            x,
            y,
            colormap,
            label,
            ..
        }
        | SeriesSpec::TriContour {
            x,
            y,
            colormap,
            label,
            ..
        } => {
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            Some(make_hover_meta_xy(
                series_idx,
                label,
                col.to_svg_rgb(),
                x,
                y,
            ))
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            label,
            ..
        } => {
            let cells = compute_hexbin(x, y, *gridsize);
            let total_cells = cells.len();
            let ids = sampled_indices(total_cells, MAX_HOVER_POINTS);
            let mut pts = Vec::with_capacity(ids.len());
            let mut idxs = Vec::with_capacity(ids.len());
            let mut skipped = total_cells > MAX_HOVER_POINTS;
            for i in ids {
                let c = &cells[i];
                if c.cx.is_finite() && c.cy.is_finite() {
                    pts.push([c.cx, c.cy]);
                    idxs.push(i);
                } else {
                    skipped = true;
                }
            }
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            let orig_len = (total_cells != pts.len()).then_some(total_cells);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: col.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: skipped.then_some(idxs),
                total_points: skipped.then_some(total_cells),
                orig_len,
            })
        }
        SeriesSpec::Stem {
            x,
            y,
            line_color,
            marker_color,
            label,
            ..
        } => {
            let col = if marker_color.a > 0.0 {
                *marker_color
            } else {
                *line_color
            };
            Some(make_hover_meta_xy(
                series_idx,
                label,
                col.to_svg_rgb(),
                x,
                y,
            ))
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            label,
            ..
        } => {
            let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
            let total_pts: usize = streamlines.iter().map(|s| s.points.len()).sum();
            let mut all_pts = Vec::with_capacity(total_pts.min(MAX_HOVER_POINTS));
            let mut idxs = Vec::with_capacity(total_pts.min(MAX_HOVER_POINTS));
            let sampled = total_pts > MAX_HOVER_POINTS;
            if !sampled {
                for sl in &streamlines {
                    for &[px, py] in &sl.points {
                        if px.is_finite() && py.is_finite() {
                            all_pts.push([px, py]);
                        }
                    }
                }
            } else {
                let mut flat = Vec::with_capacity(total_pts);
                for sl in &streamlines {
                    flat.extend_from_slice(&sl.points);
                }
                for idx in sampled_indices(flat.len(), MAX_HOVER_POINTS) {
                    let [px, py] = flat[idx];
                    if px.is_finite() && py.is_finite() {
                        all_pts.push([px, py]);
                        idxs.push(idx);
                    }
                }
            }
            let resolved_color = if let Some(c) = color {
                *c
            } else if let Some(name) = colormap.as_deref() {
                spec.resolve_colormap(name)?.sample(0.5)
            } else {
                theme.cycle.color_at(0)
            };
            let orig_len = (total_pts != all_pts.len()).then_some(total_pts);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: resolved_color.to_svg_rgb(),
                points: all_pts,
                lonlat: None,
                point_indices: sampled.then_some(idxs),
                total_points: sampled.then_some(total_pts),
                orig_len,
            })
        }
        SeriesSpec::Pie { .. }
        | SeriesSpec::Image { .. }
        | SeriesSpec::GeoRaster { .. }
        | SeriesSpec::QuadMesh { .. }
        | SeriesSpec::GeoMesh { .. }
        | SeriesSpec::Contour { .. }
        | SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. }
        | SeriesSpec::DisplayList { .. }
        | SeriesSpec::Layer(_) => None,
    };
    Ok(meta)
}

fn extract_legend_bindings(spec: &FigureSpec, layout: &LayoutResult) -> Vec<LegendMeta> {
    let non_empty_legend_guides: Vec<&GuideSpec> = spec
        .guides
        .iter()
        .filter(|g| match g {
            GuideSpec::Legend { entries, title, .. } => !entries.is_empty() || title.is_some(),
            GuideSpec::Colorbar { .. } => false,
        })
        .collect();

    layout
        .legends
        .iter()
        .enumerate()
        .map(|(legend_idx, leg)| {
            let target = non_empty_legend_guides
                .get(legend_idx)
                .and_then(|g| match g {
                    GuideSpec::Legend { target, .. } => Some(target),
                    GuideSpec::Colorbar { .. } => None,
                });

            let items = leg
                .items
                .iter()
                .enumerate()
                .map(|(item_idx, item)| {
                    let targets =
                        find_matching_series(spec, target, &item.entry.label, item.entry.color);
                    LegendItemMeta {
                        item_idx,
                        label: item.entry.label.clone(),
                        color: item.entry.color.to_svg_rgb(),
                        targets,
                    }
                })
                .collect();

            LegendMeta { legend_idx, items }
        })
        .collect()
}

fn collect_search_axes<'a>(ax: &'a AxesSpec, out: &mut Vec<&'a AxesSpec>) {
    out.push(ax);
    if let Some(tx) = ax.twin_x.as_deref() {
        out.push(tx);
    }
    if let Some(ty) = ax.twin_y.as_deref() {
        out.push(ty);
    }
    for p in &ax.panels {
        collect_search_axes(&p.axes, out);
    }
    for ins in &ax.insets {
        collect_search_axes(&ins.axes, out);
    }
}

fn find_matching_series(
    spec: &FigureSpec,
    target: Option<&GuideTarget>,
    label: &str,
    color: Color,
) -> Vec<SeriesTargetMeta> {
    let mut candidate_axes: Vec<&AxesSpec> = Vec::new();
    match target {
        Some(GuideTarget::Axes(id)) => {
            if let Some(ax) = spec.axes_ref(*id) {
                candidate_axes.push(ax);
            }
        }
        Some(GuideTarget::GridSpan {
            row_start,
            row_end,
            col_start,
            col_end,
        }) => {
            for ax in &spec.axes {
                if ax.cell.row >= *row_start
                    && ax.cell.row <= *row_end
                    && ax.cell.col >= *col_start
                    && ax.cell.col <= *col_end
                {
                    candidate_axes.push(ax);
                }
            }
        }
        Some(GuideTarget::Figure) | None => {
            candidate_axes.extend(spec.axes.iter());
        }
    }

    let target_rgb = color.to_svg_rgb();
    let mut exact = Vec::new();
    let mut label_only = Vec::new();

    for ax in candidate_axes {
        let mut search_axes: Vec<&AxesSpec> = Vec::new();
        collect_search_axes(ax, &mut search_axes);
        for sax in search_axes {
            for (series_idx, s) in sax.series.iter().enumerate() {
                if s.label() == Some(label) {
                    let st = SeriesTargetMeta {
                        axes_id: sax.id,
                        series_idx,
                    };
                    if let Some(entry) = s.legend_entry()
                        && entry.color.to_svg_rgb() == target_rgb
                    {
                        exact.push(st);
                    } else {
                        label_only.push(SeriesTargetMeta {
                            axes_id: sax.id,
                            series_idx,
                        });
                    }
                }
            }
        }
    }

    if !exact.is_empty() { exact } else { label_only }
}
