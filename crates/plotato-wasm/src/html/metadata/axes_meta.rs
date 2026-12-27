use super::super::payload::{
    AxesMeta, CameraMeta, GeoAxesMeta, ProjectionKindMeta, ScaleMeta, SecondaryAxisMeta,
    TaylorAxesMeta, Ticks3DMeta, TwinAxisMeta,
};
use super::super::scene3d::{extract_3d_series, extract_globe_3d_scene, extract_ticks_3d};
use super::hover::{extract_2d_hover_series, project_geo_hover_meta};
use super::{
    extract_datetime_fmt, extract_tick_geom, is_pie_only_axes, resolve_font_family, tick_ink_meta,
};
use crate::WasmError;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, Side};
use plotato_export_svg::AdaptiveChromeCtx;
use plotato_geo::GeoProjection;
use plotato_layout::AxesLayout;
use plotato_style::Theme;

pub(super) fn extract_axes_meta(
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
