//! 3D Globe scene extraction for interactive HTML/WASM output.

use crate::WasmError;
use crate::html::payload::{
    HexColor, MAX_SCATTER_3D_POINTS, Series3DKind, Series3DMeta, Tri3DMeta,
};
use plotato_core::{
    AxesSpec, FigureSpec, LayerSpec, SeriesSpec, compute_streamlines, delaunay_triangulate,
};
use plotato_geo::{
    build_globe_mesh, lonlat_to_sphere3d, point_in_land, world_borders, world_coastlines,
    world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, Theme};

use super::{extract_3d_series, normalize_scalar, resolve_vmin_vmax, sampled_indices};

fn build_globe_polyline_layer(
    polylines: &[&[(f64, f64)]],
    radius: f64,
    color: HexColor,
    linewidth: f64,
    alpha: f32,
) -> Series3DMeta {
    let mut pts = Vec::new();
    let mut segs = Vec::new();
    for poly in polylines {
        for edge in poly.windows(2) {
            let (lon1, lat1) = edge[0];
            let (lon2, lat2) = edge[1];
            if (lon2 - lon1).abs() > 180.0 && lat1.abs() < 89.0 && lat2.abs() < 89.0 {
                continue;
            }
            let max_delta = (lon2 - lon1).abs().max((lat2 - lat1).abs());
            let steps = (max_delta / 6.0).ceil().max(1.0) as usize;
            let mut prev: Option<u32> = None;
            for s in 0..=steps {
                let t = (s as f64) / (steps as f64);
                let lon = lon1 + t * (lon2 - lon1);
                let lat = lat1 + t * (lat2 - lat1);
                let p = lonlat_to_sphere3d(lon, lat, radius);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
    }
    Series3DMeta {
        series_idx: 0,
        alpha,
        basemap: true,
        cull_backface: false,
        hemisphere_cull: true,
        data: Series3DKind::Line {
            points: pts,
            segments: segs,
            color,
            linewidth,
        },
    }
}

pub(in crate::html) fn extract_globe_3d_scene(
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Result<Vec<Series3DMeta>, WasmError> {
    let plotato_core::AxesProjection::Globe3D {
        show_coastlines,
        show_graticules,
        show_borders,
        show_rivers,
        ocean_color,
        land_color,
        ..
    } = &ax.projection
    else {
        return Ok(Vec::new());
    };
    let (show_coastlines, show_graticules, show_borders, show_rivers, ocean_color, land_color) = (
        *show_coastlines,
        *show_graticules,
        *show_borders,
        *show_rivers,
        *ocean_color,
        *land_color,
    );
    let mut out = Vec::new();

    // 1. Lightweight 3D Earth UV-sphere mesh (radius 0.45 inside [-0.5, 0.5]^3)
    let mesh = build_globe_mesh(20, 40, 0.45);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices
        .iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect();
    let ocean_rgb = HexColor::from_color(ocean_color);
    let land_rgb = HexColor::from_color(land_color);
    let mut tris = Vec::with_capacity(mesh.indices.len());
    for &[ia, ib, ic] in &mesh.indices {
        let va = mesh.vertices[ia as usize];
        let vb = mesh.vertices[ib as usize];
        let vc = mesh.vertices[ic as usize];
        let cx = (va[0] + vb[0] + vc[0]) / 3.0;
        let cy = (va[1] + vb[1] + vc[1]) / 3.0;
        let cz = (va[2] + vb[2] + vc[2]) / 3.0;
        let r = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-12);
        let lat_deg = (cz / r).clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = cy.atan2(cx).to_degrees();
        let col = if point_in_land(lon_deg, lat_deg) {
            land_rgb
        } else {
            ocean_rgb
        };
        tris.push(Tri3DMeta {
            i: [ia, ib, ic],
            c: col,
        });
    }
    out.push(Series3DMeta {
        series_idx: 0,
        alpha: ocean_color.a.max(land_color.a),
        basemap: true,
        cull_backface: true,
        hemisphere_cull: false,
        data: Series3DKind::Mesh { vertices, tris },
    });

    // 2. Optional 3D spherical graticules (every 30 deg)
    if show_graticules {
        let mut pts = Vec::new();
        let mut segs = Vec::new();
        let r_grat = 0.4515;
        for lat in [-60, -30, 0, 30, 60] {
            let mut prev: Option<u32> = None;
            for lon in (-180..=180).step_by(6) {
                let p = lonlat_to_sphere3d(f64::from(lon), f64::from(lat), r_grat);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
        for lon in (-180..180).step_by(30) {
            let mut prev: Option<u32> = None;
            for lat in (-90..=90).step_by(6) {
                let p = lonlat_to_sphere3d(f64::from(lon), f64::from(lat), r_grat);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
        out.push(Series3DMeta {
            series_idx: 0,
            alpha: 0.32,
            basemap: true,
            cull_backface: false,
            hemisphere_cull: true,
            data: Series3DKind::Line {
                points: pts,
                segments: segs,
                color: HexColor::from_color(theme.grid_color),
                linewidth: 0.65,
            },
        });
    }

    // 3. Optional 3D coastline, border, and river line segments (subdivided <= 6 deg)
    if show_coastlines {
        out.push(build_globe_polyline_layer(
            world_coastlines(),
            0.453,
            HexColor::from_color(theme.axes_edgecolor),
            0.9,
            0.92,
        ));
    }
    if show_borders {
        out.push(build_globe_polyline_layer(
            world_borders(),
            0.4525,
            HexColor::from_color(theme.axes_edgecolor),
            0.55,
            0.55,
        ));
    }
    if show_rivers {
        out.push(build_globe_polyline_layer(
            world_rivers(),
            0.4525,
            HexColor::from_color(Color::from_rgba8(65, 130, 195, 255)),
            0.65,
            0.85,
        ));
    }

    // 4. User series on Globe3D (3D Cartesian or lon/lat spherical overlays)
    for (series_idx, s) in ax.series.iter().enumerate() {
        match s {
            SeriesSpec::Surface3D { .. }
            | SeriesSpec::Scatter3D { .. }
            | SeriesSpec::Line3D { .. }
            | SeriesSpec::Mesh3D { .. } => {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    out.push(meta);
                }
            }
            SeriesSpec::Layer(l) => {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    out.push(meta);
                } else if matches!(l.as_ref(), LayerSpec::Cube(_)) {
                    return Err(WasmError::Svg(plotato_export_svg::SvgError::Core(
                        plotato_core::scene3d::unsupported_layer_error(l, "wasm"),
                    )));
                }
            }
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                if n < 2 || *linewidth <= 0.0 {
                    continue;
                }
                let mut pts = Vec::with_capacity(n);
                let mut segs = Vec::new();
                let mut prev: Option<u32> = None;
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        let p = lonlat_to_sphere3d(x[i], y[i], 0.454);
                        let idx = pts.len() as u32;
                        pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                        if let Some(p_idx) = prev {
                            segs.push([p_idx, idx]);
                        }
                        prev = Some(idx);
                    } else {
                        prev = None;
                    }
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: HexColor::from_color(*color),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                if n == 0 {
                    continue;
                }
                let cmap_ctx = if let Some(cv) = c_values {
                    let cmap = spec
                        .resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                let ids = sampled_indices(n, MAX_SCATTER_3D_POINTS);
                let mut pts = Vec::with_capacity(ids.len());
                let mut radii = Vec::with_capacity(ids.len());
                let mut colors = Vec::with_capacity(ids.len());
                for i in ids {
                    if !x[i].is_finite() || !y[i].is_finite() {
                        continue;
                    }
                    let area = if sizes.is_empty() {
                        default_area
                    } else if sizes.len() == 1 {
                        sizes[0]
                    } else {
                        sizes.get(i).copied().unwrap_or(default_area)
                    };
                    if !area.is_finite() || area <= 0.0 {
                        continue;
                    }
                    let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                        let v = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !v.is_finite() {
                            continue;
                        }
                        cmap.sample(normalize_scalar(v, lo, hi))
                    } else {
                        *color
                    };
                    let p = lonlat_to_sphere3d(x[i], y[i], 0.455);
                    pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    radii.push((0.5 * area.sqrt()) as f32);
                    colors.push(HexColor::from_color(pt_col));
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Scatter {
                        points: pts,
                        radii,
                        colors,
                    },
                });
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
                linewidth,
                alpha,
                ..
            } => {
                let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
                if streamlines.is_empty() {
                    continue;
                }
                let resolved_color = if let Some(c) = color {
                    *c
                } else if let Some(name) = colormap.as_deref() {
                    spec.resolve_colormap(name)?.sample(0.5)
                } else {
                    theme.cycle.color_at(0)
                };
                let mut pts = Vec::new();
                let mut segs = Vec::new();
                for sl in &streamlines {
                    let mut prev: Option<u32> = None;
                    for &[lon, lat] in &sl.points {
                        if lon.is_finite() && lat.is_finite() {
                            let p = lonlat_to_sphere3d(lon, lat, 0.454);
                            let idx = pts.len() as u32;
                            pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                            if let Some(p_idx) = prev {
                                segs.push([p_idx, idx]);
                            }
                            prev = Some(idx);
                        } else {
                            prev = None;
                        }
                    }
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: HexColor::from_color(resolved_color),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::Barbs {
                x,
                y,
                u,
                v,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(u.len()).min(v.len());
                if n == 0 || *linewidth <= 0.0 {
                    continue;
                }
                let mut pts = Vec::with_capacity(n * 2);
                let mut segs = Vec::with_capacity(n);
                for i in 0..n {
                    let (lon, lat, uu, vv) = (x[i], y[i], u[i], v[i]);
                    if !lon.is_finite() || !lat.is_finite() || !uu.is_finite() || !vv.is_finite() {
                        continue;
                    }
                    let p0 = lonlat_to_sphere3d(lon, lat, 0.455);
                    let mag = uu.hypot(vv);
                    let lon_r = lon.to_radians();
                    let lat_r = lat.to_radians();
                    let east = [-lon_r.sin(), lon_r.cos(), 0.0];
                    let north = [
                        -lat_r.sin() * lon_r.cos(),
                        -lat_r.sin() * lon_r.sin(),
                        lat_r.cos(),
                    ];
                    let p1 = if mag > 1e-9 {
                        let eu = uu / mag;
                        let nv = vv / mag;
                        let scale = 0.035;
                        [
                            p0[0] + scale * (eu * east[0] + nv * north[0]),
                            p0[1] + scale * (eu * east[1] + nv * north[1]),
                            p0[2] + scale * (eu * east[2] + nv * north[2]),
                        ]
                    } else {
                        p0
                    };
                    let idx0 = pts.len() as u32;
                    pts.push([p0[0] as f32, p0[1] as f32, p0[2] as f32]);
                    pts.push([p1[0] as f32, p1[1] as f32, p1[2] as f32]);
                    segs.push([idx0, idx0 + 1]);
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: HexColor::from_color(*color),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::TriColor {
                x,
                y,
                z,
                triangles,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(z.len());
                if n < 3 {
                    continue;
                }
                let cmap = spec.resolve_colormap(colormap)?;
                let (lo, hi) = resolve_vmin_vmax(&z[..n], *vmin, *vmax);
                let tris_idx = match triangles {
                    Some(t) => t.clone(),
                    None => delaunay_triangulate(&x[..n], &y[..n]),
                };
                let mut vertices = Vec::with_capacity(n);
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        let p = lonlat_to_sphere3d(x[i], y[i], 0.454);
                        vertices.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    } else {
                        vertices.push([0.0, 0.0, 0.0]);
                    }
                }
                let mut tris = Vec::with_capacity(tris_idx.len());
                for &[a, b, c] in &tris_idx {
                    let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                    if ia >= n || ib >= n || ic >= n {
                        continue;
                    }
                    let mean_z = (z[ia] + z[ib] + z[ic]) / 3.0;
                    let col = cmap.sample(normalize_scalar(mean_z, lo, hi));
                    tris.push(Tri3DMeta {
                        i: [a, b, c],
                        c: HexColor::from_color(col),
                    });
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: true,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh { vertices, tris },
                });
            }
            _ => {}
        }
    }

    Ok(out)
}
