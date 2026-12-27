//! Interactive 3D Globe projection framing, graticules, coastlines, and spherical series.

use glam::Vec3;
use plotato_core::{AxesSpec, Camera3D, SeriesSpec};
use plotato_geo::{
    build_globe_mesh, lonlat_to_sphere3d, world_borders, world_coastlines, world_rivers,
};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::Color;

use crate::WgpuError;
use crate::scene::{DrawBatchGlobe, SceneItem};
use crate::tessellate::{
    Mapper3D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax, tessellate_mesh_3d,
    tessellate_scatter_3d, tessellate_surface_3d,
};

use super::cartesian::push_circle_outline;

fn globe_horizon_radius_pt(pb: Rect, camera: &Camera3D, radius: f64) -> Option<f64> {
    if !pb.width.is_finite()
        || !pb.height.is_finite()
        || pb.width <= 0.0
        || pb.height <= 0.0
        || !radius.is_finite()
        || radius <= 0.0
    {
        return None;
    }
    let r_ndc_y = if camera.orthographic {
        radius / 1.05
    } else {
        let d = camera.distance.max(0.1);
        if d <= radius + 1e-4 {
            return None;
        }
        let fov = camera.fov_deg.to_radians().clamp(0.1, 2.8);
        let tan_half_fov = (0.5 * fov).tan();
        let sin_alpha = radius / d;
        let cos_alpha = (1.0 - sin_alpha * sin_alpha).max(1e-12).sqrt();
        (sin_alpha / cos_alpha) / tan_half_fov
    };
    let r_pt = 0.5 * pb.height * r_ndc_y;
    if r_pt.is_finite() && r_pt > 0.0 {
        Some(r_pt)
    } else {
        None
    }
}

fn push_spherical_polyline_segment(
    b3: &mut crate::tessellate::MeshBuilder3D,
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    radius: f64,
    col: [f32; 4],
    limb_cull: Option<(Vec3, f32)>,
) {
    if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
        return;
    }
    let dlon = lon1 - lon0;
    if dlon.abs() > 180.0 {
        return;
    }
    let dlat = lat1 - lat0;
    let steps = (dlon.hypot(dlat) / 4.0).ceil().clamp(1.0, 64.0) as usize;
    let r32 = radius as f32;
    let mut prev_u = {
        let p = lonlat_to_sphere3d(lon0, lat0, 1.0);
        Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)
    };
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let lon = lon0 + dlon * t;
        let lat = lat0 + dlat * t;
        let p = lonlat_to_sphere3d(lon, lat, 1.0);
        let cur_u = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        if let Some((view_dir, min_dot)) = limb_cull {
            let d0 = prev_u.dot(view_dir);
            let d1 = cur_u.dot(view_dir);
            if d0 > min_dot && d1 > min_dot {
                b3.push_line(prev_u * r32, cur_u * r32, col);
            } else if d0 > min_dot && d1 <= min_dot {
                let frac = ((d0 - min_dot) / (d0 - d1)).clamp(0.0, 1.0);
                let mid = prev_u.lerp(cur_u, frac).normalize_or_zero();
                b3.push_line(prev_u * r32, mid * r32, col);
            } else if d0 <= min_dot && d1 > min_dot {
                let frac = ((min_dot - d0) / (d1 - d0)).clamp(0.0, 1.0);
                let mid = prev_u.lerp(cur_u, frac).normalize_or_zero();
                b3.push_line(mid * r32, cur_u * r32, col);
            }
        } else {
            b3.push_line(prev_u * r32, cur_u * r32, col);
        }
        prev_u = cur_u;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_axes_globe3d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    camera: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Color,
    land_color: Color,
    show_borders: bool,
    show_rivers: bool,
) -> Result<(), WgpuError> {
    const GLOBE_RADIUS: f64 = 0.74;
    const GRAT_RADIUS: f64 = 0.742;
    const COAST_RADIUS: f64 = 0.7435;
    const RIVER_RADIUS: f64 = 0.7438;
    const BORDER_RADIUS: f64 = 0.744;
    const OVERLAY_RADIUS: f64 = 0.748;

    let mut effective_camera = camera.clone();
    if !effective_camera.orthographic && (2.5..=2.7).contains(&effective_camera.distance) {
        effective_camera.distance = 2.50;
    }

    let pb = al.plot_box;
    let theme = sb.theme;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.begin_2d(Some(pb));
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    sb.flush_2d();

    let eff_ocean = if ocean_color.a > 0.0 {
        ocean_color
    } else {
        Color::from_hex("#D8EAF6").unwrap()
    };
    let eff_land = if land_color.a > 0.0 {
        land_color
    } else {
        Color::from_hex("#EDEAE2").unwrap()
    };

    // 1. Smooth sphere mesh rendered via per-pixel land_mask R8Unorm texture shader
    let globe_start = sb.b3.idx_pos();
    let globe = build_globe_mesh(96, 192, GLOBE_RADIUS);
    let base_v = sb.b3.verts.len() as u32;
    let dummy_col = [1.0_f32; 4];
    for (&pos, &norm) in globe.vertices.iter().zip(globe.normals.iter()) {
        sb.b3.push_vert(
            Vec3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32),
            Vec3::new(norm[0] as f32, norm[1] as f32, norm[2] as f32),
            dummy_col,
        );
    }
    for &[a, b, c] in &globe.indices {
        sb.b3.push_tri_idx(base_v + a, base_v + b, base_v + c);
    }
    let globe_end = sb.b3.idx_pos();

    // 2. Solid 3D overlays (Scatter lon/lat projected onto radius 0.748 with limb culling, plus 3D series)
    let view_dir = effective_camera.eye_position().normalize_or_zero();
    let scatter_min_dot: f32 = if effective_camera.orthographic {
        0.08
    } else {
        let d = effective_camera.distance.max(GLOBE_RADIUS + 0.05);
        ((GLOBE_RADIUS / d) + 0.04).max(0.08) as f32
    };
    let line_min_dot: f32 = if effective_camera.orthographic {
        0.08
    } else {
        let d = effective_camera.distance.max(GLOBE_RADIUS + 0.05);
        (GLOBE_RADIUS / d).max(0.08) as f32
    };

    let solid_start = sb.b3.idx_pos();
    let z_bounds = al.z_bounds.unwrap_or((-1.0, 1.0));
    let mapper3d = Mapper3D {
        cam: &effective_camera,
        pb_x: pb.x,
        pb_y: pb.y,
        pb_w: pb.width,
        pb_h: pb.height,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        z_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        zscale: &ax.config.zscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };
    let color_norm = &ax.config.color_norm;
    let pb_scale = pb.width.min(pb.height).max(40.0);
    let default_area = theme.marker_size * theme.marker_size;

    for series in &ax.series {
        match series {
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
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let cmap = resolve_cmap(
                        sb.spec,
                        colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                    );
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let subdivide = n <= 4000;
                for i in 0..n {
                    if !x[i].is_finite() || !y[i].is_finite() {
                        continue;
                    }
                    let u3 = lonlat_to_sphere3d(x[i], y[i], 1.0);
                    let unit_p = Vec3::new(u3[0] as f32, u3[1] as f32, u3[2] as f32);
                    if unit_p.dot(view_dir) <= scatter_min_dot {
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
                    let pt_rad = ((0.5 * area.sqrt()) / pb_scale * 1.4).clamp(0.005, 0.06) as f32;
                    let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                        let v = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !v.is_finite() {
                            continue;
                        }
                        cmap.sample(color_norm.normalize(v, lo, hi))
                    } else {
                        *color
                    };
                    let p3 = unit_p * (OVERLAY_RADIUS as f32);
                    sb.b3
                        .push_icosphere(p3, pt_rad, color_to_arr(pt_col, *alpha), subdivide);
                }
            }
            SeriesSpec::Surface3D {
                x,
                y,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                vertex_colors,
                ..
            } => {
                let fast_lod = !sb.options.msaa;
                tessellate_surface_3d(
                    &mut sb.b3,
                    sb.spec,
                    &mapper3d,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    colormap,
                    *vmin,
                    *vmax,
                    *alpha,
                    vertex_colors.as_deref(),
                    color_norm,
                    fast_lod,
                )?;
            }
            SeriesSpec::Mesh3D {
                vertices,
                indices,
                vertex_colors,
                face_color,
                alpha,
                ..
            } => {
                tessellate_mesh_3d(
                    &mut sb.b3,
                    &mapper3d,
                    vertices,
                    indices,
                    vertex_colors.as_deref(),
                    *face_color,
                    *alpha,
                );
            }
            SeriesSpec::Layer(l) => {
                return Err(WgpuError::Device(
                    plotato_core::scene3d::unsupported_layer_error(l, "wgpu-globe3d").to_string(),
                ));
            }
            SeriesSpec::Scatter3D {
                x,
                y,
                z,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                tessellate_scatter_3d(
                    &mut sb.b3,
                    sb.spec,
                    &mapper3d,
                    x,
                    y,
                    z,
                    sizes,
                    *color,
                    c_values.as_deref(),
                    colormap.as_deref(),
                    *vmin,
                    *vmax,
                    *alpha,
                    color_norm,
                    theme,
                )?;
            }
            _ => {}
        }
    }
    let solid_end = sb.b3.idx_pos();

    // 3. Lifted 3D graticules (20°), coastlines, borders, rivers, and Line overlays with hardware Z-testing
    let line_start = sb.b3.idx_pos();

    if show_graticules {
        let grat_col = color_to_arr(theme.grid_color, 0.22);
        // Meridians every 20 deg
        for lon_i in (-180..180).step_by(20) {
            let lon = lon_i as f64;
            let mut prev: Option<Vec3> = None;
            for lat_i in (-90..=90).step_by(3) {
                let p = lonlat_to_sphere3d(lon, lat_i as f64, GRAT_RADIUS);
                let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
                if let Some(p0) = prev {
                    sb.b3.push_line(p0, v, grat_col);
                }
                prev = Some(v);
            }
        }
        // Parallels every 20 deg
        for lat_i in (-80..=80).step_by(20) {
            let lat = lat_i as f64;
            let mut prev: Option<Vec3> = None;
            for lon_i in (-180..=180).step_by(3) {
                let p = lonlat_to_sphere3d(lon_i as f64, lat, GRAT_RADIUS);
                let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
                if let Some(p0) = prev {
                    sb.b3.push_line(p0, v, grat_col);
                }
                prev = Some(v);
            }
        }
    }

    if show_coastlines {
        let coast_col = color_to_arr(Color::from_hex("#4A5568").unwrap(), 1.0);
        for &poly in world_coastlines() {
            for edge in poly.windows(2) {
                let (lon0, lat0) = edge[0];
                let (lon1, lat1) = edge[1];
                push_spherical_polyline_segment(
                    &mut sb.b3,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    COAST_RADIUS,
                    coast_col,
                    None,
                );
            }
        }
    }

    if show_rivers {
        let river_col = color_to_arr(Color::from_hex("#4A90D9").unwrap(), 0.9);
        for &poly in world_rivers() {
            for edge in poly.windows(2) {
                let (lon0, lat0) = edge[0];
                let (lon1, lat1) = edge[1];
                push_spherical_polyline_segment(
                    &mut sb.b3,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    RIVER_RADIUS,
                    river_col,
                    None,
                );
            }
        }
    }

    if show_borders {
        let border_col = color_to_arr(Color::from_hex("#64748B").unwrap(), 0.85);
        for &poly in world_borders() {
            for edge in poly.windows(2) {
                let (lon0, lat0) = edge[0];
                let (lon1, lat1) = edge[1];
                push_spherical_polyline_segment(
                    &mut sb.b3,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    BORDER_RADIUS,
                    border_col,
                    None,
                );
            }
        }
    }

    for series in &ax.series {
        if let SeriesSpec::Line {
            x, y, color, alpha, ..
        } = series
        {
            let n = x.len().min(y.len());
            let col = color_to_arr(*color, *alpha);
            for i in 1..n {
                if x[i - 1].is_finite()
                    && y[i - 1].is_finite()
                    && x[i].is_finite()
                    && y[i].is_finite()
                {
                    push_spherical_polyline_segment(
                        &mut sb.b3,
                        x[i - 1],
                        y[i - 1],
                        x[i],
                        y[i],
                        OVERLAY_RADIUS,
                        col,
                        Some((view_dir, line_min_dot)),
                    );
                }
            }
        }
    }
    let line_end = sb.b3.idx_pos();

    sb.items.push(SceneItem::BatchGlobe(DrawBatchGlobe {
        axes_id: ax.id,
        plot_box: pb,
        camera: effective_camera.clone(),
        ocean_color: color_to_arr(eff_ocean, eff_ocean.a),
        land_color: color_to_arr(eff_land, eff_land.a),
        globe_range: globe_start..globe_end,
        solid_range: solid_start..solid_end,
        line_range: line_start..line_end,
    }));

    // 4. Crisp circular 2D horizon border ring matching the projected sphere silhouette pixel-for-pixel
    if let Some(horizon_r_pt) = globe_horizon_radius_pt(pb, &effective_camera, GLOBE_RADIUS) {
        sb.begin_2d(Some(pb));
        let border_col = color_to_arr(Color::from_hex("#22252A").unwrap(), 1.0);
        push_circle_outline(
            &mut sb.b2,
            pb.center_x(),
            pb.center_y(),
            horizon_r_pt,
            192,
            0.85,
            border_col,
        );
        sb.flush_2d();
    }

    Ok(())
}
