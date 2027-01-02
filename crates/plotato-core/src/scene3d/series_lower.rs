//! Shared Z-buffer / hardware 3D series lowering (`Scene3dSink` + `try_lower_3d_*`)
//! used by both `cpu_direct/scene3d.rs` and `tessellate/axes_3d.rs` / `globe3d.rs`.

use crate::CoreError;
use crate::norm::ColorNorm;
use crate::render_math::resolve_dashes_pt;
use crate::scene3d::Frame3D;
use crate::scene3d::clip::{
    ClipVert3d, clip_polygon_to_unit_cube, clip_segment_to_unit_cube, is_in_unit_cube,
};
use crate::spec::{FigureSpec, LayerSpec, SeriesSpec};
use glam::Vec3;
use plotato_style::{Color, Colormap, LineStyle, Theme};

/// Subdivide a continuous 3D unit-cube polyline into dashed segments measured in
/// projected 2D screen points via `frame`. Returns solid segments unchanged when undashed.
pub(crate) fn dash_3d_polyline_projected(
    pts: &[Vec3],
    frame: &Frame3D,
    linestyle: LineStyle,
    linewidth_pt: f64,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    cap_trim_pt: f64,
) -> Vec<[Vec3; 2]> {
    if pts.len() < 2 || (linestyle == LineStyle::None && dash_pattern.is_none()) {
        return Vec::new();
    }
    let (dashes, _) = resolve_dashes_pt(linestyle, linewidth_pt, dash_pattern);
    if dashes.is_empty() {
        return pts.windows(2).map(|w| [w[0], w[1]]).collect();
    }
    let cycle: f64 = dashes.iter().sum();
    if cycle <= 0.0 {
        return pts.windows(2).map(|w| [w[0], w[1]]).collect();
    }
    let vp = frame.view_proj();
    let mut cum: Vec<f64> = Vec::with_capacity(pts.len());
    cum.push(0.0);
    let mut prev_s = frame.project_pt_with_vp(vp, pts[0]);
    for &p in &pts[1..] {
        let cur_s = frame.project_pt_with_vp(vp, p);
        let d = (cur_s[0] - prev_s[0]).hypot(cur_s[1] - prev_s[1]);
        let next = cum[cum.len() - 1] + if d.is_finite() { d } else { 0.0 };
        cum.push(next);
        prev_s = cur_s;
    }
    let total_pt = cum[cum.len() - 1];
    if !total_pt.is_finite() || total_pt <= 1e-6 {
        return Vec::new();
    }

    let sample_at = |dist: f64| -> Vec3 {
        if dist <= 0.0 {
            return pts[0];
        }
        if dist >= total_pt {
            return pts[pts.len() - 1];
        }
        let idx = cum.partition_point(|&c| c <= dist).saturating_sub(1);
        let k = idx.min(pts.len() - 2);
        let seg_span = cum[k + 1] - cum[k];
        let t = if seg_span > 1e-9 {
            ((dist - cum[k]) / seg_span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        pts[k].lerp(pts[k + 1], t as f32)
    };

    let raw_off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
    let mut phase = raw_off.rem_euclid(cycle);
    let mut dash_idx = 0usize;
    let mut drawing = true;
    while phase >= dashes[dash_idx] {
        phase -= dashes[dash_idx];
        dash_idx = (dash_idx + 1) % dashes.len();
        drawing = !drawing;
    }
    let mut rem_in_dash = dashes[dash_idx] - phase;
    let mut pos = 0.0_f64;
    let mut out = Vec::new();
    let trim = cap_trim_pt.max(0.0);

    while pos < total_pt - 1e-6 {
        let step = rem_in_dash.min(total_pt - pos);
        let next_pos = pos + step;
        if drawing && step > 1e-5 {
            let trim_s = if pos > 1e-6 {
                trim.min(0.42 * step)
            } else {
                0.0
            };
            let trim_e = if next_pos < total_pt - 1e-6 {
                trim.min(0.42 * step)
            } else {
                0.0
            };
            let a_dist = pos + trim_s;
            let b_dist = next_pos - trim_e;
            if b_dist > a_dist + 1e-5 {
                let mut cur_p = sample_at(a_dist);
                let first_k = cum.partition_point(|&c| c <= a_dist + 1e-6);
                let mut k = first_k;
                while k < pts.len() && cum[k] < b_dist - 1e-6 {
                    out.push([cur_p, pts[k]]);
                    cur_p = pts[k];
                    k += 1;
                }
                let end_p = sample_at(b_dist);
                if (end_p - cur_p).length_squared() > 1e-12 {
                    out.push([cur_p, end_p]);
                }
            }
        }
        pos = next_pos;
        rem_in_dash -= step;
        if rem_in_dash <= 1e-7 {
            dash_idx = (dash_idx + 1) % dashes.len();
            drawing = !drawing;
            rem_in_dash = dashes[dash_idx];
        }
    }
    out
}

/// Lowered 3D surface grid in normalized unit-cube space `[-0.5, 0.5]^3`.
#[derive(Debug, Clone)]
pub struct SurfaceGrid3d {
    pub sr: usize,
    pub sc: usize,
    pub positions: Vec<Option<Vec3>>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<Color>,
    pub pre_shaded: bool,
    pub alpha: f32,
}

/// Sink for Z-buffered / hardware 3D series lowering (`cpu_direct`, `wgpu`).
pub trait Scene3dSink {
    /// Maximum grid dimension per axis for `Surface3D` tessellation (`None` = full resolution).
    fn max_surface_dim(&self) -> Option<usize> {
        None
    }

    /// Maximum grid dimension per axis for `Surface3D` wireframe lines (`None` = full resolution).
    fn max_wireframe_dim(&self) -> Option<usize> {
        None
    }

    /// Offset applied along the camera eye direction to lift wireframes off the surface.
    fn wireframe_eye_nudge(&self) -> Vec3 {
        Vec3::ZERO
    }

    /// If `true`, unknown colormaps return `Err(CoreError)`; otherwise fall back to viridis.
    fn strict_colormap(&self) -> bool {
        false
    }

    /// Notify sink whether the upcoming solid series contains translucent colors.
    fn begin_solid(&mut self, _translucent: bool) {}

    /// Handle a `SeriesSpec::Layer` inside a 3D axes.
    fn on_layer(&mut self, _layer: &LayerSpec) -> Result<(), CoreError> {
        Ok(())
    }

    /// Emit a lowered `Surface3D` grid.
    fn surface_grid(&mut self, grid: SurfaceGrid3d);

    /// Emit a single `Mesh3D` triangle with unit-cube positions, flat normal, and per-vertex colors.
    fn mesh_triangle(&mut self, verts: [Vec3; 3], normal: Vec3, colors: [Color; 3], alpha: f32);

    /// Emit lowered `Scatter3D` points `(unit_pos, area_pt2, color)` with raw input count and `alpha`.
    fn scatter_points(&mut self, points: Vec<(Vec3, f64, Color)>, raw_count: usize, alpha: f32);

    /// Radius (in pt) added past each endpoint by line caps (e.g. `0.5 * linewidth` for round
    /// capsules) so dashed 3D segments trim cleanly and preserve gap width.
    fn line_cap_radius_pt(&self, _linewidth: f64) -> f64 {
        0.0
    }

    /// Emit a `Line3D` segment in unit-cube space.
    fn line_segment(&mut self, a: Vec3, b: Vec3, color: Color, linewidth: f64, alpha: f32);

    /// Emit a `Surface3D` wireframe segment in unit-cube space.
    fn wireframe_segment(&mut self, a: Vec3, b: Vec3, alpha: f32);
}

fn resolve_cmap_3d(spec: &FigureSpec, name: &str, strict: bool) -> Result<Colormap, CoreError> {
    if strict {
        spec.resolve_colormap(name)
    } else {
        Ok(spec.resolve_colormap(name).unwrap_or_else(|_| {
            Colormap::by_name("viridis")
                .unwrap_or_else(|_| Colormap::from_stops("fallback", &[Color::BLACK, Color::WHITE]))
        }))
    }
}

fn resolve_vmin_vmax_3d(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

fn strided_indices(n: usize, max_dim: Option<usize>) -> Vec<usize> {
    match max_dim {
        Some(limit) => {
            let step = (n / limit).max(1);
            let mut idx: Vec<usize> = (0..n).step_by(step).collect();
            if *idx.last().unwrap_or(&0) != n - 1 {
                idx.push(n - 1);
            }
            idx
        }
        None => (0..n).collect(),
    }
}

/// Return `true` when `series` is a standard 3D series supported by software Z-buffer rendering.
pub fn is_standard_3d_series_supported<F: FnOnce(&LayerSpec) -> bool>(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
    layer_supported: F,
) -> bool {
    match series {
        SeriesSpec::Surface3D { colormap, .. } => spec.resolve_colormap(colormap).is_ok(),
        SeriesSpec::Mesh3D { .. } | SeriesSpec::Line3D { .. } => true,
        SeriesSpec::Scatter3D {
            c_values, colormap, ..
        } => {
            if c_values.is_some() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                spec.resolve_colormap(name).is_ok()
            } else {
                true
            }
        }
        SeriesSpec::Layer(l) => layer_supported(l),
        _ => false,
    }
}

/// Lower solid 3D series (`Layer`, `Surface3D`, `Mesh3D`, `Scatter3D`) into `sink`.
/// Returns `Ok(true)` if `series` was handled.
pub fn try_lower_3d_solid_series(
    spec: &FigureSpec,
    series: &SeriesSpec,
    frame: &Frame3D,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut impl Scene3dSink,
) -> Result<bool, CoreError> {
    match series {
        SeriesSpec::Layer(l) => {
            sink.on_layer(l)?;
            Ok(true)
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
            sink.begin_solid(*alpha < 0.999);
            if *nrows < 2 || *ncols < 2 || nrows.checked_mul(*ncols) != Some(z.len()) {
                return Ok(true);
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == z.len() && y.len() == z.len();
            if !is_1d && !is_2d {
                return Ok(true);
            }
            let valid_vc = vertex_colors.as_deref().filter(|vc| vc.len() == z.len());
            let cmap = if valid_vc.is_some() {
                None
            } else {
                Some(resolve_cmap_3d(spec, colormap, sink.strict_colormap())?)
            };
            let (lo, hi) = resolve_vmin_vmax_3d(z, *vmin, *vmax);
            let row_idx = strided_indices(*nrows, sink.max_surface_dim());
            let col_idx = strided_indices(*ncols, sink.max_surface_dim());
            let sr = row_idx.len();
            let sc = col_idx.len();

            let mut positions: Vec<Option<Vec3>> = Vec::with_capacity(sr * sc);
            let mut colors: Vec<Color> = Vec::with_capacity(sr * sc);
            for &r in &row_idx {
                for &c in &col_idx {
                    let idx = r * *ncols + c;
                    let (xv, yv) = if is_1d {
                        (x[c], y[r])
                    } else {
                        (x[idx], y[idx])
                    };
                    let zv = z[idx];
                    positions.push(frame.to_unit([xv, yv, zv]));
                    let col = if zv.is_finite() {
                        if let Some(vc) = valid_vc {
                            vc[idx]
                        } else {
                            cmap.as_ref()
                                .map(|cm| cm.sample(color_norm.normalize(zv, lo, hi)))
                                .unwrap_or(Color::TRANSPARENT)
                        }
                    } else {
                        Color::TRANSPARENT
                    };
                    colors.push(col);
                }
            }

            let mut normals = vec![Vec3::ZERO; sr * sc];
            if valid_vc.is_none() {
                for r in 0..sr {
                    for c in 0..sc {
                        let idx = r * sc + c;
                        let Some(p) = positions[idx] else {
                            continue;
                        };
                        let pl = if c > 0 {
                            positions[r * sc + (c - 1)]
                        } else {
                            None
                        }
                        .unwrap_or(p);
                        let pr = if c + 1 < sc {
                            positions[r * sc + (c + 1)]
                        } else {
                            None
                        }
                        .unwrap_or(p);
                        let pd = if r > 0 {
                            positions[(r - 1) * sc + c]
                        } else {
                            None
                        }
                        .unwrap_or(p);
                        let pu = if r + 1 < sr {
                            positions[(r + 1) * sc + c]
                        } else {
                            None
                        }
                        .unwrap_or(p);
                        normals[idx] = (pr - pl).cross(pu - pd).normalize_or_zero();
                    }
                }
            }

            sink.surface_grid(SurfaceGrid3d {
                sr,
                sc,
                positions,
                normals,
                colors,
                pre_shaded: valid_vc.is_some(),
                alpha: *alpha,
            });
            Ok(true)
        }
        SeriesSpec::Mesh3D {
            vertices,
            indices,
            vertex_colors,
            face_color,
            alpha,
            ..
        } => {
            let has_translucent = if let Some(vc) = vertex_colors.as_deref() {
                vc.iter().any(|c| c.a * *alpha < 0.999)
            } else {
                face_color.a * *alpha < 0.999
            };
            sink.begin_solid(has_translucent);
            for &[i0, i1, i2] in indices {
                let (Some(&v0), Some(&v1), Some(&v2)) = (
                    vertices.get(i0 as usize),
                    vertices.get(i1 as usize),
                    vertices.get(i2 as usize),
                ) else {
                    continue;
                };
                let (Some(n0), Some(n1), Some(n2)) =
                    (frame.to_unit(v0), frame.to_unit(v1), frame.to_unit(v2))
                else {
                    continue;
                };
                let normal = (n1 - n0).cross(n2 - n0).normalize_or_zero();
                let colors = if let Some(vc) = vertex_colors.as_deref()
                    && let (Some(&ca), Some(&cb), Some(&cc)) = (
                        vc.get(i0 as usize),
                        vc.get(i1 as usize),
                        vc.get(i2 as usize),
                    ) {
                    [ca, cb, cc]
                } else {
                    [*face_color, *face_color, *face_color]
                };
                if is_in_unit_cube(n0) && is_in_unit_cube(n1) && is_in_unit_cube(n2) {
                    sink.mesh_triangle([n0, n1, n2], normal, colors, *alpha);
                } else {
                    let poly = clip_polygon_to_unit_cube(&[
                        ClipVert3d {
                            pos: n0,
                            normal,
                            color: colors[0],
                        },
                        ClipVert3d {
                            pos: n1,
                            normal,
                            color: colors[1],
                        },
                        ClipVert3d {
                            pos: n2,
                            normal,
                            color: colors[2],
                        },
                    ]);
                    for k in 1..poly.len().saturating_sub(1) {
                        sink.mesh_triangle(
                            [poly[0].pos, poly[k].pos, poly[k + 1].pos],
                            normal,
                            [poly[0].color, poly[k].color, poly[k + 1].color],
                            *alpha,
                        );
                    }
                }
            }
            Ok(true)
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
            let is_translucent = *alpha < 0.999 || (c_values.is_none() && color.a < 0.999);
            sink.begin_solid(is_translucent);
            let n = x.len().min(y.len()).min(z.len());
            if n == 0 {
                return Ok(true);
            }
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                let cmap = resolve_cmap_3d(spec, name, sink.strict_colormap())?;
                let (lo, hi) = resolve_vmin_vmax_3d(cv, *vmin, *vmax);
                Some((cv, cmap, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            let mut points = Vec::with_capacity(n);
            for i in 0..n {
                let Some(center) = frame.to_unit([x[i], y[i], z[i]]) else {
                    continue;
                };
                if !is_in_unit_cube(center) {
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
                    cmap.sample(color_norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                points.push((center, area, pt_col));
            }
            sink.scatter_points(points, n, *alpha);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Lower 3D line series (`Line3D` and `Surface3D { wireframe: true }`) into `sink`.
/// Returns `true` if `series` was handled.
pub fn try_lower_3d_line_series(
    series: &SeriesSpec,
    frame: &Frame3D,
    sink: &mut impl Scene3dSink,
) -> bool {
    match series {
        SeriesSpec::Line3D {
            x,
            y,
            z,
            color,
            linewidth,
            alpha,
            linestyle,
            dash_pattern,
            dash_offset,
            ..
        } => {
            if *linestyle == LineStyle::None && dash_pattern.is_none() {
                return true;
            }
            let n = x.len().min(y.len()).min(z.len());
            let mut run: Vec<Vec3> = Vec::with_capacity(n);
            let flush = |pts: &mut Vec<Vec3>, sink: &mut dyn Scene3dSink| {
                if pts.len() >= 2 {
                    let cap_trim = sink.line_cap_radius_pt(*linewidth);
                    for [p0, p1] in dash_3d_polyline_projected(
                        pts,
                        frame,
                        *linestyle,
                        *linewidth,
                        dash_pattern.as_deref(),
                        *dash_offset,
                        cap_trim,
                    ) {
                        sink.line_segment(p0, p1, *color, *linewidth, *alpha);
                    }
                }
                pts.clear();
            };
            let mut prev: Option<Vec3> = None;
            for i in 0..n {
                if let Some(cur) = frame.to_unit([x[i], y[i], z[i]]) {
                    if let Some(p0) = prev {
                        if let Some((ca, cb)) = clip_segment_to_unit_cube(p0, cur) {
                            if run
                                .last()
                                .is_none_or(|last| (*last - ca).length_squared() > 1e-10)
                            {
                                flush(&mut run, sink);
                                run.push(ca);
                            }
                            run.push(cb);
                        } else {
                            flush(&mut run, sink);
                        }
                    }
                    prev = Some(cur);
                } else {
                    flush(&mut run, sink);
                    prev = None;
                }
            }
            flush(&mut run, sink);
            true
        }
        SeriesSpec::Surface3D {
            x,
            y,
            z,
            nrows,
            ncols,
            wireframe: true,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || nrows.checked_mul(*ncols) != Some(z.len()) {
                return true;
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == z.len() && y.len() == z.len();
            if !is_1d && !is_2d {
                return true;
            }
            let nudge = sink.wireframe_eye_nudge();
            let row_idx = strided_indices(*nrows, sink.max_wireframe_dim());
            let col_idx = strided_indices(*ncols, sink.max_wireframe_dim());
            let get_p = |r: usize, c: usize| -> Option<Vec3> {
                let idx = r * *ncols + c;
                let (xv, yv) = if is_1d {
                    (x[c], y[r])
                } else {
                    (x[idx], y[idx])
                };
                frame.to_unit([xv, yv, z[idx]]).map(|p| p + nudge)
            };
            for ri in 0..row_idx.len() {
                let r = row_idx[ri];
                for ci in 0..col_idx.len() {
                    let c = col_idx[ci];
                    let Some(p) = get_p(r, c) else {
                        continue;
                    };
                    if ci + 1 < col_idx.len()
                        && let Some(pr) = get_p(r, col_idx[ci + 1])
                        && let Some((ca, cb)) = clip_segment_to_unit_cube(p - nudge, pr - nudge)
                    {
                        sink.wireframe_segment(ca + nudge, cb + nudge, *alpha);
                    }
                    if ri + 1 < row_idx.len()
                        && let Some(pd) = get_p(row_idx[ri + 1], c)
                        && let Some((ca, cb)) = clip_segment_to_unit_cube(p - nudge, pd - nudge)
                    {
                        sink.wireframe_segment(ca + nudge, cb + nudge, *alpha);
                    }
                }
            }
            true
        }
        _ => false,
    }
}
