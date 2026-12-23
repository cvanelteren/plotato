use super::paths::{append_closed_ring, append_mapped_polyline, render_geo_feature_lines};
use super::series::render_geo_series;
use crate::SvgError;
use crate::markers::push_marker;
use crate::util::{DataMapper2D, push_opacity_attr, resolve_vmin_vmax};
use plotato_core::{AxesSpec, Camera3D, FigureSpec, ScaleKind, SeriesSpec};
use plotato_geo::{
    GeoProjection, graticule_lines, lonlat_to_sphere3d, project_lonlat_shifted, projection_bounds,
    world_borders, world_coastlines, world_rivers,
};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{Color, MarkerShape, Theme};
use std::collections::HashSet;
use std::f64::consts::TAU;
use std::fmt::Write as _;

struct OrthoBasis {
    view_dir: [f64; 3],
    east: [f64; 3],
    north: [f64; 3],
}

impl OrthoBasis {
    fn new(center_lon: f64, center_lat: f64) -> Option<Self> {
        if !center_lon.is_finite() || !center_lat.is_finite() {
            return None;
        }
        let lon0 = center_lon.to_radians();
        let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
        Some(Self {
            view_dir: [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()],
            east: [-lon0.sin(), lon0.cos(), 0.0],
            north: [
                -lat0.sin() * lon0.cos(),
                -lat0.sin() * lon0.sin(),
                lat0.cos(),
            ],
        })
    }

    #[inline]
    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    fn project(&self, p: [f64; 3]) -> [f64; 2] {
        [Self::dot3(p, self.east), Self::dot3(p, self.north)]
    }

    #[inline]
    fn horizon_intersection(&self, a: [f64; 3], da: f64, b: [f64; 3], db: f64) -> [f64; 2] {
        let denom = da - db;
        let t = if denom.abs() < 1e-15 {
            0.5
        } else {
            (da / denom).clamp(0.0, 1.0)
        };
        let p = [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ];
        let q = self.project(p);
        let len = q[0].hypot(q[1]).max(1e-12);
        [q[0] / len, q[1] / len]
    }

    #[inline]
    fn inverse_horizon_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        let p3 = [
            x * self.east[0] + y * self.north[0],
            x * self.east[1] + y * self.north[1],
            x * self.east[2] + y * self.north[2],
        ];
        let lat_deg = p3[2].clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = p3[1].atan2(p3[0]).to_degrees();
        (lon_deg, lat_deg)
    }
}

pub(super) struct ClippedOrthoPoly {
    pub(super) fills: Vec<Vec<[f64; 2]>>,
    pub(super) arcs: Vec<Vec<[f64; 2]>>,
}

/// Exact front-hemisphere clip of a spherical `(lon_deg, lat_deg)` polygon under Orthographic
/// projection, closing horizon crossings smoothly along the circular limb inside land.
pub(super) fn orthographic_clip_polygon(
    poly: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> ClippedOrthoPoly {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    };

    let mut n = poly.len();
    if n >= 2
        && (poly[0].0 - poly[n - 1].0).abs() < 1e-9
        && (poly[0].1 - poly[n - 1].1).abs() < 1e-9
    {
        n -= 1;
    }
    if n < 3 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    let pts3: Vec<[f64; 3]> = poly[..n]
        .iter()
        .map(|&(lon, lat)| lonlat_to_sphere3d(lon, lat, 1.0))
        .collect();
    let dots: Vec<f64> = pts3
        .iter()
        .map(|&p| OrthoBasis::dot3(p, basis.view_dir))
        .collect();

    if dots.iter().all(|&d| d < 0.0) {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    if dots.iter().all(|&d| d >= 0.0) {
        let mut ring: Vec<[f64; 2]> = pts3.iter().map(|&p| basis.project(p)).collect();
        ring.push(ring[0]);

        let mut arcs = Vec::new();
        let mut cur_arc: Vec<[f64; 2]> = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            // Skip artificial pole-cut segments in Antarctica
            if poly[i].1 <= -89.9 || poly[j].1 <= -89.9 {
                if cur_arc.len() >= 2 {
                    arcs.push(std::mem::take(&mut cur_arc));
                } else {
                    cur_arc.clear();
                }
                continue;
            }
            if cur_arc.is_empty() {
                cur_arc.push(ring[i]);
            }
            cur_arc.push(ring[j]);
        }
        if cur_arc.len() >= 2 {
            arcs.push(cur_arc);
        }

        return ClippedOrthoPoly {
            fills: vec![ring],
            arcs,
        };
    }

    let start = dots.iter().position(|&d| d < 0.0).unwrap_or(0);
    let mut front_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut stroke_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur_arc: Vec<[f64; 2]> = Vec::new();
    let mut cur_stroke: Vec<[f64; 2]> = Vec::new();

    for k in 0..n {
        let i = (start + k) % n;
        let j = (start + k + 1) % n;
        let da = dots[i];
        let db = dots[j];
        let pa = pts3[i];
        let pb = pts3[j];
        let is_pole_cut = poly[i].1 <= -89.9 || poly[j].1 <= -89.9;

        if da < 0.0 && db >= 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            let q_b = basis.project(pb);
            cur_arc = vec![q_int];
            if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                cur_arc.push(q_b);
            }
            if !is_pole_cut {
                cur_stroke = vec![q_int];
                if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                    cur_stroke.push(q_b);
                }
            } else {
                cur_stroke.clear();
            }
        } else if da >= 0.0 && db >= 0.0 {
            let q_b = basis.project(pb);
            if cur_arc
                .last()
                .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_b);
            }
            if is_pole_cut {
                if cur_stroke.len() >= 2 {
                    stroke_arcs.push(std::mem::take(&mut cur_stroke));
                } else {
                    cur_stroke.clear();
                }
            } else {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_b);
                }
            }
        } else if da >= 0.0 && db < 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            if cur_arc
                .last()
                .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_int);
            }
            if cur_arc.len() >= 2 {
                front_arcs.push(std::mem::take(&mut cur_arc));
            } else {
                cur_arc.clear();
            }
            if !is_pole_cut {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_int);
                }
            }
            if cur_stroke.len() >= 2 {
                stroke_arcs.push(std::mem::take(&mut cur_stroke));
            } else {
                cur_stroke.clear();
            }
        }
    }

    let m = front_arcs.len();
    if m == 0 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: stroke_arcs,
        };
    }

    let k2 = 2 * m;
    let mut angles = Vec::with_capacity(k2);
    for arc in &front_arcs {
        let p0 = arc[0];
        let p1 = *arc.last().unwrap();
        angles.push(p0[1].atan2(p0[0]).rem_euclid(TAU));
        angles.push(p1[1].atan2(p1[0]).rem_euclid(TAU));
    }

    let mut sorted: Vec<usize> = (0..k2).collect();
    sorted.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));

    let mut even_score = 0.0_f64;
    let mut odd_score = 0.0_f64;
    for idx in 0..k2 {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let d_ccw = if idx + 1 < k2 {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        if d_ccw <= 1e-12 {
            continue;
        }
        let mut hits = 0usize;
        for &frac in &[0.25_f64, 0.50, 0.75] {
            let mid = angles[u] + frac * d_ccw;
            let (mlon, mlat) = basis.inverse_horizon_lonlat(mid.cos(), mid.sin());
            if point_in_single_poly(mlon, mlat, poly) {
                hits += 1;
            }
        }
        if hits > 0 {
            let w = (hits as f64 / 3.0) * d_ccw;
            if idx % 2 == 0 {
                even_score += w;
            } else {
                odd_score += w;
            }
        }
    }

    let start_parity = if m == 1 && (even_score - odd_score).abs() < 1e-12 {
        let d0 = (angles[sorted[1]] - angles[sorted[0]]).max(0.0);
        let d1 = (TAU - d0).max(0.0);
        if d0 <= d1 { 0 } else { 1 }
    } else if even_score >= odd_score {
        0
    } else {
        1
    };

    let mut partner = vec![(0usize, 0.0_f64); k2];
    for idx in (start_parity..k2).step_by(2) {
        let next_idx = (idx + 1) % k2;
        let u = sorted[idx];
        let v = sorted[next_idx];
        let d_ccw = if next_idx > idx {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        partner[u] = (v, d_ccw);
        partner[v] = (u, -d_ccw);
    }

    let mut visited = vec![false; m];
    let mut fills = Vec::new();
    for start_arc in 0..m {
        if visited[start_arc] {
            continue;
        }
        let mut ring = Vec::new();
        let mut cur_ep = 2 * start_arc;
        loop {
            let cur_arc = cur_ep / 2;
            if visited[cur_arc] {
                break;
            }
            visited[cur_arc] = true;
            if cur_ep.is_multiple_of(2) {
                ring.extend_from_slice(&front_arcs[cur_arc]);
            } else {
                ring.extend(front_arcs[cur_arc].iter().rev().copied());
            }
            let exit_ep = cur_ep ^ 1;
            let (next_ep, sweep) = partner[exit_ep];
            let a0 = angles[exit_ep];
            let n_steps = ((sweep.abs().to_degrees() / 3.0).ceil() as usize).clamp(1, 64);
            for step in 1..n_steps {
                let a = a0 + sweep * (step as f64) / (n_steps as f64);
                ring.push([a.cos(), a.sin()]);
            }
            cur_ep = next_ep;
        }
        if ring.len() >= 3 {
            fills.push(ring);
        }
    }

    ClippedOrthoPoly {
        fills,
        arcs: stroke_arcs,
    }
}

pub(super) fn orthographic_clip_polyline(
    pts: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> Vec<Vec<[f64; 2]>> {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return Vec::new();
    };
    let mut segs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();

    for pair in pts.windows(2) {
        let (lon0, lat0) = pair[0];
        let (lon1, lat1) = pair[1];
        if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            continue;
        }
        let pa = lonlat_to_sphere3d(lon0, lat0, 1.0);
        let pb = lonlat_to_sphere3d(lon1, lat1, 1.0);
        let da = OrthoBasis::dot3(pa, basis.view_dir);
        let db = OrthoBasis::dot3(pb, basis.view_dir);

        if da >= 0.0 && db >= 0.0 {
            if cur.is_empty() {
                cur.push(basis.project(pa));
            }
            cur.push(basis.project(pb));
        } else if da >= 0.0 && db < 0.0 {
            if cur.is_empty() {
                cur.push(basis.project(pa));
            }
            cur.push(basis.horizon_intersection(pa, da, pb, db));
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        } else if da < 0.0 && db >= 0.0 {
            cur.clear();
            cur.push(basis.horizon_intersection(pa, da, pb, db));
            cur.push(basis.project(pb));
        } else if cur.len() >= 2 {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

pub(super) fn project_geo_polyline_with_speeds(
    pts: &[[f64; 2]],
    speeds: &[f64],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<([f64; 2], f64)>> {
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        let Some(basis) = OrthoBasis::new(ortho_lon, ortho_lat) else {
            return Vec::new();
        };
        let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
        let mut cur: Vec<([f64; 2], f64)> = Vec::new();
        for idx in 0..pts.len().saturating_sub(1) {
            let [lon0, lat0] = pts[idx];
            let [lon1, lat1] = pts[idx + 1];
            let s0 = speeds.get(idx).copied().unwrap_or(0.0);
            let s1 = speeds.get(idx + 1).copied().unwrap_or(s0);
            if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                continue;
            }
            let pa = lonlat_to_sphere3d(lon0, lat0, 1.0);
            let pb = lonlat_to_sphere3d(lon1, lat1, 1.0);
            let da = OrthoBasis::dot3(pa, basis.view_dir);
            let db = OrthoBasis::dot3(pb, basis.view_dir);
            if da >= 0.0 && db >= 0.0 {
                if cur.is_empty() {
                    cur.push((basis.project(pa), s0));
                }
                cur.push((basis.project(pb), s1));
            } else if da >= 0.0 && db < 0.0 {
                if cur.is_empty() {
                    cur.push((basis.project(pa), s0));
                }
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((
                    basis.horizon_intersection(pa, da, pb, db),
                    s0 + t * (s1 - s0),
                ));
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            } else if da < 0.0 && db >= 0.0 {
                cur.clear();
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((
                    basis.horizon_intersection(pa, da, pb, db),
                    s0 + t * (s1 - s0),
                ));
                cur.push((basis.project(pb), s1));
            } else if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            segs.push(cur);
        }
        return segs;
    }

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p);
    let jump_y = 0.45 * (ymax_p - ymin_p);
    let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
    let mut cur: Vec<([f64; 2], f64)> = Vec::new();
    for (idx, &[lon, lat]) in pts.iter().enumerate() {
        let sp = speeds.get(idx).copied().unwrap_or(0.0);
        if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon) {
            if let Some(&(prev, _)) = cur.last()
                && ((p[0] - prev[0]).abs() > jump_x || (p[1] - prev[1]).abs() > jump_y)
            {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            cur.push((p, sp));
        } else if cur.len() >= 2 {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

pub(crate) fn globe_disc_rect(plot_box: Rect) -> Rect {
    let size = plot_box.width.min(plot_box.height).max(0.0);
    let radius_pt = 0.44 * size; // ~88% diameter inside square plot_box
    let cx = plot_box.center_x();
    let cy = plot_box.center_y();
    Rect::new(
        cx - radius_pt,
        cy - radius_pt,
        2.0 * radius_pt,
        2.0 * radius_pt,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn render_axes_globe_3d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    camera: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
    show_borders: bool,
    show_rivers: bool,
    ocean_color: Color,
    land_color: Color,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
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

    let disc_box = globe_disc_rect(pb);
    let radius_pt = 0.5 * disc_box.width;
    if !radius_pt.is_finite() || radius_pt <= 0.0 {
        return Ok(());
    }
    let cx = disc_box.center_x();
    let cy = disc_box.center_y();

    let projection = GeoProjection::Orthographic {
        center_lon: camera.azim_deg,
        center_lat: camera.elev_deg,
    };
    let mapper = DataMapper2D {
        plot_box: disc_box,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
        color_norm: &ax.config.color_norm,
    };

    let globe_clip_id = format!("{clip_id}-globe");
    let grad_id = format!("{clip_id}-globe-ocean");
    let hi_col = ocean_color.lerp(Color::WHITE, 0.22);
    let mid_col = ocean_color;
    let rim_col = ocean_color.lerp(Color::from_rgba8(15, 23, 42, 255), 0.14);

    let _ = write!(
        out,
        "<defs>\n  <clipPath id=\"{globe_clip_id}\"><circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\"/></clipPath>\n  <radialGradient id=\"{grad_id}\" cx=\"38%\" cy=\"34%\" r=\"65%\">\n    <stop offset=\"0%\" stop-color=\"{}\"",
        hi_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    let _ = write!(
        out,
        "/>\n    <stop offset=\"65%\" stop-color=\"{}\"",
        mid_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    let _ = write!(
        out,
        "/>\n    <stop offset=\"100%\" stop-color=\"{}\"",
        rim_col.to_svg_rgb()
    );
    push_opacity_attr(out, "stop-opacity", ocean_color.a);
    out.push_str("/>\n  </radialGradient>\n</defs>\n");

    // 1. Ocean circular disc with subtle publication radial highlight
    if ocean_color.a > 0.0 {
        let _ = writeln!(
            out,
            "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\" fill=\"url(#{grad_id})\" stroke=\"none\"/>"
        );
    }

    // 2. Clipped globe interior: graticules, land polygons, coastlines, data overlays
    let _ = writeln!(out, "<g clip-path=\"url(#{globe_clip_id})\">");

    if show_graticules {
        let grat = graticule_lines(projection, 20.0, 20.0);
        let mut grat_d = String::new();
        for seg in &grat {
            append_mapped_polyline(&mut grat_d, seg, &mapper);
        }
        if !grat_d.is_empty() {
            let gcol = theme.grid_color;
            let _ = write!(
                out,
                "<path d=\"{grat_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.45\"",
                gcol.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", 0.22);
            out.push_str("/>\n");
        }
    }

    if show_coastlines {
        let mut land_d = String::new();
        let mut coast_d = String::new();
        for poly in world_coastlines() {
            let clipped = orthographic_clip_polygon(poly, camera.azim_deg, camera.elev_deg);
            if land_color.a > 0.0 {
                for ring in &clipped.fills {
                    append_closed_ring(&mut land_d, ring, &mapper);
                }
            }
            for seg in &clipped.arcs {
                append_mapped_polyline(&mut coast_d, seg, &mapper);
            }
        }
        if !land_d.is_empty() {
            let _ = write!(
                out,
                "<path d=\"{land_d}\" fill=\"{}\" stroke=\"none\"",
                land_color.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", land_color.a);
            out.push_str("/>\n");
        }
        if !coast_d.is_empty() {
            let coast_col = Color::from_rgba8(0x4A, 0x55, 0x68, 255);
            let _ = writeln!(
                out,
                "<path d=\"{coast_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.55\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>",
                coast_col.to_svg_rgb()
            );
        }
    }

    if show_rivers {
        render_geo_feature_lines(
            out,
            world_rivers(),
            projection,
            0.0,
            &mapper,
            Color::from_rgba8(0x4a, 0x90, 0xd9, 255),
            0.50,
        );
    }

    if show_borders {
        render_geo_feature_lines(
            out,
            world_borders(),
            projection,
            0.0,
            &mapper,
            Color::from_rgba8(0x64, 0x74, 0x8b, 255),
            0.40,
        );
    }

    // Data overlays projected onto the front hemisphere
    let basis = OrthoBasis::new(camera.azim_deg, camera.elev_deg);
    let mut globe_hatch_seen: HashSet<String> = HashSet::new();
    for &idx in series_order {
        let s = &ax.series[idx];
        match s {
            SeriesSpec::Line3D {
                x,
                y,
                z,
                color,
                linewidth,
                alpha,
                ..
            } => {
                if let Some(ref b) = basis {
                    let n = x.len().min(y.len()).min(z.len());
                    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
                    if *linewidth > 0.0 && eff_alpha > 0.0 && n >= 2 {
                        let mut path_d = String::new();
                        let mut started = false;
                        for i in 0..n {
                            if let Some(u) = map_globe_3d_unit(x[i], y[i], z[i])
                                && OrthoBasis::dot3(u, b.view_dir) >= 0.0
                            {
                                let p = b.project(u);
                                if let Some((sx, sy)) = mapper.map_point(p[0], p[1]) {
                                    if !started {
                                        if !path_d.is_empty() {
                                            path_d.push(' ');
                                        }
                                        let _ = write!(path_d, "M {sx:.2} {sy:.2}");
                                        started = true;
                                    } else {
                                        let _ = write!(path_d, " L {sx:.2} {sy:.2}");
                                    }
                                    continue;
                                }
                            }
                            started = false;
                        }
                        if !path_d.is_empty() {
                            let _ = write!(
                                out,
                                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                                color.to_svg_rgb()
                            );
                            push_opacity_attr(out, "stroke-opacity", eff_alpha);
                            out.push_str("/>\n");
                        }
                    }
                }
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
                if let Some(ref b) = basis {
                    let n = x.len().min(y.len()).min(z.len());
                    let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                        let cmap = spec.resolve_colormap(
                            colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                        )?;
                        let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                        Some((cv, cmap, lo, hi))
                    } else {
                        None
                    };
                    let default_area = theme.marker_size * theme.marker_size;
                    for i in 0..n {
                        let Some(u) = map_globe_3d_unit(x[i], y[i], z[i]) else {
                            continue;
                        };
                        if OrthoBasis::dot3(u, b.view_dir) < 0.0 {
                            continue;
                        }
                        let p = b.project(u);
                        let Some((sx, sy)) = mapper.map_point(p[0], p[1]) else {
                            continue;
                        };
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
                            let val = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !val.is_finite() {
                                continue;
                            }
                            cmap.sample(mapper.color_norm.normalize(val, lo, hi))
                        } else {
                            *color
                        };
                        push_marker(
                            out,
                            MarkerShape::Circle,
                            sx,
                            sy,
                            area.sqrt(),
                            pt_col,
                            Some(theme.axes_edgecolor),
                            0.35,
                            *alpha,
                        );
                    }
                }
            }
            _ => {
                render_geo_series(
                    out,
                    spec,
                    s,
                    projection,
                    0.0,
                    &mapper,
                    theme,
                    ax.config.hatch,
                    clip_id,
                    &mut globe_hatch_seen,
                )?;
            }
        }
    }

    out.push_str("</g>\n");

    // 3. Sharp outer circular horizon border
    let border_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(Color::from_rgba8(0x22, 0x25, 0x2A, 255));
    let _ = writeln!(
        out,
        "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius_pt:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.85\"/>",
        border_col.to_svg_rgb()
    );

    Ok(())
}

fn map_globe_3d_unit(x: f64, y: f64, z: f64) -> Option<[f64; 3]> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let norm = (x * x + y * y + z * z).sqrt();
    if norm <= 1.5 {
        if norm < 1e-12 {
            None
        } else {
            Some([x / norm, y / norm, z / norm])
        }
    } else {
        Some(lonlat_to_sphere3d(x, y, 1.0))
    }
}

fn point_in_single_poly(lon_deg: f64, lat_deg: f64, poly: &[(f64, f64)]) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
        return false;
    }
    if lat_deg <= -89.99 && poly.iter().any(|&(_, lat)| lat <= -89.9) {
        return true;
    }
    let lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % n];
        if (y1 > lat_deg) != (y2 > lat_deg) {
            let x_intersect = x1 + (lat_deg - y1) * (x2 - x1) / (y2 - y1);
            if lon < x_intersect {
                inside = !inside;
            }
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poly_signed_area_2d(ring: &[[f64; 2]]) -> f64 {
        let mut area = 0.0;
        for w in ring.windows(2) {
            area += w[0][0] * w[1][1] - w[1][0] * w[0][1];
        }
        if let (Some(first), Some(last)) = (ring.first(), ring.last()) {
            area += last[0] * first[1] - first[0] * last[1];
        }
        0.5 * area
    }

    #[test]
    fn orthographic_clip_polygon_closes_along_short_limb_without_slivers() {
        let coastlines = world_coastlines();
        // Test many camera centers including default (-55, 28), Europe/Atlantic views near Greenland,
        // polar views, and equatorial views.
        for &clat in &[-60.0, -30.0, 0.0, 15.0, 25.0, 28.0, 45.0, 70.0] {
            for clon in (-180..=165).step_by(15) {
                let clon = clon as f64;
                let basis = OrthoBasis::new(clon, clat).unwrap();
                for (p_idx, poly) in coastlines.iter().enumerate() {
                    let max_poly_lat = poly
                        .iter()
                        .map(|&(_, lat)| lat)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let clipped = orthographic_clip_polygon(poly, clon, clat);
                    for ring in &clipped.fills {
                        let area = poly_signed_area_2d(ring).abs();
                        assert!(
                            area < 0.65 * std::f64::consts::PI,
                            "polygon {p_idx} at ({clon}, {clat}) produced oversized clipped ring area {area:.3}"
                        );
                        if max_poly_lat < 84.5 {
                            for &[x, y] in ring {
                                let zc = (1.0 - x * x - y * y).max(0.0).sqrt();
                                let p3z =
                                    x * basis.east[2] + y * basis.north[2] + zc * basis.view_dir[2];
                                let pt_lat = p3z.clamp(-1.0, 1.0).asin().to_degrees();
                                assert!(
                                    pt_lat <= 85.0,
                                    "polygon {p_idx} (max_lat={max_poly_lat:.2}) at ({clon}, {clat}) bridged near north pole (lat={pt_lat:.2})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
