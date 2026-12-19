use crate::SvgError;
use crate::markers::push_marker;
use crate::util::{
    DataMapper2D, push_dash_attr, push_opacity_attr, resolve_vmin_vmax,
};
use megaplot_core::{AxesSpec, Camera3D, ScaleKind, SeriesSpec};
use megaplot_geo::{
    GeoProjection, graticule_lines, lonlat_to_sphere3d, point_in_land, project_lonlat,
    project_polyline_lonlat, projection_boundary, world_coastlines,
};
use megaplot_layout::{AxesLayout, Rect};
use megaplot_style::{Color, Colormap, LineStyle, MarkerShape, Theme};
use std::f64::consts::TAU;
use std::fmt::Write as _;

pub fn render_axes_geo(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    projection: GeoProjection,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Option<Color>,
    land_color: Option<Color>,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
) -> Result<(), SvgError> {
    let mapper = DataMapper2D {
        plot_box: al.plot_box,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };

    let boundary = projection_boundary(projection);
    let boundary_d = build_closed_path(&boundary, &mapper);
    if boundary_d.is_empty() {
        return Ok(());
    }

    let geo_clip_id = format!("{clip_id}-geo");
    let _ = writeln!(
        out,
        "<defs><clipPath id=\"{geo_clip_id}\"><path d=\"{boundary_d}\"/></clipPath></defs>"
    );

    // 1. Ocean fill inside projection boundary
    let ocean = ocean_color.unwrap_or_else(|| {
        ax.config
            .facecolor
            .unwrap_or_else(|| Color::from_rgba8(220, 235, 248, 255))
    });
    if ocean.a > 0.0 {
        let _ = write!(
            out,
            "<path d=\"{boundary_d}\" fill=\"{}\" stroke=\"none\"",
            ocean.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", ocean.a);
        out.push_str("/>\n");
    }

    // 2. Clipped map content: graticules, land/coastlines, data overlays
    let _ = writeln!(out, "<g clip-path=\"url(#{geo_clip_id})\">");

    if show_graticules {
        let grat = graticule_lines(projection, 30.0, 30.0);
        let mut grat_d = String::new();
        for seg in &grat {
            append_mapped_polyline(&mut grat_d, seg, &mapper);
        }
        if !grat_d.is_empty() {
            let gcol = theme.grid_color;
            let galpha = (gcol.a * 0.24).clamp(0.05, 0.45);
            let _ = write!(
                out,
                "<path d=\"{grat_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.45\" stroke-dasharray=\"2.0,2.0\"",
                gcol.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", galpha);
            out.push_str("/>\n");
        }
    }

    if show_coastlines {
        let land = land_color.unwrap_or_else(|| Color::from_rgba8(235, 230, 220, 255));
        let coast_col = theme.axes_edgecolor;

        // Filled land polygons
        if land.a > 0.0 {
            let mut land_d = String::new();
            for poly in world_coastlines() {
                append_land_polygon_path(&mut land_d, poly, projection, &mapper);
            }
            if !land_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{land_d}\" fill=\"{}\" stroke=\"none\"",
                    land.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", land.a);
                out.push_str("/>\n");
            }
        }

        // Stroked coastlines
        if coast_col.a > 0.0 {
            let mut coast_d = String::new();
            if let GeoProjection::Orthographic {
                center_lon,
                center_lat,
            } = projection
            {
                for poly in world_coastlines() {
                    let clipped = orthographic_clip_polygon(poly, center_lon, center_lat);
                    for seg in &clipped.arcs {
                        append_mapped_polyline(&mut coast_d, seg, &mapper);
                    }
                }
            } else {
                for poly in world_coastlines() {
                    let segs = project_polyline_lonlat(poly, projection);
                    for seg in &segs {
                        append_mapped_polyline(&mut coast_d, seg, &mapper);
                    }
                }
            }
            if !coast_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{coast_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.55\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    coast_col.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", (coast_col.a * 0.78).clamp(0.0, 1.0));
                out.push_str("/>\n");
            }
        }
    }

    // Lon/Lat series overlays
    for &idx in series_order {
        render_geo_series(out, &ax.series[idx], projection, &mapper, theme)?;
    }

    out.push_str("</g>\n");

    // 3. Projection boundary border on top
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        let _ = write!(
            out,
            "<path d=\"{boundary_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\" stroke-linejoin=\"round\"",
            edge_col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", edge_col.a);
        out.push_str("/>\n");
    }

    Ok(())
}

fn build_closed_path(pts: &[[f64; 2]], mapper: &DataMapper2D<'_>) -> String {
    let mut d = String::new();
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                let _ = write!(d, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(d, " L {sx:.2} {sy:.2}");
            }
        }
    }
    if started {
        d.push_str(" Z");
    }
    d
}

fn append_mapped_polyline(out: &mut String, pts: &[[f64; 2]], mapper: &DataMapper2D<'_>) {
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
        } else {
            started = false;
        }
    }
}

fn append_land_polygon_path(
    out: &mut String,
    poly: &[(f64, f64)],
    projection: GeoProjection,
    mapper: &DataMapper2D<'_>,
) {
    if poly.len() < 3 {
        return;
    }

    if let GeoProjection::Orthographic {
        center_lon,
        center_lat,
    } = projection
    {
        let clipped = orthographic_clip_polygon(poly, center_lon, center_lat);
        for ring in &clipped.fills {
            append_closed_ring(out, ring, mapper);
        }
        return;
    }

    // Non-orthographic global projections: project all vertices directly in loop order.
    let mut started = false;
    let mut count = 0usize;
    for &(lon, lat) in poly {
        if let Some([px, py]) = project_lonlat(lon, lat, projection)
            && let Some((sx, sy)) = mapper.map_point(px, py)
        {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
            count += 1;
        }
    }
    if started && count >= 3 {
        out.push_str(" Z");
    }
}

fn append_closed_ring(out: &mut String, ring: &[[f64; 2]], mapper: &DataMapper2D<'_>) {
    if ring.len() < 3 {
        return;
    }
    let mut started = false;
    let mut count = 0usize;
    for &[px, py] in ring {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
            count += 1;
        }
    }
    if started && count >= 3 {
        out.push_str(" Z");
    }
}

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
            view_dir: [
                lat0.cos() * lon0.cos(),
                lat0.cos() * lon0.sin(),
                lat0.sin(),
            ],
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

struct ClippedOrthoPoly {
    fills: Vec<Vec<[f64; 2]>>,
    arcs: Vec<Vec<[f64; 2]>>,
}

/// Exact front-hemisphere clip of a spherical `(lon_deg, lat_deg)` polygon under Orthographic
/// projection, closing horizon crossings smoothly along the circular limb inside land.
fn orthographic_clip_polygon(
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
        let mut d_ccw = (angles[v] - angles[u]).rem_euclid(TAU);
        if d_ccw < 1e-9 && k2 == 2 {
            d_ccw = TAU;
        }
        let mid = angles[u] + 0.5 * d_ccw;
        let (mlon, mlat) = basis.inverse_horizon_lonlat(mid.cos(), mid.sin());
        if point_in_land(mlon, mlat) {
            if idx % 2 == 0 {
                even_score += d_ccw;
            } else {
                odd_score += d_ccw;
            }
        }
    }

    let start_parity = if m == 1 && (even_score - odd_score).abs() < 1e-12 {
        let d0 = (angles[sorted[1]] - angles[sorted[0]]).rem_euclid(TAU);
        let d1 = TAU - d0;
        if d0 <= d1 { 0 } else { 1 }
    } else if even_score >= odd_score {
        0
    } else {
        1
    };

    let mut partner = vec![(0usize, 0.0_f64); k2];
    for idx in (start_parity..k2).step_by(2) {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let mut d_ccw = (angles[v] - angles[u]).rem_euclid(TAU);
        if d_ccw < 1e-9 && k2 == 2 {
            d_ccw = TAU;
        }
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

fn orthographic_clip_polyline(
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

fn render_geo_series(
    out: &mut String,
    series: &SeriesSpec,
    projection: GeoProjection,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), SvgError> {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
            if *linestyle != LineStyle::None && *linewidth > 0.0 && eff_alpha > 0.0 {
                let pts: Vec<(f64, f64)> =
                    x[..n].iter().copied().zip(y[..n].iter().copied()).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon,
                    center_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, center_lon, center_lat)
                } else {
                    project_polyline_lonlat(&pts, projection)
                };
                let mut path_d = String::new();
                for seg in &segs {
                    append_mapped_polyline(&mut path_d, seg, mapper);
                }
                if !path_d.is_empty() {
                    let _ = write!(
                        out,
                        "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", eff_alpha);
                    push_dash_attr(out, *linestyle, *linewidth);
                    out.push_str("/>\n");
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                for i in 0..n {
                    if let Some([px, py]) = project_lonlat(x[i], y[i], projection)
                        && let Some((sx, sy)) = mapper.map_point(px, py)
                    {
                        push_marker(out, *marker, sx, sy, *markersize, *color, None, 0.0, *alpha);
                    }
                }
            }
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
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            if *marker == MarkerShape::None {
                return Ok(());
            }
            let n = x.len().min(y.len());
            if n == 0 {
                return Ok(());
            }
            let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                let cmap = Colormap::by_name(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cmap, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            for i in 0..n {
                let Some([px, py]) = project_lonlat(x[i], y[i], projection) else {
                    continue;
                };
                let Some((sx, sy)) = mapper.map_point(px, py) else {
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
                let diam = area.sqrt();
                let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cmap.sample(mapper.color_norm.normalize(v, lo, hi))
                } else {
                    *color
                };
                push_marker(
                    out, *marker, sx, sy, diam, pt_col, *edgecolor, *edgewidth, *alpha,
                );
            }
        }
        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            render_geo_quiver(
                out,
                x,
                y,
                u,
                v,
                *color,
                *scale,
                *linewidth,
                *head_length,
                *head_width,
                *alpha,
                projection,
                mapper,
            );
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_geo_quiver(
    out: &mut String,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    projection: GeoProjection,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt =
        (mapper.plot_box.width.min(mapper.plot_box.height) / ((n as f64).sqrt().max(2.0) * 1.4))
            .clamp(10.0, 26.0);
    let lw = linewidth.max(0.6);
    let eps = 0.05;

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat(lon[i], lat[i], projection) else {
            continue;
        };
        let Some((sx, sy)) = mapper.map_point(p0x, p0y) else {
            continue;
        };

        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some([p1x, p1y]) = project_lonlat(lon[i] + u[i] * s, lat[i] + v[i] * s, projection)
                && let Some((ex, ey)) = mapper.map_point(p1x, p1y)
            {
                (ex, ey)
            } else {
                continue;
            }
        } else {
            // Local tangent basis from small lon/lat steps
            let dl = if lon[i] + eps > 180.0 { -eps } else { eps };
            let da = if lat[i] + eps > 89.5 { -eps } else { eps };
            let ex_dir = project_lonlat(lon[i] + dl, lat[i], projection)
                .and_then(|p| mapper.map_point(p[0], p[1]))
                .map(|(px, py)| {
                    let sign = dl.signum();
                    let dx = (px - sx) * sign;
                    let dy = (py - sy) * sign;
                    let l = dx.hypot(dy).max(1e-9);
                    (dx / l, dy / l)
                })
                .unwrap_or((1.0, 0.0));
            let ny_dir = project_lonlat(lon[i], lat[i] + da, projection)
                .and_then(|p| mapper.map_point(p[0], p[1]))
                .map(|(px, py)| {
                    let sign = da.signum();
                    let dx = (px - sx) * sign;
                    let dy = (py - sy) * sign;
                    let l = dx.hypot(dy).max(1e-9);
                    (dx / l, dy / l)
                })
                .unwrap_or((0.0, -1.0));

            let factor = target_max_pt / max_mag;
            let vec_x = (u[i] * ex_dir.0 + v[i] * ny_dir.0) * factor;
            let vec_y = (u[i] * ex_dir.1 + v[i] * ny_dir.1) * factor;
            (sx + vec_x, sy + vec_y)
        };

        let dx = tx - sx;
        let dy = ty - sy;
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let perp_x = -uy;
        let perp_y = ux;
        let hl = head_length.max(1.5).min(len * 0.65);
        let hw = 0.5 * head_width.max(1.0);
        let shaft_x = tx - ux * hl;
        let shaft_y = ty - uy * hl;

        let _ = write!(
            out,
            "<line x1=\"{sx:.2}\" y1=\"{sy:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", eff_alpha);
        out.push_str("/>\n");

        let bx1 = shaft_x + perp_x * hw;
        let by1 = shaft_y + perp_y * hw;
        let bx2 = shaft_x - perp_x * hw;
        let by2 = shaft_y - perp_y * hw;
        let _ = write!(
            out,
            "<polygon points=\"{tx:.2},{ty:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", eff_alpha);
        out.push_str("/>\n");
    }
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
    ax: &AxesSpec,
    al: &AxesLayout,
    camera: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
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
        let grat = graticule_lines(projection, 30.0, 30.0);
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

    // Data overlays projected onto the front hemisphere
    let basis = OrthoBasis::new(camera.azim_deg, camera.elev_deg);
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
                        let cmap = Colormap::by_name(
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
                render_geo_series(out, s, projection, &mapper, theme)?;
            }
        }
    }

    out.push_str("</g>\n");

    // 3. Sharp outer circular horizon border
    let border_col = Color::from_rgba8(0x22, 0x25, 0x2A, 255);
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
