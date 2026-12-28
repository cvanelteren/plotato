use plotato_geo::{GeoProjection, lonlat_to_sphere3d, project_lonlat_shifted, projection_bounds};

use super::GeoStreamline;
use super::barbs_arrows::{dot3, normalize3, unit_vec_to_lonlat_deg};

/// Generate a spiral-inward ordering of `(mx, my)` mask cells (matches Matplotlib's
/// boundary-first seeding for balanced, long streamlines).
pub(super) fn spiral_mask_order(w: usize, h: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(w * h);
    let (mut top, mut bottom) = (0isize, h as isize - 1);
    let (mut left, mut right) = (0isize, w as isize - 1);
    while top <= bottom && left <= right {
        for x in left..=right {
            out.push((x as usize, top as usize));
        }
        top += 1;
        for y in top..=bottom {
            out.push((right as usize, y as usize));
        }
        right -= 1;
        if top <= bottom {
            for x in (left..=right).rev() {
                out.push((x as usize, bottom as usize));
            }
            bottom -= 1;
        }
        if left <= right {
            for y in (top..=bottom).rev() {
                out.push((left as usize, y as usize));
            }
            left += 1;
        }
    }
    out
}

/// Project a geographic polyline with parallel speed & optional width arrays, splitting
/// cleanly across antimeridian seams, interrupted-projection gaps, and orthographic horizons.
pub(super) fn project_geo_stream_segments(
    lonlats: &[[f64; 2]],
    speeds: &[f64],
    widths: &[f64],
    projection: GeoProjection,
    center_lon: f64,
) -> GeoStreamline {
    let has_widths = widths.len() == lonlats.len();
    let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut lonlat_segments: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut speed_segments: Vec<Vec<f64>> = Vec::new();
    let mut width_segments: Vec<Vec<f64>> = Vec::new();

    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        if !ortho_lon.is_finite() || !ortho_lat.is_finite() || lonlats.len() < 2 {
            return GeoStreamline {
                segments,
                lonlat_segments,
                speed_segments,
                width_segments,
            };
        }
        let lon0 = ortho_lon.to_radians();
        let lat0 = ortho_lat.clamp(-90.0, 90.0).to_radians();
        let view_dir = [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()];
        let east = [-lon0.sin(), lon0.cos(), 0.0];
        let north = [
            -lat0.sin() * lon0.cos(),
            -lat0.sin() * lon0.sin(),
            lat0.cos(),
        ];
        let proj = |p: [f64; 3]| [dot3(p, east), dot3(p, north)];
        let horizon = |a: [f64; 3], da: f64, b: [f64; 3], db: f64| -> ([f64; 2], f64, [f64; 2]) {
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
            let q = proj(p);
            let r = q[0].hypot(q[1]);
            let pq = if r > 1e-12 {
                [q[0] / r, q[1] / r]
            } else {
                [1.0, 0.0]
            };
            let (hlon, hlat) = unit_vec_to_lonlat_deg(normalize3(p).unwrap_or(a));
            (pq, t, [hlon, hlat])
        };

        let mut cur_p: Vec<[f64; 2]> = Vec::new();
        let mut cur_ll: Vec<[f64; 2]> = Vec::new();
        let mut cur_s: Vec<f64> = Vec::new();
        let mut cur_w: Vec<f64> = Vec::new();

        let flush = |cp: &mut Vec<[f64; 2]>,
                     cll: &mut Vec<[f64; 2]>,
                     cs: &mut Vec<f64>,
                     cw: &mut Vec<f64>,
                     segs: &mut Vec<Vec<[f64; 2]>>,
                     ll_segs: &mut Vec<Vec<[f64; 2]>>,
                     s_segs: &mut Vec<Vec<f64>>,
                     w_segs: &mut Vec<Vec<f64>>| {
            if cp.len() >= 2 {
                segs.push(std::mem::take(cp));
                ll_segs.push(std::mem::take(cll));
                s_segs.push(std::mem::take(cs));
                if has_widths {
                    w_segs.push(std::mem::take(cw));
                } else {
                    cw.clear();
                }
            } else {
                cp.clear();
                cll.clear();
                cs.clear();
                cw.clear();
            }
        };

        for i in 0..(lonlats.len() - 1) {
            let [lon_a, lat_a] = lonlats[i];
            let [lon_b, lat_b] = lonlats[i + 1];
            let s0 = speeds.get(i).copied().unwrap_or(0.0);
            let s1 = speeds.get(i + 1).copied().unwrap_or(s0);
            let w0 = if has_widths { widths[i] } else { 0.0 };
            let w1 = if has_widths { widths[i + 1] } else { 0.0 };
            if !lon_a.is_finite() || !lat_a.is_finite() || !lon_b.is_finite() || !lat_b.is_finite()
            {
                flush(
                    &mut cur_p,
                    &mut cur_ll,
                    &mut cur_s,
                    &mut cur_w,
                    &mut segments,
                    &mut lonlat_segments,
                    &mut speed_segments,
                    &mut width_segments,
                );
                continue;
            }
            let pa = lonlat_to_sphere3d(lon_a, lat_a, 1.0);
            let pb = lonlat_to_sphere3d(lon_b, lat_b, 1.0);
            let da = dot3(pa, view_dir);
            let db = dot3(pb, view_dir);
            if da >= 0.0 && db >= 0.0 {
                if cur_p.is_empty() {
                    cur_p.push(proj(pa));
                    cur_ll.push([lon_a, lat_a]);
                    cur_s.push(s0);
                    if has_widths {
                        cur_w.push(w0);
                    }
                }
                cur_p.push(proj(pb));
                cur_ll.push([lon_b, lat_b]);
                cur_s.push(s1);
                if has_widths {
                    cur_w.push(w1);
                }
            } else if da >= 0.0 && db < 0.0 {
                if cur_p.is_empty() {
                    cur_p.push(proj(pa));
                    cur_ll.push([lon_a, lat_a]);
                    cur_s.push(s0);
                    if has_widths {
                        cur_w.push(w0);
                    }
                }
                let (hp, t, hll) = horizon(pa, da, pb, db);
                cur_p.push(hp);
                cur_ll.push(hll);
                cur_s.push(s0 + t * (s1 - s0));
                if has_widths {
                    cur_w.push(w0 + t * (w1 - w0));
                }
                flush(
                    &mut cur_p,
                    &mut cur_ll,
                    &mut cur_s,
                    &mut cur_w,
                    &mut segments,
                    &mut lonlat_segments,
                    &mut speed_segments,
                    &mut width_segments,
                );
            } else if da < 0.0 && db >= 0.0 {
                cur_p.clear();
                cur_ll.clear();
                cur_s.clear();
                cur_w.clear();
                let (hp, t, hll) = horizon(pa, da, pb, db);
                cur_p.push(hp);
                cur_ll.push(hll);
                cur_s.push(s0 + t * (s1 - s0));
                if has_widths {
                    cur_w.push(w0 + t * (w1 - w0));
                }
                cur_p.push(proj(pb));
                cur_ll.push([lon_b, lat_b]);
                cur_s.push(s1);
                if has_widths {
                    cur_w.push(w1);
                }
            } else {
                flush(
                    &mut cur_p,
                    &mut cur_ll,
                    &mut cur_s,
                    &mut cur_w,
                    &mut segments,
                    &mut lonlat_segments,
                    &mut speed_segments,
                    &mut width_segments,
                );
            }
        }
        flush(
            &mut cur_p,
            &mut cur_ll,
            &mut cur_s,
            &mut cur_w,
            &mut segments,
            &mut lonlat_segments,
            &mut speed_segments,
            &mut width_segments,
        );
        return GeoStreamline {
            segments,
            lonlat_segments,
            speed_segments,
            width_segments,
        };
    }

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.35 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.35 * (ymax_p - ymin_p).abs().max(1e-9);

    let mut cur_p: Vec<[f64; 2]> = Vec::new();
    let mut cur_ll: Vec<[f64; 2]> = Vec::new();
    let mut cur_s: Vec<f64> = Vec::new();
    let mut cur_w: Vec<f64> = Vec::new();

    for (idx, &[lon, lat]) in lonlats.iter().enumerate() {
        let sp = speeds.get(idx).copied().unwrap_or(0.0);
        let wd = if has_widths { widths[idx] } else { 0.0 };
        if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon) {
            if let Some(&prev) = cur_p.last()
                && ((p[0] - prev[0]).abs() > jump_x || (p[1] - prev[1]).abs() > jump_y)
            {
                if cur_p.len() >= 2 {
                    segments.push(std::mem::take(&mut cur_p));
                    lonlat_segments.push(std::mem::take(&mut cur_ll));
                    speed_segments.push(std::mem::take(&mut cur_s));
                    if has_widths {
                        width_segments.push(std::mem::take(&mut cur_w));
                    } else {
                        cur_w.clear();
                    }
                } else {
                    cur_p.clear();
                    cur_ll.clear();
                    cur_s.clear();
                    cur_w.clear();
                }
            }
            cur_p.push(p);
            cur_ll.push([lon, lat]);
            cur_s.push(sp);
            if has_widths {
                cur_w.push(wd);
            }
        } else if cur_p.len() >= 2 {
            segments.push(std::mem::take(&mut cur_p));
            lonlat_segments.push(std::mem::take(&mut cur_ll));
            speed_segments.push(std::mem::take(&mut cur_s));
            if has_widths {
                width_segments.push(std::mem::take(&mut cur_w));
            } else {
                cur_w.clear();
            }
        } else {
            cur_p.clear();
            cur_ll.clear();
            cur_s.clear();
            cur_w.clear();
        }
    }
    if cur_p.len() >= 2 {
        segments.push(cur_p);
        lonlat_segments.push(cur_ll);
        speed_segments.push(cur_s);
        if has_widths {
            width_segments.push(cur_w);
        }
    }

    GeoStreamline {
        segments,
        lonlat_segments,
        speed_segments,
        width_segments,
    }
}
