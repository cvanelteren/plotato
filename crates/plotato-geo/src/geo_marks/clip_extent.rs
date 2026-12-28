//! Pure geographic extent clipping helpers for regional and polar map projections.

use crate::projections::GeoProjection;

/// Regional / polar extent clipping parameters for projected map polygons and polylines.
#[derive(Debug, Clone, Copy, Default)]
pub struct GeoExtentClip {
    pub lonlim: Option<(f64, f64)>,
    pub latlim: Option<(f64, f64)>,
    pub boundinglat: Option<f64>,
    pub round_boundary: bool,
}

/// Resolve effective latitude bounds `(lat0, lat1)` for a projection given optional `latlim` / `boundinglat`.
pub fn geo_effective_lat_range(
    proj: GeoProjection,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> (f64, f64) {
    let (def0, def1) = match proj {
        GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::NorthPolarAeqd { .. }
        | GeoProjection::NorthPolarLaea { .. }
        | GeoProjection::NorthPolarGnomonic { .. } => (0.0, 90.0),
        GeoProjection::SouthPolarStereo { .. }
        | GeoProjection::SouthPolarAeqd { .. }
        | GeoProjection::SouthPolarLaea { .. }
        | GeoProjection::SouthPolarGnomonic { .. } => (-90.0, 0.0),
        _ => (-90.0, 90.0),
    };
    let (mut lat0, mut lat1) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-90.0, 90.0), a.max(b).clamp(-90.0, 90.0))
        }
        _ => (def0, def1),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat0 = lat0.max(blat.clamp(def0, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat1 = lat1.min(blat.clamp(-89.9, def1));
            }
            _ => {}
        }
    }
    (lat0, lat1)
}

fn clip_poly_half_plane(
    poly: &[(f64, f64)],
    is_lat: bool,
    bound: f64,
    keep_ge: bool,
) -> Vec<(f64, f64)> {
    let Some(&mut_last) = poly.last() else {
        return Vec::new();
    };
    if poly.len() < 3 {
        return Vec::new();
    }
    let inside = |p: (f64, f64)| -> bool {
        let v = if is_lat { p.1 } else { p.0 };
        if keep_ge { v >= bound } else { v <= bound }
    };
    let intersect = |a: (f64, f64), b: (f64, f64)| -> (f64, f64) {
        let va = if is_lat { a.1 } else { a.0 };
        let vb = if is_lat { b.1 } else { b.0 };
        let dv = vb - va;
        let t = if dv.abs() < 1e-12 {
            0.5
        } else {
            ((bound - va) / dv).clamp(0.0, 1.0)
        };
        (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    };

    let mut out = Vec::with_capacity(poly.len());
    let mut prev = mut_last;
    let mut prev_in = inside(prev);
    for &cur in poly {
        let cur_in = inside(cur);
        if cur_in {
            if !prev_in {
                out.push(intersect(prev, cur));
            }
            out.push(cur);
        } else if prev_in {
            out.push(intersect(prev, cur));
        }
        prev = cur;
        prev_in = cur_in;
    }
    out
}

fn clip_poly_to_lonlat_box(
    poly: &[(f64, f64)],
    lon_clip: Option<(f64, f64)>,
    lat_clip: Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
    let mut cur = poly.to_vec();
    if let Some((lat0, lat1)) = lat_clip {
        cur = clip_poly_half_plane(&cur, true, lat0, true);
        cur = clip_poly_half_plane(&cur, true, lat1, false);
    }
    if let Some((lon0, lon1)) = lon_clip {
        cur = clip_poly_half_plane(&cur, false, lon0, true);
        cur = clip_poly_half_plane(&cur, false, lon1, false);
    }
    cur
}

/// Prepare and extent-clip a geographic polygon ring for `proj`.
pub fn prepare_geo_polygons_clipped(
    poly: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
    clip: GeoExtentClip,
) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let prepared = crate::prepare_polygon_for_projection(poly, proj, center_lon);
    if prepared.is_empty() {
        return Vec::new();
    }

    let clip_boundary = clip.round_boundary
        && (clip.lonlim.is_some()
            || clip.latlim.is_some()
            || clip.boundinglat.is_some()
            || proj.is_polar());
    let lat_clip = if clip_boundary
        && (clip.latlim.is_some() || clip.boundinglat.is_some() || proj.is_polar())
    {
        Some(geo_effective_lat_range(proj, clip.latlim, clip.boundinglat))
    } else {
        None
    };
    let lon_clip = if clip_boundary {
        clip.lonlim.and_then(|(a, b)| {
            if a.is_finite() && b.is_finite() {
                Some((a.min(b), a.max(b)))
            } else {
                None
            }
        })
    } else {
        None
    };

    if let Some((lon0, lon1)) = lon_clip {
        let mut results = Vec::new();
        let shifts: &[f64] = if lon0 < -180.0 || lon1 > 180.0 {
            &[-360.0, 0.0, 360.0]
        } else {
            &[0.0]
        };
        for piece in &prepared {
            for &shift in shifts {
                let shifted: Vec<(f64, f64)> =
                    piece.iter().map(|&(lon, lat)| (lon + shift, lat)).collect();
                let clipped = clip_poly_to_lonlat_box(&shifted, Some((lon0, lon1)), lat_clip);
                if clipped.len() >= 3 {
                    results.push(clipped);
                }
            }
        }
        return results;
    }

    if let Some(lat_range) = lat_clip {
        let mut results = Vec::with_capacity(prepared.len());
        for piece in prepared {
            let clipped = clip_poly_to_lonlat_box(&piece, None, Some(lat_range));
            if clipped.len() >= 3 {
                results.push(clipped);
            }
        }
        return results;
    }

    prepared
}

/// Extent-clip a geographic polyline in lon/lat space prior to projection.
pub fn clip_geo_polylines_for_extent(
    poly: &[(f64, f64)],
    proj: GeoProjection,
    clip: GeoExtentClip,
) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 2 {
        return Vec::new();
    }
    let clip_boundary = clip.round_boundary
        && (clip.lonlim.is_some()
            || clip.latlim.is_some()
            || clip.boundinglat.is_some()
            || proj.is_polar());
    if !clip_boundary {
        return vec![poly.to_vec()];
    }
    let lat_clip = if clip.latlim.is_some() || clip.boundinglat.is_some() || proj.is_polar() {
        Some(geo_effective_lat_range(proj, clip.latlim, clip.boundinglat))
    } else {
        None
    };
    let lon_clip = clip.lonlim.and_then(|(a, b)| {
        if a.is_finite() && b.is_finite() {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });

    let clip_seg = |p0: (f64, f64), p1: (f64, f64)| -> Option<((f64, f64), (f64, f64))> {
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let mut clip_dim = |p: f64, d: f64, min_v: f64, max_v: f64| -> bool {
            if d.abs() < 1e-12 {
                return p >= min_v && p <= max_v;
            }
            let a = (min_v - p) / d;
            let b = (max_v - p) / d;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            t0 <= t1
        };
        if let Some((lon0, lon1)) = lon_clip
            && !clip_dim(p0.0, dx, lon0, lon1)
        {
            return None;
        }
        if let Some((lat0, lat1)) = lat_clip
            && !clip_dim(p0.1, dy, lat0, lat1)
        {
            return None;
        }
        Some((
            (p0.0 + t0 * dx, p0.1 + t0 * dy),
            (p0.0 + t1 * dx, p0.1 + t1 * dy),
        ))
    };

    let shifts: &[f64] = match lon_clip {
        Some((lon0, lon1)) if lon0 < -180.0 || lon1 > 180.0 => &[-360.0, 0.0, 360.0],
        _ => &[0.0],
    };
    let mut out = Vec::new();
    for &shift in shifts {
        let mut cur = Vec::new();
        for w in poly.windows(2) {
            let a = (w[0].0 + shift, w[0].1);
            let b = (w[1].0 + shift, w[1].1);
            if let Some((ca, cb)) = clip_seg(a, b) {
                if cur.is_empty() {
                    cur.push(ca);
                } else if let Some(&(lx, ly)) = cur.last()
                    && ((lx - ca.0).abs() > 1e-7 || (ly - ca.1).abs() > 1e-7)
                {
                    if cur.len() >= 2 {
                        out.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur.push(ca);
                }
                cur.push(cb);
            } else if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            out.push(cur);
        }
    }
    out
}
