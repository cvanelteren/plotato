//! Pure-Rust geodesic antimeridian (`±180°` / `center_lon ± 180°`) and pole-cap
//! polygon & polyline splitting using Sutherland-Hodgman half-plane clipping and
//! exact spherical great-circle meridian intersections.

use crate::cyclic::{SEAM_EPS, normalize_lon_180, shortest_dlon};
use crate::projections::GeoProjection;

/// Maximum latitude step (degrees) when densifying clipped cut-meridian edges so curved
/// projections (Robinson, Mollweide, EqualEarth, Sinusoidal, etc.) hug the outer limb cleanly.
const MAX_LIMB_LAT_STEP_DEG: f64 = 2.0;

/// Maximum longitude step (degrees) when densifying pole-cap edges along `lat = ±90°`.
const MAX_POLE_LON_STEP_DEG: f64 = 5.0;

/// Returns `true` when `proj` has a longitudinal cut meridian at `effective_center_lon ± 180°`
/// (cylindrical, pseudocylindrical, conic, and compromise global projections).
///
/// Returns `false` for polar, azimuthal/perspective, and non-meridian-seam projections
/// (`Orthographic`, `NorthPolar*`, `SouthPolar*`, `InterruptedGoodeHomolosine`, `Healpix`,
/// `Spilhaus`, `ObliqueMercator`, `TwoPointEquidistant`, `TransverseMercator`, `UTM`).
pub fn projection_has_meridian_cut(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::PlateCarree
            | GeoProjection::Mercator
            | GeoProjection::Robinson
            | GeoProjection::Mollweide
            | GeoProjection::EqualEarth
            | GeoProjection::Hammer
            | GeoProjection::Aitoff
            | GeoProjection::Sinusoidal
            | GeoProjection::EckertIV
            | GeoProjection::KavrayskiyVII { .. }
            | GeoProjection::WinkelTripel { .. }
            | GeoProjection::Miller { .. }
            | GeoProjection::LambertConformal { .. }
            | GeoProjection::AlbersEqualArea { .. }
            | GeoProjection::EquidistantConic { .. }
            | GeoProjection::EckertI { .. }
            | GeoProjection::EckertII { .. }
            | GeoProjection::EckertIII { .. }
            | GeoProjection::EckertV { .. }
            | GeoProjection::EckertVI { .. }
            | GeoProjection::Polyconic { .. }
            | GeoProjection::CylindricalEqualArea { .. }
            | GeoProjection::NaturalEarth { .. }
            | GeoProjection::NaturalEarthII { .. }
            | GeoProjection::WagnerIV { .. }
            | GeoProjection::WagnerVII { .. }
            | GeoProjection::Bonne { .. }
    )
}

/// Convert local `(lon_deg, lat_deg)` into a 3D unit vector on the unit sphere.
#[inline]
fn lonlat_to_unit(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let (slon, clon) = lon_deg.to_radians().sin_cos();
    let (slat, clat) = lat_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    [clat * clon, clat * slon, slat]
}

/// Compute the latitude where the segment `(u_a, lat_a) -> (u_b, lat_b)` (in unwrapped
/// local longitudes relative to `center_lon`) crosses the meridian `u_cut` (typically
/// `±180°`).
///
/// - When `geodesic == true`, computes the exact spherical great-circle intersection with
///   the meridian plane `u_cut`, falling back to linear interpolation only when the arc
///   passes directly through a pole or endpoints coincide.
/// - When `geodesic == false`, uses exact linear interpolation in unwrapped `(lon, lat)`
///   (RFC 7946 antimeridian cutting, keeping parallels horizontal).
pub fn antimeridian_crossing_lat(
    u_a: f64,
    lat_a: f64,
    u_b: f64,
    lat_b: f64,
    u_cut: f64,
    geodesic: bool,
) -> f64 {
    let denom = u_b - u_a;
    let t = if denom.abs() < 1e-12 {
        0.5
    } else {
        ((u_cut - u_a) / denom).clamp(0.0, 1.0)
    };
    let linear_lat = (lat_a + t * (lat_b - lat_a)).clamp(-90.0, 90.0);
    if !geodesic {
        return linear_lat;
    }

    // Rotate local frame so `u_cut` lies on the +X meridian (lon = 0 in rotated frame).
    let va = lonlat_to_unit(u_a - u_cut, lat_a);
    let vb = lonlat_to_unit(u_b - u_cut, lat_b);
    // Normal n = va x vb to the great-circle plane.
    let nx = va[1] * vb[2] - va[2] * vb[1];
    let nz = va[0] * vb[1] - va[1] * vb[0];
    // On the rotated +X meridian (lon = 0), p = (cos phi, 0, sin phi) satisfies
    // nx * cos phi + nz * sin phi = 0 => tan phi = -nx / nz.
    if nz.abs() < 1e-12 {
        return linear_lat;
    }
    let phi = (-nx * nz.signum()).atan2(nz.abs());
    let geo_lat = phi.to_degrees().clamp(-90.0, 90.0);
    if geo_lat.is_finite() {
        geo_lat
    } else {
        linear_lat
    }
}

fn dedup_ring(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &(lon, lat) in pts {
        if !lon.is_finite() || !lat.is_finite() {
            continue;
        }
        let lat_c = lat.clamp(-90.0, 90.0);
        let is_dup = out
            .last()
            .is_some_and(|&(px, py)| (px - lon).abs() < 1e-9 && (py - lat_c).abs() < 1e-9);
        if !is_dup {
            out.push((lon, lat_c));
        }
    }
    if out.len() >= 2
        && (out[0].0 - out[out.len() - 1].0).abs() < 1e-9
        && (out[0].1 - out[out.len() - 1].1).abs() < 1e-9
    {
        out.pop();
    }
    out
}

/// Compute total signed unwrapped longitude winding `sum(shortest_dlon(i -> i+1))` in degrees.
fn ring_lon_winding_deg(ring: &[(f64, f64)]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        sum += shortest_dlon(ring[i].0, ring[(i + 1) % n].0);
    }
    sum
}

/// Strip artificial polar-cap closing edges (such as Natural Earth Antarctica's
/// `(+180°, -90°) -> (-180°, -90°)` seam) from a polygon ring when present.
///
/// Only strips `|lat| >= 89.5°` vertices if the remaining vertices form a true `±360°`
/// pole-encircling coastline (`|winding| > 270°`), leaving ordinary high-latitude polygons
/// that merely touch a pole completely untouched.
pub fn strip_artificial_pole_cut(ring: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let base = dedup_ring(ring);
    if base.len() < 3 {
        return base;
    }
    let has_pole_vertex = base.iter().any(|&(_, lat)| lat.abs() >= 89.5);
    if !has_pole_vertex {
        return base;
    }
    let filtered: Vec<(f64, f64)> = base
        .iter()
        .copied()
        .filter(|&(_, lat)| lat.abs() < 89.5)
        .collect();
    if filtered.len() >= 3 && ring_lon_winding_deg(&filtered).abs() > 270.0 {
        filtered
    } else {
        base
    }
}

/// Detect whether `ring` encloses the North Pole (`Some(90.0)`), the South Pole
/// (`Some(-90.0)`), or neither (`None`).
///
/// Handles both natural spherical rings without seam cuts (e.g. `[(0, 75), (90, 75), (180, 75), (270, 75)]`)
/// and pre-cut Natural Earth polar polygons (e.g. Antarctica with `(180, -90) -> (-180, -90)`).
pub fn detect_enclosed_pole(ring: &[(f64, f64)]) -> Option<f64> {
    let stripped = strip_artificial_pole_cut(ring);
    if stripped.len() < 3 {
        return None;
    }
    let winding = ring_lon_winding_deg(&stripped);
    if winding.abs() <= 270.0 {
        return None;
    }
    let mean_sin_lat: f64 = stripped
        .iter()
        .map(|&(_, lat)| lat.to_radians().sin())
        .sum::<f64>()
        / (stripped.len() as f64);
    if mean_sin_lat >= 0.0 {
        Some(90.0)
    } else {
        Some(-90.0)
    }
}

/// Sutherland-Hodgman half-plane clip of a polygon in unwrapped local longitude against
/// `u >= lo` (when `keep_ge == true`) or `u <= hi` (when `keep_ge == false`).
fn clip_ring_lon_halfplane(
    ring: &[(f64, f64)],
    bound: f64,
    keep_ge: bool,
    geodesic: bool,
) -> Vec<(f64, f64)> {
    if ring.is_empty() {
        return Vec::new();
    }
    let inside = |p: (f64, f64)| -> bool { if keep_ge { p.0 >= bound } else { p.0 <= bound } };
    let mut out = Vec::with_capacity(ring.len() + 2);
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let a_in = inside(a);
        let b_in = inside(b);
        if a_in != b_in {
            let lat_cross = antimeridian_crossing_lat(a.0, a.1, b.0, b.1, bound, geodesic);
            out.push((bound, lat_cross));
        }
        if b_in {
            out.push(b);
        }
    }
    out
}

/// Densify edges running along the cut meridian (`|u| ≈ 180 - eps`) or along a pole
/// (`|lat| >= 89.5`) so curved projections (Robinson, Mollweide, EqualEarth, etc.) follow
/// the exact curved projection limb instead of drawing straight interior chords.
fn densify_seam_and_pole_edges(
    ring: &[(f64, f64)],
    lo_bound: f64,
    hi_bound: f64,
) -> Vec<(f64, f64)> {
    let n = ring.len();
    if n < 3 {
        return ring.to_vec();
    }
    let mut out = Vec::with_capacity(n + 16);
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        out.push(a);

        let both_on_lo = (a.0 - lo_bound).abs() <= 1e-3 && (b.0 - lo_bound).abs() <= 1e-3;
        let both_on_hi = (a.0 - hi_bound).abs() <= 1e-3 && (b.0 - hi_bound).abs() <= 1e-3;
        if (both_on_lo || both_on_hi) && (b.1 - a.1).abs() > MAX_LIMB_LAT_STEP_DEG {
            let steps = ((b.1 - a.1).abs() / MAX_LIMB_LAT_STEP_DEG).ceil() as usize;
            let u = if both_on_lo { lo_bound } else { hi_bound };
            for s in 1..steps {
                let t = (s as f64) / (steps as f64);
                out.push((u, a.1 + t * (b.1 - a.1)));
            }
            continue;
        }

        let both_on_pole = a.1.abs() >= 89.5 && b.1.abs() >= 89.5 && a.1.signum() == b.1.signum();
        if both_on_pole && (b.0 - a.0).abs() > MAX_POLE_LON_STEP_DEG {
            let steps = ((b.0 - a.0).abs() / MAX_POLE_LON_STEP_DEG).ceil() as usize;
            for s in 1..steps {
                let t = (s as f64) / (steps as f64);
                out.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
            }
        }
    }
    out
}

fn polygon_abs_area(ring: &[(f64, f64)]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a.0 * b.1 - b.0 * a.1;
    }
    0.5 * sum.abs()
}

fn split_polygon_impl(
    ring: &[(f64, f64)],
    center_lon: f64,
    geodesic: bool,
) -> Vec<Vec<(f64, f64)>> {
    let base = dedup_ring(ring);
    if base.len() < 3 {
        return Vec::new();
    }
    let clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let lo_bound = -180.0 + SEAM_EPS;
    let hi_bound = 180.0 - SEAM_EPS;

    // 1. Check for pole-enclosing polygon (Arctic/Antarctic polar caps or Natural Earth Antarctica).
    let stripped = strip_artificial_pole_cut(&base);
    let winding = ring_lon_winding_deg(&stripped);
    if stripped.len() >= 3 && winding.abs() > 270.0 {
        let mean_sin_lat: f64 = stripped
            .iter()
            .map(|&(_, lat)| lat.to_radians().sin())
            .sum::<f64>()
            / (stripped.len() as f64);
        let pole_lat = if mean_sin_lat >= 0.0 { 90.0 } else { -90.0 };

        // Make coastline wind eastward (+360°).
        let mut coast = stripped;
        if winding < 0.0 {
            coast.reverse();
        }

        // Unwrap one full period continuously in local longitude relative to `clon`.
        let m = coast.len();
        let mut period = Vec::with_capacity(m + 1);
        let u0 = normalize_lon_180(coast[0].0 - clon);
        period.push((u0, coast[0].1));
        for i in 1..=m {
            let prev_orig = coast[(i - 1) % m].0;
            let cur_orig = coast[i % m].0;
            let prev_u = period[i - 1].0;
            let d = shortest_dlon(prev_orig, cur_orig);
            period.push((prev_u + d, coast[i % m].1));
        }

        let u_min = period.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let u_max = period.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let k_lo = ((-180.0 - u_max) / 360.0).floor() as i32 - 1;
        let k_hi = ((180.0 - u_min) / 360.0).ceil() as i32 + 1;

        // Concatenate consecutive periods into one continuous coastline chain spanning beyond [-180, 180].
        let mut ribbon: Vec<(f64, f64)> = Vec::with_capacity((k_hi - k_lo + 1) as usize * m + 4);
        for k in k_lo..=k_hi {
            let offset = (k as f64) * 360.0;
            let start_idx = if k == k_lo { 0 } else { 1 };
            for &(u, lat) in &period[start_idx..] {
                ribbon.push((u + offset, lat));
            }
        }
        if ribbon.len() < 3 {
            return Vec::new();
        }
        // Close the ribbon along the enclosed pole (`+90°` or `-90°`).
        let Some(&(end_u, _)) = ribbon.last() else {
            return Vec::new();
        };
        let start_u = ribbon[0].0;
        ribbon.push((end_u, pole_lat));
        ribbon.push((start_u, pole_lat));

        // Clip cleanly to [-180 + eps, +180 - eps] via Sutherland-Hodgman.
        let clipped_ge = clip_ring_lon_halfplane(&ribbon, lo_bound, true, geodesic);
        let clipped = clip_ring_lon_halfplane(&clipped_ge, hi_bound, false, geodesic);
        let clean = dedup_ring(&clipped);
        if clean.len() < 3 {
            return Vec::new();
        }
        let densified = densify_seam_and_pole_edges(&clean, lo_bound, hi_bound);
        let global: Vec<(f64, f64)> = densified
            .into_iter()
            .map(|(u, lat)| (u + clon, lat.clamp(-90.0, 90.0)))
            .collect();
        return vec![global];
    }

    // 2. Non-polar polygon: unwrap continuously into local longitude relative to `clon`.
    let n = base.len();
    let mut unwrapped = Vec::with_capacity(n);
    let mut u0 = normalize_lon_180(base[0].0 - clon);
    if (u0 - 180.0).abs() <= 1e-9 {
        // Place boundary-starting polygons on the side matching their first edge direction.
        let d0 = shortest_dlon(base[0].0, base[1].0);
        if d0 > 0.0 {
            u0 = -180.0;
        }
    }
    unwrapped.push((u0, base[0].1));
    for i in 1..n {
        let prev_u = unwrapped[i - 1].0;
        let d = shortest_dlon(base[i - 1].0, base[i].0);
        unwrapped.push((prev_u + d, base[i].1));
    }

    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    for &(u, _) in &unwrapped {
        min_u = min_u.min(u);
        max_u = max_u.max(u);
    }
    if !min_u.is_finite() || !max_u.is_finite() {
        return Vec::new();
    }

    // Fast path: polygon stays strictly inside (-180, +180) relative to `clon`.
    if min_u >= lo_bound && max_u <= hi_bound {
        let global: Vec<(f64, f64)> = unwrapped
            .into_iter()
            .map(|(u, lat)| (u + clon, lat.clamp(-90.0, 90.0)))
            .collect();
        return vec![global];
    }

    // Polygon crosses or touches ±180° in local longitude: clip each 360° tile via Sutherland-Hodgman.
    let k_min = ((min_u + 180.0) / 360.0).floor() as i32;
    let k_max = ((max_u + 180.0) / 360.0).floor() as i32;
    let mut pieces = Vec::new();
    for k in k_min..=k_max {
        let shift = (k as f64) * 360.0;
        if max_u - shift < -180.0 - 1e-9 || min_u - shift > 180.0 + 1e-9 {
            continue;
        }
        let tile: Vec<(f64, f64)> = unwrapped.iter().map(|&(u, lat)| (u - shift, lat)).collect();
        let c1 = clip_ring_lon_halfplane(&tile, lo_bound, true, geodesic);
        let c2 = clip_ring_lon_halfplane(&c1, hi_bound, false, geodesic);
        let clean = dedup_ring(&c2);
        if clean.len() >= 3 && polygon_abs_area(&clean) > 1e-10 {
            let densified = densify_seam_and_pole_edges(&clean, lo_bound, hi_bound);
            pieces.push(
                densified
                    .into_iter()
                    .map(|(u, lat)| (u + clon, lat.clamp(-90.0, 90.0)))
                    .collect(),
            );
        }
    }
    pieces
}

/// Split a `(lon_deg, lat_deg)` polygon ring cleanly at the `center_lon ± 180°` cut meridian
/// (using RFC 7946 linear antimeridian cutting and pole-cap closure for rings enclosing the
/// North or South Pole).
///
/// Accepts `[0, 360]`, `[-180, 180]`, antimeridian-crossing, and pole-enclosing polygons.
pub fn split_polygon_antimeridian(ring: &[(f64, f64)], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    split_polygon_impl(ring, center_lon, false)
}

/// Split a `(lon_deg, lat_deg)` polygon ring cleanly at `center_lon ± 180°` using exact
/// spherical great-circle meridian intersections and pole-cap closure.
pub fn split_polygon_geodesic(ring: &[(f64, f64)], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    split_polygon_impl(ring, center_lon, true)
}

/// Prepare a `(lon_deg, lat_deg)` polygon ring for rendering under `proj` with `center_lon`:
/// - For meridian-cut projections: splits cleanly at `eff_clon ± 180°` and closes polar caps.
/// - For polar projections (`NorthPolar*` / `SouthPolar*`): strips artificial `(±180, ±90)`
///   polar-cut seam vertices so polar continents/caps render without radial slit lines.
/// - For other projections: deduplicates and preserves the ring intact.
pub fn prepare_polygon_for_projection(
    ring: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<(f64, f64)>> {
    if projection_has_meridian_cut(proj) {
        let eff_clon = proj.effective_center_lon(center_lon);
        return split_polygon_antimeridian(ring, eff_clon);
    }
    if proj.is_polar() {
        let stripped = strip_artificial_pole_cut(ring);
        return if stripped.len() >= 3 {
            vec![stripped]
        } else {
            Vec::new()
        };
    }
    let clean = dedup_ring(ring);
    if clean.len() >= 3 {
        vec![clean]
    } else {
        Vec::new()
    }
}

fn split_polyline_impl(
    pts: &[(f64, f64)],
    center_lon: f64,
    geodesic: bool,
) -> Vec<Vec<(f64, f64)>> {
    if pts.is_empty() {
        return Vec::new();
    }
    let clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let lo_bound = -180.0 + SEAM_EPS;
    let hi_bound = 180.0 - SEAM_EPS;

    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();

    let flush = |segs: &mut Vec<Vec<(f64, f64)>>, cur: &mut Vec<(f64, f64)>| {
        if cur.len() >= 2 {
            segs.push(std::mem::take(cur));
        } else {
            cur.clear();
        }
    };

    let push_pt = |cur: &mut Vec<(f64, f64)>, pt: (f64, f64)| {
        if let Some(&(px, py)) = cur.last()
            && (px - pt.0).abs() <= 1e-9
            && (py - pt.1).abs() <= 1e-9
        {
            return;
        }
        cur.push(pt);
    };

    let mut prev_raw: Option<(f64, f64)> = None;
    let mut prev_u: f64 = 0.0;

    for &(lon, lat) in pts {
        if !lon.is_finite() || !lat.is_finite() {
            flush(&mut segments, &mut current);
            prev_raw = None;
            continue;
        }
        let lat_c = lat.clamp(-90.0, 90.0);

        let Some((p_lon, p_lat)) = prev_raw else {
            let u = normalize_lon_180(lon - clon);
            prev_raw = Some((lon, lat_c));
            prev_u = u;
            continue;
        };

        // Detect artificial 360-degree seam jumps (e.g. (+180, -90) -> (-180, -90) in Antarctica).
        let raw_diff = lon - p_lon;
        let d = if raw_diff.abs() <= 180.0 {
            raw_diff
        } else {
            shortest_dlon(p_lon, lon)
        };
        if raw_diff.abs() > 180.0 && d.abs() < 1e-6 {
            flush(&mut segments, &mut current);
            let u_next = normalize_lon_180(lon - clon);
            prev_raw = Some((lon, lat_c));
            prev_u = u_next;
            continue;
        }

        // Resolve exact ±180° start vertex onto the side matching step direction `d`.
        let mut ua = prev_u;
        if (ua - 180.0).abs() <= 1e-9 && d > 0.0 {
            flush(&mut segments, &mut current);
            ua = -180.0;
        } else if (ua + 180.0).abs() <= 1e-9 && d < 0.0 {
            flush(&mut segments, &mut current);
            ua = 180.0;
        }
        let ub = ua + d;

        if ub > 180.0 + 1e-9 {
            // Eastward crossing of +180° -> -180°
            let lat_cross = antimeridian_crossing_lat(ua, p_lat, ub, lat_c, 180.0, geodesic);
            let ca = ua.clamp(lo_bound, hi_bound);
            push_pt(&mut current, (ca + clon, p_lat));
            push_pt(&mut current, (hi_bound + clon, lat_cross));
            flush(&mut segments, &mut current);

            let ub_wrapped = (ub - 360.0).clamp(lo_bound, hi_bound);
            push_pt(&mut current, (lo_bound + clon, lat_cross));
            push_pt(&mut current, (ub_wrapped + clon, lat_c));
            prev_u = ub - 360.0;
        } else if ub < -180.0 - 1e-9 {
            // Westward crossing of -180° -> +180°
            let lat_cross = antimeridian_crossing_lat(ua, p_lat, ub, lat_c, -180.0, geodesic);
            let ca = ua.clamp(lo_bound, hi_bound);
            push_pt(&mut current, (ca + clon, p_lat));
            push_pt(&mut current, (lo_bound + clon, lat_cross));
            flush(&mut segments, &mut current);

            let ub_wrapped = (ub + 360.0).clamp(lo_bound, hi_bound);
            push_pt(&mut current, (hi_bound + clon, lat_cross));
            push_pt(&mut current, (ub_wrapped + clon, lat_c));
            prev_u = ub + 360.0;
        } else {
            let ca = ua.clamp(lo_bound, hi_bound);
            let cb = ub.clamp(lo_bound, hi_bound);
            push_pt(&mut current, (ca + clon, p_lat));
            push_pt(&mut current, (cb + clon, lat_c));
            prev_u = ub;
        }

        prev_raw = Some((lon, lat_c));
    }

    flush(&mut segments, &mut current);
    segments
}

/// Split a `(lon_deg, lat_deg)` polyline cleanly at `center_lon ± 180°` using linear
/// meridian crossing interpolation (accepting both `[0, 360]` and `[-180, 180]` coordinates).
pub fn split_polyline_antimeridian(pts: &[(f64, f64)], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    split_polyline_impl(pts, center_lon, false)
}

/// Split a `(lon_deg, lat_deg)` polyline cleanly at `center_lon ± 180°` using exact
/// spherical great-circle meridian crossing interpolation.
pub fn split_polyline_geodesic(pts: &[(f64, f64)], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    split_polyline_impl(pts, center_lon, true)
}

#[inline]
fn point_in_planar_ring(x: f64, y: f64, ring: &[(f64, f64)]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let (x1, y1) = ring[i];
        let (x2, y2) = ring[(i + 1) % n];
        if (y1 > y) != (y2 > y) {
            let x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1);
            if x < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

/// Evaluate planar point-in-polygon against pre-split antimeridian polygon pieces (hoisted out
/// of repeated horizon queries in [`crate::orthographic_clip_polygon`]).
pub(crate) fn point_in_split_pieces(
    lon_deg: f64,
    lat_deg: f64,
    pieces: &[Vec<(f64, f64)>],
    enclosed_pole: Option<f64>,
) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return false;
    }
    let lat = lat_deg.clamp(-90.0, 90.0);
    if lat >= 89.999
        && let Some(pole) = enclosed_pole
    {
        return pole > 0.0;
    }
    if lat <= -89.999
        && let Some(pole) = enclosed_pole
    {
        return pole < 0.0;
    }
    let lon = normalize_lon_180(lon_deg).clamp(-180.0 + SEAM_EPS, 180.0 - SEAM_EPS);
    pieces
        .iter()
        .any(|piece| point_in_planar_ring(lon, lat, piece))
}

/// Antimeridian- and pole-cap-aware spherical point-in-polygon test for `(lon_deg, lat_deg)`
/// against `ring`.
///
/// Correctly handles `[0, 360]` rings, antimeridian-crossing rings (e.g. Fiji), and rings
/// enclosing the North or South Pole (both natural spherical caps and Natural Earth
/// pre-cut Antarctica).
pub fn spherical_point_in_polygon(lon_deg: f64, lat_deg: f64, ring: &[(f64, f64)]) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || ring.len() < 3 {
        return false;
    }
    let lat = lat_deg.clamp(-90.0, 90.0);
    if lat >= 89.999
        && let Some(pole) = detect_enclosed_pole(ring)
    {
        return pole > 0.0;
    }
    if lat <= -89.999
        && let Some(pole) = detect_enclosed_pole(ring)
    {
        return pole < 0.0;
    }
    let lon = normalize_lon_180(lon_deg).clamp(-180.0 + SEAM_EPS, 180.0 - SEAM_EPS);
    let pieces = split_polygon_antimeridian(ring, 0.0);
    pieces
        .iter()
        .any(|piece| point_in_planar_ring(lon, lat, piece))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projections::project_lonlat_shifted;

    #[test]
    fn geodesic_crossing_lat_matches_exact_great_circle_geometry() {
        // Symmetric northern arc: (170, 45) -> (190, 45) crosses 180° at atan(tan(45°)/cos(10°))
        let geo_lat = antimeridian_crossing_lat(170.0, 45.0, 190.0, 45.0, 180.0, true);
        let expected = (45.0_f64.to_radians().tan() / 10.0_f64.to_radians().cos())
            .atan()
            .to_degrees();
        assert!(
            (geo_lat - expected).abs() < 1e-9,
            "got {geo_lat}, expected {expected}"
        );
        // Linear crossing stays on the 45° parallel
        let lin_lat = antimeridian_crossing_lat(170.0, 45.0, 190.0, 45.0, 180.0, false);
        assert!((lin_lat - 45.0).abs() < 1e-12);

        // Equatorial crossing is 0° in both modes
        assert!(antimeridian_crossing_lat(170.0, 0.0, 190.0, 0.0, 180.0, true).abs() < 1e-12);
    }

    #[test]
    fn split_polygon_antimeridian_handles_dateline_crossing_and_0_360() {
        // Fiji-like box crossing ±180° in [-180, 180] coords
        let fiji_180 = vec![
            (175.0, -20.0),
            (-175.0, -20.0),
            (-175.0, -15.0),
            (175.0, -15.0),
        ];
        let pieces = split_polygon_antimeridian(&fiji_180, 0.0);
        assert_eq!(pieces.len(), 2, "expected east and west halves");
        for piece in &pieces {
            let min_lon = piece.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
            let max_lon = piece.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max_lon - min_lon <= 10.0,
                "piece should not span globe: [{min_lon}, {max_lon}]"
            );
        }

        // Same box in [0, 360] coords: [175, 185]
        let fiji_360 = vec![
            (175.0, -20.0),
            (185.0, -20.0),
            (185.0, -15.0),
            (175.0, -15.0),
        ];
        let pieces_360 = split_polygon_antimeridian(&fiji_360, 0.0);
        assert_eq!(pieces_360.len(), 2);

        // On Pacific-centered map (center_lon = 180): stays ONE intact polygon!
        let pieces_pac = split_polygon_antimeridian(&fiji_180, 180.0);
        assert_eq!(
            pieces_pac.len(),
            1,
            "Pacific-centered Fiji should remain a single intact polygon"
        );
    }

    #[test]
    fn split_polygon_closes_north_and_south_polar_caps_across_projections() {
        // Natural Arctic cap ring without artificial seam vertices
        let arctic_cap = vec![
            (0.0, 75.0),
            (60.0, 75.0),
            (120.0, 75.0),
            (180.0, 75.0),
            (-120.0, 75.0),
            (-60.0, 75.0),
        ];
        assert_eq!(detect_enclosed_pole(&arctic_cap), Some(90.0));

        // Works for center_lon = 0 and center_lon = 180 and center_lon = -45
        for clon in [0.0, 180.0, -45.0] {
            let pieces = split_polygon_antimeridian(&arctic_cap, clon);
            assert_eq!(
                pieces.len(),
                1,
                "polar cap should emit 1 closed cap polygon"
            );
            let cap = &pieces[0];
            let max_lat = cap.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            let min_lat = cap.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
            assert!(
                (max_lat - 90.0).abs() < 1e-6,
                "cap must reach North Pole (+90°), got {max_lat}"
            );
            assert!(
                (min_lat - 75.0).abs() < 1e-6,
                "cap base must stay at 75°, got {min_lat}"
            );
            // Must project without huge horizontal wrap streaks on Robinson & Mollweide
            for proj in [
                GeoProjection::Robinson,
                GeoProjection::Mollweide,
                GeoProjection::PlateCarree,
            ] {
                let projected: Vec<[f64; 2]> = cap
                    .iter()
                    .filter_map(|&(lo, la)| project_lonlat_shifted(lo, la, proj, clon))
                    .collect();
                assert_eq!(projected.len(), cap.len());
            }
        }

        // Southern polar cap in [0, 360] CW winding
        let south_cap = vec![(0.0, -70.0), (270.0, -70.0), (180.0, -70.0), (90.0, -70.0)];
        assert_eq!(detect_enclosed_pole(&south_cap), Some(-90.0));
        let sp = split_polygon_antimeridian(&south_cap, 0.0);
        assert_eq!(sp.len(), 1);
        let min_lat = sp[0].iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        assert!((min_lat - (-90.0)).abs() < 1e-6);

        // Point-in-polygon handles polar caps & dateline polygons accurately
        assert!(spherical_point_in_polygon(42.0, 85.0, &arctic_cap));
        assert!(!spherical_point_in_polygon(42.0, 60.0, &arctic_cap));
        assert!(spherical_point_in_polygon(15.0, -85.0, &south_cap));
        assert!(!spherical_point_in_polygon(15.0, -50.0, &south_cap));
    }

    #[test]
    fn natural_earth_antarctica_splits_cleanly_at_shifted_center_lon_and_polar() {
        let antarctica = crate::world_coastlines()
            .iter()
            .copied()
            .find(|poly| poly.iter().any(|&(_, lat)| lat <= -89.5))
            .expect("Antarctica polygon in bundled Natural Earth coastlines");

        assert_eq!(detect_enclosed_pole(antarctica), Some(-90.0));

        // On SouthPolarStereo, artificial (-180, -90)/(+180, -90) vertices are stripped
        let polar_pieces = prepare_polygon_for_projection(
            antarctica,
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
            0.0,
        );
        assert_eq!(polar_pieces.len(), 1);
        assert!(
            polar_pieces[0].iter().all(|&(_, lat)| lat > -89.5),
            "artificial pole-cut seam should be stripped on polar projection"
        );

        // On Pacific-centered Robinson (center_lon = 180), Antarctica closes cleanly along -90°
        let pac_pieces = prepare_polygon_for_projection(antarctica, GeoProjection::Robinson, 180.0);
        assert_eq!(pac_pieces.len(), 1);
        let min_lat = pac_pieces[0]
            .iter()
            .map(|p| p.1)
            .fold(f64::INFINITY, f64::min);
        assert!((min_lat - (-90.0)).abs() < 1e-6);
    }

    #[test]
    fn split_polyline_inserts_exact_boundary_points_for_2pt_dateline_crossing() {
        // 2-point line crossing dateline in [-180, 180]
        let segs = split_polyline_antimeridian(&[(170.0, 30.0), (-170.0, 40.0)], 0.0);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 2);
        assert_eq!(segs[1].len(), 2);
        assert!((segs[0][1].0 - (180.0 - SEAM_EPS)).abs() < 1e-9);
        assert!((segs[1][0].0 - (-180.0 + SEAM_EPS)).abs() < 1e-9);
        assert!((segs[0][1].1 - 35.0).abs() < 1e-9);
        assert!((segs[1][0].1 - 35.0).abs() < 1e-9);

        // Identical 2-point line expressed in [0, 360] coords: (170, 30) -> (190, 40)
        let segs_360 = split_polyline_antimeridian(&[(170.0, 30.0), (190.0, 40.0)], 0.0);
        assert_eq!(segs_360.len(), 2);
        assert!((segs_360[0][1].1 - 35.0).abs() < 1e-9);
        assert!((segs_360[1][0].1 - 35.0).abs() < 1e-9);

        // Same line with Pacific-centered center_lon = 180 stays a single unsplit segment!
        let segs_pac = split_polyline_antimeridian(&[(170.0, 30.0), (190.0, 40.0)], 180.0);
        assert_eq!(segs_pac.len(), 1);
        assert_eq!(segs_pac[0].len(), 2);
    }
}
