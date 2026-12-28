use super::*;

fn default_outward_normal() -> [f64; 2] {
    [0.0, -1.0]
}

fn default_tangent() -> [f64; 2] {
    [1.0, 0.0]
}

/// A meridian or parallel tick label positioned at an exact intersection with the map boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoTickLabel {
    pub x: f64,
    pub y: f64,
    pub label: String,
    /// `true` for longitude (meridian) labels, `false` for latitude (parallel) labels.
    pub is_lon: bool,
    /// Boundary side: `0 = bottom`, `1 = top`, `2 = left`, `3 = right`.
    pub side: u8,
    /// Underlying geographic coordinate value in degrees.
    #[serde(default)]
    pub value_deg: f64,
    /// Outward unit normal vector `[nx, ny]` in projected map coordinates (`+y` up).
    #[serde(default = "default_outward_normal")]
    pub normal: [f64; 2],
    /// Unit boundary tangent vector `[tx, ty]` in projected map coordinates (`+y` up).
    #[serde(default = "default_tangent")]
    pub tangent: [f64; 2],
    /// Boundary tangent angle in degrees in projected map coordinates (`(-90, 90]`).
    #[serde(default)]
    pub tangent_deg: f64,
    /// Priority score for collision avoidance (`3` = cardinal `0°`/`±90°`/`180°`, `2` = 30°/45°,
    /// `1` = 10°/15°, `0` = finer).
    #[serde(default)]
    pub priority: u8,
    /// `true` when placed along the equator because global poles collapse to a single point.
    #[serde(default)]
    pub is_inline_equator: bool,
}

/// Computes cardinal priority for collision avoidance (`0°`, `±90°`, `180°` highest).
pub fn geo_tick_priority(value_deg: f64, is_lon: bool) -> u8 {
    let val = if is_lon {
        normalize_lon_keep_180(value_deg)
    } else {
        value_deg.clamp(-90.0, 90.0)
    };
    let a = val.abs();
    if a < 1e-5 || (a - 90.0).abs() < 1e-5 || (is_lon && (a - 180.0).abs() < 1e-5) {
        3
    } else if (a / 30.0 - (a / 30.0).round()).abs() < 1e-4
        || (a / 45.0 - (a / 45.0).round()).abs() < 1e-4
    {
        2
    } else if (a / 10.0 - (a / 10.0).round()).abs() < 1e-4
        || (a / 15.0 - (a / 15.0).round()).abs() < 1e-4
    {
        1
    } else {
        0
    }
}

/// Formats a geographic meridian or parallel coordinate as degrees (e.g. `"60°W"`, `"0°"`,
/// `"30°E"`, `"30°N"`, `"60°S"`) or degrees-minutes-seconds (`"45°30'N"`) when `dms == true`.
pub fn format_geo_tick_label(value_deg: f64, is_lon: bool, dms: bool) -> String {
    let val = if is_lon {
        normalize_lon_keep_180(value_deg)
    } else {
        value_deg.clamp(-90.0, 90.0)
    };
    let abs_val = val.abs();
    let hemi = if is_lon {
        if val < -1e-9 {
            "W"
        } else if val > 1e-9 {
            "E"
        } else {
            ""
        }
    } else if val < -1e-9 {
        "S"
    } else if val > 1e-9 {
        "N"
    } else {
        ""
    };

    if dms {
        let total_arcsec = (abs_val * 3600.0).round() as i64;
        let deg = total_arcsec / 3600;
        let rem = total_arcsec % 3600;
        let min = rem / 60;
        let sec = rem % 60;
        let suffix = if (deg == 0 || (is_lon && deg == 180)) && min == 0 && sec == 0 {
            ""
        } else {
            hemi
        };
        if sec > 0 {
            format!("{deg}°{min}'{sec}\"{suffix}")
        } else if min > 0 {
            format!("{deg}°{min}'{suffix}")
        } else {
            format!("{deg}°{suffix}")
        }
    } else if (abs_val - abs_val.round()).abs() < 1e-6 {
        let deg = abs_val.round() as i64;
        if deg == 0 || (is_lon && deg == 180) {
            format!("{deg}°")
        } else {
            format!("{deg}°{hemi}")
        }
    } else {
        let s = format!("{abs_val:.2}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}°{hemi}")
    }
}

#[inline]
pub(super) fn normalize_vec2(v: [f64; 2], fallback: [f64; 2]) -> [f64; 2] {
    let len = v[0].hypot(v[1]);
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len]
    } else {
        fallback
    }
}

#[inline]
pub(super) fn orient_tangent_upright(t: [f64; 2]) -> ([f64; 2], f64) {
    let mut tx = t[0];
    let mut ty = t[1];
    let len = tx.hypot(ty);
    if !len.is_finite() || len <= 1e-12 {
        return ([1.0, 0.0], 0.0);
    }
    tx /= len;
    ty /= len;
    if tx < -1e-9 || (tx.abs() <= 1e-9 && ty < 0.0) {
        tx = -tx;
        ty = -ty;
    }
    let mut deg = ty.atan2(tx).to_degrees();
    if deg > 90.0 {
        deg -= 180.0;
    } else if deg <= -90.0 {
        deg += 180.0;
    }
    ([tx, ty], deg)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn make_tick_label(
    p: [f64; 2],
    value_deg: f64,
    is_lon: bool,
    side: u8,
    dms: bool,
    normal: [f64; 2],
    tangent_raw: [f64; 2],
    is_inline_equator: bool,
) -> GeoTickLabel {
    let fallback_n = match side {
        0 => [0.0, -1.0],
        1 => [0.0, 1.0],
        2 => [-1.0, 0.0],
        _ => [1.0, 0.0],
    };
    let n = normalize_vec2(normal, fallback_n);
    let t_seed = if tangent_raw[0].hypot(tangent_raw[1]) > 1e-12 {
        tangent_raw
    } else {
        [-n[1], n[0]]
    };
    let (tangent, tangent_deg) = orient_tangent_upright(t_seed);
    GeoTickLabel {
        x: p[0],
        y: p[1],
        label: format_geo_tick_label(value_deg, is_lon, dms),
        is_lon,
        side,
        value_deg,
        normal: n,
        tangent,
        tangent_deg,
        priority: geo_tick_priority(value_deg, is_lon),
        is_inline_equator,
    }
}

pub(super) fn is_inherently_rectangular(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::PlateCarree
            | GeoProjection::Mercator
            | GeoProjection::Miller { .. }
            | GeoProjection::TransverseMercator { .. }
            | GeoProjection::RotatedPole { .. }
            | GeoProjection::UTM { .. }
            | GeoProjection::Cassini { .. }
            | GeoProjection::CylindricalEqualArea { .. }
    )
}

pub(super) fn is_strictly_rectilinear(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::PlateCarree
            | GeoProjection::Mercator
            | GeoProjection::Miller { .. }
            | GeoProjection::CylindricalEqualArea { .. }
    )
}

pub(super) fn is_circular_limb_projection(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::Orthographic { .. }
            | GeoProjection::Geostationary { .. }
            | GeoProjection::NearsidePerspective { .. }
            | GeoProjection::Gnomonic { .. }
            | GeoProjection::Stereographic { .. }
            | GeoProjection::AzimuthalEquidistant { .. }
            | GeoProjection::LambertAzimuthalEqualArea { .. }
    )
}

/// Computes outward unit normal and boundary tangent from two boundary points `p_a -> p_b`
/// and a known interior sample `p_in` (so `dot(normal, p - p_in) >= 0`).
pub(super) fn edge_normal_and_tangent(
    p: [f64; 2],
    p_a: Option<[f64; 2]>,
    p_b: Option<[f64; 2]>,
    p_in: Option<[f64; 2]>,
    fallback_normal: [f64; 2],
) -> ([f64; 2], [f64; 2]) {
    let tangent = match (p_a, p_b) {
        (Some(a), Some(b)) => {
            let d = [b[0] - a[0], b[1] - a[1]];
            if d[0].hypot(d[1]) > 1e-10 {
                normalize_vec2(d, [-fallback_normal[1], fallback_normal[0]])
            } else {
                [-fallback_normal[1], fallback_normal[0]]
            }
        }
        _ => [-fallback_normal[1], fallback_normal[0]],
    };
    let mut normal = [-tangent[1], tangent[0]];
    if let Some(pin) = p_in {
        let out_vec = [p[0] - pin[0], p[1] - pin[1]];
        if out_vec[0].hypot(out_vec[1]) > 1e-12 {
            let dot = normal[0] * out_vec[0] + normal[1] * out_vec[1];
            if dot < 0.0 {
                normal = [-normal[0], -normal[1]];
            }
        } else if normal[0] * fallback_normal[0] + normal[1] * fallback_normal[1] < 0.0 {
            normal = [-normal[0], -normal[1]];
        }
    } else if normal[0] * fallback_normal[0] + normal[1] * fallback_normal[1] < 0.0 {
        normal = [-normal[0], -normal[1]];
    }
    (normal, tangent)
}

/// Bisects a parametric curve `eval(u) -> Option<[f64; 2]>` across a circular limb of radius `radius`
/// between an inside parameter `u_in` and an outside/culled parameter `u_out`.
fn bisect_circular_limb<F>(eval: &F, mut u_in: f64, mut u_out: f64, radius: f64) -> Option<[f64; 2]>
where
    F: Fn(f64) -> Option<[f64; 2]>,
{
    let mut best = eval(u_in)?;
    for _ in 0..42 {
        let mid = 0.5 * (u_in + u_out);
        match eval(mid) {
            Some(p) if p[0].hypot(p[1]) <= radius + 1e-9 => {
                u_in = mid;
                best = p;
            }
            _ => {
                u_out = mid;
            }
        }
    }
    let r = best[0].hypot(best[1]);
    if r.is_finite() && r > 1e-9 && radius.is_finite() && radius > 0.0 {
        Some([best[0] * (radius / r), best[1] * (radius / r)])
    } else {
        Some(best)
    }
}

/// Finds all exact intersections of a smooth parametric curve `eval(u)` (`u in [u0, u1]`) with a
/// circular boundary of radius `radius`.
pub(super) fn find_circular_limb_intersections<F>(
    eval: F,
    u0: f64,
    u1: f64,
    radius: f64,
    steps: usize,
) -> Vec<[f64; 2]>
where
    F: Fn(f64) -> Option<[f64; 2]>,
{
    let mut hits: Vec<[f64; 2]> = Vec::new();
    let mut push_dedup = |p: [f64; 2]| {
        if !p[0].is_finite() || !p[1].is_finite() {
            return;
        }
        let tol = (radius * 1e-3).max(1e-5);
        if hits.iter().all(|h| (h[0] - p[0]).hypot(h[1] - p[1]) > tol) {
            hits.push(p);
        }
    };

    let inside =
        |opt: Option<[f64; 2]>| -> bool { opt.is_some_and(|p| p[0].hypot(p[1]) <= radius + 1e-9) };

    let n = steps.max(32);
    let mut prev_u = u0;
    let mut prev_p = eval(prev_u);
    let mut prev_in = inside(prev_p);

    if prev_in
        && let Some(p) = prev_p
        && (p[0].hypot(p[1]) - radius).abs() <= radius * 2e-3
    {
        let r = p[0].hypot(p[1]).max(1e-12);
        push_dedup([p[0] * (radius / r), p[1] * (radius / r)]);
    }

    for i in 1..=n {
        let cur_u = u0 + (u1 - u0) * (i as f64) / (n as f64);
        let cur_p = eval(cur_u);
        let cur_in = inside(cur_p);
        if prev_in && !cur_in {
            if let Some(p) = bisect_circular_limb(&eval, prev_u, cur_u, radius) {
                push_dedup(p);
            }
        } else if !prev_in
            && cur_in
            && let Some(p) = bisect_circular_limb(&eval, cur_u, prev_u, radius)
        {
            push_dedup(p);
        }
        prev_u = cur_u;
        prev_p = cur_p;
        prev_in = cur_in;
    }

    if prev_in
        && let Some(p) = prev_p
        && (p[0].hypot(p[1]) - radius).abs() <= radius * 2e-3
    {
        let r = p[0].hypot(p[1]).max(1e-12);
        push_dedup([p[0] * (radius / r), p[1] * (radius / r)]);
    }

    hits
}

/// Finds all exact intersections of a smooth parametric curve `eval(u)` (`u in [u0, u1]`) with
/// the four edges of an axis-aligned rectangle `[xmin, xmax] x [ymin, ymax]`.
/// Returns `(point, side)` where `side` is `0=bottom, 1=top, 2=left, 3=right`.
pub(super) fn find_rect_boundary_intersections<F>(
    eval: F,
    u0: f64,
    u1: f64,
    bounds: (f64, f64, f64, f64),
    steps: usize,
) -> Vec<([f64; 2], u8)>
where
    F: Fn(f64) -> Option<[f64; 2]>,
{
    let (xmin, xmax, ymin, ymax) = bounds;
    let dx = (xmax - xmin).abs().max(1e-9);
    let dy = (ymax - ymin).abs().max(1e-9);
    let diag = dx.hypot(dy);
    let eps_x = dx * 1e-6;
    let eps_y = dy * 1e-6;
    let jump_x = dx * 0.65;
    let jump_y = dy * 0.65;

    let in_rect = |p: [f64; 2]| -> bool {
        p[0] >= xmin - eps_x && p[0] <= xmax + eps_x && p[1] >= ymin - eps_y && p[1] <= ymax + eps_y
    };

    let classify_edge = |p: [f64; 2]| -> Option<([f64; 2], u8)> {
        let d_bot = (p[1] - ymin).abs() / dy;
        let d_top = (p[1] - ymax).abs() / dy;
        let d_left = (p[0] - xmin).abs() / dx;
        let d_right = (p[0] - xmax).abs() / dx;
        let mut best_d = d_bot;
        let mut side = 0u8;
        if d_top < best_d {
            best_d = d_top;
            side = 1;
        }
        if d_left < best_d {
            best_d = d_left;
            side = 2;
        }
        if d_right < best_d {
            best_d = d_right;
            side = 3;
        }
        if best_d > 5e-3 {
            return None;
        }
        let snapped = match side {
            0 => [p[0].clamp(xmin, xmax), ymin],
            1 => [p[0].clamp(xmin, xmax), ymax],
            2 => [xmin, p[1].clamp(ymin, ymax)],
            _ => [xmax, p[1].clamp(ymin, ymax)],
        };
        Some((snapped, side))
    };

    let mut hits: Vec<([f64; 2], u8)> = Vec::new();
    let mut push_dedup = |p: [f64; 2], side: u8| {
        let tol = diag * 2e-3;
        if hits
            .iter()
            .all(|&(hp, hs)| hs != side || (hp[0] - p[0]).hypot(hp[1] - p[1]) > tol)
        {
            hits.push((p, side));
        }
    };

    let bisect_rect = |mut u_in: f64, mut u_out: f64| -> Option<([f64; 2], u8)> {
        let mut best_in = eval(u_in)?;
        for _ in 0..40 {
            let mid = 0.5 * (u_in + u_out);
            match eval(mid) {
                Some(p)
                    if in_rect(p)
                        && (p[0] - best_in[0]).abs() <= jump_x
                        && (p[1] - best_in[1]).abs() <= jump_y =>
                {
                    u_in = mid;
                    best_in = p;
                }
                _ => {
                    u_out = mid;
                }
            }
        }
        classify_edge(best_in)
    };

    let n = steps.max(48);
    let mut prev_u = u0;
    let mut prev_p = eval(prev_u);
    let mut prev_in = prev_p.is_some_and(in_rect);

    if prev_in
        && let Some(p) = prev_p
        && let Some((snapped, side)) = classify_edge(p)
    {
        push_dedup(snapped, side);
    }

    for i in 1..=n {
        let cur_u = u0 + (u1 - u0) * (i as f64) / (n as f64);
        let cur_p = eval(cur_u);
        let cur_in = cur_p.is_some_and(in_rect);

        let seam_jump = match (prev_p, cur_p) {
            (Some(a), Some(b)) => (a[0] - b[0]).abs() > jump_x || (a[1] - b[1]).abs() > jump_y,
            _ => false,
        };

        if !seam_jump {
            if prev_in && !cur_in {
                if let Some((p, side)) = bisect_rect(prev_u, cur_u) {
                    push_dedup(p, side);
                }
            } else if !prev_in
                && cur_in
                && let Some((p, side)) = bisect_rect(cur_u, prev_u)
            {
                push_dedup(p, side);
            }
        }

        prev_u = cur_u;
        prev_p = cur_p;
        prev_in = cur_in;
    }

    if prev_in
        && let Some(p) = prev_p
        && let Some((snapped, side)) = classify_edge(p)
    {
        push_dedup(snapped, side);
    }

    hits
}

pub(super) fn rect_side_normal_and_tangent(side: u8) -> ([f64; 2], [f64; 2]) {
    match side {
        0 => ([0.0, -1.0], [1.0, 0.0]),
        1 => ([0.0, 1.0], [1.0, 0.0]),
        2 => ([-1.0, 0.0], [0.0, 1.0]),
        _ => ([1.0, 0.0], [0.0, 1.0]),
    }
}
