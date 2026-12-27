//! Pure-Rust meteorological wind barbs and pole-safe spherical RK4 streamlines.
//!
//! Shared across SVG, PDF, WGPU, and CPU raster backends so all output formats emit
//! identical WMO wind-barb geometry and singularity-free spherical streamlines.

use crate::norm::ColorNorm;
use plotato_geo::{
    GeoProjection, inverse_project_lonlat_shifted, lonlat_to_sphere3d, project_lonlat_shifted,
    projection_bounds, projection_extent_bounds,
};
use serde::{Deserialize, Serialize};

// ===========================================================================
// 1. WMO Meteorological Wind Barbs
// ===========================================================================

/// Configurable speed increments for meteorological wind barbs (default WMO: 5 / 10 / 50 kt).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BarbIncrements {
    /// Speed increment represented by a half-barb (default `5.0`).
    pub half: f64,
    /// Speed increment represented by a full barb (default `10.0`).
    pub full: f64,
    /// Speed increment represented by a filled pennant / flag (default `50.0`).
    pub flag: f64,
}

impl Default for BarbIncrements {
    fn default() -> Self {
        Self {
            half: 5.0,
            full: 10.0,
            flag: 50.0,
        }
    }
}

impl BarbIncrements {
    /// Construct custom barb speed increments `(half, full, flag)`.
    pub const fn new(half: f64, full: f64, flag: f64) -> Self {
        Self { half, full, flag }
    }

    /// Return sanitized, strictly ascending positive increments `(half, full, flag)`.
    #[inline]
    pub fn sanitized(self) -> (f64, f64, f64) {
        let half = if self.half.is_finite() && self.half > 0.0 {
            self.half
        } else {
            5.0
        };
        let full = if self.full.is_finite() && self.full > half {
            self.full
        } else {
            half * 2.0
        };
        let flag = if self.flag.is_finite() && self.flag > full {
            self.flag
        } else {
            full * 5.0
        };
        (half, full, flag)
    }
}

/// Barb feather side orientation mode.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BarbFlip {
    /// Automatic WMO convention: standard Northern Hemisphere orientation (`false`) on
    /// Cartesian axes and for `lat >= 0.0` on Geo axes; flipped (`true`, feathers to the
    /// right of wind) for Southern Hemisphere `lat < 0.0` on Geo axes.
    #[default]
    Auto,
    /// Uniform explicit orientation for all barbs (`true` = Southern Hemisphere / flipped).
    Uniform(bool),
    /// Per-station explicit flip flags.
    PerPoint(Vec<bool>),
}

/// Resolve whether barb `index` should be flipped (`true` = feathers to the right of wind).
#[inline]
pub fn resolve_barb_flip(
    flip: Option<&BarbFlip>,
    index: usize,
    is_geo: bool,
    lat_deg: f64,
) -> bool {
    match flip {
        None | Some(BarbFlip::Auto) => is_geo && lat_deg.is_finite() && lat_deg < 0.0,
        Some(BarbFlip::Uniform(b)) => *b,
        Some(BarbFlip::PerPoint(flags)) => flags.get(index).copied().unwrap_or(false),
    }
}

/// Result of decomposing a wind speed into WMO barb symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarbDecomposition {
    /// `true` when rounded speed is zero (draw open calm circle at station).
    pub calm: bool,
    /// Number of 50-unit filled triangular pennants / flags.
    pub flags: usize,
    /// Number of 10-unit full barb feathers.
    pub full_barbs: usize,
    /// Number of 5-unit half barb feathers.
    pub half_barbs: usize,
}

/// Decompose a wind speed into WMO calm / pennant / full-barb / half-barb counts
/// using configurable `increments` (default `5 / 10 / 50`).
///
/// Extreme speeds are capped at `200 * half` to avoid pathological geometry counts.
pub fn decompose_wind_barb(speed: f64, increments: BarbIncrements) -> BarbDecomposition {
    if !speed.is_finite() || speed < 0.0 {
        return BarbDecomposition {
            calm: true,
            flags: 0,
            full_barbs: 0,
            half_barbs: 0,
        };
    }
    let (half, full, flag) = increments.sanitized();
    let half_units = (speed / half).round().clamp(0.0, 200.0);
    if half_units < 0.5 {
        return BarbDecomposition {
            calm: true,
            flags: 0,
            full_barbs: 0,
            half_barbs: 0,
        };
    }

    let mut rem = half_units * half;
    let eps = 1e-9 * half;
    let flags = ((rem + eps) / flag).floor().max(0.0) as usize;
    rem = (rem - flags as f64 * flag).max(0.0);
    let full_barbs = ((rem + eps) / full).floor().max(0.0) as usize;
    rem = (rem - full_barbs as f64 * full).max(0.0);
    let half_barbs = ((rem + eps) / half).floor().max(0.0) as usize;

    if flags == 0 && full_barbs == 0 && half_barbs == 0 {
        return BarbDecomposition {
            calm: true,
            flags: 0,
            full_barbs: 0,
            half_barbs: 0,
        };
    }

    BarbDecomposition {
        calm: false,
        flags,
        full_barbs,
        half_barbs,
    }
}

/// Screen-space geometry primitives for a single meteorological wind barb.
#[derive(Debug, Clone, PartialEq)]
pub struct BarbGeometry {
    /// If `Some(r)`, draw a calm open circle centered at `(px, py)` with radius `r` pt.
    pub calm_radius: Option<f64>,
    /// Shaft segment `[station, tail_tip]` extending into the wind.
    pub shaft: Option<([f64; 2], [f64; 2])>,
    /// Filled triangular pennants (each `[base1, base2, apex]`).
    pub flags: Vec<[[f64; 2]; 3]>,
    /// Feather line segments (full and half barbs).
    pub barbs: Vec<([f64; 2], [f64; 2])>,
}

/// Build WMO meteorological wind-barb primitives in screen coordinates (`+x` right, `+y` down).
///
/// - `(px, py)`: station location in screen points.
/// - `(wx, wy)`: downwind direction vector in screen points (need not be unit-length).
/// - `speed`: physical wind speed (e.g. knots or m/s) decomposed using `increments`.
/// - `length_pt`: shaft length in points (clamped `>= 6.0`).
/// - `flip_barb`: `false` for Northern Hemisphere (feathers to the left of wind),
///   `true` for Southern Hemisphere (feathers to the right of wind).
#[allow(clippy::too_many_arguments)]
pub fn build_barb_geometry(
    px: f64,
    py: f64,
    wx: f64,
    wy: f64,
    speed: f64,
    length_pt: f64,
    flip_barb: bool,
    increments: BarbIncrements,
) -> BarbGeometry {
    let len_pt = if length_pt.is_finite() {
        length_pt.max(6.0)
    } else {
        14.0
    };
    let decomp = decompose_wind_barb(speed, increments);
    if decomp.calm {
        return BarbGeometry {
            calm_radius: Some((len_pt * 0.16).clamp(1.8, 3.5)),
            shaft: None,
            flags: Vec::new(),
            barbs: Vec::new(),
        };
    }

    let wlen = wx.hypot(wy);
    if !wlen.is_finite() || wlen < 1e-12 {
        return BarbGeometry {
            calm_radius: Some((len_pt * 0.16).clamp(1.8, 3.5)),
            shaft: None,
            flags: Vec::new(),
            barbs: Vec::new(),
        };
    }

    let dx = wx / wlen;
    let dy = wy / wlen;
    // Shaft extends from station INTO the wind (-dx, -dy).
    let sx = -dx;
    let sy = -dy;
    // Left of wind direction in screen coords (+y down) is (dy, -dx); flip for Southern Hemisphere.
    let side = if flip_barb { -1.0 } else { 1.0 };
    let bx_dir = side * dy;
    let by_dir = -side * dx;

    let tip = [px + sx * len_pt, py + sy * len_pt];
    let barb_len = len_pt * 0.40;
    let slant = len_pt * 0.14;

    let total_weight = decomp.flags as f64 * 1.6 + (decomp.full_barbs + decomp.half_barbs) as f64;
    let unit_step = if total_weight > 0.0 {
        (len_pt * 0.14).min((len_pt * 0.78) / total_weight)
    } else {
        len_pt * 0.14
    };

    let mut flags = Vec::with_capacity(decomp.flags);
    let mut barbs = Vec::with_capacity(decomp.full_barbs + decomp.half_barbs);
    let mut cursor = len_pt;

    for _ in 0..decomp.flags {
        let pos2 = (cursor - 1.3 * unit_step).max(0.0);
        let b1 = [px + sx * cursor, py + sy * cursor];
        let b2 = [px + sx * pos2, py + sy * pos2];
        let apex = [
            b1[0] + sx * slant + bx_dir * barb_len,
            b1[1] + sy * slant + by_dir * barb_len,
        ];
        flags.push([b1, b2, apex]);
        cursor = (pos2 - 0.3 * unit_step).max(0.0);
    }

    for _ in 0..decomp.full_barbs {
        let base = [px + sx * cursor, py + sy * cursor];
        let tip_f = [
            base[0] + sx * slant + bx_dir * barb_len,
            base[1] + sy * slant + by_dir * barb_len,
        ];
        barbs.push((base, tip_f));
        cursor = (cursor - unit_step).max(0.0);
    }

    for h_idx in 0..decomp.half_barbs {
        // WMO convention: a solitary half-barb is inset slightly from the shaft tail tip
        // so it cannot be mistaken for a full barb at the end of the shaft.
        let pos = if decomp.flags == 0 && decomp.full_barbs == 0 && h_idx == 0 {
            0.82 * len_pt
        } else {
            cursor
        };
        let base = [px + sx * pos, py + sy * pos];
        let tip_h = [
            base[0] + sx * (0.5 * slant) + bx_dir * (0.5 * barb_len),
            base[1] + sy * (0.5 * slant) + by_dir * (0.5 * barb_len),
        ];
        barbs.push((base, tip_h));
        cursor = (pos - unit_step).max(0.0);
    }

    BarbGeometry {
        calm_radius: None,
        shaft: Some(([px, py], tip)),
        flags,
        barbs,
    }
}

/// Resolve `(vmin, vmax)` normalization bounds for color-mapped wind barbs using either
/// explicit scalar `c_values` or wind speed `hypot(u, v)`.
pub fn resolve_barb_scalar_bounds(
    u: &[f64],
    v: &[f64],
    c_values: Option<&[f64]>,
    vmin: Option<f64>,
    vmax: Option<f64>,
) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    if let Some(cv) = c_values {
        for &val in cv {
            if val.is_finite() {
                lo = lo.min(val);
                hi = hi.max(val);
            }
        }
    } else {
        for (&ui, &vi) in u.iter().zip(v.iter()) {
            if ui.is_finite() && vi.is_finite() {
                let sp = ui.hypot(vi);
                if sp.is_finite() {
                    lo = lo.min(sp);
                    hi = hi.max(sp);
                }
            }
        }
    }
    let resolved_lo = vmin
        .filter(|val| val.is_finite())
        .unwrap_or(if lo.is_finite() { lo } else { 0.0 });
    let resolved_hi = vmax
        .filter(|val| val.is_finite())
        .unwrap_or(if hi.is_finite() { hi } else { 1.0 });
    (resolved_lo, resolved_hi)
}

// ===========================================================================
// 2. Pole-Safe Spherical RK4 Streamlines
// ===========================================================================

/// A single spherical streamline projected into map coordinates and split cleanly at
/// antimeridian seams or orthographic horizons.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoStreamline {
    /// Continuous projected map coordinate segments `[[X, Y], ...]`.
    pub segments: Vec<Vec<[f64; 2]>>,
    /// Geographic `(lon_deg, lat_deg)` vertices parallel to `segments`.
    pub lonlat_segments: Vec<Vec<[f64; 2]>>,
    /// Physical wind/flow speed `hypot(u, v)` at each vertex, parallel to `segments`.
    pub speed_segments: Vec<Vec<f64>>,
    /// Optional interpolated per-vertex linewidth from `linewidth_field`, parallel to `segments`.
    pub width_segments: Vec<Vec<f64>>,
}

/// Resolve the stroke width for a streamline segment given optional `linewidth_field` sample,
/// speed-mapped `linewidth_range`, and base `linewidth`.
#[inline]
pub fn resolve_stream_segment_linewidth(
    speed: f64,
    field_lw: Option<f64>,
    base_lw: f64,
    linewidth_range: Option<(f64, f64)>,
    smin: f64,
    smax: f64,
    norm: &ColorNorm,
) -> f64 {
    if let Some(flw) = field_lw.filter(|v| v.is_finite() && *v > 0.0) {
        return flw.max(0.3);
    }
    if let Some((lw_min, lw_max)) = linewidth_range
        && lw_min.is_finite()
        && lw_max.is_finite()
    {
        let lo = lw_min.max(0.25);
        let hi = lw_max.max(lo);
        let t = norm.normalize(speed, smin, smax).clamp(0.0, 1.0);
        return (lo + t * (hi - lo)).max(0.3);
    }
    if base_lw.is_finite() {
        base_lw.max(0.4)
    } else {
        1.0
    }
}

/// Arrowhead placement anchor computed along a screen-space streamline segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamArrowAnchor {
    /// Anchor position `(x, y)` in screen points.
    pub pos: [f64; 2],
    /// Unit forward tangent `(ux, uy)` in screen points.
    pub dir: [f64; 2],
    /// Nearest vertex index on the segment (for speed/color/width lookup).
    pub vertex_idx: usize,
}

/// Compute clean arc-length arrowhead anchor(s) along a screen-space polyline segment.
///
/// Segments shorter than `1.8 * head_len` receive no arrowhead to avoid stub artifacts.
/// Longer segments receive 1 anchor at the arc-length midpoint, or up to 3 evenly spaced
/// anchors for very long streamlines spanning the map.
pub fn stream_arrow_anchors(mapped: &[[f64; 2]], head_len: f64) -> Vec<StreamArrowAnchor> {
    if mapped.len() < 2 {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(mapped.len());
    cum.push(0.0_f64);
    for w in mapped.windows(2) {
        let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        cum.push(cum.last().copied().unwrap_or(0.0) + if d.is_finite() { d } else { 0.0 });
    }
    let total = *cum.last().unwrap_or(&0.0);
    if !total.is_finite() || total < (1.8 * head_len).max(6.0) {
        return Vec::new();
    }

    let n_arrows = if total > 240.0 {
        3usize
    } else if total > 130.0 {
        2usize
    } else {
        1usize
    };

    let sample_at = |target_s: f64| -> ([f64; 2], usize) {
        let idx = cum
            .partition_point(|&s| s <= target_s)
            .saturating_sub(1)
            .min(mapped.len() - 2);
        let seg_len = (cum[idx + 1] - cum[idx]).max(1e-12);
        let t = ((target_s - cum[idx]) / seg_len).clamp(0.0, 1.0);
        let p = [
            mapped[idx][0] + t * (mapped[idx + 1][0] - mapped[idx][0]),
            mapped[idx][1] + t * (mapped[idx + 1][1] - mapped[idx][1]),
        ];
        let v_idx = if t >= 0.5 { idx + 1 } else { idx };
        (p, v_idx)
    };

    let mut anchors = Vec::with_capacity(n_arrows);
    let delta = (0.35 * head_len).clamp(1.2, 4.0);
    for k in 0..n_arrows {
        let frac = (k as f64 + 0.5) / n_arrows as f64;
        let s_mid = frac * total;
        let (pos, v_idx) = sample_at(s_mid);
        let (p_prev, _) = sample_at((s_mid - delta).max(0.0));
        let (p_next, _) = sample_at((s_mid + delta).min(total));
        let dx = p_next[0] - p_prev[0];
        let dy = p_next[1] - p_prev[1];
        let len = dx.hypot(dy);
        if len > 1e-4 && len.is_finite() {
            anchors.push(StreamArrowAnchor {
                pos,
                dir: [dx / len, dy / len],
                vertex_idx: v_idx,
            });
        }
    }
    anchors
}

/// Bilinearly sample a 2D regular scalar grid (ascending or descending 1D or 2D `x`, `y`).
pub fn sample_regular_grid_2d(
    x: &[f64],
    y: &[f64],
    field: &[f64],
    nrows: usize,
    ncols: usize,
    px: f64,
    py: f64,
) -> Option<f64> {
    if nrows < 2 || ncols < 2 || field.len() != nrows * ncols || !px.is_finite() || !py.is_finite()
    {
        return None;
    }
    let (xg, yg): (Vec<f64>, Vec<f64>) = if x.len() == ncols && y.len() == nrows {
        (x.to_vec(), y.to_vec())
    } else if x.len() == nrows * ncols && y.len() == nrows * ncols {
        (
            (0..ncols).map(|c| x[c]).collect(),
            (0..nrows).map(|r| y[r * ncols]).collect(),
        )
    } else {
        return None;
    };
    let x_asc = xg.windows(2).all(|w| w[1] > w[0]);
    let x_desc = xg.windows(2).all(|w| w[1] < w[0]);
    let y_asc = yg.windows(2).all(|w| w[1] > w[0]);
    let y_desc = yg.windows(2).all(|w| w[1] < w[0]);
    if (!x_asc && !x_desc) || (!y_asc && !y_desc) {
        return None;
    }
    let (c, tx) = find_cell_1d(&xg, x_asc, px)?;
    let (r, ty) = find_cell_1d(&yg, y_asc, py)?;
    let v00 = field[r * ncols + c];
    let v10 = field[r * ncols + c + 1];
    let v01 = field[(r + 1) * ncols + c];
    let v11 = field[(r + 1) * ncols + c + 1];
    if !v00.is_finite() || !v10.is_finite() || !v01.is_finite() || !v11.is_finite() {
        return None;
    }
    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    Some(wy0 * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11))
}

#[inline]
fn find_cell_1d(coords: &[f64], asc: bool, val: f64) -> Option<(usize, f64)> {
    let len = coords.len();
    if len < 2 || !val.is_finite() {
        return None;
    }
    if asc {
        if val < coords[0] - 1e-9 || val > coords[len - 1] + 1e-9 {
            return None;
        }
        let v = val.clamp(coords[0], coords[len - 1]);
        if v <= coords[0] {
            return Some((0, 0.0));
        }
        if v >= coords[len - 1] {
            return Some((len - 2, 1.0));
        }
        let idx = coords
            .partition_point(|&c| c <= v)
            .saturating_sub(1)
            .min(len - 2);
        let t = ((v - coords[idx]) / (coords[idx + 1] - coords[idx])).clamp(0.0, 1.0);
        Some((idx, t))
    } else {
        if val > coords[0] + 1e-9 || val < coords[len - 1] - 1e-9 {
            return None;
        }
        let v = val.clamp(coords[len - 1], coords[0]);
        if v >= coords[0] {
            return Some((0, 0.0));
        }
        if v <= coords[len - 1] {
            return Some((len - 2, 1.0));
        }
        let idx = coords
            .partition_point(|&c| c >= v)
            .saturating_sub(1)
            .min(len - 2);
        let t = ((v - coords[idx]) / (coords[idx + 1] - coords[idx])).clamp(0.0, 1.0);
        Some((idx, t))
    }
}

#[inline]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !n.is_finite() || n <= 1e-15 {
        None
    } else {
        Some([v[0] / n, v[1] / n, v[2] / n])
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn unit_vec_to_lonlat_deg(p: [f64; 3]) -> (f64, f64) {
    let lat = p[2].clamp(-1.0, 1.0).asin().to_degrees().clamp(-90.0, 90.0);
    let lon = p[1].atan2(p[0]).to_degrees();
    (lon, lat)
}

#[inline]
fn uv_to_sphere_vel3d(lon_deg: f64, lat_deg: f64, u: f64, v: f64) -> [f64; 3] {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.clamp(-90.0, 90.0).to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let ex = -sin_lon;
    let ey = cos_lon;
    let ez = 0.0;
    let nx = -sin_lat * cos_lon;
    let ny = -sin_lat * sin_lon;
    let nz = cos_lat;
    [u * ex + v * nx, u * ey + v * ny, u * ez + v * nz]
}

/// Generate a spiral-inward ordering of `(mx, my)` mask cells (matches Matplotlib's
/// boundary-first seeding for balanced, long streamlines).
fn spiral_mask_order(w: usize, h: usize) -> Vec<(usize, usize)> {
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
fn project_geo_stream_segments(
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

/// Integrate pole-safe spherical streamlines via 4th-order Runge-Kutta (RK4) on the unit
/// sphere `S^2` with projected-space occupancy-mask spacing, cyclic antimeridian wrapping,
/// and singularity-free cross-polar velocity continuation.
#[allow(clippy::too_many_arguments)]
pub fn compute_geo_streamlines(
    lon_grid: &[f64],
    lat_grid: &[f64],
    u: &[f64],
    v: &[f64],
    linewidth_field: Option<&[f64]>,
    nrows: usize,
    ncols: usize,
    density: f64,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<GeoStreamline> {
    if nrows < 2 || ncols < 2 || u.len() != nrows * ncols || v.len() != nrows * ncols {
        return Vec::new();
    }
    let lw_field = linewidth_field.filter(|f| f.len() == nrows * ncols);

    let (lons, lats): (Vec<f64>, Vec<f64>) = if lon_grid.len() == ncols && lat_grid.len() == nrows {
        (lon_grid.to_vec(), lat_grid.to_vec())
    } else if lon_grid.len() == nrows * ncols && lat_grid.len() == nrows * ncols {
        (
            (0..ncols).map(|c| lon_grid[c]).collect(),
            (0..nrows).map(|r| lat_grid[r * ncols]).collect(),
        )
    } else {
        return Vec::new();
    };

    if lons.iter().any(|x| !x.is_finite()) || lats.iter().any(|y| !y.is_finite()) {
        return Vec::new();
    }
    let lon_asc = lons.windows(2).all(|w| w[1] > w[0]);
    let lon_desc = lons.windows(2).all(|w| w[1] < w[0]);
    let lat_asc = lats.windows(2).all(|w| w[1] > w[0]);
    let lat_desc = lats.windows(2).all(|w| w[1] < w[0]);
    if (!lon_asc && !lon_desc) || (!lat_asc && !lat_desc) {
        return Vec::new();
    }

    let lon_min = lons[0].min(lons[ncols - 1]);
    let lon_max = lons[0].max(lons[ncols - 1]);
    let lat_min = lats[0].min(lats[nrows - 1]);
    let lat_max = lats[0].max(lats[nrows - 1]);
    let lon_span = lon_max - lon_min;
    let lat_span = lat_max - lat_min;
    if lon_span <= 0.0 || lat_span <= 0.0 {
        return Vec::new();
    }

    let avg_dlon = lon_span / (ncols - 1) as f64;
    let avg_dlat = lat_span / (nrows - 1) as f64;
    let is_cyclic_lon = lon_span >= 360.0 - 1.5 * avg_dlon;
    let has_north_pole = lat_max >= 90.0 - 1.5 * avg_dlat;
    let has_south_pole = lat_min <= -90.0 + 1.5 * avg_dlat;

    let mut max_speed = 0.0_f64;
    for (&ui, &vi) in u.iter().zip(v.iter()) {
        if ui.is_finite() && vi.is_finite() {
            max_speed = max_speed.max(ui.hypot(vi));
        }
    }
    if !max_speed.is_finite() || max_speed <= 0.0 {
        return Vec::new();
    }
    let stagnation = max_speed * 1e-6;

    // Sample (u, v, optional_lw) at geographic (lon_deg, lat_deg) with cyclic lon wrap.
    let sample_uv_lonlat = |lon_deg: f64, lat_deg: f64| -> Option<(f64, f64, Option<f64>)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let eff_lat = if lat_deg > lat_max && has_north_pole {
            lat_max
        } else if lat_deg < lat_min && has_south_pole {
            lat_min
        } else if lat_deg < lat_min - 1e-6 || lat_deg > lat_max + 1e-6 {
            return None;
        } else {
            lat_deg.clamp(lat_min, lat_max)
        };
        let (r, ty) = find_cell_1d(&lats, lat_asc, eff_lat)?;

        let (c0, c1, tx) = if is_cyclic_lon {
            let wrapped = lon_min + (lon_deg - lon_min).rem_euclid(360.0);
            if wrapped <= lon_max + 1e-9 {
                let (c, t) = find_cell_1d(&lons, lon_asc, wrapped.clamp(lon_min, lon_max))?;
                (c, c + 1, t)
            } else {
                // Seam gap between lon_max and lon_min + 360.0 (e.g. 350..360 for 0..350 grids).
                let gap = (lon_min + 360.0 - lon_max).max(1e-9);
                let t = ((wrapped - lon_max) / gap).clamp(0.0, 1.0);
                if lon_asc {
                    (ncols - 1, 0, t)
                } else {
                    (0, ncols - 1, t)
                }
            }
        } else {
            // Support grids specified in [0, 360] or [-180, 180] seamlessly.
            let cand_lon = if lon_deg >= lon_min - 1e-6 && lon_deg <= lon_max + 1e-6 {
                lon_deg
            } else if lon_deg + 360.0 >= lon_min - 1e-6 && lon_deg + 360.0 <= lon_max + 1e-6 {
                lon_deg + 360.0
            } else if lon_deg - 360.0 >= lon_min - 1e-6 && lon_deg - 360.0 <= lon_max + 1e-6 {
                lon_deg - 360.0
            } else {
                return None;
            };
            let (c, t) = find_cell_1d(&lons, lon_asc, cand_lon)?;
            (c, c + 1, t)
        };

        let i00 = r * ncols + c0;
        let i10 = r * ncols + c1;
        let i01 = (r + 1) * ncols + c0;
        let i11 = (r + 1) * ncols + c1;
        let u00 = u[i00];
        let u10 = u[i10];
        let u01 = u[i01];
        let u11 = u[i11];
        let v00 = v[i00];
        let v10 = v[i10];
        let v01 = v[i01];
        let v11 = v[i11];
        if !u00.is_finite()
            || !u10.is_finite()
            || !u01.is_finite()
            || !u11.is_finite()
            || !v00.is_finite()
            || !v10.is_finite()
            || !v01.is_finite()
            || !v11.is_finite()
        {
            return None;
        }
        let wx0 = 1.0 - tx;
        let wy0 = 1.0 - ty;
        let uu = wy0 * (wx0 * u00 + tx * u10) + ty * (wx0 * u01 + tx * u11);
        let vv = wy0 * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
        let lw_val = lw_field.and_then(|f| {
            let l00 = f[i00];
            let l10 = f[i10];
            let l01 = f[i01];
            let l11 = f[i11];
            if l00.is_finite() && l10.is_finite() && l01.is_finite() && l11.is_finite() {
                Some(wy0 * (wx0 * l00 + tx * l10) + ty * (wx0 * l01 + tx * l11))
            } else {
                None
            }
        });
        Some((uu, vv, lw_val))
    };

    // Precompute smooth 3D cross-polar tangent vectors at North/South poles when cyclic & pole-covered.
    let compute_pole_vec3d = |pole_lat: f64| -> Option<([f64; 3], Option<f64>)> {
        let mut sum = [0.0_f64; 3];
        let mut lw_sum = 0.0_f64;
        let mut lw_cnt = 0usize;
        let mut cnt = 0usize;
        for k in 0..8 {
            let lon_k = -180.0 + 45.0 * k as f64;
            if let Some((uk, vk, lwk)) = sample_uv_lonlat(lon_k, pole_lat) {
                let v3 = uv_to_sphere_vel3d(lon_k, pole_lat, uk, vk);
                sum[0] += v3[0];
                sum[1] += v3[1];
                sum[2] += v3[2];
                cnt += 1;
                if let Some(lw) = lwk {
                    lw_sum += lw;
                    lw_cnt += 1;
                }
            }
        }
        if cnt == 0 {
            return None;
        }
        let inv = 1.0 / cnt as f64;
        let avg_lw = (lw_cnt > 0).then_some(lw_sum / lw_cnt as f64);
        Some(([sum[0] * inv, sum[1] * inv, sum[2] * inv], avg_lw))
    };

    let north_pole_vel = if is_cyclic_lon && has_north_pole {
        compute_pole_vec3d((lat_max - 0.8).clamp(85.0, 89.2))
    } else {
        None
    };
    let south_pole_vel = if is_cyclic_lon && has_south_pole {
        compute_pole_vec3d((lat_min + 0.8).clamp(-89.2, -85.0))
    } else {
        None
    };

    // Sample singularity-free 3D tangent velocity on S^2 at unit vector `p`.
    let sample_vel3d = |p: [f64; 3]| -> Option<([f64; 3], f64, Option<f64>)> {
        let (lon_deg, lat_deg) = unit_vec_to_lonlat_deg(p);

        // Smooth pole cap transition for |lat| > 88.5 deg so streamlines cross poles cleanly.
        if lat_deg > 88.5
            && let Some((pv, plw)) = north_pole_vel
        {
            let w = ((lat_deg - 88.5) / 1.0).clamp(0.0, 1.0);
            let s = w * w * (3.0 - 2.0 * w);
            let direct = sample_uv_lonlat(lon_deg, lat_deg)
                .map(|(uu, vv, lw)| (uv_to_sphere_vel3d(lon_deg, lat_deg, uu, vv), lw));
            let (raw_v, raw_lw) = if let Some((dv, dlw)) = direct {
                let blended = [
                    (1.0 - s) * dv[0] + s * pv[0],
                    (1.0 - s) * dv[1] + s * pv[1],
                    (1.0 - s) * dv[2] + s * pv[2],
                ];
                let blw = match (dlw, plw) {
                    (Some(a), Some(b)) => Some((1.0 - s) * a + s * b),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                (blended, blw)
            } else {
                (pv, plw)
            };
            // Project onto tangent plane of S^2 at p
            let radial = dot3(raw_v, p);
            let vt = [
                raw_v[0] - radial * p[0],
                raw_v[1] - radial * p[1],
                raw_v[2] - radial * p[2],
            ];
            let spd = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
            return Some((vt, spd, raw_lw));
        }
        if lat_deg < -88.5
            && let Some((pv, plw)) = south_pole_vel
        {
            let w = ((-lat_deg - 88.5) / 1.0).clamp(0.0, 1.0);
            let s = w * w * (3.0 - 2.0 * w);
            let direct = sample_uv_lonlat(lon_deg, lat_deg)
                .map(|(uu, vv, lw)| (uv_to_sphere_vel3d(lon_deg, lat_deg, uu, vv), lw));
            let (raw_v, raw_lw) = if let Some((dv, dlw)) = direct {
                let blended = [
                    (1.0 - s) * dv[0] + s * pv[0],
                    (1.0 - s) * dv[1] + s * pv[1],
                    (1.0 - s) * dv[2] + s * pv[2],
                ];
                let blw = match (dlw, plw) {
                    (Some(a), Some(b)) => Some((1.0 - s) * a + s * b),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                (blended, blw)
            } else {
                (pv, plw)
            };
            let radial = dot3(raw_v, p);
            let vt = [
                raw_v[0] - radial * p[0],
                raw_v[1] - radial * p[1],
                raw_v[2] - radial * p[2],
            ];
            let spd = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
            return Some((vt, spd, raw_lw));
        }

        let (uu, vv, lw) = sample_uv_lonlat(lon_deg, lat_deg)?;
        let vt = uv_to_sphere_vel3d(lon_deg, lat_deg, uu, vv);
        let spd = uu.hypot(vv);
        Some((vt, spd, lw))
    };

    // Determine projected viewport & seeding mask box.
    let (vp_xmin, vp_xmax, vp_ymin, vp_ymax) =
        projection_extent_bounds(projection, center_lon, lonlim, latlim, boundinglat);
    let vp_dx = (vp_xmax - vp_xmin).abs();
    let vp_dy = (vp_ymax - vp_ymin).abs();
    if !vp_dx.is_finite() || !vp_dy.is_finite() || vp_dx <= 1e-12 || vp_dy <= 1e-12 {
        return Vec::new();
    }

    let (mut mask_xmin, mut mask_xmax, mut mask_ymin, mut mask_ymax) =
        (vp_xmin, vp_xmax, vp_ymin, vp_ymax);
    if !is_cyclic_lon || lat_span < 140.0 {
        let mut dxmin = f64::INFINITY;
        let mut dxmax = f64::NEG_INFINITY;
        let mut dymin = f64::INFINITY;
        let mut dymax = f64::NEG_INFINITY;
        let r_step = (nrows / 16).max(1);
        let c_step = (ncols / 16).max(1);
        for r in (0..nrows).step_by(r_step).chain(std::iter::once(nrows - 1)) {
            for c in (0..ncols).step_by(c_step).chain(std::iter::once(ncols - 1)) {
                if let Some([px, py]) =
                    project_lonlat_shifted(lons[c], lats[r], projection, center_lon)
                {
                    dxmin = dxmin.min(px);
                    dxmax = dxmax.max(px);
                    dymin = dymin.min(py);
                    dymax = dymax.max(py);
                }
            }
        }
        if dxmin.is_finite() && dxmax > dxmin && dymin.is_finite() && dymax > dymin {
            let ix0 = vp_xmin.max(dxmin);
            let ix1 = vp_xmax.min(dxmax);
            let iy0 = vp_ymin.max(dymin);
            let iy1 = vp_ymax.min(dymax);
            if ix1 > ix0 + 1e-9 && iy1 > iy0 + 1e-9 {
                mask_xmin = ix0;
                mask_xmax = ix1;
                mask_ymin = iy0;
                mask_ymax = iy1;
            }
        }
    }

    let mdx = (mask_xmax - mask_xmin).abs();
    let mdy = (mask_ymax - mask_ymin).abs();
    if mdx <= 1e-12 || mdy <= 1e-12 {
        return Vec::new();
    }

    let d = if density.is_finite() && density > 0.0 {
        density.clamp(0.1, 10.0)
    } else {
        1.0
    };
    let mask_base = ((30.0 * d).round() as usize).clamp(4, 240);
    let aspect = (mdx / mdy).clamp(0.25, 4.0);
    let (mask_w, mask_h) = if aspect >= 1.0 {
        (
            mask_base,
            ((mask_base as f64 / aspect).round() as usize).clamp(4, 240),
        )
    } else {
        (
            ((mask_base as f64 * aspect).round() as usize).clamp(4, 240),
            mask_base,
        )
    };
    let mut mask = vec![false; mask_w * mask_h];

    let to_mask_cell = |px: f64, py: f64| -> Option<(usize, usize)> {
        if !px.is_finite()
            || !py.is_finite()
            || px < mask_xmin
            || px > mask_xmax
            || py < mask_ymin
            || py > mask_ymax
        {
            return None;
        }
        let mx = (((px - mask_xmin) / mdx) * mask_w as f64)
            .floor()
            .clamp(0.0, (mask_w - 1) as f64) as usize;
        let my = (((py - mask_ymin) / mdy) * mask_h as f64)
            .floor()
            .clamp(0.0, (mask_h - 1) as f64) as usize;
        Some((mx, my))
    };

    let is_north_polar = matches!(
        projection,
        GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. }
    );
    let is_south_polar = matches!(
        projection,
        GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. }
    );
    let in_viewport_domain = |lon_deg: f64, lat_deg: f64| -> bool {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return false;
        }
        if let Some(blat) = boundinglat.filter(|b| b.is_finite()) {
            if is_north_polar && lat_deg < blat {
                return false;
            }
            if is_south_polar && lat_deg > blat {
                return false;
            }
        }
        if let Some((la, lb)) = latlim
            && la.is_finite()
            && lb.is_finite()
        {
            let lo = la.min(lb);
            let hi = la.max(lb);
            if lat_deg < lo || lat_deg > hi {
                return false;
            }
        }
        if let Some((la, lb)) = lonlim
            && la.is_finite()
            && lb.is_finite()
        {
            let lo = la.min(lb);
            let hi = la.max(lb);
            if (hi - lo) < 359.5 {
                let mut l = lon_deg;
                while l < lo - 180.0 {
                    l += 360.0;
                }
                while l > hi + 180.0 {
                    l -= 360.0;
                }
                if l < lo || l > hi {
                    return false;
                }
            }
        }
        true
    };

    let cell_size_map = (mdx / mask_w as f64).min(mdy / mask_h as f64);
    let (full_xmin, full_xmax, full_ymin, full_ymax) = projection_bounds(projection);
    let full_span = (full_xmax - full_xmin)
        .abs()
        .max((full_ymax - full_ymin).abs())
        .max(1e-9);
    // Estimate typical angular step in radians corresponding to ~0.35 of a mask cell.
    let base_ds_rad =
        ((0.35 * cell_size_map / full_span) * std::f64::consts::PI * 2.0).clamp(0.0025, 0.045);
    let max_steps = (mask_w.max(mask_h) * 10).max(500).min(2400);

    let unit_dir_3d = |p: [f64; 3], dir_sign: f64| -> Option<([f64; 3], f64, Option<f64>)> {
        let (vt, spd, lw) = sample_vel3d(p)?;
        if spd <= stagnation || !spd.is_finite() {
            return None;
        }
        let uvec = normalize3(vt)?;
        Some((
            [dir_sign * uvec[0], dir_sign * uvec[1], dir_sign * uvec[2]],
            spd,
            lw,
        ))
    };

    type TraceHalf = (Vec<[f64; 2]>, Vec<f64>, Vec<f64>, Vec<(usize, usize)>);
    let trace_rk4 = |start_p: [f64; 3],
                     start_cell: (usize, usize),
                     dir_sign: f64,
                     mask: &[bool],
                     other_trail: &[(usize, usize)]|
     -> TraceHalf {
        let mut pts_ll = Vec::new();
        let mut spds = Vec::new();
        let mut wds = Vec::new();
        let mut trail = vec![start_cell];

        let mut cur_p = start_p;
        let mut cur_cell = start_cell;
        let mut cur_proj = {
            let (lo, la) = unit_vec_to_lonlat_deg(start_p);
            project_lonlat_shifted(lo, la, projection, center_lon)
        };
        let mut ds = base_ds_rad;
        let jump_x = 0.35 * (full_xmax - full_xmin).abs().max(1e-9);
        let jump_y = 0.35 * (full_ymax - full_ymin).abs().max(1e-9);

        for _ in 0..max_steps {
            // Classic 4th-order Runge-Kutta on the unit sphere S^2.
            let Some((k1, _, _)) = unit_dir_3d(cur_p, dir_sign) else {
                break;
            };
            let Some(p2) = normalize3([
                cur_p[0] + 0.5 * ds * k1[0],
                cur_p[1] + 0.5 * ds * k1[1],
                cur_p[2] + 0.5 * ds * k1[2],
            ]) else {
                break;
            };
            let Some((k2, _, _)) = unit_dir_3d(p2, dir_sign) else {
                break;
            };
            let Some(p3) = normalize3([
                cur_p[0] + 0.5 * ds * k2[0],
                cur_p[1] + 0.5 * ds * k2[1],
                cur_p[2] + 0.5 * ds * k2[2],
            ]) else {
                break;
            };
            let Some((k3, _, _)) = unit_dir_3d(p3, dir_sign) else {
                break;
            };
            let Some(p4) = normalize3([
                cur_p[0] + ds * k3[0],
                cur_p[1] + ds * k3[1],
                cur_p[2] + ds * k3[2],
            ]) else {
                break;
            };
            let Some((k4, _, _)) = unit_dir_3d(p4, dir_sign) else {
                break;
            };

            let Some(next_p) = normalize3([
                cur_p[0] + (ds / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
                cur_p[1] + (ds / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
                cur_p[2] + (ds / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
            ]) else {
                break;
            };

            let Some((_, next_spd, next_lw)) = sample_vel3d(next_p) else {
                break;
            };
            if !next_spd.is_finite() || next_spd <= stagnation {
                break;
            }
            let (next_lon, next_lat) = unit_vec_to_lonlat_deg(next_p);
            if !in_viewport_domain(next_lon, next_lat) {
                // Clip cleanly to polar boundinglat boundary when crossing out of the disc.
                if let Some(blat) = boundinglat.filter(|b| b.is_finite())
                    && (is_north_polar || is_south_polar)
                {
                    let (cur_lon, cur_lat) = unit_vec_to_lonlat_deg(cur_p);
                    let denom = next_lat - cur_lat;
                    if denom.abs() > 1e-12 {
                        let t = ((blat - cur_lat) / denom).clamp(0.0, 1.0);
                        let mut dlon = next_lon - cur_lon;
                        while dlon > 180.0 {
                            dlon -= 360.0;
                        }
                        while dlon < -180.0 {
                            dlon += 360.0;
                        }
                        pts_ll.push([cur_lon + t * dlon, blat]);
                        spds.push(next_spd);
                        if let Some(lw) = next_lw {
                            wds.push(lw);
                        }
                    }
                }
                break;
            }
            let Some(next_proj) =
                project_lonlat_shifted(next_lon, next_lat, projection, center_lon)
            else {
                // Exited visible projection domain (e.g. behind orthographic horizon).
                pts_ll.push([next_lon, next_lat]);
                spds.push(next_spd);
                if let Some(lw) = next_lw {
                    wds.push(lw);
                }
                break;
            };
            let Some(next_cell) = to_mask_cell(next_proj[0], next_proj[1]) else {
                break;
            };

            // Adapt angular step ds to keep projected step near ~0.35 mask cells (ignoring seam jumps).
            if let Some(prev_proj) = cur_proj {
                let dpx = next_proj[0] - prev_proj[0];
                let dpy = next_proj[1] - prev_proj[1];
                if dpx.abs() <= jump_x && dpy.abs() <= jump_y {
                    let map_step = dpx.hypot(dpy);
                    if map_step > 1e-12 {
                        let target_step = 0.35 * cell_size_map;
                        let ratio = (target_step / map_step).clamp(0.5, 2.0);
                        ds = (ds * ratio).clamp(0.0015, 0.055);
                    }
                }
            }

            if next_cell != cur_cell {
                if mask[next_cell.1 * mask_w + next_cell.0] {
                    break;
                }
                let self_prefix = trail.len().saturating_sub(4);
                if trail[..self_prefix].contains(&next_cell) {
                    break;
                }
                if other_trail.len() > 4 && other_trail[4..].contains(&next_cell) {
                    break;
                }
                trail.push(next_cell);
                cur_cell = next_cell;
            }

            pts_ll.push([next_lon, next_lat]);
            spds.push(next_spd);
            if let Some(lw) = next_lw {
                wds.push(lw);
            }
            cur_p = next_p;
            cur_proj = Some(next_proj);
        }

        (pts_ll, spds, wds, trail)
    };

    let seed_order = spiral_mask_order(mask_w, mask_h);
    let mut out = Vec::new();

    for (mx, my) in seed_order {
        if mask[my * mask_w + mx] {
            continue;
        }
        let cx = mask_xmin + ((mx as f64) + 0.5) / (mask_w as f64) * mdx;
        let cy = mask_ymin + ((my as f64) + 0.5) / (mask_h as f64) * mdy;
        let Some((seed_lon, seed_lat)) =
            inverse_project_lonlat_shifted(cx, cy, projection, center_lon)
        else {
            mask[my * mask_w + mx] = true;
            continue;
        };
        if !in_viewport_domain(seed_lon, seed_lat) {
            mask[my * mask_w + mx] = true;
            continue;
        }
        let seed_p = lonlat_to_sphere3d(seed_lon, seed_lat, 1.0);
        let Some((_, seed_spd, seed_lw)) = sample_vel3d(seed_p) else {
            continue;
        };
        if !seed_spd.is_finite() || seed_spd <= stagnation {
            continue;
        }

        let (fwd_pts, fwd_spds, fwd_wds, fwd_trail) = trace_rk4(seed_p, (mx, my), 1.0, &mask, &[]);
        let (mut bwd_pts, mut bwd_spds, mut bwd_wds, bwd_trail) =
            trace_rk4(seed_p, (mx, my), -1.0, &mask, &fwd_trail);

        bwd_pts.reverse();
        bwd_spds.reverse();
        bwd_wds.reverse();

        let total_len = bwd_pts.len() + 1 + fwd_pts.len();
        if total_len < 2 {
            mask[my * mask_w + mx] = true;
            continue;
        }

        let mut merged_ll = Vec::with_capacity(total_len);
        let mut merged_sp = Vec::with_capacity(total_len);
        let mut merged_wd = Vec::with_capacity(if lw_field.is_some() { total_len } else { 0 });

        merged_ll.extend(bwd_pts);
        merged_sp.extend(bwd_spds);
        merged_ll.push([seed_lon, seed_lat]);
        merged_sp.push(seed_spd);
        merged_ll.extend(fwd_pts);
        merged_sp.extend(fwd_spds);

        if lw_field.is_some() {
            merged_wd.extend(bwd_wds);
            merged_wd.push(seed_lw.unwrap_or(1.0));
            merged_wd.extend(fwd_wds);
        }

        for &(tx, ty) in fwd_trail.iter().chain(bwd_trail.iter()) {
            mask[ty * mask_w + tx] = true;
        }

        let sl =
            project_geo_stream_segments(&merged_ll, &merged_sp, &merged_wd, projection, center_lon);
        if !sl.segments.is_empty() {
            out.push(sl);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wmo_barb_decomposition_standard_and_custom_increments() {
        let wmo = BarbIncrements::default();
        assert_eq!(
            decompose_wind_barb(0.0, wmo),
            BarbDecomposition {
                calm: true,
                flags: 0,
                full_barbs: 0,
                half_barbs: 0
            }
        );
        assert_eq!(
            decompose_wind_barb(2.4, wmo),
            BarbDecomposition {
                calm: true,
                flags: 0,
                full_barbs: 0,
                half_barbs: 0
            }
        );
        assert_eq!(
            decompose_wind_barb(5.0, wmo),
            BarbDecomposition {
                calm: false,
                flags: 0,
                full_barbs: 0,
                half_barbs: 1
            }
        );
        assert_eq!(
            decompose_wind_barb(10.0, wmo),
            BarbDecomposition {
                calm: false,
                flags: 0,
                full_barbs: 1,
                half_barbs: 0
            }
        );
        assert_eq!(
            decompose_wind_barb(25.0, wmo),
            BarbDecomposition {
                calm: false,
                flags: 0,
                full_barbs: 2,
                half_barbs: 1
            }
        );
        assert_eq!(
            decompose_wind_barb(50.0, wmo),
            BarbDecomposition {
                calm: false,
                flags: 1,
                full_barbs: 0,
                half_barbs: 0
            }
        );
        assert_eq!(
            decompose_wind_barb(65.0, wmo),
            BarbDecomposition {
                calm: false,
                flags: 1,
                full_barbs: 1,
                half_barbs: 1
            }
        );
        assert_eq!(
            decompose_wind_barb(115.0, wmo),
            BarbDecomposition {
                calm: false,
                flags: 2,
                full_barbs: 1,
                half_barbs: 1
            }
        );

        // Metric m/s increments: half=2.5, full=5.0, flag=25.0
        let metric = BarbIncrements::new(2.5, 5.0, 25.0);
        assert_eq!(
            decompose_wind_barb(32.5, metric),
            BarbDecomposition {
                calm: false,
                flags: 1,
                full_barbs: 1,
                half_barbs: 1
            }
        );
    }

    #[test]
    fn southern_hemisphere_auto_flip_mirrors_feathers_across_shaft() {
        assert!(!resolve_barb_flip(None, 0, true, 30.0));
        assert!(resolve_barb_flip(None, 0, true, -30.0));
        assert!(!resolve_barb_flip(None, 0, false, -30.0));
        assert!(resolve_barb_flip(
            Some(&BarbFlip::Uniform(true)),
            0,
            true,
            30.0
        ));
        assert!(!resolve_barb_flip(
            Some(&BarbFlip::PerPoint(vec![false, true])),
            0,
            true,
            -45.0
        ));
        assert!(resolve_barb_flip(
            Some(&BarbFlip::PerPoint(vec![false, true])),
            1,
            true,
            45.0
        ));

        // Westerly wind blowing right (+1, 0): shaft points left (-1, 0).
        // NH (flip=false): feathers point UP (-y in screen coords).
        // SH (flip=true): feathers point DOWN (+y in screen coords).
        let nh = build_barb_geometry(
            100.0,
            100.0,
            10.0,
            0.0,
            10.0,
            15.0,
            false,
            BarbIncrements::default(),
        );
        let sh = build_barb_geometry(
            100.0,
            100.0,
            10.0,
            0.0,
            10.0,
            15.0,
            true,
            BarbIncrements::default(),
        );
        assert_eq!(nh.barbs.len(), 1);
        assert_eq!(sh.barbs.len(), 1);
        assert!(nh.barbs[0].1[1] < 100.0, "NH barb should point up (-y)");
        assert!(sh.barbs[0].1[1] > 100.0, "SH barb should point down (+y)");
    }

    #[test]
    fn spherical_rk4_streamlines_cross_north_pole_smoothly() {
        // Cross-polar jet blowing straight from lon=0 across the North Pole to lon=180
        // (constant 3D velocity V = [-10, 0, 0] projected onto local ENU at every grid point).
        let ncols = 37usize;
        let nrows = 19usize;
        let lons: Vec<f64> = (0..ncols).map(|c| -180.0 + 10.0 * c as f64).collect();
        let lats: Vec<f64> = (0..nrows).map(|r| 0.0 + 5.0 * r as f64).collect();
        let mut u = Vec::with_capacity(nrows * ncols);
        let mut v = Vec::with_capacity(nrows * ncols);
        for &lat in &lats {
            let lat_r = lat.to_radians();
            for &lon in &lons {
                let lon_r = lon.to_radians();
                // Dot V=[-10, 0, 0] with e_east=[-sin(lon), cos(lon), 0] and e_north=[-sin(lat)cos(lon), -sin(lat)sin(lon), cos(lat)]
                u.push(10.0 * lon_r.sin());
                v.push(10.0 * lat_r.sin() * lon_r.cos());
            }
        }

        let streams = compute_geo_streamlines(
            &lons,
            &lats,
            &u,
            &v,
            None,
            nrows,
            ncols,
            0.8,
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            0.0,
            None,
            None,
            Some(30.0),
        );
        assert!(!streams.is_empty(), "expected polar streamlines");
        // At least one streamline should pass very close to the North Pole (lat > 85) continuously.
        let crosses_pole = streams.iter().any(|sl| {
            sl.lonlat_segments
                .iter()
                .any(|seg| seg.len() >= 10 && seg.iter().any(|p| p[1] > 85.0))
        });
        assert!(
            crosses_pole,
            "expected continuous cross-polar streamline near lat > 85"
        );
    }

    #[test]
    fn spherical_rk4_streamlines_wrap_seamlessly_across_antimeridian() {
        // Pure global zonal westerly wind (u=10, v=0) on 0..350 cyclic grid.
        let ncols = 36usize;
        let nrows = 19usize;
        let lons: Vec<f64> = (0..ncols).map(|c| 10.0 * c as f64).collect();
        let lats: Vec<f64> = (0..nrows).map(|r| -90.0 + 10.0 * r as f64).collect();
        let u = vec![10.0; nrows * ncols];
        let v = vec![0.0; nrows * ncols];

        let streams = compute_geo_streamlines(
            &lons,
            &lats,
            &u,
            &v,
            None,
            nrows,
            ncols,
            0.6,
            GeoProjection::Robinson,
            0.0,
            None,
            None,
            None,
        );
        assert!(!streams.is_empty());
        // No segment may contain a wraparound chord across the Robinson map width.
        let (xmin, xmax, _, _) = projection_bounds(GeoProjection::Robinson);
        let max_seg_jump = 0.35 * (xmax - xmin);
        for sl in &streams {
            for seg in &sl.segments {
                for w in seg.windows(2) {
                    assert!(
                        (w[1][0] - w[0][0]).abs() <= max_seg_jump,
                        "detected antimeridian wrap jump in Robinson streamline: {:?} -> {:?}",
                        w[0],
                        w[1]
                    );
                }
            }
        }
    }
}
