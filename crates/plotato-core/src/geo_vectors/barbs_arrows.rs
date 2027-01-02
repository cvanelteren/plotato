use crate::norm::ColorNorm;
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
    if let Some(flw) = field_lw.filter(|v| v.is_finite()) {
        if flw <= 0.0 {
            return 0.0;
        }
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
pub(super) fn find_cell_1d(coords: &[f64], asc: bool, val: f64) -> Option<(usize, f64)> {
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
pub(super) fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !n.is_finite() || n <= 1e-15 {
        None
    } else {
        Some([v[0] / n, v[1] / n, v[2] / n])
    }
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn unit_vec_to_lonlat_deg(p: [f64; 3]) -> (f64, f64) {
    let lat = p[2].clamp(-1.0, 1.0).asin().to_degrees().clamp(-90.0, 90.0);
    let lon = p[1].atan2(p[0]).to_degrees();
    (lon, lat)
}

#[inline]
pub(super) fn uv_to_sphere_vel3d(lon_deg: f64, lat_deg: f64, u: f64, v: f64) -> [f64; 3] {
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
