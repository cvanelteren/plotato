//! Pure-Rust terrain hillshading engine: Horn (1981) 3x3 gradient operator,
//! single-source Lambertian shading, multi-directional Swiss-style shaded relief,
//! and cartographic RGBA blend modes (`hsv`, `overlay`, `soft`, `multiply`).

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Blend mode used to composite hillshade illumination onto colored terrain / hypsometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlendMode {
    /// Hue-Saturation-Value relief modulation (brightens sunlit slopes, enriches shadows).
    #[default]
    Hsv,
    /// Pegtop / Photoshop overlay blend (`i = 0.5` is identity).
    Overlay,
    /// Pegtop soft-light blend preserving subtle pastel hypsometric tints (`i = 0.5` is identity).
    Soft,
    /// Multiplicative shading (`rgb * i`, modulated by `fraction`).
    Multiply,
}

impl BlendMode {
    /// Parse a blend mode name case-insensitively (`"hsv"`, `"overlay"`, `"soft"`, `"soft_light"`, `"multiply"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "hsv" => Some(Self::Hsv),
            "overlay" => Some(Self::Overlay),
            "soft" | "soft_light" | "soft-light" | "softlight" => Some(Self::Soft),
            "multiply" | "mul" => Some(Self::Multiply),
            _ => None,
        }
    }

    /// Return the canonical lowercase name of this blend mode.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Hsv => "hsv",
            Self::Overlay => "overlay",
            Self::Soft => "soft",
            Self::Multiply => "multiply",
        }
    }
}

/// A single directional light source for multi-directional shaded relief.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLight {
    /// Compass azimuth in degrees clockwise from North (`0` = N, `90` = E, `315` = NW).
    pub azdeg: f64,
    /// Solar elevation angle in degrees above the horizon (`0` = horizon, `90` = zenith).
    pub altdeg: f64,
    /// Relative positive weight in multi-directional blending.
    pub weight: f64,
}

impl DirectionalLight {
    /// Construct a directional light source from `(azdeg, altdeg, weight)`.
    pub const fn new(azdeg: f64, altdeg: f64, weight: f64) -> Self {
        Self {
            azdeg,
            altdeg,
            weight,
        }
    }

    /// Unit illumination direction vector `(east, north, up)` pointing from the surface toward the light.
    #[inline]
    pub fn unit_vector(&self) -> [f64; 3] {
        let az = self.azdeg.to_radians();
        let alt = self.altdeg.to_radians();
        let cos_alt = alt.cos();
        [cos_alt * az.sin(), cos_alt * az.cos(), alt.sin()]
    }
}

/// Pure-Rust cartographic light source supporting single-source Horn (1981) hillshading,
/// Swiss-style multi-directional oblique shading, and custom weighted azimuth blends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightSource {
    /// Primary light azimuth in degrees clockwise from North (default `315.0`, NW).
    pub azdeg: f64,
    /// Primary light altitude in degrees above horizon (default `45.0`).
    pub altdeg: f64,
    /// Enable Swiss-style multi-directional oblique shading when `lights` is `None`.
    #[serde(default)]
    pub multidirectional: bool,
    /// Optional explicit list of weighted directional lights overriding the default single/Swiss set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lights: Option<Vec<DirectionalLight>>,
    /// Minimum HSV value in full shadow for [`BlendMode::Hsv`] (default `0.0`).
    #[serde(default = "default_zero")]
    pub hsv_min_val: f64,
    /// Maximum HSV value in full sunlight for [`BlendMode::Hsv`] (default `1.0`).
    #[serde(default = "default_one")]
    pub hsv_max_val: f64,
    /// Minimum HSV saturation in full shadow for [`BlendMode::Hsv`] (default `1.0`).
    #[serde(default = "default_one")]
    pub hsv_min_sat: f64,
    /// Maximum HSV saturation in full sunlight for [`BlendMode::Hsv`] (default `0.0`).
    #[serde(default = "default_zero")]
    pub hsv_max_sat: f64,
}

fn default_zero() -> f64 {
    0.0
}

fn default_one() -> f64 {
    1.0
}

impl Default for LightSource {
    fn default() -> Self {
        Self::new(315.0, 45.0)
    }
}

impl LightSource {
    /// Create a single-source Horn (1981) light source at `(azdeg, altdeg)`.
    pub fn new(azdeg: f64, altdeg: f64) -> Self {
        Self {
            azdeg,
            altdeg,
            multidirectional: false,
            lights: None,
            hsv_min_val: 0.0,
            hsv_max_val: 1.0,
            hsv_min_sat: 1.0,
            hsv_max_sat: 0.0,
        }
    }

    /// Create a Swiss-style multi-directional light source anchored around `(azdeg, altdeg)`.
    ///
    /// Uses four oblique azimuths (`azdeg - 90°`, `azdeg - 45°`, `azdeg`, `azdeg + 45°`)
    /// with aspect-adaptive Mark (1992) oblique weighting so ridges at every orientation
    /// show crisp relief while preserving primary NW cartographic readability.
    pub fn swiss(azdeg: f64, altdeg: f64) -> Self {
        Self {
            azdeg,
            altdeg,
            multidirectional: true,
            lights: None,
            hsv_min_val: 0.0,
            hsv_max_val: 1.0,
            hsv_min_sat: 1.0,
            hsv_max_sat: 0.0,
        }
    }

    /// Create a custom multi-directional light source from explicit weighted lights.
    pub fn with_lights(lights: Vec<DirectionalLight>) -> Self {
        let (azdeg, altdeg) = lights
            .first()
            .map(|l| (l.azdeg, l.altdeg))
            .unwrap_or((315.0, 45.0));
        Self {
            azdeg,
            altdeg,
            multidirectional: true,
            lights: Some(lights),
            hsv_min_val: 0.0,
            hsv_max_val: 1.0,
            hsv_min_sat: 1.0,
            hsv_max_sat: 0.0,
        }
    }

    /// Compute terrain hillshade illumination intensities in `[0.0, 1.0]` for a 2D elevation grid.
    #[allow(clippy::too_many_arguments)]
    pub fn hillshade(
        &self,
        elevation: &[f64],
        nrows: usize,
        ncols: usize,
        vert_exag: f64,
        dx: f64,
        dy: f64,
        origin_lower: bool,
    ) -> Result<Vec<f64>, String> {
        compute_hillshade(
            elevation,
            nrows,
            ncols,
            self,
            vert_exag,
            dx,
            dy,
            origin_lower,
        )
    }

    /// Shade a straight RGBA8 color image (`nrows * ncols * 4`) using terrain elevation relief.
    #[allow(clippy::too_many_arguments)]
    pub fn shade_rgb(
        &self,
        base_rgba: &[u8],
        elevation: &[f64],
        nrows: usize,
        ncols: usize,
        blend_mode: BlendMode,
        vert_exag: f64,
        dx: f64,
        dy: f64,
        fraction: f64,
        origin_lower: bool,
    ) -> Result<Vec<u8>, String> {
        let intensity = compute_hillshade(
            elevation,
            nrows,
            ncols,
            self,
            vert_exag,
            dx,
            dy,
            origin_lower,
        )?;
        blend_rgba(
            base_rgba, &intensity, nrows, ncols, blend_mode, fraction, self,
        )
    }
}

/// Horn (1981) 3x3 terrain partial derivatives, slope, and aspect fields.
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainGradient {
    /// Eastward elevation derivative `dz/dx` (increasing column index).
    pub dz_dx: Vec<f64>,
    /// Northward elevation derivative `dz/dy` (decreasing row index when `origin_lower == false`).
    pub dz_dy: Vec<f64>,
    /// Terrain slope angle in radians (`[0, pi/2]`).
    pub slope_rad: Vec<f64>,
    /// Compass aspect angle in radians clockwise from North (`[0, 2*pi)`), direction of steepest descent.
    pub aspect_rad: Vec<f64>,
}

#[inline]
fn sample_extrapolated(
    z: &[f64],
    nrows: usize,
    ncols: usize,
    r: isize,
    c: isize,
    center: f64,
) -> f64 {
    let in_r = r >= 0 && (r as usize) < nrows;
    let in_c = c >= 0 && (c as usize) < ncols;
    if in_r && in_c {
        let v = z[(r as usize) * ncols + (c as usize)];
        return if v.is_finite() { v } else { center };
    }

    // Linear extrapolation across grid boundaries so tilted planes preserve exact Horn gradients
    // on boundary cells as well as interior cells.
    let rc = r.clamp(0, (nrows - 1) as isize) as usize;
    let cc = c.clamp(0, (ncols - 1) as isize) as usize;
    let edge = z[rc * ncols + cc];
    if !edge.is_finite() {
        return center;
    }

    let dr = if r < 0 {
        -1_isize
    } else if (r as usize) >= nrows {
        1_isize
    } else {
        0_isize
    };
    let dc = if c < 0 {
        -1_isize
    } else if (c as usize) >= ncols {
        1_isize
    } else {
        0_isize
    };

    let mut val = edge;
    if dr != 0 && nrows >= 2 {
        let r_in = (rc as isize - dr).clamp(0, (nrows - 1) as isize) as usize;
        let inner = z[r_in * ncols + cc];
        if inner.is_finite() {
            val += edge - inner;
        }
    }
    if dc != 0 && ncols >= 2 {
        let c_in = (cc as isize - dc).clamp(0, (ncols - 1) as isize) as usize;
        let inner = z[rc * ncols + c_in];
        if inner.is_finite() {
            val += edge - inner;
        }
    }
    if val.is_finite() { val } else { center }
}

/// Compute exact Horn (1981) 3x3 terrain gradients (`dz/dx`, `dz/dy`), slope, and aspect.
///
/// For `origin_lower == false` (standard north-up GeoTIFF / DEM layout), row `0` is North
/// and row `nrows - 1` is South. For `origin_lower == true`, row `0` is South and row
/// `nrows - 1` is North. Non-finite elevation pixels yield `NaN` in all output fields.
pub fn horn_gradient(
    elevation: &[f64],
    nrows: usize,
    ncols: usize,
    dx: f64,
    dy: f64,
    origin_lower: bool,
) -> Result<TerrainGradient, String> {
    if nrows == 0 || ncols == 0 {
        return Err(format!(
            "hillshade requires non-zero grid shape, got {nrows}x{ncols}"
        ));
    }
    let total = nrows
        .checked_mul(ncols)
        .ok_or_else(|| format!("hillshade grid shape {nrows}x{ncols} overflows"))?;
    if elevation.len() != total {
        return Err(format!(
            "elevation length ({}) != nrows * ncols ({total})",
            elevation.len()
        ));
    }
    if !dx.is_finite() || dx <= 0.0 {
        return Err(format!("dx must be positive and finite, got {dx}"));
    }
    if !dy.is_finite() || dy <= 0.0 {
        return Err(format!("dy must be positive and finite, got {dy}"));
    }

    let mut dz_dx = vec![f64::NAN; total];
    let mut dz_dy = vec![f64::NAN; total];
    let mut slope_rad = vec![f64::NAN; total];
    let mut aspect_rad = vec![f64::NAN; total];

    let inv_8dx = 1.0 / (8.0 * dx);
    let inv_8dy = 1.0 / (8.0 * dy);
    let y_sign = if origin_lower { -1.0 } else { 1.0 };

    for r in 0..nrows {
        let ri = r as isize;
        for c in 0..ncols {
            let idx = r * ncols + c;
            let e = elevation[idx];
            if !e.is_finite() {
                continue;
            }
            let ci = c as isize;

            let a = sample_extrapolated(elevation, nrows, ncols, ri - 1, ci - 1, e);
            let b = sample_extrapolated(elevation, nrows, ncols, ri - 1, ci, e);
            let cc = sample_extrapolated(elevation, nrows, ncols, ri - 1, ci + 1, e);
            let d = sample_extrapolated(elevation, nrows, ncols, ri, ci - 1, e);
            let f = sample_extrapolated(elevation, nrows, ncols, ri, ci + 1, e);
            let g = sample_extrapolated(elevation, nrows, ncols, ri + 1, ci - 1, e);
            let h = sample_extrapolated(elevation, nrows, ncols, ri + 1, ci, e);
            let i = sample_extrapolated(elevation, nrows, ncols, ri + 1, ci + 1, e);

            let gx = if ncols == 1 {
                0.0
            } else {
                ((cc + 2.0 * f + i) - (a + 2.0 * d + g)) * inv_8dx
            };
            let gy = if nrows == 1 {
                0.0
            } else {
                y_sign * ((a + 2.0 * b + cc) - (g + 2.0 * h + i)) * inv_8dy
            };

            dz_dx[idx] = gx;
            dz_dy[idx] = gy;
            let mag = gx.hypot(gy);
            slope_rad[idx] = mag.atan();
            aspect_rad[idx] = if mag <= 1e-15 {
                0.0
            } else {
                (-gx).atan2(-gy).rem_euclid(TAU)
            };
        }
    }

    Ok(TerrainGradient {
        dz_dx,
        dz_dy,
        slope_rad,
        aspect_rad,
    })
}

fn validate_light(light: &LightSource) -> Result<(), String> {
    if !light.azdeg.is_finite() || !light.altdeg.is_finite() {
        return Err(format!(
            "light azdeg ({}) and altdeg ({}) must be finite",
            light.azdeg, light.altdeg
        ));
    }
    if !(0.0..=90.0).contains(&light.altdeg) {
        return Err(format!(
            "light altdeg must be in [0, 90], got {}",
            light.altdeg
        ));
    }
    if let Some(ref ls) = light.lights {
        if ls.is_empty() {
            return Err("custom lights list must not be empty".to_string());
        }
        let mut w_sum = 0.0;
        for (i, l) in ls.iter().enumerate() {
            if !l.azdeg.is_finite() || !l.altdeg.is_finite() || !l.weight.is_finite() {
                return Err(format!("custom light[{i}] parameters must be finite"));
            }
            if !(0.0..=90.0).contains(&l.altdeg) {
                return Err(format!(
                    "custom light[{i}] altdeg must be in [0, 90], got {}",
                    l.altdeg
                ));
            }
            if l.weight < 0.0 {
                return Err(format!(
                    "custom light[{i}] weight must be >= 0, got {}",
                    l.weight
                ));
            }
            w_sum += l.weight;
        }
        if w_sum <= 0.0 {
            return Err("custom lights weights must sum to a positive value".to_string());
        }
    }
    Ok(())
}

/// Compute single-source Horn (1981) or multi-directional Swiss-style terrain hillshading
/// returning normalized illumination intensities in `[0.0, 1.0]` (`NaN` for non-finite cells).
#[allow(clippy::too_many_arguments)]
pub fn compute_hillshade(
    elevation: &[f64],
    nrows: usize,
    ncols: usize,
    light: &LightSource,
    vert_exag: f64,
    dx: f64,
    dy: f64,
    origin_lower: bool,
) -> Result<Vec<f64>, String> {
    if !vert_exag.is_finite() || vert_exag < 0.0 {
        return Err(format!(
            "vert_exag must be finite and >= 0, got {vert_exag}"
        ));
    }
    validate_light(light)?;
    let grad = horn_gradient(elevation, nrows, ncols, dx, dy, origin_lower)?;
    let total = nrows * ncols;
    let mut out = vec![f64::NAN; total];

    if let Some(ref custom_lights) = light.lights {
        let prepared: Vec<([f64; 3], f64)> = custom_lights
            .iter()
            .filter(|l| l.weight > 0.0)
            .map(|l| (l.unit_vector(), l.weight))
            .collect();
        let inv_wsum = 1.0 / prepared.iter().map(|&(_, w)| w).sum::<f64>();

        for idx in 0..total {
            let gx = grad.dz_dx[idx];
            if !gx.is_finite() {
                continue;
            }
            let gy = grad.dz_dy[idx];
            let p = vert_exag * gx;
            let q = vert_exag * gy;
            let inv_norm = 1.0 / (1.0 + p * p + q * q).sqrt();
            let mut acc = 0.0;
            for &([lx, ly, lz], w) in &prepared {
                let cos_i = ((-p * lx - q * ly + lz) * inv_norm).clamp(0.0, 1.0);
                acc += w * cos_i;
            }
            out[idx] = (acc * inv_wsum).clamp(0.0, 1.0);
        }
    } else if light.multidirectional {
        // Swiss-style 4-azimuth oblique shaded relief with Mark (1992) aspect modulation
        // anchored around primary `azdeg` (default 315 deg NW).
        const OFFSETS: [f64; 4] = [-90.0, -45.0, 0.0, 45.0];
        const BASE_WEIGHTS: [f64; 4] = [0.15, 0.25, 0.40, 0.20];
        let mut az_rads = [0.0; 4];
        let mut vecs = [[0.0; 3]; 4];
        for k in 0..4 {
            let az_deg = light.azdeg + OFFSETS[k];
            az_rads[k] = az_deg.to_radians();
            vecs[k] = DirectionalLight::new(az_deg, light.altdeg, BASE_WEIGHTS[k]).unit_vector();
        }
        let flat_intensity = light.altdeg.to_radians().sin().clamp(0.0, 1.0);

        for idx in 0..total {
            let gx = grad.dz_dx[idx];
            if !gx.is_finite() {
                continue;
            }
            let gy = grad.dz_dy[idx];
            let p = vert_exag * gx;
            let q = vert_exag * gy;
            let slope_sq = p * p + q * q;
            if slope_sq <= 1e-30 {
                out[idx] = flat_intensity;
                continue;
            }
            let inv_norm = 1.0 / (1.0 + slope_sq).sqrt();
            let aspect = grad.aspect_rad[idx];
            let mut num = 0.0;
            let mut den = 0.0;
            for k in 0..4 {
                let [lx, ly, lz] = vecs[k];
                let cos_i = ((-p * lx - q * ly + lz) * inv_norm).clamp(0.0, 1.0);
                let s = (aspect - az_rads[k]).sin();
                let w = BASE_WEIGHTS[k] * (0.5 + s * s);
                num += w * cos_i;
                den += w;
            }
            out[idx] = if den > 0.0 {
                (num / den).clamp(0.0, 1.0)
            } else {
                flat_intensity
            };
        }
    } else {
        let [lx, ly, lz] = DirectionalLight::new(light.azdeg, light.altdeg, 1.0).unit_vector();
        for idx in 0..total {
            let gx = grad.dz_dx[idx];
            if !gx.is_finite() {
                continue;
            }
            let gy = grad.dz_dy[idx];
            let p = vert_exag * gx;
            let q = vert_exag * gy;
            let inv_norm = 1.0 / (1.0 + p * p + q * q).sqrt();
            out[idx] = ((-p * lx - q * ly + lz) * inv_norm).clamp(0.0, 1.0);
        }
    }

    Ok(out)
}

#[inline]
fn rgb_to_hsv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let v = max_c;
    let s = if max_c > 1e-12 { delta / max_c } else { 0.0 };
    let h = if delta <= 1e-12 {
        0.0
    } else if (max_c - r).abs() <= 1e-12 {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if (max_c - g).abs() <= 1e-12 {
        (((b - r) / delta) + 2.0) / 6.0
    } else {
        (((r - g) / delta) + 4.0) / 6.0
    };
    (h.rem_euclid(1.0), s, v)
}

#[inline]
fn hsv_to_rgb(h: f64, s: f64, v: f64) -> (f64, f64, f64) {
    if s <= 1e-12 {
        return (v, v, v);
    }
    let h6 = h.rem_euclid(1.0) * 6.0;
    let sector = h6.floor() as i32;
    let f = h6 - sector as f64;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

#[inline]
fn blend_channel_overlay(c: f64, i: f64) -> f64 {
    if c < 0.5 {
        2.0 * c * i
    } else {
        1.0 - 2.0 * (1.0 - c) * (1.0 - i)
    }
}

#[inline]
fn blend_channel_soft(c: f64, i: f64) -> f64 {
    (1.0 - 2.0 * i) * c * c + 2.0 * i * c
}

/// Composite a straight RGBA8 base image (`nrows * ncols * 4`) with a normalized hillshade
/// intensity field (`nrows * ncols` in `[0.0, 1.0]`) using `blend_mode` and `fraction`.
///
/// Pixels with zero alpha or non-finite intensity are output as fully transparent `[0, 0, 0, 0]`.
#[allow(clippy::too_many_arguments)]
pub fn blend_rgba(
    base_rgba: &[u8],
    intensity: &[f64],
    nrows: usize,
    ncols: usize,
    blend_mode: BlendMode,
    fraction: f64,
    light: &LightSource,
) -> Result<Vec<u8>, String> {
    let total = nrows
        .checked_mul(ncols)
        .ok_or_else(|| format!("blend_rgba shape {nrows}x{ncols} overflows"))?;
    let expected_bytes = total
        .checked_mul(4)
        .ok_or_else(|| format!("blend_rgba byte length {nrows}x{ncols}x4 overflows"))?;
    if base_rgba.len() != expected_bytes {
        return Err(format!(
            "base_rgba length ({}) != nrows * ncols * 4 ({expected_bytes})",
            base_rgba.len()
        ));
    }
    if intensity.len() != total {
        return Err(format!(
            "intensity length ({}) != nrows * ncols ({total})",
            intensity.len()
        ));
    }
    if !fraction.is_finite() || fraction < 0.0 {
        return Err(format!("fraction must be finite and >= 0, got {fraction}"));
    }

    let min_val = light.hsv_min_val.clamp(0.0, 1.0);
    let max_val = light.hsv_max_val.clamp(0.0, 1.0);
    let min_sat = light.hsv_min_sat.clamp(0.0, 1.0);
    let max_sat = light.hsv_max_sat.clamp(0.0, 1.0);

    let mut out = vec![0u8; expected_bytes];
    for (idx, &raw_i) in intensity.iter().enumerate().take(total) {
        let base = idx * 4;
        let a = base_rgba[base + 3];
        if a == 0 || !raw_i.is_finite() {
            continue;
        }
        let i_clamped = raw_i.clamp(0.0, 1.0);
        let r = base_rgba[base] as f64 / 255.0;
        let g = base_rgba[base + 1] as f64 / 255.0;
        let b = base_rgba[base + 2] as f64 / 255.0;

        let (nr, ng, nb) = match blend_mode {
            BlendMode::Hsv => {
                let (h, s, v) = rgb_to_hsv(r, g, b);
                let d = ((2.0 * i_clamped - 1.0) * fraction).clamp(-1.0, 1.0);
                let (ns, nv) = if d >= 0.0 {
                    (s + d * (max_sat - s), v + d * (max_val - v))
                } else {
                    let t = -d;
                    (s + t * (min_sat - s), v + t * (min_val - v))
                };
                hsv_to_rgb(h, ns.clamp(0.0, 1.0), nv.clamp(0.0, 1.0))
            }
            BlendMode::Overlay => {
                let i_eff = (0.5 + fraction * (i_clamped - 0.5)).clamp(0.0, 1.0);
                (
                    blend_channel_overlay(r, i_eff),
                    blend_channel_overlay(g, i_eff),
                    blend_channel_overlay(b, i_eff),
                )
            }
            BlendMode::Soft => {
                let i_eff = (0.5 + fraction * (i_clamped - 0.5)).clamp(0.0, 1.0);
                (
                    blend_channel_soft(r, i_eff),
                    blend_channel_soft(g, i_eff),
                    blend_channel_soft(b, i_eff),
                )
            }
            BlendMode::Multiply => {
                let i_eff = (1.0 - fraction * (1.0 - i_clamped)).clamp(0.0, 1.0);
                (r * i_eff, g * i_eff, b * i_eff)
            }
        };

        out[base] = (nr.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[base + 1] = (ng.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[base + 2] = (nb.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[base + 3] = a;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn horn_gradient_is_exact_on_tilted_plane_including_borders() {
        // Tilted plane z(x, y) = 0.6 * x - 0.8 * y on a 12x15 grid with non-unit dx, dy.
        let nrows = 12usize;
        let ncols = 15usize;
        let dx = 2.5;
        let dy = 4.0;
        let sx = 0.6;
        let sy = -0.8;

        // North-up (origin_lower = false): row 0 is highest y
        let mut z_upper = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            let y = ((nrows - 1 - r) as f64) * dy;
            for c in 0..ncols {
                let x = (c as f64) * dx;
                z_upper[r * ncols + c] = sx * x + sy * y + 123.0;
            }
        }
        let g = horn_gradient(&z_upper, nrows, ncols, dx, dy, false).unwrap();
        let expected_slope = sx.hypot(sy).atan(); // atan(1.0) = pi/4
        let expected_aspect = (-sx).atan2(-sy).rem_euclid(TAU);

        for idx in 0..(nrows * ncols) {
            assert!(
                (g.dz_dx[idx] - sx).abs() < 1e-11,
                "idx={idx}: dz_dx={} != {sx}",
                g.dz_dx[idx]
            );
            assert!(
                (g.dz_dy[idx] - sy).abs() < 1e-11,
                "idx={idx}: dz_dy={} != {sy}",
                g.dz_dy[idx]
            );
            assert!((g.slope_rad[idx] - expected_slope).abs() < 1e-11);
            assert!((g.aspect_rad[idx] - expected_aspect).abs() < 1e-11);
        }

        // South-up (origin_lower = true): row 0 is lowest y
        let mut z_lower = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            let y = (r as f64) * dy;
            for c in 0..ncols {
                let x = (c as f64) * dx;
                z_lower[r * ncols + c] = sx * x + sy * y - 50.0;
            }
        }
        let gl = horn_gradient(&z_lower, nrows, ncols, dx, dy, true).unwrap();
        for idx in 0..(nrows * ncols) {
            assert!((gl.dz_dx[idx] - sx).abs() < 1e-11);
            assert!((gl.dz_dy[idx] - sy).abs() < 1e-11);
        }
    }

    #[test]
    fn single_source_horn_hillshade_matches_analytical_lambert_on_tilted_plane() {
        // Plane rising East at 45 deg (dz/dx = 1, dz/dy = 0): surface faces West (aspect = 270 deg).
        let nrows = 9usize;
        let ncols = 9usize;
        let mut z = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            for c in 0..ncols {
                z[r * ncols + c] = c as f64;
            }
        }

        // Light directly perpendicular to face (West, az=270, alt=45) -> intensity == 1.0
        let west_sun = LightSource::new(270.0, 45.0);
        let hs_west = west_sun
            .hillshade(&z, nrows, ncols, 1.0, 1.0, 1.0, false)
            .unwrap();
        for &v in &hs_west {
            assert!((v - 1.0).abs() < 1e-12, "expected 1.0, got {v}");
        }

        // Light from East (az=90, alt=45) -> n . l = (-1/sqrt2)*(1/sqrt2) + (1/sqrt2)*(1/sqrt2) = 0.0
        let east_sun = LightSource::new(90.0, 45.0);
        let hs_east = east_sun
            .hillshade(&z, nrows, ncols, 1.0, 1.0, 1.0, false)
            .unwrap();
        for &v in &hs_east {
            assert!(v.abs() < 1e-12, "expected 0.0, got {v}");
        }

        // Zenith light (alt=90) -> cos(slope) = 1/sqrt(2)
        let zenith = LightSource::new(0.0, 90.0);
        let hs_z = zenith
            .hillshade(&z, nrows, ncols, 1.0, 1.0, 1.0, false)
            .unwrap();
        let expected = std::f64::consts::FRAC_1_SQRT_2;
        for &v in &hs_z {
            assert!((v - expected).abs() < 1e-12, "expected {expected}, got {v}");
        }

        // Vertical exaggeration vert_exag=2 makes dz/dx_eff = 2 -> zenith intensity = 1/sqrt(5)
        let hs_exag = zenith
            .hillshade(&z, nrows, ncols, 2.0, 1.0, 1.0, false)
            .unwrap();
        let expected_exag = 1.0 / 5.0_f64.sqrt();
        for &v in &hs_exag {
            assert!((v - expected_exag).abs() < 1e-12);
        }
    }

    #[test]
    fn gaussian_peak_northwest_illumination_and_swiss_multidirectional_bounds() {
        let n = 41usize;
        let center = (n - 1) as f64 * 0.5;
        let sigma = 7.0;
        let mut z = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                let dx = c as f64 - center;
                let dy = center - r as f64; // north-up
                z[r * n + c] = 100.0 * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
            }
        }

        let single = LightSource::new(315.0, 45.0);
        let hs_single = single.hillshade(&z, n, n, 1.0, 1.0, 1.0, false).unwrap();
        let swiss = LightSource::swiss(315.0, 45.0);
        let hs_swiss = swiss.hillshade(&z, n, n, 1.0, 1.0, 1.0, false).unwrap();

        for (&a, &b) in hs_single.iter().zip(hs_swiss.iter()) {
            assert!((0.0..=1.0).contains(&a), "single out of range: {a}");
            assert!((0.0..=1.0).contains(&b), "swiss out of range: {b}");
        }

        // Summit pixel (r=20, c=20) is locally flat -> intensity == sin(45 deg)
        let peak_idx = 20 * n + 20;
        let flat_val = (45.0_f64.to_radians()).sin();
        assert!((hs_single[peak_idx] - flat_val).abs() < 1e-10);
        assert!((hs_swiss[peak_idx] - flat_val).abs() < 1e-10);

        // NW flank (r=15, c=15) faces NW sun and is brighter than SE flank (r=25, c=25)
        let nw_idx = 15 * n + 15;
        let se_idx = 25 * n + 25;
        assert!(hs_single[nw_idx] > hs_single[se_idx] + 0.3);
        assert!(hs_swiss[nw_idx] > hs_swiss[se_idx] + 0.2);

        // Swiss multi-directional preserves contrast on NE vs SW flanks where single NW light is symmetric
        let ne_idx = 15 * n + 25;
        let sw_idx = 25 * n + 15;
        assert!((hs_single[ne_idx] - hs_single[sw_idx]).abs() < 1e-9);
        assert!(
            (hs_swiss[ne_idx] - hs_swiss[sw_idx]).abs() > 0.02,
            "Swiss relief should differentiate NE ({}) vs SW ({}) flanks",
            hs_swiss[ne_idx],
            hs_swiss[sw_idx]
        );
    }

    #[test]
    fn blend_modes_identity_bounds_and_nan_transparency() {
        let base = vec![
            120, 160, 80, 255, // green land
            30, 100, 180, 255, // blue ocean
            200, 180, 140, 255, // tan highland
            50, 50, 50, 255, // masked pixel
        ];
        let intensity = vec![0.5, 0.85, 0.2, f64::NAN];
        let ls = LightSource::new(315.0, 45.0);

        for mode in [
            BlendMode::Hsv,
            BlendMode::Overlay,
            BlendMode::Soft,
            BlendMode::Multiply,
        ] {
            let out = blend_rgba(&base, &intensity, 2, 2, mode, 1.0, &ls).unwrap();
            assert_eq!(out.len(), 16);
            // NaN intensity -> transparent
            assert_eq!(&out[12..16], &[0, 0, 0, 0]);
            // Alpha preserved on finite pixels
            assert_eq!(out[3], 255);
            assert_eq!(out[7], 255);
            assert_eq!(out[11], 255);

            // At fraction == 0.0, all blend modes preserve base RGB exactly
            let unshaded = blend_rgba(&base, &intensity, 2, 2, mode, 0.0, &ls).unwrap();
            for p in 0..3 {
                let b = p * 4;
                for ch in 0..3 {
                    assert!(
                        (unshaded[b + ch] as i32 - base[b + ch] as i32).abs() <= 1,
                        "mode={mode:?} frac=0 changed pixel {p} ch {ch}: {} vs {}",
                        unshaded[b + ch],
                        base[b + ch]
                    );
                }
            }

            // At intensity == 0.5, HSV / Overlay / Soft are exact identity
            if !matches!(mode, BlendMode::Multiply) {
                for ch in 0..3 {
                    assert!(
                        (out[ch] as i32 - base[ch] as i32).abs() <= 1,
                        "mode={mode:?} neutral i=0.5 changed ch {ch}: {} vs {}",
                        out[ch],
                        base[ch]
                    );
                }
            }
        }

        // Custom weighted lights blend accurately
        let custom = LightSource::with_lights(vec![
            DirectionalLight::new(270.0, 45.0, 0.75),
            DirectionalLight::new(90.0, 45.0, 0.25),
        ]);
        let mut ramp = vec![0.0; 16];
        for r in 0..4 {
            for c in 0..4 {
                ramp[r * 4 + c] = c as f64;
            }
        }
        let hs = custom.hillshade(&ramp, 4, 4, 1.0, 1.0, 1.0, false).unwrap();
        // 0.75 * 1.0 + 0.25 * 0.0 = 0.75
        for &v in &hs {
            assert!((v - 0.75).abs() < 1e-12, "expected 0.75, got {v}");
        }
        let _ = PI;
    }
}
