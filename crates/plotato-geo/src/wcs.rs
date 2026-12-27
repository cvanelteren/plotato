//! Pure-Rust FITS World Coordinate System (WCS) celestial projections (14 Paper II projections),
//! SIP polynomial distortions, ICRS/Galactic/Ecliptic frame transforms, curved celestial graticules,
//! frame overlays, sexagesimal formatting, and radio beam / angular scalebar geometry.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use serde::{Deserialize, Serialize};

/// Supported FITS Paper II celestial sky projections (14 projections).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum WcsProjection {
    /// Gnomonic / tangent-plane (`TAN`) — standard optical/IR imaging projection.
    #[default]
    Tan,
    /// Slant orthographic (`SIN`) — standard radio interferometry projection.
    Sin,
    /// Zenithal equidistant (`ARC`) — Schmidt cameras & wide-field imaging.
    Arc,
    /// Stereographic (`STG`) — conformal zenithal projection.
    Stg,
    /// Zenithal equal-area (`ZEA`) — Lambert azimuthal equal-area sky maps.
    Zea,
    /// North Celestial Pole (`NCP`) — classic radio astronomy projection.
    Ncp,
    /// Hammer–Aitoff (`AIT`) — all-sky surveys.
    Ait,
    /// Mollweide (`MOL`) — CMB & all-sky equal-area maps.
    Mol,
    /// Plate Carrée (`CAR`) — linear cylindrical sky coordinates.
    Car,
    /// Mercator (`MER`) — conformal cylindrical projection.
    Mer,
    /// Cylindrical equal-area (`CEA`) — equal-area cylindrical sky maps.
    Cea,
    /// Sanson–Flamsteed / Sinusoidal (`SFL`) — equal-area pseudocylindrical.
    Sfl,
    /// Parabolic (`PAR`) — equal-area pseudocylindrical.
    Par,
    /// Cylindrical perspective (`CYP`, Gall stereographic default).
    Cyp,
}

impl WcsProjection {
    /// Parse a 3-letter FITS CTYPE projection code (e.g. `"TAN"`, `"RA---TAN"`, `"GLON-MOL"`).
    pub fn from_ctype(code: &str) -> Option<Self> {
        let up = code.trim().to_ascii_uppercase();
        let tail = up.rsplit('-').next().unwrap_or(&up);
        match tail {
            "TAN" => Some(Self::Tan),
            "SIN" => Some(Self::Sin),
            "ARC" => Some(Self::Arc),
            "STG" => Some(Self::Stg),
            "ZEA" => Some(Self::Zea),
            "NCP" => Some(Self::Ncp),
            "AIT" => Some(Self::Ait),
            "MOL" => Some(Self::Mol),
            "CAR" => Some(Self::Car),
            "MER" => Some(Self::Mer),
            "CEA" => Some(Self::Cea),
            "SFL" | "GLS" => Some(Self::Sfl),
            "PAR" => Some(Self::Par),
            "CYP" => Some(Self::Cyp),
            _ => None,
        }
    }

    /// Returns `true` for zenithal projections whose native fiducial point is the north pole `(0°, 90°)`.
    #[inline]
    pub fn is_zenithal(self) -> bool {
        matches!(
            self,
            Self::Tan | Self::Sin | Self::Arc | Self::Stg | Self::Zea | Self::Ncp
        )
    }
}

/// Tick label formatting style for WCS celestial axes (matching Astropy `set_major_formatter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum WcsTickFormat {
    /// Automatic sexagesimal (`HHhMMm` for equatorial RA, `±DD°MM'` for Dec, degrees for Galactic/Ecliptic).
    #[default]
    Auto,
    /// Sexagesimal hours-minutes-seconds (`12h00m` / `12h00m30s`).
    Hms,
    /// Sexagesimal degrees-arcmin-arcsec (`+30°15'` / `+30°15'30"`).
    Dms,
    /// Decimal degrees (`180.25°`).
    DecimalDeg,
}

impl WcsTickFormat {
    /// Parse Astropy-style formatter specifiers (`"hh:mm:ss"`, `"dd:mm:ss"`, `"d.dd"`, `"auto"`).
    pub fn from_spec(spec: &str) -> Self {
        let s = spec.trim().to_ascii_lowercase();
        if s.contains("hh") || s == "hms" {
            Self::Hms
        } else if s.contains("dd:mm") || s == "dms" {
            Self::Dms
        } else if s.contains("d.") || s == "deg" || s == "decimal" || s == "d" {
            Self::DecimalDeg
        } else {
            Self::Auto
        }
    }
}

/// FITS SIP (Simple Imaging Polynomial) 2D distortion coefficients (Shupe et al. 2005).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct WcsSip {
    /// Forward polynomial `A` matrix (`a[p][q]` multiplies `u^p * v^q`).
    #[serde(default)]
    pub a: Vec<Vec<f64>>,
    /// Forward polynomial `B` matrix (`b[p][q]` multiplies `u^p * v^q`).
    #[serde(default)]
    pub b: Vec<Vec<f64>>,
    /// Optional inverse polynomial `AP` matrix.
    #[serde(default)]
    pub ap: Vec<Vec<f64>>,
    /// Optional inverse polynomial `BP` matrix.
    #[serde(default)]
    pub bp: Vec<Vec<f64>>,
}

impl WcsSip {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.a.is_empty() && self.b.is_empty()
    }

    /// Evaluate 2D polynomial `sum_{p,q} coeffs[p][q] * u^p * v^q` and its partial derivatives `(val, d/du, d/dv)`.
    fn eval_poly_with_derivs(coeffs: &[Vec<f64>], u: f64, v: f64) -> (f64, f64, f64) {
        let mut val = 0.0;
        let mut du = 0.0;
        let mut dv = 0.0;
        let mut u_pow = 1.0;
        let mut u_prev = 0.0;
        for (p, row) in coeffs.iter().enumerate() {
            let mut v_pow = 1.0;
            let mut v_prev = 0.0;
            for (q, &c) in row.iter().enumerate() {
                if c != 0.0 && c.is_finite() {
                    val += c * u_pow * v_pow;
                    if p > 0 {
                        du += c * (p as f64) * u_prev * v_pow;
                    }
                    if q > 0 {
                        dv += c * (q as f64) * u_pow * v_prev;
                    }
                }
                v_prev = v_pow;
                v_pow *= v;
            }
            u_prev = u_pow;
            u_pow *= u;
        }
        (val, du, dv)
    }

    /// Forward SIP: raw pixel offset `(u, v)` → undistorted offset `(u + A(u,v), v + B(u,v))`.
    #[inline]
    pub fn forward(&self, u: f64, v: f64) -> (f64, f64) {
        if self.is_empty() {
            return (u, v);
        }
        let (da, _, _) = Self::eval_poly_with_derivs(&self.a, u, v);
        let (db, _, _) = Self::eval_poly_with_derivs(&self.b, u, v);
        (u + da, v + db)
    }

    /// Inverse SIP: undistorted offset `(u_undist, v_undist)` → raw pixel offset `(u, v)`.
    /// Uses `AP`/`BP` initial guess (if present and improving residual) refined by damped
    /// 2D Newton-Raphson to `< 1e-12` px. Returns `(NaN, NaN)` if the solver fails to converge.
    pub fn inverse(&self, u_target: f64, v_target: f64) -> (f64, f64) {
        if self.is_empty() {
            return (u_target, v_target);
        }
        if !u_target.is_finite() || !v_target.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let eval_residual = |u: f64, v: f64| -> f64 {
            let (da, _, _) = Self::eval_poly_with_derivs(&self.a, u, v);
            let (db, _, _) = Self::eval_poly_with_derivs(&self.b, u, v);
            (u + da - u_target).hypot(v + db - v_target)
        };

        let mut u = u_target;
        let mut v = v_target;
        let mut best_res = eval_residual(u, v);
        if !self.ap.is_empty() || !self.bp.is_empty() {
            let (dap, _, _) = Self::eval_poly_with_derivs(&self.ap, u_target, v_target);
            let (dbp, _, _) = Self::eval_poly_with_derivs(&self.bp, u_target, v_target);
            let u_ap = u_target + dap;
            let v_ap = v_target + dbp;
            if u_ap.is_finite() && v_ap.is_finite() {
                let res_ap = eval_residual(u_ap, v_ap);
                if res_ap.is_finite() && (!best_res.is_finite() || res_ap < best_res) {
                    u = u_ap;
                    v = v_ap;
                    best_res = res_ap;
                }
            }
        }
        if !best_res.is_finite() {
            return (f64::NAN, f64::NAN);
        }

        for _ in 0..12 {
            let (da, a_u, a_v) = Self::eval_poly_with_derivs(&self.a, u, v);
            let (db, b_u, b_v) = Self::eval_poly_with_derivs(&self.b, u, v);
            let fu = u + da - u_target;
            let fv = v + db - v_target;
            let res = fu.hypot(fv);
            if !res.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            if res < 1e-12 {
                return (u, v);
            }
            let j00 = 1.0 + a_u;
            let j01 = a_v;
            let j10 = b_u;
            let j11 = 1.0 + b_v;
            let det = j00 * j11 - j01 * j10;
            if !det.is_finite() || det.abs() < 1e-18 {
                break;
            }
            let step_u = (j11 * fu - j01 * fv) / det;
            let step_v = (-j10 * fu + j00 * fv) / det;
            if !step_u.is_finite() || !step_v.is_finite() {
                break;
            }
            let mut accepted = false;
            let mut alpha = 1.0;
            for _ in 0..5 {
                let cand_u = u - alpha * step_u;
                let cand_v = v - alpha * step_v;
                if cand_u.is_finite() && cand_v.is_finite() {
                    let cand_res = eval_residual(cand_u, cand_v);
                    if cand_res.is_finite() && (cand_res < res || cand_res < 1e-12) {
                        u = cand_u;
                        v = cand_v;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        let final_res = eval_residual(u, v);
        if u.is_finite() && v.is_finite() && final_res.is_finite() && final_res <= 1e-4 {
            (u, v)
        } else {
            (f64::NAN, f64::NAN)
        }
    }
}

/// Secondary celestial coordinate frame overlay (e.g. Galactic `(l, b)` over an ICRS image).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WcsOverlaySpec {
    /// Target celestial frame (`"GALACTIC"`, `"ICRS"`, `"FK5"`, `"ECLIPTIC"`).
    pub frame: String,
    #[serde(default = "default_true")]
    pub show_grid: bool,
    #[serde(default)]
    pub grid_color_hex: Option<String>,
    #[serde(default = "default_overlay_alpha")]
    pub grid_alpha: f32,
    #[serde(default = "default_overlay_ls")]
    pub grid_linestyle: String,
    #[serde(default = "default_grid_lw")]
    pub grid_linewidth: f64,
    #[serde(default)]
    pub spacing_lon_deg: Option<f64>,
    #[serde(default)]
    pub spacing_lat_deg: Option<f64>,
    #[serde(default)]
    pub formatter_lon: WcsTickFormat,
    #[serde(default)]
    pub formatter_lat: WcsTickFormat,
    #[serde(default = "default_true")]
    pub show_top_ticks: bool,
    #[serde(default = "default_true")]
    pub show_right_ticks: bool,
    #[serde(default)]
    pub label_lon: Option<String>,
    #[serde(default)]
    pub label_lat: Option<String>,
}

/// Radio / telescope synthesized beam ellipse indicator (`ax.add_beam(...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WcsBeamSpec {
    /// Full major axis FWHM in degrees.
    pub major_deg: f64,
    /// Full minor axis FWHM in degrees.
    pub minor_deg: f64,
    /// Position angle in degrees East of North.
    #[serde(default)]
    pub pa_deg: f64,
    /// Corner placement: `"bottom left"`, `"bottom right"`, `"top left"`, `"top right"`.
    #[serde(default = "default_beam_corner")]
    pub corner: String,
    #[serde(default)]
    pub facecolor_hex: Option<String>,
    #[serde(default)]
    pub edgecolor_hex: Option<String>,
    #[serde(default = "default_true")]
    pub frame: bool,
    #[serde(default = "default_pad_frac")]
    pub pad_frac: f64,
}

/// Angular sky scalebar indicator (`ax.add_scalebar(...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WcsScalebarSpec {
    /// Angular length on the sky in degrees.
    pub length_deg: f64,
    /// Optional explicit label (auto-formatted e.g. `"30'"` or `"1°"` when `None`).
    #[serde(default)]
    pub label: Option<String>,
    /// Corner placement: `"bottom right"`, `"bottom left"`, `"top right"`, `"top left"`.
    #[serde(default = "default_scalebar_corner")]
    pub corner: String,
    #[serde(default)]
    pub color_hex: Option<String>,
    #[serde(default = "default_scalebar_lw")]
    pub linewidth: f64,
    #[serde(default = "default_true")]
    pub frame: bool,
    #[serde(default = "default_pad_frac")]
    pub pad_frac: f64,
}

/// Pure-Rust FITS WCS specification for celestial imaging axes with full `WCSAxes` parity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WcsSpec {
    pub projection: WcsProjection,
    /// 1-indexed FITS reference pixel `[CRPIX1, CRPIX2]`.
    pub crpix: [f64; 2],
    /// Reference celestial coordinates `[RA0, Dec0]` (or `[GLON0, GLAT0]`) in degrees.
    pub crval: [f64; 2],
    /// 2×2 FITS linear transform matrix `CD` in deg/pixel (`[[cd1_1, cd1_2], [cd2_1, cd2_2]]`).
    pub cd: [[f64; 2]; 2],
    /// Coordinate frame (`"ICRS"`, `"FK5"`, `"GALACTIC"`, `"ECLIPTIC"`).
    #[serde(default = "default_frame")]
    pub frame: String,
    /// Optional SIP 2D polynomial distortion model.
    #[serde(default)]
    pub sip: Option<WcsSip>,
    /// Whether to draw curved celestial gridlines.
    #[serde(default = "default_true")]
    pub show_grid: bool,
    /// Optional hex color override for celestial gridlines (e.g. `"#FFFFFF"`).
    #[serde(default)]
    pub grid_color_hex: Option<String>,
    /// Opacity of celestial gridlines (`0.0..=1.0`).
    #[serde(default = "default_grid_alpha")]
    pub grid_alpha: f32,
    /// Linestyle of celestial gridlines (`"-"`, `"--"`, `":"`, `"-."`).
    #[serde(default = "default_grid_ls")]
    pub grid_linestyle: String,
    /// Linewidth of celestial gridlines in points.
    #[serde(default = "default_grid_lw")]
    pub grid_linewidth: f64,
    /// Optional explicit grid/tick spacing in degrees for axis 0 (RA/lon).
    #[serde(default)]
    pub spacing_lon_deg: Option<f64>,
    /// Optional explicit grid/tick spacing in degrees for axis 1 (Dec/lat).
    #[serde(default)]
    pub spacing_lat_deg: Option<f64>,
    /// Tick formatter for axis 0.
    #[serde(default)]
    pub formatter_lon: WcsTickFormat,
    /// Tick formatter for axis 1.
    #[serde(default)]
    pub formatter_lat: WcsTickFormat,
    /// Visibility of primary axis 0 (bottom) tick labels.
    #[serde(default = "default_true")]
    pub ticklabel_visible_lon: bool,
    /// Visibility of primary axis 1 (left) tick labels.
    #[serde(default = "default_true")]
    pub ticklabel_visible_lat: bool,
    /// Optional explicit world-coordinate tick/gridline values in degrees for axis 0 (RA/lon).
    #[serde(default)]
    pub tick_values_lon_deg: Option<Vec<f64>>,
    /// Optional explicit world-coordinate tick/gridline values in degrees for axis 1 (Dec/lat).
    #[serde(default)]
    pub tick_values_lat_deg: Option<Vec<f64>>,
    /// Optional primary ticklabel spine position for axis 0 (e.g. `"b"`, `"t"`, `"bt"`, `"l"`, `"r"`).
    #[serde(default)]
    pub ticklabel_position_lon: Option<String>,
    /// Optional primary ticklabel spine position for axis 1 (e.g. `"l"`, `"r"`, `"lr"`, `"b"`, `"t"`).
    #[serde(default)]
    pub ticklabel_position_lat: Option<String>,
    /// Secondary coordinate frame overlays (`ax.get_coords_overlay(...)`).
    #[serde(default)]
    pub overlays: Vec<WcsOverlaySpec>,
    /// Optional telescope beam ellipse (`ax.add_beam(...)`).
    #[serde(default)]
    pub beam: Option<WcsBeamSpec>,
    /// Optional angular sky scalebar (`ax.add_scalebar(...)`).
    #[serde(default)]
    pub scalebar: Option<WcsScalebarSpec>,
}

fn default_frame() -> String {
    "ICRS".to_string()
}

fn default_true() -> bool {
    true
}

fn default_grid_alpha() -> f32 {
    0.45
}

fn default_overlay_alpha() -> f32 {
    0.65
}

fn default_grid_ls() -> String {
    "--".to_string()
}

fn default_overlay_ls() -> String {
    ":".to_string()
}

fn default_grid_lw() -> f64 {
    0.6
}

fn default_beam_corner() -> String {
    "bottom left".to_string()
}

fn default_scalebar_corner() -> String {
    "bottom right".to_string()
}

fn default_scalebar_lw() -> f64 {
    1.8
}

fn default_pad_frac() -> f64 {
    0.05
}

impl Default for WcsSpec {
    fn default() -> Self {
        Self {
            projection: WcsProjection::Tan,
            crpix: [128.0, 128.0],
            crval: [180.0, 30.0],
            cd: [[-0.01, 0.0], [0.0, 0.01]],
            frame: default_frame(),
            sip: None,
            show_grid: true,
            grid_color_hex: None,
            grid_alpha: default_grid_alpha(),
            grid_linestyle: default_grid_ls(),
            grid_linewidth: default_grid_lw(),
            spacing_lon_deg: None,
            spacing_lat_deg: None,
            formatter_lon: WcsTickFormat::Auto,
            formatter_lat: WcsTickFormat::Auto,
            ticklabel_visible_lon: true,
            ticklabel_visible_lat: true,
            tick_values_lon_deg: None,
            tick_values_lat_deg: None,
            ticklabel_position_lon: None,
            ticklabel_position_lat: None,
            overlays: Vec::new(),
            beam: None,
            scalebar: None,
        }
    }
}

/// Normalized celestial coordinate frame identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CelestialFrame {
    Icrs,
    Galactic,
    Ecliptic,
}

impl CelestialFrame {
    pub fn parse(name: &str) -> Self {
        let up = name.trim().to_ascii_uppercase();
        if up.starts_with("GAL") {
            Self::Galactic
        } else if up.starts_with("ECL") {
            Self::Ecliptic
        } else {
            Self::Icrs
        }
    }

    #[inline]
    pub fn is_equatorial(self) -> bool {
        matches!(self, Self::Icrs)
    }
}

/// Hipparcos / IAU / Astropy standard ICRS → Galactic 3×3 orthogonal rotation matrix.
const R_ICRS_TO_GAL: [[f64; 3]; 3] = [
    [-0.0548755604162154, -0.873437090234885, -0.4838350155487132],
    [
        0.4941094278755837,
        -0.4448296299600112,
        0.746_982_244_497_219,
    ],
    [-0.8676661490190047, -0.1980763734312015, 0.455983776175067],
];

/// Mean obliquity of the ecliptic at J2000.0 (degrees, IAU 2006 / Astropy).
const OBLIQUITY_J2000_DEG: f64 = 23.43929111111111;

fn lonlat_to_unit(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let (slon, clon) = lon_deg.to_radians().sin_cos();
    let (slat, clat) = lat_deg.to_radians().sin_cos();
    [clat * clon, clat * slon, slat]
}

fn unit_to_lonlat(v: [f64; 3]) -> (f64, f64) {
    let lon = v[1].atan2(v[0]).to_degrees().rem_euclid(360.0);
    let lat = v[2].clamp(-1.0, 1.0).asin().to_degrees();
    (lon, lat)
}

fn mat3_mul(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_mul_transpose(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Transform spherical coordinates `(lon_deg, lat_deg)` between `ICRS`/`FK5`, `Galactic`, and `Ecliptic`.
pub fn transform_celestial_frame(
    lon_deg: f64,
    lat_deg: f64,
    from: CelestialFrame,
    to: CelestialFrame,
) -> (f64, f64) {
    if from == to {
        return (lon_deg.rem_euclid(360.0), lat_deg.clamp(-90.0, 90.0));
    }
    let v = lonlat_to_unit(lon_deg, lat_deg);
    let (se, ce) = OBLIQUITY_J2000_DEG.to_radians().sin_cos();

    // First convert `from` → ICRS
    let v_icrs = match from {
        CelestialFrame::Icrs => v,
        CelestialFrame::Galactic => mat3_mul_transpose(&R_ICRS_TO_GAL, v),
        CelestialFrame::Ecliptic => [v[0], ce * v[1] - se * v[2], se * v[1] + ce * v[2]],
    };

    // Then convert ICRS → `to`
    let v_out = match to {
        CelestialFrame::Icrs => v_icrs,
        CelestialFrame::Galactic => mat3_mul(&R_ICRS_TO_GAL, v_icrs),
        CelestialFrame::Ecliptic => [
            v_icrs[0],
            ce * v_icrs[1] + se * v_icrs[2],
            -se * v_icrs[1] + ce * v_icrs[2],
        ],
    };
    unit_to_lonlat(v_out)
}

impl WcsSpec {
    /// Returns the parsed native celestial frame of this WCS.
    #[inline]
    pub fn celestial_frame(&self) -> CelestialFrame {
        CelestialFrame::parse(&self.frame)
    }

    /// Returns `true` when axis 0 should format as sexagesimal hours (`HHh MMm SSs`).
    #[inline]
    pub fn is_equatorial(&self) -> bool {
        self.celestial_frame().is_equatorial()
    }

    #[inline]
    fn cd_inverse(&self) -> Option<[[f64; 2]; 2]> {
        let a = self.cd[0][0];
        let b = self.cd[0][1];
        let c = self.cd[1][0];
        let d = self.cd[1][1];
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-24 {
            return None;
        }
        Some([[d / det, -b / det], [-c / det, a / det]])
    }

    /// Transform 0-indexed pixel `(px, py)` → native-frame celestial `(lon_deg, lat_deg)`.
    pub fn pixel_to_world(&self, px: f64, py: f64) -> Option<(f64, f64)> {
        if !px.is_finite() || !py.is_finite() {
            return None;
        }
        let u_raw = px - (self.crpix[0] - 1.0);
        let v_raw = py - (self.crpix[1] - 1.0);
        let (dx, dy) = match &self.sip {
            Some(sip) => sip.forward(u_raw, v_raw),
            None => (u_raw, v_raw),
        };
        let xi = self.cd[0][0] * dx + self.cd[0][1] * dy;
        let eta = self.cd[1][0] * dx + self.cd[1][1] * dy;
        if self.projection == WcsProjection::Ncp {
            return ncp_pixel_to_world(xi, eta, self.crval);
        }
        let (phi, theta) = deproject_native(self.projection, xi, eta)?;
        let (alpha, delta) = native_to_celestial(self.projection, phi, theta, self.crval);
        if alpha.is_finite() && delta.is_finite() {
            Some((alpha.rem_euclid(360.0), delta.clamp(-90.0, 90.0)))
        } else {
            None
        }
    }

    /// Transform native-frame celestial `(lon_deg, lat_deg)` → 0-indexed pixel `(px, py)`.
    pub fn world_to_pixel(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let inv = self.cd_inverse()?;
        let (xi, eta) = if self.projection == WcsProjection::Ncp {
            ncp_world_to_plane(lon_deg, lat_deg, self.crval)?
        } else {
            let (phi, theta) = celestial_to_native(self.projection, lon_deg, lat_deg, self.crval);
            project_native(self.projection, phi, theta)?
        };
        let dx = inv[0][0] * xi + inv[0][1] * eta;
        let dy = inv[1][0] * xi + inv[1][1] * eta;
        let (u_raw, v_raw) = match &self.sip {
            Some(sip) => sip.inverse(dx, dy),
            None => (dx, dy),
        };
        let px = u_raw + (self.crpix[0] - 1.0);
        let py = v_raw + (self.crpix[1] - 1.0);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    /// Transform 0-indexed pixel `(px, py)` → celestial `(lon_deg, lat_deg)` in `target_frame`.
    pub fn pixel_to_world_in_frame(
        &self,
        px: f64,
        py: f64,
        target_frame: CelestialFrame,
    ) -> Option<(f64, f64)> {
        let (lon, lat) = self.pixel_to_world(px, py)?;
        Some(transform_celestial_frame(
            lon,
            lat,
            self.celestial_frame(),
            target_frame,
        ))
    }

    /// Transform celestial `(lon_deg, lat_deg)` in `source_frame` → 0-indexed pixel `(px, py)`.
    pub fn world_to_pixel_in_frame(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        source_frame: CelestialFrame,
    ) -> Option<(f64, f64)> {
        let (native_lon, native_lat) =
            transform_celestial_frame(lon_deg, lat_deg, source_frame, self.celestial_frame());
        self.world_to_pixel(native_lon, native_lat)
    }

    /// Compute local angular scale in `deg/pixel` (mean) and local North direction vector
    /// `(nx_px, ny_px)` (unit vector in pixel space pointing toward increasing Dec/Lat).
    pub fn local_scale_and_north(&self, px: f64, py: f64) -> (f64, (f64, f64)) {
        let fallback_scale =
            ((self.cd[0][0].hypot(self.cd[1][0]) + self.cd[0][1].hypot(self.cd[1][1])) * 0.5)
                .max(1e-9);
        let Some((ra0, dec0)) = self.pixel_to_world(px, py) else {
            return (fallback_scale, (0.0, 1.0));
        };
        let step_deg = (fallback_scale * 5.0).clamp(1e-5, 0.5);
        let target_dec = if dec0 + step_deg < 89.9 {
            dec0 + step_deg
        } else {
            dec0 - step_deg
        };
        let sign = if target_dec >= dec0 { 1.0 } else { -1.0 };
        if let Some((px_n, py_n)) = self.world_to_pixel(ra0, target_dec) {
            let dx = (px_n - px) * sign;
            let dy = (py_n - py) * sign;
            let dist_px = dx.hypot(dy);
            if dist_px > 1e-9 && dist_px.is_finite() {
                let deg_per_px = step_deg / dist_px;
                return (deg_per_px, (dx / dist_px, dy / dist_px));
            }
        }
        (fallback_scale, (0.0, 1.0))
    }
}

fn ncp_pixel_to_world(xi_deg: f64, eta_deg: f64, crval: [f64; 2]) -> Option<(f64, f64)> {
    let d0 = crval[1].to_radians();
    let sd0 = d0.sin();
    let cd0 = d0.cos();
    if sd0.abs() < 1e-6 {
        let (phi, theta) = deproject_native(WcsProjection::Sin, xi_deg, eta_deg)?;
        return Some(native_to_celestial(WcsProjection::Sin, phi, theta, crval));
    }
    let x = xi_deg.to_radians();
    let y = eta_deg.to_radians();
    let term = cd0 - y * sd0;
    let da = x.atan2(term);
    let cos_d = x.hypot(term);
    if cos_d > 1.0 + 1e-9 {
        return None;
    }
    let mut delta = cos_d.min(1.0).acos();
    if d0 < 0.0 {
        delta = -delta;
    }
    let alpha = (crval[0] + da.to_degrees()).rem_euclid(360.0);
    Some((alpha, delta.to_degrees()))
}

fn ncp_world_to_plane(lon_deg: f64, lat_deg: f64, crval: [f64; 2]) -> Option<(f64, f64)> {
    let d0 = crval[1].to_radians();
    let sd0 = d0.sin();
    let cd0 = d0.cos();
    if sd0.abs() < 1e-6 {
        let (phi, theta) = celestial_to_native(WcsProjection::Sin, lon_deg, lat_deg, crval);
        return project_native(WcsProjection::Sin, phi, theta);
    }
    let d = lat_deg.to_radians();
    let da = (lon_deg - crval[0]).to_radians();
    let x = d.cos() * da.sin();
    let y = (cd0 - d.cos() * da.cos()) / sd0;
    Some((x.to_degrees(), y.to_degrees()))
}

/// Deproject intermediate world plane `(xi, eta)` (degrees) → native spherical `(phi, theta)` (radians).
fn deproject_native(proj: WcsProjection, xi_deg: f64, eta_deg: f64) -> Option<(f64, f64)> {
    match proj {
        WcsProjection::Tan => {
            let r_deg = xi_deg.hypot(eta_deg);
            let phi = if r_deg < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = if r_deg < 1e-15 {
                FRAC_PI_2
            } else {
                (180.0 / (PI * r_deg)).atan()
            };
            Some((phi, theta))
        }
        WcsProjection::Sin | WcsProjection::Ncp => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            if r_rad > 1.0 + 1e-12 {
                return None;
            }
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = r_rad.min(1.0).acos();
            Some((phi, theta))
        }
        WcsProjection::Arc => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            if r_rad > PI + 1e-12 {
                return None;
            }
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = FRAC_PI_2 - r_rad;
            Some((phi, theta))
        }
        WcsProjection::Stg => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = FRAC_PI_2 - 2.0 * (0.5 * r_rad).atan();
            Some((phi, theta))
        }
        WcsProjection::Zea => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            if r_rad > 2.0 + 1e-12 {
                return None;
            }
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = FRAC_PI_2 - 2.0 * (0.5 * r_rad).min(1.0).asin();
            Some((phi, theta))
        }
        WcsProjection::Car => {
            if xi_deg.abs() > 180.0 + 1e-9 || eta_deg.abs() > 90.0 + 1e-9 {
                return None;
            }
            Some((xi_deg.to_radians(), eta_deg.to_radians()))
        }
        WcsProjection::Mer => {
            if xi_deg.abs() > 180.0 + 1e-9 {
                return None;
            }
            let phi = xi_deg.to_radians();
            let theta = 2.0 * eta_deg.to_radians().exp().atan() - FRAC_PI_2;
            Some((phi, theta))
        }
        WcsProjection::Cea => {
            if xi_deg.abs() > 180.0 + 1e-9 {
                return None;
            }
            let s = eta_deg.to_radians();
            if s.abs() > 1.0 + 1e-12 {
                return None;
            }
            Some((xi_deg.to_radians(), s.clamp(-1.0, 1.0).asin()))
        }
        WcsProjection::Sfl => {
            if eta_deg.abs() > 90.0 + 1e-9 {
                return None;
            }
            let theta = eta_deg.to_radians();
            let cos_t = theta.cos();
            let phi = if cos_t.abs() < 1e-12 {
                0.0
            } else {
                xi_deg.to_radians() / cos_t
            };
            if phi.abs() > PI + 1e-9 {
                return None;
            }
            Some((phi, theta))
        }
        WcsProjection::Par => {
            let s = eta_deg / 180.0;
            if s.abs() > 0.5 + 1e-12 {
                return None;
            }
            let theta = 3.0 * s.clamp(-0.5, 0.5).asin();
            let denom = 2.0 * (2.0 * theta / 3.0).cos() - 1.0;
            let phi = if denom.abs() < 1e-12 {
                0.0
            } else {
                xi_deg.to_radians() / denom
            };
            if phi.abs() > PI + 1e-9 {
                return None;
            }
            Some((phi, theta))
        }
        WcsProjection::Cyp => {
            if xi_deg.abs() > 180.0 + 1e-9 {
                return None;
            }
            let phi = xi_deg.to_radians();
            let theta = 2.0 * (0.5 * eta_deg.to_radians()).atan();
            Some((phi, theta))
        }
        WcsProjection::Ait => {
            let x = xi_deg.to_radians();
            let y = eta_deg.to_radians();
            let z2 = 1.0 - (x / 4.0).powi(2) - (y / 2.0).powi(2);
            if z2 < 0.5 - 1e-12 {
                return None;
            }
            let z = z2.max(0.0).sqrt();
            let phi = 2.0 * (z * x / 2.0).atan2(2.0 * z * z - 1.0);
            let sin_t = (y * z).clamp(-1.0, 1.0);
            Some((phi, sin_t.asin()))
        }
        WcsProjection::Mol => {
            let x = xi_deg.to_radians();
            let y = eta_deg.to_radians();
            let r2 = 2.0_f64.sqrt();
            let s = y / r2;
            if s.abs() > 1.0 + 1e-12 {
                return None;
            }
            let gamma = s.clamp(-1.0, 1.0).asin();
            let cos_g = gamma.cos();
            let sin_t = ((2.0 * gamma + (2.0 * gamma).sin()) / PI).clamp(-1.0, 1.0);
            let phi = if cos_g.abs() < 1e-12 {
                0.0
            } else {
                (PI * x) / (2.0 * r2 * cos_g)
            };
            if phi.abs() > PI + 1e-9 {
                return None;
            }
            Some((phi, sin_t.asin()))
        }
    }
}

fn wrap_pi(mut p: f64) -> f64 {
    while p > PI {
        p -= 2.0 * PI;
    }
    while p <= -PI {
        p += 2.0 * PI;
    }
    p
}

/// Project native spherical `(phi, theta)` (radians) → intermediate world `(xi, eta)` (degrees).
fn project_native(proj: WcsProjection, phi: f64, theta: f64) -> Option<(f64, f64)> {
    match proj {
        WcsProjection::Tan => {
            let sin_t = theta.sin();
            if sin_t <= 1e-6 {
                return None;
            }
            let r_deg = (180.0 / PI) * theta.cos() / sin_t;
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Sin | WcsProjection::Ncp => {
            if theta < -1e-9 {
                return None;
            }
            let r_deg = (180.0 / PI) * theta.cos();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Arc => {
            let r_deg = (FRAC_PI_2 - theta).to_degrees();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Stg => {
            let half = 0.5 * (FRAC_PI_2 - theta);
            if half.cos().abs() < 1e-6 {
                return None;
            }
            let r_deg = (360.0 / PI) * half.tan();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Zea => {
            let half = 0.5 * (FRAC_PI_2 - theta);
            let r_deg = (360.0 / PI) * half.sin();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Car => Some((wrap_pi(phi).to_degrees(), theta.to_degrees())),
        WcsProjection::Mer => {
            let t = theta.clamp(-89.5_f64.to_radians(), 89.5_f64.to_radians());
            let eta_rad = (FRAC_PI_4 + 0.5 * t).tan().ln();
            Some((wrap_pi(phi).to_degrees(), eta_rad.to_degrees()))
        }
        WcsProjection::Cea => Some((wrap_pi(phi).to_degrees(), theta.sin().to_degrees())),
        WcsProjection::Sfl => {
            let p = wrap_pi(phi);
            Some(((p * theta.cos()).to_degrees(), theta.to_degrees()))
        }
        WcsProjection::Par => {
            let p = wrap_pi(phi);
            let xi_deg = p.to_degrees() * (2.0 * (2.0 * theta / 3.0).cos() - 1.0);
            let eta_deg = 180.0 * (theta / 3.0).sin();
            Some((xi_deg, eta_deg))
        }
        WcsProjection::Cyp => {
            let p = wrap_pi(phi);
            let eta_rad = 2.0 * (0.5 * theta).tan();
            Some((p.to_degrees(), eta_rad.to_degrees()))
        }
        WcsProjection::Ait => {
            let p = wrap_pi(phi);
            let half_p = 0.5 * p;
            let cos_t = theta.cos();
            let denom = (1.0 + cos_t * half_p.cos()).max(1e-12).sqrt();
            let gamma = (180.0 / PI) * (2.0_f64.sqrt() / denom);
            Some((2.0 * gamma * cos_t * half_p.sin(), gamma * theta.sin()))
        }
        WcsProjection::Mol => {
            let p = wrap_pi(phi);
            let target = PI * theta.sin();
            let mut g = theta;
            for _ in 0..8 {
                let f = 2.0 * g + (2.0 * g).sin() - target;
                let df = 2.0 + 2.0 * (2.0 * g).cos();
                if df.abs() < 1e-12 {
                    break;
                }
                let step = f / df;
                g -= step;
                if step.abs() < 1e-12 {
                    break;
                }
            }
            let r2 = 2.0_f64.sqrt();
            let xi_rad = (2.0 * r2 / PI) * p * g.cos();
            let eta_rad = r2 * g.sin();
            Some((xi_rad.to_degrees(), eta_rad.to_degrees()))
        }
    }
}

/// FITS Paper II spherical rotation: native `(phi, theta)` (rad) → celestial `(alpha, delta)` (deg).
fn native_to_celestial(proj: WcsProjection, phi: f64, theta: f64, crval: [f64; 2]) -> (f64, f64) {
    let a0 = crval[0].to_radians();
    let d0 = crval[1].to_radians();
    if proj.is_zenithal() {
        let (st, ct) = theta.sin_cos();
        let (sd0, cd0) = d0.sin_cos();
        let (sp, cp) = phi.sin_cos();
        let sin_d = (st * sd0 - ct * cd0 * cp).clamp(-1.0, 1.0);
        let delta = sin_d.asin();
        let num = ct * sp;
        let den = st * cd0 + ct * sd0 * cp;
        let alpha = a0 + num.atan2(den);
        (alpha.to_degrees().rem_euclid(360.0), delta.to_degrees())
    } else {
        if d0.abs() < 1e-12 {
            return (
                (a0 + phi).to_degrees().rem_euclid(360.0),
                theta.to_degrees(),
            );
        }
        let (phi_p, alpha_p) = if d0 >= 0.0 { (0.0, a0 + PI) } else { (PI, a0) };
        let delta_p = FRAC_PI_2 - d0.abs();
        let (st, ct) = theta.sin_cos();
        let (sdp, cdp) = delta_p.sin_cos();
        let dphi = phi - phi_p;
        let (sp, cp) = dphi.sin_cos();
        let sin_d = (st * sdp + ct * cdp * cp).clamp(-1.0, 1.0);
        let delta = sin_d.asin();
        let alpha = alpha_p + (-ct * sp).atan2(st * cdp - ct * sdp * cp);
        (alpha.to_degrees().rem_euclid(360.0), delta.to_degrees())
    }
}

/// FITS Paper II inverse spherical rotation: celestial `(alpha, delta)` (deg) → native `(phi, theta)` (rad).
fn celestial_to_native(
    proj: WcsProjection,
    alpha_deg: f64,
    delta_deg: f64,
    crval: [f64; 2],
) -> (f64, f64) {
    let a = alpha_deg.to_radians();
    let d = delta_deg.to_radians();
    let a0 = crval[0].to_radians();
    let d0 = crval[1].to_radians();
    if proj.is_zenithal() {
        let (sd, cd) = d.sin_cos();
        let (sd0, cd0) = d0.sin_cos();
        let da = a - a0;
        let (sda, cda) = da.sin_cos();
        let sin_t = (sd * sd0 + cd * cd0 * cda).clamp(-1.0, 1.0);
        let theta = sin_t.asin();
        let phi = PI + (-cd * sda).atan2(sd * cd0 - cd * sd0 * cda);
        (phi, theta)
    } else {
        if d0.abs() < 1e-12 {
            return (a - a0, d);
        }
        let (phi_p, alpha_p) = if d0 >= 0.0 { (0.0, a0 + PI) } else { (PI, a0) };
        let delta_p = FRAC_PI_2 - d0.abs();
        let (sd, cd) = d.sin_cos();
        let (sdp, cdp) = delta_p.sin_cos();
        let da = a - alpha_p;
        let (sda, cda) = da.sin_cos();
        let sin_t = (sd * sdp + cd * cdp * cda).clamp(-1.0, 1.0);
        let theta = sin_t.asin();
        let phi = phi_p + (-cd * sda).atan2(sd * cdp - cd * sdp * cda);
        (phi, theta)
    }
}

/// A boundary tick placed along any of the 4 spines of a WCS axes.
#[derive(Debug, Clone)]
pub struct WcsSpineTick {
    /// Pixel coordinate along the spine (`px` for bottom/top spines, `py` for left/right spines).
    pub pixel_pos: f64,
    /// Formatted astronomical tick label (e.g. `"12h02m"` or `"+30°15'"`).
    pub label: String,
}

/// Computed curved celestial gridlines and spine-intersected astronomical ticks in pixel space.
#[derive(Debug, Clone, Default)]
pub struct WcsGridOverlay {
    /// Curved constant-lon and constant-lat polylines in pixel coordinates `(px, py)`.
    pub grid_polylines: Vec<Vec<(f64, f64)>>,
    pub bottom_ticks: Vec<WcsSpineTick>,
    pub top_ticks: Vec<WcsSpineTick>,
    pub left_ticks: Vec<WcsSpineTick>,
    pub right_ticks: Vec<WcsSpineTick>,
    /// True when sky-frame rotation > 45° caused constant-latitude lines to cross the top spine
    /// and constant-longitude lines to cross the right spine.
    pub swapped_top_right: bool,
}

/// Format right ascension (`lon_deg ∈ [0, 360)`) in compact sexagesimal (`HHhMMm` or `HHhMMmSSs`).
pub fn format_ra_sexagesimal(lon_deg: f64, step_deg: f64) -> String {
    let total_sec = (lon_deg.rem_euclid(360.0) * 240.0).round() as i64 % 86400;
    let h = total_sec / 3600;
    let m = (total_sec % 3600) / 60;
    let s = total_sec % 60;
    if step_deg >= 15.0 / 60.0 - 1e-6 && s == 0 {
        format!("{h:02}h{m:02}m")
    } else if step_deg >= 1.0 / 240.0 - 1e-6 {
        format!("{h:02}h{m:02}m{s:02}s")
    } else {
        let total_tenths = (lon_deg.rem_euclid(360.0) * 2400.0).round() as i64 % 864_000;
        let h_f = total_tenths / 36_000;
        let m_f = (total_tenths % 36_000) / 600;
        let s_f = (total_tenths % 600) as f64 / 10.0;
        format!("{h_f:02}h{m_f:02}m{s_f:04.1}s")
    }
}

/// Format declination (`lat_deg ∈ [-90, 90]`) in compact sexagesimal (`+DD°MM'` or `+DD°MM'SS"`).
pub fn format_dec_sexagesimal(lat_deg: f64, step_deg: f64) -> String {
    let abs_arcsec = (lat_deg.abs() * 3600.0).round() as i64;
    let sign = if lat_deg < -1e-9 && abs_arcsec > 0 {
        "-"
    } else {
        "+"
    };
    let d = abs_arcsec / 3600;
    let m = (abs_arcsec % 3600) / 60;
    let s = abs_arcsec % 60;
    if step_deg >= 1.0 - 1e-6 && m == 0 && s == 0 {
        format!("{sign}{d}\u{00B0}")
    } else if step_deg >= 1.0 / 60.0 - 1e-6 && s == 0 {
        format!("{sign}{d}\u{00B0}{m:02}'")
    } else {
        format!("{sign}{d}\u{00B0}{m:02}'{s:02}\"")
    }
}

/// Format galactic/ecliptic longitude or latitude in clean degrees.
pub fn format_deg_coord(val_deg: f64, step_deg: f64, signed: bool) -> String {
    let prec = if step_deg >= 1.0 - 1e-6 {
        0
    } else if step_deg >= 0.1 - 1e-6 {
        1
    } else {
        2
    };
    if signed {
        format!("{val_deg:+.prec$}\u{00B0}")
    } else {
        format!("{:.prec$}\u{00B0}", val_deg.rem_euclid(360.0))
    }
}

/// Format a sky angular length for scalebars (`1°`, `30'`, `15"`, etc.).
pub fn format_angular_length(deg: f64) -> String {
    let a = deg.abs();
    if a >= 1.0 - 1e-6 {
        if (a - a.round()).abs() < 1e-3 {
            format!("{:.0}\u{00B0}", a.round())
        } else {
            format!("{a:.1}\u{00B0}")
        }
    } else if a >= 1.0 / 60.0 - 1e-6 {
        let arcmin = a * 60.0;
        if (arcmin - arcmin.round()).abs() < 1e-2 {
            format!("{:.0}'", arcmin.round())
        } else {
            format!("{arcmin:.1}'")
        }
    } else {
        let arcsec = a * 3600.0;
        if (arcsec - arcsec.round()).abs() < 1e-2 {
            format!("{:.0}\"", arcsec.round())
        } else {
            format!("{arcsec:.1}\"")
        }
    }
}

fn format_wcs_axis_tick(
    val_deg: f64,
    step_deg: f64,
    fmt: WcsTickFormat,
    is_lon: bool,
    is_equatorial: bool,
) -> String {
    match fmt {
        WcsTickFormat::Hms => format_ra_sexagesimal(val_deg, step_deg),
        WcsTickFormat::Dms => format_dec_sexagesimal(val_deg, step_deg),
        WcsTickFormat::DecimalDeg => format_deg_coord(val_deg, step_deg, !is_lon),
        WcsTickFormat::Auto => {
            if is_equatorial {
                if is_lon {
                    format_ra_sexagesimal(val_deg, step_deg)
                } else {
                    format_dec_sexagesimal(val_deg, step_deg)
                }
            } else {
                format_deg_coord(val_deg, step_deg, !is_lon)
            }
        }
    }
}

/// Pick a nice astronomical step in degrees for either RA (hours/min/sec) or Dec/degrees.
fn choose_astro_step_deg(span_deg: f64, is_ra: bool, target: usize) -> f64 {
    let raw = (span_deg / target.max(2) as f64).max(1e-5);
    const RA_STEPS: &[f64] = &[
        1.0 / 2400.0,
        5.0 / 2400.0,
        1.0 / 240.0,
        5.0 / 240.0,
        10.0 / 240.0,
        15.0 / 240.0,
        30.0 / 240.0,
        0.25,
        0.5,
        1.25,
        2.5,
        3.75,
        7.5,
        15.0,
        30.0,
        45.0,
        60.0,
        90.0,
    ];
    const DEG_STEPS: &[f64] = &[
        1.0 / 3600.0,
        5.0 / 3600.0,
        10.0 / 3600.0,
        15.0 / 3600.0,
        30.0 / 3600.0,
        1.0 / 60.0,
        2.0 / 60.0,
        5.0 / 60.0,
        10.0 / 60.0,
        15.0 / 60.0,
        30.0 / 60.0,
        1.0,
        2.0,
        5.0,
        10.0,
        15.0,
        30.0,
        45.0,
    ];
    let table = if is_ra { RA_STEPS } else { DEG_STEPS };
    for &s in table {
        if s >= raw * 0.85 {
            return s;
        }
    }
    table.last().copied().unwrap_or(45.0)
}

/// Compute curved celestial gridlines and spine-intersected ticks for the primary WCS frame.
pub fn compute_wcs_grid(
    wcs: &WcsSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    target_lines: usize,
) -> WcsGridOverlay {
    compute_wcs_grid_for_frame(
        wcs,
        wcs.celestial_frame(),
        x_bounds,
        y_bounds,
        invert_x,
        invert_y,
        target_lines,
        wcs.spacing_lon_deg,
        wcs.spacing_lat_deg,
        wcs.tick_values_lon_deg.as_deref(),
        wcs.tick_values_lat_deg.as_deref(),
        wcs.formatter_lon,
        wcs.formatter_lat,
    )
}

/// Compute curved celestial gridlines and spine ticks for a secondary overlay frame (`get_coords_overlay`).
pub fn compute_wcs_overlay_grid(
    wcs: &WcsSpec,
    overlay: &WcsOverlaySpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    target_lines: usize,
) -> WcsGridOverlay {
    compute_wcs_grid_for_frame(
        wcs,
        CelestialFrame::parse(&overlay.frame),
        x_bounds,
        y_bounds,
        invert_x,
        invert_y,
        target_lines,
        overlay.spacing_lon_deg,
        overlay.spacing_lat_deg,
        None,
        None,
        overlay.formatter_lon,
        overlay.formatter_lat,
    )
}

fn explicit_min_step(vals: &[f64]) -> Option<f64> {
    if vals.len() < 2 {
        return None;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let min_diff = sorted
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .filter(|&d| d > 1e-6)
        .fold(f64::INFINITY, f64::min);
    (min_diff.is_finite() && min_diff > 1e-6).then_some(min_diff)
}

#[allow(clippy::too_many_arguments)]
fn compute_wcs_grid_for_frame(
    wcs: &WcsSpec,
    target_frame: CelestialFrame,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    target_lines: usize,
    spacing_lon_deg: Option<f64>,
    spacing_lat_deg: Option<f64>,
    tick_values_lon_deg: Option<&[f64]>,
    tick_values_lat_deg: Option<&[f64]>,
    formatter_lon: WcsTickFormat,
    formatter_lat: WcsTickFormat,
) -> WcsGridOverlay {
    let x0 = x_bounds.0.min(x_bounds.1);
    let x1 = x_bounds.0.max(x_bounds.1);
    let y0 = y_bounds.0.min(y_bounds.1);
    let y1 = y_bounds.0.max(y_bounds.1);
    if !x0.is_finite()
        || !x1.is_finite()
        || !y0.is_finite()
        || !y1.is_finite()
        || x1 <= x0
        || y1 <= y0
    {
        return WcsGridOverlay::default();
    }

    let mut lons = Vec::with_capacity(81);
    let mut lats = Vec::with_capacity(81);
    for iy in 0..=8 {
        let py = y0 + (y1 - y0) * (iy as f64 / 8.0);
        for ix in 0..=8 {
            let px = x0 + (x1 - x0) * (ix as f64 / 8.0);
            if let Some((lon, lat)) = wcs.pixel_to_world_in_frame(px, py, target_frame) {
                lons.push(lon);
                lats.push(lat);
            }
        }
    }
    if lons.is_empty() || lats.is_empty() {
        return WcsGridOverlay::default();
    }

    let ref_lon = wcs
        .pixel_to_world_in_frame(0.5 * (x0 + x1), 0.5 * (y0 + y1), target_frame)
        .map(|(l, _)| l)
        .unwrap_or(lons[0]);
    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    for &l in &lons {
        let mut d = (l - ref_lon).rem_euclid(360.0);
        if d > 180.0 {
            d -= 360.0;
        }
        let u = ref_lon + d;
        lon_min = lon_min.min(u);
        lon_max = lon_max.max(u);
    }
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;
    for &b in &lats {
        lat_min = lat_min.min(b);
        lat_max = lat_max.max(b);
    }

    let lon_span = (lon_max - lon_min).clamp(1e-4, 360.0);
    let lat_span = (lat_max - lat_min).clamp(1e-4, 180.0);
    let is_eq = target_frame.is_equatorial();
    let use_ra_steps = matches!(formatter_lon, WcsTickFormat::Hms)
        || (matches!(formatter_lon, WcsTickFormat::Auto) && is_eq);
    let explicit_lons: Vec<f64> = tick_values_lon_deg
        .map(|vals| vals.iter().copied().filter(|v| v.is_finite()).collect())
        .unwrap_or_default();
    let explicit_lats: Vec<f64> = tick_values_lat_deg
        .map(|vals| {
            vals.iter()
                .copied()
                .filter(|v| v.is_finite() && v.abs() < 89.99)
                .collect()
        })
        .unwrap_or_default();
    let has_explicit_lon = !explicit_lons.is_empty();
    let has_explicit_lat = !explicit_lats.is_empty();

    let lon_step = if has_explicit_lon {
        explicit_min_step(&explicit_lons).unwrap_or_else(|| {
            spacing_lon_deg
                .filter(|s| s.is_finite() && *s > 1e-6)
                .unwrap_or_else(|| choose_astro_step_deg(lon_span, use_ra_steps, target_lines))
        })
    } else {
        spacing_lon_deg
            .filter(|s| s.is_finite() && *s > 1e-6)
            .unwrap_or_else(|| choose_astro_step_deg(lon_span, use_ra_steps, target_lines))
    };
    let lat_step = if has_explicit_lat {
        explicit_min_step(&explicit_lats).unwrap_or_else(|| {
            spacing_lat_deg
                .filter(|s| s.is_finite() && *s > 1e-6)
                .unwrap_or_else(|| choose_astro_step_deg(lat_span, false, target_lines))
        })
    } else {
        spacing_lat_deg
            .filter(|s| s.is_finite() && *s > 1e-6)
            .unwrap_or_else(|| choose_astro_step_deg(lat_span, false, target_lines))
    };

    let pad_lon = lon_step * 0.5;
    let pad_lat = lat_step * 0.5;
    let lon_values: Vec<f64> = if has_explicit_lon {
        explicit_lons
    } else {
        let lon_start = ((lon_min - pad_lon) / lon_step).floor() as i64;
        let lon_end = ((lon_max + pad_lon) / lon_step).ceil() as i64;
        (lon_start..=lon_end.min(lon_start + 32))
            .map(|k| (k as f64) * lon_step)
            .collect()
    };
    let lat_values: Vec<f64> = if has_explicit_lat {
        explicit_lats
    } else {
        let lat_start = (((lat_min - pad_lat).max(-89.99)) / lat_step).floor() as i64;
        let lat_end = (((lat_max + pad_lat).min(89.99)) / lat_step).ceil() as i64;
        (lat_start..=lat_end.min(lat_start + 32))
            .map(|k| (k as f64) * lat_step)
            .filter(|v| v.abs() < 89.99)
            .collect()
    };

    let bottom_y = if invert_y { y1 } else { y0 };
    let top_y = if invert_y { y0 } else { y1 };
    let left_x = if invert_x { x1 } else { x0 };
    let right_x = if invert_x { x0 } else { x1 };
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let margin_x = span_x * 0.05;
    let margin_y = span_y * 0.05;
    let jump_x = span_x * 0.35;
    let jump_y = span_y * 0.35;
    let is_seam_proj = matches!(
        wcs.projection,
        WcsProjection::Car
            | WcsProjection::Mer
            | WcsProjection::Cea
            | WcsProjection::Sfl
            | WcsProjection::Par
            | WcsProjection::Cyp
            | WcsProjection::Ait
            | WcsProjection::Mol
    );
    let native_phi = |lon_deg: f64, lat_deg: f64| -> f64 {
        let (nlon, nlat) =
            transform_celestial_frame(lon_deg, lat_deg, target_frame, wcs.celestial_frame());
        let (phi, _) = celestial_to_native(wcs.projection, nlon, nlat, wcs.crval);
        wrap_pi(phi)
    };

    let mut out = WcsGridOverlay::default();
    let mut lon_bottom = Vec::new();
    let mut lon_top = Vec::new();
    let mut lon_left = Vec::new();
    let mut lon_right = Vec::new();
    let mut lat_bottom = Vec::new();
    let mut lat_top = Vec::new();
    let mut lat_left = Vec::new();
    let mut lat_right = Vec::new();
    let n_samples = 48usize;

    // 1. Constant-lon meridians -> check crossings on all 4 spines (handles arbitrary PA rotations)
    let lat_trace_lo = (lat_min - lat_span * 0.15).max(-89.95);
    let lat_trace_hi = (lat_max + lat_span * 0.15).min(89.95);
    for lon_val in lon_values {
        let label = format_wcs_axis_tick(lon_val, lon_step, formatter_lon, true, is_eq);
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_samples + 1);
        let mut prev_phi: Option<f64> = None;
        for s in 0..=n_samples {
            let lat = lat_trace_lo + (lat_trace_hi - lat_trace_lo) * (s as f64 / n_samples as f64);
            if let Some((px, py)) = wcs.world_to_pixel_in_frame(lon_val, lat, target_frame)
                && px >= x0 - margin_x
                && px <= x1 + margin_x
                && py >= y0 - margin_y
                && py <= y1 + margin_y
            {
                let curr_phi = if is_seam_proj {
                    Some(native_phi(lon_val, lat))
                } else {
                    None
                };
                let jumped = if let Some(&(prev_x, prev_y)) = pts.last() {
                    let dx = (px - prev_x).abs();
                    let dy = (py - prev_y).abs();
                    let big_px_jump = dx > jump_x || dy > jump_y;
                    let phi_wrap = match (prev_phi, curr_phi) {
                        (Some(p0), Some(p1)) => {
                            (p1 - p0).abs() > PI && (dx > span_x * 0.05 || dy > span_y * 0.05)
                        }
                        _ => false,
                    };
                    big_px_jump || phi_wrap
                } else {
                    false
                };
                if jumped {
                    if pts.len() >= 2 {
                        find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lon_bottom, &label);
                        find_horizontal_crossing(&pts, top_y, x0, x1, &mut lon_top, &label);
                        find_vertical_crossing(&pts, left_x, y0, y1, &mut lon_left, &label);
                        find_vertical_crossing(&pts, right_x, y0, y1, &mut lon_right, &label);
                        out.grid_polylines.push(std::mem::take(&mut pts));
                    } else {
                        pts.clear();
                    }
                }
                pts.push((px, py));
                prev_phi = curr_phi;
            } else {
                if pts.len() >= 2 {
                    find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lon_bottom, &label);
                    find_horizontal_crossing(&pts, top_y, x0, x1, &mut lon_top, &label);
                    find_vertical_crossing(&pts, left_x, y0, y1, &mut lon_left, &label);
                    find_vertical_crossing(&pts, right_x, y0, y1, &mut lon_right, &label);
                    out.grid_polylines.push(std::mem::take(&mut pts));
                } else {
                    pts.clear();
                }
                prev_phi = None;
            }
        }
        if pts.len() >= 2 {
            find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lon_bottom, &label);
            find_horizontal_crossing(&pts, top_y, x0, x1, &mut lon_top, &label);
            find_vertical_crossing(&pts, left_x, y0, y1, &mut lon_left, &label);
            find_vertical_crossing(&pts, right_x, y0, y1, &mut lon_right, &label);
            out.grid_polylines.push(pts);
        }
    }

    // 2. Constant-lat parallels -> check crossings on all 4 spines
    let lon_trace_lo = lon_min - lon_span * 0.15;
    let lon_trace_hi = lon_max + lon_span * 0.15;
    for lat_val in lat_values {
        let label = format_wcs_axis_tick(lat_val, lat_step, formatter_lat, false, is_eq);
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_samples + 1);
        let mut prev_phi: Option<f64> = None;
        for s in 0..=n_samples {
            let lon = lon_trace_lo + (lon_trace_hi - lon_trace_lo) * (s as f64 / n_samples as f64);
            if let Some((px, py)) = wcs.world_to_pixel_in_frame(lon, lat_val, target_frame)
                && px >= x0 - margin_x
                && px <= x1 + margin_x
                && py >= y0 - margin_y
                && py <= y1 + margin_y
            {
                let curr_phi = if is_seam_proj {
                    Some(native_phi(lon, lat_val))
                } else {
                    None
                };
                let jumped = if let Some(&(prev_x, prev_y)) = pts.last() {
                    let dx = (px - prev_x).abs();
                    let dy = (py - prev_y).abs();
                    let big_px_jump = dx > jump_x || dy > jump_y;
                    let phi_wrap = match (prev_phi, curr_phi) {
                        (Some(p0), Some(p1)) => {
                            (p1 - p0).abs() > PI && (dx > span_x * 0.05 || dy > span_y * 0.05)
                        }
                        _ => false,
                    };
                    big_px_jump || phi_wrap
                } else {
                    false
                };
                if jumped {
                    if pts.len() >= 2 {
                        find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lat_bottom, &label);
                        find_horizontal_crossing(&pts, top_y, x0, x1, &mut lat_top, &label);
                        find_vertical_crossing(&pts, left_x, y0, y1, &mut lat_left, &label);
                        find_vertical_crossing(&pts, right_x, y0, y1, &mut lat_right, &label);
                        out.grid_polylines.push(std::mem::take(&mut pts));
                    } else {
                        pts.clear();
                    }
                }
                pts.push((px, py));
                prev_phi = curr_phi;
            } else {
                if pts.len() >= 2 {
                    find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lat_bottom, &label);
                    find_horizontal_crossing(&pts, top_y, x0, x1, &mut lat_top, &label);
                    find_vertical_crossing(&pts, left_x, y0, y1, &mut lat_left, &label);
                    find_vertical_crossing(&pts, right_x, y0, y1, &mut lat_right, &label);
                    out.grid_polylines.push(std::mem::take(&mut pts));
                } else {
                    pts.clear();
                }
                prev_phi = None;
            }
        }
        if pts.len() >= 2 {
            find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lat_bottom, &label);
            find_horizontal_crossing(&pts, top_y, x0, x1, &mut lat_top, &label);
            find_vertical_crossing(&pts, left_x, y0, y1, &mut lat_left, &label);
            find_vertical_crossing(&pts, right_x, y0, y1, &mut lat_right, &label);
            out.grid_polylines.push(pts);
        }
    }

    let bottom_is_lon = lon_bottom.len() + lat_left.len() >= lat_bottom.len() + lon_left.len();
    if bottom_is_lon {
        out.bottom_ticks = lon_bottom;
        out.left_ticks = lat_left;
    } else {
        out.bottom_ticks = lat_bottom;
        out.left_ticks = lon_left;
    }
    let top_is_lon = lon_top.len() + lat_right.len() >= lat_top.len() + lon_right.len();
    if top_is_lon {
        out.top_ticks = lon_top;
        out.right_ticks = lat_right;
        out.swapped_top_right = false;
    } else {
        out.top_ticks = lat_top;
        out.right_ticks = lon_right;
        out.swapped_top_right = true;
    }

    out.bottom_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    out.top_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    out.left_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    out.right_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    let bottom_gap = if (bottom_is_lon && has_explicit_lon) || (!bottom_is_lon && has_explicit_lat)
    {
        (x1 - x0) * 1e-3
    } else {
        (x1 - x0) * 0.11
    };
    let top_gap = if (top_is_lon && has_explicit_lon) || (!top_is_lon && has_explicit_lat) {
        (x1 - x0) * 1e-3
    } else {
        (x1 - x0) * 0.11
    };
    let left_gap = if (!bottom_is_lon && has_explicit_lon) || (bottom_is_lon && has_explicit_lat) {
        (y1 - y0) * 1e-3
    } else {
        (y1 - y0) * 0.09
    };
    let right_gap = if (!top_is_lon && has_explicit_lon) || (top_is_lon && has_explicit_lat) {
        (y1 - y0) * 1e-3
    } else {
        (y1 - y0) * 0.09
    };
    dedup_ticks(&mut out.bottom_ticks, bottom_gap);
    dedup_ticks(&mut out.top_ticks, top_gap);
    dedup_ticks(&mut out.left_ticks, left_gap);
    dedup_ticks(&mut out.right_ticks, right_gap);

    out
}

fn find_horizontal_crossing(
    pts: &[(f64, f64)],
    target_y: f64,
    x0: f64,
    x1: f64,
    ticks: &mut Vec<WcsSpineTick>,
    label: &str,
) {
    for w in pts.windows(2) {
        let (ax, ay) = w[0];
        let (bx, by) = w[1];
        let da = ay - target_y;
        let db = by - target_y;
        if (da <= 0.0 && db >= 0.0) || (da >= 0.0 && db <= 0.0) {
            let denom = by - ay;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((target_y - ay) / denom).clamp(0.0, 1.0)
            };
            let cx = ax + t * (bx - ax);
            if cx >= x0 && cx <= x1 {
                ticks.push(WcsSpineTick {
                    pixel_pos: cx,
                    label: label.to_string(),
                });
                return;
            }
        }
    }
}

fn find_vertical_crossing(
    pts: &[(f64, f64)],
    target_x: f64,
    y0: f64,
    y1: f64,
    ticks: &mut Vec<WcsSpineTick>,
    label: &str,
) {
    for w in pts.windows(2) {
        let (ax, ay) = w[0];
        let (bx, by) = w[1];
        let da = ax - target_x;
        let db = bx - target_x;
        if (da <= 0.0 && db >= 0.0) || (da >= 0.0 && db <= 0.0) {
            let denom = bx - ax;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((target_x - ax) / denom).clamp(0.0, 1.0)
            };
            let cy = ay + t * (by - ay);
            if cy >= y0 && cy <= y1 {
                ticks.push(WcsSpineTick {
                    pixel_pos: cy,
                    label: label.to_string(),
                });
                return;
            }
        }
    }
}

fn dedup_ticks(ticks: &mut Vec<WcsSpineTick>, min_gap: f64) {
    let mut kept: Vec<WcsSpineTick> = Vec::with_capacity(ticks.len());
    for t in ticks.drain(..) {
        if let Some(last) = kept.last()
            && (t.pixel_pos - last.pixel_pos).abs() < min_gap
        {
            continue;
        }
        kept.push(t);
    }
    *ticks = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_14_fits_projections_round_trip_and_sign_convention() {
        for proj in [
            WcsProjection::Tan,
            WcsProjection::Sin,
            WcsProjection::Arc,
            WcsProjection::Stg,
            WcsProjection::Zea,
            WcsProjection::Ncp,
            WcsProjection::Ait,
            WcsProjection::Mol,
            WcsProjection::Car,
            WcsProjection::Mer,
            WcsProjection::Cea,
            WcsProjection::Sfl,
            WcsProjection::Par,
            WcsProjection::Cyp,
        ] {
            let wcs = WcsSpec {
                projection: proj,
                crpix: [128.0, 128.0],
                crval: [180.0, 30.0],
                cd: [[-0.01, 0.002], [0.002, 0.01]],
                ..WcsSpec::default()
            };
            let (ra0, dec0) = wcs.pixel_to_world(127.0, 127.0).unwrap();
            assert!((ra0 - 180.0).abs() < 1e-8, "{proj:?}: ra0={ra0}");
            assert!((dec0 - 30.0).abs() < 1e-8, "{proj:?}: dec0={dec0}");

            for &(px, py) in &[(0.0, 0.0), (255.0, 0.0), (0.0, 255.0), (255.0, 255.0)] {
                let (ra, dec) = wcs.pixel_to_world(px, py).unwrap();
                let (rx, ry) = wcs.world_to_pixel(ra, dec).unwrap();
                assert!(
                    (rx - px).abs() < 1e-5 && (ry - py).abs() < 1e-5,
                    "{proj:?}: ({px},{py}) -> ({ra},{dec}) -> ({rx},{ry})"
                );
            }
        }
    }

    #[test]
    fn sip_polynomial_distortion_and_celestial_frame_transforms() {
        let sip = WcsSip {
            a: vec![
                vec![0.0, 0.0, 1.5e-5],
                vec![0.0, -2.0e-5, 0.0],
                vec![3.0e-5, 0.0, 0.0],
            ],
            b: vec![
                vec![0.0, 0.0, -1.8e-5],
                vec![0.0, 2.2e-5, 0.0],
                vec![-1.2e-5, 0.0, 0.0],
            ],
            ap: Vec::new(),
            bp: Vec::new(),
        };
        let wcs = WcsSpec {
            sip: Some(sip),
            ..WcsSpec::default()
        };
        for &(px, py) in &[(10.0, 20.0), (240.0, 180.0), (127.0, 127.0)] {
            let (ra, dec) = wcs.pixel_to_world(px, py).unwrap();
            let (rx, ry) = wcs.world_to_pixel(ra, dec).unwrap();
            assert!((rx - px).abs() < 1e-9 && (ry - py).abs() < 1e-9);
        }

        // Galactic center (l=0, b=0) -> ICRS (~266.405°, -28.936°)
        let (ra_gc, dec_gc) =
            transform_celestial_frame(0.0, 0.0, CelestialFrame::Galactic, CelestialFrame::Icrs);
        assert!((ra_gc - 266.405).abs() < 0.01, "ra_gc={ra_gc}");
        assert!((dec_gc - (-28.936)).abs() < 0.01, "dec_gc={dec_gc}");

        // Round-trip ICRS -> Galactic -> Ecliptic -> ICRS
        let (gl, gb) =
            transform_celestial_frame(180.0, 30.0, CelestialFrame::Icrs, CelestialFrame::Galactic);
        let (el, eb) =
            transform_celestial_frame(gl, gb, CelestialFrame::Galactic, CelestialFrame::Ecliptic);
        let (ra2, dec2) =
            transform_celestial_frame(el, eb, CelestialFrame::Ecliptic, CelestialFrame::Icrs);
        assert!((ra2 - 180.0).abs() < 1e-9 && (dec2 - 30.0).abs() < 1e-9);
    }

    #[test]
    fn wcs_overlay_grid_and_angular_scale_formatting() {
        let wcs = WcsSpec::default();
        let overlay = WcsOverlaySpec {
            frame: "GALACTIC".to_string(),
            show_grid: true,
            grid_color_hex: Some("#00FFFF".to_string()),
            grid_alpha: 0.7,
            grid_linestyle: ":".to_string(),
            grid_linewidth: 0.6,
            spacing_lon_deg: None,
            spacing_lat_deg: None,
            formatter_lon: WcsTickFormat::Auto,
            formatter_lat: WcsTickFormat::Auto,
            show_top_ticks: true,
            show_right_ticks: true,
            label_lon: Some("Galactic l".to_string()),
            label_lat: Some("Galactic b".to_string()),
        };
        let og = compute_wcs_overlay_grid(
            &wcs,
            &overlay,
            (-0.5, 255.5),
            (-0.5, 255.5),
            false,
            false,
            4,
        );
        assert!(!og.grid_polylines.is_empty());
        assert!(!og.top_ticks.is_empty() || !og.right_ticks.is_empty());

        assert_eq!(format_angular_length(1.0), "1°");
        assert_eq!(format_angular_length(0.5), "30'");
        assert_eq!(format_angular_length(15.0 / 3600.0), "15\"");
    }

    #[test]
    fn ncp_pixel_to_world_handles_delta_alpha_pm90_without_division_by_zero() {
        for &(crval, target_lon, target_lat) in &[
            ([100.0, 45.0], 190.0, 30.0),
            ([100.0, 45.0], 10.0, 30.0),
            ([200.0, -50.0], 290.0, -25.0),
            ([200.0, -50.0], 110.0, -25.0),
        ] {
            let (xi, eta) = ncp_world_to_plane(target_lon, target_lat, crval).unwrap();
            let (ra, dec) = ncp_pixel_to_world(xi, eta, crval).unwrap();
            let dra = ((ra - target_lon + 540.0).rem_euclid(360.0)) - 180.0;
            assert!(
                dra.abs() < 1e-9 && (dec - target_lat).abs() < 1e-9,
                "crval={crval:?} target=({target_lon}, {target_lat}) got=({ra}, {dec})"
            );
        }
    }

    #[test]
    fn sip_inverse_rejects_uninvertible_divergence_and_damps_steep_distortion() {
        // u_undist = u + 0.01 * u^2 has global minimum -25 at u = -50 -> target -100 has NO real root
        let uninvertible = WcsSip {
            a: vec![vec![0.0], vec![0.0], vec![0.01]],
            b: vec![vec![0.0]],
            ap: Vec::new(),
            bp: Vec::new(),
        };
        let (u_bad, v_bad) = uninvertible.inverse(-100.0, 0.0);
        assert!(u_bad.is_nan() && v_bad.is_nan());

        // Inside the valid domain, inverse converges accurately to < 1e-9 px
        let (u_fwd, v_fwd) = uninvertible.forward(15.0, -3.0);
        let (u_inv, v_inv) = uninvertible.inverse(u_fwd, v_fwd);
        assert!((u_inv - 15.0).abs() < 1e-9 && (v_inv - (-3.0)).abs() < 1e-9);
    }

    #[test]
    fn all_sky_wcs_grid_splits_seam_jumps_without_streaking() {
        for proj in [
            WcsProjection::Ait,
            WcsProjection::Mol,
            WcsProjection::Car,
            WcsProjection::Sfl,
        ] {
            let wcs = WcsSpec {
                projection: proj,
                crpix: [180.5, 90.5],
                crval: [0.0, 0.0],
                cd: [[-1.0, 0.0], [0.0, 1.0]],
                ..WcsSpec::default()
            };
            let grid = compute_wcs_grid(&wcs, (0.0, 360.0), (0.0, 180.0), false, false, 6);
            assert!(!grid.grid_polylines.is_empty(), "{proj:?} had empty grid");
            for poly in &grid.grid_polylines {
                for seg in poly.windows(2) {
                    let dx = (seg[1].0 - seg[0].0).abs();
                    let dy = (seg[1].1 - seg[0].1).abs();
                    assert!(
                        dx <= 360.0 * 0.35 && dy <= 180.0 * 0.35,
                        "{proj:?} streaked across seam: {:?} -> {:?}",
                        seg[0],
                        seg[1]
                    );
                }
            }
        }
    }

    #[test]
    fn explicit_tick_values_and_ticklabel_position_roundtrip() {
        let wcs = WcsSpec {
            projection: WcsProjection::Tan,
            crpix: [128.0, 128.0],
            crval: [180.0, 30.0],
            cd: [[-0.01, 0.0], [0.0, 0.01]],
            tick_values_lon_deg: Some(vec![179.5, 180.0, 180.5]),
            tick_values_lat_deg: Some(vec![29.5, 30.0, 30.5]),
            ticklabel_position_lon: Some("bt".to_string()),
            ticklabel_position_lat: Some("lr".to_string()),
            ..WcsSpec::default()
        };

        let grid = compute_wcs_grid(&wcs, (-0.5, 255.5), (-0.5, 255.5), false, false, 6);
        assert_eq!(grid.bottom_ticks.len(), 3);
        assert_eq!(grid.left_ticks.len(), 3);

        // Verify each bottom tick crosses the bottom spine (y = -0.5) at the requested RA
        let mut expected_lons = vec![179.5, 180.0, 180.5];
        expected_lons.sort_by(f64::total_cmp);
        let mut got_lons: Vec<f64> = grid
            .bottom_ticks
            .iter()
            .map(|t| wcs.pixel_to_world(t.pixel_pos, -0.5).unwrap().0)
            .collect();
        got_lons.sort_by(f64::total_cmp);
        for (got, exp) in got_lons.iter().zip(&expected_lons) {
            assert!(
                (got - exp).abs() < 1e-3,
                "expected lon crossing {exp}, got {got}"
            );
        }

        // Verify each left tick crosses the left spine (x = -0.5) at the requested Dec
        let mut expected_lats = vec![29.5, 30.0, 30.5];
        expected_lats.sort_by(f64::total_cmp);
        let mut got_lats: Vec<f64> = grid
            .left_ticks
            .iter()
            .map(|t| wcs.pixel_to_world(-0.5, t.pixel_pos).unwrap().1)
            .collect();
        got_lats.sort_by(f64::total_cmp);
        for (got, exp) in got_lats.iter().zip(&expected_lats) {
            assert!(
                (got - exp).abs() < 1e-3,
                "expected lat crossing {exp}, got {got}"
            );
        }

        // Serde roundtrip with explicit fields + backwards-compatible defaults when omitted
        let val = test_serde::to_val(&wcs);
        let parsed: WcsSpec = test_serde::from_val(val.clone());
        assert_eq!(parsed, wcs);

        // Simulate older serialized payload missing the 4 new fields
        let compat_val = match val {
            test_serde::Val::Map(entries) => test_serde::Val::Map(
                entries
                    .into_iter()
                    .filter(|(k, _)| {
                        !matches!(
                            k.as_str(),
                            "tick_values_lon_deg"
                                | "tick_values_lat_deg"
                                | "ticklabel_position_lon"
                                | "ticklabel_position_lat"
                        )
                    })
                    .collect(),
            ),
            other => other,
        };
        let compat: WcsSpec = test_serde::from_val(compat_val);
        assert_eq!(compat.tick_values_lon_deg, None);
        assert_eq!(compat.tick_values_lat_deg, None);
        assert_eq!(compat.ticklabel_position_lon, None);
        assert_eq!(compat.ticklabel_position_lat, None);
        assert_eq!(compat.crpix, wcs.crpix);
        assert_eq!(compat.crval, wcs.crval);
        assert_eq!(compat.cd, wcs.cd);
    }

    mod test_serde {
        use serde::de::value::{Error as DeError, MapDeserializer, SeqDeserializer};
        use serde::de::{DeserializeOwned, IntoDeserializer};
        use serde::ser::{self, Serialize};

        #[derive(Debug, Clone)]
        pub enum Val {
            Bool(bool),
            F32(f32),
            F64(f64),
            Str(String),
            None,
            Some(Box<Val>),
            Seq(Vec<Val>),
            Map(Vec<(String, Val)>),
        }

        pub fn to_val<T: Serialize>(v: &T) -> Val {
            v.serialize(ValSer).expect("serialize to test Val")
        }

        pub fn from_val<T: DeserializeOwned>(v: Val) -> T {
            T::deserialize(v).expect("deserialize from test Val")
        }

        struct ValSer;

        struct SeqSer(Vec<Val>);
        impl ser::SerializeSeq for SeqSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
                self.0.push(v.serialize(ValSer)?);
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Seq(self.0))
            }
        }
        impl ser::SerializeTuple for SeqSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
                self.0.push(v.serialize(ValSer)?);
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Seq(self.0))
            }
        }
        impl ser::SerializeTupleStruct for SeqSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
                self.0.push(v.serialize(ValSer)?);
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Seq(self.0))
            }
        }
        impl ser::SerializeTupleVariant for SeqSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
                self.0.push(v.serialize(ValSer)?);
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Seq(self.0))
            }
        }

        struct StructSer(Vec<(String, Val)>);
        impl ser::SerializeStruct for StructSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                v: &T,
            ) -> Result<(), DeError> {
                self.0.push((key.to_string(), v.serialize(ValSer)?));
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Map(self.0))
            }
        }
        impl ser::SerializeMap for StructSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), DeError> {
                if let Val::Str(s) = key.serialize(ValSer)? {
                    self.0.push((s, Val::None));
                }
                Ok(())
            }
            fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), DeError> {
                if let Some(last) = self.0.last_mut() {
                    last.1 = v.serialize(ValSer)?;
                }
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Map(self.0))
            }
        }
        impl ser::SerializeStructVariant for StructSer {
            type Ok = Val;
            type Error = DeError;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                v: &T,
            ) -> Result<(), DeError> {
                self.0.push((key.to_string(), v.serialize(ValSer)?));
                Ok(())
            }
            fn end(self) -> Result<Val, DeError> {
                Ok(Val::Map(self.0))
            }
        }

        impl serde::Serializer for ValSer {
            type Ok = Val;
            type Error = DeError;
            type SerializeSeq = SeqSer;
            type SerializeTuple = SeqSer;
            type SerializeTupleStruct = SeqSer;
            type SerializeTupleVariant = SeqSer;
            type SerializeMap = StructSer;
            type SerializeStruct = StructSer;
            type SerializeStructVariant = StructSer;

            fn serialize_bool(self, v: bool) -> Result<Val, DeError> {
                Ok(Val::Bool(v))
            }
            fn serialize_i8(self, v: i8) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_i16(self, v: i16) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_i32(self, v: i32) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_i64(self, v: i64) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_u8(self, v: u8) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_u16(self, v: u16) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_u32(self, v: u32) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_u64(self, v: u64) -> Result<Val, DeError> {
                Ok(Val::F64(v as f64))
            }
            fn serialize_f32(self, v: f32) -> Result<Val, DeError> {
                Ok(Val::F32(v))
            }
            fn serialize_f64(self, v: f64) -> Result<Val, DeError> {
                Ok(Val::F64(v))
            }
            fn serialize_char(self, v: char) -> Result<Val, DeError> {
                Ok(Val::Str(v.to_string()))
            }
            fn serialize_str(self, v: &str) -> Result<Val, DeError> {
                Ok(Val::Str(v.to_string()))
            }
            fn serialize_bytes(self, _v: &[u8]) -> Result<Val, DeError> {
                Ok(Val::None)
            }
            fn serialize_none(self) -> Result<Val, DeError> {
                Ok(Val::None)
            }
            fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<Val, DeError> {
                Ok(Val::Some(Box::new(v.serialize(ValSer)?)))
            }
            fn serialize_unit(self) -> Result<Val, DeError> {
                Ok(Val::None)
            }
            fn serialize_unit_struct(self, _name: &'static str) -> Result<Val, DeError> {
                Ok(Val::None)
            }
            fn serialize_unit_variant(
                self,
                _name: &'static str,
                _idx: u32,
                variant: &'static str,
            ) -> Result<Val, DeError> {
                Ok(Val::Str(variant.to_string()))
            }
            fn serialize_newtype_struct<T: ?Sized + Serialize>(
                self,
                _name: &'static str,
                v: &T,
            ) -> Result<Val, DeError> {
                v.serialize(ValSer)
            }
            fn serialize_newtype_variant<T: ?Sized + Serialize>(
                self,
                _name: &'static str,
                _idx: u32,
                _variant: &'static str,
                v: &T,
            ) -> Result<Val, DeError> {
                v.serialize(ValSer)
            }
            fn serialize_seq(self, len: Option<usize>) -> Result<SeqSer, DeError> {
                Ok(SeqSer(Vec::with_capacity(len.unwrap_or(0))))
            }
            fn serialize_tuple(self, len: usize) -> Result<SeqSer, DeError> {
                Ok(SeqSer(Vec::with_capacity(len)))
            }
            fn serialize_tuple_struct(
                self,
                _name: &'static str,
                len: usize,
            ) -> Result<SeqSer, DeError> {
                Ok(SeqSer(Vec::with_capacity(len)))
            }
            fn serialize_tuple_variant(
                self,
                _name: &'static str,
                _idx: u32,
                _variant: &'static str,
                len: usize,
            ) -> Result<SeqSer, DeError> {
                Ok(SeqSer(Vec::with_capacity(len)))
            }
            fn serialize_map(self, len: Option<usize>) -> Result<StructSer, DeError> {
                Ok(StructSer(Vec::with_capacity(len.unwrap_or(0))))
            }
            fn serialize_struct(
                self,
                _name: &'static str,
                len: usize,
            ) -> Result<StructSer, DeError> {
                Ok(StructSer(Vec::with_capacity(len)))
            }
            fn serialize_struct_variant(
                self,
                _name: &'static str,
                _idx: u32,
                _variant: &'static str,
                len: usize,
            ) -> Result<StructSer, DeError> {
                Ok(StructSer(Vec::with_capacity(len)))
            }
        }

        impl<'de> IntoDeserializer<'de, DeError> for Val {
            type Deserializer = Self;
            fn into_deserializer(self) -> Self {
                self
            }
        }

        impl<'de> serde::Deserializer<'de> for Val {
            type Error = DeError;

            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                v: V,
            ) -> Result<V::Value, DeError> {
                match self {
                    Val::Bool(b) => v.visit_bool(b),
                    Val::F32(x) => v.visit_f32(x),
                    Val::F64(x) => v.visit_f64(x),
                    Val::Str(s) => v.visit_string(s),
                    Val::None => v.visit_none(),
                    Val::Some(inner) => v.visit_some(*inner),
                    Val::Seq(seq) => v.visit_seq(SeqDeserializer::new(seq.into_iter())),
                    Val::Map(entries) => v.visit_map(MapDeserializer::new(entries.into_iter())),
                }
            }

            fn deserialize_option<V: serde::de::Visitor<'de>>(
                self,
                v: V,
            ) -> Result<V::Value, DeError> {
                match self {
                    Val::None => v.visit_none(),
                    Val::Some(inner) => v.visit_some(*inner),
                    other => v.visit_some(other),
                }
            }

            fn deserialize_enum<V: serde::de::Visitor<'de>>(
                self,
                _name: &'static str,
                _variants: &'static [&'static str],
                v: V,
            ) -> Result<V::Value, DeError> {
                match self {
                    Val::Str(s) => v.visit_enum(s.into_deserializer()),
                    other => other.deserialize_any(v),
                }
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
                unit unit_struct newtype_struct seq tuple tuple_struct map struct identifier
                ignored_any
            }
        }
    }
}
