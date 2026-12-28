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
