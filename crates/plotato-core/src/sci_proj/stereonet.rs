//! Lower-hemisphere stereonets (Wulff equal-angle and Schmidt equal-area) and
//! cubic inverse pole figure (IPF) triangles in pure Rust.
//!
//! All plotting primitives emit standard [`SeriesSpec`], [`PatchSpec`], and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst,
//! and interactive HTML render identically:
//! - [`project_plunge_trend`] - Lower-hemisphere Wulff (stereographic) and Schmidt
//!   (Lambert azimuthal equal-area) projection of a lineation or axis `(trend, plunge)`.
//! - [`project_strike_dip_plane`] - Great-circle trace of a planar feature using the
//!   right-hand rule (`dip direction = strike + 90 deg`).
//! - [`pole_to_plane`] - Normal pole `(trend, plunge)` orthogonal to a plane `(strike, dip)`.
//! - [`small_circle`] - Conical small-circle arcs around an axis, split cleanly at
//!   the primitive circle with antipodal lower-hemisphere wrapping.
//! - [`apply_stereonet_grid`] - Unit-circle primitive, N/E/S/W cardinal ticks and
//!   labels, great-circle meridians, small-circle parallels, equal aspect, and hidden
//!   Cartesian spines.
//! - [`apply_stereonet_planes`] & [`apply_stereonet_poles`] - Great-circle traces and
//!   pole/lineation scatter markers.
//! - [`apply_ipf_triangle`] - Cubic `[001]-[101]-[111]` inverse pole figure triangle
//!   with symmetry-reduced crystal direction projections and optional EBSD RGB coloring.

use super::{
    ScatterStyle, StrokeSpec, configure_hidden_cartesian_axes, fmt_compact_num, make_annotation,
    non_neg_or, outward_align, positive_or, push_line, push_points_line, push_scatter,
    sample_circle, sanitize_alpha, theme_color,
};
use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const EPS: f64 = 1e-12;

/// Projection convention for lower-hemisphere stereonets and inverse pole figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StereonetKind {
    /// Equal-angle stereographic projection (Wulff net): `r = tan((90 deg - plunge) / 2)`.
    Wulff,
    /// Lambert azimuthal equal-area projection (Schmidt net): `r = sqrt(2) * sin((90 deg - plunge) / 2)`.
    #[default]
    Schmidt,
}

impl StereonetKind {
    /// Parse a stereonet projection name from a human-friendly string.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "wulff" | "equal-angle" | "equal_angle" | "equalangle" | "stereographic" | "stereo" => {
                Ok(Self::Wulff)
            }
            "schmidt" | "equal-area" | "equal_area" | "equalarea" | "lambert" => Ok(Self::Schmidt),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid stereonet kind {other:?}; expected 'wulff' (equal-angle) or 'schmidt' (equal-area)"
            ))),
        }
    }
}

/// Configuration for [`apply_stereonet_grid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereonetConfig {
    /// Projection type: [`StereonetKind::Wulff`] or [`StereonetKind::Schmidt`].
    pub kind: StereonetKind,
    /// Angular spacing in degrees between interior meridians and parallels (default `10.0`).
    pub grid_spacing_deg: f64,
    /// Optional major gridline interval in degrees drawn with slightly stronger contrast (default `Some(30.0)`).
    pub major_spacing_deg: Option<f64>,
    /// Whether to draw the interior meridian and parallel stereonet mesh (default `true`).
    pub show_grid: bool,
    /// Whether to draw N/E/S/W cardinal ticks and labels around the primitive circle (default `true`).
    pub show_cardinals: bool,
    /// Whether to draw degree azimuth ticks around the primitive circle (default `false`).
    pub show_azimuth_ticks: bool,
    /// Angular spacing in degrees for perimeter azimuth ticks when `show_azimuth_ticks` is enabled (default `30.0`).
    pub azimuth_tick_spacing_deg: f64,
    /// Number of sample points along each curved meridian or parallel (default `121`).
    pub n_pts: usize,
    /// Optional custom color for the primitive circle and cardinal ticks.
    pub primitive_color: Option<Color>,
    /// Line width in pt for the primitive unit circle (default `1.35`).
    pub primitive_linewidth: f64,
    /// Optional custom color for the interior stereonet gridlines.
    pub grid_color: Option<Color>,
    /// Line width in pt for minor gridlines (default `0.45`).
    pub grid_linewidth: f64,
    /// Opacity `[0.0, 1.0]` for minor gridlines (default `0.34`).
    pub grid_alpha: f32,
    /// Opacity `[0.0, 1.0]` for major gridlines and N-S/E-W axes (default `0.56`).
    pub major_grid_alpha: f32,
    /// Font size in pt for cardinal N/E/S/W labels (default `10.0`).
    pub cardinal_fontsize: f64,
    /// Optional background fill color inside the primitive unit circle.
    pub facecolor: Option<Color>,
    /// Base z-order for stereonet grid primitives (default `2`).
    pub zorder: i32,
}

impl Default for StereonetConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Schmidt,
            grid_spacing_deg: 10.0,
            major_spacing_deg: Some(30.0),
            show_grid: true,
            show_cardinals: true,
            show_azimuth_ticks: false,
            azimuth_tick_spacing_deg: 30.0,
            n_pts: 121,
            primitive_color: None,
            primitive_linewidth: 1.35,
            grid_color: None,
            grid_linewidth: 0.45,
            grid_alpha: 0.34,
            major_grid_alpha: 0.56,
            cardinal_fontsize: 10.0,
            facecolor: None,
            zorder: 2,
        }
    }
}

/// Configuration for [`apply_stereonet_planes`] and [`apply_stereonet_small_circle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereonetPlanesConfig {
    /// Projection type matching the stereonet grid.
    pub kind: StereonetKind,
    /// Number of sample points along each great circle trace (default `121`).
    pub n_pts: usize,
    /// Explicit stroke color; when `None`, resolves from the axes or theme color cycle.
    pub color: Option<Color>,
    /// When `true` and `color` is `None`, cycle colors across individual planes (default `false`).
    pub cycle_colors: bool,
    /// Line width in pt (default `1.35`).
    pub linewidth: f64,
    /// Line dash style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Stroke opacity in `[0.0, 1.0]` (default `0.92`).
    pub alpha: f32,
    /// Optional legend label (attached once to the first emitted curve).
    pub label: Option<String>,
    /// If `true`, also plot the normal pole of each plane as a scatter marker (default `false`).
    pub show_poles: bool,
    /// Marker shape used when `show_poles` is `true` (default [`MarkerShape::Circle`]).
    pub pole_marker: MarkerShape,
    /// Marker area in pt^2 used when `show_poles` is `true` (default `30.0`).
    pub pole_markersize: f64,
    /// Base z-order for emitted plane curves (default `8`).
    pub zorder: i32,
}

impl Default for StereonetPlanesConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Schmidt,
            n_pts: 121,
            color: None,
            cycle_colors: false,
            linewidth: 1.35,
            linestyle: LineStyle::Solid,
            alpha: 0.92,
            label: None,
            show_poles: false,
            pole_marker: MarkerShape::Circle,
            pole_markersize: 30.0,
            zorder: 8,
        }
    }
}

/// Configuration for [`apply_stereonet_poles`] and [`apply_stereonet_plane_poles`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereonetPolesConfig {
    /// Projection type matching the stereonet grid.
    pub kind: StereonetKind,
    /// Marker fill color; when `None`, resolves from the axes or theme color cycle.
    pub color: Option<Color>,
    /// Optional scalar values for colormap-encoded pole colors.
    pub c_values: Option<Vec<f64>>,
    /// Optional colormap name when `c_values` is provided.
    pub colormap: Option<String>,
    /// Optional lower color-scale bound for `c_values`.
    pub vmin: Option<f64>,
    /// Optional upper color-scale bound for `c_values`.
    pub vmax: Option<f64>,
    /// Marker shape (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Marker area in pt^2 (default `36.0`).
    pub markersize: f64,
    /// Optional marker outline color.
    pub edgecolor: Option<Color>,
    /// Marker outline width in pt (default `0.75`).
    pub edgewidth: f64,
    /// Marker opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the pole series.
    pub label: Option<String>,
    /// Optional per-point text annotations paired by index with the input poles.
    pub point_labels: Option<Vec<String>>,
    /// Font size in pt for `point_labels` (default `8.0`).
    pub label_fontsize: f64,
    /// Base z-order for emitted pole markers (default `10`).
    pub zorder: i32,
}

impl Default for StereonetPolesConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Schmidt,
            color: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            markersize: 36.0,
            edgecolor: None,
            edgewidth: 0.75,
            alpha: 0.95,
            label: None,
            point_labels: None,
            label_fontsize: 8.0,
            zorder: 10,
        }
    }
}

/// Configuration for [`apply_ipf_triangle`] (cubic `[001]-[101]-[111]` inverse pole figure).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpfTriangleConfig {
    /// Projection type (default [`StereonetKind::Wulff`], standard in crystallography).
    pub kind: StereonetKind,
    /// Whether to draw the interior polar and azimuthal crystallographic grid (default `true`).
    pub show_grid: bool,
    /// Angular grid spacing in degrees inside the fundamental triangle (default `15.0`).
    pub grid_spacing_deg: f64,
    /// Whether to draw vertex labels (`[001]`, `[101]`, `[111]`) (default `true`).
    pub show_vertex_labels: bool,
    /// Label for the `[001]` bottom-left vertex (default `"[001]"`).
    pub label_001: String,
    /// Label for the `[101]` bottom-right vertex (default `"[101]"`).
    pub label_101: String,
    /// Label for the `[111]` top-right vertex (default `"[111]"`).
    pub label_111: String,
    /// Number of sample points along the curved `[101]-[111]` zone boundary (default `96`).
    pub n_arc_pts: usize,
    /// Optional border color for the triangle frame.
    pub edge_color: Option<Color>,
    /// Line width in pt for the triangle border (default `1.35`).
    pub edge_linewidth: f64,
    /// Optional color for interior gridlines.
    pub grid_color: Option<Color>,
    /// Opacity `[0.0, 1.0]` for interior gridlines (default `0.34`).
    pub grid_alpha: f32,
    /// Optional background fill color inside the fundamental triangle.
    pub facecolor: Option<Color>,
    /// Font size in pt for vertex labels (default `10.0`).
    pub vertex_fontsize: f64,
    /// If `true` and `color` is `None`, color each crystal direction by the standard cubic EBSD IPF RGB key (default `true`).
    pub color_by_ipf: bool,
    /// Explicit uniform marker color for projected directions (overrides `color_by_ipf` when `Some`).
    pub color: Option<Color>,
    /// Marker shape for projected crystal directions (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Marker area in pt^2 for projected crystal directions (default `38.0`).
    pub markersize: f64,
    /// Optional marker outline color.
    pub edgecolor: Option<Color>,
    /// Marker outline width in pt (default `0.75`).
    pub edgewidth: f64,
    /// Marker opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the projected crystal directions.
    pub label: Option<String>,
    /// Optional per-direction text labels paired by index with `directions`.
    pub direction_labels: Option<Vec<String>>,
    /// Font size in pt for `direction_labels` (default `8.0`).
    pub label_fontsize: f64,
    /// Base z-order for the IPF triangle frame (default `4`).
    pub zorder: i32,
}

impl Default for IpfTriangleConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Wulff,
            show_grid: true,
            grid_spacing_deg: 15.0,
            show_vertex_labels: true,
            label_001: "[001]".to_string(),
            label_101: "[101]".to_string(),
            label_111: "[111]".to_string(),
            n_arc_pts: 96,
            edge_color: None,
            edge_linewidth: 1.35,
            grid_color: None,
            grid_alpha: 0.34,
            facecolor: None,
            vertex_fontsize: 10.0,
            color_by_ipf: true,
            color: None,
            marker: MarkerShape::Circle,
            markersize: 38.0,
            edgecolor: None,
            edgewidth: 0.75,
            alpha: 0.95,
            label: None,
            direction_labels: None,
            label_fontsize: 8.0,
            zorder: 4,
        }
    }
}

// ============================================================================
// Core geometry and projection math
// ============================================================================

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-15 { 0.0 } else { v }
}

/// Convert a `(trend_deg, plunge_deg)` lineation into a lower-hemisphere unit vector
/// `[east, north, down]` with `down >= 0`.
///
/// Upper-hemisphere inputs (`down < 0`) are antipodally reflected into the lower
/// hemisphere so undirected axes map smoothly onto the stereonet.
/// Returns `[NaN, NaN, NaN]` when either input is non-finite.
#[inline]
pub fn plunge_trend_to_unit_vec(trend_deg: f64, plunge_deg: f64) -> [f64; 3] {
    if !trend_deg.is_finite() || !plunge_deg.is_finite() {
        return [f64::NAN, f64::NAN, f64::NAN];
    }
    let tr = trend_deg.to_radians();
    let pl = plunge_deg.to_radians();
    let (sin_pl, cos_pl) = pl.sin_cos();
    let (sin_tr, cos_tr) = tr.sin_cos();
    let mut e = cos_pl * sin_tr;
    let mut n = cos_pl * cos_tr;
    let mut d = sin_pl;
    if d < 0.0 {
        e = -e;
        n = -n;
        d = -d;
    }
    [clean_zero(e), clean_zero(n), clean_zero(d)]
}

/// Normalize a 3D vector using max-component scaling so extreme magnitudes
/// (e.g. `1e200` or `1e-200`) never overflow or underflow `f64` squaring.
#[inline]
fn normalize_vec3(v: [f64; 3]) -> Option<[f64; 3]> {
    let [x, y, z] = v;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let max_abs = x.abs().max(y.abs()).max(z.abs());
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let sx = x / max_abs;
    let sy = y / max_abs;
    let sz = z / max_abs;
    let norm = (sx * sx + sy * sy + sz * sz).sqrt();
    if !norm.is_finite() || norm <= EPS {
        return None;
    }
    Some([sx / norm, sy / norm, sz / norm])
}

/// Project a lower-hemisphere unit vector `[east, north, down]` (`down >= 0`) onto
/// the 2D unit disk (`+x = East`, `+y = North`).
#[inline]
fn project_lower_hemisphere_unit(u: [f64; 3], kind: StereonetKind) -> [f64; 2] {
    let Some([mut e, mut n, mut d]) = normalize_vec3(u) else {
        return [f64::NAN, f64::NAN];
    };
    if d < 0.0 {
        e = -e;
        n = -n;
        d = -d;
    }
    let denom = match kind {
        StereonetKind::Wulff => 1.0 + d,
        StereonetKind::Schmidt => (1.0 + d).sqrt(),
    };
    [clean_zero(e / denom), clean_zero(n / denom)]
}

/// Project a lineation `(trend_deg, plunge_deg)` onto the lower-hemisphere unit disk.
///
/// - `trend_deg`: azimuth clockwise from North (`0 = N`, `90 = E`, `180 = S`, `270 = W`).
/// - `plunge_deg`: inclination downward from horizontal (`0 = primitive circle`, `90 = center`).
/// - Output `[x, y]` uses `+x = East`, `+y = North`, with `x^2 + y^2 <= 1`.
/// - Returns `[NaN, NaN]` for non-finite inputs.
pub fn project_plunge_trend(trend_deg: f64, plunge_deg: f64, kind: StereonetKind) -> [f64; 2] {
    let u = plunge_trend_to_unit_vec(trend_deg, plunge_deg);
    if !u[0].is_finite() {
        return [f64::NAN, f64::NAN];
    }
    project_lower_hemisphere_unit(u, kind)
}

/// Normalize `(strike_deg, dip_deg)` under the right-hand rule into
/// `strike in [0, 360)` and `dip in [0, 90]`.
#[inline]
fn normalize_strike_dip(strike_deg: f64, dip_deg: f64) -> (f64, f64) {
    let mut s = strike_deg.rem_euclid(360.0);
    let mut d = dip_deg.rem_euclid(360.0);
    if d > 180.0 {
        d -= 360.0;
    }
    if d < 0.0 {
        d = -d;
        s = (s + 180.0).rem_euclid(360.0);
    }
    if d > 90.0 {
        d = 180.0 - d;
        s = (s + 180.0).rem_euclid(360.0);
    }
    (clean_zero(s.rem_euclid(360.0)), clean_zero(d))
}

/// Compute the lower-hemisphere great-circle trace of a plane given by `(strike_deg, dip_deg)`
/// using the right-hand rule (`dip direction = strike + 90 deg`).
///
/// Samples `n_pts` evenly spaced rake angles in `[0, pi]` from the strike azimuth through
/// the true-dip vector to `strike + 180 deg` (or the full `[0, 2*pi]` primitive circle for
/// a horizontal plane with `dip == 0 deg`). Returns an empty vector if inputs are
/// non-finite or `n_pts == 0`.
pub fn project_strike_dip_plane(
    strike_deg: f64,
    dip_deg: f64,
    kind: StereonetKind,
    n_pts: usize,
) -> Vec<[f64; 2]> {
    if !strike_deg.is_finite() || !dip_deg.is_finite() || n_pts == 0 {
        return Vec::new();
    }
    let (s_deg, d_deg) = normalize_strike_dip(strike_deg, dip_deg);
    let s = s_deg.to_radians();
    let d = d_deg.to_radians();
    let (sin_s, cos_s) = s.sin_cos();
    let (sin_d, cos_d) = d.sin_cos();

    // Orthonormal basis of the plane in [East, North, Down]:
    // strike unit vector along `strike_deg`, dip vector plunging `dip_deg` along `strike_deg + 90 deg`.
    let strike_vec = [sin_s, cos_s, 0.0];
    let dip_vec = [cos_d * cos_s, -cos_d * sin_s, sin_d];

    if n_pts == 1 {
        return vec![project_lower_hemisphere_unit(dip_vec, kind)];
    }

    let sweep = if d_deg <= EPS { TAU } else { PI };
    let mut pts = Vec::with_capacity(n_pts);
    let denom = (n_pts - 1) as f64;
    for i in 0..n_pts {
        let rake = sweep * (i as f64) / denom;
        let (sin_r, cos_r) = rake.sin_cos();
        let u = [
            cos_r * strike_vec[0] + sin_r * dip_vec[0],
            cos_r * strike_vec[1] + sin_r * dip_vec[1],
            (cos_r * strike_vec[2] + sin_r * dip_vec[2]).max(0.0),
        ];
        pts.push(project_lower_hemisphere_unit(u, kind));
    }
    pts
}

/// Compute the lower-hemisphere normal pole `(trend_deg, plunge_deg)` to a plane specified
/// by right-hand-rule `(strike_deg, dip_deg)`.
///
/// The pole points opposite the dip direction (`trend = (strike + 270 deg) mod 360 deg`)
/// with `plunge = 90 deg - dip`. Returns `(NaN, NaN)` for non-finite inputs.
pub fn pole_to_plane(strike_deg: f64, dip_deg: f64) -> (f64, f64) {
    if !strike_deg.is_finite() || !dip_deg.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let (s_deg, d_deg) = normalize_strike_dip(strike_deg, dip_deg);
    let trend = clean_zero((s_deg + 270.0).rem_euclid(360.0));
    let plunge = clean_zero((90.0 - d_deg).clamp(0.0, 90.0));
    (trend, plunge)
}

/// Compute lower-hemisphere projected polyline segment(s) for a conical small circle
/// centered on axis `(trend_deg, plunge_deg)` with angular radius `half_angle_deg`.
///
/// - When the entire cone lies inside the lower hemisphere (`half_angle <= plunge`),
///   returns a single closed polyline (`1` segment).
/// - When the cone crosses the primitive circle (`plunge < half_angle < 90 deg`), splits
///   analytically at the equator (`down = 0`) and antipodally wraps the upper-hemisphere
///   cap onto the lower hemisphere, returning up to `2` open arcs without chord jumps.
/// - When `half_angle == 90 deg`, returns the single lower-hemisphere great circle (`1` segment).
/// - Returns an empty vector when inputs are non-finite or `n_pts == 0`.
pub fn small_circle(
    trend_deg: f64,
    plunge_deg: f64,
    half_angle_deg: f64,
    kind: StereonetKind,
    n_pts: usize,
) -> Vec<Vec<[f64; 2]>> {
    if !trend_deg.is_finite()
        || !plunge_deg.is_finite()
        || !half_angle_deg.is_finite()
        || n_pts == 0
    {
        return Vec::new();
    }

    // Normalize cone half-angle into [0, 90] degrees (undirected axis cone).
    let mut ha_deg = half_angle_deg.abs().rem_euclid(180.0);
    if ha_deg > 90.0 {
        ha_deg = 180.0 - ha_deg;
    }

    // Convert axis to lower-hemisphere unit vector and canonical (trend, plunge).
    let c = plunge_trend_to_unit_vec(trend_deg, plunge_deg);
    if ha_deg <= 1e-9 {
        return vec![vec![project_lower_hemisphere_unit(c, kind)]];
    }

    let sin_phi = c[2].clamp(0.0, 1.0);
    let cos_phi = c[0].hypot(c[1]);
    let phi = sin_phi.atan2(cos_phi); // in [0, pi/2], accurate even near plunge -> 90 deg
    let theta = ha_deg.to_radians(); // in (0, pi/2]
    let (sin_th, cos_th) = theta.sin_cos();

    // Build orthonormal basis {e1, e2, c} where e2 is horizontal (e2.z = 0)
    // and e1 points downward along the meridian through c (e1.z = cos_phi >= 0).
    let (e1, e2) = if cos_phi > 1e-12 {
        let sin_a = c[0] / cos_phi;
        let cos_a = c[1] / cos_phi;
        (
            [-sin_phi * sin_a, -sin_phi * cos_a, cos_phi],
            [cos_a, -sin_a, 0.0],
        )
    } else {
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    };

    if n_pts == 1 {
        // Point on the small circle at gamma = 0 (always in the lower hemisphere since phi + theta in (0, pi]).
        let u = [
            cos_th * c[0] + sin_th * e1[0],
            cos_th * c[1] + sin_th * e1[1],
            (cos_th * c[2] + sin_th * e1[2]).max(0.0),
        ];
        return vec![vec![project_lower_hemisphere_unit(u, kind)]];
    }

    let sample_arc = |g_start: f64, g_end: f64, count: usize, negate: bool| -> Vec<[f64; 2]> {
        let m = count.max(2);
        let mut pts = Vec::with_capacity(m);
        let denom = (m - 1) as f64;
        for i in 0..m {
            let g = g_start + (g_end - g_start) * (i as f64) / denom;
            let (sin_g, cos_g) = g.sin_cos();
            let mut u = [
                cos_th * c[0] + sin_th * (cos_g * e1[0] + sin_g * e2[0]),
                cos_th * c[1] + sin_th * (cos_g * e1[1] + sin_g * e2[1]),
                cos_th * c[2] + sin_th * (cos_g * e1[2] + sin_g * e2[2]),
            ];
            if negate {
                u = [-u[0], -u[1], (-u[2]).max(0.0)];
            } else {
                u[2] = u[2].max(0.0);
            }
            pts.push(project_lower_hemisphere_unit(u, kind));
        }
        pts
    };

    // Case 1: entire small circle lies inside the lower hemisphere (theta <= phi).
    if theta <= phi + 1e-12 || cos_phi <= 1e-12 {
        return vec![sample_arc(0.0, TAU, n_pts.max(3), false)];
    }

    // Case 2: half_angle == 90 deg -> single lower-hemisphere great circle.
    if (FRAC_PI_2 - theta).abs() <= 1e-9 {
        return vec![sample_arc(-FRAC_PI_2, FRAC_PI_2, n_pts, false)];
    }

    // Case 3: cone crosses the primitive circle at gamma = +-gamma_0.
    // q_D(gamma) = cos(theta)*sin(phi) + sin(theta)*cos(phi)*cos(gamma) = 0
    // => cos(gamma_0) = -tan(phi) / tan(theta) in (-1, 0].
    let cos_g0 = (-(sin_phi * cos_th) / (cos_phi * sin_th)).clamp(-1.0, 1.0);
    let g0 = cos_g0.acos(); // in [pi/2, pi)

    let span1 = 2.0 * g0;
    let span2 = TAU - span1;
    let n1 = ((span1 / TAU) * (n_pts as f64))
        .round()
        .clamp(2.0, n_pts as f64) as usize;
    let n2 = ((span2 / TAU) * (n_pts as f64))
        .round()
        .clamp(2.0, n_pts as f64) as usize;

    let mut segments = Vec::with_capacity(2);
    segments.push(sample_arc(-g0, g0, n1, false));
    if span2 > 1e-9 {
        segments.push(sample_arc(g0, TAU - g0, n2, true));
    }
    segments
}

// ============================================================================
// Cubic IPF mathematics ([001]-[101]-[111] standard stereographic triangle)
// ============================================================================

/// Reduce an arbitrary 3D crystal direction `[u, v, w]` by cubic `m-3m` (`O_h`)
/// symmetry into the fundamental `[001]-[101]-[111]` unit sector `0 <= y <= x <= z`.
///
/// Returns `None` if any component is non-finite or the vector has near-zero norm.
pub fn reduce_cubic_direction(dir: [f64; 3]) -> Option<[f64; 3]> {
    let [nx, ny, nz] = normalize_vec3(dir)?;
    let mut comps = [nx.abs(), ny.abs(), nz.abs()];
    comps.sort_by(|a, b| a.total_cmp(b));
    // comps[0] <= comps[1] <= comps[2] -> map to (x = comps[1], y = comps[0], z = comps[2])
    // so [001] -> (0, 0, 1), [101] -> (1, 0, 1)/sqrt(2), [111] -> (1, 1, 1)/sqrt(3).
    Some([
        clean_zero(comps[1]),
        clean_zero(comps[0]),
        clean_zero(comps[2]),
    ])
}

/// Project a 3D cubic crystal direction `[u, v, w]` into the 2D `[001]-[101]-[111]`
/// inverse pole figure triangle.
///
/// Uses `[001]` at `(0, 0)`, `[101]` along `+x`, and `[111]` along the 45-degree diagonal `y = x`.
/// Returns `[NaN, NaN]` for zero or non-finite directions.
pub fn project_ipf_direction(dir: [f64; 3], kind: StereonetKind) -> [f64; 2] {
    let Some(u) = reduce_cubic_direction(dir) else {
        return [f64::NAN, f64::NAN];
    };
    project_lower_hemisphere_unit(u, kind)
}

/// Standard cubic EBSD IPF RGB key color for a crystal direction `[u, v, w]`:
/// `[001]` = Red, `[101]` = Green, `[111]` = Blue.
pub fn ipf_cubic_color(dir: [f64; 3]) -> Color {
    let Some([x, y, z]) = reduce_cubic_direction(dir) else {
        return Color::from_srgb_u8(0x80, 0x80, 0x80);
    };
    // Cone barycentric weights in span{[001], [101], [111]}:
    // (x, y, z) = (z - x)*(0,0,1) + (x - y)*(1,0,1) + y*(1,1,1)
    let r = (z - x).max(0.0);
    let g = (x - y).max(0.0);
    let b = y.max(0.0);
    let max_c = r.max(g).max(b);
    if max_c <= EPS {
        return Color::from_srgb_u8(0xff, 0xff, 0xff);
    }
    Color {
        r: (r / max_c).clamp(0.0, 1.0) as f32,
        g: (g / max_c).clamp(0.0, 1.0) as f32,
        b: (b / max_c).clamp(0.0, 1.0) as f32,
        a: 1.0,
    }
}

/// Compute the closed 2D boundary polyline of the cubic `[001]-[101]-[111]` IPF triangle.
pub fn ipf_triangle_boundary(kind: StereonetKind, n_arc_pts: usize) -> Vec<[f64; 2]> {
    let n = n_arc_pts.max(8);
    let p001 = project_ipf_direction([0.0, 0.0, 1.0], kind);
    let mut pts = Vec::with_capacity(n + 2);
    pts.push(p001);
    // Curved zone boundary [101] -> [111]: (1, t, 1) / sqrt(2 + t^2), t in [0, 1].
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let inv = 1.0 / (2.0 + t * t).sqrt();
        pts.push(project_lower_hemisphere_unit([inv, t * inv, inv], kind));
    }
    pts.push(p001);
    pts
}

// ============================================================================
// Shared AxesSpec emission helpers
// ============================================================================

fn resolve_cycle_color(ax: &AxesSpec, theme: &Theme, idx: usize) -> Color {
    ax.config
        .cycle
        .as_ref()
        .unwrap_or(&theme.cycle)
        .color_at(idx)
}

/// Count logical data-series color groups already emitted on `ax`, ignoring stereonet grid
/// lines (`zorder <= 6`, unlabeled) so repeated calls to planes/poles/small-circle emitters
/// advance the color cycle automatically.
fn next_data_cycle_index(ax: &AxesSpec) -> usize {
    let mut count = 0usize;
    let mut prev_col: Option<Color> = None;
    let mut prev_has_label = false;

    for series in &ax.series {
        let (col, has_label) = match series {
            SeriesSpec::Line {
                label: None,
                zorder,
                ..
            } if *zorder <= 6 => continue,
            SeriesSpec::Line { color, label, .. } | SeriesSpec::Scatter { color, label, .. } => {
                (*color, label.is_some())
            }
            _ => continue,
        };
        if prev_col != Some(col) || (has_label && prev_has_label) {
            count += 1;
            prev_col = Some(col);
            prev_has_label = has_label;
        } else {
            prev_has_label |= has_label;
        }
    }
    count
}

fn theme_primitive_color(theme: &Theme) -> Color {
    theme_color(
        None,
        is_dark_theme(theme),
        (0xd6, 0xde, 0xe8),
        Color::from_srgb_u8(0x22, 0x25, 0x2a),
    )
}

fn theme_grid_color(theme: &Theme) -> Color {
    theme_color(
        None,
        is_dark_theme(theme),
        (0x8a, 0x97, 0xa8),
        Color::from_srgb_u8(0x8c, 0x94, 0x9e),
    )
}

fn push_label(
    ax: &mut AxesSpec,
    text: String,
    pos: [f64; 2],
    color: Color,
    font_size: f64,
    (align, valign): (TextAlign, TextVAlign),
    weight: FontWeight,
) {
    if !pos[0].is_finite() || !pos[1].is_finite() || text.is_empty() {
        return;
    }
    let mut ann = make_annotation(text, pos, color, font_size, align, valign);
    ann.font_weight = weight;
    ax.annotations.push(ann);
}

fn is_multiple_of(angle_deg: f64, step: f64) -> bool {
    step.is_finite() && step > 0.0 && (angle_deg - (angle_deg / step).round() * step).abs() < 1e-6
}

// ============================================================================
// Public AxesSpec emitters
// ============================================================================

/// Configure `ax` as a lower-hemisphere Wulff or Schmidt stereonet and emit the
/// unit-circle primitive, N/E/S/W cardinal ticks and labels, great-circle meridians,
/// and small-circle parallels natively into [`AxesSpec`].
pub fn apply_stereonet_grid(ax: &mut AxesSpec, cfg: &StereonetConfig, theme: &Theme) {
    let pad = if cfg.show_cardinals || cfg.show_azimuth_ticks {
        1.20
    } else {
        1.06
    };
    configure_hidden_cartesian_axes(ax, (-pad, pad), (-pad, pad));

    let prim_col = cfg
        .primitive_color
        .unwrap_or_else(|| theme_primitive_color(theme));
    let grid_col = cfg.grid_color.unwrap_or_else(|| theme_grid_color(theme));
    let prim_lw = positive_or(cfg.primitive_linewidth, 1.35);
    let grid_lw = positive_or(cfg.grid_linewidth, 0.45);
    let minor_alpha = sanitize_alpha(cfg.grid_alpha, 0.34);
    let major_alpha = sanitize_alpha(cfg.major_grid_alpha, 0.56);
    let n_pts = cfg.n_pts.clamp(16, 1024);
    let spacing = positive_or(cfg.grid_spacing_deg, 10.0).clamp(1.0, 90.0);
    let major_step = cfg.major_spacing_deg.filter(|&s| s.is_finite() && s > 0.0);

    // Optional filled background disk inside the primitive circle.
    if let Some(bg) = cfg.facecolor {
        ax.patches.push(PatchSpec::Circle {
            cx: 0.0,
            cy: 0.0,
            radius: 1.0,
            facecolor: bg,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: sanitize_alpha(bg.a, 1.0),
            hatch: HatchPattern::None,
            zorder: None,
        });
    }

    if cfg.show_grid {
        // Great-circle meridians (dipping East at strike 0 and dipping West at strike 180).
        let mut deg = spacing;
        while deg < 90.0 - 1e-6 {
            let major = major_step.is_some_and(|m| is_multiple_of(deg, m));
            let stroke = StrokeSpec::solid(
                grid_col,
                if major { grid_lw * 1.35 } else { grid_lw },
                if major { major_alpha } else { minor_alpha },
                if major { cfg.zorder + 1 } else { cfg.zorder },
            );

            push_points_line(
                ax,
                &project_strike_dip_plane(0.0, deg, cfg.kind, n_pts),
                None,
                stroke,
            );
            push_points_line(
                ax,
                &project_strike_dip_plane(180.0, deg, cfg.kind, n_pts),
                None,
                stroke,
            );

            // Small-circle parallels around the N-S axis (returns both North and South arcs).
            for arc in small_circle(0.0, 0.0, deg, cfg.kind, n_pts) {
                push_points_line(ax, &arc, None, stroke);
            }

            deg += spacing;
        }

        // Central N-S meridian (strike 0, dip 90) and E-W equator (strike 90, dip 90).
        let axis_stroke = StrokeSpec::solid(grid_col, grid_lw * 1.45, major_alpha, cfg.zorder + 1);
        for seg in [[[0.0, 1.0], [0.0, -1.0]], [[-1.0, 0.0], [1.0, 0.0]]] {
            push_points_line(ax, &seg, None, axis_stroke);
        }
    } else {
        // Minimal center cross so vertical (plunge = 90 deg) remains visually anchored.
        let r = 0.032;
        let cross_stroke =
            StrokeSpec::solid(prim_col, (prim_lw * 0.65).max(0.5), 0.75, cfg.zorder + 2);
        for seg in [[[-r, 0.0], [r, 0.0]], [[0.0, -r], [0.0, r]]] {
            push_points_line(ax, &seg, None, cross_stroke);
        }
    }

    // Primitive unit circle border emitted as a dense closed polyline so all 6 backends match.
    let (prim_x, prim_y) = sample_circle(0.0, 0.0, 1.0, 180);
    push_line(
        ax,
        prim_x,
        prim_y,
        None,
        StrokeSpec::solid(prim_col, prim_lw, 1.0, cfg.zorder + 4),
    );

    // N / E / S / W cardinal ticks and labels.
    let base_cardinal_fs = positive_or(cfg.cardinal_fontsize, 10.0);
    if cfg.show_cardinals {
        let (tick_outer, label_r) = (1.045, 1.085);
        let tick_stroke =
            StrokeSpec::solid(prim_col, (prim_lw * 0.85).max(0.75), 1.0, cfg.zorder + 4);
        let cardinals = [
            ("N", 0.0, 1.0, (TextAlign::Center, TextVAlign::Bottom)),
            ("E", 1.0, 0.0, (TextAlign::Left, TextVAlign::Center)),
            ("S", 0.0, -1.0, (TextAlign::Center, TextVAlign::Top)),
            ("W", -1.0, 0.0, (TextAlign::Right, TextVAlign::Center)),
        ];
        for (name, dx, dy, align) in cardinals {
            push_points_line(
                ax,
                &[[dx, dy], [dx * tick_outer, dy * tick_outer]],
                None,
                tick_stroke,
            );
            push_label(
                ax,
                name.to_string(),
                [dx * label_r, dy * label_r],
                prim_col,
                base_cardinal_fs,
                align,
                FontWeight::Bold,
            );
        }
    }

    // Optional perimeter azimuth degree ticks.
    if cfg.show_azimuth_ticks {
        let step = positive_or(cfg.azimuth_tick_spacing_deg, 30.0).clamp(5.0, 90.0);
        let tick_stroke =
            StrokeSpec::solid(prim_col, (prim_lw * 0.65).max(0.6), 0.85, cfg.zorder + 4);
        let (tick_outer, label_r) = (1.032, 1.075);
        let font_size = (base_cardinal_fs * 0.78).clamp(6.0, 11.0);
        let mut az = 0.0;
        while az < 360.0 - 1e-6 {
            if !(cfg.show_cardinals && is_multiple_of(az, 90.0)) {
                let (dx, dy) = az.to_radians().sin_cos();
                push_points_line(
                    ax,
                    &[[dx, dy], [dx * tick_outer, dy * tick_outer]],
                    None,
                    tick_stroke,
                );
                let num = fmt_compact_num(az, 2);
                if !num.is_empty() {
                    push_label(
                        ax,
                        format!("{num}\u{00b0}"),
                        [dx * label_r, dy * label_r],
                        prim_col,
                        font_size,
                        outward_align(dx, dy, 0.25),
                        FontWeight::Normal,
                    );
                }
            }
            az += step;
        }
    }
}

/// Project and emit lower-hemisphere great-circle traces for planar features
/// `(strikes_deg[i], dips_deg[i])` into `ax`.
///
/// Non-finite entries are skipped gracefully. When `cfg.show_poles` is enabled,
/// the corresponding normal poles are also emitted as scatter markers.
pub fn apply_stereonet_planes(
    ax: &mut AxesSpec,
    strikes_deg: &[f64],
    dips_deg: &[f64],
    cfg: &StereonetPlanesConfig,
    theme: &Theme,
) {
    let n = strikes_deg.len().min(dips_deg.len());
    if n == 0 {
        return;
    }
    let n_pts = cfg.n_pts.clamp(2, 2048);
    let lw = positive_or(cfg.linewidth, 1.35);
    let alpha = sanitize_alpha(cfg.alpha, 0.92);

    let base_cycle_idx = next_data_cycle_index(ax);
    let uniform_col = cfg
        .color
        .unwrap_or_else(|| resolve_cycle_color(ax, theme, base_cycle_idx));
    let per_plane_cycle = cfg.cycle_colors && cfg.color.is_none();
    let pole_ms = positive_or(cfg.pole_markersize, 30.0);
    let pole_style_base = ScatterStyle {
        color: uniform_col,
        marker: cfg.pole_marker,
        edgecolor: Some(theme_primitive_color(theme)),
        edgewidth: 0.6,
        alpha,
        zorder: cfg.zorder + 2,
    };

    let mut legend_emitted = false;
    let mut valid_idx = 0usize;
    let mut pole_x = Vec::new();
    let mut pole_y = Vec::new();

    for i in 0..n {
        let (strike, dip) = (strikes_deg[i], dips_deg[i]);
        if !strike.is_finite() || !dip.is_finite() {
            continue;
        }
        let trace = project_strike_dip_plane(strike, dip, cfg.kind, n_pts);
        if trace.len() < 2 {
            continue;
        }
        let col = if per_plane_cycle {
            resolve_cycle_color(ax, theme, base_cycle_idx + valid_idx)
        } else {
            uniform_col
        };
        valid_idx += 1;
        let label = (!legend_emitted)
            .then(|| {
                legend_emitted = true;
                cfg.label.clone()
            })
            .flatten();
        push_points_line(
            ax,
            &trace,
            label,
            StrokeSpec::new(col, lw, cfg.linestyle, alpha, cfg.zorder),
        );

        if cfg.show_poles {
            let (ptrend, pplunge) = pole_to_plane(strike, dip);
            let [px, py] = project_plunge_trend(ptrend, pplunge, cfg.kind);
            if px.is_finite() && py.is_finite() {
                if per_plane_cycle {
                    let mut st = pole_style_base;
                    st.color = col;
                    push_scatter(ax, vec![px], vec![py], vec![pole_ms], None, st);
                } else {
                    pole_x.push(px);
                    pole_y.push(py);
                }
            }
        }
    }

    if cfg.show_poles && !per_plane_cycle && !pole_x.is_empty() {
        let count = pole_x.len();
        push_scatter(
            ax,
            pole_x,
            pole_y,
            vec![pole_ms; count],
            None,
            pole_style_base,
        );
    }
}

/// Project and emit lower-hemisphere pole or lineation markers `(trends_deg[i], plunges_deg[i])`
/// into `ax`.
///
/// Non-finite entries are skipped gracefully (keeping `c_values` and `point_labels` aligned
/// with valid points).
pub fn apply_stereonet_poles(
    ax: &mut AxesSpec,
    trends_deg: &[f64],
    plunges_deg: &[f64],
    cfg: &StereonetPolesConfig,
    theme: &Theme,
) {
    let n = trends_deg.len().min(plunges_deg.len());
    if n == 0 {
        return;
    }
    let col = cfg
        .color
        .unwrap_or_else(|| resolve_cycle_color(ax, theme, next_data_cycle_index(ax)));
    let ms = positive_or(cfg.markersize, 36.0);
    let ew = non_neg_or(cfg.edgewidth, 0.75);
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let font_size = positive_or(cfg.label_fontsize, 8.0);

    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut filtered_c = cfg.c_values.as_ref().map(|_| Vec::with_capacity(n));
    let mut label_items: Vec<(f64, f64, String)> = Vec::new();

    for i in 0..n {
        let [px, py] = project_plunge_trend(trends_deg[i], plunges_deg[i], cfg.kind);
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        xs.push(px);
        ys.push(py);
        if let (Some(src), Some(dst)) = (cfg.c_values.as_ref(), filtered_c.as_mut()) {
            dst.push(src.get(i).copied().unwrap_or(f64::NAN));
        }
        if let Some(lbl) = cfg
            .point_labels
            .as_ref()
            .and_then(|v| v.get(i))
            .filter(|s| !s.trim().is_empty())
        {
            label_items.push((px, py, lbl.clone()));
        }
    }

    if xs.is_empty() {
        return;
    }

    let c_vals = filtered_c.filter(|v| v.len() == xs.len() && v.iter().any(|c| c.is_finite()));
    let count = xs.len();
    ax.series.push(SeriesSpec::Scatter {
        x: xs,
        y: ys,
        sizes: vec![ms; count],
        color: col,
        c_values: c_vals,
        colormap: cfg.colormap.clone(),
        vmin: cfg.vmin.filter(|v| v.is_finite()),
        vmax: cfg.vmax.filter(|v| v.is_finite()),
        marker: cfg.marker,
        edgecolor: cfg.edgecolor,
        edgewidth: ew,
        alpha,
        label: cfg.label.clone(),
        zorder: cfg.zorder,
        source_len: None,
        source_indices: None,
    });

    let txt_col = theme_primitive_color(theme);
    for (px, py, text) in label_items {
        push_label(
            ax,
            text,
            [px + 0.035, py + 0.035],
            txt_col,
            font_size,
            (TextAlign::Left, TextVAlign::Bottom),
            FontWeight::Normal,
        );
    }
}

/// Convenience helper: compute normal poles from right-hand-rule `(strikes_deg, dips_deg)`
/// via [`pole_to_plane`] and emit them with [`apply_stereonet_poles`].
pub fn apply_stereonet_plane_poles(
    ax: &mut AxesSpec,
    strikes_deg: &[f64],
    dips_deg: &[f64],
    cfg: &StereonetPolesConfig,
    theme: &Theme,
) {
    let n = strikes_deg.len().min(dips_deg.len());
    if n == 0 {
        return;
    }
    let (trends, plunges): (Vec<f64>, Vec<f64>) = (0..n)
        .map(|i| pole_to_plane(strikes_deg[i], dips_deg[i]))
        .unzip();
    apply_stereonet_poles(ax, &trends, &plunges, cfg, theme);
}

/// Project and emit a conical small circle around `(trend_deg, plunge_deg)` with
/// angular radius `half_angle_deg` into `ax`.
pub fn apply_stereonet_small_circle(
    ax: &mut AxesSpec,
    trend_deg: f64,
    plunge_deg: f64,
    half_angle_deg: f64,
    cfg: &StereonetPlanesConfig,
    theme: &Theme,
) {
    let n_pts = cfg.n_pts.clamp(2, 2048);
    let stroke = StrokeSpec::new(
        cfg.color
            .unwrap_or_else(|| resolve_cycle_color(ax, theme, next_data_cycle_index(ax))),
        positive_or(cfg.linewidth, 1.25),
        cfg.linestyle,
        sanitize_alpha(cfg.alpha, 0.92),
        cfg.zorder,
    );

    let segs = small_circle(trend_deg, plunge_deg, half_angle_deg, cfg.kind, n_pts);
    for (idx, seg) in segs.iter().enumerate() {
        let label = (idx == 0).then(|| cfg.label.clone()).flatten();
        push_points_line(ax, seg, label, stroke);
    }
}

/// Configure `ax` as a cubic `[001]-[101]-[111]` inverse pole figure (IPF) triangle,
/// emit the fundamental-sector frame, optional crystallographic grid and vertex labels,
/// and plot the symmetry-reduced projections of `directions`.
pub fn apply_ipf_triangle(
    ax: &mut AxesSpec,
    directions: &[[f64; 3]],
    cfg: &IpfTriangleConfig,
    theme: &Theme,
) {
    let p001 = project_ipf_direction([0.0, 0.0, 1.0], cfg.kind);
    let p101 = project_ipf_direction([1.0, 0.0, 1.0], cfg.kind);
    let p111 = project_ipf_direction([1.0, 1.0, 1.0], cfg.kind);

    let x_max = p101[0].max(p111[0]).max(0.2);
    let y_max = p111[1].max(0.2);
    let (pad_l, pad_r, pad_b, pad_t) = if cfg.show_vertex_labels {
        (0.16 * x_max, 0.22 * x_max, 0.18 * y_max, 0.18 * y_max)
    } else {
        (0.06 * x_max, 0.06 * x_max, 0.06 * y_max, 0.06 * y_max)
    };
    configure_hidden_cartesian_axes(ax, (-pad_l, x_max + pad_r), (-pad_b, y_max + pad_t));

    let edge_col = cfg
        .edge_color
        .unwrap_or_else(|| theme_primitive_color(theme));
    let grid_col = cfg.grid_color.unwrap_or_else(|| theme_grid_color(theme));
    let edge_lw = positive_or(cfg.edge_linewidth, 1.35);
    let grid_alpha = sanitize_alpha(cfg.grid_alpha, 0.34);
    let boundary = ipf_triangle_boundary(cfg.kind, cfg.n_arc_pts.clamp(12, 1024));

    // Optional filled background polygon for the fundamental triangle.
    if let Some(bg) = cfg.facecolor {
        ax.patches.push(PatchSpec::Polygon {
            points: boundary.clone(),
            facecolor: bg,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: sanitize_alpha(bg.a, 1.0),
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    // Optional interior polar (angle from [001]) and azimuthal gridlines clipped to the triangle.
    if cfg.show_grid {
        let step_deg = positive_or(cfg.grid_spacing_deg, 15.0).clamp(2.0, 45.0);
        let grid_stroke = StrokeSpec::new(
            grid_col,
            (edge_lw * 0.42).max(0.45),
            LineStyle::Dashed,
            grid_alpha,
            cfg.zorder,
        );
        let max_polar_rad = (2.0_f64).sqrt().atan(); // atan(sqrt(2)) ~ 54.7356 deg ([111])
        let steps = 40usize;

        // Constant-azimuth meridians from [001] out to the x = z boundary (tan(theta) = 1 / cos(alpha)).
        let mut az_deg = step_deg;
        while az_deg < 45.0 - 1e-6 {
            let (sin_a, cos_a) = az_deg.to_radians().sin_cos();
            let th_max = (1.0 / cos_a).atan();
            let pts: Vec<[f64; 2]> = (0..steps)
                .map(|i| {
                    let (sin_t, cos_t) = (th_max * (i as f64) / ((steps - 1) as f64)).sin_cos();
                    project_lower_hemisphere_unit([sin_t * cos_a, sin_t * sin_a, cos_t], cfg.kind)
                })
                .collect();
            push_points_line(ax, &pts, None, grid_stroke);
            az_deg += step_deg;
        }

        // Constant-polar-angle parallels clipped to [alpha_min(theta), 45 deg].
        let mut pol_deg = step_deg;
        while pol_deg.to_radians() < max_polar_rad - 1e-6 {
            let (sin_t, cos_t) = pol_deg.to_radians().sin_cos();
            let cot_t = cos_t / sin_t;
            let az_min = if cot_t >= 1.0 {
                0.0
            } else {
                cot_t.clamp(-1.0, 1.0).acos()
            };
            let az_max = PI / 4.0;
            if az_max - az_min > 1e-6 {
                let pts: Vec<[f64; 2]> = (0..steps)
                    .map(|i| {
                        let az = az_min + (az_max - az_min) * (i as f64) / ((steps - 1) as f64);
                        let (sin_a, cos_a) = az.sin_cos();
                        project_lower_hemisphere_unit(
                            [sin_t * cos_a, sin_t * sin_a, cos_t],
                            cfg.kind,
                        )
                    })
                    .collect();
                push_points_line(ax, &pts, None, grid_stroke);
            }
            pol_deg += step_deg;
        }
    }

    // Outer [001]-[101]-[111] border.
    push_points_line(
        ax,
        &boundary,
        None,
        StrokeSpec::solid(edge_col, edge_lw, 1.0, cfg.zorder + 2),
    );

    // Vertex labels.
    if cfg.show_vertex_labels {
        let fs = positive_or(cfg.vertex_fontsize, 10.0);
        let verts = [
            (
                &cfg.label_001,
                [p001[0] - 0.025 * x_max, p001[1] - 0.045 * y_max],
                (TextAlign::Right, TextVAlign::Top),
            ),
            (
                &cfg.label_101,
                [p101[0] + 0.025 * x_max, p101[1] - 0.045 * y_max],
                (TextAlign::Left, TextVAlign::Top),
            ),
            (
                &cfg.label_111,
                [p111[0] + 0.025 * x_max, p111[1] + 0.040 * y_max],
                (TextAlign::Left, TextVAlign::Bottom),
            ),
        ];
        for (text, pos, align) in verts {
            push_label(ax, text.clone(), pos, edge_col, fs, align, FontWeight::Bold);
        }
    }

    // Projected crystal direction markers.
    if directions.is_empty() {
        return;
    }
    let ms = positive_or(cfg.markersize, 38.0);
    let ew = non_neg_or(cfg.edgewidth, 0.75);
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let lbl_fs = positive_or(cfg.label_fontsize, 8.0);
    let marker_edge = cfg.edgecolor.or(Some(edge_col));

    let mut projected: Vec<([f64; 2], Color, Option<String>)> =
        Vec::with_capacity(directions.len());
    for (i, &dir) in directions.iter().enumerate() {
        let [px, py] = project_ipf_direction(dir, cfg.kind);
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let col = if let Some(c) = cfg.color {
            c
        } else if cfg.color_by_ipf {
            ipf_cubic_color(dir)
        } else {
            resolve_cycle_color(ax, theme, 0)
        };
        let dlabel = cfg
            .direction_labels
            .as_ref()
            .and_then(|v| v.get(i))
            .filter(|s| !s.trim().is_empty())
            .cloned();
        projected.push(([px, py], col, dlabel));
    }

    if projected.is_empty() {
        return;
    }

    let base_style = ScatterStyle {
        color: projected[0].1,
        marker: cfg.marker,
        edgecolor: marker_edge,
        edgewidth: ew,
        alpha,
        zorder: cfg.zorder + 4,
    };

    if cfg.color.is_none() && cfg.color_by_ipf {
        for (idx, &([px, py], col, _)) in projected.iter().enumerate() {
            let mut st = base_style;
            st.color = col;
            let label = (idx == 0).then(|| cfg.label.clone()).flatten();
            push_scatter(ax, vec![px], vec![py], vec![ms], label, st);
        }
    } else {
        let xs: Vec<f64> = projected.iter().map(|p| p.0[0]).collect();
        let ys: Vec<f64> = projected.iter().map(|p| p.0[1]).collect();
        let count = xs.len();
        push_scatter(ax, xs, ys, vec![ms; count], cfg.label.clone(), base_style);
    }

    for ([px, py], _, maybe_lbl) in projected {
        if let Some(text) = maybe_lbl {
            push_label(
                ax,
                text,
                [px + 0.025 * x_max, py + 0.025 * y_max],
                edge_col,
                lbl_fs,
                (TextAlign::Left, TextVAlign::Bottom),
                FontWeight::Normal,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sci_proj::{NO_SPINES, test_axes};

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[test]
    fn wulff_and_schmidt_closed_form_formulas() {
        // Cardinal horizontal points (plunge = 0 deg) lie on the unit primitive circle.
        for kind in [StereonetKind::Wulff, StereonetKind::Schmidt] {
            let n = project_plunge_trend(0.0, 0.0, kind);
            let e = project_plunge_trend(90.0, 0.0, kind);
            let s = project_plunge_trend(180.0, 0.0, kind);
            let w = project_plunge_trend(270.0, 0.0, kind);
            let center = project_plunge_trend(123.0, 90.0, kind);

            assert!((n[0]).abs() < 1e-12 && (n[1] - 1.0).abs() < 1e-12);
            assert!((e[0] - 1.0).abs() < 1e-12 && (e[1]).abs() < 1e-12);
            assert!((s[0]).abs() < 1e-12 && (s[1] + 1.0).abs() < 1e-12);
            assert!((w[0] + 1.0).abs() < 1e-12 && (w[1]).abs() < 1e-12);
            assert!(center[0].abs() < 1e-12 && center[1].abs() < 1e-12);
        }

        // Exact analytical radii across arbitrary plunges and trends.
        for &plunge in &[0.0_f64, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0] {
            for &trend in &[0.0_f64, 37.0, 135.0, 225.0, 315.0] {
                let colat = (90.0_f64 - plunge).to_radians();
                let r_wulff_expected = (0.5 * colat).tan();
                let r_schmidt_expected = 2.0_f64.sqrt() * (0.5 * colat).sin();

                let pw = project_plunge_trend(trend, plunge, StereonetKind::Wulff);
                let ps = project_plunge_trend(trend, plunge, StereonetKind::Schmidt);

                let rw = (pw[0] * pw[0] + pw[1] * pw[1]).sqrt();
                let rs = (ps[0] * ps[0] + ps[1] * ps[1]).sqrt();

                assert!(
                    (rw - r_wulff_expected).abs() < 1e-12,
                    "Wulff mismatch at trend={trend}, plunge={plunge}: got {rw}, expected {r_wulff_expected}"
                );
                assert!(
                    (rs - r_schmidt_expected).abs() < 1e-12,
                    "Schmidt mismatch at trend={trend}, plunge={plunge}: got {rs}, expected {r_schmidt_expected}"
                );
                // Schmidt equal-area maps every intermediate plunge strictly outside Wulff.
                if plunge > 0.0 && plunge < 90.0 {
                    assert!(rs > rw);
                }
            }
        }

        // Upper-hemisphere negative plunge wraps antipodally into the lower hemisphere.
        let p_neg = project_plunge_trend(40.0, -30.0, StereonetKind::Wulff);
        let p_pos = project_plunge_trend(220.0, 30.0, StereonetKind::Wulff);
        assert!((p_neg[0] - p_pos[0]).abs() < 1e-12);
        assert!((p_neg[1] - p_pos[1]).abs() < 1e-12);
    }

    #[test]
    fn unit_circle_containment_for_all_projections() {
        for kind in [StereonetKind::Wulff, StereonetKind::Schmidt] {
            for strike in (0..360).step_by(30) {
                for dip in [0.0, 15.0, 45.0, 75.0, 90.0] {
                    let trace = project_strike_dip_plane(strike as f64, dip, kind, 91);
                    assert_eq!(trace.len(), 91);
                    for &[x, y] in &trace {
                        let r2 = x * x + y * y;
                        assert!(
                            r2 <= 1.0 + 1e-11,
                            "plane point outside unit circle: ({x}, {y}), r2={r2}"
                        );
                    }
                    // Endpoints lie on the primitive circle.
                    let first = trace[0];
                    let last = trace[trace.len() - 1];
                    assert!(((first[0] * first[0] + first[1] * first[1]) - 1.0).abs() < 1e-11);
                    assert!(((last[0] * last[0] + last[1] * last[1]) - 1.0).abs() < 1e-11);
                    if dip == 0.0 {
                        // Horizontal plane sweeps the full closed 360-degree primitive circle.
                        assert!((first[0] - last[0]).abs() < 1e-11);
                        assert!((first[1] - last[1]).abs() < 1e-11);
                    } else {
                        // Inclined/vertical plane sweeps the 180-degree lower-hemisphere arc.
                        assert!((first[0] + last[0]).abs() < 1e-11);
                        assert!((first[1] + last[1]).abs() < 1e-11);
                    }
                }
            }

            // Small circles across full-interior, equator-crossing, and 90-deg great-circle cases.
            for &(tr, pl, ha) in &[
                (0.0, 0.0, 30.0),
                (45.0, 20.0, 35.0),
                (120.0, 65.0, 25.0),
                (210.0, 90.0, 40.0),
                (300.0, 10.0, 90.0),
            ] {
                let segs = small_circle(tr, pl, ha, kind, 72);
                assert!(!segs.is_empty());
                for seg in &segs {
                    for &[x, y] in seg {
                        assert!(x * x + y * y <= 1.0 + 1e-11);
                    }
                }
            }
        }
    }

    #[test]
    fn pole_orthogonality_and_right_hand_rule() {
        // Plane striking North (0 deg), dipping 30 deg East -> pole plunges 60 deg West (270 deg).
        let (tr, pl) = pole_to_plane(0.0, 30.0);
        assert!((tr - 270.0).abs() < 1e-12);
        assert!((pl - 60.0).abs() < 1e-12);

        // Plane striking East (90 deg), dipping 45 deg South -> pole plunges 45 deg North (0 deg).
        let (tr2, pl2) = pole_to_plane(90.0, 45.0);
        assert!(tr2.abs() < 1e-12);
        assert!((pl2 - 45.0).abs() < 1e-12);

        // Verify exact 3D orthogonality between pole vector and every vector on the plane.
        for strike in (0..360).step_by(25) {
            for &dip in &[0.0_f64, 12.0, 35.0, 60.0, 89.0, 90.0] {
                let s_rad = (strike as f64).to_radians();
                let d_rad = dip.to_radians();
                let strike_vec = [s_rad.sin(), s_rad.cos(), 0.0];
                let dip_vec = [
                    d_rad.cos() * s_rad.cos(),
                    -d_rad.cos() * s_rad.sin(),
                    d_rad.sin(),
                ];

                let (ptr, ppl) = pole_to_plane(strike as f64, dip);
                let pole_vec = plunge_trend_to_unit_vec(ptr, ppl);

                assert!(
                    dot(pole_vec, strike_vec).abs() < 1e-12,
                    "pole not orthogonal to strike for ({strike}, {dip})"
                );
                assert!(
                    dot(pole_vec, dip_vec).abs() < 1e-12,
                    "pole not orthogonal to dip for ({strike}, {dip})"
                );
                assert!(pole_vec[2] >= -1e-12, "pole must lie in lower hemisphere");
            }
        }
    }

    #[test]
    fn small_circle_splitting_and_wulff_circularity() {
        // Fully interior small circle: 1 closed curve.
        let interior = small_circle(60.0, 60.0, 20.0, StereonetKind::Wulff, 73);
        assert_eq!(interior.len(), 1);
        let first = interior[0][0];
        let last = interior[0][interior[0].len() - 1];
        assert!((first[0] - last[0]).abs() < 1e-11 && (first[1] - last[1]).abs() < 1e-11);

        // In Wulff projection, a small circle projects to an exact Euclidean circle.
        // Fit the circumcenter from 3 well-spaced points and verify all points share the same radius.
        let pts = &interior[0];
        let p0 = pts[0];
        let p1 = pts[pts.len() / 3];
        let p2 = pts[(2 * pts.len()) / 3];
        let d = 2.0 * (p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1]));
        assert!(d.abs() > 1e-9);
        let a0 = p0[0] * p0[0] + p0[1] * p0[1];
        let a1 = p1[0] * p1[0] + p1[1] * p1[1];
        let a2 = p2[0] * p2[0] + p2[1] * p2[1];
        let cx = (a0 * (p1[1] - p2[1]) + a1 * (p2[1] - p0[1]) + a2 * (p0[1] - p1[1])) / d;
        let cy = (a0 * (p2[0] - p1[0]) + a1 * (p0[0] - p2[0]) + a2 * (p1[0] - p0[0])) / d;
        let r_ref = ((p0[0] - cx).powi(2) + (p0[1] - cy).powi(2)).sqrt();
        for &[x, y] in pts {
            let r = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            assert!((r - r_ref).abs() < 1e-10, "Wulff small circle not circular");
        }

        // Equator-crossing small circle splits cleanly into 2 arcs meeting the unit circle.
        let split = small_circle(45.0, 15.0, 35.0, StereonetKind::Schmidt, 90);
        assert_eq!(split.len(), 2);
        for arc in &split {
            assert!(arc.len() >= 2);
            let a = arc[0];
            let b = arc[arc.len() - 1];
            assert!(((a[0] * a[0] + a[1] * a[1]) - 1.0).abs() < 1e-10);
            assert!(((b[0] * b[0] + b[1] * b[1]) - 1.0).abs() < 1e-10);
        }

        // 90-deg half-angle produces 1 great circle (not duplicated).
        let gc = small_circle(30.0, 40.0, 90.0, StereonetKind::Schmidt, 65);
        assert_eq!(gc.len(), 1);
    }

    #[test]
    fn ipf_fundamental_triangle_containment_and_symmetry() {
        // Exact Wulff vertices: [001]=(0,0), [101]=(sqrt(2)-1, 0), [111]=((sqrt(3)-1)/2, (sqrt(3)-1)/2).
        let v001 = project_ipf_direction([0.0, 0.0, 1.0], StereonetKind::Wulff);
        let v101 = project_ipf_direction([1.0, 0.0, 1.0], StereonetKind::Wulff);
        let v111 = project_ipf_direction([1.0, 1.0, 1.0], StereonetKind::Wulff);

        assert!(v001[0].abs() < 1e-12 && v001[1].abs() < 1e-12);
        assert!((v101[0] - (2.0_f64.sqrt() - 1.0)).abs() < 1e-12 && v101[1].abs() < 1e-12);
        let c111 = 0.5 * (3.0_f64.sqrt() - 1.0);
        assert!((v111[0] - c111).abs() < 1e-12 && (v111[1] - c111).abs() < 1e-12);

        // Cubic symmetry equivalence: all permutations and sign flips of [1, -2, 3] map identically.
        let base = project_ipf_direction([1.0, -2.0, 3.0], StereonetKind::Wulff);
        for dir in [
            [3.0, 1.0, 2.0],
            [-2.0, 3.0, -1.0],
            [-3.0, -2.0, 1.0],
            [2.0, -1.0, -3.0],
        ] {
            let p = project_ipf_direction(dir, StereonetKind::Wulff);
            assert!((p[0] - base[0]).abs() < 1e-12 && (p[1] - base[1]).abs() < 1e-12);
        }

        // Every direction lies inside the Wulff fundamental triangle:
        // 0 <= y <= x and (x + 1)^2 + y^2 <= 2.
        for dir in [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 3.0],
            [-5.0, 7.0, 2.0],
            [0.3, -0.8, 0.5],
        ] {
            let [x, y] = project_ipf_direction(dir, StereonetKind::Wulff);
            assert!(y >= -1e-12 && y <= x + 1e-12);
            assert!((x + 1.0).powi(2) + y * y <= 2.0 + 1e-11);
        }

        // Standard EBSD RGB corners.
        let c001 = ipf_cubic_color([0.0, 0.0, 1.0]);
        let c101 = ipf_cubic_color([1.0, 0.0, 1.0]);
        let c111 = ipf_cubic_color([1.0, 1.0, 1.0]);
        assert!((c001.r - 1.0).abs() < 1e-6 && c001.g < 1e-6 && c001.b < 1e-6);
        assert!(c101.r < 1e-6 && (c101.g - 1.0).abs() < 1e-6 && c101.b < 1e-6);
        assert!(c111.r < 1e-6 && c111.g < 1e-6 && (c111.b - 1.0).abs() < 1e-6);
    }

    #[test]
    fn axes_spec_emission_grid_planes_poles_and_ipf() {
        let theme = Theme::ultraplot();

        // 1. Stereonet grid + planes + poles emission.
        let mut ax = test_axes();
        let grid_cfg = StereonetConfig {
            kind: StereonetKind::Schmidt,
            grid_spacing_deg: 15.0,
            facecolor: Some(Color::from_srgb_u8(0xf8, 0xf9, 0xfa)),
            ..StereonetConfig::default()
        };
        apply_stereonet_grid(&mut ax, &grid_cfg, &theme);

        assert_eq!(ax.config.aspect, Some(1.0));
        assert_eq!(ax.config.spines, Some(NO_SPINES));
        assert_eq!(ax.config.grid_x, Some(false));
        assert_eq!(ax.config.grid_y, Some(false));
        assert_eq!(ax.patches.len(), 1); // background disk
        assert!(ax.series.len() > 10); // meridians + parallels + primitive + ticks
        let cardinal_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(cardinal_texts.contains(&"N"));
        assert!(cardinal_texts.contains(&"E"));
        assert!(cardinal_texts.contains(&"S"));
        assert!(cardinal_texts.contains(&"W"));

        let before_planes = ax.series.len();
        let planes_cfg = StereonetPlanesConfig {
            kind: StereonetKind::Schmidt,
            label: Some("Foliation".to_string()),
            show_poles: true,
            ..StereonetPlanesConfig::default()
        };
        apply_stereonet_planes(
            &mut ax,
            &[35.0, 120.0, f64::NAN],
            &[40.0, 65.0, 20.0],
            &planes_cfg,
            &theme,
        );
        // 2 valid planes (lines) + 1 pole scatter series.
        assert_eq!(ax.series.len(), before_planes + 3);

        let before_poles = ax.series.len();
        let poles_cfg = StereonetPolesConfig {
            kind: StereonetKind::Schmidt,
            label: Some("Lineations".to_string()),
            point_labels: Some(vec!["L1".to_string(), "L2".to_string()]),
            ..StereonetPolesConfig::default()
        };
        apply_stereonet_poles(&mut ax, &[45.0, 210.0], &[30.0, 55.0], &poles_cfg, &theme);
        assert_eq!(ax.series.len(), before_poles + 1);
        assert!(ax.annotations.iter().any(|a| a.text == "L1"));
        assert!(ax.annotations.iter().any(|a| a.text == "L2"));

        // 2. IPF triangle emission.
        let mut ipf_ax = test_axes();
        let ipf_cfg = IpfTriangleConfig {
            facecolor: Some(Color::from_srgb_u8(0xfd, 0xfd, 0xfd)),
            direction_labels: Some(vec!["[112]".to_string(), "[123]".to_string()]),
            ..IpfTriangleConfig::default()
        };
        apply_ipf_triangle(
            &mut ipf_ax,
            &[[1.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
            &ipf_cfg,
            &theme,
        );
        assert_eq!(ipf_ax.config.aspect, Some(1.0));
        assert_eq!(ipf_ax.config.spines, Some(NO_SPINES));
        assert_eq!(ipf_ax.patches.len(), 1);
        let scatter_count = ipf_ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
            .count();
        assert_eq!(scatter_count, 2); // zero vector skipped; 2 valid colored markers emitted
        let ipf_texts: Vec<&str> = ipf_ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(ipf_texts.contains(&"[001]"));
        assert!(ipf_texts.contains(&"[101]"));
        assert!(ipf_texts.contains(&"[111]"));
        assert!(ipf_texts.contains(&"[112]"));
        assert!(ipf_texts.contains(&"[123]"));
    }

    #[test]
    fn non_finite_and_empty_inputs_never_panic() {
        assert!(project_plunge_trend(f64::NAN, 30.0, StereonetKind::Wulff)[0].is_nan());
        assert!(project_plunge_trend(10.0, f64::INFINITY, StereonetKind::Schmidt)[1].is_nan());
        assert!(project_strike_dip_plane(f64::NAN, 45.0, StereonetKind::Wulff, 50).is_empty());
        assert!(project_strike_dip_plane(30.0, 45.0, StereonetKind::Wulff, 0).is_empty());
        assert!(pole_to_plane(f64::NEG_INFINITY, 30.0).0.is_nan());
        assert!(small_circle(0.0, 30.0, f64::NAN, StereonetKind::Wulff, 50).is_empty());
        assert!(small_circle(0.0, 30.0, 20.0, StereonetKind::Wulff, 0).is_empty());
        assert!(project_ipf_direction([0.0, 0.0, 0.0], StereonetKind::Wulff)[0].is_nan());
        assert!(project_ipf_direction([f64::NAN, 1.0, 1.0], StereonetKind::Schmidt)[0].is_nan());

        let theme = Theme::ultraplot();
        let mut ax = test_axes();
        apply_stereonet_planes(&mut ax, &[], &[], &StereonetPlanesConfig::default(), &theme);
        apply_stereonet_poles(&mut ax, &[], &[], &StereonetPolesConfig::default(), &theme);
        apply_stereonet_plane_poles(&mut ax, &[], &[], &StereonetPolesConfig::default(), &theme);
        apply_ipf_triangle(&mut ax, &[], &IpfTriangleConfig::default(), &theme);
        assert!(
            ax.series
                .iter()
                .all(|s| !matches!(s, SeriesSpec::Scatter { .. }))
        );
    }

    #[test]
    fn schmidt_equal_area_and_additional_emitters() {
        // Equal-area check: a polar cap of colatitude psi around vertical down has
        // solid angle 2*pi*(1 - cos(psi)) = (1 - cos(psi)) of hemisphere area.
        // Under Schmidt projection, projected radius r satisfies r^2 = 1 - cos(psi) = 1 - sin(plunge).
        for &plunge in &[10.0_f64, 30.0, 45.0, 70.0] {
            let p = project_plunge_trend(25.0, plunge, StereonetKind::Schmidt);
            let r2 = p[0] * p[0] + p[1] * p[1];
            let expected_area_frac = 1.0 - plunge.to_radians().sin();
            assert!((r2 - expected_area_frac).abs() < 1e-12);
        }

        // StereonetKind parsing.
        assert_eq!(
            StereonetKind::from_name("Wulff").ok(),
            Some(StereonetKind::Wulff)
        );
        assert_eq!(
            StereonetKind::from_name("equal-area").ok(),
            Some(StereonetKind::Schmidt)
        );
        assert!(StereonetKind::from_name("mercator").is_err());

        // Azimuth ticks + blank grid + small circle + plane poles + Schmidt IPF uniform color.
        let theme = Theme::ultraplot();
        let mut ax = test_axes();
        let cfg = StereonetConfig {
            kind: StereonetKind::Wulff,
            show_grid: false,
            show_cardinals: true,
            show_azimuth_ticks: true,
            azimuth_tick_spacing_deg: 30.0,
            ..StereonetConfig::default()
        };
        apply_stereonet_grid(&mut ax, &cfg, &theme);
        assert!(ax.annotations.iter().any(|a| a.text == "30\u{00b0}"));

        let before = ax.series.len();
        apply_stereonet_small_circle(
            &mut ax,
            45.0,
            20.0,
            35.0,
            &StereonetPlanesConfig {
                kind: StereonetKind::Wulff,
                label: Some("Cone".to_string()),
                ..StereonetPlanesConfig::default()
            },
            &theme,
        );
        assert_eq!(ax.series.len(), before + 2); // split into 2 arcs across primitive circle

        let before_pp = ax.series.len();
        apply_stereonet_plane_poles(
            &mut ax,
            &[0.0, 90.0],
            &[30.0, 60.0],
            &StereonetPolesConfig {
                kind: StereonetKind::Wulff,
                ..StereonetPolesConfig::default()
            },
            &theme,
        );
        assert_eq!(ax.series.len(), before_pp + 1);

        let mut ipf_schmidt = test_axes();
        apply_ipf_triangle(
            &mut ipf_schmidt,
            &[[1.0, 0.0, 2.0], [1.0, 2.0, 2.0]],
            &IpfTriangleConfig {
                kind: StereonetKind::Schmidt,
                color_by_ipf: false,
                ..IpfTriangleConfig::default()
            },
            &theme,
        );
        let scatters = ipf_schmidt
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
            .count();
        assert_eq!(scatters, 1); // batched uniform scatter
    }

    #[test]
    fn horizontal_plane_sweeps_full_primitive_circle() {
        for kind in [StereonetKind::Wulff, StereonetKind::Schmidt] {
            for dip in [0.0_f64, 180.0, -180.0] {
                let trace = project_strike_dip_plane(37.0, dip, kind, 91);
                assert_eq!(trace.len(), 91);
                let first = trace[0];
                let last = trace[trace.len() - 1];
                assert!((first[0] - last[0]).abs() < 1e-11);
                assert!((first[1] - last[1]).abs() < 1e-11);
                let min_x = trace.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
                let max_x = trace.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
                let min_y = trace.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                let max_y = trace.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                assert!(min_x < -0.95 && max_x > 0.95 && min_y < -0.95 && max_y > 0.95);
            }
        }
    }

    #[test]
    fn extreme_magnitude_vectors_avoid_overflow_and_underflow() {
        let ref_101 = reduce_cubic_direction([1.0, 0.0, 1.0]).unwrap();
        let big_101 = reduce_cubic_direction([1e200, 0.0, 1e200]).unwrap();
        for k in 0..3 {
            assert!((big_101[k] - ref_101[k]).abs() < 1e-12);
        }
        let proj_big = project_ipf_direction([1e200, 0.0, 1e200], StereonetKind::Wulff);
        let proj_ref = project_ipf_direction([1.0, 0.0, 1.0], StereonetKind::Wulff);
        assert!((proj_big[0] - proj_ref[0]).abs() < 1e-12);
        assert!((proj_big[1] - proj_ref[1]).abs() < 1e-12);

        let c_big = ipf_cubic_color([1e200, 0.0, 1e200]);
        assert!(c_big.r < 1e-6 && (c_big.g - 1.0).abs() < 1e-6 && c_big.b < 1e-6);

        let tiny_111 = reduce_cubic_direction([1e-200, 1e-200, 1e-200]).unwrap();
        let ref_111 = reduce_cubic_direction([1.0, 1.0, 1.0]).unwrap();
        for k in 0..3 {
            assert!((tiny_111[k] - ref_111[k]).abs() < 1e-12);
        }

        let lh_big = project_lower_hemisphere_unit([1e200, 0.0, 1e200], StereonetKind::Wulff);
        let lh_tiny = project_lower_hemisphere_unit([1e-200, 0.0, 1e-200], StereonetKind::Wulff);
        let lh_ref = project_lower_hemisphere_unit([1.0, 0.0, 1.0], StereonetKind::Wulff);
        assert!((lh_big[0] - lh_ref[0]).abs() < 1e-12 && (lh_big[1] - lh_ref[1]).abs() < 1e-12);
        assert!((lh_tiny[0] - lh_ref[0]).abs() < 1e-12 && (lh_tiny[1] - lh_ref[1]).abs() < 1e-12);
    }

    #[test]
    fn plane_pole_color_matching_and_cycle_advancement() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();
        apply_stereonet_grid(&mut ax, &StereonetConfig::default(), &theme);
        let grid_len = ax.series.len();

        let cfg = StereonetPlanesConfig {
            cycle_colors: true,
            show_poles: true,
            ..StereonetPlanesConfig::default()
        };
        apply_stereonet_planes(
            &mut ax,
            &[10.0, 70.0, 140.0],
            &[30.0, 50.0, 70.0],
            &cfg,
            &theme,
        );

        let line_colors: Vec<Color> = ax.series[grid_len..]
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Line { color, .. } => Some(*color),
                _ => None,
            })
            .collect();
        let pole_colors: Vec<Color> = ax.series[grid_len..]
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Scatter { color, .. } => Some(*color),
                _ => None,
            })
            .collect();
        assert_eq!(line_colors.len(), 3);
        assert_eq!(pole_colors, line_colors);
        assert_eq!(line_colors[0], theme.cycle.color_at(0));
        assert_eq!(line_colors[1], theme.cycle.color_at(1));
        assert_eq!(line_colors[2], theme.cycle.color_at(2));

        // Subsequent poles and small circle calls advance the cycle instead of repeating 0/1/2.
        let before_p1 = ax.series.len();
        apply_stereonet_poles(
            &mut ax,
            &[30.0],
            &[45.0],
            &StereonetPolesConfig::default(),
            &theme,
        );
        let before_p2 = ax.series.len();
        apply_stereonet_poles(
            &mut ax,
            &[60.0],
            &[45.0],
            &StereonetPolesConfig::default(),
            &theme,
        );
        let before_sc = ax.series.len();
        apply_stereonet_small_circle(
            &mut ax,
            90.0,
            60.0,
            15.0,
            &StereonetPlanesConfig::default(),
            &theme,
        );

        let col_p1 = match &ax.series[before_p1] {
            SeriesSpec::Scatter { color, .. } => *color,
            _ => panic!("expected Scatter"),
        };
        let col_p2 = match &ax.series[before_p2] {
            SeriesSpec::Scatter { color, .. } => *color,
            _ => panic!("expected Scatter"),
        };
        let col_sc = match &ax.series[before_sc] {
            SeriesSpec::Line { color, .. } => *color,
            _ => panic!("expected Line"),
        };
        assert_eq!(col_p1, theme.cycle.color_at(3));
        assert_eq!(col_p2, theme.cycle.color_at(4));
        assert_eq!(col_sc, theme.cycle.color_at(5));
    }

    #[test]
    fn nan_fontsize_alpha_and_fractional_azimuth_labels() {
        let theme = Theme::ultraplot();
        let mut ax = test_axes();
        let cfg = StereonetConfig {
            cardinal_fontsize: f64::NAN,
            facecolor: Some(Color {
                r: 0.95,
                g: 0.95,
                b: 0.95,
                a: f32::NAN,
            }),
            show_azimuth_ticks: true,
            azimuth_tick_spacing_deg: 7.5,
            ..StereonetConfig::default()
        };
        apply_stereonet_grid(&mut ax, &cfg, &theme);

        for ann in &ax.annotations {
            if let Some(fs) = ann.font_size {
                assert!(
                    fs.is_finite() && fs > 0.0,
                    "non-finite font_size on {:?}",
                    ann.text
                );
            }
        }
        for patch in &ax.patches {
            if let PatchSpec::Circle { alpha, .. } = patch {
                assert!(alpha.is_finite());
            }
        }
        assert!(ax.annotations.iter().any(|a| a.text == "7.5\u{00b0}"));
        assert!(ax.annotations.iter().any(|a| a.text == "22.5\u{00b0}"));

        let mut ipf_ax = test_axes();
        apply_ipf_triangle(
            &mut ipf_ax,
            &[],
            &IpfTriangleConfig {
                facecolor: Some(Color {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: f32::NAN,
                }),
                ..IpfTriangleConfig::default()
            },
            &theme,
        );
        for patch in &ipf_ax.patches {
            if let PatchSpec::Polygon { alpha, .. } = patch {
                assert!(alpha.is_finite());
            }
        }
    }

    #[test]
    fn small_circle_n_pts_one_and_near_vertical_precision() {
        // n_pts == 1 with half_angle_deg > 0 returns a point ON the small circle, not the axis.
        let axis_pt = project_plunge_trend(30.0, 45.0, StereonetKind::Wulff);
        let segs = small_circle(30.0, 45.0, 25.0, StereonetKind::Wulff, 1);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].len(), 1);
        let p = segs[0][0];
        let dist_from_axis = (p[0] - axis_pt[0]).hypot(p[1] - axis_pt[1]);
        assert!(
            dist_from_axis > 0.1,
            "n_pts=1 returned cone axis instead of circle point"
        );

        // Recover 3D unit vector via inverse Wulff stereographic projection and verify angle == 25 deg.
        let r2 = p[0] * p[0] + p[1] * p[1];
        let u3 = [
            2.0 * p[0] / (1.0 + r2),
            2.0 * p[1] / (1.0 + r2),
            (1.0 - r2) / (1.0 + r2),
        ];
        let c3 = plunge_trend_to_unit_vec(30.0, 45.0);
        let angle_deg = dot(u3, c3).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            (angle_deg - 25.0).abs() < 1e-10,
            "expected 25 deg, got {angle_deg}"
        );

        // Near-vertical axis maintains precision in cos_phi.
        let near_vert = small_circle(30.0, 89.99999, 20.0, StereonetKind::Wulff, 65);
        assert_eq!(near_vert.len(), 1);
        let c_nv = plunge_trend_to_unit_vec(30.0, 89.99999);
        for &[x, y] in &near_vert[0] {
            let rr = x * x + y * y;
            let v3 = [
                2.0 * x / (1.0 + rr),
                2.0 * y / (1.0 + rr),
                (1.0 - rr) / (1.0 + rr),
            ];
            let ang = dot(v3, c_nv).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                (ang - 20.0).abs() < 1e-9,
                "near-vertical small circle angle drift: {ang}"
            );
        }
    }
}
