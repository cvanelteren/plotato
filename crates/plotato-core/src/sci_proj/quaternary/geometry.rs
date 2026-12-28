use crate::CoreError;
use crate::spec::AxesSpec;
use crate::ternary::is_dark_theme;
use plotato_style::{Color, LineStyle, MarkerShape, Theme};
use serde::{Deserialize, Serialize};

/// Height of a unit-edge regular tetrahedron (`sqrt(2 / 3)`).
pub const TET_HEIGHT: f64 = 0.816_496_580_927_726;

/// Z-coordinate of the horizontal base triangle `(A, B, C)` (`-sqrt(2 / 3) / 4`),
/// centering the tetrahedron centroid at the origin `(0, 0, 0)`.
pub const TET_BASE_Z: f64 = -0.25 * TET_HEIGHT;

/// Z-coordinate of the top apex vertex `D` (`3 * sqrt(2 / 3) / 4`).
pub const TET_APEX_Z: f64 = 0.75 * TET_HEIGHT;

/// Circumradius of the centered unit-edge regular tetrahedron (`sqrt(3 / 8)`).
pub const TET_CIRCUMRADIUS: f64 = TET_APEX_Z;

/// Default camera azimuth angle in degrees (`-45.0`), giving a balanced isometric-like view.
pub const DEFAULT_AZIM_DEG: f64 = -45.0;

/// Default camera elevation angle in degrees (`20.0`), looking slightly down onto the base triangle.
pub const DEFAULT_ELEV_DEG: f64 = 20.0;

const SQRT3_OVER_6: f64 = 0.288_675_134_594_812_9;
const SQRT3_OVER_3: f64 = 2.0 * SQRT3_OVER_6;
const SQRT3_OVER_2: f64 = 3.0 * SQRT3_OVER_6;

/// Canonical 3D vertices `[A, B, C, D]` of the centered unit-edge regular tetrahedron.
///
/// - `A` (index `0`): front-left base vertex `(-0.5, -sqrt(3)/6, -H/4)`
/// - `B` (index `1`): front-right base vertex `(+0.5, -sqrt(3)/6, -H/4)`
/// - `C` (index `2`): back base vertex `(0.0, +sqrt(3)/3, -H/4)`
/// - `D` (index `3`): top apex vertex `(0.0, 0.0, +3H/4)`
pub const TET_VERTICES: [[f64; 3]; 4] = [
    [-0.5, -SQRT3_OVER_6, TET_BASE_Z],
    [0.5, -SQRT3_OVER_6, TET_BASE_Z],
    [0.0, SQRT3_OVER_3, TET_BASE_Z],
    [0.0, 0.0, TET_APEX_Z],
];

/// The 6 edges of the tetrahedron as pairs of vertex indices into [`TET_VERTICES`].
pub const TET_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// The 4 triangular faces of the tetrahedron as triples of vertex indices into [`TET_VERTICES`].
///
/// Face `k` is opposite vertex `3 - k`:
/// - Face `0`: `(A, B, C)` opposite `D` (base triangle)
/// - Face `1`: `(A, B, D)` opposite `C`
/// - Face `2`: `(A, C, D)` opposite `B`
/// - Face `3`: `(B, C, D)` opposite `A`
pub const TET_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

/// Configuration for a 4-component quaternary tetrahedral diagram frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuaternaryConfig {
    /// Camera azimuth angle in degrees (default `-45.0`).
    pub azim_deg: f64,
    /// Camera elevation angle in degrees (default `20.0`).
    pub elev_deg: f64,
    /// Labels for components `[A, B, C, D]` placed near the four vertices.
    /// Empty or whitespace-only entries are omitted.
    pub labels: [String; 4],
    /// Whether to draw subtle ternary gridlines on back-facing (interior-visible) faces.
    pub show_grid: bool,
    /// Number of equal intervals along each face edge for gridlines (clamped to `>= 2`).
    pub grid_steps: usize,
    /// Optional color for tetrahedron wireframe edges (defaults to theme-adaptive ink).
    pub edge_color: Option<Color>,
    /// Linewidth in pt for front (visible) solid edges (default `1.25`).
    pub front_edge_width: f64,
    /// Linewidth in pt for back (occluded) dashed edges (default `0.95`).
    pub back_edge_width: f64,
    /// Opacity `[0.0, 1.0]` for back (occluded) dashed edges (default `0.55`).
    pub back_edge_alpha: f32,
    /// Optional color for interior face gridlines (defaults to theme grid color).
    pub grid_color: Option<Color>,
    /// Linewidth in pt for face gridlines (default `0.55`).
    pub grid_width: f64,
    /// Opacity `[0.0, 1.0]` for face gridlines (default `0.24`).
    pub grid_alpha: f32,
    /// Optional color for vertex labels (defaults to `theme.label_color`).
    pub label_color: Option<Color>,
    /// Font size in pt for vertex labels (default `9.5`).
    pub label_fontsize: f64,
    /// Fractional padding around the projected bounding box (default `0.22`).
    pub pad_frac: f64,
}

impl Default for QuaternaryConfig {
    fn default() -> Self {
        Self {
            azim_deg: DEFAULT_AZIM_DEG,
            elev_deg: DEFAULT_ELEV_DEG,
            labels: [
                "A".to_string(),
                "B".to_string(),
                "C".to_string(),
                "D".to_string(),
            ],
            show_grid: true,
            grid_steps: 5,
            edge_color: None,
            front_edge_width: 1.25,
            back_edge_width: 0.95,
            back_edge_alpha: 0.55,
            grid_color: None,
            grid_width: 0.55,
            grid_alpha: 0.24,
            label_color: None,
            label_fontsize: 9.5,
            pad_frac: 0.22,
        }
    }
}

/// Configuration for [`apply_quaternary_scatter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuaternaryScatterConfig {
    /// Camera azimuth angle in degrees (default `-45.0`).
    pub azim_deg: f64,
    /// Camera elevation angle in degrees (default `20.0`).
    pub elev_deg: f64,
    /// Optional solid marker color (defaults to next color in `theme.cycle`).
    pub color: Option<Color>,
    /// Optional per-point scalar values mapped through `colormap` (reordered with depth sort).
    pub c_values: Option<Vec<f64>>,
    /// Optional colormap name used when `c_values` is `Some`.
    pub colormap: Option<String>,
    /// Optional lower color normalization bound.
    pub vmin: Option<f64>,
    /// Optional upper color normalization bound.
    pub vmax: Option<f64>,
    /// Optional per-point marker areas in pt^2 (reordered with depth sort).
    pub sizes: Option<Vec<f64>>,
    /// Uniform marker area in pt^2 when `sizes` is `None` (default `36.0`).
    pub marker_size: f64,
    /// Marker shape (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Optional marker outline color.
    pub edgecolor: Option<Color>,
    /// Marker outline width in pt (default `0.6`).
    pub edgewidth: f64,
    /// Marker opacity `[0.0, 1.0]` (default `0.9`).
    pub alpha: f32,
    /// Optional legend label.
    pub label: Option<String>,
    /// Whether to draw vertical drop-lines from each point down to the base `(A, B, C)` triangle.
    pub drop_lines: bool,
    /// Optional drop-line color (defaults to the resolved point color).
    pub drop_line_color: Option<Color>,
    /// Drop-line width in pt (default `0.7`).
    pub drop_line_width: f64,
    /// Drop-line dash style (default [`LineStyle::Dotted`]).
    pub drop_line_style: LineStyle,
    /// Drop-line opacity `[0.0, 1.0]` (default `0.45`).
    pub drop_line_alpha: f32,
    /// Optional subtle depth cue scaling marker area by `1 + depth_size_scale * (depth / R)`
    /// (default `0.0`, disabled).
    pub depth_size_scale: f64,
    /// Optional z-order for the scatter series (default `12`).
    pub zorder: Option<i32>,
}

impl Default for QuaternaryScatterConfig {
    fn default() -> Self {
        Self {
            azim_deg: DEFAULT_AZIM_DEG,
            elev_deg: DEFAULT_ELEV_DEG,
            color: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            sizes: None,
            marker_size: 36.0,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 0.9,
            label: None,
            drop_lines: false,
            drop_line_color: None,
            drop_line_width: 0.7,
            drop_line_style: LineStyle::Dotted,
            drop_line_alpha: 0.45,
            depth_size_scale: 0.0,
            zorder: None,
        }
    }
}

impl QuaternaryScatterConfig {
    /// Construct a scatter configuration inheriting the camera angles from a [`QuaternaryConfig`].
    pub fn from_frame(frame: &QuaternaryConfig) -> Self {
        Self {
            azim_deg: frame.azim_deg,
            elev_deg: frame.elev_deg,
            ..Self::default()
        }
    }
}

/// Configuration for [`apply_quaternary_line`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuaternaryLineConfig {
    /// Camera azimuth angle in degrees (default `-45.0`).
    pub azim_deg: f64,
    /// Camera elevation angle in degrees (default `20.0`).
    pub elev_deg: f64,
    /// Optional line color (defaults to next color in `theme.cycle`).
    pub color: Option<Color>,
    /// Linewidth in pt (default `1.5`).
    pub linewidth: f64,
    /// Line dash style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Optional marker placed on vertices along the path (default [`MarkerShape::None`]).
    pub marker: MarkerShape,
    /// Marker size in pt when `marker != MarkerShape::None` (default `4.5`).
    pub markersize: f64,
    /// Line opacity `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional legend label.
    pub label: Option<String>,
    /// Optional z-order (default `10`).
    pub zorder: Option<i32>,
}

impl Default for QuaternaryLineConfig {
    fn default() -> Self {
        Self {
            azim_deg: DEFAULT_AZIM_DEG,
            elev_deg: DEFAULT_ELEV_DEG,
            color: None,
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 4.5,
            alpha: 1.0,
            label: None,
            zorder: None,
        }
    }
}

impl QuaternaryLineConfig {
    /// Construct a line configuration inheriting the camera angles from a [`QuaternaryConfig`].
    pub fn from_frame(frame: &QuaternaryConfig) -> Self {
        Self {
            azim_deg: frame.azim_deg,
            elev_deg: frame.elev_deg,
            ..Self::default()
        }
    }
}

#[inline]
pub(super) fn sanitize_camera(azim_deg: f64, elev_deg: f64) -> (f64, f64) {
    let azim = if azim_deg.is_finite() {
        azim_deg
    } else {
        DEFAULT_AZIM_DEG
    };
    let elev = if elev_deg.is_finite() {
        elev_deg
    } else {
        DEFAULT_ELEV_DEG
    };
    (azim, elev)
}

#[inline]
pub(super) fn is_dark_axes(ax: &AxesSpec, theme: &Theme) -> bool {
    if let Some(bg) = ax.config.facecolor {
        let luma = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
        luma < 0.45
    } else {
        is_dark_theme(theme)
    }
}

#[inline]
pub(super) fn lerp3(p0: [f64; 3], p1: [f64; 3], t: f64) -> [f64; 3] {
    let s = 1.0 - t;
    [
        s * p0[0] + t * p1[0],
        s * p0[1] + t * p1[1],
        s * p0[2] + t * p1[2],
    ]
}

pub(super) fn validate_quad_lengths(
    kind: &str,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
) -> Result<(), CoreError> {
    if a.len() != b.len() || b.len() != c.len() || c.len() != d.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "quaternary {kind} length mismatch: a={}, b={}, c={}, d={}",
            a.len(),
            b.len(),
            c.len(),
            d.len()
        )));
    }
    Ok(())
}

/// Convert 4-component barycentric coordinates `(a, b, c, d)` into 3D Cartesian coordinates
/// `[x, y, z]` on or inside the centered unit-edge regular tetrahedron [`TET_VERTICES`].
///
/// The weights are normalized by `a + b + c + d` whenever `|a + b + c + d| > 1e-12`, so
/// fractions (`sum = 1`), percentages (`sum = 100`), or unnormalized positive weights all
/// map identically. A degenerate all-zero input safely returns the centroid `[0.0, 0.0, 0.0]`,
/// while any non-finite input propagates `[f64::NAN; 3]`.
#[inline]
pub fn barycentric4_to_3d(a: f64, b: f64, c: f64, d: f64) -> [f64; 3] {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return [f64::NAN; 3];
    }
    let total = a + b + c + d;
    if !total.is_finite() {
        return [f64::NAN; 3];
    }
    if total.abs() <= 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let inv = 1.0 / total;
    let na = a * inv;
    let nb = b * inv;
    let nc = c * inv;
    let nd = d * inv;

    let [va, vb, vc, vd] = TET_VERTICES;
    [
        na * va[0] + nb * vb[0] + nc * vc[0] + nd * vd[0],
        na * va[1] + nb * vb[1] + nc * vc[1] + nd * vd[1],
        na * va[2] + nb * vb[2] + nc * vc[2] + nd * vd[2],
    ]
}

/// Invert 3D Cartesian coordinates `[x, y, z]` back to unit-sum barycentric coordinates
/// `[a, b, c, d]` relative to [`TET_VERTICES`].
#[inline]
pub fn cartesian3d_to_barycentric4(p: [f64; 3]) -> [f64; 4] {
    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
        return [f64::NAN; 4];
    }
    let d = p[2] / TET_HEIGHT + 0.25;
    let c = (p[1] + (1.0 - d) * SQRT3_OVER_6) / SQRT3_OVER_2;
    let half_ab = 0.5 * (1.0 - c - d);
    let a = half_ab - p[0];
    let b = half_ab + p[0];
    [a, b, c, d]
}

/// Orthonormal orthographic projection of a 3D point `p = [x, y, z]` to 2D screen coordinates
/// plus viewer-facing depth.
///
/// Returns `([u, v], depth)` where:
/// - `u` points right in screen space,
/// - `v` points up in screen space,
/// - `depth = dot(p, eye_dir)` is the signed coordinate along the camera view direction
///   (larger `depth` = closer to the viewer; sorting in ascending `depth` order yields exact
///   back-to-front painter's order).
///
/// The orthonormal basis `(right, up, view)` has determinant `+1`, preserves Euclidean norms
/// (`u^2 + v^2 + depth^2 == ||p||^2`), and is singularity-free at all elevation angles
/// including `elev_deg = +-90.0`. Non-finite camera angles fall back to defaults.
#[inline]
pub fn project_tet_3d(p: [f64; 3], azim_deg: f64, elev_deg: f64) -> ([f64; 2], f64) {
    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
        return ([f64::NAN, f64::NAN], f64::NAN);
    }
    let (azim, elev) = sanitize_camera(azim_deg, elev_deg);
    let (sin_a, cos_a) = azim.to_radians().sin_cos();
    let (sin_e, cos_e) = elev.to_radians().sin_cos();

    let right = [-sin_a, cos_a, 0.0];
    let up = [-sin_e * cos_a, -sin_e * sin_a, cos_e];
    let view = [cos_e * cos_a, cos_e * sin_a, sin_e];

    let u = p[0] * right[0] + p[1] * right[1] + p[2] * right[2];
    let v = p[0] * up[0] + p[1] * up[1] + p[2] * up[2];
    let depth = p[0] * view[0] + p[1] * view[1] + p[2] * view[2];
    ([u, v], depth)
}

/// Classify all 6 tetrahedron edges as `(v0, v1, is_back)` for the given camera angles.
///
/// Because a centered regular tetrahedron is convex and each face's outward unit normal equals
/// `-V_opp / R`, the face opposite vertex `opp` is back-facing whenever `depth(V_opp) > 0`.
/// An edge `(i, j)` is occluded (a back edge) if and only if both of its adjacent faces (opposite
/// the remaining two vertices `k` and `l`) are strictly back-facing.
pub fn classify_tet_edges(azim_deg: f64, elev_deg: f64) -> [(usize, usize, bool); 6] {
    let depths = TET_VERTICES.map(|v| project_tet_3d(v, azim_deg, elev_deg).1);
    TET_EDGES.map(|(i, j)| {
        let is_back = (0..4)
            .filter(|&v| v != i && v != j)
            .all(|v| depths[v] > 1e-9);
        (i, j, is_back)
    })
}
