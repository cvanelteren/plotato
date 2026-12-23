//! 4-component quaternary tetrahedral phase and mixture diagrams projected cleanly to 2D.
//!
//! Uses a centered unit-edge regular tetrahedron in 3D with a singularity-free orthonormal
//! orthographic camera (`azim_deg`, `elev_deg`) and emits standard [`SeriesSpec`] and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU PNG, Typst, and HTML
//! backends render identically:
//! - [`barycentric4_to_3d`] maps 4-component barycentric coordinates `(a, b, c, d)` (auto-normalized
//!   to unit sum) to 3D Cartesian coordinates on/inside the regular tetrahedron.
//! - [`project_tet_3d`] applies an orthonormal orthographic camera projection returning 2D screen
//!   coordinates and signed viewer-facing depth for exact back-to-front sorting.
//! - [`apply_quaternary_frame`] configures equal-aspect hidden-spine axes and draws subtle interior
//!   face gridlines, depth-classified dashed back edges, solid front edges, and vertex labels.
//! - [`apply_quaternary_scatter`] renders back-to-front depth-sorted scatter points with optional
//!   vertical drop-lines to the base `(A, B, C)` triangle.
//! - [`apply_quaternary_line`] renders NaN-safe projected 3D composition paths inside the simplex.

use super::{
    StrokeSpec, configure_hidden_cartesian_axes, outward_align, positive_or, push_annotation,
    push_line, push_marked_line, sanitize_alpha, theme_color,
};
use crate::CoreError;
use crate::spec::{AxesSpec, SeriesSpec};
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
fn sanitize_camera(azim_deg: f64, elev_deg: f64) -> (f64, f64) {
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
fn is_dark_axes(ax: &AxesSpec, theme: &Theme) -> bool {
    if let Some(bg) = ax.config.facecolor {
        let luma = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
        luma < 0.45
    } else {
        is_dark_theme(theme)
    }
}

#[inline]
fn lerp3(p0: [f64; 3], p1: [f64; 3], t: f64) -> [f64; 3] {
    let s = 1.0 - t;
    [
        s * p0[0] + t * p1[0],
        s * p0[1] + t * p1[1],
        s * p0[2] + t * p1[2],
    ]
}

fn validate_quad_lengths(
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

/// Configure `ax` as a 4-component quaternary tetrahedral diagram and emit its interior face
/// gridlines, depth-classified dashed back edges, solid front edges, and vertex labels natively
/// into [`AxesSpec`].
pub fn apply_quaternary_frame(ax: &mut AxesSpec, cfg: &QuaternaryConfig, theme: &Theme) {
    let (azim, elev) = sanitize_camera(cfg.azim_deg, cfg.elev_deg);
    let dark = is_dark_axes(ax, theme);

    let edge_col = theme_color(
        cfg.edge_color,
        dark,
        (0xc8, 0xb8, 0xaa),
        theme.axes_edgecolor,
    );
    let grid_col = theme_color(cfg.grid_color, dark, (0x8f, 0x7b, 0x70), theme.grid_color);
    let label_col = cfg.label_color.unwrap_or(theme.label_color);

    let front_lw = positive_or(cfg.front_edge_width, 1.25);
    let back_lw = positive_or(cfg.back_edge_width, 0.95);
    let grid_lw = positive_or(cfg.grid_width, 0.55);
    let label_fs = positive_or(cfg.label_fontsize, 9.5);
    let back_alpha = sanitize_alpha(cfg.back_edge_alpha, 0.55);
    let grid_alpha = sanitize_alpha(cfg.grid_alpha, 0.24);
    let pad_frac = if cfg.pad_frac.is_finite() {
        cfg.pad_frac.clamp(0.05, 1.0)
    } else {
        0.22
    };

    // Project all 4 vertices once.
    let mut proj_xy = [[0.0_f64; 2]; 4];
    let mut proj_depth = [0.0_f64; 4];
    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);

    for (k, &v3) in TET_VERTICES.iter().enumerate() {
        let (xy, d) = project_tet_3d(v3, azim, elev);
        proj_xy[k] = xy;
        proj_depth[k] = d;
        umin = umin.min(xy[0]);
        umax = umax.max(xy[0]);
        vmin = vmin.min(xy[1]);
        vmax = vmax.max(xy[1]);
    }

    // Configure equal-aspect bounds and hide standard Cartesian spines, ticks, and grid.
    let pad = (umax - umin).max(vmax - vmin).max(0.5) * pad_frac;
    configure_hidden_cartesian_axes(ax, (umin - pad, umax + pad), (vmin - pad, vmax + pad));

    // 1. Subtle ternary gridlines on back-facing (interior-visible) faces.
    if cfg.show_grid && grid_alpha > 0.0 {
        let steps = cfg.grid_steps.max(2);
        let grid_stroke = StrokeSpec::solid(grid_col, grid_lw, grid_alpha, 2);
        for (face_idx, &[i, j, k]) in TET_FACES.iter().enumerate() {
            if proj_depth[3 - face_idx] <= 1e-9 {
                continue;
            }
            let (vi, vj, vk) = (TET_VERTICES[i], TET_VERTICES[j], TET_VERTICES[k]);
            for s in 1..steps {
                let t = 1.0 - (s as f64 / steps as f64);
                for (p0, p1) in [
                    (lerp3(vi, vj, t), lerp3(vi, vk, t)),
                    (lerp3(vj, vi, t), lerp3(vj, vk, t)),
                    (lerp3(vk, vi, t), lerp3(vk, vj, t)),
                ] {
                    let (q0, _) = project_tet_3d(p0, azim, elev);
                    let (q1, _) = project_tet_3d(p1, azim, elev);
                    push_line(
                        ax,
                        vec![q0[0], q1[0]],
                        vec![q0[1], q1[1]],
                        None,
                        grid_stroke,
                    );
                }
            }
        }
    }

    // 2. Depth-classified edges: back edges dashed (z=4), front edges solid (z=6).
    let mut classified = classify_tet_edges(azim, elev);
    classified.sort_by(|&(a0, a1, ab), &(b0, b1, bb)| {
        let da = 0.5 * (proj_depth[a0] + proj_depth[a1]);
        let db = 0.5 * (proj_depth[b0] + proj_depth[b1]);
        bb.cmp(&ab).then_with(|| da.total_cmp(&db))
    });

    for (i, j, is_back) in classified {
        let (p0, p1) = (proj_xy[i], proj_xy[j]);
        let stroke = if is_back {
            StrokeSpec::new(edge_col, back_lw, LineStyle::Dashed, back_alpha, 4)
        } else {
            StrokeSpec::solid(edge_col, front_lw, 0.95, 6)
        };
        push_line(ax, vec![p0[0], p1[0]], vec![p0[1], p1[1]], None, stroke);
    }

    // 3. Outward-positioned vertex labels for components A, B, C, D.
    // Cap offset strictly inside `pad` so small `pad_frac` never pushes labels outside xlim/ylim.
    let label_offset = 0.075_f64.min(0.6 * pad);
    for (k, text) in cfg.labels.iter().enumerate() {
        if text.trim().is_empty() {
            continue;
        }
        let [u, v] = proj_xy[k];
        let r = u.hypot(v);
        let (dx, dy) = if r > 1e-6 { (u / r, v / r) } else { (0.0, 1.0) };
        let (align, valign) = outward_align(dx, dy, 0.35);
        push_annotation(
            ax,
            text.clone(),
            [u + dx * label_offset, v + dy * label_offset],
            label_col,
            label_fs,
            align,
            valign,
        );
    }
}

/// Plot 4-component quaternary compositions `(a, b, c, d)` as back-to-front depth-sorted
/// scatter points with optional vertical drop-lines to the base `(A, B, C)` triangle.
///
/// Non-finite compositions are skipped gracefully. Returns the number of plotted points.
pub fn apply_quaternary_scatter(
    ax: &mut AxesSpec,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    cfg: &QuaternaryScatterConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    validate_quad_lengths("scatter", a, b, c, d)?;
    if let Some(ref cv) = cfg.c_values
        && cv.len() != a.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "quaternary scatter c_values length {} != data length {}",
            cv.len(),
            a.len()
        )));
    }
    if let Some(ref sz) = cfg.sizes
        && sz.len() != a.len()
        && sz.len() != 1
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "quaternary scatter sizes length {} != data length {}",
            sz.len(),
            a.len()
        )));
    }
    if !cfg.marker_size.is_finite() || cfg.marker_size <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary scatter marker_size must be finite and > 0, got {}",
            cfg.marker_size
        )));
    }
    if !cfg.edgewidth.is_finite() || cfg.edgewidth < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary scatter edgewidth must be finite and >= 0, got {}",
            cfg.edgewidth
        )));
    }
    if cfg.drop_lines && (!cfg.drop_line_width.is_finite() || cfg.drop_line_width <= 0.0) {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary scatter drop_line_width must be finite and > 0, got {}",
            cfg.drop_line_width
        )));
    }
    if a.is_empty() {
        return Ok(0);
    }

    let (azim, elev) = sanitize_camera(cfg.azim_deg, cfg.elev_deg);
    let depth_scale = if cfg.depth_size_scale.is_finite() && cfg.depth_size_scale > 0.0 {
        cfg.depth_size_scale.clamp(0.0, 0.75)
    } else {
        0.0
    };

    struct ProjectedPoint {
        orig_idx: usize,
        p3: [f64; 3],
        xy: [f64; 2],
        depth: f64,
        size: f64,
        c_val: Option<f64>,
    }

    let mut pts = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        let p3 = barycentric4_to_3d(a[i], b[i], c[i], d[i]);
        if !p3[0].is_finite() || !p3[1].is_finite() || !p3[2].is_finite() {
            continue;
        }
        let (xy, depth) = project_tet_3d(p3, azim, elev);
        if !xy[0].is_finite() || !xy[1].is_finite() || !depth.is_finite() {
            continue;
        }
        let raw_size = match cfg.sizes.as_deref() {
            Some([single]) => *single,
            Some(slice) => slice[i],
            None => cfg.marker_size,
        };
        let base_size = positive_or(raw_size, cfg.marker_size);
        let final_size = if depth_scale > 0.0 {
            let d_norm = (depth / TET_CIRCUMRADIUS).clamp(-1.0, 1.0);
            base_size * (1.0 + depth_scale * d_norm).max(0.25)
        } else {
            base_size
        };
        pts.push(ProjectedPoint {
            orig_idx: i,
            p3,
            xy,
            depth,
            size: final_size,
            c_val: cfg.c_values.as_ref().map(|cv| cv[i]),
        });
    }

    if pts.is_empty() {
        return Ok(0);
    }

    // Back-to-front painter's sort: smallest depth (farthest back) drawn first,
    // largest depth (closest to viewer) drawn last.
    pts.sort_by(|lhs, rhs| {
        lhs.depth
            .total_cmp(&rhs.depth)
            .then_with(|| lhs.orig_idx.cmp(&rhs.orig_idx))
    });

    let has_c = cfg.c_values.is_some();
    let col = cfg.color.unwrap_or_else(|| {
        if has_c {
            theme_color(
                None,
                is_dark_axes(ax, theme),
                (0xc8, 0xb8, 0xaa),
                theme.axes_edgecolor,
            )
        } else {
            ax.next_cycle_color(theme)
        }
    });
    let alpha = sanitize_alpha(cfg.alpha, 0.9);
    let base_z = cfg.zorder.unwrap_or(12);

    // Optional vertical drop-lines down to the base (A, B, C) triangle.
    if cfg.drop_lines {
        let drop_stroke = StrokeSpec::new(
            cfg.drop_line_color.unwrap_or(col),
            cfg.drop_line_width,
            cfg.drop_line_style,
            sanitize_alpha(cfg.drop_line_alpha, 0.45),
            base_z.saturating_sub(1),
        );
        for pt in &pts {
            if (pt.p3[2] - TET_BASE_Z).abs() <= 1e-9 {
                continue;
            }
            let (base_xy, _) = project_tet_3d([pt.p3[0], pt.p3[1], TET_BASE_Z], azim, elev);
            if base_xy[0].is_finite() && base_xy[1].is_finite() {
                push_line(
                    ax,
                    vec![pt.xy[0], base_xy[0]],
                    vec![pt.xy[1], base_xy[1]],
                    None,
                    drop_stroke,
                );
            }
        }
    }

    let n = pts.len();
    let xs = pts.iter().map(|pt| pt.xy[0]).collect();
    let ys = pts.iter().map(|pt| pt.xy[1]).collect();
    let sizes = pts.iter().map(|pt| pt.size).collect();
    let c_values = has_c.then(|| pts.iter().filter_map(|pt| pt.c_val).collect());

    ax.series.push(SeriesSpec::Scatter {
        x: xs,
        y: ys,
        sizes,
        color: col,
        c_values,
        colormap: cfg.colormap.clone(),
        vmin: cfg.vmin,
        vmax: cfg.vmax,
        marker: cfg.marker,
        edgecolor: cfg.edgecolor,
        edgewidth: cfg.edgewidth,
        alpha,
        label: cfg.label.clone(),
        zorder: base_z,
        source_len: None,
        source_indices: None,
    });

    Ok(n)
}

/// Plot a 4-component quaternary composition path `(a, b, c, d)` inside the projected tetrahedron.
///
/// Non-finite points split the path cleanly into contiguous finite segments (with the legend label
/// attached only to the first emitted segment). Returns the total number of finite vertices plotted.
pub fn apply_quaternary_line(
    ax: &mut AxesSpec,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    cfg: &QuaternaryLineConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    validate_quad_lengths("line", a, b, c, d)?;
    if !cfg.linewidth.is_finite() || cfg.linewidth <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary line linewidth must be finite and > 0, got {}",
            cfg.linewidth
        )));
    }
    if !cfg.markersize.is_finite() || cfg.markersize < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary line markersize must be finite and >= 0, got {}",
            cfg.markersize
        )));
    }
    if a.is_empty() {
        return Ok(0);
    }

    let (azim, elev) = sanitize_camera(cfg.azim_deg, cfg.elev_deg);

    let mut segments: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut cur_x = Vec::new();
    let mut cur_y = Vec::new();

    for i in 0..a.len() {
        let p3 = barycentric4_to_3d(a[i], b[i], c[i], d[i]);
        let (xy, depth) = project_tet_3d(p3, azim, elev);
        if xy[0].is_finite() && xy[1].is_finite() && depth.is_finite() {
            cur_x.push(xy[0]);
            cur_y.push(xy[1]);
        } else if !cur_x.is_empty() {
            segments.push((std::mem::take(&mut cur_x), std::mem::take(&mut cur_y)));
        }
    }
    if !cur_x.is_empty() {
        segments.push((cur_x, cur_y));
    }

    let min_len = if cfg.marker == MarkerShape::None {
        2
    } else {
        1
    };
    segments.retain(|(sx, _)| sx.len() >= min_len);
    if segments.is_empty() {
        return Ok(0);
    }

    let stroke = StrokeSpec::new(
        cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme)),
        cfg.linewidth,
        cfg.linestyle,
        sanitize_alpha(cfg.alpha, 1.0),
        cfg.zorder.unwrap_or(10),
    );

    let mut total_pts = 0usize;
    let mut emitted_label = false;
    for (sx, sy) in segments {
        total_pts += sx.len();
        let label = (!emitted_label)
            .then(|| {
                emitted_label = true;
                cfg.label.clone()
            })
            .flatten();
        push_marked_line(ax, sx, sy, label, stroke, cfg.marker, cfg.markersize);
    }

    Ok(total_pts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale::ScaleKind;
    use crate::sci_proj::test_axes as make_axes;
    use plotato_style::SpineVisibility;

    fn dist3(p: [f64; 3], q: [f64; 3]) -> f64 {
        let dx = p[0] - q[0];
        let dy = p[1] - q[1];
        let dz = p[2] - q[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    #[test]
    fn vertex_mapping_is_unit_edge_regular_tetrahedron_centered_at_origin() {
        let pure = [
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ];
        let mut pts = [[0.0_f64; 3]; 4];
        for (idx, &(a, b, c, d)) in pure.iter().enumerate() {
            let p = barycentric4_to_3d(a, b, c, d);
            pts[idx] = p;
            for k in 0..3 {
                assert!(
                    (p[k] - TET_VERTICES[idx][k]).abs() < 1e-12,
                    "vertex {idx} axis {k}: got {}, expected {}",
                    p[k],
                    TET_VERTICES[idx][k]
                );
            }
            // All vertices are equidistant from the origin (circumradius = sqrt(3/8)).
            let r = dist3(p, [0.0, 0.0, 0.0]);
            assert!(
                (r - TET_CIRCUMRADIUS).abs() < 1e-12,
                "vertex {idx} radius {r} != {TET_CIRCUMRADIUS}"
            );
            // Round-trip back to barycentric coordinates.
            let rt = cartesian3d_to_barycentric4(p);
            let expected = [a, b, c, d];
            for k in 0..4 {
                assert!(
                    (rt[k] - expected[k]).abs() < 1e-12,
                    "roundtrip vertex {idx} comp {k}: got {}, expected {}",
                    rt[k],
                    expected[k]
                );
            }
        }

        // All 6 pairwise edge lengths must equal exactly 1.0.
        for &(i, j) in &TET_EDGES {
            let len = dist3(pts[i], pts[j]);
            assert!((len - 1.0).abs() < 1e-12, "edge ({i},{j}) length = {len}");
        }

        // Centroid (0.25, 0.25, 0.25, 0.25) maps to the origin.
        let centroid = barycentric4_to_3d(0.25, 0.25, 0.25, 0.25);
        assert!(dist3(centroid, [0.0, 0.0, 0.0]) < 1e-12);
    }

    #[test]
    fn normalization_invariance_and_edge_cases() {
        let base = barycentric4_to_3d(0.15, 0.25, 0.35, 0.25);
        for scale in [100.0, 1000.0, 0.01, 7.5] {
            let scaled = barycentric4_to_3d(0.15 * scale, 0.25 * scale, 0.35 * scale, 0.25 * scale);
            assert!(
                dist3(base, scaled) < 1e-12,
                "scale={scale} broke normalization invariance"
            );
        }

        // Round-trip on an arbitrary interior composition.
        let rt = cartesian3d_to_barycentric4(base);
        assert!((rt[0] - 0.15).abs() < 1e-12);
        assert!((rt[1] - 0.25).abs() < 1e-12);
        assert!((rt[2] - 0.35).abs() < 1e-12);
        assert!((rt[3] - 0.25).abs() < 1e-12);

        // Zero sum falls back safely to origin without NaN.
        let z = barycentric4_to_3d(0.0, 0.0, 0.0, 0.0);
        assert_eq!(z, [0.0, 0.0, 0.0]);

        // Non-finite input propagates NaN cleanly without panicking.
        let nan_pt = barycentric4_to_3d(f64::NAN, 0.3, 0.3, 0.4);
        assert!(nan_pt.iter().all(|v| v.is_nan()));
        let inf_pt = barycentric4_to_3d(f64::INFINITY, 0.3, 0.3, 0.4);
        assert!(inf_pt.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn orthographic_projection_is_orthonormal_and_pole_safe() {
        let p = [0.23, -0.41, 0.19];
        let norm_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];

        for &(azim, elev) in &[
            (-45.0, 20.0),
            (-90.0, 0.0),
            (35.0, 90.0),
            (120.0, -90.0),
            (180.0, -30.0),
            (f64::NAN, f64::INFINITY),
        ] {
            let ([u, v], depth) = project_tet_3d(p, azim, elev);
            assert!(u.is_finite() && v.is_finite() && depth.is_finite());
            let proj_norm_sq = u * u + v * v + depth * depth;
            assert!(
                (proj_norm_sq - norm_sq).abs() < 1e-12,
                "norm not preserved at azim={azim}, elev={elev}"
            );
        }

        // Looking straight from -Y toward +Y (azim=-90, elev=0): +X -> +u, +Z -> +v, -Y -> +depth.
        let ([u, v], depth) = project_tet_3d([1.0, -2.0, 3.0], -90.0, 0.0);
        assert!((u - 1.0).abs() < 1e-12);
        assert!((v - 3.0).abs() < 1e-12);
        assert!((depth - 2.0).abs() < 1e-12);
    }

    #[test]
    fn frame_classifies_back_and_front_edges_and_emits_valid_spec() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();
        let cfg = QuaternaryConfig {
            labels: [
                "Fe".to_string(),
                "Cr".to_string(),
                "Ni".to_string(),
                "Mo".to_string(),
            ],
            ..QuaternaryConfig::default()
        };

        apply_quaternary_frame(&mut ax, &cfg, &theme);
        ax.validate().expect("frame should produce valid AxesSpec");

        assert_eq!(ax.config.aspect, Some(1.0));
        assert_eq!(ax.config.grid_x, Some(false));
        assert_eq!(ax.config.grid_y, Some(false));
        assert_eq!(
            ax.config.spines,
            Some(SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            })
        );
        assert_eq!(ax.annotations.len(), 4);
        assert!(ax.annotations.iter().any(|a| a.text == "Fe"));
        assert!(ax.annotations.iter().any(|a| a.text == "Mo"));

        // At default (-45, 20), edge A-C (0, 2) is occluded (dashed) and the other 5 are solid.
        let classified = classify_tet_edges(cfg.azim_deg, cfg.elev_deg);
        let back_count = classified.iter().filter(|&&(_, _, b)| b).count();
        let front_count = classified.iter().filter(|&&(_, _, b)| !b).count();
        assert_eq!(back_count, 1);
        assert_eq!(front_count, 5);
        assert!(
            classified
                .iter()
                .any(|&(i, j, b)| ((i == 0 && j == 2) || (i == 2 && j == 0)) && b)
        );

        let dashed_edges = ax
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line {
                        linestyle: LineStyle::Dashed,
                        zorder: 4,
                        ..
                    }
                )
            })
            .count();
        let solid_edges = ax
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line {
                        linestyle: LineStyle::Solid,
                        zorder: 6,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(dashed_edges, 1);
        assert_eq!(solid_edges, 5);

        // From directly below (elev=-80), all 3 edges touching apex D are dashed.
        let below = classify_tet_edges(-45.0, -80.0);
        let below_back: Vec<(usize, usize)> = below
            .iter()
            .filter(|&&(_, _, b)| b)
            .map(|&(i, j, _)| (i, j))
            .collect();
        assert_eq!(below_back.len(), 3);
        assert!(below_back.iter().all(|&(i, j)| i == 3 || j == 3));
    }

    #[test]
    fn scatter_sorts_points_back_to_front_and_emits_drop_lines() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();

        // Vertices B (closest at azim=-45, elev=20), D (middle-front), A (middle-back), C (farthest).
        let a = [0.0, 0.0, 1.0, 0.0, f64::NAN];
        let b = [1.0, 0.0, 0.0, 0.0, 0.5];
        let c = [0.0, 0.0, 0.0, 1.0, 0.25];
        let d = [0.0, 1.0, 0.0, 0.0, 0.25];
        let c_values = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let sizes = vec![16.0, 25.0, 36.0, 49.0, 64.0];

        let cfg = QuaternaryScatterConfig {
            c_values: Some(c_values),
            colormap: Some("viridis".to_string()),
            sizes: Some(sizes),
            drop_lines: true,
            label: Some("Samples".to_string()),
            ..QuaternaryScatterConfig::default()
        };

        let plotted = apply_quaternary_scatter(&mut ax, &a, &b, &c, &d, &cfg, &theme)
            .expect("scatter should succeed");
        assert_eq!(plotted, 4, "NaN row should be skipped cleanly");
        ax.validate()
            .expect("scatter should produce valid AxesSpec");

        // Only vertex D (index 1, z = TET_APEX_Z) is strictly above the base plane -> 1 drop-line.
        let drop_lines = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { zorder: 11, .. }))
            .count();
        assert_eq!(drop_lines, 1);

        // Verify scatter points, sizes, and c_values are sorted in strict ascending depth order:
        // C (40.0, depth ~ -0.454) -> A (30.0, depth ~ -0.208) -> D (20.0, depth ~ +0.209) -> B (10.0, depth ~ +0.457).
        let scatter = ax
            .series
            .iter()
            .find(|s| matches!(s, SeriesSpec::Scatter { .. }))
            .expect("expected scatter series");
        if let SeriesSpec::Scatter {
            x,
            y,
            sizes: s_out,
            c_values: Some(cv_out),
            ..
        } = scatter
        {
            assert_eq!(x.len(), 4);
            assert_eq!(y.len(), 4);
            assert_eq!(cv_out, &[40.0, 30.0, 20.0, 10.0]);
            assert_eq!(s_out, &[49.0, 36.0, 25.0, 16.0]);

            // Confirm each projected coordinate matches its expected vertex in sorted order.
            let expected_order = [2usize, 0, 3, 1];
            for (slot, &v_idx) in expected_order.iter().enumerate() {
                let (exy, _) =
                    project_tet_3d(TET_VERTICES[v_idx], DEFAULT_AZIM_DEG, DEFAULT_ELEV_DEG);
                assert!((x[slot] - exy[0]).abs() < 1e-12);
                assert!((y[slot] - exy[1]).abs() < 1e-12);
            }
        } else {
            panic!("expected Scatter with c_values");
        }
    }

    #[test]
    fn line_splits_on_nan_and_validates_inputs() {
        let mut ax = make_axes();
        let theme = Theme::ultraplot();

        let a = [1.0, 0.5, f64::NAN, 0.2, 0.0];
        let b = [0.0, 0.5, 0.5, 0.3, 0.2];
        let c = [0.0, 0.0, 0.5, 0.3, 0.3];
        let d = [0.0, 0.0, 0.0, 0.2, 0.5];

        let cfg = QuaternaryLineConfig {
            label: Some("Reaction path".to_string()),
            ..QuaternaryLineConfig::default()
        };

        let n = apply_quaternary_line(&mut ax, &a, &b, &c, &d, &cfg, &theme)
            .expect("line should succeed");
        assert_eq!(n, 4);
        assert_eq!(ax.series.len(), 2, "NaN should split path into 2 segments");
        ax.validate().expect("line should produce valid AxesSpec");

        // Label must appear only once (on first segment) to avoid duplicate legend entries.
        let labeled_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { label: Some(_), .. }))
            .count();
        assert_eq!(labeled_count, 1);

        // Length mismatch returns a clean CoreError rather than panicking.
        let err = apply_quaternary_line(&mut ax, &[1.0], &[0.0, 0.0], &[0.0], &[0.0], &cfg, &theme);
        assert!(matches!(err, Err(CoreError::DataLengthMismatch(_))));

        // Empty slices succeed gracefully with 0 emitted series.
        let before = ax.series.len();
        let empty = apply_quaternary_line(&mut ax, &[], &[], &[], &[], &cfg, &theme)
            .expect("empty line should succeed");
        assert_eq!(empty, 0);
        assert_eq!(ax.series.len(), before);
    }

    #[test]
    fn edge_on_face_nan_alpha_small_pad_and_colormapped_drop_lines() {
        let theme = Theme::ultraplot();

        // 1. Edge-on base face at elev_deg = 0 must not emit collapsed 1D gridlines,
        //    and frame resets pre-existing inverted/log axes and keeps labels inside xlim/ylim.
        let mut ax = make_axes();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.config.invert_x = true;
        ax.config.invert_y = true;

        let cfg = QuaternaryConfig {
            azim_deg: -45.0,
            elev_deg: 0.0,
            grid_steps: 4,
            pad_frac: 0.05,
            back_edge_alpha: f32::NAN,
            grid_alpha: f32::NAN,
            ..QuaternaryConfig::default()
        };
        apply_quaternary_frame(&mut ax, &cfg, &theme);
        ax.validate().expect("NaN alpha sanitized");

        assert_eq!(ax.config.xscale, ScaleKind::Linear);
        assert_eq!(ax.config.yscale, ScaleKind::Linear);
        assert!(!ax.config.invert_x);
        assert!(!ax.config.invert_y);

        // At elev = 0, vertex D has depth == 0, so base face is edge-on and skipped.
        // Only faces whose opposite vertex has depth > 1e-9 emit gridlines:
        // count strictly positive depths among the 4 vertices.
        let positive_depth_faces = TET_VERTICES
            .iter()
            .filter(|&&v| project_tet_3d(v, -45.0, 0.0).1 > 1e-9)
            .count();
        let expected_grid_lines = positive_depth_faces * (cfg.grid_steps - 1) * 3;
        let actual_grid_lines = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { zorder: 2, .. }))
            .count();
        assert_eq!(actual_grid_lines, expected_grid_lines);

        // Labels stay strictly inside xlim/ylim even at minimum pad_frac = 0.05.
        let (x0, x1) = ax.config.xlim.expect("xlim set");
        let (y0, y1) = ax.config.ylim.expect("ylim set");
        for ann in &ax.annotations {
            assert!(
                ann.x >= x0 && ann.x <= x1 && ann.y >= y0 && ann.y <= y1,
                "label {:?} at ({}, {}) fell outside bounds ({x0}..{x1}, {y0}..{y1})",
                ann.text,
                ann.x,
                ann.y
            );
        }

        // 2. Colormapped scatter does not pull a cycle color for default drop_lines,
        //    and NaN scatter/drop/line alphas are sanitized.
        let mut ax2 = make_axes();
        let sc_cfg = QuaternaryScatterConfig {
            c_values: Some(vec![1.0, 2.0]),
            colormap: Some("viridis".to_string()),
            drop_lines: true,
            alpha: f32::NAN,
            drop_line_alpha: f32::NAN,
            ..QuaternaryScatterConfig::default()
        };
        apply_quaternary_scatter(
            &mut ax2,
            &[0.1, 0.2],
            &[0.2, 0.2],
            &[0.2, 0.1],
            &[0.5, 0.5],
            &sc_cfg,
            &theme,
        )
        .unwrap();
        let drop_line_colors: Vec<Color> = ax2
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Line {
                    color,
                    alpha,
                    zorder: 11,
                    ..
                } => {
                    assert!(alpha.is_finite());
                    Some(*color)
                }
                _ => None,
            })
            .collect();
        assert_eq!(drop_line_colors.len(), 2);
        assert!(drop_line_colors.iter().all(|&c| c == theme.axes_edgecolor));

        apply_quaternary_line(
            &mut ax2,
            &[0.5, 0.2],
            &[0.5, 0.3],
            &[0.0, 0.3],
            &[0.0, 0.2],
            &QuaternaryLineConfig {
                alpha: f32::NAN,
                ..QuaternaryLineConfig::default()
            },
            &theme,
        )
        .unwrap();
        ax2.validate().expect("all NaN alphas sanitized");
    }
}
