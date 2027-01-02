use plotato_style::{Color, LineStyle, MarkerShape};
use serde::{Deserialize, Serialize};

// ===========================================================================
// Configuration Structs
// ===========================================================================

/// Specification of a single horocycle tangent to the Poincare disk boundary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HorocycleSpec {
    /// Ideal boundary tangency angle in radians.
    pub angle_rad: f64,
    /// Euclidean radius in `(0, 1)` (`0.5` passes through the disk origin).
    pub radius: f64,
}

impl HorocycleSpec {
    /// Construct a horocycle tangent at `angle_rad` with Euclidean radius `radius`.
    pub fn new(angle_rad: f64, radius: f64) -> Self {
        Self { angle_rad, radius }
    }
}

/// Optional regular `{p, q}` hyperbolic tiling overlay for [`PoincareConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HyperbolicTiling {
    /// Number of sides per polygon (`p >= 3`).
    pub p: usize,
    /// Number of polygons meeting at each vertex (`q >= 3`, `(p - 2)(q - 2) > 4`).
    pub q: usize,
    /// Reflection BFS depth (`0` = central polygon only, clamped to `<= 5`).
    pub depth: usize,
    /// Initial rotation of the central polygon in radians (default `0.0`).
    pub rotation_rad: f64,
    /// Optional line color override (defaults to theme grid color).
    pub color: Option<Color>,
    /// Stroke width in pt (default `0.65`).
    pub linewidth: f64,
    /// Stroke opacity in `[0.0, 1.0]` (default `0.35`).
    pub alpha: f32,
}

impl Default for HyperbolicTiling {
    fn default() -> Self {
        Self {
            p: 7,
            q: 3,
            depth: 2,
            rotation_rad: 0.0,
            color: None,
            linewidth: 0.65,
            alpha: 0.35,
        }
    }
}

/// Configuration for [`apply_poincare_grid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoincareConfig {
    /// Hyperbolic distance levels `d > 0` for concentric distance rings at
    /// Euclidean radius `r = tanh(d / 2)` (default `[1.0, 2.0, 3.0, 4.0]`).
    pub distance_rings: Vec<f64>,
    /// Number of equally-spaced radial geodesic rays from the origin to the
    /// unit circle (default `12`; set to `0` to disable rays).
    pub n_radial_rays: usize,
    /// Whether to annotate each concentric distance ring with its hyperbolic
    /// distance label (default `true`).
    pub show_ring_labels: bool,
    /// Angle in degrees along which distance ring labels are placed (default `45.0`).
    pub ring_label_angle_deg: f64,
    /// Optional disk interior fill color emitted as a `PatchSpec::Circle`.
    pub disk_facecolor: Option<Color>,
    /// Opacity `[0.0, 1.0]` for `disk_facecolor` when present (default `0.12`).
    pub disk_face_alpha: f32,
    /// Optional color for the outer unit disk boundary circle.
    pub boundary_color: Option<Color>,
    /// Linewidth in pt for the outer unit disk boundary circle (default `1.4`).
    pub boundary_linewidth: f64,
    /// Optional color for concentric rings and radial rays.
    pub grid_color: Option<Color>,
    /// Linewidth in pt for concentric rings and radial rays (default `0.65`).
    pub grid_linewidth: f64,
    /// Opacity `[0.0, 1.0]` for concentric rings and radial rays (default `0.38`).
    pub grid_alpha: f32,
    /// Line style for concentric rings and radial rays (default `LineStyle::Dashed`).
    pub grid_linestyle: LineStyle,
    /// Optional horocycles tangent to the unit disk boundary.
    pub horocycles: Vec<HorocycleSpec>,
    /// Optional color override for horocycles.
    pub horocycle_color: Option<Color>,
    /// Linewidth in pt for horocycles (default `0.85`).
    pub horocycle_linewidth: f64,
    /// Opacity `[0.0, 1.0]` for horocycles (default `0.55`).
    pub horocycle_alpha: f32,
    /// Optional regular `{p, q}` hyperbolic tiling background.
    pub tiling: Option<HyperbolicTiling>,
    /// Optional Mobius re-centering origin applied to tiling edges and horocycles.
    pub origin: Option<[f64; 2]>,
    /// Symmetric data-coordinate padding outside the unit circle (default `0.08`).
    pub pad: f64,
    /// Number of polyline segments used to approximate circles (default `180`, clamped `>= 24`).
    pub n_circle_pts: usize,
}

impl Default for PoincareConfig {
    fn default() -> Self {
        Self {
            distance_rings: vec![1.0, 2.0, 3.0, 4.0],
            n_radial_rays: 12,
            show_ring_labels: true,
            ring_label_angle_deg: 45.0,
            disk_facecolor: None,
            disk_face_alpha: 0.12,
            boundary_color: None,
            boundary_linewidth: 1.4,
            grid_color: None,
            grid_linewidth: 0.65,
            grid_alpha: 0.38,
            grid_linestyle: LineStyle::Dashed,
            horocycles: Vec::new(),
            horocycle_color: None,
            horocycle_linewidth: 0.85,
            horocycle_alpha: 0.55,
            tiling: None,
            origin: None,
            pad: 0.08,
            n_circle_pts: 180,
        }
    }
}

/// Configuration for [`apply_poincare_geodesics`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoincareGeodesicConfig {
    /// Uniform stroke color (defaults to the next theme cycle color).
    pub color: Option<Color>,
    /// Optional per-edge stroke colors (cycled if shorter than `edges`).
    pub colors: Option<Vec<Color>>,
    /// Stroke width in pt (default `1.2`).
    pub linewidth: f64,
    /// Stroke style (default `LineStyle::Solid`).
    pub linestyle: LineStyle,
    /// Stroke opacity in `[0.0, 1.0]` (default `0.82`).
    pub alpha: f32,
    /// Sample points per geodesic arc (default `48`, clamped `>= 2`).
    pub n_pts: usize,
    /// Optional Mobius re-centering origin applied to edge endpoints before drawing.
    pub origin: Option<[f64; 2]>,
    /// Optional legend label attached once to the first emitted edge.
    pub label: Option<String>,
    /// Drawing z-order (default `10`).
    pub zorder: i32,
}

impl Default for PoincareGeodesicConfig {
    fn default() -> Self {
        Self {
            color: None,
            colors: None,
            linewidth: 1.2,
            linestyle: LineStyle::Solid,
            alpha: 0.82,
            n_pts: 48,
            origin: None,
            label: None,
            zorder: 10,
        }
    }
}

/// Configuration for [`apply_poincare_nodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoincareNodesConfig {
    /// Uniform fill color (defaults to the next theme cycle color).
    pub color: Option<Color>,
    /// Optional per-node fill colors (cycled if shorter than `nodes`).
    pub colors: Option<Vec<Color>>,
    /// Marker glyph shape (default `MarkerShape::Circle`).
    pub marker: MarkerShape,
    /// Base marker area in `pt^2` (default `42.0`).
    pub marker_size: f64,
    /// Optional per-node marker areas in `pt^2` (overrides `marker_size` per node).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker_sizes: Option<Vec<f64>>,
    /// When `true`, scale each marker's area by the squared Poincare conformal
    /// factor `(1 - |z|^2)^2` down to `min_marker_size` (default `false`).
    pub scale_by_conformal_factor: bool,
    /// Lower bound on conformal-scaled marker area in `pt^2` (default `6.0`).
    pub min_marker_size: f64,
    /// Marker outline color (defaults to the axes facecolor for crisp halo contrast).
    pub edgecolor: Option<Color>,
    /// Marker outline width in pt (default `0.8`).
    pub edgewidth: f64,
    /// Marker opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the node collection.
    pub label: Option<String>,
    /// Whether to emit text annotations for non-empty entries in `labels` (default `true`).
    pub show_labels: bool,
    /// Font size in pt for node text labels (default `8.0`).
    pub label_fontsize: f64,
    /// Optional text color override for node labels.
    pub label_color: Option<Color>,
    /// Data-coordinate offset from node center to label anchor (default `0.045`).
    pub label_offset: f64,
    /// Optional Mobius re-centering origin applied to node coordinates before drawing.
    pub origin: Option<[f64; 2]>,
    /// Drawing z-order (default `15`).
    pub zorder: i32,
}

impl Default for PoincareNodesConfig {
    fn default() -> Self {
        Self {
            color: None,
            colors: None,
            marker: MarkerShape::Circle,
            marker_size: 42.0,
            marker_sizes: None,
            scale_by_conformal_factor: false,
            min_marker_size: 6.0,
            edgecolor: None,
            edgewidth: 0.8,
            alpha: 0.95,
            label: None,
            show_labels: true,
            label_fontsize: 8.0,
            label_color: None,
            label_offset: 0.045,
            origin: None,
            zorder: 15,
        }
    }
}
