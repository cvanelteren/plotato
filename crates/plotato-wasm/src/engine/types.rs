use plotato_core::Camera3D;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Default hit-testing snap radius in SVG points.
pub const DEFAULT_HIT_RADIUS_PT: f64 = 26.0;

/// Geographic coordinate readout in degrees (`longitude`, `latitude`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoCoord {
    pub lon: f64,
    pub lat: f64,
}

/// Geographic bounding box in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoBounds {
    pub lon_min: f64,
    pub lon_max: f64,
    pub lat_min: f64,
    pub lat_max: f64,
}

/// Taylor diagram statistical readout at a cursor or snapped point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TaylorReadout {
    /// Radial standard deviation (`sqrt(x^2 + y^2)`).
    pub std: f64,
    /// Pearson correlation coefficient (`x / std` clamped to `[-1, 1]`).
    pub corr: f64,
    /// Polar angle in degrees (`acos(corr)` in `[0, 180]`).
    pub theta_deg: f64,
    /// Centered root-mean-square difference relative to `ref_std`, when configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rmsd: Option<f64>,
}

/// Polar coordinate readout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolarReadout {
    pub theta_rad: f64,
    pub theta_deg: f64,
    pub r: f64,
}

/// 3D camera state snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState3D {
    pub elev_deg: f64,
    pub azim_deg: f64,
    pub distance: f64,
    pub fov_deg: f64,
    pub orthographic: bool,
}

impl From<&Camera3D> for CameraState3D {
    fn from(cam: &Camera3D) -> Self {
        Self {
            elev_deg: cam.elev_deg,
            azim_deg: cam.azim_deg,
            distance: cam.distance,
            fov_deg: cam.fov_deg,
            orthographic: cam.orthographic,
        }
    }
}

/// Result of a pointer hit-test against a figure in SVG point coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitTestResult {
    pub axes_id: usize,
    pub projection: String,
    pub svg_x: f64,
    pub svg_y: f64,
    pub data_x: f64,
    pub data_y: f64,
    pub snapped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series_idx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_idx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_pt: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo: Option<GeoCoord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taylor: Option<TaylorReadout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polar: Option<PolarReadout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_3d: Option<CameraState3D>,
}

/// A single data point matched by a brush selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedPoint {
    pub axes_id: usize,
    pub series_idx: usize,
    pub point_idx: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub x: f64,
    pub y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo: Option<GeoCoord>,
}

/// Axis-aligned data-space bounds of a brush selection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DataBounds {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

/// Result of a rectangular brush selection or selection clear.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrushSelection {
    pub axes_id: Option<usize>,
    pub mode: String,
    pub indices: Vec<usize>,
    pub points: Vec<SelectedPoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_bounds: Option<DataBounds>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo_bounds: Option<GeoBounds>,
    pub linked_axes: Vec<usize>,
}

/// Result of an RFC 6902 incremental JSON patch update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchUpdate {
    pub svg: String,
    pub patch_count: usize,
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
}

/// Event payload emitted on 2D/Geo viewport zoom, pan, or reset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportEvent {
    pub axes_id: usize,
    pub xlim: [f64; 2],
    pub ylim: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lonlim: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latlim: Option<[f64; 2]>,
    pub reset: bool,
    pub svg: String,
}

/// Event payload emitted on 3D or Globe3D camera orbit updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Orbit3DEvent {
    pub axes_id: usize,
    pub camera: CameraState3D,
    pub reset: bool,
    pub svg: String,
}

/// Frame payload returned by [`PlotatoEngine::step_transition`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionFrame {
    pub svg: String,
    pub progress: f64,
    pub eased_progress: f64,
    pub done: bool,
    pub state: String,
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
}

/// Result returned by [`PlotatoEngine::set_control_value`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlUpdate {
    pub control_id: String,
    pub value: Value,
    pub state: BTreeMap<String, Value>,
    pub tier: String,
    pub touched_axes: Vec<usize>,
    pub transitioning: bool,
    pub svg: String,
    pub figure_width_pt: f64,
    pub figure_height_pt: f64,
}
