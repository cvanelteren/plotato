//! Pure-Rust Dorling (non-overlapping circle) and Gastner-Newman diffusion-based
//! contiguous area cartograms over GeoJSON, TopoJSON, or Natural Earth regions.

mod diffusion;
mod dorling;
mod emit;
#[cfg(test)]
mod tests;

pub use diffusion::solve_contiguous_cartogram;
pub use dorling::solve_dorling_layout;
pub use emit::{apply_cartogram, apply_country_cartogram, apply_geojson_cartogram};

use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec};
use plotato_geo::{GeoProjection, inverse_project_lonlat_shifted, project_lonlat_shifted};
use plotato_style::Color;
use serde::{Deserialize, Serialize};

/// Cartogram construction algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CartogramKind {
    /// Non-overlapping force-directed circle cartogram (Dorling 1996).
    #[default]
    Dorling,
    /// Contiguous density-equalizing area cartogram via 2D DCT Gastner-Newman diffusion (2004).
    Contiguous,
}

impl CartogramKind {
    /// Parse `"dorling"` or `"contiguous"` (aliases `"area"`, `"gastner_newman"`, `"diffusion"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "dorling" | "circle" | "circles" | "bubble" => Ok(Self::Dorling),
            "contiguous" | "area" | "gastner_newman" | "diffusion" => Ok(Self::Contiguous),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid cartogram kind {other:?}; expected 'dorling' or 'contiguous'"
            ))),
        }
    }
}

/// Configuration for [`apply_cartogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CartogramConfig {
    pub kind: CartogramKind,
    /// Built-in colormap name for coloring circles/regions (default `"Viridis"`).
    pub colormap: String,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    /// Optional stroke color around circles / deformed polygons.
    pub edgecolor: Option<Color>,
    /// Stroke width in pt (default `0.65`).
    pub edgewidth: f64,
    /// Fill opacity `[0.0, 1.0]` (default `0.90`).
    pub alpha: f32,
    /// Dorling: maximum relaxation iterations (default `450`).
    pub max_iter: usize,
    /// Dorling: minimum gap between circle edges in map units (default `0.0`, scaled automatically if `<= 0` is fine).
    pub padding: f64,
    /// Dorling: fraction of bounding-box area occupied by all circles combined (default `0.34`).
    pub area_scale: f64,
    /// Dorling: whether to draw muted original region footprints underneath (default `true`).
    pub show_background: bool,
    /// Dorling: whether to draw region labels inside sufficiently large circles (default `false`).
    pub show_labels: bool,
    /// Label font size in pt (default `7.0`).
    pub label_fontsize: f64,
    /// Contiguous: DCT diffusion grid resolution per axis (default `48`, clamped `24..=96`).
    pub grid_size: usize,
    /// Contiguous: number of outer Gastner-Newman refinement passes (default `3`, clamped `1..=6`).
    pub diffusion_passes: usize,
    /// Layering hint (default `3`).
    pub zorder: i32,
}

impl Default for CartogramConfig {
    fn default() -> Self {
        Self {
            kind: CartogramKind::Dorling,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            edgecolor: None,
            edgewidth: 0.65,
            alpha: 0.90,
            max_iter: 450,
            padding: 0.0,
            area_scale: 0.24,
            show_background: true,
            show_labels: false,
            label_fontsize: 7.0,
            grid_size: 48,
            diffusion_passes: 3,
            zorder: 3,
        }
    }
}

/// Output geometry of a single circle in a Dorling cartogram (in projected map coordinates).
#[derive(Debug, Clone, PartialEq)]
pub struct DorlingCircle {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub orig_x: f64,
    pub orig_y: f64,
    pub value: f64,
    pub color_value: f64,
    pub label: String,
    pub color_hex: String,
}

/// Output summary of [`apply_cartogram`].
#[derive(Debug, Clone, PartialEq)]
pub struct CartogramResult {
    pub kind: CartogramKind,
    pub vmin: f64,
    pub vmax: f64,
    pub circles: Vec<DorlingCircle>,
    /// Maximum pairwise overlap `(r_i + r_j) - dist(i, j)` across Dorling circles (`<= 1e-6` means zero overlap).
    pub max_overlap: f64,
    /// Mean relative area error before deformation (contiguous mode).
    pub initial_area_error: f64,
    /// Mean relative area error after deformation (contiguous mode).
    pub final_area_error: f64,
    /// Final deformed polygon rings per feature (in map coordinates for contiguous mode).
    pub deformed_areas: Vec<f64>,
    pub target_areas: Vec<f64>,
}

/// Signed area and area-weighted centroid of a 2D polygon ring.
fn ring_area_centroid(ring: &[[f64; 2]]) -> (f64, [f64; 2]) {
    let n = ring.len();
    if n < 3 {
        return (0.0, [0.0, 0.0]);
    }
    let mut a2 = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % n];
        let cross = p0[0] * p1[1] - p1[0] * p0[1];
        a2 += cross;
        cx += (p0[0] + p1[0]) * cross;
        cy += (p0[1] + p1[1]) * cross;
    }
    let area = 0.5 * a2;
    if area.abs() > 1e-12 {
        (area.abs(), [cx / (3.0 * a2), cy / (3.0 * a2)])
    } else {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for p in ring {
            sx += p[0];
            sy += p[1];
        }
        (0.0, [sx / (n as f64), sy / (n as f64)])
    }
}

fn feature_area_centroid(rings: &[Vec<[f64; 2]>]) -> (f64, [f64; 2]) {
    let mut total_a = 0.0;
    let mut wx = 0.0;
    let mut wy = 0.0;
    let mut fallback = [0.0, 0.0];
    let mut has_fallback = false;
    for ring in rings {
        let (a, c) = ring_area_centroid(ring);
        if !has_fallback && !ring.is_empty() {
            fallback = c;
            has_fallback = true;
        }
        if a > 0.0 {
            total_a += a;
            wx += c[0] * a;
            wy += c[1] * a;
        }
    }
    if total_a > 1e-12 {
        (total_a, [wx / total_a, wy / total_a])
    } else {
        (0.0, fallback)
    }
}

fn geo_ctx_from_axes(ax: &AxesSpec) -> Option<(GeoProjection, f64)> {
    match ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } => Some((projection, center_lon)),
        _ => None,
    }
}

fn project_pt(lon: f64, lat: f64, geo_ctx: Option<(GeoProjection, f64)>) -> Option<[f64; 2]> {
    match geo_ctx {
        Some((proj, clon)) => project_lonlat_shifted(lon, lat, proj, clon),
        None => Some([lon, lat]),
    }
}

fn unproject_pt(px: f64, py: f64, geo_ctx: Option<(GeoProjection, f64)>) -> Option<[f64; 2]> {
    match geo_ctx {
        Some((proj, clon)) => {
            inverse_project_lonlat_shifted(px, py, proj, clon).map(|(lo, la)| [lo, la])
        }
        None => Some([px, py]),
    }
}
