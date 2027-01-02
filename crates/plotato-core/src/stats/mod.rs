mod binning;
mod contours;
mod delaunay;
mod distributions;
mod streamlines;
#[cfg(test)]
mod tests;
mod tricontours;

pub use binning::{compute_dodged_offsets, compute_hexbin};
pub use contours::compute_contours;
pub use delaunay::delaunay_triangulate;
pub use distributions::{compute_box_stats, compute_histogram, compute_kde, compute_violin_stats};
pub use streamlines::{compute_streamlines, compute_streamlines_xy};
pub use tricontours::{compute_tricontour_filled_bands, compute_tricontours};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramResult {
    pub edges: Vec<f64>,
    pub counts: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxStats {
    pub min_whisker: f64,
    pub q1: f64,
    pub median: f64,
    pub q3: f64,
    pub max_whisker: f64,
    pub mean: f64,
    pub fliers: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViolinStats {
    pub grid: Vec<f64>,
    pub density: Vec<f64>,
    pub box_stats: BoxStats,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContourLevel {
    pub level: f64,
    pub polylines: Vec<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HexCell {
    pub cx: f64,
    pub cy: f64,
    pub count: usize,
    pub vertices: [[f64; 2]; 6],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Streamline {
    pub points: Vec<[f64; 2]>,
    pub speeds: Vec<f64>,
}
