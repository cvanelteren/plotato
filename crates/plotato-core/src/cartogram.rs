//! Pure-Rust Dorling (non-overlapping circle) and Gastner-Newman diffusion-based
//! contiguous area cartograms over GeoJSON, TopoJSON, or Natural Earth regions.

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesProjection, AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_geo::{
    GeoProjection, NaturalEarthResolution, inverse_project_lonlat_shifted,
    load_natural_earth_countries, parse_geo_features_auto, project_lonlat_shifted,
};
use plotato_style::{Color, Colormap, FontWeight, HatchPattern, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::path::Path;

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

/// Pure-Rust Dorling force-directed non-overlapping circle solver.
///
/// Guarantees `dist(c_i, c_j) >= r_i + r_j + padding - 1e-6` for every pair `(i, j)`.
pub fn solve_dorling_layout(
    centroids: &[[f64; 2]],
    radii: &[f64],
    bboxes: &[[f64; 4]],
    padding: f64,
    max_iter: usize,
) -> (Vec<[f64; 2]>, f64) {
    solve_dorling_layout_bounded(centroids, radii, bboxes, padding, max_iter, None)
}

fn solve_dorling_layout_bounded(
    centroids: &[[f64; 2]],
    radii: &[f64],
    bboxes: &[[f64; 4]],
    padding: f64,
    max_iter: usize,
    bounds: Option<(f64, f64, f64, f64)>,
) -> (Vec<[f64; 2]>, f64) {
    let n = centroids.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mut pos: Vec<[f64; 2]> = centroids.to_vec();
    if n == 1 {
        return (pos, 0.0);
    }

    // Build light neighbor graph from bounding-box proximity to preserve topology.
    let avg_r = radii.iter().sum::<f64>() / (n as f64);
    let touch_eps = (avg_r * 0.25).max(1e-6);
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
    if bboxes.len() == n {
        for i in 0..n {
            for j in (i + 1)..n {
                let a = bboxes[i];
                let b = bboxes[j];
                if a[0] - touch_eps <= b[2]
                    && a[2] + touch_eps >= b[0]
                    && a[1] - touch_eps <= b[3]
                    && a[3] + touch_eps >= b[1]
                {
                    neighbors[i].push(j);
                    neighbors[j].push(i);
                }
            }
        }
    }
    let pad = padding.max(0.0);
    let iters = max_iter.max(100);
    let attract_end = (iters * 65) / 100;
    for step in 0..iters {
        let mut disp = vec![[0.0_f64; 2]; n];
        let mut max_ov = 0.0_f64;

        // 1. Repulsive hard non-overlap pass across all pairs
        for i in 0..n {
            for j in (i + 1)..n {
                let mut dx = pos[j][0] - pos[i][0];
                let mut dy = pos[j][1] - pos[i][1];
                let min_dist = radii[i] + radii[j] + pad;
                let mut d = dx.hypot(dy);
                if d < min_dist {
                    let ov = min_dist - d;
                    if ov > max_ov {
                        max_ov = ov;
                    }
                    if d < 1e-12 {
                        // Deterministic tie-break angle for coincident centroids
                        let ang = ((i * 7 + j * 13) as f64) * 0.618_033_988_75 * TAU;
                        dx = ang.cos();
                        dy = ang.sin();
                        d = 1.0;
                    }
                    let ux = dx / d;
                    let uy = dy / d;
                    // Push apart by full overlap + tiny margin; slightly lighter push on larger circle
                    let wi = (radii[j] + 1e-9) / (radii[i] + radii[j] + 2e-9);
                    let wj = 1.0 - wi;
                    let push = ov * 0.55;
                    disp[i][0] -= ux * push * (0.5 + wi * 0.5);
                    disp[i][1] -= uy * push * (0.5 + wi * 0.5);
                    disp[j][0] += ux * push * (0.5 + wj * 0.5);
                    disp[j][1] += uy * push * (0.5 + wj * 0.5);
                }
            }
        }

        // 2. Gentle decaying anchor + neighbor attraction during first 65% of iterations
        if step < attract_end {
            let decay = 1.0 - (step as f64) / (attract_end as f64);
            let k_anchor = 0.06 * decay;
            let k_nbr = 0.015 * decay;
            for i in 0..n {
                disp[i][0] += (centroids[i][0] - pos[i][0]) * k_anchor;
                disp[i][1] += (centroids[i][1] - pos[i][1]) * k_anchor;
                for &j in &neighbors[i] {
                    let dx = pos[j][0] - pos[i][0];
                    let dy = pos[j][1] - pos[i][1];
                    let d = dx.hypot(dy);
                    let target = radii[i] + radii[j] + pad;
                    if d > target * 1.15 && d > 1e-12 {
                        let pull = (d - target) * k_nbr;
                        disp[i][0] += (dx / d) * pull;
                        disp[i][1] += (dy / d) * pull;
                    }
                }
            }
        }

        for i in 0..n {
            pos[i][0] += disp[i][0];
            pos[i][1] += disp[i][1];
            if let Some((bx0, bx1, by0, by1)) = bounds {
                let r = radii[i];
                if bx1 - bx0 > 2.2 * r {
                    pos[i][0] = pos[i][0].clamp(bx0 + r * 1.02, bx1 - r * 1.02);
                }
                if by1 - by0 > 2.2 * r {
                    pos[i][1] = pos[i][1].clamp(by0 + r * 1.02, by1 - r * 1.02);
                }
            }
        }

        if step >= attract_end && max_ov <= 1e-9 {
            break;
        }
    }

    // 3. Final exact Gauss-Seidel separation sweep to guarantee zero residual overlap
    for _ in 0..200 {
        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut dx = pos[j][0] - pos[i][0];
                let mut dy = pos[j][1] - pos[i][1];
                let min_dist = radii[i] + radii[j] + pad;
                let mut d = dx.hypot(dy);
                if d < min_dist {
                    let ov = min_dist - d;
                    if ov > worst {
                        worst = ov;
                    }
                    if d < 1e-12 {
                        let ang = ((i * 11 + j * 17) as f64) * 0.618_033_988_75 * TAU;
                        dx = ang.cos();
                        dy = ang.sin();
                        d = 1.0;
                    }
                    let shift = 0.5 * ov + 1e-9;
                    let ux = dx / d;
                    let uy = dy / d;
                    pos[i][0] -= ux * shift;
                    pos[i][1] -= uy * shift;
                    pos[j][0] += ux * shift;
                    pos[j][1] += uy * shift;
                }
            }
        }
        if worst <= 1e-9 {
            break;
        }
    }

    let mut max_overlap = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (pos[j][0] - pos[i][0]).hypot(pos[j][1] - pos[i][1]);
            let ov = (radii[i] + radii[j] + pad) - d;
            if ov > max_overlap {
                max_overlap = ov;
            }
        }
    }

    (pos, max_overlap)
}

// ---------------------------------------------------------------------------
// Gastner-Newman 2004 Diffusion-Based Contiguous Area Cartogram (2D DCT-II)
// ---------------------------------------------------------------------------

fn point_in_ring(px: f64, py: f64, ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = ring[i][0];
        let yi = ring[i][1];
        let xj = ring[j][0];
        let yj = ring[j][1];
        let intersect =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-30) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn subdivide_ring(ring: &[[f64; 2]], max_edge: f64) -> Vec<[f64; 2]> {
    if ring.len() < 3 || max_edge <= 0.0 {
        return ring.to_vec();
    }
    let mut out = Vec::with_capacity(ring.len() * 2);
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        out.push(a);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        if len > max_edge {
            let steps = (len / max_edge).ceil().min(24.0) as usize;
            for k in 1..steps {
                let t = (k as f64) / (steps as f64);
                out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        }
    }
    out
}

/// Precomputed 1D cosine/sine tables for fast O(N^3) 2D DCT-II / IDCT / IDST on `N <= 96`.
struct DctTables {
    n: usize,
    cos_fwd: Vec<f64>, // [k * n + i] = cos(pi * k * (i + 0.5) / n)
    sin_inv: Vec<f64>, // [k * n + i] = sin(pi * k * (i + 0.5) / n)
}

impl DctTables {
    fn new(n: usize) -> Self {
        let mut cos_fwd = vec![0.0; n * n];
        let mut sin_inv = vec![0.0; n * n];
        let nf = n as f64;
        for k in 0..n {
            for i in 0..n {
                let ang = PI * (k as f64) * ((i as f64) + 0.5) / nf;
                cos_fwd[k * n + i] = ang.cos();
                sin_inv[k * n + i] = ang.sin();
            }
        }
        Self {
            n,
            cos_fwd,
            sin_inv,
        }
    }

    /// 2D forward DCT-II (unnormalized: `F(kx, ky) = sum_{x,y} f(x,y) cos_x cos_y`).
    fn dct2(&self, grid: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut tmp = vec![0.0; n * n];
        // Transform along x (columns)
        for y in 0..n {
            let row = &grid[y * n..(y + 1) * n];
            for kx in 0..n {
                let c_row = &self.cos_fwd[kx * n..(kx + 1) * n];
                let mut sum = 0.0;
                for x in 0..n {
                    sum += row[x] * c_row[x];
                }
                tmp[y * n + kx] = sum;
            }
        }
        // Transform along y (rows)
        let mut out = vec![0.0; n * n];
        let scale = 4.0 / ((n * n) as f64);
        for ky in 0..n {
            let c_row = &self.cos_fwd[ky * n..(ky + 1) * n];
            let wy = if ky == 0 { 0.5 } else { 1.0 };
            for kx in 0..n {
                let wx = if kx == 0 { 0.5 } else { 1.0 };
                let mut sum = 0.0;
                for y in 0..n {
                    sum += tmp[y * n + kx] * c_row[y];
                }
                out[ky * n + kx] = sum * scale * wx * wy;
            }
        }
        out
    }

    /// Evaluate diffused `rho(x, y, t)` and gradient `(drho_dx, drho_dy)` on the cell-center grid.
    fn eval_diffused_fields(
        &self,
        spec: &[f64],
        t: f64,
        lx: f64,
        ly: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let mut r_hat = vec![0.0; n * n];
        let mut gx_hat = vec![0.0; n * n];
        let mut gy_hat = vec![0.0; n * n];
        for ky in 0..n {
            let wy = PI * (ky as f64) / ly;
            let wy2 = wy * wy;
            for kx in 0..n {
                let wx = PI * (kx as f64) / lx;
                let decay = (-(wx * wx + wy2) * t).exp();
                let c = spec[ky * n + kx] * decay;
                r_hat[ky * n + kx] = c;
                gx_hat[ky * n + kx] = -wx * c;
                gy_hat[ky * n + kx] = -wy * c;
            }
        }

        // Inverse separable transforms:
        // rho  : cos(kx) * cos(ky)
        // dr/dx: sin(kx) * cos(ky)
        // dr/dy: cos(kx) * sin(ky)
        let mut tmp_r = vec![0.0; n * n];
        let mut tmp_gx = vec![0.0; n * n];
        let mut tmp_gy = vec![0.0; n * n];

        for ky in 0..n {
            for x in 0..n {
                let mut sr = 0.0;
                let mut sgx = 0.0;
                let mut sgy = 0.0;
                for kx in 0..n {
                    let cx = self.cos_fwd[kx * n + x];
                    let sx = self.sin_inv[kx * n + x];
                    let idx = ky * n + kx;
                    sr += r_hat[idx] * cx;
                    sgx += gx_hat[idx] * sx;
                    sgy += gy_hat[idx] * cx;
                }
                tmp_r[ky * n + x] = sr;
                tmp_gx[ky * n + x] = sgx;
                tmp_gy[ky * n + x] = sgy;
            }
        }

        let mut rho = vec![0.0; n * n];
        let mut drx = vec![0.0; n * n];
        let mut dry = vec![0.0; n * n];
        for y in 0..n {
            for x in 0..n {
                let mut sr = 0.0;
                let mut sgx = 0.0;
                let mut sgy = 0.0;
                for ky in 0..n {
                    let cy = self.cos_fwd[ky * n + y];
                    let sy = self.sin_inv[ky * n + y];
                    let idx = ky * n + x;
                    sr += tmp_r[idx] * cy;
                    sgx += tmp_gx[idx] * cy;
                    sgy += tmp_gy[idx] * sy;
                }
                rho[y * n + x] = sr;
                drx[y * n + x] = sgx;
                dry[y * n + x] = sgy;
            }
        }
        (rho, drx, dry)
    }
}

#[allow(clippy::too_many_arguments)]
fn bilinear_velocity(
    x: f64,
    y: f64,
    x0: f64,
    y0: f64,
    lx: f64,
    ly: f64,
    n: usize,
    rho: &[f64],
    drx: &[f64],
    dry: &[f64],
) -> [f64; 2] {
    let nf = n as f64;
    let gx = ((x - x0) / lx * nf - 0.5).clamp(0.0, nf - 1.000_001);
    let gy = ((y - y0) / ly * nf - 0.5).clamp(0.0, nf - 1.000_001);
    let ix = gx.floor() as usize;
    let iy = gy.floor() as usize;
    let ix1 = (ix + 1).min(n - 1);
    let iy1 = (iy + 1).min(n - 1);
    let tx = gx - (ix as f64);
    let ty = gy - (iy as f64);

    let interp = |field: &[f64]| {
        let v00 = field[iy * n + ix];
        let v10 = field[iy * n + ix1];
        let v01 = field[iy1 * n + ix];
        let v11 = field[iy1 * n + ix1];
        (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
    };

    let r = interp(rho).max(1e-4);
    let gx_v = interp(drx);
    let gy_v = interp(dry);
    [-gx_v / r, -gy_v / r]
}

fn mean_relative_area_error(areas: &[f64], values: &[f64]) -> (f64, Vec<f64>) {
    let sum_a: f64 = areas.iter().copied().filter(|a| *a > 0.0).sum();
    let sum_v: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if sum_a <= 1e-12 || sum_v <= 1e-12 {
        return (0.0, vec![0.0; areas.len()]);
    }
    let mut target_areas = Vec::with_capacity(areas.len());
    let mut err_sum = 0.0;
    let mut count = 0usize;
    for (&a, &v) in areas.iter().zip(values.iter()) {
        let ta = if v.is_finite() && v > 0.0 {
            sum_a * (v / sum_v)
        } else {
            a
        };
        target_areas.push(ta);
        if ta > 1e-12 && v.is_finite() && v > 0.0 {
            err_sum += (a - ta).abs() / ta;
            count += 1;
        }
    }
    let mean_err = if count > 0 {
        err_sum / (count as f64)
    } else {
        0.0
    };
    (mean_err, target_areas)
}

/// Run iterative Gastner-Newman 2D diffusion deformation over projected polygon rings.
#[allow(clippy::type_complexity)]
pub fn solve_contiguous_cartogram(
    feature_rings: &[Vec<Vec<[f64; 2]>>],
    values: &[f64],
    grid_size: usize,
    passes: usize,
) -> (Vec<Vec<Vec<[f64; 2]>>>, f64, f64, Vec<f64>, Vec<f64>) {
    let n_grid = grid_size.clamp(24, 96);
    let n_passes = passes.clamp(1, 6);

    // Compute initial bounding box & edge subdivision scale
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for rings in feature_rings {
        for r in rings {
            for p in r {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_y = min_y.min(p[1]);
                max_y = max_y.max(p[1]);
            }
        }
    }
    if !min_x.is_finite() || max_x <= min_x || max_y <= min_y {
        let zeros = vec![0.0; feature_rings.len()];
        return (feature_rings.to_vec(), 0.0, 0.0, zeros.clone(), zeros);
    }

    let max_edge = (max_x - min_x).max(max_y - min_y) / 28.0;
    let mut deformed: Vec<Vec<Vec<[f64; 2]>>> = feature_rings
        .iter()
        .map(|rings| rings.iter().map(|r| subdivide_ring(r, max_edge)).collect())
        .collect();

    let init_areas: Vec<f64> = deformed
        .iter()
        .map(|r| feature_area_centroid(r).0)
        .collect();
    let (initial_err, target_areas) = mean_relative_area_error(&init_areas, values);

    let tables = DctTables::new(n_grid);

    for _pass in 0..n_passes {
        let cur_areas: Vec<f64> = deformed
            .iter()
            .map(|r| feature_area_centroid(r).0)
            .collect();
        let sum_a: f64 = cur_areas.iter().copied().filter(|a| *a > 0.0).sum();
        let sum_v: f64 = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if sum_a <= 1e-12 || sum_v <= 1e-12 {
            break;
        }

        // Bounding box with generous 35% sea padding (Neumann boundary cushion)
        let mut bx0 = f64::INFINITY;
        let mut bx1 = f64::NEG_INFINITY;
        let mut by0 = f64::INFINITY;
        let mut by1 = f64::NEG_INFINITY;
        let mut feat_bboxes: Vec<[f64; 4]> = Vec::with_capacity(deformed.len());
        for rings in &deformed {
            let mut fx0 = f64::INFINITY;
            let mut fx1 = f64::NEG_INFINITY;
            let mut fy0 = f64::INFINITY;
            let mut fy1 = f64::NEG_INFINITY;
            for r in rings {
                for p in r {
                    fx0 = fx0.min(p[0]);
                    fx1 = fx1.max(p[0]);
                    fy0 = fy0.min(p[1]);
                    fy1 = fy1.max(p[1]);
                }
            }
            bx0 = bx0.min(fx0);
            bx1 = bx1.max(fx1);
            by0 = by0.min(fy0);
            by1 = by1.max(fy1);
            feat_bboxes.push([fx0, fy0, fx1, fy1]);
        }
        let span_x = (bx1 - bx0).max(1e-6);
        let span_y = (by1 - by0).max(1e-6);
        let pad_x = 0.35 * span_x;
        let pad_y = 0.35 * span_y;
        let x0 = bx0 - pad_x;
        let y0 = by0 - pad_y;
        let lx = span_x + 2.0 * pad_x;
        let ly = span_y + 2.0 * pad_y;

        // Per-feature target density relative to current area (mean density = 1.0)
        let densities: Vec<f64> = cur_areas
            .iter()
            .zip(values.iter())
            .map(|(&a, &v)| {
                if a > 1e-12 && v.is_finite() && v > 0.0 {
                    ((v / sum_v) / (a / sum_a)).clamp(0.08, 12.0)
                } else {
                    1.0
                }
            })
            .collect();

        // Rasterize density field onto n_grid x n_grid cell centers (sea = 1.0)
        let mut rho0 = vec![1.0_f64; n_grid * n_grid];
        let dx = lx / (n_grid as f64);
        let dy = ly / (n_grid as f64);
        for iy in 0..n_grid {
            let py = y0 + ((iy as f64) + 0.5) * dy;
            for ix in 0..n_grid {
                let px = x0 + ((ix as f64) + 0.5) * dx;
                for (f_idx, rings) in deformed.iter().enumerate() {
                    let bb = feat_bboxes[f_idx];
                    if px < bb[0] || px > bb[2] || py < bb[1] || py > bb[3] {
                        continue;
                    }
                    if rings.iter().any(|r| point_in_ring(px, py, r)) {
                        rho0[iy * n_grid + ix] = densities[f_idx];
                        break;
                    }
                }
            }
        }

        // Precompute 2D DCT-II spectrum once per pass
        let spec = tables.dct2(&rho0);

        // Adaptive exponential time schedule from t = 0 to t_max where diffusion relaxes
        let l_scale = lx.max(ly);
        let t_max = 0.08 * l_scale * l_scale;
        let n_steps = 18usize;
        let mut times = Vec::with_capacity(n_steps + 1);
        times.push(0.0);
        for s in 1..=n_steps {
            let frac = (s as f64) / (n_steps as f64);
            times.push(t_max * frac * frac * frac);
        }

        // Advect all polygon vertices simultaneously through the smooth velocity field (RK2 midpoint)
        for s in 0..n_steps {
            let t0 = times[s];
            let t1 = times[s + 1];
            let dt = t1 - t0;
            let tm = 0.5 * (t0 + t1);
            let (rho_a, gx_a, gy_a) = tables.eval_diffused_fields(&spec, t0, lx, ly);
            let (rho_m, gx_m, gy_m) = tables.eval_diffused_fields(&spec, tm, lx, ly);

            for rings in &mut deformed {
                for ring in rings {
                    for p in ring.iter_mut() {
                        let v0 = bilinear_velocity(
                            p[0], p[1], x0, y0, lx, ly, n_grid, &rho_a, &gx_a, &gy_a,
                        );
                        let mx = p[0] + 0.5 * dt * v0[0];
                        let my = p[1] + 0.5 * dt * v0[1];
                        let vm =
                            bilinear_velocity(mx, my, x0, y0, lx, ly, n_grid, &rho_m, &gx_m, &gy_m);
                        p[0] = (p[0] + dt * vm[0]).clamp(x0 + 1e-6, x0 + lx - 1e-6);
                        p[1] = (p[1] + dt * vm[1]).clamp(y0 + 1e-6, y0 + ly - 1e-6);
                    }
                }
            }
        }
    }

    let final_areas: Vec<f64> = deformed
        .iter()
        .map(|r| feature_area_centroid(r).0)
        .collect();
    let (final_err, _) = mean_relative_area_error(&final_areas, values);

    (deformed, initial_err, final_err, final_areas, target_areas)
}

/// Apply a Dorling or Contiguous area cartogram over polygon regions and positive scalar values.
pub fn apply_cartogram(
    ax: &mut AxesSpec,
    rings_per_feature: &[Vec<Vec<(f64, f64)>>],
    values: &[f64],
    color_values: Option<&[f64]>,
    labels: Option<&[String]>,
    cfg: &CartogramConfig,
    theme: &Theme,
) -> Result<CartogramResult, CoreError> {
    if rings_per_feature.len() != values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "cartogram features ({}) and values ({}) must have equal length",
            rings_per_feature.len(),
            values.len()
        )));
    }
    if let Some(cv) = color_values
        && cv.len() != values.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "cartogram color_values ({}) and values ({}) must have equal length",
            cv.len(),
            values.len()
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.as_str()
    } else {
        cfg.colormap.as_str()
    };
    let cmap = Colormap::by_name(cmap_name)?;
    let col_src = color_values.unwrap_or(values);

    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    for &v in col_src {
        if v.is_finite() {
            dmin = dmin.min(v);
            dmax = dmax.max(v);
        }
    }
    let vmin = cfg
        .vmin
        .filter(|v| v.is_finite())
        .unwrap_or(if dmin.is_finite() { dmin } else { 0.0 });
    let vmax = cfg
        .vmax
        .filter(|v| v.is_finite())
        .unwrap_or(if dmax.is_finite() { dmax } else { 1.0 });

    let dark = is_dark_theme(theme);
    let edgecolor = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        Some(cfg.edgecolor.unwrap_or_else(|| {
            if dark {
                Color::from_rgba8(0x16, 0x1b, 0x22, 230)
            } else {
                Color::from_rgba8(0xff, 0xff, 0xff, 230)
            }
        }))
    } else {
        None
    };
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        cfg.edgewidth
    } else {
        0.0
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let geo_ctx = geo_ctx_from_axes(ax);

    // Project feature polygon rings into working 2D map coordinates
    let mut projected_features: Vec<Vec<Vec<[f64; 2]>>> =
        Vec::with_capacity(rings_per_feature.len());
    for rings in rings_per_feature {
        let mut p_rings = Vec::new();
        for ring in rings {
            let mut pr = Vec::with_capacity(ring.len());
            for &(lon, lat) in ring {
                if let Some(pt) = project_pt(lon, lat, geo_ctx) {
                    pr.push(pt);
                }
            }
            if pr.len() >= 3 {
                p_rings.push(pr);
            }
        }
        projected_features.push(p_rings);
    }

    match cfg.kind {
        CartogramKind::Dorling => {
            // Optional muted footprint background
            if cfg.show_background {
                let bg_fill = if dark {
                    Color::from_rgba8(0x28, 0x30, 0x3d, 110)
                } else {
                    Color::from_rgba8(0xe5, 0xe7, 0xeb, 130)
                };
                let bg_edge = if dark {
                    Color::from_rgba8(0x47, 0x55, 0x69, 120)
                } else {
                    Color::from_rgba8(0x94, 0xa3, 0xb8, 120)
                };
                for rings in rings_per_feature {
                    for ring in rings {
                        if ring.len() >= 3 {
                            ax.add_patch(PatchSpec::Polygon {
                                points: ring.iter().map(|&(lo, la)| [lo, la]).collect(),
                                facecolor: bg_fill,
                                edgecolor: Some(bg_edge),
                                edgewidth: 0.35,
                                alpha: 0.55,
                                hatch: HatchPattern::None,
                                zorder: Some(cfg.zorder - 1),
                                exclude_from_bounds: false,
                            });
                        }
                    }
                }
            }

            let mut active_indices = Vec::new();
            let mut centroids = Vec::new();
            let mut bboxes = Vec::new();
            let mut active_vals = Vec::new();

            let mut g_min_x = f64::INFINITY;
            let mut g_max_x = f64::NEG_INFINITY;
            let mut g_min_y = f64::INFINITY;
            let mut g_max_y = f64::NEG_INFINITY;

            for (i, (p_rings, &v)) in projected_features.iter().zip(values.iter()).enumerate() {
                if p_rings.is_empty() || !v.is_finite() || v <= 0.0 {
                    continue;
                }
                let (_, c) = feature_area_centroid(p_rings);
                let mut fx0 = f64::INFINITY;
                let mut fx1 = f64::NEG_INFINITY;
                let mut fy0 = f64::INFINITY;
                let mut fy1 = f64::NEG_INFINITY;
                for r in p_rings {
                    for p in r {
                        fx0 = fx0.min(p[0]);
                        fx1 = fx1.max(p[0]);
                        fy0 = fy0.min(p[1]);
                        fy1 = fy1.max(p[1]);
                    }
                }
                g_min_x = g_min_x.min(fx0);
                g_max_x = g_max_x.max(fx1);
                g_min_y = g_min_y.min(fy0);
                g_max_y = g_max_y.max(fy1);

                active_indices.push(i);
                centroids.push(c);
                bboxes.push([fx0, fy0, fx1, fy1]);
                active_vals.push(v);
            }

            if active_indices.is_empty() {
                return Ok(CartogramResult {
                    kind: CartogramKind::Dorling,
                    vmin,
                    vmax,
                    circles: Vec::new(),
                    max_overlap: 0.0,
                    initial_area_error: 0.0,
                    final_area_error: 0.0,
                    deformed_areas: Vec::new(),
                    target_areas: Vec::new(),
                });
            }

            let bbox_area = ((g_max_x - g_min_x).max(1e-3)) * ((g_max_y - g_min_y).max(1e-3));
            let target_total_circle_area = bbox_area * cfg.area_scale.clamp(0.05, 0.85);
            let sum_vals: f64 = active_vals.iter().sum();
            let radii: Vec<f64> = active_vals
                .iter()
                .map(|&v| ((target_total_circle_area * (v / sum_vals)) / PI).sqrt())
                .collect();

            let proj_bounds = geo_ctx.map(|(p, _)| plotato_geo::projection_bounds(p));
            let (positions, max_overlap) = solve_dorling_layout_bounded(
                &centroids,
                &radii,
                &bboxes,
                cfg.padding,
                cfg.max_iter,
                proj_bounds,
            );

            let mut circles = Vec::with_capacity(active_indices.len());
            let n_seg = 48usize;
            for (k, &orig_idx) in active_indices.iter().enumerate() {
                let cx = positions[k][0];
                let cy = positions[k][1];
                let r = radii[k];
                let cv = col_src[orig_idx];
                let col = if cv.is_finite() {
                    let t = ax.config.color_norm.normalize(cv, vmin, vmax);
                    cmap.sample(t)
                } else {
                    Color::from_rgba8(0x94, 0xa3, 0xb8, 255)
                };
                let lbl = labels
                    .and_then(|ls| ls.get(orig_idx))
                    .cloned()
                    .unwrap_or_default();

                // Sample undistorted circle in projected space and map back to axes coordinates
                let mut poly_pts = Vec::with_capacity(n_seg);
                for s in 0..n_seg {
                    let ang = TAU * (s as f64) / (n_seg as f64);
                    let px = cx + r * ang.cos();
                    let py = cy + r * ang.sin();
                    if let Some(pt) = unproject_pt(px, py, geo_ctx) {
                        poly_pts.push(pt);
                    }
                }
                if poly_pts.len() >= 3 {
                    ax.add_patch(PatchSpec::Polygon {
                        points: poly_pts,
                        facecolor: col,
                        edgecolor,
                        edgewidth,
                        alpha,
                        hatch: HatchPattern::None,
                        zorder: Some(cfg.zorder),
                        exclude_from_bounds: false,
                    });
                }

                if cfg.show_labels
                    && !lbl.trim().is_empty()
                    && let Some(center_pt) = unproject_pt(cx, cy, geo_ctx)
                {
                    let lum = 0.2126 * col.r + 0.7152 * col.g + 0.0722 * col.b;
                    let text_col = if lum < 0.45 {
                        Color::WHITE
                    } else {
                        Color::from_rgba8(0x11, 0x18, 0x27, 255)
                    };
                    ax.annotations.push(AnnotationSpec {
                        text: lbl.clone(),
                        x: center_pt[0],
                        y: center_pt[1],
                        color: Some(text_col),
                        font_size: Some(cfg.label_fontsize.clamp(5.0, 14.0)),
                        align: TextAlign::Center,
                        valign: TextVAlign::Center,
                        font_weight: FontWeight::Bold,
                        italic: false,
                        linespacing: None,
                        in_axes_fraction: false,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width: 0.0,
                        bbox_facecolor: None,
                        bbox_edgecolor: None,
                        bbox_pad: 0.0,
                        bbox_radius_pt: None,
                        bbox_linewidth: None,
                        clip_on: Some(true),
                    });
                }

                circles.push(DorlingCircle {
                    x: cx,
                    y: cy,
                    radius: r,
                    orig_x: centroids[k][0],
                    orig_y: centroids[k][1],
                    value: active_vals[k],
                    color_value: cv,
                    label: lbl,
                    color_hex: col.to_hex(),
                });
            }

            if geo_ctx.is_none() {
                ax.config.aspect = Some(1.0);
            }

            Ok(CartogramResult {
                kind: CartogramKind::Dorling,
                vmin,
                vmax,
                circles,
                max_overlap,
                initial_area_error: 0.0,
                final_area_error: 0.0,
                deformed_areas: Vec::new(),
                target_areas: Vec::new(),
            })
        }
        CartogramKind::Contiguous => {
            let (deformed, initial_err, final_err, deformed_areas, target_areas) =
                solve_contiguous_cartogram(
                    &projected_features,
                    values,
                    cfg.grid_size,
                    cfg.diffusion_passes,
                );

            let missing_col = if dark {
                Color::from_rgba8(0x2b, 0x31, 0x3c, 255)
            } else {
                Color::from_rgba8(0xe4, 0xe0, 0xd8, 255)
            };

            for (i, rings) in deformed.iter().enumerate() {
                let cv = col_src[i];
                let col = if cv.is_finite() {
                    let t = ax.config.color_norm.normalize(cv, vmin, vmax);
                    cmap.sample(t)
                } else {
                    missing_col
                };
                for ring in rings {
                    let mut pts = Vec::with_capacity(ring.len());
                    for p in ring {
                        if let Some(u) = unproject_pt(p[0], p[1], geo_ctx) {
                            pts.push(u);
                        }
                    }
                    if pts.len() >= 3 {
                        ax.add_patch(PatchSpec::Polygon {
                            points: pts,
                            facecolor: col,
                            edgecolor,
                            edgewidth,
                            alpha,
                            hatch: HatchPattern::None,
                            zorder: Some(cfg.zorder),
                            exclude_from_bounds: false,
                        });
                    }
                }
            }

            if geo_ctx.is_none() {
                ax.config.aspect = Some(1.0);
            }

            Ok(CartogramResult {
                kind: CartogramKind::Contiguous,
                vmin,
                vmax,
                circles: Vec::new(),
                max_overlap: 0.0,
                initial_area_error: initial_err,
                final_area_error: final_err,
                deformed_areas,
                target_areas,
            })
        }
    }
}

/// Apply a country-level Dorling or Contiguous cartogram over Natural Earth countries.
pub fn apply_country_cartogram(
    ax: &mut AxesSpec,
    country_values: &[(&str, f64)],
    country_color_values: Option<&[(&str, f64)]>,
    cfg: &CartogramConfig,
    theme: &Theme,
    resolution: NaturalEarthResolution,
    cache_dir: Option<&Path>,
) -> Result<CartogramResult, CoreError> {
    let loaded =
        load_natural_earth_countries(resolution, cache_dir).map_err(CoreError::InvalidSpec)?;
    let countries = loaded.countries;

    let mut val_map: HashMap<String, f64> = HashMap::with_capacity(country_values.len());
    for &(q, v) in country_values {
        if let Some(rec) = plotato_geo::find_country(q) {
            val_map.insert(rec.iso_a3.to_ascii_uppercase(), v);
        } else {
            val_map.insert(q.trim().to_ascii_uppercase(), v);
        }
    }

    let col_map: Option<HashMap<String, f64>> = country_color_values.map(|pairs| {
        let mut m = HashMap::with_capacity(pairs.len());
        for &(q, v) in pairs {
            if let Some(rec) = plotato_geo::find_country(q) {
                m.insert(rec.iso_a3.to_ascii_uppercase(), v);
            } else {
                m.insert(q.trim().to_ascii_uppercase(), v);
            }
        }
        m
    });

    let mut rings = Vec::with_capacity(countries.len());
    let mut vals = Vec::with_capacity(countries.len());
    let mut cols = Vec::with_capacity(countries.len());
    let mut lbls = Vec::with_capacity(countries.len());

    for rec in &countries {
        let lookup = |m: &HashMap<String, f64>| {
            m.get(&rec.iso_a3.to_ascii_uppercase())
                .or_else(|| m.get(&rec.iso_a2.to_ascii_uppercase()))
                .or_else(|| m.get(&rec.name.to_ascii_uppercase()))
                .copied()
                .unwrap_or(f64::NAN)
        };
        let v = lookup(&val_map);
        if cfg.kind == CartogramKind::Dorling && (!v.is_finite() || v <= 0.0) {
            // Keep unmatched countries out of active Dorling circles unless background enabled
            rings.push(rec.rings.clone());
            vals.push(f64::NAN);
            cols.push(f64::NAN);
            lbls.push(rec.iso_a3.clone());
        } else {
            rings.push(rec.rings.clone());
            vals.push(v);
            cols.push(col_map.as_ref().map(lookup).unwrap_or(v));
            lbls.push(rec.iso_a3.clone());
        }
    }

    apply_cartogram(
        ax,
        &rings,
        &vals,
        col_map.as_ref().map(|_| cols.as_slice()),
        Some(&lbls),
        cfg,
        theme,
    )
}

fn prop_f64(props: &serde_json::Map<String, Value>, key: &str) -> f64 {
    match props.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Apply a GeoJSON or TopoJSON cartogram keyed by `value_property` (and optional `color_property`).
pub fn apply_geojson_cartogram(
    ax: &mut AxesSpec,
    geo_json: &str,
    value_property: &str,
    color_property: Option<&str>,
    label_property: Option<&str>,
    cfg: &CartogramConfig,
    theme: &Theme,
) -> Result<CartogramResult, CoreError> {
    let features = parse_geo_features_auto(geo_json, None).map_err(CoreError::InvalidSpec)?;
    let mut rings = Vec::with_capacity(features.len());
    let mut vals = Vec::with_capacity(features.len());
    let mut cols = Vec::with_capacity(features.len());
    let mut lbls = Vec::with_capacity(features.len());
    for feat in features {
        let v = prop_f64(&feat.properties, value_property);
        let c = color_property
            .map(|k| prop_f64(&feat.properties, k))
            .unwrap_or(v);
        let l = label_property
            .and_then(|k| feat.properties.get(k).and_then(Value::as_str))
            .map(ToOwned::to_owned)
            .or_else(|| feat.id.clone())
            .unwrap_or_default();
        rings.push(feat.rings);
        vals.push(v);
        cols.push(c);
        lbls.push(l);
    }
    apply_cartogram(
        ax,
        &rings,
        &vals,
        color_property.map(|_| cols.as_slice()),
        Some(&lbls),
        cfg,
        theme,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    fn square_ring(x0: f64, y0: f64, size: f64) -> Vec<(f64, f64)> {
        vec![
            (x0, y0),
            (x0 + size, y0),
            (x0 + size, y0 + size),
            (x0, y0 + size),
        ]
    }

    #[test]
    fn dorling_cartogram_has_zero_overlap_and_proportional_areas() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        // 6 closely packed squares with wildly varying weights
        let rings = vec![
            vec![square_ring(0.0, 0.0, 2.0)],
            vec![square_ring(2.0, 0.0, 2.0)],
            vec![square_ring(4.0, 0.0, 2.0)],
            vec![square_ring(0.0, 2.0, 2.0)],
            vec![square_ring(2.0, 2.0, 2.0)],
            vec![square_ring(4.0, 2.0, 2.0)],
        ];
        let vals = [100.0, 25.0, 400.0, 9.0, 64.0, 144.0];
        let cfg = CartogramConfig {
            kind: CartogramKind::Dorling,
            padding: 0.05,
            ..CartogramConfig::default()
        };
        let res =
            apply_cartogram(&mut ax, &rings, &vals, None, None, &cfg, &Theme::default()).unwrap();
        assert_eq!(res.circles.len(), 6);
        assert!(
            res.max_overlap <= 1e-6,
            "Dorling circles must not overlap; max_overlap={}",
            res.max_overlap
        );
        // Verify circle areas are strictly proportional to values: r_2^2 / r_0^2 == 400 / 100 == 4
        let ratio = (res.circles[2].radius.powi(2)) / (res.circles[0].radius.powi(2));
        assert!(
            (ratio - 4.0).abs() < 1e-6,
            "area ratio expected 4.0, got {ratio}"
        );
    }

    #[test]
    fn contiguous_gastner_newman_reduces_area_error() {
        // 2x2 contiguous grid of equal-area squares with 4:1 value contrast
        let rings = vec![
            vec![vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]],
            vec![vec![[10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0]]],
            vec![vec![[0.0, 10.0], [10.0, 10.0], [10.0, 20.0], [0.0, 20.0]]],
            vec![vec![[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]],
        ];
        let vals = [40.0, 10.0, 10.0, 40.0];
        let (_, init_err, final_err, final_areas, _) =
            solve_contiguous_cartogram(&rings, &vals, 40, 3);
        assert!(
            final_err < init_err * 0.45,
            "contiguous cartogram should strongly reduce area error: init={init_err}, final={final_err}"
        );
        // High-value cells (0 and 3) must expand noticeably relative to low-value cells (1 and 2)
        assert!(final_areas[0] > final_areas[1] * 2.0);
        assert!(final_areas[3] > final_areas[2] * 2.0);
    }
}
