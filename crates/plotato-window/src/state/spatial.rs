//! Spatial hover index cache for sub-millisecond nearest-point lookup in `plotato-window`.
//!
//! Lazily indexes large 2D series per subplot using:
//! - Zero-memory `O(log N)` binary search for monotonic-X 1D series (e.g. `100k_line`)
//! - Flat CSR 64x64 uniform 2D grid for general point clouds (e.g. `50k_scatter`)
//! - AABB early rejection for small series
//!
//! Preserves exact tie-breaking (minimum `nx.hypot(ny)`, then earliest `(series_index, point_index)`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use plotato_core::{AxesSpec, SeriesSpec};

use super::HoveredPoint;

const GRID_DIM: usize = 64;
const SMALL_SERIES_THRESHOLD: usize = 128;

#[derive(Debug, Clone, Copy)]
struct GridPoint {
    x: f64,
    y: f64,
    point_index: u32,
}

#[derive(Debug)]
struct UniformGrid2D {
    xmin: f64,
    ymin: f64,
    inv_cell_x: f64,
    inv_cell_y: f64,
    offsets: Vec<u32>,
    points: Vec<GridPoint>,
}

impl UniformGrid2D {
    fn build(xmin: f64, xmax: f64, ymin: f64, ymax: f64, pts: &[GridPoint]) -> Self {
        let num_cells = GRID_DIM * GRID_DIM;
        let x_span = (xmax - xmin).max(1e-30);
        let y_span = (ymax - ymin).max(1e-30);
        let inv_cell_x = (GRID_DIM as f64) / x_span;
        let inv_cell_y = (GRID_DIM as f64) / y_span;

        let mut counts = vec![0u32; num_cells];
        for p in pts {
            let cx =
                (((p.x - xmin) * inv_cell_x) as isize).clamp(0, (GRID_DIM - 1) as isize) as usize;
            let cy =
                (((p.y - ymin) * inv_cell_y) as isize).clamp(0, (GRID_DIM - 1) as isize) as usize;
            counts[cy * GRID_DIM + cx] += 1;
        }

        let mut offsets = vec![0u32; num_cells + 1];
        let mut acc = 0u32;
        for cell in 0..num_cells {
            offsets[cell] = acc;
            acc += counts[cell];
        }
        offsets[num_cells] = acc;

        let mut write_pos = offsets[..num_cells].to_vec();
        let mut sorted = vec![
            GridPoint {
                x: 0.0,
                y: 0.0,
                point_index: 0,
            };
            pts.len()
        ];
        for &p in pts {
            let cx =
                (((p.x - xmin) * inv_cell_x) as isize).clamp(0, (GRID_DIM - 1) as isize) as usize;
            let cy =
                (((p.y - ymin) * inv_cell_y) as isize).clamp(0, (GRID_DIM - 1) as isize) as usize;
            let cell = cy * GRID_DIM + cx;
            let dst = write_pos[cell] as usize;
            sorted[dst] = p;
            write_pos[cell] += 1;
        }

        Self {
            xmin,
            ymin,
            inv_cell_x,
            inv_cell_y,
            offsets,
            points: sorted,
        }
    }

    #[inline]
    fn cell_range(&self, lo: f64, hi: f64, origin: f64, inv_cell: f64) -> (usize, usize) {
        let c0 = (((lo - origin) * inv_cell).floor() as isize).clamp(0, (GRID_DIM - 1) as isize)
            as usize;
        let c1 = (((hi - origin) * inv_cell).floor() as isize).clamp(0, (GRID_DIM - 1) as isize)
            as usize;
        (c0, c1)
    }
}

#[derive(Debug)]
enum SeriesIndexKind {
    Small,
    MonotonicX,
    Grid(UniformGrid2D),
}

#[derive(Debug)]
struct SeriesSpatialEntry {
    series_index: usize,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    kind: SeriesIndexKind,
}

/// Fast O(series_count) structural/endpoint fingerprint guarding against direct `pub current_spec` edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AxesDataFingerprint {
    series_len: usize,
    total_points: usize,
    edge_hash: u64,
}

fn mix_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h = h.wrapping_mul(0x517c_c1b7_2722_0a95);
    h.rotate_left(13)
}

fn fingerprint_axes(ax: &AxesSpec) -> AxesDataFingerprint {
    let mut total_points = 0usize;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (si, s) in ax.series.iter().enumerate() {
        h = mix_u64(h, si as u64);
        match s {
            SeriesSpec::Line { x, y, .. }
            | SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::ErrorBar { x, y, .. }
            | SeriesSpec::Stem { x, y, .. } => {
                let n = x.len().min(y.len());
                total_points += n;
                h = mix_u64(h, n as u64);
                if n > 0 {
                    h = mix_u64(h, x[0].to_bits());
                    h = mix_u64(h, y[0].to_bits());
                    h = mix_u64(h, x[n / 2].to_bits());
                    h = mix_u64(h, y[n / 2].to_bits());
                    h = mix_u64(h, x[n - 1].to_bits());
                    h = mix_u64(h, y[n - 1].to_bits());
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                total_points += n;
                h = mix_u64(h, (n as u64) ^ (u64::from(*horizontal) << 63));
                if n > 0 {
                    let b0 = bottoms
                        .as_ref()
                        .and_then(|b| b.first().copied())
                        .unwrap_or(0.0);
                    let bl = bottoms
                        .as_ref()
                        .and_then(|b| b.get(n - 1).copied())
                        .unwrap_or(0.0);
                    h = mix_u64(h, positions[0].to_bits());
                    h = mix_u64(h, (b0 + heights[0]).to_bits());
                    h = mix_u64(h, positions[n - 1].to_bits());
                    h = mix_u64(h, (bl + heights[n - 1]).to_bits());
                }
            }
            _ => {}
        }
    }
    AxesDataFingerprint {
        series_len: ax.series.len(),
        total_points,
        edge_hash: h,
    }
}

#[derive(Debug)]
struct AxesSpatialIndex {
    fingerprint: AxesDataFingerprint,
    entries: Vec<SeriesSpatialEntry>,
}

impl AxesSpatialIndex {
    fn build(ax: &AxesSpec, fingerprint: AxesDataFingerprint) -> Self {
        let mut entries = Vec::with_capacity(ax.series.len());
        let mut scratch = Vec::new();
        for (series_index, series) in ax.series.iter().enumerate() {
            match series {
                SeriesSpec::Line { x, y, .. }
                | SeriesSpec::Scatter { x, y, .. }
                | SeriesSpec::ErrorBar { x, y, .. }
                | SeriesSpec::Stem { x, y, .. } => {
                    let n = x.len().min(y.len());
                    if n == 0 {
                        continue;
                    }
                    let mut xmin = f64::INFINITY;
                    let mut xmax = f64::NEG_INFINITY;
                    let mut ymin = f64::INFINITY;
                    let mut ymax = f64::NEG_INFINITY;
                    let mut monotonic_x = true;
                    let mut prev_x = f64::NEG_INFINITY;
                    let mut finite_count = 0usize;
                    for i in 0..n {
                        let xi = x[i];
                        let yi = y[i];
                        if xi.is_finite() && yi.is_finite() {
                            finite_count += 1;
                            if xi < prev_x {
                                monotonic_x = false;
                            }
                            prev_x = xi;
                            if xi < xmin {
                                xmin = xi;
                            }
                            if xi > xmax {
                                xmax = xi;
                            }
                            if yi < ymin {
                                ymin = yi;
                            }
                            if yi > ymax {
                                ymax = yi;
                            }
                        } else {
                            monotonic_x = false;
                        }
                    }
                    if finite_count == 0 {
                        continue;
                    }
                    let kind = if finite_count <= SMALL_SERIES_THRESHOLD {
                        SeriesIndexKind::Small
                    } else if monotonic_x && n == finite_count {
                        SeriesIndexKind::MonotonicX
                    } else {
                        scratch.clear();
                        scratch.reserve(finite_count.saturating_sub(scratch.capacity()));
                        for i in 0..n {
                            let xi = x[i];
                            let yi = y[i];
                            if xi.is_finite() && yi.is_finite() {
                                scratch.push(GridPoint {
                                    x: xi,
                                    y: yi,
                                    point_index: i as u32,
                                });
                            }
                        }
                        SeriesIndexKind::Grid(UniformGrid2D::build(
                            xmin, xmax, ymin, ymax, &scratch,
                        ))
                    };
                    entries.push(SeriesSpatialEntry {
                        series_index,
                        xmin,
                        xmax,
                        ymin,
                        ymax,
                        kind,
                    });
                }
                SeriesSpec::Bar {
                    positions,
                    heights,
                    bottoms,
                    horizontal,
                    ..
                } => {
                    let n = positions.len().min(heights.len());
                    if n == 0 {
                        continue;
                    }
                    let mut xmin = f64::INFINITY;
                    let mut xmax = f64::NEG_INFINITY;
                    let mut ymin = f64::INFINITY;
                    let mut ymax = f64::NEG_INFINITY;
                    let mut finite_count = 0usize;
                    scratch.clear();
                    for i in 0..n {
                        let base = bottoms
                            .as_ref()
                            .and_then(|b| b.get(i).copied())
                            .unwrap_or(0.0);
                        let tip = base + heights[i];
                        let (px, py) = if *horizontal {
                            (tip, positions[i])
                        } else {
                            (positions[i], tip)
                        };
                        if px.is_finite() && py.is_finite() {
                            finite_count += 1;
                            xmin = xmin.min(px);
                            xmax = xmax.max(px);
                            ymin = ymin.min(py);
                            ymax = ymax.max(py);
                            if n > SMALL_SERIES_THRESHOLD {
                                scratch.push(GridPoint {
                                    x: px,
                                    y: py,
                                    point_index: i as u32,
                                });
                            }
                        }
                    }
                    if finite_count == 0 {
                        continue;
                    }
                    let kind = if finite_count <= SMALL_SERIES_THRESHOLD {
                        SeriesIndexKind::Small
                    } else {
                        SeriesIndexKind::Grid(UniformGrid2D::build(
                            xmin, xmax, ymin, ymax, &scratch,
                        ))
                    };
                    entries.push(SeriesSpatialEntry {
                        series_index,
                        xmin,
                        xmax,
                        ymin,
                        ymax,
                        kind,
                    });
                }
                _ => {}
            }
        }
        Self {
            fingerprint,
            entries,
        }
    }
}

/// Thread-safe, O(1)-cloneable per-axes hover spatial cache.
#[derive(Debug, Default)]
pub(super) struct SpatialHoverCache {
    inner: Arc<Mutex<HashMap<usize, Arc<AxesSpatialIndex>>>>,
}

impl Clone for SpatialHoverCache {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl SpatialHoverCache {
    pub(super) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn get_or_build(&self, ax: &AxesSpec) -> Arc<AxesSpatialIndex> {
        let fp = fingerprint_axes(ax);
        if let Ok(guard) = self.inner.lock()
            && let Some(cached) = guard.get(&ax.id)
            && cached.fingerprint == fp
        {
            return Arc::clone(cached);
        }
        let built = Arc::new(AxesSpatialIndex::build(ax, fp));
        if let Ok(mut guard) = self.inner.lock() {
            guard.insert(ax.id, Arc::clone(&built));
        }
        built
    }

    pub(super) fn nearest_data_point_within(
        &self,
        ax: &AxesSpec,
        axes_id: usize,
        data_pt: (f64, f64),
        span: (f64, f64),
        tolerance: f64,
    ) -> Option<HoveredPoint> {
        let (data_x, data_y) = data_pt;
        let (x_span, y_span) = span;
        let index = self.get_or_build(ax);
        let inv_x = 1.0 / x_span;
        let inv_y = 1.0 / y_span;

        // Track best scalar candidate; defer String label allocation until final winner.
        let mut best_dist = f64::INFINITY;
        let mut best_series = usize::MAX;
        let mut best_point = usize::MAX;
        let mut best_x = 0.0f64;
        let mut best_y = 0.0f64;

        let mut cur_tol = tolerance;
        // Slight ULP pad for box pre-filter so hypot boundary matches linear scan identically.
        let mut tol_x = cur_tol * x_span * (1.0 + 1e-12) + 1e-15;
        let mut tol_y = cur_tol * y_span * (1.0 + 1e-12) + 1e-15;

        let update_win = |si: usize,
                          pi: usize,
                          px: f64,
                          py: f64,
                          best_dist: &mut f64,
                          best_series: &mut usize,
                          best_point: &mut usize,
                          best_x: &mut f64,
                          best_y: &mut f64,
                          cur_tol: &mut f64,
                          tol_x: &mut f64,
                          tol_y: &mut f64| {
            if (px - data_x).abs() > *tol_x || (py - data_y).abs() > *tol_y {
                return;
            }
            let nx = (px - data_x) * inv_x;
            let ny = (py - data_y) * inv_y;
            let dist = nx.hypot(ny);
            if dist <= tolerance
                && (dist < *best_dist
                    || (dist == *best_dist
                        && (si < *best_series || (si == *best_series && pi < *best_point))))
            {
                *best_dist = dist;
                *best_series = si;
                *best_point = pi;
                *best_x = px;
                *best_y = py;
                *cur_tol = dist;
                *tol_x = dist * x_span * (1.0 + 1e-12) + 1e-15;
                *tol_y = dist * y_span * (1.0 + 1e-12) + 1e-15;
            }
        };

        for entry in &index.entries {
            if data_x + tol_x < entry.xmin
                || data_x - tol_x > entry.xmax
                || data_y + tol_y < entry.ymin
                || data_y - tol_y > entry.ymax
            {
                continue;
            }
            let si = entry.series_index;
            match &entry.kind {
                SeriesIndexKind::MonotonicX => {
                    if let Some(series) = ax.series.get(si)
                        && let Some((xs, ys)) = xy_slices(series)
                    {
                        let n = xs.len().min(ys.len());
                        // Start at the x index nearest `data_x` and expand outward so `tol_x`
                        // tightens immediately on near-curve hovers (O(log N) + O(1) typical).
                        let mid = xs[..n].partition_point(|&v| v < data_x);
                        let mut r = mid;
                        let mut l = mid;
                        loop {
                            let can_r = r < n && xs[r] <= data_x + tol_x;
                            let can_l = l > 0 && xs[l - 1] >= data_x - tol_x;
                            if !can_r && !can_l {
                                break;
                            }
                            if can_r {
                                update_win(
                                    si,
                                    r,
                                    xs[r],
                                    ys[r],
                                    &mut best_dist,
                                    &mut best_series,
                                    &mut best_point,
                                    &mut best_x,
                                    &mut best_y,
                                    &mut cur_tol,
                                    &mut tol_x,
                                    &mut tol_y,
                                );
                                r += 1;
                            }
                            if can_l && l > 0 {
                                l -= 1;
                                if xs[l] >= data_x - tol_x {
                                    update_win(
                                        si,
                                        l,
                                        xs[l],
                                        ys[l],
                                        &mut best_dist,
                                        &mut best_series,
                                        &mut best_point,
                                        &mut best_x,
                                        &mut best_y,
                                        &mut cur_tol,
                                        &mut tol_x,
                                        &mut tol_y,
                                    );
                                }
                            }
                        }
                    }
                }
                SeriesIndexKind::Grid(grid) => {
                    let (cx0, cx1) =
                        grid.cell_range(data_x - tol_x, data_x + tol_x, grid.xmin, grid.inv_cell_x);
                    let (cy0, cy1) =
                        grid.cell_range(data_y - tol_y, data_y + tol_y, grid.ymin, grid.inv_cell_y);
                    for cy in cy0..=cy1 {
                        let row = cy * GRID_DIM;
                        let start = grid.offsets[row + cx0] as usize;
                        let end = grid.offsets[row + cx1 + 1] as usize;
                        for pt in &grid.points[start..end] {
                            update_win(
                                si,
                                pt.point_index as usize,
                                pt.x,
                                pt.y,
                                &mut best_dist,
                                &mut best_series,
                                &mut best_point,
                                &mut best_x,
                                &mut best_y,
                                &mut cur_tol,
                                &mut tol_x,
                                &mut tol_y,
                            );
                        }
                    }
                }
                SeriesIndexKind::Small => {
                    if let Some(series) = ax.series.get(si) {
                        visit_small_series(series, |pi, px, py| {
                            update_win(
                                si,
                                pi,
                                px,
                                py,
                                &mut best_dist,
                                &mut best_series,
                                &mut best_point,
                                &mut best_x,
                                &mut best_y,
                                &mut cur_tol,
                                &mut tol_x,
                                &mut tol_y,
                            );
                        });
                    }
                }
            }
        }

        if best_series == usize::MAX {
            return None;
        }
        let series_label = ax
            .series
            .get(best_series)
            .and_then(SeriesSpec::label)
            .map(str::to_string);
        Some(HoveredPoint {
            axes_id,
            series_index: best_series,
            series_label,
            point_index: best_point,
            x: best_x,
            y: best_y,
            normalized_distance: best_dist,
        })
    }
}

#[inline]
fn xy_slices(series: &SeriesSpec) -> Option<(&[f64], &[f64])> {
    match series {
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::Scatter { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Stem { x, y, .. } => Some((x, y)),
        _ => None,
    }
}

fn visit_small_series(series: &SeriesSpec, mut visit: impl FnMut(usize, f64, f64)) {
    match series {
        SeriesSpec::Line { x, y, .. }
        | SeriesSpec::Scatter { x, y, .. }
        | SeriesSpec::ErrorBar { x, y, .. }
        | SeriesSpec::Stem { x, y, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if x[i].is_finite() && y[i].is_finite() {
                    visit(i, x[i], y[i]);
                }
            }
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            horizontal,
            ..
        } => {
            let n = positions.len().min(heights.len());
            for i in 0..n {
                let base = bottoms
                    .as_ref()
                    .and_then(|b| b.get(i).copied())
                    .unwrap_or(0.0);
                let tip = base + heights[i];
                let (px, py) = if *horizontal {
                    (tip, positions[i])
                } else {
                    (positions[i], tip)
                };
                if px.is_finite() && py.is_finite() {
                    visit(i, px, py);
                }
            }
        }
        _ => {}
    }
}
