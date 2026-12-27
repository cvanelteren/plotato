use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};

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

fn clean_sorted(values: &[f64]) -> Vec<f64> {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    clean.sort_by(|a, b| a.total_cmp(b));
    clean
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn compute_histogram(
    values: &[f64],
    bins: usize,
    range: Option<(f64, f64)>,
    density: bool,
    cumulative: bool,
) -> HistogramResult {
    let sorted = clean_sorted(values);

    let explicit_range = range.and_then(|(a, b)| {
        if a.is_finite() && b.is_finite() {
            Some(if a <= b { (a, b) } else { (b, a) })
        } else {
            None
        }
    });

    if sorted.is_empty() {
        if let Some((r0, r1)) = explicit_range {
            let nbins = if bins == 0 { 10 } else { bins };
            let (lo, hi) = if (r1 - r0).abs() < 1e-15 {
                (r0 - 0.5, r1 + 0.5)
            } else {
                (r0, r1)
            };
            let w = (hi - lo) / nbins as f64;
            let mut edges: Vec<f64> = (0..=nbins).map(|i| lo + i as f64 * w).collect();
            edges[nbins] = hi;
            return HistogramResult {
                edges,
                counts: vec![0.0; nbins],
            };
        }
        return HistogramResult {
            edges: Vec::new(),
            counts: Vec::new(),
        };
    }

    let (mut min_v, mut max_v) =
        explicit_range.unwrap_or_else(|| (sorted[0], *sorted.last().unwrap()));
    if (max_v - min_v).abs() <= 1e-15 * min_v.abs().max(1.0) {
        min_v -= 0.5;
        max_v += 0.5;
    }

    let nbins = if bins > 0 {
        bins
    } else {
        let n = sorted.len() as f64;
        let sturges = (1.0 + n.log2()).ceil() as usize;
        let q1 = percentile_sorted(&sorted, 0.25);
        let q3 = percentile_sorted(&sorted, 0.75);
        let iqr = q3 - q1;
        let fd = if iqr > 0.0 && sorted.len() >= 2 {
            let bw = 2.0 * iqr * n.powf(-1.0 / 3.0);
            if bw > 0.0 {
                ((max_v - min_v) / bw).ceil() as usize
            } else {
                sturges
            }
        } else {
            sturges
        };
        fd.max(sturges).clamp(1, 512)
    };

    let width = (max_v - min_v) / nbins as f64;
    let mut edges: Vec<f64> = (0..=nbins).map(|i| min_v + i as f64 * width).collect();
    edges[nbins] = max_v;

    let mut counts = vec![0.0_f64; nbins];
    let mut total_in_range = 0.0_f64;

    for &v in &sorted {
        if v < min_v || v > max_v {
            continue;
        }
        let mut idx = if v == max_v {
            nbins - 1
        } else {
            (((v - min_v) / width).floor() as isize).clamp(0, (nbins - 1) as isize) as usize
        };
        while idx + 1 < nbins && v >= edges[idx + 1] {
            idx += 1;
        }
        while idx > 0 && v < edges[idx] {
            idx -= 1;
        }
        counts[idx] += 1.0;
        total_in_range += 1.0;
    }

    if density && total_in_range > 0.0 {
        for i in 0..nbins {
            let bin_w = edges[i + 1] - edges[i];
            if bin_w > 0.0 {
                counts[i] /= total_in_range * bin_w;
            }
        }
    }

    if cumulative {
        let mut acc = 0.0_f64;
        for i in 0..nbins {
            if density {
                let bin_w = edges[i + 1] - edges[i];
                acc += counts[i] * bin_w;
            } else {
                acc += counts[i];
            }
            counts[i] = acc;
        }
    }

    HistogramResult { edges, counts }
}

fn box_stats_sorted(sorted: &[f64]) -> BoxStats {
    if sorted.is_empty() {
        return BoxStats {
            min_whisker: 0.0,
            q1: 0.0,
            median: 0.0,
            q3: 0.0,
            max_whisker: 0.0,
            mean: 0.0,
            fliers: Vec::new(),
        };
    }

    let q1 = percentile_sorted(sorted, 0.25);
    let median = percentile_sorted(sorted, 0.50);
    let q3 = percentile_sorted(sorted, 0.75);
    let iqr = q3 - q1;
    let lo_fence = q1 - 1.5 * iqr;
    let hi_fence = q3 + 1.5 * iqr;

    let min_whisker = sorted
        .iter()
        .copied()
        .find(|&v| v >= lo_fence)
        .unwrap_or(sorted[0]);
    let max_whisker = sorted
        .iter()
        .copied()
        .rev()
        .find(|&v| v <= hi_fence)
        .unwrap_or(*sorted.last().unwrap());

    let fliers: Vec<f64> = sorted
        .iter()
        .copied()
        .filter(|&v| v < lo_fence || v > hi_fence)
        .collect();
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;

    BoxStats {
        min_whisker,
        q1,
        median,
        q3,
        max_whisker,
        mean,
        fliers,
    }
}

pub fn compute_box_stats(values: &[f64]) -> BoxStats {
    let sorted = clean_sorted(values);
    box_stats_sorted(&sorted)
}

fn kde_sorted(sorted: &[f64], n_points: usize) -> (Vec<f64>, Vec<f64>) {
    if sorted.is_empty() || n_points == 0 {
        return (Vec::new(), Vec::new());
    }

    let n = sorted.len() as f64;
    let min_v = sorted[0];
    let max_v = *sorted.last().unwrap();
    let mean = sorted.iter().sum::<f64>() / n;
    let std = if sorted.len() > 1 {
        let var = sorted
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / (sorted.len() - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };

    let q1 = percentile_sorted(sorted, 0.25);
    let q3 = percentile_sorted(sorted, 0.75);
    let iqr = q3 - q1;

    let scale = if iqr > 0.0 && std > 0.0 {
        std.min(iqr / 1.34)
    } else if std > 0.0 {
        std
    } else {
        0.0
    };

    let raw_h = 0.9 * scale * n.powf(-0.2);
    let span = max_v - min_v;
    let h = if raw_h.is_finite() && raw_h > 1e-12 {
        raw_h
    } else if span > 1e-12 {
        (span * 0.1).max(1e-6)
    } else {
        0.5 * min_v.abs().max(1.0)
    };

    let lo = min_v - 2.5 * h;
    let hi = max_v + 2.5 * h;

    let mut grid = Vec::with_capacity(n_points);
    if n_points == 1 {
        grid.push(0.5 * (lo + hi));
    } else {
        let step = (hi - lo) / (n_points - 1) as f64;
        for i in 0..n_points {
            grid.push(lo + i as f64 * step);
        }
        grid[n_points - 1] = hi;
    }

    let norm = 1.0 / (n * h * (2.0 * std::f64::consts::PI).sqrt());
    let inv_h = 1.0 / h;
    let mut density = Vec::with_capacity(n_points);
    for &gx in &grid {
        let mut sum = 0.0;
        for &v in sorted {
            let u = (gx - v) * inv_h;
            sum += (-0.5 * u * u).exp();
        }
        density.push((sum * norm).max(0.0));
    }

    (grid, density)
}

pub fn compute_kde(values: &[f64], n_points: usize) -> (Vec<f64>, Vec<f64>) {
    if n_points == 0 {
        return (Vec::new(), Vec::new());
    }
    let sorted = clean_sorted(values);
    kde_sorted(&sorted, n_points)
}

pub fn compute_violin_stats(values: &[f64], n_points: usize) -> ViolinStats {
    let sorted = clean_sorted(values);
    let (grid, density) = kde_sorted(&sorted, n_points);
    let box_stats = box_stats_sorted(&sorted);
    ViolinStats {
        grid,
        density,
        box_stats,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EdgeKey {
    Horiz(usize, usize),
    Vert(usize, usize),
}

pub fn compute_contours(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
) -> Vec<ContourLevel> {
    let Some(n_cells) = nrows.checked_mul(ncols) else {
        return Vec::new();
    };
    if nrows < 2 || ncols < 2 || z.len() != n_cells || levels.is_empty() {
        return Vec::new();
    }

    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == n_cells && y.len() == n_cells;
    if !is_1d && !is_2d {
        return Vec::new();
    }

    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for &xv in x {
        if xv.is_finite() {
            xmin = xmin.min(xv);
            xmax = xmax.max(xv);
        }
    }
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &yv in y {
        if yv.is_finite() {
            ymin = ymin.min(yv);
            ymax = ymax.max(yv);
        }
    }
    let grid_span = if xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite()
    {
        (xmax - xmin).max(ymax - ymin)
    } else {
        0.0
    };
    let seg_tol = if grid_span.is_finite() && grid_span > 0.0 {
        (grid_span * 1e-12).max(1e-150)
    } else {
        1e-12
    };
    let seg_tol_sq = seg_tol * seg_tol;

    let pt = |r: usize, c: usize| -> [f64; 2] {
        if is_1d {
            [x[c], y[r]]
        } else {
            let idx = r * ncols + c;
            [x[idx], y[idx]]
        }
    };

    let mut out = Vec::with_capacity(levels.len());

    for &level in levels {
        if !level.is_finite() {
            continue;
        }
        let mut segments: Vec<(EdgeKey, EdgeKey, [f64; 2], [f64; 2])> = Vec::new();

        for r in 0..(nrows - 1) {
            for c in 0..(ncols - 1) {
                let v0 = z[r * ncols + c];
                let v1 = z[r * ncols + (c + 1)];
                let v2 = z[(r + 1) * ncols + (c + 1)];
                let v3 = z[(r + 1) * ncols + c];
                if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() || !v3.is_finite() {
                    continue;
                }

                let p0 = pt(r, c);
                let p1 = pt(r, c + 1);
                let p2 = pt(r + 1, c + 1);
                let p3 = pt(r + 1, c);
                if !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                    || !p2[0].is_finite()
                    || !p2[1].is_finite()
                    || !p3[0].is_finite()
                    || !p3[1].is_finite()
                {
                    continue;
                }

                let b0 = (v0 >= level) as u8;
                let b1 = (v1 >= level) as u8;
                let b2 = (v2 >= level) as u8;
                let b3 = (v3 >= level) as u8;
                let mask = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);

                if mask == 0 || mask == 15 {
                    continue;
                }

                let edge_info = |edge_id: u8| -> (EdgeKey, [f64; 2]) {
                    let (key, pa, pb, va, vb) = match edge_id {
                        0 => (EdgeKey::Horiz(r, c), p0, p1, v0, v1),
                        1 => (EdgeKey::Vert(r, c + 1), p1, p2, v1, v2),
                        2 => (EdgeKey::Horiz(r + 1, c), p3, p2, v3, v2),
                        _ => (EdgeKey::Vert(r, c), p0, p3, v0, v3),
                    };
                    let denom = vb - va;
                    let t = if denom.abs() < 1e-15 {
                        0.5
                    } else {
                        ((level - va) / denom).clamp(0.0, 1.0)
                    };
                    (
                        key,
                        [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    )
                };

                let mut push_pair = |e_a: u8, e_b: u8| {
                    let (ka, pa) = edge_info(e_a);
                    let (kb, pb) = edge_info(e_b);
                    if !pts_close(pa, pb, seg_tol_sq) {
                        segments.push((ka, kb, pa, pb));
                    }
                };

                match mask {
                    1 | 14 => push_pair(3, 0),
                    2 | 13 => push_pair(0, 1),
                    3 | 12 => push_pair(3, 1),
                    4 | 11 => push_pair(1, 2),
                    6 | 9 => push_pair(0, 2),
                    7 | 8 => push_pair(2, 3),
                    5 => {
                        let vc = 0.25 * (v0 + v1 + v2 + v3);
                        if vc >= level {
                            push_pair(3, 2);
                            push_pair(0, 1);
                        } else {
                            push_pair(3, 0);
                            push_pair(1, 2);
                        }
                    }
                    10 => {
                        let vc = 0.25 * (v0 + v1 + v2 + v3);
                        if vc >= level {
                            push_pair(0, 3);
                            push_pair(2, 1);
                        } else {
                            push_pair(0, 1);
                            push_pair(2, 3);
                        }
                    }
                    _ => {}
                }
            }
        }

        let polylines = stitch_segments(&segments);
        out.push(ContourLevel { level, polylines });
    }

    out
}

fn pts_close(a: [f64; 2], b: [f64; 2], tol_sq: f64) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy <= tol_sq
}

fn stitch_segments<K: Copy + Ord>(segments: &[(K, K, [f64; 2], [f64; 2])]) -> Vec<Vec<[f64; 2]>> {
    if segments.is_empty() {
        return Vec::new();
    }

    let mut adj: BTreeMap<K, Vec<usize>> = BTreeMap::new();
    for (idx, &(ka, kb, _, _)) in segments.iter().enumerate() {
        adj.entry(ka).or_default().push(idx);
        adj.entry(kb).or_default().push(idx);
    }

    let mut used = vec![false; segments.len()];
    let mut polylines: Vec<Vec<[f64; 2]>> = Vec::new();

    let trace_from = |start_seg: usize,
                      start_key: K,
                      used: &mut [bool],
                      adj: &BTreeMap<K, Vec<usize>>|
     -> (Vec<[f64; 2]>, bool) {
        used[start_seg] = true;
        let (ka, kb, pa, pb) = segments[start_seg];
        let (first_pt, mut cur_key, mut cur_pt) = if start_key == ka {
            (pa, kb, pb)
        } else {
            (pb, ka, pa)
        };
        let mut poly = vec![first_pt, cur_pt];
        let mut closed = false;

        while let Some(neighbors) = adj.get(&cur_key) {
            let next_seg = neighbors.iter().copied().find(|&s| !used[s]);
            let Some(seg_idx) = next_seg else {
                if cur_key == start_key && poly.len() >= 3 {
                    closed = true;
                }
                break;
            };
            used[seg_idx] = true;
            let (na, nb, npa, npb) = segments[seg_idx];
            if cur_key == na {
                cur_key = nb;
                cur_pt = npb;
            } else {
                cur_key = na;
                cur_pt = npa;
            }
            poly.push(cur_pt);
            if cur_key == start_key {
                closed = true;
                break;
            }
        }

        (poly, closed)
    };

    // Pass 1: trace open chains starting at degree-1 boundary endpoints in deterministic key order.
    for (&key, segs) in &adj {
        if segs.len() == 1 {
            let s = segs[0];
            if !used[s] {
                let (poly, _) = trace_from(s, key, &mut used, &adj);
                polylines.push(poly);
            }
        }
    }

    // Pass 2: trace remaining closed loops (or any remaining segments).
    for i in 0..segments.len() {
        if !used[i] {
            let start_key = segments[i].0;
            let (mut poly, closed) = trace_from(i, start_key, &mut used, &adj);
            if closed
                && let (Some(&first), Some(&last)) = (poly.first(), poly.last())
                && !pts_close(first, last, 1e-24)
            {
                poly.push(first);
            }
            polylines.push(poly);
        }
    }

    // Clean consecutive duplicate points from vertex hits.
    for poly in &mut polylines {
        poly.dedup_by(|a, b| pts_close(*a, *b, 1e-24));
    }
    polylines.retain(|p| p.len() >= 2);

    // Coordinate-level stitching for open polylines meeting at grid vertices.
    merge_touching_open_polylines(&mut polylines);
    polylines
}

fn merge_touching_open_polylines(polylines: &mut Vec<Vec<[f64; 2]>>) {
    let n = polylines.len();
    if n <= 1 {
        return;
    }

    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for poly in polylines.iter() {
        for &[px, py] in poly {
            if px.is_finite() && py.is_finite() {
                xmin = xmin.min(px);
                xmax = xmax.max(px);
                ymin = ymin.min(py);
                ymax = ymax.max(py);
            }
        }
    }
    let span = if xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite() {
        (xmax - xmin).max(ymax - ymin)
    } else {
        0.0
    };
    let tol = if span.is_finite() && span > 0.0 {
        (span * 1e-10).max(1e-150)
    } else {
        1e-10
    };
    let tol_sq = tol * tol;
    let origin_x = if xmin.is_finite() { xmin } else { 0.0 };
    let origin_y = if ymin.is_finite() { ymin } else { 0.0 };

    let bucket_of = |p: [f64; 2]| -> (i64, i64) {
        (
            ((p[0] - origin_x) / tol).floor() as i64,
            ((p[1] - origin_y) / tol).floor() as i64,
        )
    };

    let is_open: Vec<bool> = polylines
        .iter()
        .map(|p| p.len() >= 2 && !(p.len() >= 3 && pts_close(p[0], *p.last().unwrap(), tol_sq)))
        .collect();

    // Spatial hash bucket index over endpoints of open polylines: (poly_idx, is_end).
    // Queries only inspect the 3x3 bucket neighborhood and select the smallest (poly_idx, is_end)
    // so output is strictly O(P) and 100% deterministic.
    let mut buckets: HashMap<(i64, i64), Vec<(usize, bool)>> = HashMap::with_capacity(n * 2);
    for (i, poly) in polylines.iter().enumerate() {
        if !is_open[i] {
            continue;
        }
        let start = poly[0];
        let end = *poly.last().unwrap();
        if start[0].is_finite() && start[1].is_finite() {
            buckets
                .entry(bucket_of(start))
                .or_default()
                .push((i, false));
        }
        if end[0].is_finite() && end[1].is_finite() {
            buckets.entry(bucket_of(end)).or_default().push((i, true));
        }
    }

    let endpoint_of = |polys: &[Vec<[f64; 2]>], idx: usize, is_end: bool| -> [f64; 2] {
        if is_end {
            *polys[idx].last().unwrap()
        } else {
            polys[idx][0]
        }
    };

    let find_match = |pt: [f64; 2],
                      consumed: &[bool],
                      buckets: &HashMap<(i64, i64), Vec<(usize, bool)>>,
                      polys: &[Vec<[f64; 2]>]|
     -> Option<(usize, bool)> {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return None;
        }
        let (bx, by) = bucket_of(pt);
        let mut best: Option<(usize, bool)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(entries) = buckets.get(&(bx + dx, by + dy)) {
                    for &(j, j_is_end) in entries {
                        if consumed[j] {
                            continue;
                        }
                        if let Some(cur_best) = best
                            && (j, j_is_end) >= cur_best
                        {
                            continue;
                        }
                        let cand = endpoint_of(polys, j, j_is_end);
                        if pts_close(pt, cand, tol_sq) {
                            best = Some((j, j_is_end));
                        }
                    }
                }
            }
        }
        best
    };

    let mut consumed = vec![false; n];
    let mut result: Vec<Vec<[f64; 2]>> = Vec::with_capacity(n);
    let mut chain: VecDeque<(usize, bool)> = VecDeque::new();

    for i in 0..n {
        if consumed[i] {
            continue;
        }
        consumed[i] = true;
        if !is_open[i] {
            result.push(std::mem::take(&mut polylines[i]));
            continue;
        }

        chain.clear();
        chain.push_back((i, false));
        let mut cur_head = polylines[i][0];
        let mut cur_tail = *polylines[i].last().unwrap();
        let mut closed = false;

        // Extend forward from cur_tail.
        while let Some((j, j_is_end)) = find_match(cur_tail, &consumed, &buckets, polylines) {
            consumed[j] = true;
            if !j_is_end {
                chain.push_back((j, false));
                cur_tail = *polylines[j].last().unwrap();
            } else {
                chain.push_back((j, true));
                cur_tail = polylines[j][0];
            }
            if pts_close(cur_tail, cur_head, tol_sq) {
                closed = true;
                break;
            }
        }

        // Extend backward from cur_head unless already closed into a loop.
        if !closed {
            while let Some((j, j_is_end)) = find_match(cur_head, &consumed, &buckets, polylines) {
                consumed[j] = true;
                if j_is_end {
                    chain.push_front((j, false));
                    cur_head = polylines[j][0];
                } else {
                    chain.push_front((j, true));
                    cur_head = *polylines[j].last().unwrap();
                }
                if pts_close(cur_tail, cur_head, tol_sq) {
                    break;
                }
            }
        }

        if chain.len() == 1 {
            result.push(std::mem::take(&mut polylines[i]));
        } else {
            let total_pts: usize = chain
                .iter()
                .map(|&(idx, _)| polylines[idx].len())
                .sum::<usize>()
                .saturating_sub(chain.len() - 1);
            let mut merged = Vec::with_capacity(total_pts);
            for (k, &(idx, rev)) in chain.iter().enumerate() {
                let piece = std::mem::take(&mut polylines[idx]);
                if k == 0 {
                    if rev {
                        merged.extend(piece.into_iter().rev());
                    } else {
                        merged.extend(piece);
                    }
                } else if rev {
                    merged.extend(piece.into_iter().rev().skip(1));
                } else {
                    merged.extend(piece.into_iter().skip(1));
                }
            }
            result.push(merged);
        }
    }

    *polylines = result;
}

/// Compute horizontal offsets and per-group bar/box width for `n_groups` dodged series.
pub fn compute_dodged_offsets(n_groups: usize, total_width: f64) -> (Vec<f64>, f64) {
    let n = n_groups.max(1);
    let w = total_width / n as f64;
    let offsets = (0..n)
        .map(|i| -0.5 * total_width + (i as f64 + 0.5) * w)
        .collect();
    (offsets, w * 0.9)
}

/// Exact pointy-top hexagonal lattice binning scaled to finite `(x, y)` data bounds.
///
/// Returns only non-empty hex cells (`count > 0`) sorted deterministically, with exact 6
/// corner vertices in data coordinates.
pub fn compute_hexbin(x: &[f64], y: &[f64], gridsize: usize) -> Vec<HexCell> {
    let n = x.len().min(y.len());
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut finite_count = 0usize;

    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if xi.is_finite() && yi.is_finite() {
            xmin = xmin.min(xi);
            xmax = xmax.max(xi);
            ymin = ymin.min(yi);
            ymax = ymax.max(yi);
            finite_count += 1;
        }
    }

    if finite_count == 0 {
        return Vec::new();
    }

    if (xmax - xmin).abs() <= 1e-15 * xmin.abs().max(1.0) {
        xmin -= 0.5;
        xmax += 0.5;
    }
    if (ymax - ymin).abs() <= 1e-15 * ymin.abs().max(1.0) {
        ymin -= 0.5;
        ymax += 0.5;
    }

    let nx = gridsize.max(1) as f64;
    let dx = xmax - xmin;
    let dy = ymax - ymin;
    let sx = dx / nx;
    let ry = dy / (nx * 3.0_f64.sqrt());

    let mut counts: HashMap<(i64, i64), usize> = HashMap::new();
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if !xi.is_finite() || !yi.is_finite() {
            continue;
        }
        let u = (xi - xmin) / sx;
        let v = (yi - ymin) / ry;

        // Fractional axial coordinates (q, r) for pointy-top hexes.
        let q_f = u - v / 3.0;
        let r_f = (2.0 / 3.0) * v;
        let s_f = -q_f - r_f;

        let mut rq = q_f.round();
        let mut rr = r_f.round();
        let rs = s_f.round();

        let dq = (rq - q_f).abs();
        let dr = (rr - r_f).abs();
        let ds = (rs - s_f).abs();

        if dq > dr && dq > ds {
            rq = -rr - rs;
        } else if dr > ds {
            rr = -rq - rs;
        }

        let key = (rq as i64, rr as i64);
        *counts.entry(key).or_insert(0) += 1;
    }

    let mut entries: Vec<((i64, i64), usize)> = counts.into_iter().collect();
    entries.sort_by_key(|&((q, r), _)| (r, q));

    let hx = 0.5 * sx;
    let hy = 0.5 * ry;
    entries
        .into_iter()
        .map(|((q, r), count)| {
            let cx = xmin + (q as f64 + 0.5 * r as f64) * sx;
            let cy = ymin + (1.5 * r as f64) * ry;
            let vertices = [
                [cx + hx, cy + hy],
                [cx, cy + ry],
                [cx - hx, cy + hy],
                [cx - hx, cy - hy],
                [cx, cy - ry],
                [cx + hx, cy - hy],
            ];
            HexCell {
                cx,
                cy,
                count,
                vertices,
            }
        })
        .collect()
}

/// RK2 bidirectional streamline integration on a bilinearly interpolated `(u, v)` vector field
/// with an occupancy mask grid of `(30 * density) x (30 * density)`.
pub fn compute_streamlines(
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
) -> Vec<Streamline> {
    let Some(n_cells) = nrows.checked_mul(ncols) else {
        return Vec::new();
    };
    if nrows < 2 || ncols < 2 || u.len() != n_cells || v.len() != n_cells {
        return Vec::new();
    }

    let yg_owned: Vec<f64>;
    let (xg, yg): (&[f64], &[f64]) = if x.len() == ncols && y.len() == nrows {
        (x, y)
    } else if x.len() == n_cells && y.len() == n_cells {
        yg_owned = (0..nrows).map(|r| y[r * ncols]).collect();
        (&x[..ncols], &yg_owned)
    } else {
        return Vec::new();
    };

    if xg.iter().any(|v| !v.is_finite()) || yg.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let x_asc = xg.windows(2).all(|w| w[1] > w[0]);
    let x_desc = xg.windows(2).all(|w| w[1] < w[0]);
    let y_asc = yg.windows(2).all(|w| w[1] > w[0]);
    let y_desc = yg.windows(2).all(|w| w[1] < w[0]);
    if (!x_asc && !x_desc) || (!y_asc && !y_desc) {
        return Vec::new();
    }

    let xmin = xg[0].min(xg[ncols - 1]);
    let xmax = xg[0].max(xg[ncols - 1]);
    let ymin = yg[0].min(yg[nrows - 1]);
    let ymax = yg[0].max(yg[nrows - 1]);
    let dx = xmax - xmin;
    let dy = ymax - ymin;
    if dx <= 0.0 || dy <= 0.0 {
        return Vec::new();
    }

    let mut max_speed = 0.0_f64;
    for (&ui, &vi) in u.iter().zip(v.iter()) {
        if ui.is_finite() && vi.is_finite() {
            max_speed = max_speed.max(ui.hypot(vi));
        }
    }
    if max_speed <= 0.0 || !max_speed.is_finite() {
        return Vec::new();
    }
    let stagnation = max_speed * 1e-6;

    let find_cell = |coords: &[f64], asc: bool, val: f64| -> (usize, f64) {
        let len = coords.len();
        if asc {
            if val <= coords[0] {
                return (0, 0.0);
            }
            if val >= coords[len - 1] {
                return (len - 2, 1.0);
            }
            let idx = coords
                .partition_point(|&c| c <= val)
                .saturating_sub(1)
                .min(len - 2);
            let t = ((val - coords[idx]) / (coords[idx + 1] - coords[idx])).clamp(0.0, 1.0);
            (idx, t)
        } else {
            if val >= coords[0] {
                return (0, 0.0);
            }
            if val <= coords[len - 1] {
                return (len - 2, 1.0);
            }
            let idx = coords
                .partition_point(|&c| c >= val)
                .saturating_sub(1)
                .min(len - 2);
            let t = ((val - coords[idx]) / (coords[idx + 1] - coords[idx])).clamp(0.0, 1.0);
            (idx, t)
        }
    };

    let sample_uv = |px: f64, py: f64| -> Option<(f64, f64)> {
        if !px.is_finite() || !py.is_finite() || px < xmin || px > xmax || py < ymin || py > ymax {
            return None;
        }
        let (c, tx) = find_cell(xg, x_asc, px);
        let (r, ty) = find_cell(yg, y_asc, py);
        let i00 = r * ncols + c;
        let i10 = r * ncols + c + 1;
        let i01 = (r + 1) * ncols + c;
        let i11 = (r + 1) * ncols + c + 1;

        let u00 = u[i00];
        let u10 = u[i10];
        let u01 = u[i01];
        let u11 = u[i11];
        let v00 = v[i00];
        let v10 = v[i10];
        let v01 = v[i01];
        let v11 = v[i11];
        if !u00.is_finite()
            || !u10.is_finite()
            || !u01.is_finite()
            || !u11.is_finite()
            || !v00.is_finite()
            || !v10.is_finite()
            || !v01.is_finite()
            || !v11.is_finite()
        {
            return None;
        }

        let wx0 = 1.0 - tx;
        let wy0 = 1.0 - ty;
        let uu = wy0 * (wx0 * u00 + tx * u10) + ty * (wx0 * u01 + tx * u11);
        let vv = wy0 * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
        Some((uu, vv))
    };

    let d = if density.is_finite() && density > 0.0 {
        density.clamp(0.1, 10.0)
    } else {
        1.0
    };
    let mask_n = ((30.0 * d).round() as usize).clamp(3, 300);
    let mut mask = vec![false; mask_n * mask_n];

    let to_mask_cell = |px: f64, py: f64| -> Option<(usize, usize)> {
        if px < xmin || px > xmax || py < ymin || py > ymax {
            return None;
        }
        let mx = (((px - xmin) / dx) * mask_n as f64)
            .floor()
            .clamp(0.0, (mask_n - 1) as f64) as usize;
        let my = (((py - ymin) / dy) * mask_n as f64)
            .floor()
            .clamp(0.0, (mask_n - 1) as f64) as usize;
        Some((mx, my))
    };

    let clip_to_domain = |x0: f64, y0: f64, x1: f64, y1: f64| -> [f64; 2] {
        let mut t = 1.0_f64;
        let sdx = x1 - x0;
        let sdy = y1 - y0;
        if x1 < xmin && sdx.abs() > 1e-30 {
            t = t.min((xmin - x0) / sdx);
        } else if x1 > xmax && sdx.abs() > 1e-30 {
            t = t.min((xmax - x0) / sdx);
        }
        if y1 < ymin && sdy.abs() > 1e-30 {
            t = t.min((ymin - y0) / sdy);
        } else if y1 > ymax && sdy.abs() > 1e-30 {
            t = t.min((ymax - y0) / sdy);
        }
        t = t.clamp(0.0, 1.0);
        [
            (x0 + t * sdx).clamp(xmin, xmax),
            (y0 + t * sdy).clamp(ymin, ymax),
        ]
    };

    let ds_n = 0.25 / mask_n as f64;
    let max_steps = (mask_n * 8).max(500);

    type TraceResult = (Vec<[f64; 2]>, Vec<f64>, Vec<(usize, usize)>);
    let trace_dir = |start_x: f64,
                     start_y: f64,
                     dir: f64,
                     mask: &[bool],
                     other_trail: &[(usize, usize)]|
     -> TraceResult {
        let mut pts = Vec::new();
        let mut spds = Vec::new();
        let Some(start_cell) = to_mask_cell(start_x, start_y) else {
            return (pts, spds, Vec::new());
        };
        let mut trail = vec![start_cell];
        let mut cur_x = start_x;
        let mut cur_y = start_y;
        let mut cur_cell = start_cell;

        for _ in 0..max_steps {
            let Some((u1, v1)) = sample_uv(cur_x, cur_y) else {
                break;
            };
            let sp1 = u1.hypot(v1);
            let spn1 = (u1 / dx).hypot(v1 / dy);
            if sp1 <= stagnation || spn1 <= 1e-30 {
                break;
            }
            let dt1 = dir * ds_n / spn1;
            let xm = cur_x + 0.5 * dt1 * u1;
            let ym = cur_y + 0.5 * dt1 * v1;
            let Some((u2, v2)) = sample_uv(xm, ym) else {
                // Midpoint crossed domain boundary: step to boundary along (u1, v1) and stop.
                let next_x = cur_x + dt1 * u1;
                let next_y = cur_y + dt1 * v1;
                let clipped = clip_to_domain(cur_x, cur_y, next_x, next_y);
                if (clipped[0] - cur_x).hypot(clipped[1] - cur_y) > 1e-15 {
                    let end_sp = sample_uv(clipped[0], clipped[1])
                        .map(|(uu, vv)| uu.hypot(vv))
                        .unwrap_or(sp1);
                    pts.push(clipped);
                    spds.push(end_sp);
                }
                break;
            };
            let sp2 = u2.hypot(v2);
            let spn2 = (u2 / dx).hypot(v2 / dy);
            if sp2 <= stagnation || spn2 <= 1e-30 {
                break;
            }
            let dt2 = dir * ds_n / spn2;
            let next_x = cur_x + dt2 * u2;
            let next_y = cur_y + dt2 * v2;

            if next_x < xmin || next_x > xmax || next_y < ymin || next_y > ymax {
                let clipped = clip_to_domain(cur_x, cur_y, next_x, next_y);
                if (clipped[0] - cur_x).hypot(clipped[1] - cur_y) > 1e-15 {
                    let end_sp = sample_uv(clipped[0], clipped[1])
                        .map(|(uu, vv)| uu.hypot(vv))
                        .unwrap_or(sp2);
                    pts.push(clipped);
                    spds.push(end_sp);
                }
                break;
            }

            let Some(next_cell) = to_mask_cell(next_x, next_y) else {
                break;
            };

            if next_cell != cur_cell {
                if mask[next_cell.1 * mask_n + next_cell.0] {
                    break;
                }
                let self_prefix = trail.len().saturating_sub(3);
                if trail[..self_prefix].contains(&next_cell) {
                    break;
                }
                if other_trail.len() > 3 && other_trail[3..].contains(&next_cell) {
                    break;
                }
                trail.push(next_cell);
                cur_cell = next_cell;
            }

            let next_sp = sample_uv(next_x, next_y)
                .map(|(uu, vv)| uu.hypot(vv))
                .unwrap_or(sp2);
            pts.push([next_x, next_y]);
            spds.push(next_sp);
            cur_x = next_x;
            cur_y = next_y;
        }

        (pts, spds, trail)
    };

    // Spiral seed order from boundary inward so streamlines fill the domain evenly.
    let mut seeds = Vec::with_capacity(mask_n * mask_n);
    let mut top = 0usize;
    let mut bottom = mask_n;
    let mut left = 0usize;
    let mut right = mask_n;
    while left < right && top < bottom {
        for c in left..right {
            seeds.push((c, top));
        }
        top += 1;
        for r in top..bottom {
            seeds.push((right - 1, r));
        }
        right -= 1;
        if top < bottom {
            for c in (left..right).rev() {
                seeds.push((c, bottom - 1));
            }
            bottom -= 1;
        }
        if left < right {
            for r in (top..bottom).rev() {
                seeds.push((left, r));
            }
            left += 1;
        }
    }

    let mut out = Vec::new();
    for (mx, my) in seeds {
        if mask[my * mask_n + mx] {
            continue;
        }
        let seed_x = xmin + (mx as f64 + 0.5) * dx / mask_n as f64;
        let seed_y = ymin + (my as f64 + 0.5) * dy / mask_n as f64;
        let Some((su, sv)) = sample_uv(seed_x, seed_y) else {
            continue;
        };
        let seed_sp = su.hypot(sv);
        if seed_sp <= stagnation {
            continue;
        }

        let (fwd_pts, fwd_spds, fwd_trail) = trace_dir(seed_x, seed_y, 1.0, &mask, &[]);
        let (mut back_pts, mut back_spds, back_trail) =
            trace_dir(seed_x, seed_y, -1.0, &mask, &fwd_trail);

        back_pts.reverse();
        back_spds.reverse();
        back_pts.push([seed_x, seed_y]);
        back_spds.push(seed_sp);
        back_pts.extend(fwd_pts);
        back_spds.extend(fwd_spds);

        if back_pts.len() < 2 {
            continue;
        }
        // Skip very short stub streamlines (matching Matplotlib/UltraPlot `minlength` behavior)
        let norm_len: f64 = back_pts
            .windows(2)
            .map(|w| ((w[1][0] - w[0][0]) / dx).hypot((w[1][1] - w[0][1]) / dy))
            .sum();
        if norm_len < 0.08 {
            continue;
        }

        for &(cx, cy) in fwd_trail.iter().chain(back_trail.iter()) {
            mask[cy * mask_n + cx] = true;
        }

        out.push(Streamline {
            points: back_pts,
            speeds: back_spds,
        });
    }

    out
}

#[inline]
fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Positive iff `p` lies strictly inside the circumcircle of CCW triangle `(a, b, c)`.
#[inline]
fn incircle_ccw(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> f64 {
    let ax = a[0] - p[0];
    let ay = a[1] - p[1];
    let bx = b[0] - p[0];
    let by = b[1] - p[1];
    let cx = c[0] - p[0];
    let cy = c[1] - p[1];
    let ap = ax * ax + ay * ay;
    let bp = bx * bx + by * by;
    let cp = cx * cx + cy * cy;
    ax * (by * cp - bp * cy) - ay * (bx * cp - bp * cx) + ap * (bx * cy - by * cx)
}

#[derive(Clone, Copy)]
struct DelaunayTri {
    verts: [usize; 3],
    nbr: [usize; 3],
    alive: bool,
}

/// Numerically robust Bowyer–Watson Delaunay triangulation over finite `(x[i], y[i])` points.
///
/// Coordinates are uniformly normalized to `[-1, 1]` internally for floating-point stability,
/// duplicate and non-finite points are filtered gracefully, collinear or `< 3` point sets
/// return an empty vector, and every output triangle is oriented counter-clockwise (CCW).
pub fn delaunay_triangulate(x: &[f64], y: &[f64]) -> Vec<[u32; 3]> {
    let n = x.len().min(y.len());
    if n < 3 {
        return Vec::new();
    }

    let mut finite: Vec<(f64, f64, u32)> = Vec::with_capacity(n);
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if xi.is_finite() && yi.is_finite() {
            xmin = xmin.min(xi);
            xmax = xmax.max(xi);
            ymin = ymin.min(yi);
            ymax = ymax.max(yi);
            finite.push((xi, yi, i as u32));
        }
    }
    if finite.len() < 3 {
        return Vec::new();
    }

    // Uniform scaling preserves angles and circumcircles exactly.
    let span = (xmax - xmin).max(ymax - ymin);
    if !span.is_finite() || span <= 0.0 {
        return Vec::new();
    }
    let cx = 0.5 * (xmin + xmax);
    let cy = 0.5 * (ymin + ymax);
    let half = 0.5 * span;

    let mut norm_pts: Vec<([f64; 2], u32)> = finite
        .iter()
        .map(|&(xi, yi, idx)| ([(xi - cx) / half, (yi - cy) / half], idx))
        .collect();

    norm_pts.sort_by(|a, b| {
        a.0[0]
            .total_cmp(&b.0[0])
            .then_with(|| a.0[1].total_cmp(&b.0[1]))
            .then_with(|| a.1.cmp(&b.1))
    });

    // Deduplicate identical / near-coincident normalized points.
    let mut unique: Vec<([f64; 2], u32)> = Vec::with_capacity(norm_pts.len());
    let dup_tol_sq = 1e-22;
    for (pt, orig_idx) in norm_pts {
        let mut is_dup = false;
        for &(prev_pt, _) in unique.iter().rev() {
            if pt[0] - prev_pt[0] > 1e-11 {
                break;
            }
            let dx = pt[0] - prev_pt[0];
            let dy = pt[1] - prev_pt[1];
            if dx * dx + dy * dy <= dup_tol_sq {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            unique.push((pt, orig_idx));
        }
    }

    let m = unique.len();
    if m < 3 {
        return Vec::new();
    }

    // Check collinearity in normalized space.
    let p0 = unique[0].0;
    let mut p1 = unique[1].0;
    let mut max_d2 = 0.0_f64;
    for &(pt, _) in &unique[1..] {
        let d2 = (pt[0] - p0[0]).powi(2) + (pt[1] - p0[1]).powi(2);
        if d2 > max_d2 {
            max_d2 = d2;
            p1 = pt;
        }
    }
    let dist01 = max_d2.sqrt();
    let max_cross = unique
        .iter()
        .map(|&(pt, _)| orient2d(p0, p1, pt).abs())
        .fold(0.0_f64, f64::max);
    if max_cross <= 1e-12 * dist01 {
        return Vec::new();
    }

    // Serpentine strip ordering keeps consecutive points spatially close for O(1) walking.
    let strip_count = ((m as f64).sqrt().ceil() as usize).max(1);
    let chunk_size = m.div_ceil(strip_count);
    for (strip_idx, chunk) in unique.chunks_mut(chunk_size).enumerate() {
        if strip_idx % 2 == 0 {
            chunk.sort_by(|a, b| a.0[1].total_cmp(&b.0[1]));
        } else {
            chunk.sort_by(|a, b| b.0[1].total_cmp(&a.0[1]));
        }
    }

    const NONE: usize = usize::MAX;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(m + 3);
    pts.extend(unique.iter().map(|&(p, _)| p));
    pts.push([-1.0e4, -1.0e4]);
    pts.push([1.0e4, -1.0e4]);
    pts.push([0.0, 1.0e4]);

    let mut tris = Vec::with_capacity(2 * m + 4);
    tris.push(DelaunayTri {
        verts: [m, m + 1, m + 2],
        nbr: [NONE, NONE, NONE],
        alive: true,
    });

    let mut visited_stamp: Vec<u32> = vec![0];
    let mut bad_stamp: Vec<u32> = vec![0];
    let mut stamp: u32 = 0;
    let mut last_t: usize = 0;
    let mut queue: Vec<usize> = Vec::with_capacity(32);
    let mut bad_list: Vec<usize> = Vec::with_capacity(32);
    let mut boundary: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(32);

    for p_idx in 0..m {
        let p = pts[p_idx];

        // 1. Locate containing triangle via visibility walk.
        if !tris[last_t].alive {
            last_t = tris.iter().position(|t| t.alive).unwrap_or(0);
        }
        let mut cur = last_t;
        let max_walk = tris.len() + 4;
        let mut found = false;
        for _ in 0..max_walk {
            let v = tris[cur].verts;
            let mut worst_k = None;
            let mut worst_val = 0.0_f64;
            for k in 0..3 {
                let o = orient2d(pts[v[k]], pts[v[(k + 1) % 3]], p);
                if o < worst_val {
                    worst_val = o;
                    worst_k = Some(k);
                }
            }
            match worst_k {
                None => {
                    found = true;
                    break;
                }
                Some(k) => {
                    let next = tris[cur].nbr[k];
                    if next == NONE {
                        break;
                    }
                    cur = next;
                }
            }
        }
        if !found {
            // Fallback linear search among alive triangles.
            let mut best_t = None;
            let mut best_min_o = f64::NEG_INFINITY;
            for (ti, tri) in tris.iter().enumerate() {
                if !tri.alive {
                    continue;
                }
                let v = tri.verts;
                let o0 = orient2d(pts[v[0]], pts[v[1]], p);
                let o1 = orient2d(pts[v[1]], pts[v[2]], p);
                let o2 = orient2d(pts[v[2]], pts[v[0]], p);
                let min_o = o0.min(o1).min(o2);
                if min_o >= 0.0 {
                    best_t = Some(ti);
                    break;
                }
                if min_o > best_min_o {
                    best_min_o = min_o;
                    best_t = Some(ti);
                }
            }
            cur = best_t.unwrap_or(cur);
        }

        // 2. BFS cavity expansion over Delaunay-violating neighbors.
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            visited_stamp.fill(0);
            bad_stamp.fill(0);
            stamp = 1;
        }
        queue.clear();
        bad_list.clear();

        visited_stamp[cur] = stamp;
        bad_stamp[cur] = stamp;
        queue.push(cur);
        bad_list.push(cur);

        let mut q_head = 0;
        while q_head < queue.len() {
            let t = queue[q_head];
            q_head += 1;
            let tv = tris[t].verts;
            for k in 0..3 {
                let nb = tris[t].nbr[k];
                if nb == NONE || !tris[nb].alive || visited_stamp[nb] == stamp {
                    continue;
                }
                visited_stamp[nb] = stamp;
                let nv = tris[nb].verts;
                let a = pts[tv[k]];
                let b = pts[tv[(k + 1) % 3]];
                let edge_len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
                let on_edge = orient2d(a, b, p).abs() <= 1e-12 * edge_len;
                let in_circ = incircle_ccw(pts[nv[0]], pts[nv[1]], pts[nv[2]], p) > 0.0;
                if on_edge || in_circ {
                    bad_stamp[nb] = stamp;
                    bad_list.push(nb);
                    queue.push(nb);
                }
            }
        }

        // 3. Ensure cavity is strictly star-shaped from `p` (absorbs any roundoff holes/edges).
        loop {
            let mut added = false;
            let len_now = bad_list.len();
            for idx in 0..len_now {
                let t = bad_list[idx];
                for k in 0..3 {
                    let nb = tris[t].nbr[k];
                    if nb == NONE || bad_stamp[nb] == stamp {
                        continue;
                    }
                    let u = tris[t].verts[k];
                    let w = tris[t].verts[(k + 1) % 3];
                    if orient2d(pts[u], pts[w], p) <= 0.0 {
                        bad_stamp[nb] = stamp;
                        visited_stamp[nb] = stamp;
                        bad_list.push(nb);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }

        // 4. Collect boundary edges of the cavity.
        boundary.clear();
        for &t in &bad_list {
            for k in 0..3 {
                let nb = tris[t].nbr[k];
                if nb == NONE || bad_stamp[nb] != stamp {
                    let u = tris[t].verts[k];
                    let w = tris[t].verts[(k + 1) % 3];
                    boundary.push((u, w, nb, t));
                }
            }
            tris[t].alive = false;
        }

        let k_edges = boundary.len();
        if k_edges < 3 {
            continue;
        }

        // Order boundary edges into a single CCW cycle around `p`.
        let mut chained = true;
        for i in 0..k_edges.saturating_sub(1) {
            let target = boundary[i].1;
            let mut found_next = false;
            for j in (i + 1)..k_edges {
                if boundary[j].0 == target {
                    boundary.swap(i + 1, j);
                    found_next = true;
                    break;
                }
            }
            if !found_next {
                chained = false;
                break;
            }
        }
        if !chained {
            boundary.sort_by(|ea, eb| {
                let ma = [
                    0.5 * (pts[ea.0][0] + pts[ea.1][0]) - p[0],
                    0.5 * (pts[ea.0][1] + pts[ea.1][1]) - p[1],
                ];
                let mb = [
                    0.5 * (pts[eb.0][0] + pts[eb.1][0]) - p[0],
                    0.5 * (pts[eb.0][1] + pts[eb.1][1]) - p[1],
                ];
                ma[1].atan2(ma[0]).total_cmp(&mb[1].atan2(mb[0]))
            });
        }

        // 5. Allocate new triangle slots (reusing `bad_list` slots first) and wire neighbors.
        let mut new_indices: Vec<usize> = Vec::with_capacity(k_edges);
        for i in 0..k_edges {
            if i < bad_list.len() {
                new_indices.push(bad_list[i]);
            } else {
                let idx = tris.len();
                tris.push(DelaunayTri {
                    verts: [0, 0, 0],
                    nbr: [NONE, NONE, NONE],
                    alive: true,
                });
                visited_stamp.push(0);
                bad_stamp.push(0);
                new_indices.push(idx);
            }
        }

        for i in 0..k_edges {
            let (u, w, outside_nb, old_bad_t) = boundary[i];
            let new_t = new_indices[i];
            let next_t = new_indices[(i + 1) % k_edges];
            let prev_t = new_indices[(i + k_edges - 1) % k_edges];
            tris[new_t] = DelaunayTri {
                verts: [u, w, p_idx],
                nbr: [outside_nb, next_t, prev_t],
                alive: true,
            };
            if outside_nb != NONE {
                for slot in &mut tris[outside_nb].nbr {
                    if *slot == old_bad_t {
                        *slot = new_t;
                        break;
                    }
                }
            }
        }
        last_t = new_indices[0];
    }

    let mut out = Vec::with_capacity(tris.len());
    for tri in &tris {
        if !tri.alive {
            continue;
        }
        let [a, b, c] = tri.verts;
        if a >= m || b >= m || c >= m {
            continue;
        }
        let ia = unique[a].1;
        let ib = unique[b].1;
        let ic = unique[c].1;
        let pa = [x[ia as usize], y[ia as usize]];
        let pb = [x[ib as usize], y[ib as usize]];
        let pc = [x[ic as usize], y[ic as usize]];
        let o = orient2d(pa, pb, pc);
        if o > 0.0 {
            out.push([ia, ib, ic]);
        } else if o < 0.0 {
            out.push([ia, ic, ib]);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TriEdgeKey(u32, u32);

impl TriEdgeKey {
    #[inline]
    fn new(a: u32, b: u32) -> Self {
        if a <= b { Self(a, b) } else { Self(b, a) }
    }
}

/// Extract contour polylines on an unstructured triangle mesh for each scalar level.
pub fn compute_tricontours(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: &[[u32; 3]],
    levels: &[f64],
) -> Vec<ContourLevel> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 || triangles.is_empty() || levels.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(levels.len());
    for &level in levels {
        if !level.is_finite() {
            continue;
        }
        let mut segments: Vec<(TriEdgeKey, TriEdgeKey, [f64; 2], [f64; 2])> = Vec::new();

        for &[i0, i1, i2] in triangles {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let p0 = [x[u0], y[u0]];
            let p1 = [x[u1], y[u1]];
            let p2 = [x[u2], y[u2]];
            let v0 = z[u0];
            let v1 = z[u1];
            let v2 = z[u2];
            if !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
                || !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
            {
                continue;
            }

            let mask =
                ((v0 >= level) as u8) | (((v1 >= level) as u8) << 1) | (((v2 >= level) as u8) << 2);
            if mask == 0 || mask == 7 {
                continue;
            }

            let edge_info = |edge_id: u8| -> (TriEdgeKey, [f64; 2]) {
                let (ia, ib, pa, pb, va, vb) = match edge_id {
                    0 => (i0, i1, p0, p1, v0, v1),
                    1 => (i1, i2, p1, p2, v1, v2),
                    _ => (i2, i0, p2, p0, v2, v0),
                };
                // Interpolate in canonical vertex-index order so adjacent triangles match bitwise.
                let (qa, qb, va_c, vb_c) = if ia <= ib {
                    (pa, pb, va, vb)
                } else {
                    (pb, pa, vb, va)
                };
                let denom = vb_c - va_c;
                let t = if denom.abs() < 1e-15 {
                    0.5
                } else {
                    ((level - va_c) / denom).clamp(0.0, 1.0)
                };
                (
                    TriEdgeKey::new(ia, ib),
                    [qa[0] + t * (qb[0] - qa[0]), qa[1] + t * (qb[1] - qa[1])],
                )
            };

            let (ea, eb) = match mask {
                1 | 6 => (2, 0),
                2 | 5 => (0, 1),
                3 | 4 => (1, 2),
                _ => continue,
            };
            let (ka, pa) = edge_info(ea);
            let (kb, pb) = edge_info(eb);
            if !pts_close(pa, pb, 1e-24) {
                segments.push((ka, kb, pa, pb));
            }
        }

        let polylines = stitch_segments(&segments);
        out.push(ContourLevel { level, polylines });
    }

    out
}

/// Clip a convex scalar polygon `poly` against half-space `z >= iso` (when `keep_above` is true)
/// or `z <= iso` (when `keep_above` is false) using Sutherland–Hodgman clipping.
fn clip_scalar_poly(poly: &[([f64; 2], f64)], iso: f64, keep_above: bool) -> Vec<([f64; 2], f64)> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let inside = |v: f64| if keep_above { v >= iso } else { v <= iso };
    let interp = |a: [f64; 2], za: f64, b: [f64; 2], zb: f64| -> ([f64; 2], f64) {
        let denom = zb - za;
        let t = if denom.abs() < 1e-15 {
            0.5
        } else {
            ((iso - za) / denom).clamp(0.0, 1.0)
        };
        ([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], iso)
    };

    let mut out: Vec<([f64; 2], f64)> = Vec::with_capacity(poly.len() + 2);
    let mut prev = *poly.last().unwrap();
    let mut prev_in = inside(prev.1);

    for &curr in poly {
        let curr_in = inside(curr.1);
        match (prev_in, curr_in) {
            (true, true) => {
                out.push(curr);
            }
            (true, false) => {
                out.push(interp(prev.0, prev.1, curr.0, curr.1));
            }
            (false, true) => {
                out.push(interp(prev.0, prev.1, curr.0, curr.1));
                out.push(curr);
            }
            (false, false) => {}
        }
        prev = curr;
        prev_in = curr_in;
    }

    out.dedup_by(|a, b| pts_close(a.0, b.0, 1e-24));
    if out.len() >= 2 && pts_close(out[0].0, out.last().unwrap().0, 1e-24) {
        out.pop();
    }
    out
}

/// Compute filled contour bands on an unstructured triangle mesh using exact Sutherland–Hodgman
/// scalar clipping against `[levels[k], levels[k + 1]]`, returning `(band_index, triangles)`.
pub fn compute_tricontour_filled_bands(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: &[[u32; 3]],
    levels: &[f64],
) -> Vec<(usize, Vec<[[f64; 2]; 3]>)> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 || triangles.is_empty() || levels.len() < 2 {
        return Vec::new();
    }

    let n_bands = levels.len() - 1;
    let mut result = Vec::new();

    for k in 0..n_bands {
        let l0 = levels[k];
        let l1 = levels[k + 1];
        if !l0.is_finite() || !l1.is_finite() {
            continue;
        }
        let (lo, hi) = if l0 <= l1 { (l0, l1) } else { (l1, l0) };
        if (hi - lo).abs() < 1e-15 {
            continue;
        }

        let mut band_tris: Vec<[[f64; 2]; 3]> = Vec::new();
        for &[i0, i1, i2] in triangles {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let p0 = [x[u0], y[u0]];
            let p1 = [x[u1], y[u1]];
            let p2 = [x[u2], y[u2]];
            let v0 = z[u0];
            let v1 = z[u1];
            let v2 = z[u2];
            if !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
                || !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
            {
                continue;
            }

            let zmin = v0.min(v1).min(v2);
            let zmax = v0.max(v1).max(v2);
            let include_flat_hi = (k + 1 == n_bands && l0 <= l1) || (k == 0 && l0 > l1);
            if zmax < lo
                || (zmax == lo && zmin < lo)
                || zmin > hi
                || (zmin == hi && !(include_flat_hi && zmax == hi))
            {
                continue;
            }

            let tri_poly = [(p0, v0), (p1, v1), (p2, v2)];
            let clipped_lo = if zmin >= lo {
                tri_poly.to_vec()
            } else {
                clip_scalar_poly(&tri_poly, lo, true)
            };
            if clipped_lo.len() < 3 {
                continue;
            }

            let clipped = if zmax <= hi {
                clipped_lo
            } else {
                clip_scalar_poly(&clipped_lo, hi, false)
            };
            if clipped.len() < 3 {
                continue;
            }

            let anchor = clipped[0].0;
            for i in 1..(clipped.len() - 1) {
                let a = anchor;
                let b = clipped[i].0;
                let c = clipped[i + 1].0;
                if orient2d(a, b, c).abs() > 1e-24 {
                    band_tris.push([a, b, c]);
                }
            }
        }

        if !band_tris.is_empty() {
            result.push((k, band_tris));
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_counts_density_cumulative_and_edge_cases() {
        let vals = [0.1, 0.4, 0.6, 0.9, f64::NAN, f64::INFINITY];
        let h = compute_histogram(&vals, 2, Some((0.0, 1.0)), false, false);
        assert_eq!(h.edges, vec![0.0, 0.5, 1.0]);
        assert_eq!(h.counts, vec![2.0, 2.0]);

        // Density sums (count * width) to 1.0
        let hd = compute_histogram(&vals, 2, Some((0.0, 1.0)), true, false);
        let area: f64 = hd
            .counts
            .iter()
            .zip(hd.edges.windows(2))
            .map(|(&c, w)| c * (w[1] - w[0]))
            .sum();
        assert!((area - 1.0).abs() < 1e-12);

        // Cumulative counts
        let hc = compute_histogram(&vals, 2, Some((0.0, 1.0)), false, true);
        assert_eq!(hc.counts, vec![2.0, 4.0]);

        // Density + cumulative reaches 1.0
        let hdc = compute_histogram(&vals, 2, Some((0.0, 1.0)), true, true);
        assert!((hdc.counts.last().unwrap() - 1.0).abs() < 1e-12);

        // Auto bins (bins == 0)
        let data: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        let ha = compute_histogram(&data, 0, None, false, false);
        assert!(ha.counts.len() >= 5);
        assert_eq!(ha.edges.len(), ha.counts.len() + 1);
        assert!((ha.counts.iter().sum::<f64>() - 100.0).abs() < 1e-12);

        // Empty and constant
        let he = compute_histogram(&[f64::NAN], 0, None, false, false);
        assert!(he.edges.is_empty());

        let hconst = compute_histogram(&[5.0, 5.0, 5.0], 4, None, false, false);
        assert_eq!(hconst.counts.iter().sum::<f64>(), 3.0);
        assert_eq!(hconst.edges[0], 4.5);
        assert_eq!(hconst.edges[4], 5.5);
    }

    #[test]
    fn box_stats_quartiles_whiskers_and_fliers() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0, f64::NAN];
        let b = compute_box_stats(&vals);
        assert!((b.q1 - 2.75).abs() < 1e-12);
        assert!((b.median - 4.5).abs() < 1e-12);
        assert!((b.q3 - 6.25).abs() < 1e-12);
        assert!((b.min_whisker - 1.0).abs() < 1e-12);
        assert!((b.max_whisker - 7.0).abs() < 1e-12);
        assert_eq!(b.fliers, vec![20.0]);
        assert!((b.mean - 6.0).abs() < 1e-12);

        let empty = compute_box_stats(&[]);
        assert_eq!(empty.median, 0.0);
        assert!(empty.fliers.is_empty());
    }

    #[test]
    fn kde_and_violin_stats_smooth_and_normalized() {
        let vals = [0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, f64::INFINITY];
        let v = compute_violin_stats(&vals, 64);
        assert_eq!(v.grid.len(), 64);
        assert_eq!(v.density.len(), 64);
        assert!(v.density.iter().all(|&d| d >= 0.0 && d.is_finite()));
        // Trapezoidal integral should be close to 1.0
        let integral: f64 = v
            .grid
            .windows(2)
            .zip(v.density.windows(2))
            .map(|(x, y)| 0.5 * (y[0] + y[1]) * (x[1] - x[0]))
            .sum();
        assert!(integral > 0.95 && integral <= 1.01, "integral={integral}");

        // Constant array fallback
        let (cg, cd) = compute_kde(&[3.0, 3.0, 3.0], 32);
        assert_eq!(cg.len(), 32);
        assert!(cd.iter().all(|&d| d >= 0.0 && d.is_finite()));
        let mid = cd[16];
        assert!(mid > cd[0]);
    }

    #[test]
    fn contours_marching_squares_1d_and_2d_closed_loop() {
        // f(x, y) = x^2 + y^2 on [-2, 2]^2; level 1.0 should form a closed circle of radius 1!
        let n = 21;
        let coords: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * i as f64 / (n - 1) as f64)
            .collect();
        let mut z = Vec::with_capacity(n * n);
        let mut x2d = Vec::with_capacity(n * n);
        let mut y2d = Vec::with_capacity(n * n);
        for &yv in &coords {
            for &xv in &coords {
                x2d.push(xv);
                y2d.push(yv);
                z.push(xv * xv + yv * yv);
            }
        }

        let res_1d = compute_contours(&coords, &coords, &z, n, n, &[1.0]);
        assert_eq!(res_1d.len(), 1);
        assert_eq!(res_1d[0].polylines.len(), 1);
        let loop_poly = &res_1d[0].polylines[0];
        assert!(loop_poly.len() > 16);
        assert!(pts_close(loop_poly[0], *loop_poly.last().unwrap(), 1e-18));
        for &[px, py] in loop_poly {
            let r = (px * px + py * py).sqrt();
            assert!((r - 1.0).abs() < 0.06, "radius={r}");
        }

        let res_2d = compute_contours(&x2d, &y2d, &z, n, n, &[1.0]);
        assert_eq!(res_1d, res_2d);
    }

    #[test]
    fn contours_open_line_and_dodged_offsets() {
        // Linear ramp z = x + y: level 1.0 on [0, 2]^2 should be a single open diagonal polyline
        let x = [0.0, 1.0, 2.0];
        let y = [0.0, 1.0, 2.0];
        let z = [
            0.0, 1.0, 2.0, // y=0
            1.0, 2.0, 3.0, // y=1
            2.0, 3.0, 4.0, // y=2
        ];
        let c = compute_contours(&x, &y, &z, 3, 3, &[1.5]);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].polylines.len(), 1);
        for &[px, py] in &c[0].polylines[0] {
            assert!((px + py - 1.5).abs() < 1e-12);
        }

        let (offs, w) = compute_dodged_offsets(2, 0.8);
        assert_eq!(offs.len(), 2);
        assert!((offs[0] + 0.2).abs() < 1e-12);
        assert!((offs[1] - 0.2).abs() < 1e-12);
        assert!((w - 0.36).abs() < 1e-12);
    }

    #[test]
    fn hexbin_conserves_count_and_produces_regular_pointy_top_hexes() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..50 {
            for j in 0..50 {
                x.push(i as f64 / 49.0 * 10.0);
                y.push(j as f64 / 49.0 * 5.0);
            }
        }
        // Include non-finite values that must be ignored.
        x.push(f64::NAN);
        y.push(1.0);
        x.push(2.0);
        y.push(f64::INFINITY);

        let cells = compute_hexbin(&x, &y, 10);
        assert!(!cells.is_empty());
        assert!(cells.iter().all(|c| c.count > 0));
        let total: usize = cells.iter().map(|c| c.count).sum();
        assert_eq!(total, 2500);

        for cell in &cells {
            assert!(cell.cx.is_finite() && cell.cy.is_finite());
            // Pointy-top symmetry around (cx, cy): vertices 1 and 4 are top/bottom peaks.
            assert!((cell.vertices[1][0] - cell.cx).abs() < 1e-12);
            assert!((cell.vertices[4][0] - cell.cx).abs() < 1e-12);
            assert!(
                (cell.vertices[1][1] - cell.cy - (cell.cy - cell.vertices[4][1])).abs() < 1e-12
            );
            // Opposite pairs sum to 2 * center.
            for k in 0..3 {
                assert!(
                    (cell.vertices[k][0] + cell.vertices[k + 3][0] - 2.0 * cell.cx).abs() < 1e-11
                );
                assert!(
                    (cell.vertices[k][1] + cell.vertices[k + 3][1] - 2.0 * cell.cy).abs() < 1e-11
                );
            }
        }

        // Empty / all-NaN / single-point edge cases
        assert!(compute_hexbin(&[], &[], 10).is_empty());
        assert!(compute_hexbin(&[f64::NAN], &[1.0], 10).is_empty());
        let single = compute_hexbin(&[3.0], &[4.0], 5);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].count, 1);
    }

    #[test]
    fn streamlines_uniform_and_vortex_fields() {
        // 1. Uniform horizontal flow u = 2, v = 0 on [0, 10] x [0, 5]
        let nx = 11;
        let ny = 11;
        let x: Vec<f64> = (0..nx).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..ny).map(|j| j as f64 * 0.5).collect();
        let u = vec![2.0; nx * ny];
        let v = vec![0.0; nx * ny];

        let lines = compute_streamlines(&x, &y, &u, &v, ny, nx, 0.5);
        assert!(!lines.is_empty());
        for sl in &lines {
            assert_eq!(sl.points.len(), sl.speeds.len());
            assert!(sl.points.len() >= 2);
            let y0 = sl.points[0][1];
            for (pt, &spd) in sl.points.iter().zip(sl.speeds.iter()) {
                assert!(
                    (pt[1] - y0).abs() < 1e-10,
                    "y drifted from {y0} to {}",
                    pt[1]
                );
                assert!((spd - 2.0).abs() < 1e-10);
                assert!(pt[0] >= 0.0 && pt[0] <= 10.0);
            }
            // Should span from left boundary to right boundary
            assert!((sl.points[0][0] - 0.0).abs() < 1e-9);
            assert!((sl.points.last().unwrap()[0] - 10.0).abs() < 1e-9);
        }

        // 2. Circular vortex u = -y, v = x on [-2, 2]^2 (using 2D meshgrid coords)
        let n = 21;
        let coords: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * i as f64 / (n - 1) as f64)
            .collect();
        let mut x2 = Vec::with_capacity(n * n);
        let mut y2 = Vec::with_capacity(n * n);
        let mut u2 = Vec::with_capacity(n * n);
        let mut v2 = Vec::with_capacity(n * n);
        for &yv in &coords {
            for &xv in &coords {
                x2.push(xv);
                y2.push(yv);
                u2.push(-yv);
                v2.push(xv);
            }
        }
        let vortex = compute_streamlines(&x2, &y2, &u2, &v2, n, n, 0.8);
        assert!(!vortex.is_empty());
        for sl in &vortex {
            assert_eq!(sl.points.len(), sl.speeds.len());
            assert!(sl.points.len() >= 2);
            for &[px, py] in &sl.points {
                assert!((-2.0..=2.0).contains(&px) && (-2.0..=2.0).contains(&py));
            }
        }

        // 3. Zero field returns empty
        let zero = vec![0.0; nx * ny];
        assert!(compute_streamlines(&x, &y, &zero, &zero, ny, nx, 1.0).is_empty());
    }

    #[test]
    fn delaunay_triangulation_scattered_grid_and_degeneracies() {
        // 1. Degenerate / <3 / collinear / NaN cases
        assert!(delaunay_triangulate(&[], &[]).is_empty());
        assert!(delaunay_triangulate(&[0.0, 1.0], &[0.0, 1.0]).is_empty());
        assert!(delaunay_triangulate(&[0.0, 1.0, 2.0, 3.0], &[0.0, 2.0, 4.0, 6.0]).is_empty());
        assert!(delaunay_triangulate(&[1.0, 1.0, 1.0], &[0.0, 1.0, 2.0]).is_empty());
        assert!(delaunay_triangulate(&[0.0, 1.0, f64::NAN], &[0.0, 1.0, 2.0]).is_empty());

        // 2. Duplicate points handled gracefully
        let xd = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let yd = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let td = delaunay_triangulate(&xd, &yd);
        assert_eq!(td.len(), 2);
        for &[a, b, c] in &td {
            assert!(
                orient2d(
                    [xd[a as usize], yd[a as usize]],
                    [xd[b as usize], yd[b as usize]],
                    [xd[c as usize], yd[c as usize]]
                ) > 0.0
            );
        }

        // 3. Regular 5x5 grid: 32 triangles, total area = 16.0, empty circumcircles
        let mut xg = Vec::new();
        let mut yg = Vec::new();
        for iy in 0..5 {
            for ix in 0..5 {
                xg.push(ix as f64);
                yg.push(iy as f64);
            }
        }
        let tg = delaunay_triangulate(&xg, &yg);
        assert_eq!(tg.len(), 32);
        let grid_area: f64 = tg
            .iter()
            .map(|&[a, b, c]| {
                0.5 * orient2d(
                    [xg[a as usize], yg[a as usize]],
                    [xg[b as usize], yg[b as usize]],
                    [xg[c as usize], yg[c as usize]],
                )
            })
            .sum();
        assert!((grid_area - 16.0).abs() < 1e-10, "grid_area={grid_area}");

        // 4. Deterministic pseudo-random point cloud (60 points) verifying empty circumcircle property
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_f64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut xr = Vec::with_capacity(60);
        let mut yr = Vec::with_capacity(60);
        for _ in 0..60 {
            xr.push(next_f64() * 100.0 - 50.0);
            yr.push(next_f64() * 20.0 + 1000.0);
        }
        let tr = delaunay_triangulate(&xr, &yr);
        assert!(tr.len() >= 60);
        for &[ia, ib, ic] in &tr {
            let pa = [xr[ia as usize], yr[ia as usize]];
            let pb = [xr[ib as usize], yr[ib as usize]];
            let pc = [xr[ic as usize], yr[ic as usize]];
            assert!(orient2d(pa, pb, pc) > 0.0, "triangle not CCW");
            for i in 0..xr.len() {
                if i == ia as usize || i == ib as usize || i == ic as usize {
                    continue;
                }
                let p = [xr[i], yr[i]];
                assert!(
                    incircle_ccw(pa, pb, pc, p) <= 1e-8,
                    "Delaunay empty-circumcircle violated for point {i}"
                );
            }
        }
    }

    #[test]
    fn tricontours_and_filled_bands_exact_geometry() {
        // Unit square [0, 1]^2 with center vertex: z = x + y
        let x = [0.0, 1.0, 1.0, 0.0, 0.5];
        let y = [0.0, 0.0, 1.0, 1.0, 0.5];
        let z: Vec<f64> = x.iter().zip(y.iter()).map(|(&xi, &yi)| xi + yi).collect();
        let tris = delaunay_triangulate(&x, &y);
        assert_eq!(tris.len(), 4);

        // Line contours at levels [0.5, 1.0, 1.5]
        let lines = compute_tricontours(&x, &y, &z, &tris, &[0.5, 1.0, 1.5]);
        assert_eq!(lines.len(), 3);
        for cl in &lines {
            assert_eq!(
                cl.polylines.len(),
                1,
                "level {} should stitch into 1 polyline",
                cl.level
            );
            for &[px, py] in &cl.polylines[0] {
                assert!((px + py - cl.level).abs() < 1e-12);
            }
        }

        // Filled bands for z = x + y on [0, 1]^2 with levels [0.0, 0.5, 1.5, 2.0]:
        // Band 0 (0..0.5): triangle area = 0.5 * 0.5 * 0.5 = 0.125
        // Band 1 (0.5..1.5): hexagon area = 1.0 - 0.125 - 0.125 = 0.75
        // Band 2 (1.5..2.0): triangle area = 0.125
        let bands = compute_tricontour_filled_bands(&x, &y, &z, &tris, &[0.0, 0.5, 1.5, 2.0]);
        assert_eq!(bands.len(), 3);
        let tri_area = |t: [[f64; 2]; 3]| 0.5 * orient2d(t[0], t[1], t[2]).abs();
        let a0: f64 = bands[0].1.iter().copied().map(tri_area).sum();
        let a1: f64 = bands[1].1.iter().copied().map(tri_area).sum();
        let a2: f64 = bands[2].1.iter().copied().map(tri_area).sum();
        assert_eq!(bands[0].0, 0);
        assert_eq!(bands[1].0, 1);
        assert_eq!(bands[2].0, 2);
        assert!((a0 - 0.125).abs() < 1e-12, "a0={a0}");
        assert!((a1 - 0.75).abs() < 1e-12, "a1={a1}");
        assert!((a2 - 0.125).abs() < 1e-12, "a2={a2}");

        // Closed tricontour loop on z = x^2 + y^2 over [-2, 2]^2
        let m = 17;
        let mut xq = Vec::with_capacity(m * m);
        let mut yq = Vec::with_capacity(m * m);
        let mut zq = Vec::with_capacity(m * m);
        for j in 0..m {
            for i in 0..m {
                let xv = -2.0 + 4.0 * i as f64 / (m - 1) as f64;
                let yv = -2.0 + 4.0 * j as f64 / (m - 1) as f64;
                xq.push(xv);
                yq.push(yv);
                zq.push(xv * xv + yv * yv);
            }
        }
        let tq = delaunay_triangulate(&xq, &yq);
        let cl_circle = compute_tricontours(&xq, &yq, &zq, &tq, &[1.0]);
        assert_eq!(cl_circle.len(), 1);
        assert_eq!(cl_circle[0].polylines.len(), 1);
        let poly = &cl_circle[0].polylines[0];
        assert!(pts_close(poly[0], *poly.last().unwrap(), 1e-18));
        for &[px, py] in poly {
            let r = (px * px + py * py).sqrt();
            assert!((r - 1.0).abs() < 0.08, "r={r}");
        }
    }

    #[test]
    fn tricontour_filled_bands_preserve_exact_lo_flat_plateaus() {
        // Three disjoint unit-area right triangles with constant z = 0.0, 0.5, 1.0
        let x = [0.0, 1.0, 0.0, 2.0, 3.0, 2.0, 4.0, 5.0, 4.0];
        let y = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let z = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0];
        let tris = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
        let bands = compute_tricontour_filled_bands(&x, &y, &z, &tris, &[0.0, 0.5, 1.0]);

        let tri_area = |t: [[f64; 2]; 3]| 0.5 * orient2d(t[0], t[1], t[2]).abs();
        let band_area = |idx: usize| -> f64 {
            bands
                .iter()
                .find(|(b, _)| *b == idx)
                .map(|(_, ts)| ts.iter().copied().map(tri_area).sum())
                .unwrap_or(0.0)
        };
        // Band 0 ([0.0, 0.5)) gets only the z == 0.0 plateau (area 0.5)
        assert!((band_area(0) - 0.5).abs() < 1e-12);
        // Band 1 ([0.5, 1.0]) gets both the z == 0.5 plateau and top z == 1.0 plateau (area 1.0)
        assert!((band_area(1) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn contours_deterministic_across_repeated_runs() {
        let nx = 25;
        let ny = 21;
        let x: Vec<f64> = (0..nx)
            .map(|i| -3.0 + 6.0 * i as f64 / (nx - 1) as f64)
            .collect();
        let y: Vec<f64> = (0..ny)
            .map(|j| -2.5 + 5.0 * j as f64 / (ny - 1) as f64)
            .collect();
        let mut z = Vec::with_capacity(nx * ny);
        for &yv in &y {
            for &xv in &x {
                z.push((xv * 1.3).sin() * (yv * 1.1).cos() + 0.15 * (xv - yv));
            }
        }
        let levels = [-0.6, -0.2, 0.0, 0.25, 0.6];
        let baseline = compute_contours(&x, &y, &z, ny, nx, &levels);
        assert_eq!(baseline.len(), levels.len());
        assert!(baseline.iter().all(|cl| !cl.polylines.is_empty()));

        for _ in 0..8 {
            let run = compute_contours(&x, &y, &z, ny, nx, &levels);
            assert_eq!(run, baseline, "contour output must be 100% deterministic");
        }
    }

    #[test]
    fn contours_skip_zero_length_segments_on_exact_level_hits() {
        // Regular grid where contour levels hit grid vertices exactly: z = x + y.
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y = [0.0, 1.0, 2.0, 3.0, 4.0];
        let mut z = Vec::with_capacity(25);
        for &yv in &y {
            for &xv in &x {
                z.push(xv + yv);
            }
        }
        // Levels 1.0, 2.0, 3.0, 4.0 hit grid vertices on every diagonal cell.
        let res = compute_contours(&x, &y, &z, 5, 5, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(res.len(), 4);
        for cl in &res {
            assert_eq!(
                cl.polylines.len(),
                1,
                "level {} should stitch cleanly into 1 polyline",
                cl.level
            );
            let poly = &cl.polylines[0];
            assert!(poly.len() >= 2);
            for &[px, py] in poly {
                assert!((px + py - cl.level).abs() < 1e-12);
            }
            for seg in poly.windows(2) {
                let d2 = (seg[1][0] - seg[0][0]).powi(2) + (seg[1][1] - seg[0][1]).powi(2);
                assert!(
                    d2 > 1e-20,
                    "zero-length segment found at level {}",
                    cl.level
                );
            }
        }
    }

    #[test]
    fn merge_touching_open_polylines_multi_cell_and_scaled_grid() {
        // 1. Multi-piece chain with mixed orientations + closed loop from open pieces + disjoint line
        let mut polys = vec![
            vec![[2.0, 0.0], [3.0, 0.0]],                // middle forward
            vec![[1.0, 0.0], [0.0, 0.0]],                // head reversed
            vec![[4.0, 0.0], [3.0, 0.0]],                // tail reversed
            vec![[1.0, 0.0], [2.0, 0.0]],                // bridges head to middle
            vec![[10.0, 0.0], [11.0, 0.0], [11.0, 1.0]], // loop half A
            vec![[11.0, 1.0], [10.0, 1.0], [10.0, 0.0]], // loop half B
            vec![[20.0, 5.0], [21.0, 6.0]],              // isolated open polyline
        ];
        merge_touching_open_polylines(&mut polys);
        assert_eq!(polys.len(), 3);
        assert_eq!(
            polys[0],
            vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
        );
        assert!(pts_close(polys[1][0], *polys[1].last().unwrap(), 1e-20));
        assert_eq!(polys[1].len(), 5);
        assert_eq!(polys[2], vec![[20.0, 5.0], [21.0, 6.0]]);

        // 2. Large-coordinate (span ~ 1e6) multi-cell grid with span-relative tolerance merging
        let base = 1.0e6;
        let mut scaled = Vec::new();
        for k in 0..40 {
            let x0 = base + k as f64 * 2.5e4;
            let x1 = base + (k + 1) as f64 * 2.5e4;
            // Tiny float noise ~ 1e-6 (far below span * 1e-10 = 1e-4, above old fixed 1e-10)
            let jitter = if k % 2 == 0 { 1e-6 } else { -1e-6 };
            scaled.push(vec![[x0 + jitter, base], [x1, base]]);
        }
        merge_touching_open_polylines(&mut scaled);
        assert_eq!(scaled.len(), 1);
        assert_eq!(scaled[0].len(), 41);

        // 3. Multi-cell contour grid with exact interior level hits merges open fragments cleanly
        let n = 15;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * 1000.0).collect();
        let ys: Vec<f64> = (0..n).map(|j| j as f64 * 1000.0).collect();
        let mut zs = Vec::with_capacity(n * n);
        for &yv in &ys {
            for &xv in &xs {
                let dx = xv - 7000.0;
                let dy = yv - 7000.0;
                zs.push((dx * dx + dy * dy).sqrt());
            }
        }
        // Level 3000.0 hits exact grid points (4000,7000), (10000,7000), (7000,4000), (7000,10000)
        let res = compute_contours(&xs, &ys, &zs, n, n, &[3000.0]);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].polylines.len(), 1);
        let poly = &res[0].polylines[0];
        assert!(pts_close(poly[0], *poly.last().unwrap(), 1e-12));
    }

    #[test]
    fn contours_and_streamlines_reject_overflowing_and_mismatched_dimensions() {
        let half = 1usize << (usize::BITS / 2);
        // Product wraps to 0 in release mode if unchecked; must return empty cleanly without
        // allocating or indexing out of bounds.
        assert!(compute_contours(&[], &[], &[], half, half, &[0.5]).is_empty());
        assert!(compute_contours(&[0.0, 1.0], &[0.0, 1.0], &[], usize::MAX, 2, &[0.5]).is_empty());
        assert!(compute_streamlines(&[], &[], &[], &[], half, half, 1.0).is_empty());
        assert!(
            compute_streamlines(&[0.0, 1.0], &[0.0, 1.0], &[], &[], usize::MAX, 2, 1.0).is_empty()
        );

        // Mismatched lengths on small grids also return empty cleanly.
        let coords = [0.0, 1.0, 2.0];
        let short_grid = [0.0; 8];
        let full_grid = [1.0; 9];
        assert!(compute_contours(&coords, &coords, &short_grid, 3, 3, &[0.5]).is_empty());
        assert!(compute_contours(&[0.0, 1.0], &coords, &full_grid, 3, 3, &[0.5]).is_empty());
        assert!(
            compute_streamlines(&coords, &coords, &short_grid, &full_grid, 3, 3, 1.0).is_empty()
        );
        assert!(
            compute_streamlines(&coords, &coords, &full_grid, &short_grid, 3, 3, 1.0).is_empty()
        );
        assert!(
            compute_streamlines(&[0.0, 1.0], &coords, &full_grid, &full_grid, 3, 3, 1.0).is_empty()
        );
    }

    #[test]
    fn violin_stats_matches_separate_kde_and_box_stats_across_edge_cases() {
        let cases: &[(&[f64], usize)] = &[
            (&[], 64),
            (&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY], 32),
            (&[4.25, 4.25, 4.25, f64::NAN], 16),
            (&[7.0], 1),
            (&[20.0, 1.0, 5.0, 3.0, 7.0, 2.0, 6.0, 4.0, f64::NAN], 0),
            (&[20.0, 1.0, 5.0, 3.0, 7.0, 2.0, 6.0, 4.0, -15.0], 64),
        ];

        for &(vals, n_points) in cases {
            let v = compute_violin_stats(vals, n_points);
            let (grid, density) = compute_kde(vals, n_points);
            let box_stats = compute_box_stats(vals);
            assert_eq!(v.grid, grid);
            assert_eq!(v.density, density);
            assert_eq!(v.box_stats, box_stats);
        }

        // Verify zero sample count still computes full quartiles and fliers.
        let v0 = compute_violin_stats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0], 0);
        assert!(v0.grid.is_empty());
        assert!(v0.density.is_empty());
        assert_eq!(v0.box_stats.fliers, vec![20.0]);
        assert!((v0.box_stats.median - 4.5).abs() < 1e-12);
    }

    #[test]
    fn streamlines_borrowed_axes_ascending_descending_2d_parity_and_nonmonotone() {
        let nx = 9;
        let ny = 7;
        let x_asc: Vec<f64> = (0..nx).map(|i| i as f64).collect();
        let y_asc: Vec<f64> = (0..ny).map(|j| j as f64 * 0.5).collect();
        let x_desc: Vec<f64> = x_asc.iter().copied().rev().collect();
        let y_desc: Vec<f64> = y_asc.iter().copied().rev().collect();

        let make_field = |xs: &[f64], ys: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut x2 = Vec::with_capacity(xs.len() * ys.len());
            let mut y2 = Vec::with_capacity(xs.len() * ys.len());
            let mut u = Vec::with_capacity(xs.len() * ys.len());
            let mut v = Vec::with_capacity(xs.len() * ys.len());
            for &yv in ys {
                for &xv in xs {
                    x2.push(xv);
                    y2.push(yv);
                    u.push(1.0 + 0.1 * yv);
                    v.push(0.25 * (xv - 4.0));
                }
            }
            (x2, y2, u, v)
        };

        // Ascending 1D vs 2D exact parity
        let (x2_a, y2_a, u_a, v_a) = make_field(&x_asc, &y_asc);
        let s1_a = compute_streamlines(&x_asc, &y_asc, &u_a, &v_a, ny, nx, 0.5);
        let s2_a = compute_streamlines(&x2_a, &y2_a, &u_a, &v_a, ny, nx, 0.5);
        assert!(!s1_a.is_empty());
        assert_eq!(s1_a, s2_a);

        // Descending 1D vs 2D exact parity, and floating-point agreement with ascending axes
        let (x2_d, y2_d, u_d, v_d) = make_field(&x_desc, &y_desc);
        let s1_d = compute_streamlines(&x_desc, &y_desc, &u_d, &v_d, ny, nx, 0.5);
        let s2_d = compute_streamlines(&x2_d, &y2_d, &u_d, &v_d, ny, nx, 0.5);
        assert!(!s1_d.is_empty());
        assert_eq!(s1_d, s2_d);
        assert_eq!(s1_d.len(), s1_a.len());
        for (ld, la) in s1_d.iter().zip(s1_a.iter()) {
            assert_eq!(ld.points.len(), la.points.len());
            assert_eq!(ld.speeds.len(), la.speeds.len());
            for (pd, pa) in ld.points.iter().zip(la.points.iter()) {
                assert!((pd[0] - pa[0]).abs() < 1e-12 && (pd[1] - pa[1]).abs() < 1e-12);
            }
            for (&sd, &sa) in ld.speeds.iter().zip(la.speeds.iter()) {
                assert!((sd - sa).abs() < 1e-12);
            }
        }

        // Non-monotone and duplicate axes rejected on both 1D and 2D grids
        let x_bad = [0.0, 2.0, 1.0];
        let y_ok = [0.0, 1.0, 2.0];
        let x_dup = [0.0, 1.0, 1.0];
        let u_small = [1.0; 9];
        let v_small = [0.5; 9];
        assert!(compute_streamlines(&x_bad, &y_ok, &u_small, &v_small, 3, 3, 0.5).is_empty());
        assert!(compute_streamlines(&y_ok, &x_bad, &u_small, &v_small, 3, 3, 0.5).is_empty());
        assert!(compute_streamlines(&x_dup, &y_ok, &u_small, &v_small, 3, 3, 0.5).is_empty());
        let x2_bad = [0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0];
        let y2_ok = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        assert!(compute_streamlines(&x2_bad, &y2_ok, &u_small, &v_small, 3, 3, 0.5).is_empty());
    }
}
