use super::{BoxStats, HistogramResult, ViolinStats};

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
        explicit_range.unwrap_or_else(|| (sorted[0], sorted.last().copied().unwrap_or(sorted[0])));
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
        .unwrap_or_else(|| sorted.last().copied().unwrap_or(sorted[0]));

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
    let max_v = sorted.last().copied().unwrap_or(min_v);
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
