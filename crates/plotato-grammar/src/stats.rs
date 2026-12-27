//! Statistical transforms for declarative grammar marks (`geom_smooth` OLS, LOESS, rolling).

use crate::spec::SmoothMethod;

/// Output curve and optional confidence/uncertainty band from a smoother.
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothResult {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub ymin: Option<Vec<f64>>,
    pub ymax: Option<Vec<f64>>,
}

/// Two-sided 95% Student-t critical value approximation for degrees of freedom `df`.
fn t_crit_95(df: usize) -> f64 {
    match df {
        0 => 1.96,
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => 2.365,
        8 => 2.306,
        9 => 2.262,
        10 => 2.228,
        11..=15 => 2.131,
        16..=20 => 2.086,
        21..=30 => 2.042,
        31..=60 => 2.000,
        61..=120 => 1.980,
        _ => 1.960,
    }
}

/// Compute a smooth trend curve (OLS, tricube LOESS, or rolling mean) over finite `(x, y)` pairs.
pub fn compute_smooth(
    xs: &[f64],
    ys: &[f64],
    method: &SmoothMethod,
    se: bool,
) -> Option<SmoothResult> {
    let mut pairs: Vec<(f64, f64)> = xs
        .iter()
        .zip(ys.iter())
        .filter_map(|(&x, &y)| {
            if x.is_finite() && y.is_finite() {
                Some((x, y))
            } else {
                None
            }
        })
        .collect();
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    match method {
        SmoothMethod::Ols => compute_ols(&pairs, se),
        SmoothMethod::Loess { span } => compute_loess(&pairs, *span, se),
        SmoothMethod::Rolling { window } => compute_rolling(&pairs, *window, se),
    }
}

fn compute_ols(pairs: &[(f64, f64)], se: bool) -> Option<SmoothResult> {
    let n = pairs.len() as f64;
    let x_mean = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let y_mean = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for &(x, y) in pairs {
        let dx = x - x_mean;
        sxx += dx * dx;
        sxy += dx * (y - y_mean);
    }
    if sxx <= 1e-18 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = y_mean - slope * x_mean;

    let x_min = pairs.first()?.0;
    let x_max = pairs.last()?.0;
    let grid_n = 64usize;
    let mut gx = Vec::with_capacity(grid_n);
    let mut gy = Vec::with_capacity(grid_n);
    for i in 0..grid_n {
        let t = i as f64 / (grid_n - 1) as f64;
        let x = x_min + t * (x_max - x_min);
        gx.push(x);
        gy.push(intercept + slope * x);
    }

    let (ymin, ymax) = if se && pairs.len() > 2 {
        let rss: f64 = pairs
            .iter()
            .map(|&(x, y)| {
                let r = y - (intercept + slope * x);
                r * r
            })
            .sum();
        let df = pairs.len() - 2;
        let s2 = rss / df as f64;
        let tc = t_crit_95(df);
        let mut lo = Vec::with_capacity(grid_n);
        let mut hi = Vec::with_capacity(grid_n);
        for (&x, &y) in gx.iter().zip(gy.iter()) {
            let dx = x - x_mean;
            let half = tc * (s2 * (1.0 / n + (dx * dx) / sxx)).sqrt();
            lo.push(y - half);
            hi.push(y + half);
        }
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    Some(SmoothResult {
        x: gx,
        y: gy,
        ymin,
        ymax,
    })
}

fn compute_loess(pairs: &[(f64, f64)], span: f64, se: bool) -> Option<SmoothResult> {
    let n = pairs.len();
    if n < 3 {
        return compute_ols(pairs, se);
    }
    let span = span.clamp(0.15, 1.0);
    let k = ((span * n as f64).ceil() as usize).clamp(3, n);

    let x_min = pairs.first()?.0;
    let x_max = pairs.last()?.0;
    let grid_n = n.clamp(32, 80);
    let mut gx = Vec::with_capacity(grid_n);
    let mut gy = Vec::with_capacity(grid_n);
    let mut g_lo = if se {
        Vec::with_capacity(grid_n)
    } else {
        Vec::new()
    };
    let mut g_hi = if se {
        Vec::with_capacity(grid_n)
    } else {
        Vec::new()
    };

    for i in 0..grid_n {
        let t = i as f64 / (grid_n - 1) as f64;
        let x0 = x_min + t * (x_max - x_min);

        // Find k nearest neighbors by |x - x0|.
        let mut dists: Vec<(f64, usize)> = pairs
            .iter()
            .enumerate()
            .map(|(idx, &(x, _))| ((x - x0).abs(), idx))
            .collect();
        dists.sort_by(|a, b| a.0.total_cmp(&b.0));
        let max_d = dists[k - 1].0.max(1e-12);

        let mut sw = 0.0;
        let mut swx = 0.0;
        let mut swy = 0.0;
        let mut swxx = 0.0;
        let mut swxy = 0.0;
        let mut weights = Vec::with_capacity(k);

        for &(d, idx) in dists.iter().take(k) {
            let u = (d / max_d).min(1.0);
            let t3 = 1.0 - u * u * u;
            let w = (t3 * t3 * t3).max(1e-9);
            let (x, y) = pairs[idx];
            let dx = x - x0;
            sw += w;
            swx += w * dx;
            swy += w * y;
            swxx += w * dx * dx;
            swxy += w * dx * y;
            weights.push((w, dx, y));
        }

        let det = sw * swxx - swx * swx;
        let (b0, b1) = if det.abs() > 1e-18 {
            let b0 = (swxx * swy - swx * swxy) / det;
            let b1 = (sw * swxy - swx * swy) / det;
            (b0, b1)
        } else {
            (swy / sw.max(1e-12), 0.0)
        };

        gx.push(x0);
        gy.push(b0);

        if se {
            let mut wrss = 0.0;
            let mut sw2 = 0.0;
            for &(w, dx, y) in &weights {
                let r = y - (b0 + b1 * dx);
                wrss += w * r * r;
                sw2 += w * w;
            }
            let eff_n = (sw * sw / sw2.max(1e-18)).max(2.0);
            let local_var = wrss / sw.max(1e-18);
            let half = 1.96 * (local_var / eff_n).sqrt();
            g_lo.push(b0 - half);
            g_hi.push(b0 + half);
        }
    }

    Some(SmoothResult {
        x: gx,
        y: gy,
        ymin: if se { Some(g_lo) } else { None },
        ymax: if se { Some(g_hi) } else { None },
    })
}

fn compute_rolling(pairs: &[(f64, f64)], window: usize, se: bool) -> Option<SmoothResult> {
    let n = pairs.len();
    let w = window.clamp(1, n);
    let half = w / 2;

    let mut gx = Vec::with_capacity(n);
    let mut gy = Vec::with_capacity(n);
    let mut g_lo = if se {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut g_hi = if se {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };

    for i in 0..n {
        let start = i.saturating_sub(half);
        let end = (start + w).min(n);
        let start = end.saturating_sub(w);
        let slice = &pairs[start..end];
        let m = slice.len() as f64;
        let mean = slice.iter().map(|p| p.1).sum::<f64>() / m;
        gx.push(pairs[i].0);
        gy.push(mean);
        if se {
            let var = if slice.len() > 1 {
                slice
                    .iter()
                    .map(|p| {
                        let d = p.1 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (m - 1.0)
            } else {
                0.0
            };
            let err = var.sqrt();
            g_lo.push(mean - err);
            g_hi.push(mean + err);
        }
    }

    Some(SmoothResult {
        x: gx,
        y: gy,
        ymin: if se { Some(g_lo) } else { None },
        ymax: if se { Some(g_hi) } else { None },
    })
}
