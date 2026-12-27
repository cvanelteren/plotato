use super::HexCell;
use std::collections::HashMap;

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
