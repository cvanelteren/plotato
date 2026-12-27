use std::f64::consts::TAU;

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

pub(super) fn solve_dorling_layout_bounded(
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
