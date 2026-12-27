#[inline]
pub(super) fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Positive iff `p` lies strictly inside the circumcircle of CCW triangle `(a, b, c)`.
#[inline]
pub(super) fn incircle_ccw(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> f64 {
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
