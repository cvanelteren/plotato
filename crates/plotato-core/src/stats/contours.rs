use super::ContourLevel;
use std::collections::{HashMap, VecDeque};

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

    let finite_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    if finite_levels.is_empty() {
        return Vec::new();
    }
    let mut sorted_levels: Vec<(f64, usize)> = finite_levels
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, lvl)| (lvl, idx))
        .collect();
    sorted_levels.sort_by(|a, b| a.0.total_cmp(&b.0));

    type ContourSeg = (EdgeKey, EdgeKey, [f64; 2], [f64; 2]);
    let mut level_segments: Vec<Vec<ContourSeg>> =
        (0..finite_levels.len()).map(|_| Vec::new()).collect();

    for r in 0..(nrows - 1) {
        let row0 = r * ncols;
        let row1 = (r + 1) * ncols;
        if is_1d && (!y[r].is_finite() || !y[r + 1].is_finite()) {
            continue;
        }
        for c in 0..(ncols - 1) {
            let v0 = z[row0 + c];
            let v1 = z[row0 + c + 1];
            let v2 = z[row1 + c + 1];
            let v3 = z[row1 + c];
            if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() || !v3.is_finite() {
                continue;
            }
            let cmin = v0.min(v1).min(v2).min(v3);
            let cmax = v0.max(v1).max(v2).max(v3);
            let l_start = sorted_levels.partition_point(|&(lvl, _)| lvl <= cmin);
            if l_start >= sorted_levels.len() || sorted_levels[l_start].0 > cmax {
                continue;
            }

            let p0 = pt(r, c);
            let p1 = pt(r, c + 1);
            let p2 = pt(r + 1, c + 1);
            let p3 = pt(r + 1, c);
            if is_1d {
                if !p0[0].is_finite() || !p1[0].is_finite() {
                    continue;
                }
            } else if !p0[0].is_finite()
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

            for &(level, out_idx) in &sorted_levels[l_start..] {
                if level > cmax {
                    break;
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

                let segs = &mut level_segments[out_idx];
                let mut push_pair = |e_a: u8, e_b: u8| {
                    let (ka, pa) = edge_info(e_a);
                    let (kb, pb) = edge_info(e_b);
                    if !pts_close(pa, pb, seg_tol_sq) {
                        segs.push((ka, kb, pa, pb));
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
    }

    let mut out = Vec::with_capacity(finite_levels.len());
    for (level, segs) in finite_levels.into_iter().zip(level_segments) {
        let polylines = stitch_segments(&segs);
        out.push(ContourLevel { level, polylines });
    }
    out
}

pub(super) fn pts_close(a: [f64; 2], b: [f64; 2], tol_sq: f64) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy <= tol_sq
}

pub(super) fn stitch_segments<K: Copy + Ord>(
    segments: &[(K, K, [f64; 2], [f64; 2])],
) -> Vec<Vec<[f64; 2]>> {
    if segments.is_empty() {
        return Vec::new();
    }

    // Flat sorted adjacency index (zero BTreeMap nodes or per-edge Vec allocations)
    // preserving exact deterministic `Ord` key order and ascending segment index order.
    let mut entries: Vec<(K, usize)> = Vec::with_capacity(segments.len() * 2);
    for (idx, &(ka, kb, _, _)) in segments.iter().enumerate() {
        entries.push((ka, idx));
        entries.push((kb, idx));
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut keys: Vec<K> = Vec::with_capacity(entries.len() / 2 + 1);
    let mut offsets: Vec<usize> = Vec::with_capacity(entries.len() / 2 + 2);
    let mut seg_ids: Vec<usize> = Vec::with_capacity(entries.len());
    offsets.push(0);
    for (k, seg_idx) in entries {
        if keys.last() != Some(&k) {
            if !keys.is_empty() {
                offsets.push(seg_ids.len());
            }
            keys.push(k);
        }
        seg_ids.push(seg_idx);
    }
    if !keys.is_empty() {
        offsets.push(seg_ids.len());
    }

    let mut used = vec![false; segments.len()];
    let mut polylines: Vec<Vec<[f64; 2]>> = Vec::new();

    let trace_from = |start_seg: usize,
                      start_key: K,
                      used: &mut [bool],
                      keys: &[K],
                      offsets: &[usize],
                      seg_ids: &[usize]|
     -> (Vec<[f64; 2]>, bool) {
        used[start_seg] = true;
        let (ka, kb, pa, pb) = segments[start_seg];
        let (first_pt, mut cur_key, mut cur_pt) = if start_key == ka {
            (pa, kb, pb)
        } else {
            (pb, ka, pa)
        };
        let mut poly = Vec::with_capacity(16);
        poly.push(first_pt);
        poly.push(cur_pt);
        let mut closed = false;

        while let Ok(ki) = keys.binary_search(&cur_key) {
            let neighbors = &seg_ids[offsets[ki]..offsets[ki + 1]];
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
    for (ki, &key) in keys.iter().enumerate() {
        let start = offsets[ki];
        let end = offsets[ki + 1];
        if end - start == 1 {
            let s = seg_ids[start];
            if !used[s] {
                let (poly, _) = trace_from(s, key, &mut used, &keys, &offsets, &seg_ids);
                polylines.push(poly);
            }
        }
    }

    // Pass 2: trace remaining closed loops (or any remaining segments).
    for i in 0..segments.len() {
        if !used[i] {
            let start_key = segments[i].0;
            let (mut poly, closed) = trace_from(i, start_key, &mut used, &keys, &offsets, &seg_ids);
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

pub(super) fn merge_touching_open_polylines(polylines: &mut Vec<Vec<[f64; 2]>>) {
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
        .map(|p| {
            p.len() >= 2
                && !(p.len() >= 3 && p.last().is_some_and(|&last| pts_close(p[0], last, tol_sq)))
        })
        .collect();

    // Spatial hash bucket index over endpoints of open polylines: (poly_idx, is_end).
    // Queries only inspect the 3x3 bucket neighborhood and select the smallest (poly_idx, is_end)
    // so output is strictly O(P) and 100% deterministic.
    let mut buckets: HashMap<(i64, i64), Vec<(usize, bool)>> = HashMap::with_capacity(n * 2);
    for (i, poly) in polylines.iter().enumerate() {
        if !is_open[i] {
            continue;
        }
        let (Some(&start), Some(&end)) = (poly.first(), poly.last()) else {
            continue;
        };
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

    let endpoint_of = |polys: &[Vec<[f64; 2]>], idx: usize, is_end: bool| -> Option<[f64; 2]> {
        if is_end {
            polys[idx].last().copied()
        } else {
            polys[idx].first().copied()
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
                        if let Some(cand) = endpoint_of(polys, j, j_is_end)
                            && pts_close(pt, cand, tol_sq)
                        {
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

        let (Some(&head_pt), Some(&tail_pt)) = (polylines[i].first(), polylines[i].last()) else {
            continue;
        };
        chain.clear();
        chain.push_back((i, false));
        let mut cur_head = head_pt;
        let mut cur_tail = tail_pt;
        let mut closed = false;

        // Extend forward from cur_tail.
        while let Some((j, j_is_end)) = find_match(cur_tail, &consumed, &buckets, polylines) {
            consumed[j] = true;
            if !j_is_end {
                chain.push_back((j, false));
                if let Some(&last) = polylines[j].last() {
                    cur_tail = last;
                }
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
                    if let Some(&last) = polylines[j].last() {
                        cur_head = last;
                    }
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
