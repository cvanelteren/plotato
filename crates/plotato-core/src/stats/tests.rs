use super::contours::{merge_touching_open_polylines, pts_close};
use super::delaunay::{incircle_ccw, orient2d};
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
        assert!((cell.vertices[1][1] - cell.cy - (cell.cy - cell.vertices[4][1])).abs() < 1e-12);
        // Opposite pairs sum to 2 * center.
        for k in 0..3 {
            assert!((cell.vertices[k][0] + cell.vertices[k + 3][0] - 2.0 * cell.cx).abs() < 1e-11);
            assert!((cell.vertices[k][1] + cell.vertices[k + 3][1] - 2.0 * cell.cy).abs() < 1e-11);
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
    assert!(compute_streamlines(&[0.0, 1.0], &[0.0, 1.0], &[], &[], usize::MAX, 2, 1.0).is_empty());

    // Mismatched lengths on small grids also return empty cleanly.
    let coords = [0.0, 1.0, 2.0];
    let short_grid = [0.0; 8];
    let full_grid = [1.0; 9];
    assert!(compute_contours(&coords, &coords, &short_grid, 3, 3, &[0.5]).is_empty());
    assert!(compute_contours(&[0.0, 1.0], &coords, &full_grid, 3, 3, &[0.5]).is_empty());
    assert!(compute_streamlines(&coords, &coords, &short_grid, &full_grid, 3, 3, 1.0).is_empty());
    assert!(compute_streamlines(&coords, &coords, &full_grid, &short_grid, 3, 3, 1.0).is_empty());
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
