//! Unit tests proving bit-identical BVH triangle/segment splitting and `ScreenTiles`
//! scatter depth adjustment against the legacy linear scans.

use super::*;

/// Legacy linear cutter scan preserved verbatim as the bit-identity reference.
fn split_intersecting_triangles_3d_linear_ref<M: Clone>(
    tris: Vec<DepthTri3D<M>>,
) -> Vec<DepthTri3D<M>> {
    if tris.len() < 2 {
        return tris;
    }
    let mut series_boxes: Vec<(usize, Aabb3)> = Vec::new();
    for tri in &tris {
        let bb = Aabb3::from_tri(tri.verts);
        if let Some((_, existing)) = series_boxes.iter_mut().find(|(id, _)| *id == tri.series_id) {
            existing.expand(bb);
        } else {
            series_boxes.push((tri.series_id, bb));
        }
    }
    if series_boxes.len() < 2 {
        return tris;
    }
    let mut any_series_overlap = false;
    for i in 0..series_boxes.len() {
        for j in (i + 1)..series_boxes.len() {
            if series_boxes[i].1.overlaps(series_boxes[j].1) {
                any_series_overlap = true;
                break;
            }
        }
        if any_series_overlap {
            break;
        }
    }
    if !any_series_overlap {
        return tris;
    }

    let cutters: Vec<([Vec3; 3], usize, Aabb3)> = tris
        .iter()
        .map(|t| (t.verts, t.series_id, Aabb3::from_tri(t.verts)))
        .collect();
    let mut out: Vec<DepthTri3D<M>> = Vec::with_capacity(tris.len());
    let mut candidate_indices: Vec<usize> = Vec::new();
    let mut queue: Vec<([Vec3; 3], u8)> = Vec::new();
    let mut next_queue: Vec<([Vec3; 3], u8)> = Vec::new();

    for tri in tris {
        if out.len() >= MAX_TOTAL_TRIS {
            out.push(tri);
            continue;
        }
        let tri_bb = Aabb3::from_tri(tri.verts);
        candidate_indices.clear();
        for (c_idx, &(_, c_sid, c_bb)) in cutters.iter().enumerate() {
            if c_sid != tri.series_id && tri_bb.overlaps(c_bb) {
                candidate_indices.push(c_idx);
            }
        }
        if candidate_indices.is_empty() {
            out.push(tri);
            continue;
        }
        queue.clear();
        queue.push((tri.verts, 0));
        for &c_idx in &candidate_indices {
            if queue.len() > 64 || out.len() + queue.len() >= MAX_TOTAL_TRIS {
                break;
            }
            let (c_verts, _, c_bb) = cutters[c_idx];
            next_queue.clear();
            for (frag, depth) in queue.drain(..) {
                if depth < MAX_SPLITS_PER_TRI
                    && Aabb3::from_tri(frag).overlaps(c_bb)
                    && let Some(dists) = crossing_signed_distances(frag, c_verts)
                {
                    push_split_tri_by_distances(frag, dists, depth + 1, &mut next_queue);
                } else {
                    next_queue.push((frag, depth));
                }
            }
            std::mem::swap(&mut queue, &mut next_queue);
        }
        for (frag, _) in queue.drain(..) {
            out.push(DepthTri3D {
                verts: frag,
                series_id: tri.series_id,
                meta: tri.meta.clone(),
            });
        }
    }
    out
}

fn assert_tris_bit_identical<M: PartialEq + std::fmt::Debug>(
    a: &[DepthTri3D<M>],
    b: &[DepthTri3D<M>],
) {
    assert_eq!(a.len(), b.len(), "triangle count mismatch");
    for (i, (ta, tb)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(ta.series_id, tb.series_id, "series_id mismatch at {i}");
        assert_eq!(ta.meta, tb.meta, "meta mismatch at {i}");
        for k in 0..3 {
            assert_eq!(
                ta.verts[k].x.to_bits(),
                tb.verts[k].x.to_bits(),
                "vert[{k}].x bit mismatch at {i}"
            );
            assert_eq!(
                ta.verts[k].y.to_bits(),
                tb.verts[k].y.to_bits(),
                "vert[{k}].y bit mismatch at {i}"
            );
            assert_eq!(
                ta.verts[k].z.to_bits(),
                tb.verts[k].z.to_bits(),
                "vert[{k}].z bit mismatch at {i}"
            );
        }
    }
}

fn make_sinusoid_surfaces(n: usize) -> Vec<DepthTri3D<u32>> {
    let mut tris = Vec::with_capacity(4 * n * n);
    let mut id = 0u32;
    for sid in 0..2usize {
        let sign = if sid == 0 { 1.0_f32 } else { -1.0_f32 };
        for r in 0..n {
            for c in 0..n {
                let pt = |rr: usize, cc: usize| {
                    let x = -0.5 + rr as f32 / n as f32;
                    let y = -0.5 + cc as f32 / n as f32;
                    let z = sign * 0.25 * (x * 5.0).sin() * (y * 5.0).cos();
                    Vec3::new(x, y, z)
                };
                let v00 = pt(r, c);
                let v10 = pt(r + 1, c);
                let v11 = pt(r + 1, c + 1);
                let v01 = pt(r, c + 1);
                tris.push(DepthTri3D {
                    verts: [v00, v10, v11],
                    series_id: sid,
                    meta: id,
                });
                id += 1;
                tris.push(DepthTri3D {
                    verts: [v00, v11, v01],
                    series_id: sid,
                    meta: id,
                });
                id += 1;
            }
        }
    }
    tris
}

#[test]
fn single_series_triangles_are_not_split() {
    let tris = vec![
        DepthTri3D {
            verts: [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            series_id: 0,
            meta: 1u32,
        },
        DepthTri3D {
            verts: [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            series_id: 0,
            meta: 2u32,
        },
    ];
    let out = split_intersecting_triangles_3d(tris);
    assert_eq!(out.len(), 2);
}

#[test]
fn crossing_triangles_from_two_series_split_cleanly_at_intersection() {
    let t_horiz = DepthTri3D {
        verts: [
            Vec3::new(-0.4, -0.4, 0.0),
            Vec3::new(0.4, -0.4, 0.0),
            Vec3::new(0.0, 0.4, 0.0),
        ],
        series_id: 0,
        meta: "horiz",
    };
    let t_vert = DepthTri3D {
        verts: [
            Vec3::new(0.0, -0.4, -0.4),
            Vec3::new(0.0, 0.4, -0.4),
            Vec3::new(0.0, 0.0, 0.4),
        ],
        series_id: 1,
        meta: "vert",
    };
    let out = split_intersecting_triangles_3d(vec![t_horiz, t_vert]);
    assert!(out.len() >= 4);
    for t in &out {
        if t.meta == "horiz" {
            let has_pos = t.verts.iter().any(|v| v.x > 1e-4);
            let has_neg = t.verts.iter().any(|v| v.x < -1e-4);
            assert!(!(has_pos && has_neg));
        } else {
            let has_pos = t.verts.iter().any(|v| v.z > 1e-4);
            let has_neg = t.verts.iter().any(|v| v.z < -1e-4);
            assert!(!(has_pos && has_neg));
        }
    }
}

#[test]
fn bvh_split_bit_identical_to_linear_on_structured_surfaces() {
    let tris = make_sinusoid_surfaces(20);
    let ref_out = split_intersecting_triangles_3d_linear_ref(tris.clone());
    let bvh_out = split_intersecting_triangles_3d(tris);
    assert!(bvh_out.len() > 1600);
    assert_tris_bit_identical(&bvh_out, &ref_out);
}

#[test]
fn bvh_split_bit_identical_to_linear_on_random_meshes() {
    let mut state: u64 = 0x5eed_cafe_1234_5678;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        bits - 0.5
    };
    let mut tris = Vec::with_capacity(400);
    for i in 0..400u32 {
        let c = Vec3::new(next_f32() * 0.6, next_f32() * 0.6, next_f32() * 0.6);
        let v0 = c + Vec3::new(next_f32() * 0.3, next_f32() * 0.3, next_f32() * 0.3);
        let v1 = c + Vec3::new(next_f32() * 0.3, next_f32() * 0.3, next_f32() * 0.3);
        let v2 = c + Vec3::new(next_f32() * 0.3, next_f32() * 0.3, next_f32() * 0.3);
        tris.push(DepthTri3D {
            verts: [v0, v1, v2],
            series_id: (i % 3) as usize,
            meta: i,
        });
    }
    let ref_out = split_intersecting_triangles_3d_linear_ref(tris.clone());
    let bvh_out = split_intersecting_triangles_3d(tris);
    assert!(bvh_out.len() > 400);
    assert_tris_bit_identical(&bvh_out, &ref_out);
}

#[test]
fn segment_splitter_bit_identical_to_linear_reference() {
    let tris = make_sinusoid_surfaces(14);
    let splitter = SegmentSplitter::new(&tris);
    let mut state: u64 = 0xdead_beef_cafe_babe;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32) / ((1u32 << 24) as f32) - 0.5
    };
    let mut total_splits = 0usize;
    for _ in 0..200 {
        let p0 = Vec3::new(next_f32(), next_f32(), -0.5);
        let p1 = Vec3::new(next_f32(), next_f32(), 0.5);
        let got = splitter.split(p0, p1);
        let expected = split_segment_against_triangles_3d(p0, p1, &tris);
        assert_eq!(got.len(), expected.len());
        if got.len() > 1 {
            total_splits += 1;
        }
        for ((ga, gb), (ea, eb)) in got.iter().zip(expected.iter()) {
            assert_eq!(ga.x.to_bits(), ea.x.to_bits());
            assert_eq!(ga.y.to_bits(), ea.y.to_bits());
            assert_eq!(ga.z.to_bits(), ea.z.to_bits());
            assert_eq!(gb.x.to_bits(), eb.x.to_bits());
            assert_eq!(gb.y.to_bits(), eb.y.to_bits());
            assert_eq!(gb.z.to_bits(), eb.z.to_bits());
        }
    }
    assert!(
        total_splits > 20,
        "expected segment splits, got {total_splits}"
    );
}

#[test]
fn screen_tiles_matches_linear_scatter_depth_adjustment_bit_for_bit() {
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut tris = Vec::with_capacity(500);
    for _ in 0..500 {
        let cx = 20.0 + next_f64() * 360.0;
        let cy = 20.0 + next_f64() * 260.0;
        let p0 = [
            cx + (next_f64() - 0.5) * 40.0,
            cy + (next_f64() - 0.5) * 40.0,
            next_f64(),
        ];
        let p1 = [
            cx + (next_f64() - 0.5) * 40.0,
            cy + (next_f64() - 0.5) * 40.0,
            next_f64(),
        ];
        let p2 = [
            cx + (next_f64() - 0.5) * 40.0,
            cy + (next_f64() - 0.5) * 40.0,
            next_f64(),
        ];
        let sort_depth = (p0[2] + p1[2] + p2[2]) / 3.0;
        tris.push(ScreenTri {
            p0,
            p1,
            p2,
            sort_depth,
        });
    }
    let tiles = ScreenTiles::build(tris.clone(), DEFAULT_TILE_SIZE);
    for _ in 0..1000 {
        let sx = next_f64() * 400.0;
        let sy = next_f64() * 300.0;
        let pt_z = next_f64();
        let got = tiles.adjusted_point_depth(sx, sy, pt_z);

        let mut occluded_max = f64::NEG_INFINITY;
        let mut in_front_min = f64::INFINITY;
        for t in &tris {
            if let Some(tri_z) = tri_depth_at_screen_pt(t.p0, t.p1, t.p2, sx, sy) {
                if tri_z + 1e-4 < pt_z {
                    occluded_max = occluded_max.max(t.sort_depth);
                } else if pt_z + 1e-4 < tri_z {
                    in_front_min = in_front_min.min(t.sort_depth);
                }
            }
        }
        let expected = if occluded_max.is_finite() && pt_z <= occluded_max {
            occluded_max + 1e-4
        } else if !occluded_max.is_finite() && in_front_min.is_finite() && pt_z >= in_front_min {
            in_front_min - 1e-4
        } else {
            pt_z
        };
        assert_eq!(got.to_bits(), expected.to_bits());
    }
}

#[test]
fn multi_cutter_splitting_is_deterministic_across_large_overlap_sets() {
    let mut tris = Vec::with_capacity(305);
    tris.push(DepthTri3D {
        verts: [
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        series_id: 0,
        meta: 0u32,
    });
    for k in 0..300u32 {
        let x = -0.6 + 1.2 * (k as f32 / 299.0);
        tris.push(DepthTri3D {
            verts: [
                Vec3::new(x, -0.5, -0.3),
                Vec3::new(x, 0.5, -0.3),
                Vec3::new(x, 0.0, 0.3),
            ],
            series_id: 1,
            meta: k + 1,
        });
    }
    tris.push(DepthTri3D {
        verts: [
            Vec3::new(5.0, 5.0, 0.0),
            Vec3::new(6.0, 5.0, 0.0),
            Vec3::new(5.0, 6.0, 0.0),
        ],
        series_id: 2,
        meta: 999,
    });

    let baseline = split_intersecting_triangles_3d(tris.clone());
    let reference = split_intersecting_triangles_3d_linear_ref(tris);
    assert!(baseline.len() > 302);
    assert_tris_bit_identical(&baseline, &reference);
    let last = baseline.last().unwrap();
    assert_eq!(last.series_id, 2);
    assert_eq!(last.meta, 999);
}

#[test]
#[ignore = "performance benchmark; run with --release -- --ignored --nocapture"]
fn bench_bvh_vs_linear_with_glam() {
    use std::time::Instant;
    for grid_n in [29usize, 59, 99] {
        let tris = make_sinusoid_surfaces(grid_n);
        let n_tris = tris.len();
        let t0 = Instant::now();
        let ref_out = split_intersecting_triangles_3d_linear_ref(tris.clone());
        let dt_lin = t0.elapsed();

        let t1 = Instant::now();
        let bvh_out = split_intersecting_triangles_3d(tris);
        let dt_bvh = t1.elapsed();

        assert_tris_bit_identical(&bvh_out, &ref_out);
        let speedup = dt_lin.as_secs_f64() / dt_bvh.as_secs_f64().max(1e-9);
        println!(
            "n={n_tris}: linear={:.2} ms, bvh={:.2} ms, speedup={speedup:.1}x, out_tris={}",
            dt_lin.as_secs_f64() * 1e3,
            dt_bvh.as_secs_f64() * 1e3,
            bvh_out.len()
        );
    }
}
