use super::*;
use crate::CoreError;
use crate::spec::{GridCell, SeriesSpec};
use plotato_style::{SpineVisibility, Theme};

fn test_axes() -> AxesSpec {
    AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    )
}

fn is_bijection(perm: &[usize], n: usize) -> bool {
    if perm.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    for &v in perm {
        if v >= n || seen[v] {
            return false;
        }
        seen[v] = true;
    }
    true
}

/// Two well-separated clusters interleaved in input row order:
/// even rows (0, 2, 4, 6) near (0, 0, 0), odd rows (1, 3, 5, 7) near (10, 10, 10).
fn two_cluster_data() -> (Vec<f64>, usize, usize) {
    let rows: [[f64; 3]; 8] = [
        [0.0, 0.1, -0.1],  // 0 -> A
        [10.0, 10.2, 9.9], // 1 -> B
        [0.2, -0.1, 0.1],  // 2 -> A
        [9.8, 10.1, 10.3], // 3 -> B
        [-0.1, 0.2, 0.0],  // 4 -> A
        [10.3, 9.8, 10.0], // 5 -> B
        [0.1, 0.0, 0.2],   // 6 -> A
        [9.9, 10.0, 9.8],  // 7 -> B
    ];
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    (flat, 8, 3)
}

#[test]
fn ward_and_average_separate_two_synthetic_clusters() {
    let (data, n_rows, n_cols) = two_cluster_data();

    for method in [
        LinkageMethod::Ward,
        LinkageMethod::Average,
        LinkageMethod::Complete,
        LinkageMethod::Single,
    ] {
        let layout = hierarchical_cluster(&data, n_rows, n_cols, DistanceMetric::Euclidean, method)
            .expect("clustering should succeed");

        assert!(
            is_bijection(&layout.leaf_order, n_rows),
            "leaf_order must be a bijection for {method:?}: {:?}",
            layout.leaf_order
        );
        assert_eq!(layout.segments.len(), n_rows - 1);
        assert!(layout.max_height > 5.0);

        // First 4 leaves must all belong to one cluster (same parity),
        // and last 4 leaves must all belong to the other cluster.
        let first_parity = layout.leaf_order[0] % 2;
        for &idx in &layout.leaf_order[..4] {
            assert_eq!(
                idx % 2,
                first_parity,
                "{method:?} failed to separate cluster 1: {:?}",
                layout.leaf_order
            );
        }
        for &idx in &layout.leaf_order[4..] {
            assert_eq!(
                idx % 2,
                1 - first_parity,
                "{method:?} failed to separate cluster 2: {:?}",
                layout.leaf_order
            );
        }

        // Final (root) merge height must exceed all intra-cluster merges by a wide margin.
        let root_h = layout.segments[layout.segments.len() - 1].1[1];
        let max_intra_h = layout.segments[..layout.segments.len() - 1]
            .iter()
            .map(|s| s.1[1])
            .fold(0.0_f64, f64::max);
        assert!(
            root_h > max_intra_h * 5.0,
            "{method:?}: root_h={root_h} should dominate max_intra_h={max_intra_h}"
        );
    }
}

#[test]
fn leaf_order_is_bijection_across_all_metrics_methods_and_sizes() {
    let metrics = [
        DistanceMetric::Euclidean,
        DistanceMetric::Correlation,
        DistanceMetric::Cosine,
        DistanceMetric::Manhattan,
    ];
    let methods = [
        LinkageMethod::Ward,
        LinkageMethod::Average,
        LinkageMethod::Complete,
        LinkageMethod::Single,
    ];

    for n in [0usize, 1, 2, 3, 7, 25] {
        let n_cols = 4;
        let mut data = Vec::with_capacity(n * n_cols);
        for i in 0..n {
            for j in 0..n_cols {
                let v = ((i * 7 + j * 13) % 19) as f64 * 0.35 - 2.0 + (i as f64) * 0.1;
                data.push(v);
            }
        }
        for metric in metrics {
            for method in methods {
                if method == LinkageMethod::Ward && metric != DistanceMetric::Euclidean {
                    assert!(matches!(
                        hierarchical_cluster(&data, n, n_cols, metric, method),
                        Err(CoreError::InvalidSpec(_))
                    ));
                    continue;
                }
                let layout = hierarchical_cluster(&data, n, n_cols, metric, method)
                    .expect("clustering should succeed");
                assert!(
                    is_bijection(&layout.leaf_order, n),
                    "not a bijection for n={n}, {metric:?}, {method:?}: {:?}",
                    layout.leaf_order
                );
                assert_eq!(layout.segments.len(), n.saturating_sub(1));
                assert!(layout.max_height.is_finite() && layout.max_height >= 0.0);
                for (xs, ys) in &layout.segments {
                    assert!(xs.iter().all(|v| v.is_finite()));
                    assert!(ys.iter().all(|v| v.is_finite() && *v >= 0.0));
                    // U-shape invariants: vertical legs and flat top bar.
                    assert_eq!(xs[0], xs[1]);
                    assert_eq!(xs[2], xs[3]);
                    assert_eq!(ys[1], ys[2]);
                    assert!(ys[1] >= ys[0]);
                    assert!(ys[1] >= ys[3]);
                }
            }
        }
    }
}

#[test]
fn exact_ward_and_average_heights_match_analytical_values() {
    // 1D points: 0.0, 2.0, 4.0, 10.0
    let data = [0.0, 2.0, 4.0, 10.0];

    // Ward:
    // Merge {0, 2} -> d = 2.0 (centroid 1, size 2)
    // Merge {0,2} with {4} -> sqrt(2 * 2 * 1 / 3) * |1 - 4| = sqrt(12)
    // Merge {0,2,4} (centroid 2, size 3) with {10} -> sqrt(2 * 3 * 1 / 4) * |2 - 10| = sqrt(96)
    let ward =
        compute_linkage(&data, 4, 1, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap();
    assert_eq!(ward.len(), 3);
    assert!((ward[0].distance - 2.0).abs() < 1e-12);
    assert!((ward[1].distance - 12.0_f64.sqrt()).abs() < 1e-12);
    assert!((ward[2].distance - 96.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(ward[2].count, 4);

    // Average (UPGMA):
    // Merge {0, 2} -> d = 2.0
    // d({0,2}, {4}) = (4 + 2) / 2 = 3.0
    // d({0,2,4}, {10}) = (10 + 8 + 6) / 3 = 8.0
    let avg = compute_linkage(
        &data,
        4,
        1,
        DistanceMetric::Euclidean,
        LinkageMethod::Average,
    )
    .unwrap();
    assert_eq!(avg.len(), 3);
    assert!((avg[0].distance - 2.0).abs() < 1e-12);
    assert!((avg[1].distance - 3.0).abs() < 1e-12);
    assert!((avg[2].distance - 8.0).abs() < 1e-12);
}

#[test]
fn nan_inf_and_edge_inputs_never_panic() {
    // Matrix containing NaNs, +Inf, -Inf, and an all-NaN row.
    let data = vec![
        1.0,
        f64::NAN,
        3.0,
        1.1,
        2.0,
        3.2,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        5.0,
        5.0,
        5.0,
    ];
    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::Correlation,
        DistanceMetric::Cosine,
        DistanceMetric::Manhattan,
    ] {
        for method in [
            LinkageMethod::Ward,
            LinkageMethod::Average,
            LinkageMethod::Complete,
            LinkageMethod::Single,
        ] {
            if method == LinkageMethod::Ward && metric != DistanceMetric::Euclidean {
                assert!(matches!(
                    hierarchical_cluster(&data, 4, 3, metric, method),
                    Err(CoreError::InvalidSpec(_))
                ));
                continue;
            }
            let layout = hierarchical_cluster(&data, 4, 3, metric, method).unwrap();
            assert!(is_bijection(&layout.leaf_order, 4));
            assert_eq!(layout.segments.len(), 3);
            assert!(layout.max_height.is_finite());
        }
    }

    // Zero columns with multiple rows -> all zero distances, valid bijection.
    let zero_col =
        hierarchical_cluster(&[], 4, 0, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap();
    assert!(is_bijection(&zero_col.leaf_order, 4));
    assert_eq!(zero_col.max_height, 0.0);

    // Mismatched length returns CoreError::DataLengthMismatch.
    let err = hierarchical_cluster(
        &[1.0, 2.0, 3.0],
        2,
        2,
        DistanceMetric::Euclidean,
        LinkageMethod::Ward,
    );
    assert!(matches!(err, Err(CoreError::DataLengthMismatch(_))));
}

#[test]
fn all_four_dendrogram_orientations_emit_valid_aligned_segments() {
    let (data, n_rows, n_cols) = two_cluster_data();
    let layout = hierarchical_cluster(
        &data,
        n_rows,
        n_cols,
        DistanceMetric::Euclidean,
        LinkageMethod::Ward,
    )
    .unwrap();
    let theme = Theme::ultraplot();
    let h_outer = layout.max_height * 1.05;
    let expected_leaf_lim = (-0.5, n_rows as f64 - 0.5);
    let hidden_spines = SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    };

    for orientation in [
        DendrogramOrientation::Top,
        DendrogramOrientation::Bottom,
        DendrogramOrientation::Left,
        DendrogramOrientation::Right,
    ] {
        let mut ax = test_axes();
        apply_dendrogram(&mut ax, &layout, orientation, None, 1.2, &theme);

        assert_eq!(ax.config.spines, Some(hidden_spines));
        assert_eq!(ax.config.xticks, Some(Vec::new()));
        assert_eq!(ax.config.yticks, Some(Vec::new()));
        assert_eq!(ax.config.grid_x, Some(false));
        assert_eq!(ax.config.grid_y, Some(false));
        assert_eq!(ax.config.margin_x, Some(0.0));
        assert_eq!(ax.config.margin_y, Some(0.0));
        assert_eq!(ax.series.len(), layout.segments.len());

        match orientation {
            DendrogramOrientation::Top => {
                assert_eq!(ax.config.xlim, Some(expected_leaf_lim));
                assert_eq!(ax.config.ylim, Some((0.0, h_outer)));
                assert!(!ax.config.invert_y);
            }
            DendrogramOrientation::Bottom => {
                assert_eq!(ax.config.xlim, Some(expected_leaf_lim));
                assert_eq!(ax.config.ylim, Some((-h_outer, 0.0)));
                assert!(!ax.config.invert_y);
            }
            DendrogramOrientation::Left => {
                assert_eq!(ax.config.xlim, Some((-h_outer, 0.0)));
                assert_eq!(ax.config.ylim, Some(expected_leaf_lim));
                assert!(ax.config.invert_y);
            }
            DendrogramOrientation::Right => {
                assert_eq!(ax.config.xlim, Some((0.0, h_outer)));
                assert_eq!(ax.config.ylim, Some(expected_leaf_lim));
                assert!(ax.config.invert_y);
            }
        }

        let (x_lo, x_hi) = ax.config.xlim.unwrap();
        let (y_lo, y_hi) = ax.config.ylim.unwrap();
        for s in &ax.series {
            match s {
                SeriesSpec::Line {
                    x, y, linewidth, ..
                } => {
                    assert_eq!(x.len(), 4);
                    assert_eq!(y.len(), 4);
                    assert!((*linewidth - 1.2).abs() < 1e-12);
                    for (&xv, &yv) in x.iter().zip(y.iter()) {
                        assert!(xv.is_finite() && yv.is_finite());
                        assert!(
                            xv >= x_lo - 1e-9 && xv <= x_hi + 1e-9,
                            "{orientation:?}: x={xv} outside [{x_lo}, {x_hi}]"
                        );
                        assert!(
                            yv >= y_lo - 1e-9 && yv <= y_hi + 1e-9,
                            "{orientation:?}: y={yv} outside [{y_lo}, {y_hi}]"
                        );
                    }
                }
                other => panic!("expected SeriesSpec::Line, got {other:?}"),
            }
        }
    }
}

#[test]
fn reorder_matrix_permutes_rows_and_cols_safely() {
    // 3x2 matrix:
    // row 0: [10, 11]
    // row 1: [20, 21]
    // row 2: [30, 31]
    let data = [10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
    let reordered = reorder_matrix(&data, 3, 2, &[2, 0, 1], &[1, 0]);
    assert_eq!(reordered, vec![31.0, 30.0, 11.0, 10.0, 21.0, 20.0]);

    // Empty orders yield empty output without panicking.
    assert!(reorder_matrix(&data, 3, 2, &[], &[0, 1]).is_empty());
    assert!(reorder_matrix(&data, 3, 2, &[0], &[]).is_empty());

    // Out-of-bounds indices yield NaN instead of panicking.
    let oob = reorder_matrix(&data, 3, 2, &[0, 99], &[0, 5]);
    assert_eq!(oob.len(), 4);
    assert_eq!(oob[0], 10.0);
    assert!(oob[1].is_nan());
    assert!(oob[2].is_nan());
    assert!(oob[3].is_nan());
}

#[test]
fn clustering_is_deterministic() {
    let (data, n_rows, n_cols) = two_cluster_data();
    let a = hierarchical_cluster(
        &data,
        n_rows,
        n_cols,
        DistanceMetric::Correlation,
        LinkageMethod::Average,
    )
    .unwrap();
    let b = hierarchical_cluster(
        &data,
        n_rows,
        n_cols,
        DistanceMetric::Correlation,
        LinkageMethod::Average,
    )
    .unwrap();
    assert_eq!(a, b);
}

#[test]
fn correlation_and_cosine_metrics_identify_profile_similarity() {
    // Rows 0 and 2 have identical linear increasing shape (scaled/shifted);
    // Rows 1 and 3 have identical linear decreasing shape.
    let data = [
        1.0, 2.0, 3.0, 4.0, // 0: increasing
        4.0, 3.0, 2.0, 1.0, // 1: decreasing
        10.0, 20.0, 30.0, 40.0, // 2: increasing (10x)
        8.0, 6.0, 4.0, 2.0, // 3: decreasing (2x)
    ];
    for metric in [DistanceMetric::Correlation, DistanceMetric::Cosine] {
        let layout = hierarchical_cluster(&data, 4, 4, metric, LinkageMethod::Average).unwrap();
        assert!(is_bijection(&layout.leaf_order, 4));
        // {0, 2} and {1, 3} must be grouped adjacently.
        let first_pair = [layout.leaf_order[0], layout.leaf_order[1]];
        assert_eq!(first_pair[0] % 2, first_pair[1] % 2);
    }
}

#[test]
fn adjacent_pair_flipping_minimizes_inter_cluster_boundary_jump() {
    // Two 2-point subclusters on 1D line:
    // Cluster A = {0: 0.0, 1: 3.0}, Cluster B = {2: 10.0, 3: 13.0}
    // Optimal boundary places 1 (3.0) adjacent to 2 (10.0), giving gap 7.0
    // instead of 0 (0.0) next to 2 (10.0) or 1 (3.0) next to 3 (13.0).
    let data = [0.0, 3.0, 10.0, 13.0];
    let layout = hierarchical_cluster(
        &data,
        4,
        1,
        DistanceMetric::Euclidean,
        LinkageMethod::Average,
    )
    .unwrap();
    assert!(is_bijection(&layout.leaf_order, 4));
    let boundary_gap = (data[layout.leaf_order[1]] - data[layout.leaf_order[2]]).abs();
    assert!(
        (boundary_gap - 7.0).abs() < 1e-12,
        "expected optimal boundary gap 7.0, got {boundary_gap} for order {:?}",
        layout.leaf_order
    );
}

#[test]
fn enum_parsers_accept_canonical_names_and_reject_unknown() {
    assert_eq!(
        DistanceMetric::from_name("euclidean").unwrap(),
        DistanceMetric::Euclidean
    );
    assert_eq!(
        DistanceMetric::from_name("CORRELATION").unwrap(),
        DistanceMetric::Correlation
    );
    assert_eq!(
        DistanceMetric::from_name("cosine").unwrap(),
        DistanceMetric::Cosine
    );
    assert_eq!(
        DistanceMetric::from_name("manhattan").unwrap(),
        DistanceMetric::Manhattan
    );
    assert!(DistanceMetric::from_name("hamming").is_err());

    assert_eq!(
        LinkageMethod::from_name("ward").unwrap(),
        LinkageMethod::Ward
    );
    assert_eq!(
        LinkageMethod::from_name("average").unwrap(),
        LinkageMethod::Average
    );
    assert_eq!(
        LinkageMethod::from_name("complete").unwrap(),
        LinkageMethod::Complete
    );
    assert_eq!(
        LinkageMethod::from_name("single").unwrap(),
        LinkageMethod::Single
    );
    assert!(LinkageMethod::from_name("median").is_err());

    assert_eq!(
        DendrogramOrientation::from_name("top").unwrap(),
        DendrogramOrientation::Top
    );
    assert_eq!(
        DendrogramOrientation::from_name("bottom").unwrap(),
        DendrogramOrientation::Bottom
    );
    assert_eq!(
        DendrogramOrientation::from_name("left").unwrap(),
        DendrogramOrientation::Left
    );
    assert_eq!(
        DendrogramOrientation::from_name("right").unwrap(),
        DendrogramOrientation::Right
    );
    assert!(DendrogramOrientation::from_name("diagonal").is_err());
}

#[test]
fn all_nan_and_disjoint_pairs_do_not_collapse_to_zero_distance() {
    // Two well-separated clusters plus one all-NaN row (index 4).
    let data = [
        0.0,
        0.1,
        -0.1, // 0 -> A
        0.2,
        -0.1,
        0.1, // 1 -> A
        10.0,
        10.1,
        9.9, // 2 -> B
        9.8,
        10.2,
        10.0, // 3 -> B
        f64::NAN,
        f64::NAN,
        f64::NAN, // 4 -> all-NaN
    ];

    // Pairwise Euclidean/Manhattan distances for row 4 should equal max finite distance (> 15.0), not 0.0.
    for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
        let pdist = pairwise_distances(&data, 5, 3, metric).unwrap();
        let finite_max = pdist[2].max(pdist[3]).max(pdist[7]).max(pdist[8]);
        assert!(finite_max > 15.0);
        for j in 0..4 {
            assert!(
                (pdist[4 * 5 + j] - finite_max).abs() < 1e-12,
                "{metric:?}: all-NaN row distance to row {j} was {}, expected {finite_max}",
                pdist[4 * 5 + j]
            );
        }
    }

    // Under Single, Average, Complete, and Ward, the all-NaN row must NOT bridge clusters
    // at height 0.0 or merge immediately with row 0 at height 0.0.
    for method in [
        LinkageMethod::Single,
        LinkageMethod::Average,
        LinkageMethod::Complete,
        LinkageMethod::Ward,
    ] {
        let nodes = compute_linkage(&data, 5, 3, DistanceMetric::Euclidean, method).unwrap();
        assert_eq!(nodes.len(), 4);
        // First two merges must be intra-cluster ({0,1} and {2,3}) at small height (< 1.0).
        assert!(nodes[0].distance < 1.0 && nodes[1].distance < 1.0);
        assert!(
            (nodes[0].left < 4 && nodes[0].right < 4) && (nodes[1].left < 4 && nodes[1].right < 4),
            "{method:?}: all-NaN row merged prematurely: {nodes:?}"
        );
        // Inter-cluster merges must remain large (> 15.0), never collapsed to 0.0.
        assert!(nodes[2].distance > 15.0, "{method:?}: nodes={nodes:?}");
        assert!(nodes[3].distance > 15.0, "{method:?}: nodes={nodes:?}");
    }

    // Disjoint-finite pair in Euclidean/Manhattan when NO finite pair exists yields 0.0 safely.
    let all_disjoint = [1.0, f64::NAN, f64::NAN, 2.0];
    let d_eucl = pairwise_distances(&all_disjoint, 2, 2, DistanceMetric::Euclidean).unwrap();
    assert_eq!(d_eucl[1], 0.0);

    // Correlation returns neutral 1.0 for valid == 0 and valid == 1; Cosine returns 1.0 for valid == 0.
    let one_shared = [1.0, f64::NAN, 100.0, 2.0];
    assert_eq!(
        row_distance(
            &one_shared[0..2],
            &one_shared[2..4],
            DistanceMetric::Correlation
        ),
        Some(1.0)
    );
    assert_eq!(
        row_distance(
            &all_disjoint[0..2],
            &all_disjoint[2..4],
            DistanceMetric::Correlation
        ),
        Some(1.0)
    );
    assert_eq!(
        row_distance(
            &all_disjoint[0..2],
            &all_disjoint[2..4],
            DistanceMetric::Cosine
        ),
        Some(1.0)
    );
}

#[test]
fn ward_overflow_saturates_finitely_and_preserves_cluster_separation() {
    // 28 rows at +1e308 interleaved with 28 rows at -1e308.
    let n_per_cluster = 28usize;
    let n_rows = n_per_cluster * 2;
    let mut data = Vec::with_capacity(n_rows * 2);
    for i in 0..n_rows {
        let v = if i % 2 == 0 { 1e308 } else { -1e308 };
        data.push(v);
        data.push(v);
    }

    let layout = hierarchical_cluster(
        &data,
        n_rows,
        2,
        DistanceMetric::Euclidean,
        LinkageMethod::Ward,
    )
    .unwrap();
    assert!(is_bijection(&layout.leaf_order, n_rows));
    assert!(
        layout.max_height.is_finite() && layout.max_height > 1e300,
        "Ward max_height collapsed or overflowed: {}",
        layout.max_height
    );
    // The two clusters must remain cleanly separated into halves.
    let first_parity = layout.leaf_order[0] % 2;
    assert!(
        layout.leaf_order[..n_per_cluster]
            .iter()
            .all(|&idx| idx % 2 == first_parity)
    );
    assert!(
        layout.leaf_order[n_per_cluster..]
            .iter()
            .all(|&idx| idx % 2 == 1 - first_parity)
    );

    // apply_dendrogram must keep xlim/ylim finite even when max_height == f64::MAX.
    let extreme_layout = DendrogramLayout {
        leaf_order: vec![0, 1],
        segments: vec![([0.0, 0.0, 1.0, 1.0], [0.0, f64::MAX, f64::MAX, 0.0])],
        max_height: f64::MAX,
    };
    let theme = Theme::ultraplot();
    for orient in [
        DendrogramOrientation::Top,
        DendrogramOrientation::Bottom,
        DendrogramOrientation::Left,
        DendrogramOrientation::Right,
    ] {
        let mut ax = test_axes();
        apply_dendrogram(&mut ax, &extreme_layout, orient, None, 1.0, &theme);
        let (x0, x1) = ax.config.xlim.unwrap();
        let (y0, y1) = ax.config.ylim.unwrap();
        assert!(
            x0.is_finite() && x1.is_finite(),
            "{orient:?}: xlim=({x0}, {x1})"
        );
        assert!(
            y0.is_finite() && y1.is_finite(),
            "{orient:?}: ylim=({y0}, {y1})"
        );
        assert_eq!(ax.series.len(), 1);
    }
}

#[test]
fn small_scale_ward_and_distances_do_not_underflow() {
    // Scale analytical Ward test points by 1e-200 (< 1e-154 where squaring underflows to 0.0).
    let s = 1e-200_f64;
    let data = [0.0, 2.0 * s, 4.0 * s, 10.0 * s];

    let pdist = pairwise_distances(&data, 4, 1, DistanceMetric::Euclidean).unwrap();
    assert!((pdist[1] - 2.0 * s).abs() <= 1e-212);
    assert!((pdist[3] - 10.0 * s).abs() <= 1e-211);

    let ward =
        compute_linkage(&data, 4, 1, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap();
    assert_eq!(ward.len(), 3);
    assert!((ward[0].distance - 2.0 * s).abs() <= 1e-212);
    assert!((ward[1].distance - 12.0_f64.sqrt() * s).abs() <= 1e-211);
    assert!((ward[2].distance - 96.0_f64.sqrt() * s).abs() <= 1e-211);

    // Anti-correlated and orthogonal ~1e-16 and ~1e-200 vectors must NOT collapse to 0.0.
    for scale in [1e-16_f64, 1e-200_f64] {
        let u = [scale, -scale];
        let v_anti = [-scale, scale];
        let d_corr = row_distance(&u, &v_anti, DistanceMetric::Correlation).unwrap();
        assert!(
            (d_corr - 2.0).abs() < 1e-12,
            "Correlation collapsed at scale {scale:e}: got {d_corr}"
        );

        let c1 = [scale, 0.0];
        let c2 = [0.0, scale];
        let c3 = [-scale, 0.0];
        let d_cos_orth = row_distance(&c1, &c2, DistanceMetric::Cosine).unwrap();
        let d_cos_anti = row_distance(&c1, &c3, DistanceMetric::Cosine).unwrap();
        assert!(
            (d_cos_orth - 1.0).abs() < 1e-12,
            "Cosine orthogonal collapsed at scale {scale:e}: got {d_cos_orth}"
        );
        assert!(
            (d_cos_anti - 2.0).abs() < 1e-12,
            "Cosine anti-parallel collapsed at scale {scale:e}: got {d_cos_anti}"
        );
    }
}

#[test]
fn ward_rejects_non_euclidean_metrics() {
    let data = [1.0, 2.0, 3.0, 4.0];
    for metric in [
        DistanceMetric::Correlation,
        DistanceMetric::Cosine,
        DistanceMetric::Manhattan,
    ] {
        assert!(matches!(
            compute_linkage(&data, 2, 2, metric, LinkageMethod::Ward),
            Err(CoreError::InvalidSpec(_))
        ));
        assert!(matches!(
            hierarchical_cluster(&data, 2, 2, metric, LinkageMethod::Ward),
            Err(CoreError::InvalidSpec(_))
        ));
        // Also rejected for singleton/empty matrices.
        assert!(matches!(
            hierarchical_cluster(&[1.0], 1, 1, metric, LinkageMethod::Ward),
            Err(CoreError::InvalidSpec(_))
        ));
    }
}

#[test]
fn correlation_mean_and_average_linkage_avoid_overflow() {
    // Identical extreme constant rows [1e308, 1e308] must give correlation distance 0.0, not 1.0.
    let extreme_const = [1e308, 1e308];
    assert_eq!(
        row_distance(&extreme_const, &extreme_const, DistanceMetric::Correlation),
        Some(0.0)
    );
    // Anti-correlated extreme rows must give correlation distance 2.0.
    let a = [1e308, -1e308];
    let b = [-1e308, 1e308];
    let d_anti = row_distance(&a, &b, DistanceMetric::Correlation).unwrap();
    assert!((d_anti - 2.0).abs() < 1e-12);

    // Average linkage must not overflow (na * d_ac + nb * d_bc) before dividing by (na + nb).
    let d_avg = lance_williams(LinkageMethod::Average, 1e308, 1e308, 0.0, 100, 100, 1);
    assert!(d_avg.is_finite());
    assert!((d_avg - 1e308).abs() / 1e308 < 1e-12);

    let d_avg_mixed = lance_williams(LinkageMethod::Average, 2e307, 6e307, 0.0, 1000, 3000, 1);
    assert!(d_avg_mixed.is_finite());
    assert!((d_avg_mixed - 5e307).abs() / 5e307 < 1e-12);
}
