use super::*;
use crate::spec::{AxesSpec, FigureSpec, GridCell, SeriesSpec};
use plotato_style::Theme;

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

#[test]
fn beeswarm_offsets_are_deterministic_bounded_and_collision_free() {
    // Identical values must fan out symmetrically without overlapping
    let tied = [2.5; 9];
    let off1 = compute_beeswarm_offsets(&tied, 0.8, 0.03);
    let off2 = compute_beeswarm_offsets(&tied, 0.8, 0.03);
    assert_eq!(off1, off2, "beeswarm offsets must be deterministic");
    assert_eq!(off1.len(), tied.len());

    for &o in &off1 {
        assert!(o.is_finite());
        assert!(o.abs() <= 0.4 + 1e-12, "offset {o} exceeded half_width 0.4");
    }

    let min_sep = 2.0 * 0.03;
    for i in 0..off1.len() {
        for j in (i + 1)..off1.len() {
            assert!(
                (off1[i] - off1[j]).abs() >= min_sep - 1e-4,
                "points {i} and {j} overlap: {} vs {}",
                off1[i],
                off1[j]
            );
        }
    }
}

#[test]
fn beeswarm_offsets_preserve_input_order_and_handle_non_finite() {
    let vals = [10.0, f64::NAN, 0.0, 0.0, 5.0, f64::INFINITY, 0.0];
    let offs = compute_beeswarm_offsets(&vals, 0.72, 0.04);
    assert_eq!(offs.len(), vals.len());
    assert_eq!(offs[1], 0.0);
    assert_eq!(offs[5], 0.0);
    // Isolated values (5.0 and 10.0) sit at the center line
    assert_eq!(offs[0], 0.0);
    assert_eq!(offs[4], 0.0);
    // The three zeros (indices 2, 3, 6) spread apart
    assert!((offs[2] - offs[3]).abs() > 0.05);
    assert!((offs[2] - offs[6]).abs() > 0.05);
    assert!((offs[3] - offs[6]).abs() > 0.05);
}

#[test]
fn beeswarm_3000_points_zero_overlap_and_deterministic() {
    // Deterministic pseudo-Gaussian values (3,000 points) via Box-Muller on SplitMix64.
    let mut st = 0x1234_5678_9abc_def0_u64;
    let mut vals = Vec::with_capacity(3000);
    while vals.len() < 3000 {
        let u1 = ((splitmix64_next(&mut st) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = (splitmix64_next(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        vals.push(r * theta.cos());
        if vals.len() < 3000 {
            vals.push(r * theta.sin());
        }
    }

    let half_w = 0.4;
    let rx = 0.008;
    let ry = 0.05;
    let offs = compute_beeswarm_offsets_elliptical(&vals, half_w, rx, ry, 42);
    let offs2 = compute_beeswarm_offsets_elliptical(&vals, half_w, rx, ry, 42);
    assert_eq!(offs, offs2, "3,000-point beeswarm must be deterministic");
    assert_eq!(offs.len(), 3000);
    for &o in &offs {
        assert!(o.is_finite());
        assert!(o.abs() <= half_w + 1e-12);
    }

    // Verify zero overlapping pairs across all 3,000 points via sorted y-window sweep.
    let mut order: Vec<usize> = (0..vals.len()).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    for a_pos in 0..order.len() {
        let ia = order[a_pos];
        for &ib in &order[(a_pos + 1)..] {
            let dy = (vals[ib] - vals[ia]) / ry;
            if dy >= 1.0 {
                break;
            }
            let dx = (offs[ib] - offs[ia]) / rx;
            let d2 = dx * dx + dy * dy;
            assert!(
                d2 >= 1.0 - 1e-6,
                "overlapping pair ({ia}, {ib}): d2={d2:.9} < 1-1e-6"
            );
        }
    }
}

#[test]
fn beeswarm_spatial_buckets_match_quadratic_reference_exactly() {
    fn reference_beeswarm(
        values: &[f64],
        half_w: f64,
        rx_eff: f64,
        ry_eff: f64,
        seed: u64,
    ) -> Vec<f64> {
        let mut offsets = vec![0.0_f64; values.len()];
        let mut finite: Vec<(usize, f64)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .collect();
        finite.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut placed_val: Vec<f64> = Vec::with_capacity(finite.len());
        let mut placed_off: Vec<f64> = Vec::with_capacity(finite.len());
        let mut cands: Vec<f64> = Vec::new();
        let mut rng_state = seed ^ 0xa076_1d64_78bd_642f;
        let mut win_start = 0usize;

        for &(orig_idx, vi) in &finite {
            while win_start < placed_val.len() && (vi - placed_val[win_start]).abs() >= ry_eff {
                win_start += 1;
            }
            let best = if win_start == placed_val.len() {
                0.0
            } else {
                cands.clear();
                cands.push(0.0);
                for j in win_start..placed_val.len() {
                    let dv = (vi - placed_val[j]).abs();
                    let dy_norm = dv / ry_eff;
                    let rem = (1.0 - dy_norm * dy_norm).max(0.0).sqrt() * (rx_eff * 1.02);
                    let oj = placed_off[j];
                    cands.push(oj + rem);
                    cands.push(oj - rem);
                }
                let side_pref = if (splitmix64_next(&mut rng_state) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                cands.sort_by(|a, b| {
                    a.abs().total_cmp(&b.abs()).then_with(|| {
                        let pa = if *a * side_pref >= 0.0 { 0u8 } else { 1u8 };
                        let pb = if *b * side_pref >= 0.0 { 0u8 } else { 1u8 };
                        pa.cmp(&pb).then_with(|| a.total_cmp(b))
                    })
                });
                let mut chosen: Option<f64> = None;
                for &c in &cands {
                    if c.abs() > half_w {
                        continue;
                    }
                    let mut ok = true;
                    for j in win_start..placed_val.len() {
                        let dx = (c - placed_off[j]) / rx_eff;
                        let dy = (vi - placed_val[j]) / ry_eff;
                        if dx * dx + dy * dy < 1.0 - 1e-6 {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        chosen = Some(c);
                        break;
                    }
                }
                chosen.unwrap_or_else(|| {
                    const GRID_N: usize = 25;
                    let mut best_c = 0.0;
                    let mut best_min_d2 = f64::NEG_INFINITY;
                    for k in 0..GRID_N {
                        let frac = k as f64 / (GRID_N - 1) as f64;
                        let c = -half_w + frac * (2.0 * half_w);
                        let mut min_d2 = f64::INFINITY;
                        for j in win_start..placed_val.len() {
                            let dx = (c - placed_off[j]) / rx_eff;
                            let dy = (vi - placed_val[j]) / ry_eff;
                            let d2 = dx * dx + dy * dy;
                            if d2 < min_d2 {
                                min_d2 = d2;
                            }
                        }
                        if min_d2 > best_min_d2 {
                            best_min_d2 = min_d2;
                            best_c = c;
                        }
                    }
                    best_c
                })
            };
            placed_val.push(vi);
            placed_off.push(best);
            offsets[orig_idx] = best;
        }
        offsets
    }

    // Mixed fixture: tied cluster + pseudo-Gaussian + outliers + NaN/Inf
    let mut st = 0xfeed_face_cafe_beef_u64;
    let mut vals = vec![0.0; 25];
    for _ in 0..220 {
        let u1 = ((splitmix64_next(&mut st) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = (splitmix64_next(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
        vals.push((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos());
    }
    vals.extend([f64::NAN, 5.0, -5.0, f64::INFINITY, 0.0]);

    for &(half_w, rx, ry, seed) in &[
        (0.4, 0.02, 0.12, 0u64),
        (0.36, 0.06, 0.35, 7u64),
        (0.5, 0.015, 0.08, 99u64),
    ] {
        let got = compute_beeswarm_offsets_elliptical(&vals, half_w, rx, ry, seed);
        let expected = reference_beeswarm(&vals, half_w, rx, ry, seed);
        assert_eq!(
            got, expected,
            "spatial-bucket beeswarm diverged from reference for half_w={half_w}, rx={rx}, ry={ry}, seed={seed}"
        );
    }
}

#[test]
fn apply_beeswarm_emits_scatter_series_and_category_ticks() {
    let mut fig = FigureSpec::subplots(1, 1);
    let g0 = [1.0, 1.02, 1.05, 1.1, 1.12, 1.5, 2.0];
    let g1 = [2.0, 2.01, 2.02, 2.1, 2.5, 2.8];
    let groups: [(&str, &[f64]); 2] = [("Control", &g0), ("Treatment", &g1)];

    apply_beeswarm(&mut fig.axes[0], &groups, &BeeswarmConfig::default());
    fig.validate().expect("valid figure spec");

    let ax = &fig.axes[0];
    assert_eq!(ax.series.len(), 2);
    assert_eq!(ax.config.xticks, Some(vec![0.0, 1.0]));
    assert_eq!(
        ax.config.xticklabels,
        Some(vec!["Control".to_string(), "Treatment".to_string()])
    );
    match &ax.series[0] {
        SeriesSpec::Scatter {
            x, y, label, color, ..
        } => {
            assert_eq!(x.len(), g0.len());
            assert_eq!(y.len(), g0.len());
            assert_eq!(label.as_deref(), Some("Control"));
            assert_ne!(
                *color,
                match &ax.series[1] {
                    SeriesSpec::Scatter { color, .. } => *color,
                    _ => unreachable!(),
                }
            );
        }
        other => panic!("expected Scatter, got {other:?}"),
    }
}

#[test]
fn dodged_positions_are_symmetric_around_category_centers() {
    let pos = compute_dodged_positions(3, 2, 0.8);
    assert_eq!(pos.len(), 2);
    assert_eq!(pos[0].len(), 3);
    assert_eq!(pos[1].len(), 3);

    for c in 0..3 {
        let mid = 0.5 * (pos[0][c] + pos[1][c]);
        assert!((mid - c as f64).abs() < 1e-12);
        assert!((pos[1][c] - pos[0][c] - 0.4).abs() < 1e-12);
    }

    assert!(compute_dodged_positions(0, 2, 0.8).is_empty());
    assert!(compute_dodged_positions(3, 0, 0.8).is_empty());
}

#[test]
fn apply_grouped_boxplot_emits_dodged_series_and_handles_sparse_cells() {
    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.effective_theme();
    let cats = ["Alpha", "Beta", "Gamma"];

    let h0_c0 = [1.0, 1.5, 2.0, 2.5, 3.0];
    let h0_c1 = [2.0, 2.5, 3.0, 3.5, 4.0];
    let h0_c2: [f64; 0] = [];
    let h1_c0 = [1.2, 1.8, 2.4, 2.9, 3.6];
    let h1_c1 = [2.2, 2.8, 3.4, 3.9, 4.6];
    let h1_c2 = [3.0, 3.5, 4.0, 4.5, 5.0];

    let h0_slices: [&[f64]; 3] = [&h0_c0, &h0_c1, &h0_c2];
    let h1_slices: [&[f64]; 3] = [&h1_c0, &h1_c1, &h1_c2];
    let hue_groups: [(&str, &[&[f64]]); 2] = [("Pre", &h0_slices), ("Post", &h1_slices)];

    let layout = apply_grouped_boxplot(
        &mut fig.axes[0],
        &cats,
        &hue_groups,
        &GroupedBoxConfig::default(),
        &theme,
    );
    fig.validate().expect("valid figure spec");

    let ax = &fig.axes[0];
    assert_eq!(ax.series.len(), 2);
    assert_eq!(ax.config.xticks, Some(vec![0.0, 1.0, 2.0]));
    assert_eq!(
        ax.config.xticklabels,
        Some(vec![
            "Alpha".to_string(),
            "Beta".to_string(),
            "Gamma".to_string()
        ])
    );

    match &ax.series[0] {
        SeriesSpec::BoxPlot {
            groups,
            positions,
            width,
            label,
            ..
        } => {
            // Sparse cell at index 2 was skipped
            assert_eq!(groups.len(), 2);
            assert_eq!(positions.len(), 2);
            assert!((positions[0] - layout.positions[0][0]).abs() < 1e-12);
            assert!((positions[1] - layout.positions[0][1]).abs() < 1e-12);
            assert!((*width - layout.item_width).abs() < 1e-12);
            assert_eq!(label.as_deref(), Some("Pre"));
        }
        other => panic!("expected BoxPlot, got {other:?}"),
    }

    match &ax.series[1] {
        SeriesSpec::BoxPlot {
            groups,
            positions,
            label,
            ..
        } => {
            assert_eq!(groups.len(), 3);
            assert_eq!(positions.len(), 3);
            assert_eq!(label.as_deref(), Some("Post"));
        }
        other => panic!("expected BoxPlot, got {other:?}"),
    }
}

#[test]
fn apply_grouped_violin_horizontal_sets_yticks_and_emits_violins() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let cats = ["Low", "High"];
    let s00 = [0.8, 1.0, 1.1, 1.3, 1.5, 1.8];
    let s01 = [1.8, 2.0, 2.2, 2.4, 2.6, 2.9];
    let s10 = [1.2, 1.4, 1.5, 1.7, 2.0, 2.2];
    let s11 = [2.3, 2.5, 2.8, 3.0, 3.2, 3.5];
    let h0: [&[f64]; 2] = [&s00, &s01];
    let h1: [&[f64]; 2] = [&s10, &s11];
    let cfg = GroupedViolinConfig {
        horizontal: true,
        ..GroupedViolinConfig::default()
    };

    let layout = apply_grouped_violin(
        &mut ax,
        &cats,
        &[("Model A", &h0), ("Model B", &h1)],
        &cfg,
        &theme,
    );
    ax.validate().expect("valid axes");

    assert_eq!(ax.series.len(), 2);
    assert_eq!(ax.config.yticks, Some(vec![0.0, 1.0]));
    assert_eq!(
        ax.config.yticklabels,
        Some(vec!["Low".to_string(), "High".to_string()])
    );
    assert!(matches!(
        &ax.series[0],
        SeriesSpec::ViolinPlot {
            horizontal: true,
            width,
            label: Some(lbl),
            ..
        } if (*width - layout.item_width).abs() < 1e-12 && lbl == "Model A"
    ));
}
