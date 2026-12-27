use super::*;

#[test]
fn orientation_top_left_and_bottom_right_exact() {
    let cfg = DatashadeConfig {
        nx: 10,
        ny: 8,
        x_range: Some((0.0, 10.0)),
        y_range: Some((0.0, 8.0)),
        ..DatashadeConfig::default()
    };
    let x = [0.0, 10.0];
    let y = [8.0, 0.0];
    let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
    assert_eq!(grid.total_binned, 2);
    assert_eq!(
        grid.counts[0], 1,
        "(x_min, y_max) must land in row 0, col 0"
    );
    assert_eq!(
        grid.counts[(cfg.ny - 1) * cfg.nx + (cfg.nx - 1)],
        1,
        "(x_max, y_min) must land in bottom-right"
    );
    assert_eq!(grid.counts.iter().sum::<u64>(), grid.total_binned);
}

#[test]
fn count_conservation_and_nan_inf_exclusion() {
    let cfg = DatashadeConfig {
        nx: 20,
        ny: 20,
        x_range: Some((0.0, 10.0)),
        y_range: Some((0.0, 10.0)),
        ..DatashadeConfig::default()
    };
    let x = [0.0, 5.0, 10.0, f64::NAN, f64::INFINITY, -1.0, 11.0, 2.5];
    let y = [0.0, 5.0, 10.0, 5.0, 5.0, 5.0, 5.0, f64::NEG_INFINITY];
    let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
    assert_eq!(grid.total_binned, 3);
    assert_eq!(grid.counts.iter().sum::<u64>(), 3);
}

#[test]
fn welford_std_accurate_on_large_offset() {
    let cfg = DatashadeConfig {
        nx: 4,
        ny: 4,
        x_range: Some((0.0, 1.0)),
        y_range: Some((0.0, 1.0)),
        agg: DatashadeAgg::Std,
        ..DatashadeConfig::default()
    };
    let x = [0.5, 0.5, 0.5];
    let y = [0.5, 0.5, 0.5];
    let v = [1e9, 1e9 + 1.0, 1e9 + 2.0];
    let grid = aggregate_points(&x, &y, Some(&v), &cfg).unwrap();
    let expected = (2.0_f64 / 3.0).sqrt();
    let got = grid.values.iter().copied().find(|z| z.is_finite()).unwrap();
    assert!(
        (got - expected).abs() < 1e-12,
        "Welford std lost precision: got {got}, expected {expected}"
    );
}

#[test]
fn all_aggs_satisfy_ordering_and_validation() {
    let x = [0.5, 0.5, 0.5, 0.5];
    let y = [0.5, 0.5, 0.5, 0.5];
    let v = [2.0, 4.0, 6.0, 8.0];
    let base = DatashadeConfig {
        nx: 4,
        ny: 4,
        x_range: Some((0.0, 1.0)),
        y_range: Some((0.0, 1.0)),
        ..DatashadeConfig::default()
    };

    for agg in [
        DatashadeAgg::Sum,
        DatashadeAgg::Mean,
        DatashadeAgg::Min,
        DatashadeAgg::Max,
        DatashadeAgg::Std,
    ] {
        let mut c = base.clone();
        c.agg = agg;
        assert!(aggregate_points(&x, &y, None, &c).is_err());
    }

    let get_cell = |agg: DatashadeAgg| -> f64 {
        let mut c = base.clone();
        c.agg = agg;
        let g = aggregate_points(&x, &y, Some(&v), &c).unwrap();
        g.values.into_iter().find(|z| z.is_finite()).unwrap()
    };

    assert_eq!(get_cell(DatashadeAgg::Count), 4.0);
    assert_eq!(get_cell(DatashadeAgg::Sum), 20.0);
    assert_eq!(get_cell(DatashadeAgg::Mean), 5.0);
    assert_eq!(get_cell(DatashadeAgg::Min), 2.0);
    assert_eq!(get_cell(DatashadeAgg::Max), 8.0);
    assert_eq!(get_cell(DatashadeAgg::Any), 1.0);
    assert!((get_cell(DatashadeAgg::Std) - 5.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn line_aggregation_breaks_on_nan_clips_offscreen_and_dedups_vertices() {
    let cfg = DatashadeConfig {
        nx: 100,
        ny: 10,
        x_range: Some((0.0, 100.0)),
        y_range: Some((0.0, 10.0)),
        ..DatashadeConfig::default()
    };
    let x = [0.0, 10.0, 20.0, f64::NAN, 80.0, 100.0];
    let y = [5.0, 5.0, 5.0, f64::NAN, 5.0, 5.0];
    let grid = aggregate_lines(&x, &y, None, &cfg).unwrap();

    for r in 0..cfg.ny {
        for c in 30..70 {
            assert_eq!(
                grid.counts[r * cfg.nx + c],
                0,
                "NaN gap must not be bridged at (r={r}, c={c})"
            );
        }
    }
    let max_hit = grid.counts.iter().copied().max().unwrap();
    assert_eq!(
        max_hit, 1,
        "shared polyline vertex must not be double-counted"
    );

    let x_huge = [-1e12, 1e12];
    let y_huge = [5.0, 5.0];
    let grid_huge = aggregate_lines(&x_huge, &y_huge, None, &cfg).unwrap();
    assert_eq!(grid_huge.total_binned, cfg.nx as u64);
}

#[test]
fn categorical_quadrants_transparent_empty_and_alpha_weighting() {
    let cfg = DatashadeConfig {
        nx: 20,
        ny: 20,
        x_range: Some((0.0, 10.0)),
        y_range: Some((0.0, 10.0)),
        ..DatashadeConfig::default()
    };
    let x = [1.0, 9.0];
    let y = [9.0, 1.0];
    let cats = [0u32, 1u32];
    let colors = [[255, 0, 0, 255], [0, 0, 255, 255]];
    let shaded = aggregate_categorical_points(&x, &y, &cats, &colors, &cfg).unwrap();
    assert_eq!(shaded.total_binned, 2);

    let mid = (10 * cfg.nx + 10) * 4;
    assert_eq!(&shaded.rgba[mid..mid + 4], &[0, 0, 0, 0]);

    // Transparent blue category must NOT tint opaque red!
    let cfg1 = DatashadeConfig {
        nx: 1,
        ny: 1,
        x_range: Some((0.0, 1.0)),
        y_range: Some((0.0, 1.0)),
        ..DatashadeConfig::default()
    };
    let mixed = aggregate_categorical_points(
        &[0.5, 0.5],
        &[0.5, 0.5],
        &[0, 1],
        &[[255, 0, 0, 255], [0, 0, 255, 0]],
        &cfg1,
    )
    .unwrap();
    assert_eq!(&mixed.rgba[..3], &[255, 0, 0]);

    // Out-of-view invalid category index must still be rejected upfront.
    assert!(
        aggregate_categorical_points(&[5.0], &[0.5], &[8], &colors, &cfg1).is_err(),
        "out-of-range category index must be rejected even when out of bounds"
    );
}

#[test]
fn logit_open_domain_excludes_boundary_and_outside_points() {
    let cfg = DatashadeConfig {
        nx: 5,
        ny: 1,
        x_range: None,
        y_range: Some((0.0, 1.0)),
        xscale: ScaleKind::Logit,
        ..DatashadeConfig::default()
    };
    let g = aggregate_points(&[-1.0, 0.0, 0.1, 0.5, 0.9, 1.0, 2.0], &[0.5; 7], None, &cfg).unwrap();
    assert_eq!(g.total_binned, 3);
    assert_eq!(g.x_bounds, (0.1, 0.9));
    assert_eq!(g.counts, vec![1, 0, 1, 0, 1]);
}

#[test]
fn tiny_nonzero_span_and_invalid_gamma_handled_cleanly() {
    let cfg = DatashadeConfig {
        nx: 2,
        ny: 1,
        x_range: Some((0.0, 1.0)),
        y_range: Some((0.0, 1.0)),
        agg: DatashadeAgg::Mean,
        how: DatashadeHow::Linear,
        ..DatashadeConfig::default()
    };
    let g = aggregate_points(&[0.0, 1.0], &[0.0, 0.0], Some(&[0.0, 1e-18]), &cfg).unwrap();
    let cmap = Colormap::by_name("viridis").unwrap();
    let shaded = shade_grid_with_options(&g, &cmap, &cfg);
    assert_eq!(shaded.rgba[3], 38);
    assert_eq!(shaded.rgba[7], 255);

    // Raw shade_grid with invalid Power(-1.0) degrades safely to monotonic linear (no inversion)
    let bad_raw = shade_grid(&g, &cmap, DatashadeHow::Power(-1.0), 0, false, 1.0);
    assert_eq!(bad_raw.rgba[3], 38);
    assert_eq!(bad_raw.rgba[7], 255);

    // try_shade_grid rejects invalid Power(-1.0) explicitly
    let mut bad_cfg = cfg.clone();
    bad_cfg.how = DatashadeHow::Power(-1.0);
    assert!(try_shade_grid(&g, &cmap, &bad_cfg).is_err());
}

#[test]
fn spread_and_dynspread_dilate_isolated_point() {
    let cfg_none = DatashadeConfig {
        nx: 30,
        ny: 30,
        x_range: Some((0.0, 10.0)),
        y_range: Some((0.0, 10.0)),
        spread_px: 0,
        dynspread: false,
        ..DatashadeConfig::default()
    };
    let x = [5.0];
    let y = [5.0];
    let cmap = Colormap::by_name("viridis").unwrap();
    let grid = aggregate_points(&x, &y, None, &cfg_none).unwrap();

    let s0 = shade_grid(&grid, &cmap, DatashadeHow::EqHist, 0, false, 1.0);
    let s_fixed = shade_grid(&grid, &cmap, DatashadeHow::EqHist, 2, false, 1.0);
    let s_dyn = shade_grid(&grid, &cmap, DatashadeHow::EqHist, 0, true, 1.0);

    let nonzero = |buf: &[u8]| buf.chunks_exact(4).filter(|p| p[3] > 0).count();
    assert_eq!(nonzero(&s0.rgba), 1);
    assert!(nonzero(&s_fixed.rgba) >= 13);
    assert!(nonzero(&s_dyn.rgba) > 1);
}

#[test]
fn eq_hist_and_all_transfer_functions_monotonic() {
    let x: Vec<f64> = (0..100)
        .flat_map(|k| std::iter::repeat_n(k as f64, k + 1))
        .collect();
    let y = vec![5.0; x.len()];
    let cfg = DatashadeConfig {
        nx: 100,
        ny: 10,
        x_range: Some((0.0, 100.0)),
        y_range: Some((0.0, 10.0)),
        ..DatashadeConfig::default()
    };
    let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
    for how in [
        DatashadeHow::EqHist,
        DatashadeHow::Log,
        DatashadeHow::Cbrt,
        DatashadeHow::Linear,
        DatashadeHow::Power(0.5),
    ] {
        let norm = compute_transfer(&grid.values, &grid.counts, grid.vmin, grid.vmax, how).norm;
        let mut prev = -1.0_f32;
        let mid_row = 4;
        for c in 0..cfg.nx {
            let t = norm[mid_row * cfg.nx + c];
            if t.is_finite() {
                assert!(
                    t >= prev - 1e-6,
                    "{how:?} transfer was not monotonic: {t} < {prev} at col {c}"
                );
                prev = t;
            }
        }
    }
}

#[test]
fn log_scale_binning_aligns_decades() {
    let cfg = DatashadeConfig {
        nx: 30,
        ny: 10,
        x_range: Some((1.0, 1000.0)),
        y_range: Some((0.0, 10.0)),
        xscale: ScaleKind::Log { base: 10.0 },
        ..DatashadeConfig::default()
    };
    let x = [1.0, 10.0, 100.0, 1000.0];
    let y = [5.0, 5.0, 5.0, 5.0];
    let grid = aggregate_points(&x, &y, None, &cfg).unwrap();
    assert_eq!(grid.total_binned, 4);
    let hit_cols: Vec<usize> = (0..cfg.nx)
        .filter(|&c| (0..cfg.ny).any(|r| grid.counts[r * cfg.nx + c] > 0))
        .collect();
    assert_eq!(hit_cols, vec![0, 10, 20, 29]);
}

#[test]
fn multiplicative_log_skewed_eqhist_257_cats_and_bounded_lut_reuse() {
    let cmap = Colormap::by_name("viridis").unwrap();

    // Multiplicative log transfer matches geometric midpoint for [100, 1000, 10000] and [1, 10, 100]
    let cfg_log = DatashadeConfig {
        nx: 3,
        ny: 1,
        x_range: Some((0.0, 1.0)),
        y_range: Some((0.0, 1.0)),
        agg: DatashadeAgg::Mean,
        how: DatashadeHow::Log,
        min_alpha: 1.0,
        ..DatashadeConfig::default()
    };
    let g1 = aggregate_points(
        &[0.0, 0.5, 1.0],
        &[0.5; 3],
        Some(&[1.0, 10.0, 100.0]),
        &cfg_log,
    )
    .unwrap();
    let g2 = aggregate_points(
        &[0.0, 0.5, 1.0],
        &[0.5; 3],
        Some(&[100.0, 1000.0, 10000.0]),
        &cfg_log,
    )
    .unwrap();
    let s1 = shade_grid_with_options(&g1, &cmap, &cfg_log);
    let s2 = shade_grid_with_options(&g2, &cmap, &cfg_log);
    assert_eq!(&s1.rgba[4..8], &s2.rgba[4..8]);
    assert_eq!(&s1.rgba[4..7], &[32, 144, 140]);
    assert!(s1.colorbar_log_scale && s1.colorbar_lut.is_none());

    // Extreme skew EqHist [1, 2, 10000] uses log-spaced colorbar LUT so count 2 resolves accurately
    let mut x_skew = Vec::with_capacity(10003);
    x_skew.push(0.15);
    x_skew.extend_from_slice(&[0.5, 0.5]);
    x_skew.extend(std::iter::repeat_n(0.85, 10000));
    let y_skew = vec![0.5; x_skew.len()];
    let cfg_skew = DatashadeConfig {
        nx: 3,
        ny: 1,
        x_range: Some((0.0, 1.0)),
        y_range: Some((0.0, 1.0)),
        min_alpha: 1.0,
        ..DatashadeConfig::default()
    };
    let g_skew = aggregate_points(&x_skew, &y_skew, None, &cfg_skew).unwrap();
    let s_skew = shade_grid_with_options(&g_skew, &cmap, &cfg_skew);
    assert!(s_skew.colorbar_log_scale);
    let lut = s_skew.colorbar_lut.as_ref().unwrap();
    let u_2 = 2.0_f64.ln() / 10000.0_f64.ln();
    let idx_2 = (u_2 * 255.0).round() as usize;
    assert!(
        idx_2 >= 15,
        "log-spaced LUT index for count=2 must not collapse to 0"
    );
    for ch in 0..3 {
        let diff = (lut[idx_2][ch] as i32 - s_skew.rgba[4 + ch] as i32).abs();
        assert!(
            diff <= 3,
            "log-spaced LUT at count=2 drifted on ch {ch}: {:?} vs {:?}",
            &lut[idx_2][..3],
            &s_skew.rgba[4..7]
        );
    }

    // 257-category palette preserves the final blue stop in the LUT
    let mut pal = vec![[255, 0, 0, 255]; 256];
    pal.push([0, 0, 255, 255]);
    let lut_cat = build_categorical_colorbar_lut(&pal).unwrap();
    assert_eq!(lut_cat.len(), 257);
    assert_eq!(lut_cat[256], [0, 0, 255, 255]);

    // 100 in-place refreshes reuse a single custom_colormaps key
    let mut spec = FigureSpec::subplots(1, 1);
    let cfg_r = DatashadeConfig {
        nx: 3,
        ny: 3,
        ..DatashadeConfig::default()
    };
    let r0 = apply_datashade_points_at(
        &mut spec,
        0,
        &[0.0, 0.5, 1.0],
        &[0.0, 0.5, 1.0],
        None,
        &cfg_r,
        None,
    )
    .unwrap();
    for i in 0..100 {
        let mut c = cfg_r.clone();
        c.x_range = Some((0.0, 1.0 + (i % 2) as f64));
        let ri = apply_datashade_points_at(
            &mut spec,
            0,
            &[0.0, 0.5, 1.0],
            &[0.0, 0.5, 1.0],
            None,
            &c,
            Some(r0.series_index),
        )
        .unwrap();
        assert_eq!(ri.cmap, r0.cmap);
    }
    assert_eq!(spec.custom_colormaps.len(), 1);
}

#[test]
fn round3_discrete_categorical_lut_and_recursive_nested_pruning() {
    // Exact 1:1 categorical LUT and discrete sampling across odd/large palette sizes
    for n in [2usize, 3, 129, 256, 257, 300] {
        let pal: Vec<[u8; 4]> = (0..n)
            .map(|i| {
                let h = (i * 0x9E3779) % (1 << 24);
                [
                    ((h >> 16) & 0xFF) as u8,
                    ((h >> 8) & 0xFF) as u8,
                    (h & 0xFF) as u8,
                    255,
                ]
            })
            .collect();
        let lut = build_categorical_colorbar_lut(&pal).unwrap();
        assert_eq!(lut.len(), n);
        let cm = Colormap::from_rgba_lut("__datashade_cat_0_0", lut);
        for (i, &expected) in pal.iter().enumerate() {
            assert_eq!(cm.sample_discrete_bin(i, n, false).to_rgba8(), expected);
        }
    }

    // Recursive pruning protects nested twins, panels, insets, and explicit protected keys
    let mut spec = FigureSpec::subplots(1, 2);
    let cell0 = crate::spec::GridCell {
        row: 0,
        col: 0,
        rowspan: 1,
        colspan: 1,
    };
    let panel_id = spec.next_axes_id();
    let mut panel_ax = crate::spec::AxesSpec::new(panel_id, cell0.clone());
    let inset_id = panel_id + 1;
    let mut inset_ax = crate::spec::AxesSpec::new(inset_id, cell0.clone());
    let twin_id = inset_id + 1;
    let mut twin_ax = crate::spec::AxesSpec::new(twin_id, cell0);

    for (ax, key) in [
        (&mut panel_ax, "__datashade_cbar_panel"),
        (&mut inset_ax, "__datashade_cbar_inset"),
        (&mut twin_ax, "__datashade_cbar_twin"),
    ] {
        spec.custom_colormaps
            .insert(key.to_string(), vec![[255, 0, 0, 255]; 4]);
        ax.series.push(SeriesSpec::GeoRaster {
            values: Vec::new(),
            rgba: Some(vec![255, 0, 0, 255]),
            nrows: 1,
            ncols: 1,
            x_bounds: (0.0, 1.0),
            y_bounds: (0.0, 1.0),
            colormap: key.to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs: None,
            affine: None,
        });
    }
    spec.axes[0].panels.push(crate::spec::PanelSpec {
        side: crate::spec::Side::Right,
        width_pt: 72.0,
        pad_pt: 8.0,
        axes: Box::new(panel_ax),
        share: false,
    });
    spec.axes[0].insets.push(crate::spec::InsetSpec {
        bounds_frac: [0.1, 0.1, 0.5, 0.5],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: plotato_style::Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });
    spec.axes[0].twin_x = Some(Box::new(twin_ax));

    spec.custom_colormaps.insert(
        "__datashade_cbar_queued".to_string(),
        vec![[0, 255, 0, 255]; 4],
    );
    spec.custom_colormaps.insert(
        "__datashade_cbar_stale".to_string(),
        vec![[0, 0, 255, 255]; 4],
    );

    prune_unused_datashade_colormaps_with_protected(
        &mut spec,
        &["__datashade_cbar_queued".to_string()],
    );
    assert!(spec.custom_colormaps.contains_key("__datashade_cbar_panel"));
    assert!(spec.custom_colormaps.contains_key("__datashade_cbar_inset"));
    assert!(spec.custom_colormaps.contains_key("__datashade_cbar_twin"));
    assert!(
        spec.custom_colormaps
            .contains_key("__datashade_cbar_queued")
    );
    assert!(!spec.custom_colormaps.contains_key("__datashade_cbar_stale"));
}

#[test]
fn round5_direct_replace_pruning_and_bad_index_atomicity() {
    for lines in [false, true] {
        let mut fig = FigureSpec::subplots(1, 1);
        let mut cfg = DatashadeConfig {
            nx: 3,
            ny: 1,
            ..Default::default()
        };
        let x = [1.0, 2.0, 2.0];
        let y = [0.5; 3];
        let start = if lines {
            apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap()
        } else {
            apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap()
        };
        for i in 0..100 {
            cfg.x_range = Some(if i % 2 == 0 { (5.0, 6.0) } else { (1.0, 2.0) });
            if lines {
                apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg, Some(start.series_index))
                    .unwrap();
            } else {
                apply_datashade_points_at(
                    &mut fig,
                    0,
                    &x,
                    &y,
                    None,
                    &cfg,
                    Some(start.series_index),
                )
                .unwrap();
            }
        }
        assert_eq!(fig.axes[0].series.len(), 1);
        assert!(fig.custom_colormaps.len() <= 1);
    }

    // Rejected replace_idx leaves FigureSpec and custom_colormaps completely unmodified
    let mut fig = FigureSpec::subplots(1, 1);
    let cfg = DatashadeConfig {
        nx: 3,
        ny: 1,
        ..Default::default()
    };
    let before = fig.to_json().unwrap();
    let err = apply_datashade_points_at(
        &mut fig,
        0,
        &[1.0, 2.0, 2.0],
        &[0.5; 3],
        None,
        &cfg,
        Some(99),
    );
    assert!(err.is_err());
    assert!(fig.custom_colormaps.is_empty());
    assert_eq!(before, fig.to_json().unwrap());
}

#[test]
fn round6_scalar_to_categorical_replacement_uses_cat_prefix_and_prunes_old() {
    let x = [1.0, 2.0, 2.0];
    let y = [0.5; 3];
    let pal = [[255, 0, 0, 255], [0, 0, 255, 255]];
    let cats = [0u32, 1, 1];
    let cfg = DatashadeConfig {
        nx: 3,
        ny: 1,
        ..Default::default()
    };
    for previous in ["fresh", "cat", "point", "line"] {
        let mut fig = FigureSpec::subplots(1, 1);
        let initial = match previous {
            "point" => {
                Some(apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap())
            }
            "line" => {
                Some(apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap())
            }
            "cat" => Some(
                apply_datashade_categorical_at(&mut fig, 0, &x, &y, &cats, &pal, &cfg, None)
                    .unwrap(),
            ),
            _ => None,
        };
        let idx = initial.map(|m| m.series_index);
        let m =
            apply_datashade_categorical_at(&mut fig, 0, &x, &y, &cats, &pal, &cfg, idx).unwrap();
        assert!(
            m.cmap.starts_with("__datashade_cat_"),
            "{previous} -> categorical produced unexpected key {}",
            m.cmap
        );
        assert_eq!(fig.custom_colormaps.len(), 1);
        let cmap = fig.resolve_colormap(&m.cmap).unwrap();
        let colors: Vec<_> = (0..2)
            .map(|i| cmap.sample_discrete_bin(i, 2, false).to_rgba8())
            .collect();
        assert_eq!(colors.as_slice(), pal.as_slice());
    }
}

#[test]
fn round7_suffix_case_aliases_and_self_referencing_linear_replacement() {
    let x = [0.0, 0.4, 0.4, 1.0];
    let y = [0.8, 0.4, 0.4, 0.0];
    let ids = [0u32, 1, 1, 2];
    let pal = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];

    // Suffix & case aliases protect the underlying custom LUT during pruning
    for alias_fn in [
        |k: &str| format!("{k}_r"),
        |k: &str| format!("{k}_s"),
        |k: &str| format!("{k}_r_s"),
        |k: &str| k.to_ascii_uppercase(),
        |k: &str| format!("{}_R_S", k.to_ascii_uppercase()),
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        let cfg = DatashadeConfig {
            nx: 5,
            ny: 4,
            ..Default::default()
        };
        let res = apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg, None).unwrap();
        let alias = alias_fn(&res.cmap);
        fig.axes[0].series.clear();
        prune_unused_datashade_colormaps_with_protected(&mut fig, std::slice::from_ref(&alias));
        assert!(
            fig.custom_colormaps.contains_key(&res.cmap),
            "protected alias {alias} should preserve {}",
            res.cmap
        );
        prune_unused_datashade_colormaps(&mut fig);
        assert!(!fig.custom_colormaps.contains_key(&res.cmap));
    }

    // Replacing a layer with cfg.cmap == previous.cmap and DatashadeHow::Linear preserves it
    for start_kind in ["points", "lines", "cat"] {
        let mut fig = FigureSpec::subplots(1, 1);
        let cfg0 = DatashadeConfig {
            nx: 5,
            ny: 4,
            ..Default::default()
        };
        let prev = match start_kind {
            "points" => apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg0, None).unwrap(),
            "lines" => apply_datashade_lines_at(&mut fig, 0, &x, &y, None, &cfg0, None).unwrap(),
            _ => apply_datashade_categorical_at(&mut fig, 0, &x, &y, &ids, &pal, &cfg0, None)
                .unwrap(),
        };
        let cfg1 = DatashadeConfig {
            nx: 5,
            ny: 4,
            how: DatashadeHow::Linear,
            cmap: prev.cmap.clone(),
            ..Default::default()
        };
        let next =
            apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg1, Some(prev.series_index))
                .unwrap();
        assert_eq!(next.cmap, prev.cmap);
        assert!(fig.resolve_colormap(&next.cmap).is_ok());
        assert!(fig.validate().is_ok());
    }
}

#[test]
fn round8_shared_table_ownership_and_canonical_alias_cleanup() {
    let x = [0.0, 0.4, 0.4, 1.0];
    let y = [0.8, 0.4, 0.4, 0.0];

    // Replacing a borrower layer that shares axes 0's colormap must NOT overwrite axes 0's LUT
    let mut fig = FigureSpec::subplots(1, 2);
    let cfg_src = DatashadeConfig {
        nx: 5,
        ny: 4,
        ..Default::default()
    };
    let source = apply_datashade_points_at(&mut fig, 0, &x, &y, None, &cfg_src, None).unwrap();
    let old_lut = fig.custom_colormaps[&source.cmap].clone();
    let cfg_borrow = DatashadeConfig {
        nx: 5,
        ny: 4,
        how: DatashadeHow::Linear,
        cmap: source.cmap.clone(),
        ..Default::default()
    };
    let borrower = apply_datashade_points_at(&mut fig, 1, &x, &y, None, &cfg_borrow, None).unwrap();
    assert_eq!(borrower.cmap, source.cmap);
    let cfg_magma = DatashadeConfig {
        nx: 5,
        ny: 4,
        cmap: "magma".to_string(),
        ..Default::default()
    };
    let changed = apply_datashade_points_at(
        &mut fig,
        1,
        &x,
        &y,
        None,
        &cfg_magma,
        Some(borrower.series_index),
    )
    .unwrap();
    assert_ne!(changed.cmap, source.cmap);
    assert_eq!(fig.custom_colormaps[&source.cmap], old_lut);

    // Repeated uppercase and reversed alias replacements stay bounded at 1 LUT without manual pruning
    let mut f = FigureSpec::subplots(1, 1);
    let mut src = apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_src, None).unwrap();
    for _ in 0..50 {
        let cfg_up = DatashadeConfig {
            nx: 5,
            ny: 4,
            how: DatashadeHow::Linear,
            cmap: src.cmap.to_ascii_uppercase(),
            ..Default::default()
        };
        apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_up, Some(0)).unwrap();
        let cfg_rev = DatashadeConfig {
            nx: 5,
            ny: 4,
            how: DatashadeHow::Linear,
            cmap: format!("{}_r", src.cmap),
            ..Default::default()
        };
        apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_rev, Some(0)).unwrap();
        let cfg_mag = DatashadeConfig {
            nx: 5,
            ny: 4,
            how: DatashadeHow::Linear,
            cmap: "magma".to_string(),
            ..Default::default()
        };
        apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_mag, Some(0)).unwrap();
        assert!(f.custom_colormaps.is_empty());
        src = apply_datashade_points_at(&mut f, 0, &x, &y, None, &cfg_src, Some(0)).unwrap();
    }
    assert_eq!(f.custom_colormaps.len(), 1);
}

#[test]
fn eqhist_counting_table_is_bit_identical_to_sort_path() {
    use super::shade::{compute_eqhist_counting, compute_eqhist_sort};

    // Deterministic LCG generating diverse skewed & tied count distributions.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state
    };

    for case in 0..8 {
        let n = 4096usize;
        let mut counts = vec![0u64; n];
        let mut values = vec![f64::NAN; n];
        let mut valid_indices = Vec::new();
        let mut min_c = u64::MAX;
        let mut max_c = 0u64;

        for i in 0..n {
            if (next_u64() & 3) == 0 {
                continue;
            }
            let c = match case {
                0 => 1 + (next_u64() % 10),
                1 => 1 + (next_u64() % 10_000),
                2 => 1 + ((next_u64() & 0x3ff) * (next_u64() & 0x3ff)), // up to ~1M <= 2^20
                3 => 42,                                                // constant count
                _ => {
                    let shift = (next_u64() % 19) as u32;
                    1 + (next_u64() % (1u64 << shift))
                }
            };
            counts[i] = c;
            values[i] = c as f64;
            valid_indices.push(i);
            min_c = min_c.min(c);
            max_c = max_c.max(c);
        }

        let mut norm_count = vec![f32::NAN; n];
        let mut norm_sort = vec![f32::NAN; n];
        let knots_count =
            compute_eqhist_counting(&valid_indices, &counts, min_c, max_c, &mut norm_count);
        let knots_sort = compute_eqhist_sort(&valid_indices, &values, &mut norm_sort);

        assert_eq!(knots_count.len(), knots_sort.len(), "case {case}");
        for (kc, ks) in knots_count.iter().zip(knots_sort.iter()) {
            assert_eq!(kc.0.to_bits(), ks.0.to_bits(), "case {case}");
            assert_eq!(kc.1.to_bits(), ks.1.to_bits(), "case {case}");
        }
        for i in 0..n {
            assert_eq!(
                norm_count[i].to_bits(),
                norm_sort[i].to_bits(),
                "bit mismatch at cell {i} in case {case}"
            );
        }
    }
}

#[test]
fn fixed_point_cell_1d_matches_exact_integer_division_and_edges() {
    use super::binner::{Q_COORD_MAX, compute_fixed_point_mul, fixed_point_cell_1d};

    let spans = [1u32, 2, 3, 7, 15, 255, 1024, 65_537, 1_000_000, Q_COORD_MAX];
    let dims = [1u32, 2, 3, 16, 100, 400, 600, 1024, 4096, 8192];

    for &q_span in &spans {
        for &dim in &dims {
            let (shift, m_hi, m_lo) = compute_fixed_point_mul(q_span, dim).unwrap();
            // Sample dense offsets near 0, middle, and upper edge.
            let mut offsets = vec![0u32, q_span];
            for k in 1..=64u32 {
                let d = ((u64::from(k) * u64::from(q_span)) / 65) as u32;
                offsets.push(d);
                if d > 0 {
                    offsets.push(d - 1);
                }
                if d + 1 < q_span {
                    offsets.push(d + 1);
                }
            }
            for d in offsets {
                let got = fixed_point_cell_1d(d, shift, m_hi, m_lo).min(dim - 1);
                let expected = if d == q_span {
                    dim - 1
                } else {
                    ((u128::from(d) * u128::from(dim)) / u128::from(q_span)) as u32
                };
                assert_eq!(
                    got, expected,
                    "mismatch for q_span={q_span}, dim={dim}, d={d}"
                );
            }
        }
    }
    assert!(compute_fixed_point_mul(0, 10).is_none());
    assert!(compute_fixed_point_mul(10, 0).is_none());
}

#[test]
fn order_preserving_f32_encoding_is_strictly_monotone_and_roundtrips() {
    use super::binner::{Q_SENTINEL, decode_order_preserving_f32, encode_order_preserving_f32};

    let sorted_vals = [
        f32::MIN,
        -1e20,
        -100.5,
        -1.0,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0,
        100.5,
        1e20,
        f32::MAX,
    ];
    let mut prev_key = 0u32;
    for &v in &sorted_vals {
        let key = encode_order_preserving_f32(v);
        assert!(
            key > 0 && key < Q_SENTINEL,
            "key out of valid range for {v}"
        );
        assert!(key > prev_key, "non-monotone key at {v}");
        assert_eq!(decode_order_preserving_f32(key), v);
        prev_key = key;
    }
    assert_eq!(
        encode_order_preserving_f32(-0.0),
        encode_order_preserving_f32(0.0)
    );
    assert_eq!(encode_order_preserving_f32(f32::NAN), Q_SENTINEL);
    assert_eq!(encode_order_preserving_f32(f32::INFINITY), Q_SENTINEL);
    assert_eq!(encode_order_preserving_f32(f32::NEG_INFINITY), Q_SENTINEL);
}

#[test]
fn retained_point_cloud_rebin_and_cpu_fallback_parity() {
    use super::binner::{FixedPointJob, PointBinner, RetainedPointCloud};
    use std::sync::Arc;

    struct AlwaysUnsupportedBinner;
    impl PointBinner for AlwaysUnsupportedBinner {
        fn bin(&self, _job: &FixedPointJob<'_>) -> Result<Option<DatashadeGrid>, String> {
            Ok(None)
        }
    }

    let x: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
    let y: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin() * 5.0).collect();
    let v: Vec<f64> = (0..200).map(|i| i as f64 * 0.25).collect();

    let cloud = RetainedPointCloud::new(
        Arc::from(x.as_slice()),
        Arc::from(y.as_slice()),
        Some(Arc::from(v.as_slice())),
        ScaleKind::Linear,
        ScaleKind::Linear,
        DatashadeAgg::Mean,
    )
    .unwrap();

    let cfg = DatashadeConfig {
        nx: 32,
        ny: 24,
        agg: DatashadeAgg::Mean,
        ..DatashadeConfig::default()
    };
    let view = ((2.0, 8.0), (-4.0, 4.0));
    let fallback_grid = cloud
        .rebin(Some(&AlwaysUnsupportedBinner), view, &cfg)
        .unwrap();
    let mut cpu_cfg = cfg.clone();
    cpu_cfg.x_range = Some(view.0);
    cpu_cfg.y_range = Some(view.1);
    let direct_grid = aggregate_points(&x, &y, Some(&v), &cpu_cfg).unwrap();
    assert_eq!(fallback_grid.counts, direct_grid.counts);
    assert_eq!(fallback_grid.total_binned, direct_grid.total_binned);
    for (a, b) in fallback_grid.values.iter().zip(direct_grid.values.iter()) {
        assert_eq!(a.is_nan(), b.is_nan());
        if a.is_finite() {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
