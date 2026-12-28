use super::*;

#[test]
fn fixed_size_uncongested_preserves_exact_margins_and_ratios() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((9.0, 6.0));
    fig.suptitle = Some("Uncongested Fixed Size".to_string());
    fig.grid.width_ratios = vec![2.0, 1.0];
    fig.grid.height_ratios = vec![1.0, 1.5];
    fig.grid.outer_pad_pt = 12.0;
    fig.grid.inner_pad_pt = 14.0;
    for (idx, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Panel {idx}"));
        ax.config.xlabel = Some("Time (s)".to_string());
        ax.config.ylabel = Some("Signal".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 5.0], None));
    }
    fig.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Viridis",
        0.0,
        1.0,
        Some("Intensity"),
    );
    fig.guides.push(make_outer_legend(
        GuideTarget::Figure,
        LegendLocation::OuterBottom,
        &["Series A", "Series B"],
    ));

    let layout = solve_layout(&fig).unwrap();
    assert!((layout.figure_width_pt - 648.0).abs() < 1e-9);
    assert!((layout.figure_height_pt - 432.0).abs() < 1e-9);
    assert_layout_strictly_inside_canvas(&layout);

    // Exact width/height ratios preserved on fast path
    assert!((layout.axes[0].plot_box.width / layout.axes[1].plot_box.width - 2.0).abs() < 1e-6);
    assert!((layout.axes[2].plot_box.height / layout.axes[0].plot_box.height - 1.5).abs() < 1e-6);

    // Outer margins and inter-column padding remain uncompressed (>= 12pt outer, >= 14pt inner)
    assert!(layout.axes[0].plot_box.x > 12.0);
    let col_gap = layout.axes[1].plot_box.x - layout.axes[0].plot_box.right();
    assert!(
        col_gap >= 14.0,
        "expected uncompressed col_gap >= 14, got {col_gap}"
    );
    for i in 0..layout.axes.len() {
        for j in (i + 1)..layout.axes.len() {
            assert!(!rects_overlap(
                layout.axes[i].outer_box,
                layout.axes[j].outer_box
            ));
        }
    }
    assert!(!rects_overlap(
        layout.colorbars[0].bar_rect,
        layout.legends[0].box_rect
    ));
}

#[test]
fn fixed_size_stage1_shrinks_whitespace_before_chrome() {
    // Construct a 1x2 figure with large whitespace padding where shrinking pads alone suffices
    let mut fig_base = FigureSpec::subplots(1, 2);
    fig_base.size_in = Some((3.0, 2.5));
    fig_base.grid.outer_pad_pt = 40.0;
    fig_base.grid.wspace_pt = Some(60.0);
    for ax in &mut fig_base.axes {
        ax.config.ylabel = Some("Y".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));
    }

    let layout = solve_layout(&fig_base).unwrap();
    assert!((layout.figure_width_pt - 216.0).abs() < 1e-9);
    assert!((layout.figure_height_pt - 180.0).abs() < 1e-9);
    assert_layout_strictly_inside_canvas(&layout);

    // Both columns should still have >= 10pt readable width
    for ax in &layout.axes {
        assert!(
            ax.plot_box.width >= 10.0 - 1e-6,
            "expected width >= 10pt, got {}",
            ax.plot_box.width
        );
    }
    assert!(layout.axes[0].plot_box.right() <= layout.axes[1].plot_box.x + 1e-9);
}

#[test]
fn fixed_size_tight_3x3_with_guides_and_labels_no_overflow() {
    let mut fig = FigureSpec::subplots(3, 3);
    fig.size_in = Some((2.5, 2.5)); // 180pt x 180pt — heavily congested for 3x3 + guides
    fig.suptitle = Some("Tight 3x3 Multi-Subplot Grid".to_string());
    fig.grid.left_labels = vec!["R0".into(), "R1".into(), "R2".into()];
    fig.grid.right_labels = vec!["E0".into(), "E1".into(), "E2".into()];
    fig.grid.top_labels = vec!["C0".into(), "C1".into(), "C2".into()];
    fig.grid.bottom_labels = vec!["B0".into(), "B1".into(), "B2".into()];

    for (i, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Ax {i}"));
        ax.config.xlabel = Some("X Value".to_string());
        ax.config.ylabel = Some("Y Value".to_string());
        ax.series
            .push(line_series(vec![0.0, 100.0], vec![-10.0, 10.0], None));
    }

    // Figure-level outer colorbars and legends plus a per-axes outer colorbar
    fig.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Viridis",
        0.0,
        1.0,
        Some("Flux"),
    );
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Left,
        "Fire",
        -1.0,
        1.0,
        Some("Bias"),
    );
    fig.guides.push(make_outer_legend(
        GuideTarget::Figure,
        LegendLocation::OuterBottom,
        &["Run 1", "Run 2", "Run 3"],
    ));
    fig.guides.push(make_outer_legend(
        GuideTarget::Figure,
        LegendLocation::OuterTop,
        &["Obs"],
    ));

    let layout = solve_layout(&fig).unwrap();
    assert!((layout.figure_width_pt - 180.0).abs() < 1e-9);
    assert!((layout.figure_height_pt - 180.0).abs() < 1e-9);
    assert_eq!(layout.axes.len(), 9);
    assert_eq!(layout.colorbars.len(), 2);
    assert_eq!(layout.legends.len(), 2);

    assert_layout_strictly_inside_canvas(&layout);

    // Plot boxes must be strictly ordered in X across columns and Y across rows (zero overlap)
    for r in 0..3 {
        for c in 0..2 {
            let left_ax = &layout.axes[r * 3 + c];
            let right_ax = &layout.axes[r * 3 + c + 1];
            assert!(
                left_ax.plot_box.right() <= right_ax.plot_box.x + 1e-9,
                "row {r} col {c} overlaps col {}: {:?} vs {:?}",
                c + 1,
                left_ax.plot_box,
                right_ax.plot_box
            );
        }
    }
    for c in 0..3 {
        for r in 0..2 {
            let top_ax = &layout.axes[r * 3 + c];
            let bot_ax = &layout.axes[(r + 1) * 3 + c];
            assert!(
                top_ax.plot_box.bottom() <= bot_ax.plot_box.y + 1e-9,
                "col {c} row {r} overlaps row {}: {:?} vs {:?}",
                r + 1,
                top_ax.plot_box,
                bot_ax.plot_box
            );
        }
    }

    // Minimum cell budget of 10pt per column/row should be achieved (3 * 10 = 30 <= 0.5 * 180)
    for ax in &layout.axes {
        assert!(
            ax.plot_box.width >= 10.0 - 1e-6,
            "expected width >= 10pt, got {}",
            ax.plot_box.width
        );
        assert!(
            ax.plot_box.height >= 10.0 - 1e-6,
            "expected height >= 10pt, got {}",
            ax.plot_box.height
        );
    }
}

#[test]
fn fixed_size_independent_x_and_y_compression() {
    // 1x4 wide-congested, tall-uncongested: X compresses, Y stays uncompressed
    let mut fig = FigureSpec::subplots(1, 4);
    fig.size_in = Some((1.5, 6.0)); // 108pt x 432pt
    fig.suptitle = Some("Independent Axes".to_string());
    for (i, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Col {i}"));
        ax.config.xlabel = Some("X".to_string());
        ax.config.ylabel = Some("Y".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));
    }
    fig.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Viridis",
        0.0,
        1.0,
        Some("Z"),
    );

    let layout = solve_layout(&fig).unwrap();
    assert_layout_strictly_inside_canvas(&layout);

    // Y is uncongested so plot_box.height should be generous (> 300pt out of 432pt)
    for ax in &layout.axes {
        assert!(
            ax.plot_box.height > 300.0,
            "expected uncompressed height > 300pt, got {}",
            ax.plot_box.height
        );
        assert!(
            ax.plot_box.width >= 10.0 - 1e-6,
            "expected compressed width >= 10pt, got {}",
            ax.plot_box.width
        );
    }
}

#[test]
fn fixed_size_extreme_tiny_canvas_finite_and_non_overflowing() {
    for &(nrows, ncols) in &[(1usize, 1usize), (3, 3)] {
        let mut fig = FigureSpec::subplots(nrows, ncols);
        fig.size_in = Some((0.5, 0.5)); // 36pt x 36pt
        fig.suptitle = Some("Tiny".to_string());
        fig.grid.left_labels = (0..nrows).map(|r| format!("L{r}")).collect();
        fig.grid.top_labels = (0..ncols).map(|c| format!("T{c}")).collect();
        for (i, ax) in fig.axes.iter_mut().enumerate() {
            ax.config.title = Some(format!("t{i}"));
            ax.config.xlabel = Some("x".to_string());
            ax.config.ylabel = Some("y".to_string());
            ax.series
                .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        }
        fig.add_colorbar(
            GuideTarget::Figure,
            Side::Right,
            "Viridis",
            0.0,
            1.0,
            Some("R"),
        );
        fig.add_colorbar(
            GuideTarget::Figure,
            Side::Bottom,
            "Fire",
            0.0,
            1.0,
            Some("B"),
        );
        fig.guides.push(make_outer_legend(
            GuideTarget::Figure,
            LegendLocation::OuterLeft,
            &["Long Legend Label A", "Long Legend Label B"],
        ));
        fig.guides.push(make_outer_legend(
            GuideTarget::Figure,
            LegendLocation::OuterTop,
            &["Top Entry"],
        ));

        let layout = solve_layout(&fig).unwrap();
        assert!((layout.figure_width_pt - 36.0).abs() < 1e-9);
        assert!((layout.figure_height_pt - 36.0).abs() < 1e-9);
        assert_layout_strictly_inside_canvas(&layout);
    }
}
