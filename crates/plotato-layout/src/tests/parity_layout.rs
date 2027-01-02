use super::*;

#[test]
fn ylabel_loc_right_and_xlabel_loc_top_place_labels_outside_target_spines() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5], None));
    fig.axes[0].config.xlabel = Some("Top X".into());
    fig.axes[0].config.ylabel = Some("Right Y".into());
    fig.axes[0].config.xlabel_loc = Some(Side::Top);
    fig.axes[0].config.ylabel_loc = Some(Side::Right);

    let layout = solve_layout(&fig).unwrap();
    let al = &layout.axes[0];
    let xl = al.xlabel.as_ref().expect("top xlabel");
    let yl = al.ylabel.as_ref().expect("right ylabel");
    assert!(
        xl.y < al.plot_box.y,
        "expected top xlabel above plot_box.y ({}), got {}",
        al.plot_box.y,
        xl.y
    );
    assert!(
        yl.x > al.plot_box.right(),
        "expected right ylabel past plot_box.right() ({}), got {}",
        al.plot_box.right(),
        yl.x
    );
}

#[test]
fn abc_literal_preserves_custom_per_axes_strings() {
    let mut fig = FigureSpec::subplots(1, 2);
    for (ax, lbl) in fig.axes.iter_mut().zip(["C.", "D."]) {
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        ax.config.abc_override = Some(lbl.to_string());
        ax.config.abc_loc_override = Some(AbcLocation::UpperLeftInner);
        ax.config.abc_literal = true;
    }

    let layout = solve_layout(&fig).unwrap();
    assert_eq!(
        layout.axes[0].abc_label.as_ref().map(|t| t.text.as_str()),
        Some("C.")
    );
    assert_eq!(
        layout.axes[1].abc_label.as_ref().map(|t| t.text.as_str()),
        Some("D.")
    );
}

#[test]
fn negative_panel_pad_pt_solves_cleanly_without_error() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], None));
    let mut panel_ax = AxesSpec::new(
        10,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    panel_ax
        .series
        .push(line_series(vec![0.0, 1.0, 2.0], vec![0.5, 0.5, 0.5], None));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Top,
        width_pt: 28.0,
        pad_pt: -4.0,
        share: true,
        axes: Box::new(panel_ax),
    });

    let layout = solve_layout(&fig).unwrap();
    assert_eq!(layout.axes[0].panels.len(), 1);
    let pb = layout.axes[0].plot_box;
    let pan_pb = layout.axes[0].panels[0].axes.plot_box;
    assert!(
        pan_pb.bottom() > pb.y,
        "negative pad should pull panel inward"
    );
}

#[test]
fn right_panel_reserves_inter_column_clearance_even_with_explicit_wspace() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.wspace_pt = Some(12.0);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    let mut panel_ax = AxesSpec::new(
        20,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    panel_ax
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 40.0,
        pad_pt: 6.0,
        share: true,
        axes: Box::new(panel_ax),
    });
    fig.axes[1]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    fig.axes[1].config.ylabel = Some("Neighbor Y".into());

    let layout = solve_layout(&fig).unwrap();
    let pan_right = layout.axes[0].panels[0].axes.plot_box.right();
    let next_left = layout.axes[1]
        .ylabel
        .as_ref()
        .map(|yl| yl.x - 4.0)
        .unwrap_or(layout.axes[1].plot_box.x);
    assert!(
        pan_right < next_left,
        "right panel ({pan_right}) must clear adjacent column ylabel ({next_left})"
    );
}
