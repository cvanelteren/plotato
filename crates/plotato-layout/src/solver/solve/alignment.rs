use super::super::*;

pub(super) fn align_axes_titles_and_labels(
    spec: &FigureSpec,
    axes_layouts: &mut [AxesLayout],
    metrics: &[AxesMetrics],
    abc_locs: &[Option<AbcLocation>],
    theme: &Theme,
) {
    // Align sibling titles & outer top abc labels per grid row when requested
    if spec.grid.align_row_titles {
        align_row_titles(spec, axes_layouts, metrics, abc_locs, theme);
    }

    // Align bottom x-labels horizontally across each row and left y-labels vertically across each column
    if spec.grid.align_labels {
        align_row_and_col_labels(spec, axes_layouts);
    }
}

fn align_row_titles(
    spec: &FigureSpec,
    axes_layouts: &mut [AxesLayout],
    metrics: &[AxesMetrics],
    abc_locs: &[Option<AbcLocation>],
    theme: &Theme,
) {
    let nrows = spec.grid.nrows;
    for r in 0..nrows {
        let mut min_top_edge = f64::INFINITY;
        let mut max_top_text_h = 0.0_f64;
        let mut row_indices = Vec::new();
        for (i, ax) in spec.axes.iter().enumerate() {
            let title_deflected_below =
                !ax.config.title_above && ax.panels.iter().any(|p| p.side == Side::Top);
            if ax.cell.row == r && !title_deflected_below {
                row_indices.push(i);
                let m = &metrics[i];
                let xtick_top = if resolve_wcs_tick_placement(ax).x_tick_loc == Some(Side::Top) {
                    m.xtick_space
                } else {
                    0.0
                };
                let top_edge = axes_layouts[i].plot_box.y
                    - ((xtick_top + m.twin_y_space).max(m.inset_overhang.top)
                        + m.sec_axes.top
                        + m.panels.top
                        + m.guides.top);
                min_top_edge = min_top_edge.min(top_edge);
                max_top_text_h = max_top_text_h.max(m.top_text_h);
            }
        }
        if !row_indices.is_empty() && max_top_text_h > 0.0 && min_top_edge.is_finite() {
            let aligned_y = min_top_edge - theme.title_pad - 0.5 * max_top_text_h;
            let top_bound = (aligned_y - 0.5 * max_top_text_h).max(0.0);
            for i in row_indices {
                if let Some(t) = axes_layouts[i].title.as_mut() {
                    t.y = aligned_y;
                }
                let pb_y = axes_layouts[i].plot_box.y;
                for et in &mut axes_layouts[i].extra_titles {
                    if et.y < pb_y {
                        et.y = aligned_y;
                    }
                }
                if matches!(
                    abc_locs[i],
                    Some(
                        AbcLocation::UpperLeftOuter
                            | AbcLocation::CenterOuter
                            | AbcLocation::UpperRightOuter
                    )
                ) && let Some(a) = axes_layouts[i].abc_label.as_mut()
                {
                    a.y = aligned_y;
                } else if matches!(
                    abc_locs[i],
                    Some(AbcLocation::OuterLeft | AbcLocation::OuterRight)
                ) && axes_layouts[i].title.is_some()
                    && let Some(a) = axes_layouts[i].abc_label.as_mut()
                {
                    a.y = aligned_y;
                }
                if top_bound < axes_layouts[i].outer_box.y {
                    let old_bottom = axes_layouts[i].outer_box.bottom();
                    axes_layouts[i].outer_box.y = top_bound;
                    axes_layouts[i].outer_box.height =
                        (old_bottom - top_bound).max(axes_layouts[i].plot_box.height);
                }
            }
        }
    }
}

fn align_row_and_col_labels(spec: &FigureSpec, axes_layouts: &mut [AxesLayout]) {
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    for r in 0..nrows {
        let mut max_y = f64::NEG_INFINITY;
        let mut row_indices = Vec::new();
        for (i, ax) in spec.axes.iter().enumerate() {
            if ax.cell.row + ax.cell.rowspan - 1 == r
                && let Some(xl) = axes_layouts[i].xlabel.as_ref()
            {
                max_y = max_y.max(xl.y);
                row_indices.push(i);
            }
        }
        if row_indices.len() >= 2 && max_y.is_finite() {
            for i in row_indices {
                if let Some(xl) = axes_layouts[i].xlabel.as_mut() {
                    xl.y = max_y;
                }
            }
        }
    }
    for c in 0..ncols {
        let mut min_x = f64::INFINITY;
        let mut col_indices = Vec::new();
        for (i, ax) in spec.axes.iter().enumerate() {
            if ax.cell.col == c
                && let Some(yl) = axes_layouts[i].ylabel.as_ref()
            {
                min_x = min_x.min(yl.x);
                col_indices.push(i);
            }
        }
        if col_indices.len() >= 2 && min_x.is_finite() {
            for i in col_indices {
                if let Some(yl) = axes_layouts[i].ylabel.as_mut() {
                    yl.x = min_x;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::AbcConfig;

    #[test]
    fn align_axes_titles_and_labels_aligns_siblings_and_skips_deflected_titles() {
        let mut spec = FigureSpec::subplots(2, 2);
        spec.grid.align_row_titles = true;
        spec.grid.align_labels = true;
        spec.abc = Some(AbcConfig {
            style: "a".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        });

        spec.axes[0].config.title = Some("Top Panel Host".to_string());
        spec.axes[0].config.xlabel = Some("X0".to_string());
        spec.axes[0].config.ylabel = Some("Y0".to_string());
        spec.axes[0].config.xlim = Some((0.0, 10.0));
        spec.axes[0].config.ylim = Some((0.0, 1000.0));
        let mut top_panel = AxesSpec::new(20, spec.axes[0].cell);
        top_panel.config.xlim = Some((0.0, 10.0));
        top_panel.config.ylim = Some((0.0, 1.0));
        spec.axes[0].panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 30.0,
            pad_pt: 4.0,
            axes: Box::new(top_panel),
            share: true,
        });

        spec.axes[1].config.title = Some("Plain Sibling".to_string());
        spec.axes[1].config.xlabel = Some("X1".to_string());
        spec.axes[1].config.xlim = Some((0.0, 10.0));
        spec.axes[1].config.ylim = Some((0.0, 1.0));
        spec.axes[1].config.tick_rotation_x = 45.0;

        // Row 1: deflected title on axes[2] must not be moved up to match axes[3]
        spec.axes[2].config.title = Some("Deflected".to_string());
        spec.axes[2].config.title_above = false;
        spec.axes[2].config.ylabel = Some("Y2".to_string());
        spec.axes[2].config.xlim = Some((0.0, 10.0));
        spec.axes[2].config.ylim = Some((0.0, 1.0));
        let mut row1_top = AxesSpec::new(21, spec.axes[2].cell);
        row1_top.config.xlim = Some((0.0, 10.0));
        row1_top.config.ylim = Some((0.0, 1.0));
        spec.axes[2].panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 28.0,
            pad_pt: 4.0,
            axes: Box::new(row1_top),
            share: true,
        });

        spec.axes[3].config.title = Some("Row 1 Sibling".to_string());
        spec.axes[3].config.xlim = Some((0.0, 10.0));
        spec.axes[3].config.ylim = Some((0.0, 1.0));

        let layout = super::super::solve(&spec).expect("layout solve should succeed");

        // Row 0 titles and outer ABC labels align to identical y
        let t0 = layout.axes[0].title.as_ref().expect("axes 0 title");
        let t1 = layout.axes[1].title.as_ref().expect("axes 1 title");
        let a0 = layout.axes[0].abc_label.as_ref().expect("axes 0 abc");
        let a1 = layout.axes[1].abc_label.as_ref().expect("axes 1 abc");
        assert!((t0.y - t1.y).abs() < 1e-6);
        assert!((a0.y - t0.y).abs() < 1e-6);
        assert!((a1.y - t1.y).abs() < 1e-6);

        // Row 0 xlabels align horizontally; Col 0 ylabels align vertically
        let xl0 = layout.axes[0].xlabel.as_ref().expect("axes 0 xlabel");
        let xl1 = layout.axes[1].xlabel.as_ref().expect("axes 1 xlabel");
        assert!((xl0.y - xl1.y).abs() < 1e-6);
        let yl0 = layout.axes[0].ylabel.as_ref().expect("axes 0 ylabel");
        let yl2 = layout.axes[2].ylabel.as_ref().expect("axes 2 ylabel");
        assert!((yl0.x - yl2.x).abs() < 1e-6);

        // Deflected title stays below the top panel (closer to plot_box.y than outer panel top)
        let t2 = layout.axes[2].title.as_ref().expect("axes 2 title");
        assert!(t2.y < layout.axes[2].plot_box.y);
        assert!(t2.y > layout.axes[2].panels[0].axes.plot_box.y);
    }

    #[test]
    fn align_axes_titles_and_labels_is_noop_when_flags_disabled() {
        let mut spec = FigureSpec::subplots(1, 2);
        spec.grid.align_row_titles = false;
        spec.grid.align_labels = false;
        spec.axes[0].config.title = Some("A".to_string());
        spec.axes[0].config.xlabel = Some("X0".to_string());
        spec.axes[1].config.title = Some("B".to_string());
        spec.axes[1].config.xlabel = Some("X1".to_string());

        let mut layout = super::super::solve(&spec).expect("layout solve should succeed");
        layout.axes[0].title.as_mut().unwrap().y = 10.0;
        layout.axes[1].title.as_mut().unwrap().y = 25.0;
        layout.axes[0].xlabel.as_mut().unwrap().y = 110.0;
        layout.axes[1].xlabel.as_mut().unwrap().y = 125.0;

        let metrics = vec![AxesMetrics::default(); 2];
        let abc_locs = vec![None; 2];
        let theme = spec.effective_theme();
        align_axes_titles_and_labels(&spec, &mut layout.axes, &metrics, &abc_locs, &theme);

        assert_eq!(layout.axes[0].title.as_ref().unwrap().y, 10.0);
        assert_eq!(layout.axes[1].title.as_ref().unwrap().y, 25.0);
        assert_eq!(layout.axes[0].xlabel.as_ref().unwrap().y, 110.0);
        assert_eq!(layout.axes[1].xlabel.as_ref().unwrap().y, 125.0);
    }
}
