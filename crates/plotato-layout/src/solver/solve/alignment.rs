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
