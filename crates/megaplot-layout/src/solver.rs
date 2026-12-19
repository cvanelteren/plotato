use crate::LayoutError;
use crate::bounds::{ResolvedAxesBounds, hides_cartesian_ticks, is_pie_only, resolve_all_bounds};
use crate::guides::{
    MeasuredColorbar, MeasuredLegend, is_outer_legend, layout_colorbar, layout_legend,
    layout_legend_in_box, measure_colorbar, measure_legend,
};
use crate::types::{
    AxesLayout, ColorbarLayout, LayoutResult, LegendLayout, PanelLayout, PositionedText, Rect,
    TwinAxisLayout,
};
use megaplot_core::{
    AbcLocation, AxesProjection, AxesSpec, FigureSpec, GuideSpec, GuideTarget, LegendLocation,
    PanelSpec, ScaleKind, SeriesSpec, Side, Tick, TickResult, compute_ticks, format_tick,
};
use megaplot_style::{
    FontWeight, TextAlign, Theme, TickDirection, estimate_text_size, inches_to_pt,
};

#[derive(Debug, Clone)]
enum MeasuredGuide {
    Colorbar {
        target: ResolvedTarget,
        measured: MeasuredColorbar,
    },
    Legend {
        target: ResolvedTarget,
        measured: MeasuredLegend,
    },
}

#[derive(Debug, Clone, Copy)]
enum ResolvedTarget {
    Axes(usize), // index into spec.axes
    Figure,
    GridSpan {
        row_start: usize,
        row_end: usize, // inclusive
        col_start: usize,
        col_end: usize, // inclusive
    },
}

#[derive(Debug, Default, Clone)]
struct SideReservation {
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
}

impl SideReservation {
    fn add(&mut self, side: Side, amount: f64) {
        match side {
            Side::Left => self.left += amount,
            Side::Right => self.right += amount,
            Side::Top => self.top += amount,
            Side::Bottom => self.bottom += amount,
        }
    }
}

fn legend_outer_side(loc: LegendLocation) -> Option<Side> {
    match loc {
        LegendLocation::OuterTop => Some(Side::Top),
        LegendLocation::OuterBottom => Some(Side::Bottom),
        LegendLocation::OuterLeft => Some(Side::Left),
        LegendLocation::OuterRight => Some(Side::Right),
        _ => None,
    }
}

fn validate_spec(spec: &FigureSpec) -> Result<(Vec<f64>, Vec<f64>), LayoutError> {
    let grid = &spec.grid;
    if grid.nrows == 0 || grid.ncols == 0 {
        return Err(LayoutError::InvalidGrid(format!(
            "nrows ({}) and ncols ({}) must be >= 1",
            grid.nrows, grid.ncols
        )));
    }
    if let Some((w, h)) = spec.size_in {
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err(LayoutError::InvalidGrid(format!(
                "size_in ({w}, {h}) must be positive and finite"
            )));
        }
    } else if !grid.ref_width_in.is_finite()
        || grid.ref_width_in <= 0.0
        || !grid.ref_aspect.is_finite()
        || grid.ref_aspect <= 0.0
    {
        return Err(LayoutError::InvalidGrid(
            "ref_width_in and ref_aspect must be positive and finite".to_string(),
        ));
    }

    let width_ratios = if grid.width_ratios.is_empty() {
        vec![1.0; grid.ncols]
    } else if grid.width_ratios.len() != grid.ncols {
        return Err(LayoutError::InvalidGrid(format!(
            "width_ratios len ({}) != ncols ({})",
            grid.width_ratios.len(),
            grid.ncols
        )));
    } else {
        for &r in &grid.width_ratios {
            if !r.is_finite() || r <= 0.0 {
                return Err(LayoutError::InvalidGrid(
                    "width_ratios entries must be positive and finite".to_string(),
                ));
            }
        }
        grid.width_ratios.clone()
    };

    let height_ratios = if grid.height_ratios.is_empty() {
        vec![1.0; grid.nrows]
    } else if grid.height_ratios.len() != grid.nrows {
        return Err(LayoutError::InvalidGrid(format!(
            "height_ratios len ({}) != nrows ({})",
            grid.height_ratios.len(),
            grid.nrows
        )));
    } else {
        for &r in &grid.height_ratios {
            if !r.is_finite() || r <= 0.0 {
                return Err(LayoutError::InvalidGrid(
                    "height_ratios entries must be positive and finite".to_string(),
                ));
            }
        }
        grid.height_ratios.clone()
    };

    for ax in &spec.axes {
        let c = ax.cell;
        if c.rowspan == 0 || c.colspan == 0 {
            return Err(LayoutError::CellOutOfBounds(format!(
                "axes {} has zero rowspan or colspan",
                ax.id
            )));
        }
        if c.row + c.rowspan > grid.nrows || c.col + c.colspan > grid.ncols {
            return Err(LayoutError::CellOutOfBounds(format!(
                "axes {} cell ({}..{}, {}..{}) exceeds {}x{} grid",
                ax.id,
                c.row,
                c.row + c.rowspan,
                c.col,
                c.col + c.colspan,
                grid.nrows,
                grid.ncols
            )));
        }
    }

    Ok((width_ratios, height_ratios))
}

fn axes_contains_id(ax: &AxesSpec, id: usize) -> bool {
    if ax.id == id {
        return true;
    }
    if let Some(tx) = &ax.twin_x
        && axes_contains_id(tx, id)
    {
        return true;
    }
    if let Some(ty) = &ax.twin_y
        && axes_contains_id(ty, id)
    {
        return true;
    }
    ax.panels.iter().any(|p| axes_contains_id(&p.axes, id))
}

fn resolve_guide_target(
    target: &GuideTarget,
    spec: &FigureSpec,
) -> Result<Option<ResolvedTarget>, LayoutError> {
    match target {
        GuideTarget::Axes(id) => Ok(spec
            .axes
            .iter()
            .position(|a| axes_contains_id(a, *id))
            .map(ResolvedTarget::Axes)),
        GuideTarget::Figure => Ok(Some(ResolvedTarget::Figure)),
        GuideTarget::GridSpan {
            row_start,
            row_end,
            col_start,
            col_end,
        } => {
            let nrows = spec.grid.nrows;
            let ncols = spec.grid.ncols;
            if *row_start >= nrows || *col_start >= ncols {
                return Err(LayoutError::CellOutOfBounds(format!(
                    "GridSpan start ({row_start}, {col_start}) out of bounds for {nrows}x{ncols} grid"
                )));
            }
            if *row_end < *row_start || *col_end < *col_start {
                return Err(LayoutError::CellOutOfBounds(format!(
                    "GridSpan end ({row_end}, {col_end}) < start ({row_start}, {col_start})"
                )));
            }
            if *row_end > nrows || *col_end > ncols {
                return Err(LayoutError::CellOutOfBounds(format!(
                    "GridSpan end ({row_end}, {col_end}) out of bounds for {nrows}x{ncols} grid"
                )));
            }
            let r_end = (*row_end).min(nrows - 1);
            let c_end = (*col_end).min(ncols - 1);
            Ok(Some(ResolvedTarget::GridSpan {
                row_start: *row_start,
                row_end: r_end,
                col_start: *col_start,
                col_end: c_end,
            }))
        }
    }
}

fn build_ticks(
    bounds: (f64, f64),
    scale: &ScaleKind,
    custom_ticks: Option<&Vec<f64>>,
    custom_labels: Option<&Vec<String>>,
    bar_cat_ticks: Option<(&[f64], &[String])>,
    target_count: usize,
) -> TickResult {
    if let Some(vals) = custom_ticks {
        let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        let step = if finite.len() >= 2 {
            (finite[finite.len() - 1] - finite[0]).abs() / (finite.len() - 1) as f64
        } else {
            1.0
        };
        let major = finite
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let label = custom_labels
                    .and_then(|lbls| lbls.get(i))
                    .cloned()
                    .unwrap_or_else(|| format_tick(v, scale, step));
                Tick {
                    value: v,
                    label,
                    is_major: true,
                }
            })
            .collect();
        return TickResult {
            major,
            minor: Vec::new(),
            step,
        };
    }

    if let ScaleKind::Categorical(cats) = scale
        && !cats.is_empty() {
            let major = cats
                .iter()
                .enumerate()
                .map(|(i, cat)| {
                    let label = custom_labels
                        .and_then(|lbls| lbls.get(i))
                        .cloned()
                        .unwrap_or_else(|| cat.clone());
                    Tick {
                        value: i as f64,
                        label,
                        is_major: true,
                    }
                })
                .collect();
            return TickResult {
                major,
                minor: Vec::new(),
                step: 1.0,
            };
        }

    if let Some((positions, labels)) = bar_cat_ticks
        && !positions.is_empty() && positions.len() == labels.len() && custom_labels.is_none() {
            let major = positions
                .iter()
                .zip(labels.iter())
                .filter(|(p, _)| p.is_finite())
                .map(|(&p, lbl)| Tick {
                    value: p,
                    label: lbl.clone(),
                    is_major: true,
                })
                .collect();
            return TickResult {
                major,
                minor: Vec::new(),
                step: 1.0,
            };
        }

    let mut result = compute_ticks(bounds.0, bounds.1, scale, target_count.max(2));
    if let Some(lbls) = custom_labels {
        for (i, tick) in result.major.iter_mut().enumerate() {
            if let Some(l) = lbls.get(i) {
                tick.label = l.clone();
            }
        }
    }
    result
}

fn bar_category_ticks_for_axis(ax: &AxesSpec, want_horizontal: bool) -> Option<(&[f64], &[String])> {
    for s in &ax.series {
        if let SeriesSpec::Bar {
            positions,
            horizontal,
            category_labels: Some(labels),
            ..
        } = s
            && *horizontal == want_horizontal && !labels.is_empty() && positions.len() == labels.len() {
                return Some((positions.as_slice(), labels.as_slice()));
            }
    }
    None
}

fn index_to_alpha(idx: usize, upper: bool) -> String {
    let base = if upper { b'A' } else { b'a' };
    if idx < 26 {
        ((base + idx as u8) as char).to_string()
    } else {
        let mut n = idx;
        let mut chars = Vec::new();
        loop {
            chars.push((base + (n % 26) as u8) as char);
            if n < 26 {
                break;
            }
            n = n / 26 - 1;
        }
        chars.into_iter().rev().collect()
    }
}

pub fn format_abc_label(style: &str, idx: usize) -> String {
    if style.contains('a') {
        style.replacen('a', &index_to_alpha(idx, false), 1)
    } else if style.contains('A') {
        style.replacen('A', &index_to_alpha(idx, true), 1)
    } else if style.contains('1') {
        style.replacen('1', &(idx + 1).to_string(), 1)
    } else {
        format!("{style}{}", index_to_alpha(idx, false))
    }
}

fn detect_span_labels(
    spec: &FigureSpec,
    bounds: &[ResolvedAxesBounds],
) -> (Option<String>, Option<String>, Vec<bool>, Vec<bool>) {
    let n = spec.axes.len();
    let mut keep_xlabel = vec![true; n];
    let mut keep_ylabel = vec![true; n];
    let mut span_x_text: Option<String> = None;
    let mut span_y_text: Option<String> = None;

    if spec.grid.span_x {
        let bottom_indices: Vec<usize> = spec
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| ax.cell.row + ax.cell.rowspan == spec.grid.nrows)
            .map(|(i, _)| i)
            .collect();

        if bottom_indices.len() >= 2 {
            let mut candidate: Option<&str> = None;
            let mut valid = true;
            let mut match_count = 0usize;
            for &idx in &bottom_indices {
                match spec.axes[idx]
                    .config
                    .xlabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(lbl) => {
                        if let Some(prev) = candidate {
                            if prev != lbl {
                                valid = false;
                                break;
                            }
                        } else {
                            candidate = Some(lbl);
                        }
                        match_count += 1;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid && match_count >= 2
                && let Some(lbl) = candidate {
                    span_x_text = Some(lbl.to_string());
                    for &idx in &bottom_indices {
                        keep_xlabel[idx] = false;
                    }
                    // Also suppress identical redundant xlabels on interior hidden-tick axes
                    for (idx, ax) in spec.axes.iter().enumerate() {
                        if !bounds[idx].show_x_ticklabels
                            && ax.config.xlabel.as_deref().map(str::trim) == Some(lbl)
                        {
                            keep_xlabel[idx] = false;
                        }
                    }
                }
        }
    }

    if spec.grid.span_y {
        let left_indices: Vec<usize> = spec
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| ax.cell.col == 0)
            .map(|(i, _)| i)
            .collect();

        if left_indices.len() >= 2 {
            let mut candidate: Option<&str> = None;
            let mut valid = true;
            let mut match_count = 0usize;
            for &idx in &left_indices {
                match spec.axes[idx]
                    .config
                    .ylabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(lbl) => {
                        if let Some(prev) = candidate {
                            if prev != lbl {
                                valid = false;
                                break;
                            }
                        } else {
                            candidate = Some(lbl);
                        }
                        match_count += 1;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid && match_count >= 2
                && let Some(lbl) = candidate {
                    span_y_text = Some(lbl.to_string());
                    for &idx in &left_indices {
                        keep_ylabel[idx] = false;
                    }
                    for (idx, ax) in spec.axes.iter().enumerate() {
                        if !bounds[idx].show_y_ticklabels
                            && ax.config.ylabel.as_deref().map(str::trim) == Some(lbl)
                        {
                            keep_ylabel[idx] = false;
                        }
                    }
                }
        }
    }

    (span_x_text, span_y_text, keep_xlabel, keep_ylabel)
}

#[derive(Debug, Clone, Default)]
struct AxesMetrics {
    xtick_space: f64,
    ytick_space: f64,
    xlabel_space: f64,
    ylabel_space: f64,
    xlabel_h: f64,
    ylabel_h: f64,
    twin_x_tick_space: f64,
    twin_x_label_space: f64,
    twin_x_label_h: f64,
    twin_x_space: f64,
    twin_y_tick_space: f64,
    twin_y_label_space: f64,
    twin_y_label_h: f64,
    twin_y_space: f64,
    title_h: f64,
    abc_w: f64,
    abc_h: f64,
    top_text_h: f64,
    top_text_space: f64,
    first_xtick_half_w: f64,
    last_xtick_half_w: f64,
    top_ytick_half_h: f64,
    bot_ytick_half_h: f64,
    panels: SideReservation,
    guides: SideReservation,
}

fn tick_mark_outward(theme: &Theme) -> f64 {
    match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_axes_metrics(
    ax: &AxesSpec,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    twin_x_ticks: Option<&TickResult>,
    twin_y_ticks: Option<&TickResult>,
    show_x_ticklabels: bool,
    show_y_ticklabels: bool,
    keep_xlabel: bool,
    keep_ylabel: bool,
    abc_text: Option<&str>,
    abc_loc: Option<AbcLocation>,
    theme: &Theme,
) -> AxesMetrics {
    let mut m = AxesMetrics::default();
    let tick_mark = tick_mark_outward(theme);
    let hide_cartesian = hides_cartesian_ticks(ax);

    if show_x_ticklabels && !x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_h = 0.0_f64;
        for (i, t) in x_ticks.major.iter().enumerate() {
            let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let proj_h = tw * sin_t + th * cos_t;
            let proj_w = tw * cos_t + th * sin_t;
            max_h = max_h.max(proj_h);
            if i == 0 {
                m.first_xtick_half_w = 0.5 * proj_w;
            }
            if i + 1 == x_ticks.major.len() {
                m.last_xtick_half_w = 0.5 * proj_w;
            }
        }
        m.xtick_space = tick_mark + theme.tick_major_pad + max_h;
    } else if !hide_cartesian && !x_ticks.major.is_empty() {
        m.xtick_space = tick_mark;
    }

    if show_y_ticklabels && !y_ticks.major.is_empty() {
        let mut max_w = 0.0_f64;
        for (i, t) in y_ticks.major.iter().enumerate() {
            let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            max_w = max_w.max(tw);
            if i == 0 {
                m.bot_ytick_half_h = 0.5 * th;
            }
            if i + 1 == y_ticks.major.len() {
                m.top_ytick_half_h = 0.5 * th;
            }
        }
        m.ytick_space = tick_mark + theme.tick_major_pad + max_w;
    } else if !hide_cartesian && !y_ticks.major.is_empty() {
        m.ytick_space = tick_mark;
    }

    if let Some(tx) = ax.twin_x.as_deref() {
        if let Some(ticks) = twin_x_ticks
            && !ticks.major.is_empty() {
                let mut max_w = 0.0_f64;
                for (i, t) in ticks.major.iter().enumerate() {
                    let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                    max_w = max_w.max(tw);
                    if i == 0 {
                        m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th);
                    }
                    if i + 1 == ticks.major.len() {
                        m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th);
                    }
                }
                m.twin_x_tick_space = tick_mark + theme.tick_major_pad + max_w;
            }
        if let Some(lbl) = tx
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (_, h) = estimate_text_size(lbl, theme.label_size, false);
            m.twin_x_label_h = h;
            m.twin_x_label_space = theme.label_pad + h;
        }
        m.twin_x_space = m.twin_x_tick_space + m.twin_x_label_space;
    }

    if let Some(ty) = ax.twin_y.as_deref() {
        if let Some(ticks) = twin_y_ticks
            && !ticks.major.is_empty() {
                let mut max_h = 0.0_f64;
                for (i, t) in ticks.major.iter().enumerate() {
                    let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                    max_h = max_h.max(th);
                    if i == 0 {
                        m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw);
                    }
                    if i + 1 == ticks.major.len() {
                        m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw);
                    }
                }
                m.twin_y_tick_space = tick_mark + theme.tick_major_pad + max_h;
            }
        if let Some(lbl) = ty
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (_, h) = estimate_text_size(lbl, theme.label_size, false);
            m.twin_y_label_h = h;
            m.twin_y_label_space = theme.label_pad + h;
        }
        m.twin_y_space = m.twin_y_tick_space + m.twin_y_label_space;
    }

    if keep_xlabel
        && let Some(lbl) = ax.config.xlabel.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let (_, h) = estimate_text_size(lbl, theme.label_size, false);
            m.xlabel_h = h;
            m.xlabel_space = theme.label_pad + h;
        }

    if keep_ylabel
        && let Some(lbl) = ax.config.ylabel.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let (_, h) = estimate_text_size(lbl, theme.label_size, false);
            m.ylabel_h = h;
            m.ylabel_space = theme.label_pad + h;
        }

    if let Some(title) = ax.config.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let is_bold = theme.title_weight == FontWeight::Bold;
        let (_, h) = estimate_text_size(title, theme.title_size, is_bold);
        m.title_h = h;
    }

    if let Some(abc) = abc_text {
        let is_bold = theme.abc_weight == FontWeight::Bold;
        let (w, h) = estimate_text_size(abc, theme.abc_size, is_bold);
        m.abc_w = w;
        m.abc_h = h;
    }

    let outer_abc_h = if matches!(abc_loc, Some(AbcLocation::UpperLeftOuter)) {
        m.abc_h
    } else {
        0.0
    };
    m.top_text_h = m.title_h.max(outer_abc_h);
    if m.top_text_h > 0.0 {
        m.top_text_space = theme.title_pad + m.top_text_h;
    }

    for panel in &ax.panels {
        let w = if panel.width_pt.is_finite() {
            panel.width_pt.max(0.0)
        } else {
            0.0
        };
        let pad = if panel.pad_pt.is_finite() {
            panel.pad_pt.max(0.0)
        } else {
            0.0
        };
        m.panels.add(panel.side, pad + w);
    }

    m
}

fn fit_box_to_target_aspect(plot_box: Rect, target_box_aspect: f64) -> Rect {
    if !target_box_aspect.is_finite()
        || target_box_aspect <= 0.0
        || plot_box.width <= 0.0
        || plot_box.height <= 0.0
    {
        return plot_box;
    }
    let current_box_aspect = plot_box.width / plot_box.height;
    if current_box_aspect > target_box_aspect {
        let new_w = plot_box.height * target_box_aspect;
        let dx = 0.5 * (plot_box.width - new_w);
        Rect::new(plot_box.x + dx, plot_box.y, new_w, plot_box.height)
    } else {
        let new_h = plot_box.width / target_box_aspect;
        let dy = 0.5 * (plot_box.height - new_h);
        Rect::new(plot_box.x, plot_box.y + dy, plot_box.width, new_h)
    }
}

fn adjust_plot_box_aspect(plot_box: Rect, aspect: Option<f64>, x_bounds: (f64, f64), y_bounds: (f64, f64)) -> Rect {
    let Some(a) = aspect.filter(|v| v.is_finite() && *v > 0.0) else {
        return plot_box;
    };
    let x_span = (x_bounds.1 - x_bounds.0).abs();
    let y_span = (y_bounds.1 - y_bounds.0).abs();
    if x_span < 1e-12 || y_span < 1e-12 {
        return plot_box;
    }
    fit_box_to_target_aspect(plot_box, x_span / (a * y_span))
}

fn adjust_plot_box_for_axes(
    cell_rect: Rect,
    ax: &AxesSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> Rect {
    if ax.config.aspect.is_some() {
        return adjust_plot_box_aspect(cell_rect, ax.config.aspect, x_bounds, y_bounds);
    }
    if matches!(
        ax.projection,
        AxesProjection::Polar | AxesProjection::Globe3D { .. }
    ) || is_pie_only(ax)
    {
        return fit_box_to_target_aspect(cell_rect, 1.0);
    }
    if matches!(ax.projection, AxesProjection::Geo { .. }) {
        return adjust_plot_box_aspect(cell_rect, Some(1.0), x_bounds, y_bounds);
    }
    cell_rect
}

fn build_panel_axes_layout(
    panel: &PanelSpec,
    panel_rb: &ResolvedAxesBounds,
    panel_box: Rect,
    theme: &Theme,
) -> AxesLayout {
    let ax = &panel.axes;
    let x_bar_cats = bar_category_ticks_for_axis(ax, false);
    let y_bar_cats = bar_category_ticks_for_axis(ax, true);
    let x_target = ((panel_box.width / 24.0).floor() as usize).clamp(2, 4);
    let y_target = ((panel_box.height / 24.0).floor() as usize).clamp(2, 4);
    let x_ticks = build_ticks(
        panel_rb.x_bounds,
        &ax.config.xscale,
        ax.config.xticks.as_ref(),
        ax.config.xticklabels.as_ref(),
        x_bar_cats,
        x_target,
    );
    let y_ticks = build_ticks(
        panel_rb.y_bounds,
        &ax.config.yscale,
        ax.config.yticks.as_ref(),
        ax.config.yticklabels.as_ref(),
        y_bar_cats,
        y_target,
    );
    let z_ticks = panel_rb
        .z_bounds
        .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 5));

    let show_x_ticklabels = panel_rb.show_x_ticklabels && !matches!(panel.side, Side::Top);
    let show_y_ticklabels = panel_rb.show_y_ticklabels && !matches!(panel.side, Side::Right);

    let tick_mark = tick_mark_outward(theme);
    let xtick_space = if show_x_ticklabels && !x_ticks.major.is_empty() {
        let max_h = x_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else {
        0.0
    };
    let ytick_space = if show_y_ticklabels && !y_ticks.major.is_empty() {
        let max_w = y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else {
        0.0
    };

    let title = ax
        .config
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let is_bold = theme.title_weight == FontWeight::Bold;
            let (_, th) = estimate_text_size(text, theme.title_size, is_bold);
            PositionedText {
                text: text.to_string(),
                x: panel_box.center_x(),
                y: panel_box.y - theme.title_pad - 0.5 * th,
                font_size: theme.title_size,
                weight: theme.title_weight,
                color: theme.title_color,
                align: ax.config.title_align,
                rotation_deg: 0.0,
            }
        });

    let xlabel = ax
        .config
        .xlabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let (_, lh) = estimate_text_size(text, theme.label_size, false);
            PositionedText {
                text: text.to_string(),
                x: panel_box.center_x(),
                y: panel_box.bottom() + xtick_space + theme.label_pad + 0.5 * lh,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            }
        });

    let ylabel = ax
        .config
        .ylabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let (_, lh) = estimate_text_size(text, theme.label_size, false);
            PositionedText {
                text: text.to_string(),
                x: panel_box.x - ytick_space - theme.label_pad - 0.5 * lh,
                y: panel_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            }
        });

    AxesLayout {
        axes_id: ax.id,
        plot_box: panel_box,
        outer_box: panel_box,
        x_bounds: panel_rb.x_bounds,
        y_bounds: panel_rb.y_bounds,
        z_bounds: panel_rb.z_bounds,
        x_ticks,
        y_ticks,
        z_ticks,
        show_x_ticklabels,
        show_y_ticklabels,
        title,
        abc_label: None,
        xlabel,
        ylabel,
        twin_x: None,
        twin_y: None,
        panels: Vec::new(),
    }
}

pub fn solve(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    let (width_ratios, height_ratios) = validate_spec(spec)?;
    let theme = &spec.theme;
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let n_axes = spec.axes.len();

    // 1. Bounds & shared axis visibility
    let resolved_bounds = resolve_all_bounds(spec);

    // 2. Ticks per axes (plus twin_x / twin_y)
    let mut x_ticks_all = Vec::with_capacity(n_axes);
    let mut y_ticks_all = Vec::with_capacity(n_axes);
    let mut z_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_x_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_y_ticks_all = Vec::with_capacity(n_axes);
    for (i, ax) in spec.axes.iter().enumerate() {
        let rb = &resolved_bounds[i];
        let x_bar_cats = bar_category_ticks_for_axis(ax, false);
        let y_bar_cats = bar_category_ticks_for_axis(ax, true);
        let xt = build_ticks(
            rb.x_bounds,
            &ax.config.xscale,
            ax.config.xticks.as_ref(),
            ax.config.xticklabels.as_ref(),
            x_bar_cats,
            5,
        );
        let yt = build_ticks(
            rb.y_bounds,
            &ax.config.yscale,
            ax.config.yticks.as_ref(),
            ax.config.yticklabels.as_ref(),
            y_bar_cats,
            5,
        );
        let zt = rb
            .z_bounds
            .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 5));
        let txt = match (ax.twin_x.as_deref(), rb.twin_x_bounds) {
            (Some(tx), Some(tb)) => Some(build_ticks(
                tb,
                &tx.config.yscale,
                tx.config.yticks.as_ref(),
                tx.config.yticklabels.as_ref(),
                bar_category_ticks_for_axis(tx, true),
                5,
            )),
            _ => None,
        };
        let tyt = match (ax.twin_y.as_deref(), rb.twin_y_bounds) {
            (Some(ty), Some(tb)) => Some(build_ticks(
                tb,
                &ty.config.xscale,
                ty.config.xticks.as_ref(),
                ty.config.xticklabels.as_ref(),
                bar_category_ticks_for_axis(ty, false),
                5,
            )),
            _ => None,
        };
        x_ticks_all.push(xt);
        y_ticks_all.push(yt);
        z_ticks_all.push(zt);
        twin_x_ticks_all.push(txt);
        twin_y_ticks_all.push(tyt);
    }

    // 3. ABC labels in row-major grid order
    let mut abc_texts: Vec<Option<String>> = vec![None; n_axes];
    let abc_loc = spec.abc.as_ref().map(|a| a.loc);
    if let Some(abc_cfg) = &spec.abc {
        let mut order: Vec<usize> = (0..n_axes).collect();
        order.sort_by_key(|&i| (spec.axes[i].cell.row, spec.axes[i].cell.col, i));
        for (seq_idx, &ax_idx) in order.iter().enumerate() {
            abc_texts[ax_idx] = Some(format_abc_label(&abc_cfg.style, seq_idx));
        }
    }

    // 4. Spanning x/y labels
    let (span_x_text, span_y_text, keep_xlabel, keep_ylabel) =
        detect_span_labels(spec, &resolved_bounds);

    // 5. Measure axes metrics
    let mut metrics: Vec<AxesMetrics> = (0..n_axes)
        .map(|i| {
            compute_axes_metrics(
                &spec.axes[i],
                &x_ticks_all[i],
                &y_ticks_all[i],
                twin_x_ticks_all[i].as_ref(),
                twin_y_ticks_all[i].as_ref(),
                resolved_bounds[i].show_x_ticklabels,
                resolved_bounds[i].show_y_ticklabels,
                keep_xlabel[i],
                keep_ylabel[i],
                abc_texts[i].as_deref(),
                abc_loc,
                theme,
            )
        })
        .collect();

    // 6. Measure guides and assign to target reservations
    let mut measured_guides = Vec::new();
    let mut gridspan_col_left = vec![0.0_f64; ncols];
    let mut gridspan_col_right = vec![0.0_f64; ncols];
    let mut gridspan_row_top = vec![0.0_f64; nrows];
    let mut gridspan_row_bottom = vec![0.0_f64; nrows];
    let mut fig_guides_res = SideReservation::default();
    let mut max_fig_outer_horiz_legend_w = 0.0_f64;
    let mut max_fig_outer_vert_legend_h = 0.0_f64;

    for guide in &spec.guides {
        match guide {
            GuideSpec::Colorbar {
                target,
                side,
                colormap,
                vmin,
                vmax,
                label,
                ticks,
                width_pt,
                pad_pt,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
                let mc = measure_colorbar(
                    *side,
                    colormap,
                    *vmin,
                    *vmax,
                    spec.colorbar_norm(target),
                    label.as_deref(),
                    ticks.as_deref(),
                    *width_pt,
                    *pad_pt,
                    theme,
                );
                let amount = mc.pad_pt + mc.total_extent_pt;
                match rt {
                    ResolvedTarget::Axes(idx) => {
                        metrics[idx].guides.add(*side, amount);
                    }
                    ResolvedTarget::GridSpan {
                        row_start,
                        row_end,
                        col_start,
                        col_end,
                    } => match side {
                        Side::Left => gridspan_col_left[col_start] += amount,
                        Side::Right => gridspan_col_right[col_end] += amount,
                        Side::Top => gridspan_row_top[row_start] += amount,
                        Side::Bottom => gridspan_row_bottom[row_end] += amount,
                    },
                    ResolvedTarget::Figure => {
                        fig_guides_res.add(*side, amount);
                    }
                }
                measured_guides.push(MeasuredGuide::Colorbar {
                    target: rt,
                    measured: mc,
                });
            }
            GuideSpec::Legend {
                target,
                loc,
                entries,
                title,
                ncols: leg_ncols,
                frameon,
                fontsize,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
                let ml = measure_legend(
                    *loc,
                    entries,
                    title.as_deref(),
                    *leg_ncols,
                    *frameon,
                    *fontsize,
                    theme,
                );
                if is_outer_legend(*loc) && (ml.box_width > 0.0 || ml.box_height > 0.0)
                    && let Some(side) = legend_outer_side(*loc) {
                        let amount = ml.pad_pt
                            + match side {
                                Side::Left | Side::Right => ml.box_width,
                                Side::Top | Side::Bottom => ml.box_height,
                            };
                        match rt {
                            ResolvedTarget::Axes(idx) => {
                                metrics[idx].guides.add(side, amount);
                            }
                            ResolvedTarget::GridSpan {
                                row_start,
                                row_end,
                                col_start,
                                col_end,
                            } => match side {
                                Side::Left => gridspan_col_left[col_start] += amount,
                                Side::Right => gridspan_col_right[col_end] += amount,
                                Side::Top => gridspan_row_top[row_start] += amount,
                                Side::Bottom => gridspan_row_bottom[row_end] += amount,
                            },
                            ResolvedTarget::Figure => {
                                fig_guides_res.add(side, amount);
                                match side {
                                    Side::Top | Side::Bottom => {
                                        max_fig_outer_horiz_legend_w =
                                            max_fig_outer_horiz_legend_w.max(ml.box_width);
                                    }
                                    Side::Left | Side::Right => {
                                        max_fig_outer_vert_legend_h =
                                            max_fig_outer_vert_legend_h.max(ml.box_height);
                                    }
                                }
                            }
                        }
                    }
                measured_guides.push(MeasuredGuide::Legend {
                    target: rt,
                    measured: ml,
                });
            }
        }
    }

    // 7. Compute per-column and per-row gutter reservations
    let mut col_left_axes_pad = vec![0.0_f64; ncols];
    let mut col_right_axes_pad = vec![0.0_f64; ncols];
    let mut row_top_axes_pad = vec![0.0_f64; nrows];
    let mut row_bottom_axes_pad = vec![0.0_f64; nrows];

    for (i, ax) in spec.axes.iter().enumerate() {
        let m = &metrics[i];
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;

        let left_need = (m.ytick_space + m.ylabel_space + m.panels.left + m.guides.left)
            .max(m.first_xtick_half_w);
        let right_need = (m.twin_x_space + m.panels.right + m.guides.right).max(m.last_xtick_half_w);
        let top_need = (m.twin_y_space + m.panels.top + m.guides.top + m.top_text_space)
            .max(m.top_ytick_half_h);
        let bottom_need = (m.xtick_space + m.xlabel_space + m.panels.bottom + m.guides.bottom)
            .max(m.bot_ytick_half_h);

        col_left_axes_pad[c_start] = col_left_axes_pad[c_start].max(left_need);
        col_right_axes_pad[c_end] = col_right_axes_pad[c_end].max(right_need);
        row_top_axes_pad[r_start] = row_top_axes_pad[r_start].max(top_need);
        row_bottom_axes_pad[r_end] = row_bottom_axes_pad[r_end].max(bottom_need);
    }

    let col_left_pad: Vec<f64> = (0..ncols)
        .map(|c| col_left_axes_pad[c] + gridspan_col_left[c])
        .collect();
    let col_right_pad: Vec<f64> = (0..ncols)
        .map(|c| col_right_axes_pad[c] + gridspan_col_right[c])
        .collect();
    let row_top_pad: Vec<f64> = (0..nrows)
        .map(|r| row_top_axes_pad[r] + gridspan_row_top[r])
        .collect();
    let row_bottom_pad: Vec<f64> = (0..nrows)
        .map(|r| row_bottom_axes_pad[r] + gridspan_row_bottom[r])
        .collect();

    // 8. Outer figure margins (suptitle, span labels, figure-level guides, outer_pad_pt)
    let outer_pad = spec.grid.outer_pad_pt.max(0.0);
    let inner_pad = spec.grid.inner_pad_pt.max(0.0);

    let suptitle_clean = spec
        .suptitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (suptitle_w, suptitle_h) = suptitle_clean
        .map(|s| {
            estimate_text_size(
                s,
                theme.suptitle_size,
                theme.suptitle_weight == FontWeight::Bold,
            )
        })
        .unwrap_or((0.0, 0.0));
    let suptitle_band = if suptitle_clean.is_some() {
        suptitle_h + theme.suptitle_pad
    } else {
        0.0
    };

    let span_x_h = span_x_text
        .as_deref()
        .map(|s| estimate_text_size(s, theme.label_size, false).1)
        .unwrap_or(0.0);
    let span_x_band = if span_x_text.is_some() {
        theme.label_pad + span_x_h
    } else {
        0.0
    };

    let span_y_h = span_y_text
        .as_deref()
        .map(|s| estimate_text_size(s, theme.label_size, false).1)
        .unwrap_or(0.0);
    let span_y_band = if span_y_text.is_some() {
        theme.label_pad + span_y_h
    } else {
        0.0
    };

    let mut fig_left = outer_pad + fig_guides_res.left + span_y_band + col_left_pad[0];
    let fig_right = col_right_pad[ncols - 1] + fig_guides_res.right + outer_pad;
    let mut fig_top = outer_pad + suptitle_band + fig_guides_res.top + row_top_pad[0];
    let fig_bottom =
        row_bottom_pad[nrows - 1] + span_x_band + fig_guides_res.bottom + outer_pad;

    let inter_col_gaps: f64 = (0..ncols.saturating_sub(1))
        .map(|c| col_right_pad[c] + inner_pad + col_left_pad[c + 1])
        .sum();
    let inter_row_gaps: f64 = (0..nrows.saturating_sub(1))
        .map(|r| row_bottom_pad[r] + inner_pad + row_top_pad[r + 1])
        .sum();

    // 9. Determine column widths, row heights, and figure size
    let (col_w, row_h, mut figure_width_pt, mut figure_height_pt) =
        if let Some((w_in, h_in)) = spec.size_in {
            let fw = inches_to_pt(w_in);
            let fh = inches_to_pt(h_in);
            let avail_w = (fw - fig_left - inter_col_gaps - fig_right).max(10.0);
            let avail_h = (fh - fig_top - inter_row_gaps - fig_bottom).max(10.0);
            let sum_wr: f64 = width_ratios.iter().sum();
            let sum_hr: f64 = height_ratios.iter().sum();
            let cw: Vec<f64> = width_ratios.iter().map(|r| avail_w * (r / sum_wr)).collect();
            let rh: Vec<f64> = height_ratios.iter().map(|r| avail_h * (r / sum_hr)).collect();
            (cw, rh, fw, fh)
        } else {
            let ref_w = inches_to_pt(spec.grid.ref_width_in);
            let ref_h = ref_w / spec.grid.ref_aspect;
            let cw: Vec<f64> = width_ratios.iter().map(|r| ref_w * r).collect();
            let rh: Vec<f64> = height_ratios.iter().map(|r| ref_h * r).collect();
            let total_cells_w: f64 = cw.iter().sum();
            let total_cells_h: f64 = rh.iter().sum();
            let mut fw = fig_left + total_cells_w + inter_col_gaps + fig_right;
            let mut fh = fig_top + total_cells_h + inter_row_gaps + fig_bottom;

            // Ensure figure-level outer legends or suptitle don't clip horizontally/vertically
            let min_fw = max_fig_outer_horiz_legend_w.max(suptitle_w) + 2.0 * outer_pad;
            if fw < min_fw {
                let extra = 0.5 * (min_fw - fw);
                fig_left += extra;
                fw = min_fw;
            }
            let min_fh = max_fig_outer_vert_legend_h + 2.0 * outer_pad;
            if fh < min_fh {
                let extra = 0.5 * (min_fh - fh);
                fig_top += extra;
                fh = min_fh;
            }
            (cw, rh, fw, fh)
        };

    // 10. Compute exact col_x and row_y
    let mut col_x = Vec::with_capacity(ncols);
    let mut cur_x = fig_left;
    for c in 0..ncols {
        col_x.push(cur_x);
        cur_x += col_w[c];
        if c + 1 < ncols {
            cur_x += col_right_pad[c] + inner_pad + col_left_pad[c + 1];
        }
    }

    let mut row_y = Vec::with_capacity(nrows);
    let mut cur_y = fig_top;
    for r in 0..nrows {
        row_y.push(cur_y);
        cur_y += row_h[r];
        if r + 1 < nrows {
            cur_y += row_bottom_pad[r] + inner_pad + row_top_pad[r + 1];
        }
    }

    // Clamp figure dimensions cleanly if size_in was tiny
    figure_width_pt = figure_width_pt.max(1.0);
    figure_height_pt = figure_height_pt.max(1.0);

    let grid_x0 = col_x[0];
    let grid_x1 = col_x[ncols - 1] + col_w[ncols - 1];
    let grid_y0 = row_y[0];
    let grid_y1 = row_y[nrows - 1] + row_h[nrows - 1];
    let grid_rect = Rect::new(grid_x0, grid_y0, grid_x1 - grid_x0, grid_y1 - grid_y0);

    // 11. Build AxesLayout for every axes
    let mut axes_layouts = Vec::with_capacity(n_axes);
    for (i, ax) in spec.axes.iter().enumerate() {
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;

        let px = col_x[c_start];
        let py = row_y[r_start];
        let pr = col_x[c_end] + col_w[c_end];
        let pb = row_y[r_end] + row_h[r_end];
        let cell_rect = Rect::new(px, py, (pr - px).max(1.0), (pb - py).max(1.0));

        let rb = &resolved_bounds[i];
        let plot_box = adjust_plot_box_for_axes(cell_rect, ax, rb.x_bounds, rb.y_bounds);
        let m = &metrics[i];

        let ox = (plot_box.x - (m.ytick_space + m.ylabel_space + m.panels.left + m.guides.left).max(m.first_xtick_half_w)).max(0.0);
        let oy = (plot_box.y - (m.twin_y_space + m.panels.top + m.guides.top + m.top_text_space).max(m.top_ytick_half_h)).max(0.0);
        let oright = (plot_box.right() + (m.twin_x_space + m.panels.right + m.guides.right).max(m.last_xtick_half_w)).min(figure_width_pt);
        let obottom = (plot_box.bottom() + (m.xtick_space + m.xlabel_space + m.panels.bottom + m.guides.bottom).max(m.bot_ytick_half_h)).min(figure_height_pt);
        let outer_box = Rect::new(
            ox,
            oy,
            (oright - ox).max(plot_box.width),
            (obottom - oy).max(plot_box.height),
        );

        let abc_label = abc_texts[i].as_ref().map(|text| {
            let loc = abc_loc.unwrap_or(AbcLocation::UpperLeftOuter);
            let (x, y, align) = match loc {
                AbcLocation::UpperLeftOuter => (
                    plot_box.x,
                    plot_box.y
                        - m.twin_y_space
                        - m.panels.top
                        - m.guides.top
                        - theme.title_pad
                        - 0.5 * m.top_text_h,
                    TextAlign::Left,
                ),
                AbcLocation::UpperLeftInner => {
                    (plot_box.x + 5.0, plot_box.y + 5.0 + 0.5 * m.abc_h, TextAlign::Left)
                }
                AbcLocation::UpperRightInner => (
                    plot_box.right() - 5.0,
                    plot_box.y + 5.0 + 0.5 * m.abc_h,
                    TextAlign::Right,
                ),
            };
            PositionedText {
                text: text.clone(),
                x,
                y,
                font_size: theme.abc_size,
                weight: theme.abc_weight,
                color: theme.title_color,
                align,
                rotation_deg: 0.0,
            }
        });

        let title = ax
            .config
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| {
                let outer_abc_offset =
                    if abc_label.is_some() && matches!(abc_loc, Some(AbcLocation::UpperLeftOuter)) {
                        m.abc_w + 4.0
                    } else {
                        0.0
                    };
                let tx = match ax.config.title_align {
                    TextAlign::Left => plot_box.x + outer_abc_offset,
                    TextAlign::Center => plot_box.center_x(),
                    TextAlign::Right => plot_box.right(),
                };
                let ty = plot_box.y
                    - m.twin_y_space
                    - m.panels.top
                    - m.guides.top
                    - theme.title_pad
                    - 0.5 * m.top_text_h;
                PositionedText {
                    text: text.to_string(),
                    x: tx,
                    y: ty,
                    font_size: theme.title_size,
                    weight: theme.title_weight,
                    color: theme.title_color,
                    align: ax.config.title_align,
                    rotation_deg: 0.0,
                }
            });

        let xlabel = if keep_xlabel[i] {
            ax.config
                .xlabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| PositionedText {
                    text: text.to_string(),
                    x: plot_box.center_x(),
                    y: plot_box.bottom() + m.xtick_space + theme.label_pad + 0.5 * m.xlabel_h,
                    font_size: theme.label_size,
                    weight: FontWeight::Normal,
                    color: theme.label_color,
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                })
        } else {
            None
        };

        let ylabel = if keep_ylabel[i] {
            ax.config
                .ylabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| PositionedText {
                    text: text.to_string(),
                    x: plot_box.x - m.ytick_space - theme.label_pad - 0.5 * m.ylabel_h,
                    y: plot_box.center_y(),
                    font_size: theme.label_size,
                    weight: FontWeight::Normal,
                    color: theme.label_color,
                    align: TextAlign::Center,
                    rotation_deg: -90.0,
                })
        } else {
            None
        };

        let twin_x = match (
            ax.twin_x.as_deref(),
            rb.twin_x_bounds,
            twin_x_ticks_all[i].as_ref(),
        ) {
            (Some(tx), Some(tb), Some(ticks)) => {
                let label = tx
                    .config
                    .ylabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|text| PositionedText {
                        text: text.to_string(),
                        x: plot_box.right()
                            + m.twin_x_tick_space
                            + theme.label_pad
                            + 0.5 * m.twin_x_label_h,
                        y: plot_box.center_y(),
                        font_size: theme.label_size,
                        weight: FontWeight::Normal,
                        color: theme.label_color,
                        align: TextAlign::Center,
                        rotation_deg: -90.0,
                    });
                Some(Box::new(TwinAxisLayout {
                    bounds: tb,
                    ticks: ticks.clone(),
                    label,
                }))
            }
            _ => None,
        };

        let twin_y = match (
            ax.twin_y.as_deref(),
            rb.twin_y_bounds,
            twin_y_ticks_all[i].as_ref(),
        ) {
            (Some(ty), Some(tb), Some(ticks)) => {
                let label = ty
                    .config
                    .xlabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|text| PositionedText {
                        text: text.to_string(),
                        x: plot_box.center_x(),
                        y: plot_box.y
                            - m.twin_y_tick_space
                            - theme.label_pad
                            - 0.5 * m.twin_y_label_h,
                        font_size: theme.label_size,
                        weight: FontWeight::Normal,
                        color: theme.label_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                    });
                Some(Box::new(TwinAxisLayout {
                    bounds: tb,
                    ticks: ticks.clone(),
                    label,
                }))
            }
            _ => None,
        };

        let mut panel_layouts = Vec::with_capacity(ax.panels.len());
        let mut p_right = plot_box.right() + m.twin_x_space;
        let mut p_left = plot_box.x - m.ytick_space - m.ylabel_space;
        let mut p_top = plot_box.y - m.twin_y_space;
        let mut p_bottom = plot_box.bottom() + m.xtick_space + m.xlabel_space;
        for (p_idx, panel) in ax.panels.iter().enumerate() {
            let pw = if panel.width_pt.is_finite() {
                panel.width_pt.max(1.0)
            } else {
                1.0
            };
            let pad = if panel.pad_pt.is_finite() {
                panel.pad_pt.max(0.0)
            } else {
                0.0
            };
            let panel_box = match panel.side {
                Side::Right => {
                    let r = Rect::new(p_right + pad, plot_box.y, pw, plot_box.height);
                    p_right += pad + pw;
                    r
                }
                Side::Left => {
                    let r = Rect::new(p_left - pad - pw, plot_box.y, pw, plot_box.height);
                    p_left -= pad + pw;
                    r
                }
                Side::Top => {
                    let r = Rect::new(plot_box.x, p_top - pad - pw, plot_box.width, pw);
                    p_top -= pad + pw;
                    r
                }
                Side::Bottom => {
                    let r = Rect::new(plot_box.x, p_bottom + pad, plot_box.width, pw);
                    p_bottom += pad + pw;
                    r
                }
            };
            let p_axes = build_panel_axes_layout(panel, &rb.panel_bounds[p_idx], panel_box, theme);
            panel_layouts.push(PanelLayout {
                side: panel.side,
                axes: Box::new(p_axes),
            });
        }

        axes_layouts.push(AxesLayout {
            axes_id: ax.id,
            plot_box,
            outer_box,
            x_bounds: rb.x_bounds,
            y_bounds: rb.y_bounds,
            z_bounds: rb.z_bounds,
            x_ticks: x_ticks_all[i].clone(),
            y_ticks: y_ticks_all[i].clone(),
            z_ticks: z_ticks_all[i].clone(),
            show_x_ticklabels: rb.show_x_ticklabels,
            show_y_ticklabels: rb.show_y_ticklabels,
            title,
            abc_label,
            xlabel,
            ylabel,
            twin_x,
            twin_y,
            panels: panel_layouts,
        });
    }

    // 12. Suptitle & spanning labels
    let suptitle = suptitle_clean.map(|text| {
        let min_x = outer_pad + 0.5 * suptitle_w;
        let max_x = figure_width_pt - outer_pad - 0.5 * suptitle_w;
        let sx = if min_x <= max_x {
            grid_rect.center_x().clamp(min_x, max_x)
        } else {
            0.5 * figure_width_pt
        };
        PositionedText {
            text: text.to_string(),
            x: sx,
            y: outer_pad + 0.5 * suptitle_h,
            font_size: theme.suptitle_size,
            weight: theme.suptitle_weight,
            color: theme.title_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
        }
    });

    let mut span_labels = Vec::new();
    if let Some(sx) = span_x_text {
        span_labels.push(PositionedText {
            text: sx,
            x: grid_rect.center_x(),
            y: grid_y1 + row_bottom_pad[nrows - 1] + theme.label_pad + 0.5 * span_x_h,
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
        });
    }
    if let Some(sy) = span_y_text {
        span_labels.push(PositionedText {
            text: sy,
            x: grid_x0 - col_left_pad[0] - theme.label_pad - 0.5 * span_y_h,
            y: grid_rect.center_y(),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: -90.0,
        });
    }

    // 13. Lay out all colorbars and legends with per-band cursors so multiple guides stack cleanly
    let mut axes_cursors: Vec<SideReservation> = (0..n_axes)
        .map(|i| {
            let m = &metrics[i];
            SideReservation {
                left: m.ytick_space + m.ylabel_space + m.panels.left,
                right: m.twin_x_space + m.panels.right,
                top: m.twin_y_space + m.panels.top,
                bottom: m.xtick_space + m.xlabel_space + m.panels.bottom,
            }
        })
        .collect();

    let mut gridspan_col_left_cursors = col_left_axes_pad.clone();
    let mut gridspan_col_right_cursors = col_right_axes_pad.clone();
    let mut gridspan_row_top_cursors = row_top_axes_pad.clone();
    let mut gridspan_row_bottom_cursors = row_bottom_axes_pad.clone();

    let mut fig_cursors = SideReservation {
        left: col_left_pad[0] + span_y_band,
        right: col_right_pad[ncols - 1],
        top: row_top_pad[0],
        bottom: row_bottom_pad[nrows - 1] + span_x_band,
    };

    let mut colorbars: Vec<ColorbarLayout> = Vec::new();
    let mut legends: Vec<LegendLayout> = Vec::new();

    for mg in &measured_guides {
        match mg {
            MeasuredGuide::Colorbar { target, measured } => {
                let anchor_rect = match *target {
                    ResolvedTarget::Axes(idx) => {
                        let pb = axes_layouts[idx].plot_box;
                        let cur = &axes_cursors[idx];
                        let r = Rect::new(
                            pb.x - cur.left,
                            pb.y - cur.top,
                            pb.width + cur.left + cur.right,
                            pb.height + cur.top + cur.bottom,
                        );
                        // Colorbars match plot_box parallel extent, while offset perpendicularly by cur
                        let aligned = match measured.side {
                            Side::Left | Side::Right => {
                                Rect::new(r.x, pb.y, r.width, pb.height)
                            }
                            Side::Top | Side::Bottom => {
                                Rect::new(pb.x, r.y, pb.width, r.height)
                            }
                        };
                        axes_cursors[idx].add(measured.side, measured.pad_pt + measured.total_extent_pt);
                        aligned
                    }
                    ResolvedTarget::GridSpan {
                        row_start,
                        row_end,
                        col_start,
                        col_end,
                    } => {
                        let sx = col_x[col_start];
                        let sr = col_x[col_end] + col_w[col_end];
                        let sy = row_y[row_start];
                        let sb = row_y[row_end] + row_h[row_end];
                        let amount = measured.pad_pt + measured.total_extent_pt;
                        
                        match measured.side {
                            Side::Left => {
                                let off = gridspan_col_left_cursors[col_start];
                                gridspan_col_left_cursors[col_start] += amount;
                                Rect::new(sx - off, sy, sr - sx + off, sb - sy)
                            }
                            Side::Right => {
                                let off = gridspan_col_right_cursors[col_end];
                                gridspan_col_right_cursors[col_end] += amount;
                                Rect::new(sx, sy, (sr - sx) + off, sb - sy)
                            }
                            Side::Top => {
                                let off = gridspan_row_top_cursors[row_start];
                                gridspan_row_top_cursors[row_start] += amount;
                                Rect::new(sx, sy - off, sr - sx, sb - sy + off)
                            }
                            Side::Bottom => {
                                let off = gridspan_row_bottom_cursors[row_end];
                                gridspan_row_bottom_cursors[row_end] += amount;
                                Rect::new(sx, sy, sr - sx, (sb - sy) + off)
                            }
                        }
                    }
                    ResolvedTarget::Figure => {
                        let amount = measured.pad_pt + measured.total_extent_pt;
                        
                        match measured.side {
                            Side::Left => {
                                let off = fig_cursors.left;
                                fig_cursors.left += amount;
                                Rect::new(grid_rect.x - off, grid_rect.y, grid_rect.width + off, grid_rect.height)
                            }
                            Side::Right => {
                                let off = fig_cursors.right;
                                fig_cursors.right += amount;
                                Rect::new(grid_rect.x, grid_rect.y, grid_rect.width + off, grid_rect.height)
                            }
                            Side::Top => {
                                let off = fig_cursors.top;
                                fig_cursors.top += amount;
                                Rect::new(grid_rect.x, grid_rect.y - off, grid_rect.width, grid_rect.height + off)
                            }
                            Side::Bottom => {
                                let off = fig_cursors.bottom;
                                fig_cursors.bottom += amount;
                                Rect::new(grid_rect.x, grid_rect.y, grid_rect.width, grid_rect.height + off)
                            }
                        }
                    }
                };
                colorbars.push(layout_colorbar(measured, anchor_rect, theme));
            }
            MeasuredGuide::Legend { target, measured } => {
                if measured.box_width <= 0.0 && measured.box_height <= 0.0 {
                    continue;
                }
                let outer_side = legend_outer_side(measured.loc);
                let mut ll = match (*target, outer_side) {
                    // Inner legend
                    (ResolvedTarget::Axes(idx), None) => {
                        layout_legend(measured, axes_layouts[idx].plot_box, theme)
                    }
                    (
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        },
                        None,
                    ) => {
                        let sx = col_x[col_start];
                        let sr = col_x[col_end] + col_w[col_end];
                        let sy = row_y[row_start];
                        let sb = row_y[row_end] + row_h[row_end];
                        layout_legend(measured, Rect::new(sx, sy, sr - sx, sb - sy), theme)
                    }
                    (ResolvedTarget::Figure, None) => layout_legend(measured, grid_rect, theme),

                    // Outer legend
                    (ResolvedTarget::Axes(idx), Some(side)) => {
                        let pb = axes_layouts[idx].plot_box;
                        let cur = &axes_cursors[idx];
                        let anchor = match side {
                            Side::Left | Side::Right => Rect::new(
                                pb.x - cur.left,
                                pb.y,
                                pb.width + cur.left + cur.right,
                                pb.height,
                            ),
                            Side::Top | Side::Bottom => Rect::new(
                                pb.x,
                                pb.y - cur.top,
                                pb.width,
                                pb.height + cur.top + cur.bottom,
                            ),
                        };
                        let ext = match side {
                            Side::Left | Side::Right => measured.box_width,
                            Side::Top | Side::Bottom => measured.box_height,
                        };
                        axes_cursors[idx].add(side, measured.pad_pt + ext);
                        layout_legend(measured, anchor, theme)
                    }
                    (
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        },
                        Some(side),
                    ) => {
                        let sx = col_x[col_start];
                        let sr = col_x[col_end] + col_w[col_end];
                        let sy = row_y[row_start];
                        let sb = row_y[row_end] + row_h[row_end];
                        let ext = match side {
                            Side::Left | Side::Right => measured.box_width,
                            Side::Top | Side::Bottom => measured.box_height,
                        };
                        let amount = measured.pad_pt + ext;
                        let anchor = match side {
                            Side::Left => {
                                let off = gridspan_col_left_cursors[col_start];
                                gridspan_col_left_cursors[col_start] += amount;
                                Rect::new(sx - off, sy, sr - sx + off, sb - sy)
                            }
                            Side::Right => {
                                let off = gridspan_col_right_cursors[col_end];
                                gridspan_col_right_cursors[col_end] += amount;
                                Rect::new(sx, sy, (sr - sx) + off, sb - sy)
                            }
                            Side::Top => {
                                let off = gridspan_row_top_cursors[row_start];
                                gridspan_row_top_cursors[row_start] += amount;
                                Rect::new(sx, sy - off, sr - sx, sb - sy + off)
                            }
                            Side::Bottom => {
                                let off = gridspan_row_bottom_cursors[row_end];
                                gridspan_row_bottom_cursors[row_end] += amount;
                                Rect::new(sx, sy, sr - sx, (sb - sy) + off)
                            }
                        };
                        layout_legend(measured, anchor, theme)
                    }
                    (ResolvedTarget::Figure, Some(side)) => {
                        let ext = match side {
                            Side::Left | Side::Right => measured.box_width,
                            Side::Top | Side::Bottom => measured.box_height,
                        };
                        let amount = measured.pad_pt + ext;
                        let anchor = match side {
                            Side::Left => {
                                let off = fig_cursors.left;
                                fig_cursors.left += amount;
                                Rect::new(grid_rect.x - off, grid_rect.y, grid_rect.width + off, grid_rect.height)
                            }
                            Side::Right => {
                                let off = fig_cursors.right;
                                fig_cursors.right += amount;
                                Rect::new(grid_rect.x, grid_rect.y, grid_rect.width + off, grid_rect.height)
                            }
                            Side::Top => {
                                let off = fig_cursors.top;
                                fig_cursors.top += amount;
                                Rect::new(grid_rect.x, grid_rect.y - off, grid_rect.width, grid_rect.height + off)
                            }
                            Side::Bottom => {
                                let off = fig_cursors.bottom;
                                fig_cursors.bottom += amount;
                                Rect::new(grid_rect.x, grid_rect.y, grid_rect.width, grid_rect.height + off)
                            }
                        };
                        layout_legend(measured, anchor, theme)
                    }
                };

                // Clamp legend box inside figure canvas if outer legend slightly overflows
                let clamped_x = ll
                    .box_rect
                    .x
                    .clamp(0.0, (figure_width_pt - ll.box_rect.width).max(0.0));
                let clamped_y = ll
                    .box_rect
                    .y
                    .clamp(0.0, (figure_height_pt - ll.box_rect.height).max(0.0));
                if (clamped_x - ll.box_rect.x).abs() > 1e-6 || (clamped_y - ll.box_rect.y).abs() > 1e-6
                {
                    let clamped_rect = Rect::new(
                        clamped_x,
                        clamped_y,
                        ll.box_rect.width,
                        ll.box_rect.height,
                    );
                    ll = layout_legend_in_box(measured, clamped_rect, theme);
                }
                legends.push(ll);
            }
        }
    }

    Ok(LayoutResult {
        figure_width_pt,
        figure_height_pt,
        dpi: spec.dpi,
        suptitle,
        axes: axes_layouts,
        span_labels,
        colorbars,
        legends,
    })
}
