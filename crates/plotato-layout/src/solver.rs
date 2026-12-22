use crate::LayoutError;
use crate::bounds::{
    ResolvedAxesBounds, cells_overlap_cols, cells_overlap_rows, filter_ticks_to_spine_bounds,
    hides_cartesian_ticks, is_pie_only, resolve_all_bounds,
};
use crate::guides::{
    MeasuredColorbar, MeasuredLegend, is_outer_legend, layout_colorbar, layout_legend,
    layout_legend_in_box, measure_colorbar, measure_legend,
};
use crate::types::{
    AxesLayout, ColorbarLayout, InsetLayout, LayoutResult, LegendLayout, PanelLayout,
    PositionedText, Rect, SecondaryAxisLayout, TwinAxisLayout, resolve_spine_coord,
    resolve_x_tick_label_sides, resolve_x_tick_sides, resolve_y_tick_label_sides,
    resolve_y_tick_sides,
};
use plotato_core::{
    AbcLocation, AxesProjection, AxesSpec, FigureSpec, FormatterSpec, GuideAlign, GuideSpec,
    GuideTarget, InsetSpec, LegendLocation, LocatorSpec, PanelSpec, ScaleKind, SecondaryAxisSpec,
    SeriesSpec, ShareMode, Side, SpineOffset, Tick, TickLoc, TickResult, TwinKind, compute_ticks,
    compute_ticks_with_spec, format_tick, format_tick_with_spec, scale_forward,
};
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, inches_to_pt};

#[inline]
fn measure_text(text: &str, font_size_pt: f64, bold: bool, theme: &Theme) -> (f64, f64) {
    let stack = theme.font_family_stack();
    crate::measure_text_for_mode(
        text,
        font_size_pt,
        bold,
        stack.as_ref(),
        crate::active_layout_text_mode(),
    )
}

#[inline]
fn effective_label_pad_x(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .label_pad_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.label_pad)
}

#[inline]
fn effective_label_pad_y(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .label_pad_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.label_pad)
}

#[inline]
fn effective_abc_size(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .abc_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.abc_size)
}

#[inline]
fn effective_abc_color(ax: &AxesSpec, theme: &Theme) -> plotato_style::Color {
    ax.config
        .abc_color
        .or(theme.abc_color)
        .unwrap_or(theme.title_color)
}

#[inline]
fn effective_title_weight(ax: &AxesSpec, theme: &Theme) -> FontWeight {
    ax.config.title_weight.unwrap_or(theme.title_weight)
}

#[inline]
fn effective_title_color(ax: &AxesSpec, theme: &Theme) -> plotato_style::Color {
    ax.config.title_color.unwrap_or(theme.title_color)
}

#[derive(Debug, Clone)]
enum MeasuredGuide {
    Colorbar {
        target: ResolvedTarget,
        target_axes_id: Option<usize>,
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

    fn max_side(&mut self, side: Side, amount: f64) {
        match side {
            Side::Left => self.left = self.left.max(amount),
            Side::Right => self.right = self.right.max(amount),
            Side::Top => self.top = self.top.max(amount),
            Side::Bottom => self.bottom = self.bottom.max(amount),
        }
    }
}

const GUIDE_TRACK_GAP_PT: f64 = 4.0;

#[derive(Debug, Clone, Default)]
struct GuideTrack {
    spans: Vec<(f64, f64)>,
    max_depth: f64,
}

#[derive(Debug, Clone, Default)]
struct GuideTrackPacker {
    tracks: Vec<GuideTrack>,
}

impl GuideTrackPacker {
    fn place(&mut self, span: (f64, f64), depth: f64) -> usize {
        let (s, e) = (span.0.min(span.1), span.0.max(span.1));
        for (idx, track) in self.tracks.iter_mut().enumerate() {
            let fits = track
                .spans
                .iter()
                .all(|&(ts, te)| e + GUIDE_TRACK_GAP_PT <= ts || s >= te + GUIDE_TRACK_GAP_PT);
            if fits {
                track.spans.push((s, e));
                track.max_depth = track.max_depth.max(depth);
                return idx;
            }
        }
        self.tracks.push(GuideTrack {
            spans: vec![(s, e)],
            max_depth: depth,
        });
        self.tracks.len() - 1
    }

    fn track_offset(&self, track_idx: usize) -> f64 {
        self.tracks[..track_idx].iter().map(|t| t.max_depth).sum()
    }

    fn total_depth(&self) -> f64 {
        self.tracks.iter().map(|t| t.max_depth).sum()
    }
}

#[derive(Debug, Clone, Default)]
struct SideTrackPackers {
    left: GuideTrackPacker,
    right: GuideTrackPacker,
    top: GuideTrackPacker,
    bottom: GuideTrackPacker,
}

impl SideTrackPackers {
    fn for_side(&self, side: Side) -> &GuideTrackPacker {
        match side {
            Side::Left => &self.left,
            Side::Right => &self.right,
            Side::Top => &self.top,
            Side::Bottom => &self.bottom,
        }
    }

    fn for_side_mut(&mut self, side: Side) -> &mut GuideTrackPacker {
        match side {
            Side::Left => &mut self.left,
            Side::Right => &mut self.right,
            Side::Top => &mut self.top,
            Side::Bottom => &mut self.bottom,
        }
    }
}

fn aligned_interval(parallel_len: f64, span_len: f64, align: GuideAlign) -> (f64, f64) {
    let l = parallel_len.max(1.0);
    let s = span_len.max(0.0);
    match align {
        GuideAlign::Start => (0.0, s),
        GuideAlign::Center => (0.5 * (l - s), 0.5 * (l + s)),
        GuideAlign::End => (l - s, l),
    }
}

fn colorbar_parallel_span(mc: &MeasuredColorbar, parallel_len: f64) -> (f64, f64) {
    let frac = mc
        .length_frac
        .filter(|f| f.is_finite() && *f > 0.0)
        .map(|f| f.clamp(0.05, 1.0))
        .unwrap_or(1.0);
    let len = (parallel_len * frac).max(1.0);
    aligned_interval(parallel_len, len, mc.align)
}

fn legend_parallel_span(ml: &MeasuredLegend, side: Side, parallel_len: f64) -> (f64, f64) {
    let len = match side {
        Side::Top | Side::Bottom => ml.box_width,
        Side::Left | Side::Right => ml.box_height,
    };
    aligned_interval(parallel_len, len, ml.align)
}

fn twin_active_side(twin: &AxesSpec, kind: TwinKind) -> Side {
    match kind {
        TwinKind::TwinX => {
            if let Some(s @ (Side::Left | Side::Right)) = twin.config.y_tick_loc {
                return s;
            }
            if let Some(off) = twin
                .config
                .spine_offsets
                .iter()
                .rev()
                .find(|o| matches!(o.side, Side::Left | Side::Right))
            {
                return off.side;
            }
            Side::Right
        }
        TwinKind::TwinY => {
            if let Some(s @ (Side::Top | Side::Bottom)) = twin.config.x_tick_loc {
                return s;
            }
            if let Some(off) = twin
                .config
                .spine_offsets
                .iter()
                .rev()
                .find(|o| matches!(o.side, Side::Top | Side::Bottom))
            {
                return off.side;
            }
            Side::Top
        }
    }
}

/// Outward distance beyond `plot_box` edge on `side`: returns `(fixed_pt, frac_of_plot_dim)`, both >= 0.
fn spine_outward_pt_and_frac(side: Side, offsets: &[SpineOffset]) -> (f64, f64) {
    if let Some(off) = offsets.iter().rev().find(|o| o.side == side) {
        if let Some(f) = off.axes_frac.filter(|v| v.is_finite()) {
            let frac = match side {
                Side::Left | Side::Bottom => (-f).max(0.0),
                Side::Right | Side::Top => (f - 1.0).max(0.0),
            };
            return (0.0, frac);
        }
        if let Some(pt) = off.outward_pt.filter(|v| v.is_finite()) {
            return (pt.max(0.0), 0.0);
        }
    }
    (0.0, 0.0)
}

fn max_outward_fracs_for_axes(ax: &AxesSpec) -> (f64, f64, f64, f64) {
    let mut left = spine_outward_pt_and_frac(Side::Left, &ax.config.spine_offsets).1;
    let mut right = spine_outward_pt_and_frac(Side::Right, &ax.config.spine_offsets).1;
    let mut top = spine_outward_pt_and_frac(Side::Top, &ax.config.spine_offsets).1;
    let mut bottom = spine_outward_pt_and_frac(Side::Bottom, &ax.config.spine_offsets).1;

    let mut accumulate_twin = |twin: &AxesSpec, kind: TwinKind| {
        let side = twin_active_side(twin, kind);
        let (_, f) = spine_outward_pt_and_frac(side, &twin.config.spine_offsets);
        match side {
            Side::Left => left = left.max(f),
            Side::Right => right = right.max(f),
            Side::Top => top = top.max(f),
            Side::Bottom => bottom = bottom.max(f),
        }
    };
    if let Some(tx) = ax.twin_x.as_deref() {
        accumulate_twin(tx, TwinKind::TwinX);
    }
    if let Some(ty) = ax.twin_y.as_deref() {
        accumulate_twin(ty, TwinKind::TwinY);
    }
    for twin in &ax.extra_twins {
        let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
        accumulate_twin(twin, kind);
    }
    (left, right, top, bottom)
}

fn effective_xlabel_rotation(ax: &AxesSpec) -> f64 {
    ax.config
        .xlabel_rotation
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
}

fn effective_ylabel_rotation(ax: &AxesSpec) -> f64 {
    ax.config
        .ylabel_rotation
        .filter(|v| v.is_finite())
        .unwrap_or(-90.0)
}

/// Horizontal and vertical bounding-box extents `(rot_w, rot_h)` of a `(w, h)` text label
/// rotated by `rotation_deg` in screen space.
///
/// Exact identities:
/// - `rotation_deg = 0.0` (default xlabel) -> `(w, h)` (vertical extent `h`)
/// - `rotation_deg = -90.0` (default ylabel) -> `(h, w)` (horizontal extent `h`)
fn rotated_label_extents(w: f64, h: f64, rotation_deg: f64) -> (f64, f64) {
    if rotation_deg.abs() <= 1e-9 {
        return (w, h);
    }
    if (rotation_deg.abs() - 90.0).abs() <= 1e-9 {
        return (h, w);
    }
    let (sin_r, cos_r) = rotation_deg.to_radians().sin_cos();
    let rot_w = w * cos_r.abs() + h * sin_r.abs();
    let rot_h = w * sin_r.abs() + h * cos_r.abs();
    (rot_w, rot_h)
}

fn measure_twin_chrome(
    twin: &AxesSpec,
    kind: TwinKind,
    ticks: &TickResult,
    theme: &Theme,
) -> (f64, f64, f64) {
    let (tick_dir, tick_len, tick_fs, label_opt, label_fs) = match kind {
        TwinKind::TwinX => (
            twin.config.tick_dir_y.unwrap_or(theme.tick_direction),
            twin.config
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size),
            twin.config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
            twin.config
                .ylabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
            twin.config
                .ylabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size),
        ),
        TwinKind::TwinY => (
            twin.config.tick_dir_x.unwrap_or(theme.tick_direction),
            twin.config
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size),
            twin.config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
            twin.config
                .xlabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
            twin.config
                .xlabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size),
        ),
    };
    let tick_mark = tick_mark_outward_dir_len(tick_dir, tick_len);
    let tick_space = if !ticks.major.is_empty() {
        let max_dim = match kind {
            TwinKind::TwinX => ticks
                .major
                .iter()
                .map(|t| measure_text(&t.label, tick_fs, false, theme).0)
                .fold(0.0_f64, f64::max),
            TwinKind::TwinY => ticks
                .major
                .iter()
                .map(|t| measure_text(&t.label, tick_fs, false, theme).1)
                .fold(0.0_f64, f64::max),
        };
        tick_mark + theme.tick_major_pad + max_dim
    } else {
        0.0
    };
    let (label_space, label_h) = if let Some(lbl) = label_opt {
        let (w, h) = measure_text(lbl, label_fs, false, theme);
        let extent = match kind {
            TwinKind::TwinX => {
                let (rot_w, _) = rotated_label_extents(w, h, effective_ylabel_rotation(twin));
                rot_w
            }
            TwinKind::TwinY => {
                let (_, rot_h) = rotated_label_extents(w, h, effective_xlabel_rotation(twin));
                rot_h
            }
        };
        (theme.label_pad + extent, extent)
    } else {
        (0.0, 0.0)
    };
    (tick_space, label_space, label_h)
}

fn build_twin_axis_layout(
    twin: &AxesSpec,
    kind: TwinKind,
    bounds: (f64, f64),
    ticks: &TickResult,
    plot_box: Rect,
    theme: &Theme,
) -> TwinAxisLayout {
    let side = twin_active_side(twin, kind);
    let spine_pos = resolve_spine_coord(plot_box, side, &twin.config.spine_offsets);
    let (tick_space, _, label_h) = measure_twin_chrome(twin, kind, ticks, theme);
    let label = match kind {
        TwinKind::TwinX => twin
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| {
                let x = match side {
                    Side::Left => spine_pos - tick_space - theme.label_pad - 0.5 * label_h,
                    _ => spine_pos + tick_space + theme.label_pad + 0.5 * label_h,
                };
                PositionedText {
                    text: text.to_string(),
                    x,
                    y: plot_box.center_y(),
                    font_size: twin
                        .config
                        .ylabel_size
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .unwrap_or(theme.label_size),
                    weight: FontWeight::Normal,
                    color: twin
                        .config
                        .ylabel_color
                        .or(twin.config.y_color)
                        .unwrap_or(theme.label_color),
                    align: TextAlign::Center,
                    rotation_deg: effective_ylabel_rotation(twin),
                }
            }),
        TwinKind::TwinY => twin
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| {
                let y = match side {
                    Side::Bottom => spine_pos + tick_space + theme.label_pad + 0.5 * label_h,
                    _ => spine_pos - tick_space - theme.label_pad - 0.5 * label_h,
                };
                PositionedText {
                    text: text.to_string(),
                    x: plot_box.center_x(),
                    y,
                    font_size: twin
                        .config
                        .xlabel_size
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .unwrap_or(theme.label_size),
                    weight: FontWeight::Normal,
                    color: twin
                        .config
                        .xlabel_color
                        .or(twin.config.x_color)
                        .unwrap_or(theme.label_color),
                    align: TextAlign::Center,
                    rotation_deg: effective_xlabel_rotation(twin),
                }
            }),
    };
    TwinAxisLayout {
        bounds,
        ticks: ticks.clone(),
        label,
        axes_id: twin.id,
        kind: Some(kind),
        side: Some(side),
        spine_pos_pt: Some(spine_pos),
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
    ax.extra_twins.iter().any(|t| axes_contains_id(t, id))
        || ax.panels.iter().any(|p| axes_contains_id(&p.axes, id))
        || ax.insets.iter().any(|ins| axes_contains_id(&ins.axes, id))
}

fn find_subaxes_plot_box(layout: &AxesLayout, target_id: usize) -> Option<Rect> {
    if layout.axes_id == target_id {
        return Some(layout.plot_box);
    }
    for p in &layout.panels {
        if let Some(r) = find_subaxes_plot_box(&p.axes, target_id) {
            return Some(r);
        }
    }
    for ins in &layout.insets {
        if let Some(r) = find_subaxes_plot_box(&ins.axes, target_id) {
            return Some(r);
        }
    }
    None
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

#[allow(clippy::too_many_arguments)]
fn build_ticks(
    bounds: (f64, f64),
    scale: &ScaleKind,
    custom_ticks: Option<&Vec<f64>>,
    custom_labels: Option<&Vec<String>>,
    bar_cat_ticks: Option<(&[f64], &[String])>,
    locator: Option<&LocatorSpec>,
    formatter: Option<&FormatterSpec>,
    target_count: usize,
) -> TickResult {
    let hide_all_labels = custom_labels.is_some_and(|lbls| lbls.is_empty());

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
                let label = if hide_all_labels {
                    String::new()
                } else {
                    custom_labels
                        .and_then(|lbls| lbls.get(i))
                        .cloned()
                        .unwrap_or_else(|| match formatter {
                            Some(fmt) => format_tick_with_spec(v, scale, step, fmt, i),
                            None => format_tick(v, scale, step),
                        })
                };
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
        && !cats.is_empty()
    {
        let major = cats
            .iter()
            .enumerate()
            .map(|(i, cat)| {
                let label = if hide_all_labels {
                    String::new()
                } else {
                    custom_labels
                        .and_then(|lbls| lbls.get(i))
                        .cloned()
                        .unwrap_or_else(|| cat.clone())
                };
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
        && !positions.is_empty()
        && positions.len() == labels.len()
        && (custom_labels.is_none() || hide_all_labels)
    {
        let major = positions
            .iter()
            .zip(labels.iter())
            .filter(|(p, _)| p.is_finite())
            .map(|(&p, lbl)| Tick {
                value: p,
                label: if hide_all_labels {
                    String::new()
                } else {
                    lbl.clone()
                },
                is_major: true,
            })
            .collect();
        return TickResult {
            major,
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let mut result = compute_ticks_with_spec(
        bounds.0,
        bounds.1,
        scale,
        target_count.max(2),
        locator,
        formatter,
    );
    if let Some(lbls) = custom_labels {
        if lbls.is_empty() {
            for tick in &mut result.major {
                tick.label.clear();
            }
        } else {
            for (i, tick) in result.major.iter_mut().enumerate() {
                if let Some(l) = lbls.get(i) {
                    tick.label = l.clone();
                }
            }
        }
    }
    result
}

fn bar_category_ticks_for_axis(
    ax: &AxesSpec,
    want_horizontal: bool,
) -> Option<(&[f64], &[String])> {
    for s in &ax.series {
        if let SeriesSpec::Bar {
            positions,
            horizontal,
            category_labels: Some(labels),
            ..
        } = s
            && *horizontal == want_horizontal
            && !labels.is_empty()
            && positions.len() == labels.len()
        {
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

/// Returns `true` when `s` is an UltraPlot-style auto-incrementing abc template
/// (e.g. `"a"`, `"a."`, `"(a)"`, `"A."`, `"1."`) rather than a literal custom label
/// like `"Custom"` or `"Panel X"`.
fn is_abc_style_template(s: &str) -> bool {
    let mut alnum = s.chars().filter(|c| c.is_alphanumeric());
    matches!((alnum.next(), alnum.next()), (Some('a' | 'A' | '1'), None))
}

/// Matplotlib/UltraPlot-aligned `AutoLocator` target tick count from axis length in `pt`.
/// Returns `nbins + 1` where `nbins = floor(len_pt / (font_size * factor)).clamp(2, 9)`.
fn auto_tick_target(axis_len_pt: f64, tick_font_size: f64, is_x: bool) -> usize {
    let factor = if is_x { 3.0 } else { 2.0 };
    let denom = tick_font_size.max(4.0) * factor;
    let nbins = (axis_len_pt / denom).floor().clamp(2.0, 9.0) as usize;
    nbins + 1
}

fn compute_panel_gap_pt(
    panel: &PanelSpec,
    host_ax: &AxesSpec,
    host_m: &AxesMetrics,
    theme: &Theme,
) -> f64 {
    let base_pad = if panel.pad_pt.is_finite() {
        panel.pad_pt.max(0.0)
    } else {
        0.0
    };
    if base_pad <= 0.0 {
        return 0.0;
    }
    let default_pad = theme.panel_pad_em * theme.font_size;
    let tick_mark = tick_mark_outward(theme);
    let (digit_w, tick_h) = measure_text("0", theme.tick_label_size, false, theme);
    let hide_panel_ticks = hides_cartesian_ticks(&panel.axes);
    let facing_clearance = match panel.side {
        Side::Right => {
            let host_overhang = host_m.last_xtick_half_w.max(0.5 * digit_w);
            let panel_overhang = 0.5 * digit_w;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share && !hide_panel_ticks {
                c = c.max(tick_mark + theme.tick_major_pad + 3.0 * digit_w);
            }
            c
        }
        Side::Left => {
            let host_overhang = host_m.first_xtick_half_w.max(0.5 * digit_w);
            let panel_overhang = 0.5 * digit_w;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share
                && host_m.ytick_space > 0.0
                && resolve_wcs_tick_placement(host_ax).y_tick_loc != Some(Side::Right)
            {
                c = c.max(host_m.ytick_space);
            }
            c
        }
        Side::Top => {
            let host_overhang = host_m.top_ytick_half_h.max(0.5 * tick_h);
            let panel_overhang = 0.5 * tick_h;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share && !hide_panel_ticks {
                c = c.max(tick_mark + theme.tick_major_pad + tick_h);
            }
            c
        }
        Side::Bottom => {
            let host_overhang = host_m.bot_ytick_half_h.max(0.5 * tick_h);
            let panel_overhang = 0.5 * tick_h;
            let mut c = tick_mark.max(host_overhang + panel_overhang);
            if !panel.share
                && host_m.xtick_space > 0.0
                && resolve_wcs_tick_placement(host_ax).x_tick_loc != Some(Side::Top)
            {
                c = c.max(host_m.xtick_space);
            }
            c
        }
    };
    base_pad.max(default_pad + facing_clearance)
}

fn panel_outer_extra_pt(panel: &PanelSpec, theme: &Theme) -> f64 {
    let ax = &panel.axes;
    match panel.side {
        Side::Top => {
            let is_bold_title = theme.title_weight == FontWeight::Bold;
            let mut title_h = 0.0_f64;
            for opt_t in [
                ax.config.title.as_deref(),
                ax.config.ltitle.as_deref(),
                ax.config.rtitle.as_deref(),
            ] {
                if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
                    let (_, h) = measure_text(t, theme.title_size, is_bold_title, theme);
                    title_h = title_h.max(h);
                }
            }
            let title_space = if title_h > 0.0 {
                effective_title_pad(ax, theme) + title_h
            } else {
                0.0
            };
            let top_ticks_space = if resolve_wcs_tick_placement(ax).x_tick_loc == Some(Side::Top) {
                let (_, tick_h) = measure_text("0", theme.tick_label_size, false, theme);
                tick_mark_outward(theme) + theme.tick_major_pad + tick_h
            } else {
                0.0
            };
            title_space + top_ticks_space
        }
        Side::Bottom => ax
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|t| theme.label_pad + measure_text(t, theme.label_size, false, theme).1)
            .unwrap_or(0.0),
        Side::Left | Side::Right => ax
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|t| theme.label_pad + measure_text(t, theme.label_size, false, theme).1)
            .unwrap_or(0.0),
    }
}

#[allow(clippy::type_complexity)]
fn detect_span_labels(
    spec: &FigureSpec,
    _bounds: &[ResolvedAxesBounds],
) -> (
    Option<(String, f64)>,
    Option<(String, f64)>,
    Vec<bool>,
    Vec<bool>,
) {
    let n = spec.axes.len();
    let mut keep_xlabel = vec![true; n];
    let mut keep_ylabel = vec![true; n];
    let mut span_x_text: Option<(String, f64)> = None;
    let mut span_y_text: Option<(String, f64)> = None;

    let share_x_lvl = spec.grid.share_x_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_x == ShareMode::None {
            0
        } else {
            3
        },
    );
    let share_y_lvl = spec.grid.share_y_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_y == ShareMode::None {
            0
        } else {
            3
        },
    );

    // At share >= 1 ("labels", "limits", True/3, "all"/4), suppress interior duplicate
    // xlabels/ylabels on axes that have a cartesian neighbor below (for x) or to the left (for y).
    if share_x_lvl >= 1 {
        for (idx, ax) in spec.axes.iter().enumerate() {
            if !matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) || is_pie_only(ax)
            {
                continue;
            }
            let has_xlabel = ax
                .config
                .xlabel
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            if !has_xlabel {
                continue;
            }
            let has_below_with_xlabel = spec.axes.iter().enumerate().any(|(j, other)| {
                j != idx
                    && matches!(
                        other.projection,
                        AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
                    )
                    && !is_pie_only(other)
                    && other.cell.row >= ax.cell.row + ax.cell.rowspan
                    && cells_overlap_cols(ax, other)
                    && other
                        .config
                        .xlabel
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
            });
            if has_below_with_xlabel {
                keep_xlabel[idx] = false;
            }
        }
    }

    if share_y_lvl >= 1 {
        for (idx, ax) in spec.axes.iter().enumerate() {
            if !matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) || is_pie_only(ax)
            {
                continue;
            }
            let has_ylabel = ax
                .config
                .ylabel
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            if !has_ylabel {
                continue;
            }
            let has_left_with_ylabel = spec.axes.iter().enumerate().any(|(j, other)| {
                j != idx
                    && matches!(
                        other.projection,
                        AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
                    )
                    && !is_pie_only(other)
                    && other.cell.col + other.cell.colspan <= ax.cell.col
                    && cells_overlap_rows(ax, other)
                    && other
                        .config
                        .ylabel
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
            });
            if has_left_with_ylabel {
                keep_ylabel[idx] = false;
            }
        }
    }

    let allow_span_x = spec.grid.span_x && spec.grid.share_x_level != Some(0);
    let allow_span_y = spec.grid.span_y && spec.grid.share_y_level != Some(0);

    if allow_span_x {
        let bottom_indices: Vec<usize> = spec
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| ax.cell.row + ax.cell.rowspan == spec.grid.nrows)
            .map(|(i, _)| i)
            .collect();

        if bottom_indices.len() >= 2 {
            let mut candidate: Option<(&str, f64)> = None;
            let mut valid = true;
            let mut match_count = 0usize;
            for &idx in &bottom_indices {
                let ax_i = &spec.axes[idx];
                match ax_i
                    .config
                    .xlabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(lbl) => {
                        let rot = effective_xlabel_rotation(ax_i);
                        if let Some((prev_lbl, prev_rot)) = candidate {
                            if prev_lbl != lbl || (prev_rot - rot).abs() > 1e-6 {
                                valid = false;
                                break;
                            }
                        } else {
                            candidate = Some((lbl, rot));
                        }
                        match_count += 1;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid
                && match_count >= 2
                && let Some((lbl, rot)) = candidate
            {
                span_x_text = Some((lbl.to_string(), rot));
                for &idx in &bottom_indices {
                    keep_xlabel[idx] = false;
                }
                // Suppress identical redundant xlabels on all other axes too (e.g. unshared span=True)
                for (idx, ax) in spec.axes.iter().enumerate() {
                    if ax.config.xlabel.as_deref().map(str::trim) == Some(lbl)
                        && (effective_xlabel_rotation(ax) - rot).abs() <= 1e-6
                    {
                        keep_xlabel[idx] = false;
                    }
                }
            }
        }
    }

    if allow_span_y {
        let left_indices: Vec<usize> = spec
            .axes
            .iter()
            .enumerate()
            .filter(|(_, ax)| ax.cell.col == 0)
            .map(|(i, _)| i)
            .collect();

        if left_indices.len() >= 2 {
            let mut candidate: Option<(&str, f64)> = None;
            let mut valid = true;
            let mut match_count = 0usize;
            for &idx in &left_indices {
                let ax_i = &spec.axes[idx];
                match ax_i
                    .config
                    .ylabel
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(lbl) => {
                        let rot = effective_ylabel_rotation(ax_i);
                        if let Some((prev_lbl, prev_rot)) = candidate {
                            if prev_lbl != lbl || (prev_rot - rot).abs() > 1e-6 {
                                valid = false;
                                break;
                            }
                        } else {
                            candidate = Some((lbl, rot));
                        }
                        match_count += 1;
                    }
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid
                && match_count >= 2
                && let Some((lbl, rot)) = candidate
            {
                span_y_text = Some((lbl.to_string(), rot));
                for &idx in &left_indices {
                    keep_ylabel[idx] = false;
                }
                // Suppress identical redundant ylabels on all other axes too (e.g. unshared span=True)
                for (idx, ax) in spec.axes.iter().enumerate() {
                    if ax.config.ylabel.as_deref().map(str::trim) == Some(lbl)
                        && (effective_ylabel_rotation(ax) - rot).abs() <= 1e-6
                    {
                        keep_ylabel[idx] = false;
                    }
                }
            }
        }
    }

    (span_x_text, span_y_text, keep_xlabel, keep_ylabel)
}

#[derive(Debug, Clone)]
struct SecondaryAxisMetric {
    side: Side,
    ticks: Vec<(f64, String)>,
    tick_space: f64,
    label: Option<String>,
    label_h: f64,
    label_space: f64,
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
    twin_side_space: SideReservation,
    main_spine_out: SideReservation,
    sec_axes: SideReservation,
    sec_axis_metrics: Vec<SecondaryAxisMetric>,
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
    extra_pad: SideReservation,
    inset_overhang: SideReservation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WcsTickPlacement {
    x_tick_loc: Option<Side>,
    y_tick_loc: Option<Side>,
    show_x_ticklabels: bool,
    show_y_ticklabels: bool,
    x_use_top_ticks: bool,
    y_use_right_ticks: bool,
    x_extra_top_ticks: bool,
    y_extra_right_ticks: bool,
}

fn resolve_wcs_tick_placement(ax: &AxesSpec) -> WcsTickPlacement {
    let AxesProjection::Wcs(wcs) = &ax.projection else {
        let x_tick_loc = match ax.config.xtick_loc {
            Some(TickLoc::Top) => Some(Side::Top),
            Some(TickLoc::Bottom) => Some(Side::Bottom),
            Some(TickLoc::Both) | Some(TickLoc::Neither) => None,
            _ => ax.config.x_tick_loc,
        };
        let y_tick_loc = match ax.config.ytick_loc {
            Some(TickLoc::Right) => Some(Side::Right),
            Some(TickLoc::Left) => Some(Side::Left),
            Some(TickLoc::Both) | Some(TickLoc::Neither) => None,
            _ => ax.config.y_tick_loc,
        };
        return WcsTickPlacement {
            x_tick_loc,
            y_tick_loc,
            show_x_ticklabels: ax.config.xtick_label_loc != Some(TickLoc::Neither),
            show_y_ticklabels: ax.config.ytick_label_loc != Some(TickLoc::Neither),
            x_use_top_ticks: false,
            y_use_right_ticks: false,
            x_extra_top_ticks: false,
            y_extra_right_ticks: false,
        };
    };

    let (x_tick_loc, show_x_ticklabels, x_use_top_ticks, x_extra_top_ticks) =
        match wcs.ticklabel_position_lon.as_deref() {
            Some(pos) => {
                let s = pos.trim().to_ascii_lowercase();
                let has_b = s.contains('b');
                let has_t = s.contains('t');
                if !has_b && !has_t {
                    (ax.config.x_tick_loc, false, false, false)
                } else if has_t && !has_b {
                    (Some(Side::Top), wcs.ticklabel_visible_lon, true, false)
                } else if has_b && has_t {
                    (
                        Some(Side::Bottom),
                        wcs.ticklabel_visible_lon,
                        false,
                        wcs.ticklabel_visible_lon,
                    )
                } else {
                    (Some(Side::Bottom), wcs.ticklabel_visible_lon, false, false)
                }
            }
            None => (
                ax.config.x_tick_loc,
                wcs.ticklabel_visible_lon,
                ax.config.x_tick_loc == Some(Side::Top),
                false,
            ),
        };

    let (y_tick_loc, show_y_ticklabels, y_use_right_ticks, y_extra_right_ticks) =
        match wcs.ticklabel_position_lat.as_deref() {
            Some(pos) => {
                let s = pos.trim().to_ascii_lowercase();
                let has_l = s.contains('l');
                let has_r = s.contains('r');
                if !has_l && !has_r {
                    (ax.config.y_tick_loc, false, false, false)
                } else if has_r && !has_l {
                    (Some(Side::Right), wcs.ticklabel_visible_lat, true, false)
                } else if has_l && has_r {
                    (
                        Some(Side::Left),
                        wcs.ticklabel_visible_lat,
                        false,
                        wcs.ticklabel_visible_lat,
                    )
                } else {
                    (Some(Side::Left), wcs.ticklabel_visible_lat, false, false)
                }
            }
            None => (
                ax.config.y_tick_loc,
                wcs.ticklabel_visible_lat,
                ax.config.y_tick_loc == Some(Side::Right),
                false,
            ),
        };

    WcsTickPlacement {
        x_tick_loc,
        y_tick_loc,
        show_x_ticklabels,
        show_y_ticklabels,
        x_use_top_ticks,
        y_use_right_ticks,
        x_extra_top_ticks,
        y_extra_right_ticks,
    }
}

impl AxesMetrics {
    /// Per-side chrome outside the main plot box (outward spines, tick marks/labels,
    /// projection extra_pad such as Geo/Taylor labels, and primary/twin axis labels).
    fn side_chrome(&self, ax: &AxesSpec) -> SideReservation {
        let wp = resolve_wcs_tick_placement(ax);
        let (x_tick_bot, x_tick_top) = resolve_x_tick_sides(wp.x_tick_loc, ax.config.xtick_loc);
        let (x_lbl_bot, x_lbl_top) = resolve_x_tick_label_sides(
            wp.show_x_ticklabels,
            wp.x_tick_loc,
            ax.config.xtick_loc,
            ax.config.xtick_label_loc,
        );
        let (y_tick_left, y_tick_right) = resolve_y_tick_sides(wp.y_tick_loc, ax.config.ytick_loc);
        let (y_lbl_left, y_lbl_right) = resolve_y_tick_label_sides(
            wp.show_y_ticklabels,
            wp.y_tick_loc,
            ax.config.ytick_loc,
            ax.config.ytick_label_loc,
        );
        let xtick_bottom = if x_lbl_bot || x_tick_bot {
            self.xtick_space
        } else {
            0.0
        };
        let xtick_top = if x_lbl_top || x_tick_top {
            self.xtick_space
        } else {
            0.0
        };
        let ytick_left = if y_lbl_left || y_tick_left {
            self.ytick_space
        } else {
            0.0
        };
        let ytick_right = if y_lbl_right || y_tick_right {
            self.ytick_space
        } else {
            0.0
        };
        SideReservation {
            left: (self.main_spine_out.left + ytick_left + self.extra_pad.left + self.ylabel_space)
                .max(self.twin_side_space.left)
                .max(self.inset_overhang.left),
            right: (self.main_spine_out.right
                + ytick_right
                + self.extra_pad.right
                + self.twin_x_space)
                .max(self.twin_side_space.right)
                .max(self.inset_overhang.right),
            top: (self.main_spine_out.top + xtick_top + self.extra_pad.top + self.twin_y_space)
                .max(self.twin_side_space.top)
                .max(self.inset_overhang.top),
            bottom: (self.main_spine_out.bottom
                + xtick_bottom
                + self.extra_pad.bottom
                + self.xlabel_space)
                .max(self.twin_side_space.bottom)
                .max(self.inset_overhang.bottom),
        }
    }
}

fn tick_mark_outward_dir_len(dir: TickDirection, len: f64) -> f64 {
    match dir {
        TickDirection::Out | TickDirection::InOut => len,
        TickDirection::In => 0.0,
    }
}

fn tick_mark_outward_dir(dir: TickDirection, theme: &Theme) -> f64 {
    tick_mark_outward_dir_len(dir, theme.tick_major_size)
}

fn tick_mark_outward(theme: &Theme) -> f64 {
    tick_mark_outward_dir(theme.tick_direction, theme)
}

fn effective_title_pad(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .title_pad_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.title_pad)
}

#[allow(clippy::too_many_arguments)]
fn compute_axes_metrics(
    ax: &AxesSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    est_w: f64,
    est_h: f64,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    twin_x_ticks: Option<&TickResult>,
    twin_y_ticks: Option<&TickResult>,
    extra_twin_ticks: &[(TwinKind, TickResult)],
    inset_bounds: &[ResolvedAxesBounds],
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
    let xtick_len = if ax.config.xtick_loc == Some(TickLoc::Neither) {
        0.0
    } else {
        ax.config
            .xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let ytick_len = if ax.config.ytick_loc == Some(TickLoc::Neither) {
        0.0
    } else {
        ax.config
            .ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let tick_mark_x = tick_mark_outward_dir_len(
        ax.config.tick_dir_x.unwrap_or(theme.tick_direction),
        xtick_len,
    );
    let tick_mark_y = tick_mark_outward_dir_len(
        ax.config.tick_dir_y.unwrap_or(theme.tick_direction),
        ytick_len,
    );
    let tick_fs_x = ax
        .config
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax
        .config
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let hide_cartesian = hides_cartesian_ticks(ax);

    let tick_bold_x = ax.config.tick_label_weight_x == Some(FontWeight::Bold);
    let tick_bold_y = ax.config.tick_label_weight_y == Some(FontWeight::Bold);

    if show_x_ticklabels && !x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_h = 0.0_f64;
        for (i, t) in x_ticks.major.iter().enumerate() {
            let (tw, th) = measure_text(&t.label, tick_fs_x, tick_bold_x, theme);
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
        m.xtick_space = tick_mark_x + theme.tick_major_pad + max_h;
    } else if !hide_cartesian && !x_ticks.major.is_empty() {
        m.xtick_space = tick_mark_x;
    }

    if show_y_ticklabels && !y_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_y.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_w = 0.0_f64;
        for (i, t) in y_ticks.major.iter().enumerate() {
            let (tw, th) = measure_text(&t.label, tick_fs_y, tick_bold_y, theme);
            let proj_w = tw * cos_t + th * sin_t;
            let proj_h = tw * sin_t + th * cos_t;
            max_w = max_w.max(proj_w);
            if i == 0 {
                m.bot_ytick_half_h = 0.5 * proj_h;
            }
            if i + 1 == y_ticks.major.len() {
                m.top_ytick_half_h = 0.5 * proj_h;
            }
        }
        m.ytick_space = tick_mark_y + theme.tick_major_pad + max_w;
    } else if !hide_cartesian && !y_ticks.major.is_empty() {
        m.ytick_space = tick_mark_y;
    }

    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let (pt, frac) = spine_outward_pt_and_frac(side, &ax.config.spine_offsets);
        let dim = match side {
            Side::Left | Side::Right => est_w,
            Side::Top | Side::Bottom => est_h,
        };
        m.main_spine_out.max_side(side, pt + frac * dim);
    }

    let mut account_twin = |twin: &AxesSpec, kind: TwinKind, ticks: &TickResult| {
        let side = twin_active_side(twin, kind);
        let (pt, frac) = spine_outward_pt_and_frac(side, &twin.config.spine_offsets);
        let dim = match side {
            Side::Left | Side::Right => est_w,
            Side::Top | Side::Bottom => est_h,
        };
        let outward = pt + frac * dim;
        let (tick_space, label_space, label_h) = measure_twin_chrome(twin, kind, ticks, theme);
        let tick_fs = match kind {
            TwinKind::TwinX => twin
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
            TwinKind::TwinY => twin
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
        };
        if !ticks.major.is_empty() {
            match kind {
                TwinKind::TwinX => {
                    let (_, th0) = measure_text(&ticks.major[0].label, tick_fs, false, theme);
                    let (_, th1) = measure_text(
                        &ticks.major[ticks.major.len() - 1].label,
                        tick_fs,
                        false,
                        theme,
                    );
                    m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th0);
                    m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th1);
                }
                TwinKind::TwinY => {
                    let (tw0, _) = measure_text(&ticks.major[0].label, tick_fs, false, theme);
                    let (tw1, _) = measure_text(
                        &ticks.major[ticks.major.len() - 1].label,
                        tick_fs,
                        false,
                        theme,
                    );
                    m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw0);
                    m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw1);
                }
            }
        }
        m.twin_side_space
            .max_side(side, outward + tick_space + label_space);
        (side, tick_space, label_space, label_h)
    };

    if let (Some(tx), Some(ticks)) = (ax.twin_x.as_deref(), twin_x_ticks) {
        let (side, tick_space, label_space, label_h) = account_twin(tx, TwinKind::TwinX, ticks);
        if side == Side::Right {
            m.twin_x_tick_space = tick_space;
            m.twin_x_label_space = label_space;
            m.twin_x_label_h = label_h;
            m.twin_x_space = tick_space + label_space;
        }
    }

    if let (Some(ty), Some(ticks)) = (ax.twin_y.as_deref(), twin_y_ticks) {
        let (side, tick_space, label_space, label_h) = account_twin(ty, TwinKind::TwinY, ticks);
        if side == Side::Top {
            m.twin_y_tick_space = tick_space;
            m.twin_y_label_space = label_space;
            m.twin_y_label_h = label_h;
            m.twin_y_space = tick_space + label_space;
        }
    }

    for (twin, (kind, ticks)) in ax.extra_twins.iter().zip(extra_twin_ticks.iter()) {
        account_twin(twin, *kind, ticks);
    }

    if keep_xlabel
        && let Some(lbl) = ax
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let fs = ax
            .config
            .xlabel_size
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.label_size);
        let (w, h) = measure_text(lbl, fs, false, theme);
        let (_, rot_h) = rotated_label_extents(w, h, effective_xlabel_rotation(ax));
        m.xlabel_h = rot_h;
        m.xlabel_space = effective_label_pad_x(ax, theme) + rot_h;
    }

    if keep_ylabel
        && let Some(lbl) = ax
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let fs = ax
            .config
            .ylabel_size
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.label_size);
        let (w, h) = measure_text(lbl, fs, false, theme);
        let (rot_w, _) = rotated_label_extents(w, h, effective_ylabel_rotation(ax));
        m.ylabel_h = rot_w;
        m.ylabel_space = effective_label_pad_y(ax, theme) + rot_w;
    }

    let is_bold_title = effective_title_weight(ax, theme) == FontWeight::Bold;
    for opt_t in [
        ax.config.title.as_deref(),
        ax.config.ltitle.as_deref(),
        ax.config.rtitle.as_deref(),
    ] {
        if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
            let (_, h) = measure_text(t, theme.title_size, is_bold_title, theme);
            m.title_h = m.title_h.max(h);
        }
    }

    if let Some(abc) = abc_text {
        let is_bold = theme.abc_weight == FontWeight::Bold;
        let (w, h) = measure_text(abc, effective_abc_size(ax, theme), is_bold, theme);
        m.abc_w = w;
        m.abc_h = h;
    }

    let outer_abc_h = if matches!(
        abc_loc,
        Some(AbcLocation::UpperLeftOuter | AbcLocation::CenterOuter | AbcLocation::UpperRightOuter)
    ) {
        m.abc_h
    } else {
        0.0
    };
    m.top_text_h = m.title_h.max(outer_abc_h);
    if m.top_text_h > 0.0 {
        m.top_text_space = effective_title_pad(ax, theme) + m.top_text_h;
    }

    for panel in &ax.panels {
        let w = if panel.width_pt.is_finite() {
            panel.width_pt.max(0.0)
        } else {
            0.0
        };
        let gap = compute_panel_gap_pt(panel, ax, &m, theme);
        let extra = panel_outer_extra_pt(panel, theme);
        m.panels.add(panel.side, gap + w + extra);
    }

    for sec in &ax.config.secondary_axes {
        let sm = measure_secondary_axis(sec, ax, tick_mark, theme, &mut m);
        m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
        m.sec_axis_metrics.push(sm);
    }

    // Synthesize top/right secondary axes for WCS primary "bt"/"lr" ticklabel positions
    // and native WCS secondary frame overlays (`get_coords_overlay`)
    if let AxesProjection::Wcs(wcs) = &ax.projection {
        let wp = resolve_wcs_tick_placement(ax);
        let need_top = wp.x_extra_top_ticks && show_x_ticklabels;
        let need_right = wp.y_extra_right_ticks && show_y_ticklabels;
        if need_top || need_right {
            let grid = plotato_geo::compute_wcs_grid(
                wcs,
                x_bounds,
                y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            if need_top && !grid.top_ticks.is_empty() {
                let sec = SecondaryAxisSpec {
                    side: Side::Top,
                    tick_values: grid.top_ticks.iter().map(|t| t.pixel_pos).collect(),
                    tick_labels: grid.top_ticks.iter().map(|t| t.label.clone()).collect(),
                    label: None,
                };
                let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                m.sec_axis_metrics.push(sm);
            }
            if need_right && !grid.right_ticks.is_empty() {
                let sec = SecondaryAxisSpec {
                    side: Side::Right,
                    tick_values: grid.right_ticks.iter().map(|t| t.pixel_pos).collect(),
                    tick_labels: grid.right_ticks.iter().map(|t| t.label.clone()).collect(),
                    label: None,
                };
                let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                m.sec_axis_metrics.push(sm);
            }
        }
        if !wcs.overlays.is_empty() {
            for overlay in &wcs.overlays {
                let og = plotato_geo::compute_wcs_overlay_grid(
                    wcs,
                    overlay,
                    x_bounds,
                    y_bounds,
                    ax.config.invert_x,
                    ax.config.invert_y,
                    4,
                );
                let (top_label, right_label) = if og.swapped_top_right {
                    (overlay.label_lat.clone(), overlay.label_lon.clone())
                } else {
                    (overlay.label_lon.clone(), overlay.label_lat.clone())
                };
                if overlay.show_top_ticks && !og.top_ticks.is_empty() {
                    let sec = SecondaryAxisSpec {
                        side: Side::Top,
                        tick_values: og.top_ticks.iter().map(|t| t.pixel_pos).collect(),
                        tick_labels: og.top_ticks.iter().map(|t| t.label.clone()).collect(),
                        label: top_label,
                    };
                    let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                    m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                    m.sec_axis_metrics.push(sm);
                }
                if overlay.show_right_ticks && !og.right_ticks.is_empty() {
                    let sec = SecondaryAxisSpec {
                        side: Side::Right,
                        tick_values: og.right_ticks.iter().map(|t| t.pixel_pos).collect(),
                        tick_labels: og.right_ticks.iter().map(|t| t.label.clone()).collect(),
                        label: right_label,
                    };
                    let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                    m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                    m.sec_axis_metrics.push(sm);
                }
            }
        }
    }

    // Reserve outer tick-label gutter for Geo axes when meridian/parallel labels are enabled
    if let AxesProjection::Geo {
        show_labels,
        show_lon_labels,
        show_lat_labels,
        ..
    } = &ax.projection
        && (*show_labels || *show_lon_labels == Some(true) || *show_lat_labels == Some(true))
    {
        let has_lat = show_lat_labels.unwrap_or(*show_labels);
        let has_lon = show_lon_labels.unwrap_or(*show_labels);
        if has_lat {
            m.extra_pad.left += 22.0;
            m.extra_pad.right += 22.0;
        }
        if has_lon {
            m.extra_pad.top += 14.0;
            m.extra_pad.bottom += 14.0;
        }
    }

    // Reserve extra top/right breathing room for Taylor correlation arc title
    if let AxesProjection::Taylor { corr_label, .. } = &ax.projection
        && corr_label
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
    {
        m.extra_pad.top += 12.0;
        m.extra_pad.right += 16.0;
    }

    if !ax.insets.is_empty() && !inset_bounds.is_empty() {
        measure_insets_overhang(
            &ax.insets,
            inset_bounds,
            [0.0, 0.0, 1.0, 1.0],
            est_w,
            est_h,
            theme,
            &mut m,
        );
    }

    m
}

#[allow(clippy::too_many_arguments)]
fn measure_insets_overhang(
    insets: &[InsetSpec],
    inset_bounds: &[ResolvedAxesBounds],
    parent_frac: [f64; 4],
    host_est_w: f64,
    host_est_h: f64,
    theme: &Theme,
    m: &mut AxesMetrics,
) {
    const EDGE_EPS: f64 = 1e-4;
    let [pfx, pfy, pfw, pfh] = parent_frac;
    let base_tick_mark = tick_mark_outward(theme);
    let is_bold_title = theme.title_weight == FontWeight::Bold;

    for (inset, inset_rb) in insets.iter().zip(inset_bounds.iter()) {
        let [cfx, cfy, cfw, cfh] = inset.bounds_frac;
        let fx = pfx + cfx * pfw;
        let fy = pfy + cfy * pfh;
        let fw = cfw * pfw;
        let fh = cfh * pfh;

        let touches_left = fx <= EDGE_EPS;
        let touches_right = fx + fw >= 1.0 - EDGE_EPS;
        let touches_bottom = fy <= EDGE_EPS;
        let touches_top = fy + fh >= 1.0 - EDGE_EPS;

        let est_ix = fx * host_est_w;
        let est_iy = (1.0 - fy - fh) * host_est_h;
        let est_iw = (fw * host_est_w).max(1.0);
        let est_ih = (fh * host_est_h).max(1.0);
        let est_raw_box = Rect::new(est_ix, est_iy, est_iw, est_ih);
        let ax = &inset.axes;
        let est_box =
            adjust_plot_box_for_axes(est_raw_box, ax, inset_rb.x_bounds, inset_rb.y_bounds);

        if touches_left || touches_right || touches_bottom || touches_top {
            let dist_left = est_box.x;
            let dist_right = host_est_w - est_box.right();
            let dist_top = est_box.y;
            let dist_bottom = host_est_h - est_box.bottom();

            let x_bar_cats = bar_category_ticks_for_axis(ax, false);
            let y_bar_cats = bar_category_ticks_for_axis(ax, true);

            let xtick_len = if ax.config.xtick_loc == Some(TickLoc::Neither) {
                0.0
            } else {
                ax.config
                    .xtick_len_pt
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(theme.tick_major_size)
            };
            let ytick_len = if ax.config.ytick_loc == Some(TickLoc::Neither) {
                0.0
            } else {
                ax.config
                    .ytick_len_pt
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(theme.tick_major_size)
            };
            let tick_mark_x = tick_mark_outward_dir_len(
                ax.config.tick_dir_x.unwrap_or(theme.tick_direction),
                xtick_len,
            );
            let tick_mark_y = tick_mark_outward_dir_len(
                ax.config.tick_dir_y.unwrap_or(theme.tick_direction),
                ytick_len,
            );
            let tick_fs_x = ax
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let tick_fs_y = ax
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let hide_cartesian = hides_cartesian_ticks(ax);

            let rot_x = ax.config.tick_rotation_x;
            let theta_x = rot_x.to_radians().abs();
            let (sin_x, cos_x) = (theta_x.sin(), theta_x.cos());
            let rot_y = ax.config.tick_rotation_y;
            let theta_y = rot_y.to_radians().abs();
            let (sin_y, cos_y) = (theta_y.sin(), theta_y.cos());

            let mut layout_xtick_space = 0.0_f64;
            let mut render_xtick_space = 0.0_f64;
            let mut first_xtick_over = 0.0_f64;
            let mut last_xtick_over = 0.0_f64;

            // `build_inset_layout` clamps its auto tick target to `3..=4`; measure both
            // so post-gutter host resizing never causes actual inset ticks to exceed the reservation.
            for x_target in [3usize, 4] {
                let mut x_ticks = build_ticks(
                    inset_rb.x_bounds,
                    &ax.config.xscale,
                    ax.config.xticks.as_ref(),
                    ax.config.xticklabels.as_ref(),
                    x_bar_cats,
                    ax.config.x_locator.as_ref(),
                    ax.config.x_formatter.as_ref(),
                    x_target,
                );
                filter_ticks_to_spine_bounds(&mut x_ticks, ax.config.x_bounds);
                if inset_rb.show_x_ticklabels && !x_ticks.major.is_empty() {
                    let max_layout_h = x_ticks
                        .major
                        .iter()
                        .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).1)
                        .fold(0.0_f64, f64::max);
                    layout_xtick_space = layout_xtick_space
                        .max(base_tick_mark + theme.tick_major_pad + max_layout_h);

                    let mut max_render_h = 0.0_f64;
                    for t in &x_ticks.major {
                        let (tw, th) = measure_text(&t.label, tick_fs_x, false, theme);
                        let proj_h = tw * sin_x + th * cos_x;
                        max_render_h = max_render_h.max(proj_h);
                    }
                    render_xtick_space =
                        render_xtick_space.max(tick_mark_x + theme.tick_major_pad + max_render_h);

                    let leftmost = if ax.config.invert_x {
                        x_ticks.major.last()
                    } else {
                        x_ticks.major.first()
                    };
                    if let Some(t) = leftmost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_x, false, theme);
                        let proj_w = tw * cos_x + th * sin_x;
                        let half_left = if rot_x.abs() <= 1e-6 {
                            0.5 * proj_w
                        } else if (ax.config.x_tick_loc == Some(Side::Top)) == (rot_x > 0.0) {
                            proj_w
                        } else {
                            0.0
                        };
                        first_xtick_over = first_xtick_over.max(half_left);
                    }
                    let rightmost = if ax.config.invert_x {
                        x_ticks.major.first()
                    } else {
                        x_ticks.major.last()
                    };
                    if let Some(t) = rightmost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_x, false, theme);
                        let proj_w = tw * cos_x + th * sin_x;
                        let half_right = if rot_x.abs() <= 1e-6 {
                            0.5 * proj_w
                        } else if (ax.config.x_tick_loc == Some(Side::Top)) == (rot_x < 0.0) {
                            proj_w
                        } else {
                            0.0
                        };
                        last_xtick_over = last_xtick_over.max(half_right);
                    }
                } else if !hide_cartesian && !x_ticks.major.is_empty() {
                    render_xtick_space = render_xtick_space.max(tick_mark_x);
                }
            }

            let mut layout_ytick_space = 0.0_f64;
            let mut render_ytick_space = 0.0_f64;
            let mut bot_ytick_over = 0.0_f64;
            let mut top_ytick_over = 0.0_f64;

            for y_target in [3usize, 4] {
                let mut y_ticks = build_ticks(
                    inset_rb.y_bounds,
                    &ax.config.yscale,
                    ax.config.yticks.as_ref(),
                    ax.config.yticklabels.as_ref(),
                    y_bar_cats,
                    ax.config.y_locator.as_ref(),
                    ax.config.y_formatter.as_ref(),
                    y_target,
                );
                filter_ticks_to_spine_bounds(&mut y_ticks, ax.config.y_bounds);
                if inset_rb.show_y_ticklabels && !y_ticks.major.is_empty() {
                    let max_layout_w = y_ticks
                        .major
                        .iter()
                        .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).0)
                        .fold(0.0_f64, f64::max);
                    layout_ytick_space = layout_ytick_space
                        .max(base_tick_mark + theme.tick_major_pad + max_layout_w);

                    let mut max_render_w = 0.0_f64;
                    for t in &y_ticks.major {
                        let (tw, th) = measure_text(&t.label, tick_fs_y, false, theme);
                        let proj_w = tw * cos_y + th * sin_y;
                        max_render_w = max_render_w.max(proj_w);
                    }
                    render_ytick_space =
                        render_ytick_space.max(tick_mark_y + theme.tick_major_pad + max_render_w);

                    let bottommost = if ax.config.invert_y {
                        y_ticks.major.last()
                    } else {
                        y_ticks.major.first()
                    };
                    if let Some(t) = bottommost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_y, false, theme);
                        let proj_h = tw * sin_y + th * cos_y;
                        bot_ytick_over = bot_ytick_over.max(0.5 * proj_h);
                    }
                    let topmost = if ax.config.invert_y {
                        y_ticks.major.first()
                    } else {
                        y_ticks.major.last()
                    };
                    if let Some(t) = topmost
                        && !t.label.is_empty()
                    {
                        let (tw, th) = measure_text(&t.label, tick_fs_y, false, theme);
                        let proj_h = tw * sin_y + th * cos_y;
                        top_ytick_over = top_ytick_over.max(0.5 * proj_h);
                    }
                } else if !hide_cartesian && !y_ticks.major.is_empty() {
                    render_ytick_space = render_ytick_space.max(tick_mark_y);
                }
            }

            let xlabel_space = ax
                .config
                .xlabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| {
                    let fs = ax
                        .config
                        .xlabel_size
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .unwrap_or(theme.label_size);
                    let (lw, lh) = measure_text(text, fs, false, theme);
                    let (_, rot_h) = rotated_label_extents(lw, lh, effective_xlabel_rotation(ax));
                    effective_label_pad_x(ax, theme) + rot_h
                })
                .unwrap_or(0.0);

            let ylabel_space = ax
                .config
                .ylabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| {
                    let fs = ax
                        .config
                        .ylabel_size
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .unwrap_or(theme.label_size);
                    let (lw, lh) = measure_text(text, fs, false, theme);
                    let (rot_w, _) = rotated_label_extents(lw, lh, effective_ylabel_rotation(ax));
                    effective_label_pad_y(ax, theme) + rot_w
                })
                .unwrap_or(0.0);

            let title_space = ax
                .config
                .title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| {
                    let (_, th) = measure_text(text, theme.title_size, is_bold_title, theme);
                    effective_title_pad(ax, theme) + th
                })
                .unwrap_or(0.0);

            let x_ticks_on_top = ax.config.x_tick_loc == Some(Side::Top);
            let y_ticks_on_right = ax.config.y_tick_loc == Some(Side::Right);

            let bottom_chrome = if x_ticks_on_top {
                if xlabel_space > 0.0 {
                    layout_xtick_space + xlabel_space
                } else {
                    0.0
                }
            } else {
                render_xtick_space.max(layout_xtick_space + xlabel_space)
            };
            let top_tick_chrome = if x_ticks_on_top {
                render_xtick_space.max(layout_xtick_space)
            } else {
                0.0
            };
            let top_chrome = top_tick_chrome.max(title_space);

            let left_chrome = if y_ticks_on_right {
                if ylabel_space > 0.0 {
                    layout_ytick_space + ylabel_space
                } else {
                    0.0
                }
            } else {
                render_ytick_space.max(layout_ytick_space + ylabel_space)
            };
            let right_chrome = if y_ticks_on_right {
                render_ytick_space.max(layout_ytick_space)
            } else {
                0.0
            };

            if touches_left {
                m.inset_overhang
                    .max_side(Side::Left, (left_chrome - dist_left).max(0.0));
                m.first_xtick_half_w = m
                    .first_xtick_half_w
                    .max((first_xtick_over - dist_left).max(0.0));
            }
            if touches_right {
                m.inset_overhang
                    .max_side(Side::Right, (right_chrome - dist_right).max(0.0));
                m.last_xtick_half_w = m
                    .last_xtick_half_w
                    .max((last_xtick_over - dist_right).max(0.0));
            }
            if touches_top {
                m.inset_overhang
                    .max_side(Side::Top, (top_chrome - dist_top).max(0.0));
                m.top_ytick_half_h = m.top_ytick_half_h.max((top_ytick_over - dist_top).max(0.0));
            }
            if touches_bottom {
                m.inset_overhang
                    .max_side(Side::Bottom, (bottom_chrome - dist_bottom).max(0.0));
                m.bot_ytick_half_h = m
                    .bot_ytick_half_h
                    .max((bot_ytick_over - dist_bottom).max(0.0));
            }
        }

        if !ax.insets.is_empty() && !inset_rb.inset_bounds.is_empty() {
            let child_parent_frac = if (est_box.x - est_raw_box.x).abs() < 1e-9
                && (est_box.y - est_raw_box.y).abs() < 1e-9
                && (est_box.width - est_raw_box.width).abs() < 1e-9
                && (est_box.height - est_raw_box.height).abs() < 1e-9
            {
                [fx, fy, fw, fh]
            } else {
                let hw = host_est_w.max(1.0);
                let hh = host_est_h.max(1.0);
                [
                    est_box.x / hw,
                    (host_est_h - est_box.bottom()) / hh,
                    est_box.width / hw,
                    est_box.height / hh,
                ]
            };
            measure_insets_overhang(
                &ax.insets,
                &inset_rb.inset_bounds,
                child_parent_frac,
                host_est_w,
                host_est_h,
                theme,
                m,
            );
        }
    }
}

fn measure_secondary_axis(
    sec: &SecondaryAxisSpec,
    host_ax: &AxesSpec,
    tick_mark: f64,
    theme: &Theme,
    m: &mut AxesMetrics,
) -> SecondaryAxisMetric {
    let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
    let host_scale = if horizontal {
        &host_ax.config.xscale
    } else {
        &host_ax.config.yscale
    };

    let finite_vals: Vec<(usize, f64)> = sec
        .tick_values
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .collect();
    let step = if finite_vals.len() >= 2 {
        (finite_vals[finite_vals.len() - 1].1 - finite_vals[0].1).abs()
            / (finite_vals.len() - 1) as f64
    } else {
        1.0
    };

    let ticks: Vec<(f64, String)> = finite_vals
        .into_iter()
        .map(|(idx, v)| {
            let lbl = sec
                .tick_labels
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format_tick(v, host_scale, step));
            (v, lbl)
        })
        .collect();

    let tick_space = if !ticks.is_empty() {
        if horizontal {
            let mut max_h = 0.0_f64;
            for (i, (_, lbl)) in ticks.iter().enumerate() {
                let (tw, th) = measure_text(lbl, theme.tick_label_size, false, theme);
                max_h = max_h.max(th);
                if i == 0 {
                    m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw);
                }
                if i + 1 == ticks.len() {
                    m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw);
                }
            }
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let mut max_w = 0.0_f64;
            for (i, (_, lbl)) in ticks.iter().enumerate() {
                let (tw, th) = measure_text(lbl, theme.tick_label_size, false, theme);
                max_w = max_w.max(tw);
                if i == 0 {
                    m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th);
                }
                if i + 1 == ticks.len() {
                    m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th);
                }
            }
            tick_mark + theme.tick_major_pad + max_w
        }
    } else {
        0.0
    };

    let label = sec
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let (label_h, label_space) = if let Some(lbl) = label.as_deref() {
        let (_, h) = measure_text(lbl, theme.label_size, false, theme);
        (h, theme.label_pad + h)
    } else {
        (0.0, 0.0)
    };

    SecondaryAxisMetric {
        side: sec.side,
        ticks,
        tick_space,
        label,
        label_h,
        label_space,
    }
}

fn map_data_to_canvas_x(
    val: f64,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
    plot_box: Rect,
) -> f64 {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    let fv = scale_forward(val, scale);
    let mut t = if f0.is_finite() && f1.is_finite() && fv.is_finite() && (f1 - f0).abs() > 1e-12 {
        (fv - f0) / (f1 - f0)
    } else {
        0.5
    };
    if invert {
        t = 1.0 - t;
    }
    plot_box.x + t * plot_box.width
}

fn map_data_to_canvas_y(
    val: f64,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
    plot_box: Rect,
) -> f64 {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    let fv = scale_forward(val, scale);
    let mut t = if f0.is_finite() && f1.is_finite() && fv.is_finite() && (f1 - f0).abs() > 1e-12 {
        (fv - f0) / (f1 - f0)
    } else {
        0.5
    };
    if invert {
        t = 1.0 - t;
    }
    plot_box.y + (1.0 - t) * plot_box.height
}

fn compute_zoom_connectors(ind: Rect, ins: Rect) -> Vec<([f64; 2], [f64; 2])> {
    let ind_tl = [ind.x, ind.y];
    let ind_tr = [ind.right(), ind.y];
    let ind_br = [ind.right(), ind.bottom()];
    let ind_bl = [ind.x, ind.bottom()];

    let ins_tl = [ins.x, ins.y];
    let ins_tr = [ins.right(), ins.y];
    let ins_br = [ins.right(), ins.bottom()];
    let ins_bl = [ins.x, ins.bottom()];

    if ins.x >= ind.right() {
        if ins.bottom() <= ind.y {
            vec![(ind_tl, ins_tl), (ind_br, ins_br)]
        } else if ins.y >= ind.bottom() {
            vec![(ind_tr, ins_tr), (ind_bl, ins_bl)]
        } else {
            vec![(ind_tr, ins_tl), (ind_br, ins_bl)]
        }
    } else if ins.right() <= ind.x {
        if ins.bottom() <= ind.y {
            vec![(ind_tr, ins_tr), (ind_bl, ins_bl)]
        } else if ins.y >= ind.bottom() {
            vec![(ind_tl, ins_tl), (ind_br, ins_br)]
        } else {
            vec![(ind_tl, ins_tr), (ind_bl, ins_br)]
        }
    } else if ins.bottom() <= ind.y {
        vec![(ind_tl, ins_bl), (ind_tr, ins_br)]
    } else if ins.y >= ind.bottom() {
        vec![(ind_bl, ins_tl), (ind_br, ins_tr)]
    } else {
        let dx = ins.center_x() - ind.center_x();
        let dy = ins.center_y() - ind.center_y();
        if (dx >= 0.0) == (dy <= 0.0) {
            vec![(ind_tl, ins_tl), (ind_br, ins_br)]
        } else {
            vec![(ind_tr, ins_tr), (ind_bl, ins_bl)]
        }
    }
}

fn build_inset_layout(
    host_ax: &AxesSpec,
    host_box: Rect,
    host_rb: &ResolvedAxesBounds,
    inset: &InsetSpec,
    inset_rb: &ResolvedAxesBounds,
    theme: &Theme,
) -> InsetLayout {
    let [fx, fy, fw, fh] = inset.bounds_frac;
    let ix = host_box.x + fx * host_box.width;
    let iy = host_box.y + (1.0 - fy - fh) * host_box.height;
    let iw = (fw * host_box.width).max(1.0);
    let ih = (fh * host_box.height).max(1.0);
    let raw_inset_box = Rect::new(ix, iy, iw, ih);
    let ax = &inset.axes;
    let inset_box =
        adjust_plot_box_for_axes(raw_inset_box, ax, inset_rb.x_bounds, inset_rb.y_bounds);

    let x_bar_cats = bar_category_ticks_for_axis(ax, false);
    let y_bar_cats = bar_category_ticks_for_axis(ax, true);
    let x_target = ((inset_box.width / 28.0).floor() as usize).clamp(3, 4);
    let y_target = ((inset_box.height / 24.0).floor() as usize).clamp(3, 4);
    let mut x_ticks = build_ticks(
        inset_rb.x_bounds,
        &ax.config.xscale,
        ax.config.xticks.as_ref(),
        ax.config.xticklabels.as_ref(),
        x_bar_cats,
        ax.config.x_locator.as_ref(),
        ax.config.x_formatter.as_ref(),
        x_target,
    );
    let mut y_ticks = build_ticks(
        inset_rb.y_bounds,
        &ax.config.yscale,
        ax.config.yticks.as_ref(),
        ax.config.yticklabels.as_ref(),
        y_bar_cats,
        ax.config.y_locator.as_ref(),
        ax.config.y_formatter.as_ref(),
        y_target,
    );
    filter_ticks_to_spine_bounds(&mut x_ticks, ax.config.x_bounds);
    filter_ticks_to_spine_bounds(&mut y_ticks, ax.config.y_bounds);
    let z_ticks = inset_rb
        .z_bounds
        .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 4));

    let tick_mark = tick_mark_outward(theme);
    let xtick_space = if inset_rb.show_x_ticklabels && !x_ticks.major.is_empty() {
        let max_h = x_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).1)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else {
        0.0
    };
    let ytick_space = if inset_rb.show_y_ticklabels && !y_ticks.major.is_empty() {
        let max_w = y_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, theme.tick_label_size, false, theme).0)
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
            let tw = effective_title_weight(ax, theme);
            let is_bold = tw == FontWeight::Bold;
            let (_, th) = measure_text(text, theme.title_size, is_bold, theme);
            let title_pad = effective_title_pad(ax, theme);
            PositionedText {
                text: text.to_string(),
                x: inset_box.center_x(),
                y: inset_box.y - title_pad - 0.5 * th,
                font_size: theme.title_size,
                weight: tw,
                color: effective_title_color(ax, theme),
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
            let fs = ax
                .config
                .xlabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size);
            let rot = effective_xlabel_rotation(ax);
            let (lw, lh) = measure_text(text, fs, false, theme);
            let (_, rot_h) = rotated_label_extents(lw, lh, rot);
            PositionedText {
                text: text.to_string(),
                x: ax
                    .config
                    .xlabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| inset_box.x + f * inset_box.width)
                    .unwrap_or_else(|| inset_box.center_x()),
                y: inset_box.bottom()
                    + xtick_space
                    + effective_label_pad_x(ax, theme)
                    + 0.5 * rot_h,
                font_size: fs,
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .xlabel_color
                    .or(ax.config.x_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: rot,
            }
        });

    let ylabel = ax
        .config
        .ylabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let fs = ax
                .config
                .ylabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size);
            let rot = effective_ylabel_rotation(ax);
            let (lw, lh) = measure_text(text, fs, false, theme);
            let (rot_w, _) = rotated_label_extents(lw, lh, rot);
            PositionedText {
                text: text.to_string(),
                x: inset_box.x - ytick_space - effective_label_pad_y(ax, theme) - 0.5 * rot_w,
                y: ax
                    .config
                    .ylabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| inset_box.y + (1.0 - f) * inset_box.height)
                    .unwrap_or_else(|| inset_box.center_y()),
                font_size: fs,
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .ylabel_color
                    .or(ax.config.y_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: rot,
            }
        });

    let nested_insets: Vec<InsetLayout> = ax
        .insets
        .iter()
        .enumerate()
        .map(|(idx, child)| {
            build_inset_layout(
                ax,
                inset_box,
                inset_rb,
                child,
                &inset_rb.inset_bounds[idx],
                theme,
            )
        })
        .collect();

    let (indicator_rect, connectors) = if inset.indicate_zoom {
        let cx0 = map_data_to_canvas_x(
            inset_rb.x_bounds.0,
            host_rb.x_bounds,
            &host_ax.config.xscale,
            host_ax.config.invert_x,
            host_box,
        );
        let cx1 = map_data_to_canvas_x(
            inset_rb.x_bounds.1,
            host_rb.x_bounds,
            &host_ax.config.xscale,
            host_ax.config.invert_x,
            host_box,
        );
        let cy0 = map_data_to_canvas_y(
            inset_rb.y_bounds.0,
            host_rb.y_bounds,
            &host_ax.config.yscale,
            host_ax.config.invert_y,
            host_box,
        );
        let cy1 = map_data_to_canvas_y(
            inset_rb.y_bounds.1,
            host_rb.y_bounds,
            &host_ax.config.yscale,
            host_ax.config.invert_y,
            host_box,
        );
        let rx0 = cx0.min(cx1).clamp(host_box.x, host_box.right());
        let rx1 = cx0.max(cx1).clamp(host_box.x, host_box.right());
        let ry0 = cy0.min(cy1).clamp(host_box.y, host_box.bottom());
        let ry1 = cy0.max(cy1).clamp(host_box.y, host_box.bottom());
        let ind = Rect::new(rx0, ry0, (rx1 - rx0).max(0.0), (ry1 - ry0).max(0.0));
        let conns = compute_zoom_connectors(ind, inset_box);
        (Some(ind), conns)
    } else {
        (None, Vec::new())
    };

    let inset_axes_layout = AxesLayout {
        axes_id: ax.id,
        plot_box: inset_box,
        outer_box: inset_box,
        x_bounds: inset_rb.x_bounds,
        y_bounds: inset_rb.y_bounds,
        z_bounds: inset_rb.z_bounds,
        x_ticks,
        y_ticks,
        z_ticks,
        show_x_ticklabels: inset_rb.show_x_ticklabels
            && ax.config.xtick_label_loc != Some(TickLoc::Neither),
        show_y_ticklabels: inset_rb.show_y_ticklabels
            && ax.config.ytick_label_loc != Some(TickLoc::Neither),
        title,
        extra_titles: Vec::new(),
        abc_label: None,
        xlabel,
        ylabel,
        twin_x: None,
        twin_y: None,
        extra_twins: Vec::new(),
        spine_offsets: ax.config.spine_offsets.clone(),
        panels: Vec::new(),
        insets: nested_insets,
        secondary_axes: Vec::new(),
        grid_minor_x: ax.config.grid_minor_x.unwrap_or(false),
        grid_minor_y: ax.config.grid_minor_y.unwrap_or(false),
        tick_rotation_x: ax.config.tick_rotation_x,
        tick_rotation_y: ax.config.tick_rotation_y,
        spine_x_bounds: ax.config.x_bounds,
        spine_y_bounds: ax.config.y_bounds,
        x_spine_loc: ax.config.x_spine_loc.clone(),
        y_spine_loc: ax.config.y_spine_loc.clone(),
        x_tick_loc: ax.config.x_tick_loc,
        y_tick_loc: ax.config.y_tick_loc,
        xtick_loc: ax.config.xtick_loc,
        ytick_loc: ax.config.ytick_loc,
        xtick_label_loc: ax.config.xtick_label_loc,
        ytick_label_loc: ax.config.ytick_label_loc,
        tick_dir_x: ax.config.tick_dir_x,
        tick_dir_y: ax.config.tick_dir_y,
        tick_label_size_x: ax.config.tick_label_size_x,
        tick_label_size_y: ax.config.tick_label_size_y,
        tick_label_weight_x: ax.config.tick_label_weight_x,
        tick_label_weight_y: ax.config.tick_label_weight_y,
        xtick_len_pt: ax.config.xtick_len_pt,
        ytick_len_pt: ax.config.ytick_len_pt,
        xtick_minor_len_pt: ax.config.xtick_minor_len_pt,
        ytick_minor_len_pt: ax.config.ytick_minor_len_pt,
        xtick_width_pt: ax.config.xtick_width_pt,
        ytick_width_pt: ax.config.ytick_width_pt,
        title_border: ax.config.title_border,
        title_bbox: ax.config.title_bbox,
        abc_border: ax.config.abc_border,
        abc_bbox: ax.config.abc_bbox,
        grid_linestyle: ax.config.grid_linestyle,
        grid_linewidth: ax.config.grid_linewidth,
        grid_alpha: ax.config.grid_alpha,
        title_weight: ax.config.title_weight,
        title_color: ax.config.title_color,
        label_pad_x: ax.config.label_pad_x,
        label_pad_y: ax.config.label_pad_y,
        abc_size: ax.config.abc_size,
        abc_color: ax.config.abc_color,
        spine_linewidth: ax.config.spine_linewidth,
        spine_lw_bottom: ax.config.spine_lw_bottom,
        spine_lw_top: ax.config.spine_lw_top,
        spine_lw_left: ax.config.spine_lw_left,
        spine_lw_right: ax.config.spine_lw_right,
        grid_linestyle_x: ax.config.grid_linestyle_x,
        grid_linestyle_y: ax.config.grid_linestyle_y,
        grid_linewidth_x: ax.config.grid_linewidth_x,
        grid_linewidth_y: ax.config.grid_linewidth_y,
        grid_alpha_x: ax.config.grid_alpha_x,
        grid_alpha_y: ax.config.grid_alpha_y,
        grid_color_x: ax.config.grid_color_x,
        grid_color_y: ax.config.grid_color_y,
    };

    InsetLayout {
        axes: Box::new(inset_axes_layout),
        indicator_rect,
        connectors,
    }
}

fn build_secondary_axes_layouts(
    plot_box: Rect,
    m: &AxesMetrics,
    theme: &Theme,
) -> Vec<SecondaryAxisLayout> {
    let mut top_off = m.twin_y_space;
    let mut right_off = m.twin_x_space;
    let mut bottom_off = m.xtick_space + m.xlabel_space;
    let mut left_off = m.ytick_space + m.ylabel_space;

    let mut out = Vec::with_capacity(m.sec_axis_metrics.len());
    for sm in &m.sec_axis_metrics {
        let label = sm.label.as_ref().map(|text| match sm.side {
            Side::Top => PositionedText {
                text: text.clone(),
                x: plot_box.center_x(),
                y: plot_box.y - top_off - sm.tick_space - theme.label_pad - 0.5 * sm.label_h,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
            Side::Bottom => PositionedText {
                text: text.clone(),
                x: plot_box.center_x(),
                y: plot_box.bottom()
                    + bottom_off
                    + sm.tick_space
                    + theme.label_pad
                    + 0.5 * sm.label_h,
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            },
            Side::Right => PositionedText {
                text: text.clone(),
                x: plot_box.right()
                    + right_off
                    + sm.tick_space
                    + theme.label_pad
                    + 0.5 * sm.label_h,
                y: plot_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            },
            Side::Left => PositionedText {
                text: text.clone(),
                x: plot_box.x - left_off - sm.tick_space - theme.label_pad - 0.5 * sm.label_h,
                y: plot_box.center_y(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            },
        });

        let total = sm.tick_space + sm.label_space;
        match sm.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }

        out.push(SecondaryAxisLayout {
            side: sm.side,
            ticks: sm.ticks.clone(),
            label,
        });
    }
    out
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

fn adjust_plot_box_aspect(
    plot_box: Rect,
    aspect: Option<f64>,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> Rect {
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
    if let AxesProjection::Taylor { quadrant, .. } = &ax.projection {
        let target = if *quadrant == 2 { 2.0 } else { 1.0 };
        return fit_box_to_target_aspect(cell_rect, target);
    }
    if matches!(
        ax.projection,
        AxesProjection::Geo { .. } | AxesProjection::Wcs(_)
    ) {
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
    let x_tick_fs = ax
        .config
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let y_tick_fs = ax
        .config
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_target = auto_tick_target(panel_box.width, x_tick_fs, true);
    let y_target = auto_tick_target(panel_box.height, y_tick_fs, false);
    let mut x_ticks = build_ticks(
        panel_rb.x_bounds,
        &ax.config.xscale,
        ax.config.xticks.as_ref(),
        ax.config.xticklabels.as_ref(),
        x_bar_cats,
        ax.config.x_locator.as_ref(),
        ax.config.x_formatter.as_ref(),
        x_target,
    );
    let mut y_ticks = build_ticks(
        panel_rb.y_bounds,
        &ax.config.yscale,
        ax.config.yticks.as_ref(),
        ax.config.yticklabels.as_ref(),
        y_bar_cats,
        ax.config.y_locator.as_ref(),
        ax.config.y_formatter.as_ref(),
        y_target,
    );
    filter_ticks_to_spine_bounds(&mut x_ticks, ax.config.x_bounds);
    filter_ticks_to_spine_bounds(&mut y_ticks, ax.config.y_bounds);
    let z_ticks = panel_rb
        .z_bounds
        .map(|zb| compute_ticks(zb.0, zb.1, &ax.config.zscale, 5));

    let show_x_ticklabels = panel_rb.show_x_ticklabels
        && !(panel.share && matches!(panel.side, Side::Top))
        && ax.config.xtick_label_loc != Some(TickLoc::Neither);
    let show_y_ticklabels = panel_rb.show_y_ticklabels
        && !(panel.share && matches!(panel.side, Side::Right))
        && ax.config.ytick_label_loc != Some(TickLoc::Neither);

    let tick_mark = tick_mark_outward(theme);
    let xtick_space = if show_x_ticklabels && !x_ticks.major.is_empty() {
        let max_h = x_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, x_tick_fs, false, theme).1)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else {
        0.0
    };
    let ytick_space = if show_y_ticklabels && !y_ticks.major.is_empty() {
        let max_w = y_ticks
            .major
            .iter()
            .map(|t| measure_text(&t.label, y_tick_fs, false, theme).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else {
        0.0
    };
    let xtick_top = if ax.config.x_tick_loc == Some(Side::Top) {
        xtick_space
    } else {
        0.0
    };
    let xtick_bottom = if ax.config.x_tick_loc == Some(Side::Top) {
        0.0
    } else {
        xtick_space
    };

    let eff_title_weight = effective_title_weight(ax, theme);
    let eff_title_color = effective_title_color(ax, theme);
    let is_bold_title = eff_title_weight == FontWeight::Bold;
    let title_pad = effective_title_pad(ax, theme);
    let mut panel_top_title_h = 0.0_f64;
    for opt_t in [
        ax.config.title.as_deref(),
        ax.config.ltitle.as_deref(),
        ax.config.rtitle.as_deref(),
    ] {
        if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
            let (_, th) = measure_text(t, theme.title_size, is_bold_title, theme);
            panel_top_title_h = panel_top_title_h.max(th);
        }
    }
    let outer_ty = panel_box.y - xtick_top - title_pad - 0.5 * panel_top_title_h;

    let title = ax
        .config
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let tx = match ax.config.title_align {
                TextAlign::Left => panel_box.x,
                TextAlign::Center => panel_box.center_x(),
                TextAlign::Right => panel_box.right(),
            };
            PositionedText {
                text: text.to_string(),
                x: tx,
                y: outer_ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: ax.config.title_align,
                rotation_deg: 0.0,
            }
        });

    let mut extra_titles = Vec::new();
    if let Some(t) = ax
        .config
        .ltitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: panel_box.x,
            y: outer_ty,
            font_size: theme.title_size,
            weight: eff_title_weight,
            color: eff_title_color,
            align: TextAlign::Left,
            rotation_deg: 0.0,
        });
    }
    if let Some(t) = ax
        .config
        .rtitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        extra_titles.push(PositionedText {
            text: t.to_string(),
            x: panel_box.right(),
            y: outer_ty,
            font_size: theme.title_size,
            weight: eff_title_weight,
            color: eff_title_color,
            align: TextAlign::Right,
            rotation_deg: 0.0,
        });
    }
    let in_pad = 5.0;
    let inner_specs: [(&Option<String>, f64, bool, TextAlign); 6] = [
        (
            &ax.config.ultitle,
            panel_box.x + in_pad,
            true,
            TextAlign::Left,
        ),
        (
            &ax.config.uctitle,
            panel_box.center_x(),
            true,
            TextAlign::Center,
        ),
        (
            &ax.config.urtitle,
            panel_box.right() - in_pad,
            true,
            TextAlign::Right,
        ),
        (
            &ax.config.lltitle,
            panel_box.x + in_pad,
            false,
            TextAlign::Left,
        ),
        (
            &ax.config.lctitle,
            panel_box.center_x(),
            false,
            TextAlign::Center,
        ),
        (
            &ax.config.lrtitle,
            panel_box.right() - in_pad,
            false,
            TextAlign::Right,
        ),
    ];
    for (opt_s, tx, is_top, align) in inner_specs {
        if let Some(t) = opt_s.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let (_, th) = measure_text(t, theme.title_size, is_bold_title, theme);
            let ty = if is_top {
                panel_box.y + in_pad + 0.5 * th
            } else {
                panel_box.bottom() - in_pad - 0.5 * th
            };
            extra_titles.push(PositionedText {
                text: t.to_string(),
                x: tx,
                y: ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align,
                rotation_deg: 0.0,
            });
        }
    }

    let xlabel = ax
        .config
        .xlabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let fs = ax
                .config
                .xlabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size);
            let rot = effective_xlabel_rotation(ax);
            let (lw, lh) = measure_text(text, fs, false, theme);
            let (_, rot_h) = rotated_label_extents(lw, lh, rot);
            PositionedText {
                text: text.to_string(),
                x: ax
                    .config
                    .xlabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| panel_box.x + f * panel_box.width)
                    .unwrap_or_else(|| panel_box.center_x()),
                y: panel_box.bottom()
                    + xtick_bottom
                    + effective_label_pad_x(ax, theme)
                    + 0.5 * rot_h,
                font_size: fs,
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .xlabel_color
                    .or(ax.config.x_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: rot,
            }
        });

    let ylabel = ax
        .config
        .ylabel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|text| {
            let fs = ax
                .config
                .ylabel_size
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.label_size);
            let rot = effective_ylabel_rotation(ax);
            let (lw, lh) = measure_text(text, fs, false, theme);
            let (rot_w, _) = rotated_label_extents(lw, lh, rot);
            PositionedText {
                text: text.to_string(),
                x: panel_box.x - ytick_space - effective_label_pad_y(ax, theme) - 0.5 * rot_w,
                y: ax
                    .config
                    .ylabel_pos
                    .filter(|v| v.is_finite())
                    .map(|f| panel_box.y + (1.0 - f) * panel_box.height)
                    .unwrap_or_else(|| panel_box.center_y()),
                font_size: fs,
                weight: FontWeight::Normal,
                color: ax
                    .config
                    .ylabel_color
                    .or(ax.config.y_color)
                    .unwrap_or(theme.label_color),
                align: TextAlign::Center,
                rotation_deg: rot,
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
        extra_titles,
        abc_label: None,
        xlabel,
        ylabel,
        twin_x: None,
        twin_y: None,
        extra_twins: Vec::new(),
        spine_offsets: ax.config.spine_offsets.clone(),
        panels: Vec::new(),
        insets: Vec::new(),
        secondary_axes: Vec::new(),
        grid_minor_x: ax.config.grid_minor_x.unwrap_or(false),
        grid_minor_y: ax.config.grid_minor_y.unwrap_or(false),
        tick_rotation_x: ax.config.tick_rotation_x,
        tick_rotation_y: ax.config.tick_rotation_y,
        spine_x_bounds: ax.config.x_bounds,
        spine_y_bounds: ax.config.y_bounds,
        x_spine_loc: ax.config.x_spine_loc.clone(),
        y_spine_loc: ax.config.y_spine_loc.clone(),
        x_tick_loc: ax.config.x_tick_loc,
        y_tick_loc: ax.config.y_tick_loc,
        xtick_loc: ax.config.xtick_loc,
        ytick_loc: ax.config.ytick_loc,
        xtick_label_loc: ax.config.xtick_label_loc,
        ytick_label_loc: ax.config.ytick_label_loc,
        tick_dir_x: ax.config.tick_dir_x,
        tick_dir_y: ax.config.tick_dir_y,
        tick_label_size_x: ax.config.tick_label_size_x,
        tick_label_size_y: ax.config.tick_label_size_y,
        tick_label_weight_x: ax.config.tick_label_weight_x,
        tick_label_weight_y: ax.config.tick_label_weight_y,
        xtick_len_pt: ax.config.xtick_len_pt,
        ytick_len_pt: ax.config.ytick_len_pt,
        xtick_minor_len_pt: ax.config.xtick_minor_len_pt,
        ytick_minor_len_pt: ax.config.ytick_minor_len_pt,
        xtick_width_pt: ax.config.xtick_width_pt,
        ytick_width_pt: ax.config.ytick_width_pt,
        title_border: ax.config.title_border,
        title_bbox: ax.config.title_bbox,
        abc_border: ax.config.abc_border,
        abc_bbox: ax.config.abc_bbox,
        grid_linestyle: ax.config.grid_linestyle,
        grid_linewidth: ax.config.grid_linewidth,
        grid_alpha: ax.config.grid_alpha,
        title_weight: ax.config.title_weight,
        title_color: ax.config.title_color,
        label_pad_x: ax.config.label_pad_x,
        label_pad_y: ax.config.label_pad_y,
        abc_size: ax.config.abc_size,
        abc_color: ax.config.abc_color,
        spine_linewidth: ax.config.spine_linewidth,
        spine_lw_bottom: ax.config.spine_lw_bottom,
        spine_lw_top: ax.config.spine_lw_top,
        spine_lw_left: ax.config.spine_lw_left,
        spine_lw_right: ax.config.spine_lw_right,
        grid_linestyle_x: ax.config.grid_linestyle_x,
        grid_linestyle_y: ax.config.grid_linestyle_y,
        grid_linewidth_x: ax.config.grid_linewidth_x,
        grid_linewidth_y: ax.config.grid_linewidth_y,
        grid_alpha_x: ax.config.grid_alpha_x,
        grid_alpha_y: ax.config.grid_alpha_y,
        grid_color_x: ax.config.grid_color_x,
        grid_color_y: ax.config.grid_color_y,
    }
}

pub fn solve(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    let (width_ratios, height_ratios) = validate_spec(spec)?;
    let eff_theme = spec.effective_theme();
    let theme = &eff_theme;
    let default_grid_minor = theme.axes_grid_minor;
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let n_axes = spec.axes.len();

    // 1. Bounds & shared axis visibility
    let resolved_bounds = resolve_all_bounds(spec);

    // 2. Ticks per axes (plus twin_x / twin_y / extra_twins), sized to estimated axis length
    let mut col_left_frac = vec![0.0_f64; ncols];
    let mut col_right_frac = vec![0.0_f64; ncols];
    let mut row_top_frac = vec![0.0_f64; nrows];
    let mut row_bottom_frac = vec![0.0_f64; nrows];
    for ax in &spec.axes {
        let (fl, fr, ft, fb) = max_outward_fracs_for_axes(ax);
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;
        col_left_frac[c_start] = col_left_frac[c_start].max(fl);
        col_right_frac[c_end] = col_right_frac[c_end].max(fr);
        row_top_frac[r_start] = row_top_frac[r_start].max(ft);
        row_bottom_frac[r_end] = row_bottom_frac[r_end].max(fb);
    }
    let col_extra_frac_x: Vec<f64> = (0..ncols)
        .map(|c| col_left_frac[c] + col_right_frac[c])
        .collect();
    let row_extra_frac_y: Vec<f64> = (0..nrows)
        .map(|r| row_top_frac[r] + row_bottom_frac[r])
        .collect();

    let (est_col_w, est_row_h): (Vec<f64>, Vec<f64>) = if let Some((w_in, h_in)) = spec.size_in {
        let sum_wr: f64 = width_ratios.iter().sum();
        let sum_hr: f64 = height_ratios.iter().sum();
        let outer_p = spec.grid.outer_pad_pt.max(0.0);
        let inner_p = spec.grid.inner_pad_pt.max(0.0);
        let avail_w = (inches_to_pt(w_in)
            - 2.0 * outer_p
            - (ncols.saturating_sub(1) as f64) * inner_p
            - 36.0)
            .max(24.0);
        let avail_h = (inches_to_pt(h_in)
            - 2.0 * outer_p
            - (nrows.saturating_sub(1) as f64) * inner_p
            - 36.0)
            .max(24.0);
        let eff_sum_wr: f64 = width_ratios
            .iter()
            .enumerate()
            .map(|(c, r)| r * (1.0 + col_extra_frac_x[c]))
            .sum::<f64>()
            .max(sum_wr);
        let eff_sum_hr: f64 = height_ratios
            .iter()
            .enumerate()
            .map(|(r, h)| h * (1.0 + row_extra_frac_y[r]))
            .sum::<f64>()
            .max(sum_hr);
        (
            width_ratios
                .iter()
                .map(|r| avail_w * (r / eff_sum_wr))
                .collect(),
            height_ratios
                .iter()
                .map(|r| avail_h * (r / eff_sum_hr))
                .collect(),
        )
    } else {
        let ref_w = inches_to_pt(spec.grid.ref_width_in);
        let ref_h = ref_w / spec.grid.ref_aspect;
        (
            width_ratios.iter().map(|r| ref_w * r).collect(),
            height_ratios.iter().map(|r| ref_h * r).collect(),
        )
    };

    let mut x_ticks_all = Vec::with_capacity(n_axes);
    let mut y_ticks_all = Vec::with_capacity(n_axes);
    let mut z_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_x_ticks_all = Vec::with_capacity(n_axes);
    let mut twin_y_ticks_all = Vec::with_capacity(n_axes);
    let mut extra_twin_ticks_all: Vec<Vec<(TwinKind, TickResult)>> = Vec::with_capacity(n_axes);
    let mut est_axes_dims: Vec<(f64, f64)> = Vec::with_capacity(n_axes);
    for (i, ax) in spec.axes.iter().enumerate() {
        let rb = &resolved_bounds[i];
        let x_bar_cats = bar_category_ticks_for_axis(ax, false);
        let y_bar_cats = bar_category_ticks_for_axis(ax, true);
        let est_w: f64 = (ax.cell.col..ax.cell.col + ax.cell.colspan)
            .map(|c| est_col_w[c])
            .sum();
        let est_h: f64 = (ax.cell.row..ax.cell.row + ax.cell.rowspan)
            .map(|r| est_row_h[r])
            .sum();
        est_axes_dims.push((est_w, est_h));
        let x_tick_fs = ax
            .config
            .tick_label_size_x
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.tick_label_size);
        let y_tick_fs = ax
            .config
            .tick_label_size_y
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.tick_label_size);
        let x_target = auto_tick_target(est_w, x_tick_fs, true);
        let y_target = auto_tick_target(est_h, y_tick_fs, false);
        let (xt, yt) = if let AxesProjection::Wcs(wcs) = &ax.projection {
            let wp = resolve_wcs_tick_placement(ax);
            let grid = plotato_geo::compute_wcs_grid(
                wcs,
                rb.x_bounds,
                rb.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            let x_spine_ticks = if wp.x_use_top_ticks {
                grid.top_ticks
            } else {
                grid.bottom_ticks
            };
            let y_spine_ticks = if wp.y_use_right_ticks {
                grid.right_ticks
            } else {
                grid.left_ticks
            };
            (
                TickResult {
                    major: x_spine_ticks
                        .into_iter()
                        .map(|t| Tick {
                            value: t.pixel_pos,
                            label: t.label,
                            is_major: true,
                        })
                        .collect(),
                    minor: Vec::new(),
                    step: 1.0,
                },
                TickResult {
                    major: y_spine_ticks
                        .into_iter()
                        .map(|t| Tick {
                            value: t.pixel_pos,
                            label: t.label,
                            is_major: true,
                        })
                        .collect(),
                    minor: Vec::new(),
                    step: 1.0,
                },
            )
        } else {
            let mut xt = build_ticks(
                rb.x_bounds,
                &ax.config.xscale,
                ax.config.xticks.as_ref(),
                ax.config.xticklabels.as_ref(),
                x_bar_cats,
                ax.config.x_locator.as_ref(),
                ax.config.x_formatter.as_ref(),
                x_target,
            );
            let mut yt = build_ticks(
                rb.y_bounds,
                &ax.config.yscale,
                ax.config.yticks.as_ref(),
                ax.config.yticklabels.as_ref(),
                y_bar_cats,
                ax.config.y_locator.as_ref(),
                ax.config.y_formatter.as_ref(),
                y_target,
            );
            filter_ticks_to_spine_bounds(&mut xt, ax.config.x_bounds);
            filter_ticks_to_spine_bounds(&mut yt, ax.config.y_bounds);
            (xt, yt)
        };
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
                tx.config.y_locator.as_ref(),
                tx.config.y_formatter.as_ref(),
                y_target,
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
                ty.config.x_locator.as_ref(),
                ty.config.x_formatter.as_ref(),
                x_target,
            )),
            _ => None,
        };
        let extra_ticks: Vec<(TwinKind, TickResult)> = ax
            .extra_twins
            .iter()
            .zip(rb.extra_twin_bounds.iter())
            .map(|(twin, &(kind, tb))| {
                let tr = match kind {
                    TwinKind::TwinX => build_ticks(
                        tb,
                        &twin.config.yscale,
                        twin.config.yticks.as_ref(),
                        twin.config.yticklabels.as_ref(),
                        bar_category_ticks_for_axis(twin, true),
                        twin.config.y_locator.as_ref(),
                        twin.config.y_formatter.as_ref(),
                        y_target,
                    ),
                    TwinKind::TwinY => build_ticks(
                        tb,
                        &twin.config.xscale,
                        twin.config.xticks.as_ref(),
                        twin.config.xticklabels.as_ref(),
                        bar_category_ticks_for_axis(twin, false),
                        twin.config.x_locator.as_ref(),
                        twin.config.x_formatter.as_ref(),
                        x_target,
                    ),
                };
                (kind, tr)
            })
            .collect();
        x_ticks_all.push(xt);
        y_ticks_all.push(yt);
        z_ticks_all.push(zt);
        twin_x_ticks_all.push(txt);
        twin_y_ticks_all.push(tyt);
        extra_twin_ticks_all.push(extra_ticks);
    }

    // 3. ABC labels in row-major grid order (plus per-axes overrides)
    let mut order: Vec<usize> = (0..n_axes).collect();
    order.sort_by_key(|&i| (spec.axes[i].cell.row, spec.axes[i].cell.col, i));
    let mut seq_idx_of = vec![0usize; n_axes];
    for (seq_idx, &ax_idx) in order.iter().enumerate() {
        seq_idx_of[ax_idx] = seq_idx;
    }

    let mut abc_texts: Vec<Option<String>> = vec![None; n_axes];
    let default_abc_loc = spec.abc.as_ref().map(|a| a.loc);
    if let Some(abc_cfg) = &spec.abc {
        for (seq_idx, &ax_idx) in order.iter().enumerate() {
            abc_texts[ax_idx] = Some(format_abc_label(&abc_cfg.style, seq_idx));
        }
    }
    let mut abc_locs: Vec<Option<AbcLocation>> = vec![default_abc_loc; n_axes];
    for (i, ax) in spec.axes.iter().enumerate() {
        if let Some(ref ov) = ax.config.abc_override {
            let trimmed = ov.trim();
            abc_texts[i] = if trimmed.is_empty() {
                None
            } else if is_abc_style_template(trimmed) {
                Some(format_abc_label(trimmed, seq_idx_of[i]))
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(loc_ov) = ax.config.abc_loc_override {
            abc_locs[i] = Some(loc_ov);
        }
        if abc_texts[i].is_some() && abc_locs[i].is_none() {
            abc_locs[i] = Some(AbcLocation::UpperLeftOuter);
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
                resolved_bounds[i].x_bounds,
                resolved_bounds[i].y_bounds,
                est_axes_dims[i].0,
                est_axes_dims[i].1,
                &x_ticks_all[i],
                &y_ticks_all[i],
                twin_x_ticks_all[i].as_ref(),
                twin_y_ticks_all[i].as_ref(),
                &extra_twin_ticks_all[i],
                &resolved_bounds[i].inset_bounds,
                resolved_bounds[i].show_x_ticklabels
                    && resolve_wcs_tick_placement(&spec.axes[i]).show_x_ticklabels,
                resolved_bounds[i].show_y_ticklabels
                    && resolve_wcs_tick_placement(&spec.axes[i]).show_y_ticklabels,
                keep_xlabel[i],
                keep_ylabel[i],
                abc_texts[i].as_deref(),
                abc_locs[i],
                theme,
            )
        })
        .collect();

    // 6. Measure guides and assign to target reservations (using 1D interval track packing)
    let mut measured_guides = Vec::new();
    let mut gridspan_col_left = vec![vec![0.0_f64; nrows]; ncols];
    let mut gridspan_col_right = vec![vec![0.0_f64; nrows]; ncols];
    let mut gridspan_row_top = vec![vec![0.0_f64; ncols]; nrows];
    let mut gridspan_row_bottom = vec![vec![0.0_f64; ncols]; nrows];
    let mut axes_guide_packers: Vec<SideTrackPackers> = vec![SideTrackPackers::default(); n_axes];
    let mut fig_guide_packers = SideTrackPackers::default();
    let mut anchored_legend_overhang: Vec<SideReservation> =
        vec![SideReservation::default(); n_axes];
    let mut fig_anchored_overhang = SideReservation::default();
    let est_grid_w: f64 = est_col_w.iter().sum::<f64>()
        + (ncols.saturating_sub(1) as f64) * spec.grid.inner_pad_pt.max(0.0);
    let est_grid_h: f64 = est_row_h.iter().sum::<f64>()
        + (nrows.saturating_sub(1) as f64) * spec.grid.inner_pad_pt.max(0.0);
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
                extend,
                inset,
                norm,
                length_frac,
                draw_edges,
                reverse,
                tick_loc,
                locator,
                formatter,
                align,
                tick_len_pt,
                tick_dir,
                minor_ticks,
                label_loc,
                label_weight,
                label_rotation,
                extend_size_pt,
                extend_rect,
                label_size,
                tick_label_size,
                id: _,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
                let eff_pad = match (pad_pt, inset, rt) {
                    (None, None, ResolvedTarget::Figure) => Some(plotato_style::em_to_pt(
                        theme.colorbar_pad_em + 0.45,
                        theme.font_size,
                    )),
                    _ => *pad_pt,
                };
                let mc = measure_colorbar(
                    *side,
                    colormap,
                    *vmin,
                    *vmax,
                    norm.clone().unwrap_or_else(|| spec.colorbar_norm(target)),
                    *extend,
                    inset.as_ref(),
                    *length_frac,
                    *draw_edges,
                    *reverse,
                    *tick_loc,
                    *align,
                    *tick_len_pt,
                    *tick_dir,
                    *minor_ticks,
                    *label_loc,
                    *label_weight,
                    *label_rotation,
                    *extend_size_pt,
                    *extend_rect,
                    *label_size,
                    *tick_label_size,
                    label.as_deref(),
                    ticks.as_deref(),
                    locator.as_ref(),
                    formatter.as_ref(),
                    *width_pt,
                    eff_pad,
                    theme,
                );
                if mc.inset.is_none() {
                    let amount = mc.pad_pt + mc.total_extent_pt;
                    match rt {
                        ResolvedTarget::Axes(idx) => {
                            let par_len = match *side {
                                Side::Top | Side::Bottom => est_axes_dims[idx].0,
                                Side::Left | Side::Right => est_axes_dims[idx].1,
                            };
                            let span = colorbar_parallel_span(&mc, par_len);
                            axes_guide_packers[idx]
                                .for_side_mut(*side)
                                .place(span, amount);
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => match side {
                            Side::Left => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_left[col_start][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_left[col_start][r] = base + amount;
                                }
                            }
                            Side::Right => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_right[col_end][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_right[col_end][r] = base + amount;
                                }
                            }
                            Side::Top => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_top[row_start][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_top[row_start][c] = base + amount;
                                }
                            }
                            Side::Bottom => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_bottom[row_end][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_bottom[row_end][c] = base + amount;
                                }
                            }
                        },
                        ResolvedTarget::Figure => {
                            let par_len = match *side {
                                Side::Top | Side::Bottom => est_grid_w,
                                Side::Left | Side::Right => est_grid_h,
                            };
                            let span = colorbar_parallel_span(&mc, par_len);
                            fig_guide_packers.for_side_mut(*side).place(span, amount);
                        }
                    }
                }
                let target_axes_id = match target {
                    GuideTarget::Axes(id) => Some(*id),
                    _ => None,
                };
                measured_guides.push(MeasuredGuide::Colorbar {
                    target: rt,
                    target_axes_id,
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
                order,
                center,
                alphabetize,
                reverse,
                facecolor,
                edgecolor,
                frame_alpha,
                align,
                fancybox,
                shadow,
                columnspacing_pt,
                pad_pt,
                bbox_to_anchor,
                bbox_to_anchor_size,
            } => {
                let Some(rt) = resolve_guide_target(target, spec)? else {
                    continue;
                };
                let ml = measure_legend(
                    *loc,
                    *align,
                    entries,
                    title.as_deref(),
                    *leg_ncols,
                    *frameon,
                    *fontsize,
                    order.as_deref(),
                    *center,
                    *alphabetize,
                    *reverse,
                    *facecolor,
                    *edgecolor,
                    *frame_alpha,
                    *fancybox,
                    *shadow,
                    *columnspacing_pt,
                    *pad_pt,
                    *bbox_to_anchor,
                    *bbox_to_anchor_size,
                    theme,
                );
                if ml.bbox_to_anchor.is_some() && (ml.box_width > 0.0 || ml.box_height > 0.0) {
                    match rt {
                        ResolvedTarget::Axes(idx) => {
                            let est_pb =
                                Rect::new(0.0, 0.0, est_axes_dims[idx].0, est_axes_dims[idx].1);
                            let est_ll = layout_legend(&ml, est_pb, theme);
                            let ov = &mut anchored_legend_overhang[idx];
                            ov.left = ov.left.max((-est_ll.box_rect.x).max(0.0));
                            ov.right = ov
                                .right
                                .max((est_ll.box_rect.right() - est_pb.width).max(0.0));
                            ov.top = ov.top.max((-est_ll.box_rect.y).max(0.0));
                            ov.bottom = ov
                                .bottom
                                .max((est_ll.box_rect.bottom() - est_pb.height).max(0.0));
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => {
                            let span_w: f64 = (col_start..=col_end).map(|c| est_col_w[c]).sum();
                            let span_h: f64 = (row_start..=row_end).map(|r| est_row_h[r]).sum();
                            let est_pb = Rect::new(0.0, 0.0, span_w, span_h);
                            let est_ll = layout_legend(&ml, est_pb, theme);
                            let ov_l = (-est_ll.box_rect.x).max(0.0);
                            let ov_r = (est_ll.box_rect.right() - span_w).max(0.0);
                            let ov_t = (-est_ll.box_rect.y).max(0.0);
                            let ov_b = (est_ll.box_rect.bottom() - span_h).max(0.0);
                            for r in row_start..=row_end {
                                gridspan_col_left[col_start][r] =
                                    gridspan_col_left[col_start][r].max(ov_l);
                                gridspan_col_right[col_end][r] =
                                    gridspan_col_right[col_end][r].max(ov_r);
                            }
                            for c in col_start..=col_end {
                                gridspan_row_top[row_start][c] =
                                    gridspan_row_top[row_start][c].max(ov_t);
                                gridspan_row_bottom[row_end][c] =
                                    gridspan_row_bottom[row_end][c].max(ov_b);
                            }
                        }
                        ResolvedTarget::Figure => {
                            let est_pb = Rect::new(0.0, 0.0, est_grid_w, est_grid_h);
                            let est_ll = layout_legend(&ml, est_pb, theme);
                            fig_anchored_overhang.left = fig_anchored_overhang
                                .left
                                .max((-est_ll.box_rect.x).max(0.0));
                            fig_anchored_overhang.right = fig_anchored_overhang
                                .right
                                .max((est_ll.box_rect.right() - est_grid_w).max(0.0));
                            fig_anchored_overhang.top =
                                fig_anchored_overhang.top.max((-est_ll.box_rect.y).max(0.0));
                            fig_anchored_overhang.bottom = fig_anchored_overhang
                                .bottom
                                .max((est_ll.box_rect.bottom() - est_grid_h).max(0.0));
                        }
                    }
                }
                if ml.bbox_to_anchor.is_none()
                    && is_outer_legend(*loc)
                    && (ml.box_width > 0.0 || ml.box_height > 0.0)
                    && let Some(side) = legend_outer_side(*loc)
                {
                    let amount = ml.pad_pt
                        + match side {
                            Side::Left | Side::Right => ml.box_width,
                            Side::Top | Side::Bottom => ml.box_height,
                        };
                    match rt {
                        ResolvedTarget::Axes(idx) => {
                            let par_len = match side {
                                Side::Top | Side::Bottom => est_axes_dims[idx].0,
                                Side::Left | Side::Right => est_axes_dims[idx].1,
                            };
                            let span = legend_parallel_span(&ml, side, par_len);
                            axes_guide_packers[idx]
                                .for_side_mut(side)
                                .place(span, amount);
                        }
                        ResolvedTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => match side {
                            Side::Left => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_left[col_start][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_left[col_start][r] = base + amount;
                                }
                            }
                            Side::Right => {
                                let base = (row_start..=row_end)
                                    .map(|r| gridspan_col_right[col_end][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_right[col_end][r] = base + amount;
                                }
                            }
                            Side::Top => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_top[row_start][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_top[row_start][c] = base + amount;
                                }
                            }
                            Side::Bottom => {
                                let base = (col_start..=col_end)
                                    .map(|c| gridspan_row_bottom[row_end][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_bottom[row_end][c] = base + amount;
                                }
                            }
                        },
                        ResolvedTarget::Figure => {
                            let par_len = match side {
                                Side::Top | Side::Bottom => est_grid_w,
                                Side::Left | Side::Right => est_grid_h,
                            };
                            let span = legend_parallel_span(&ml, side, par_len);
                            fig_guide_packers.for_side_mut(side).place(span, amount);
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

    for idx in 0..n_axes {
        metrics[idx].guides.left = axes_guide_packers[idx].left.total_depth();
        metrics[idx].guides.right = axes_guide_packers[idx].right.total_depth();
        metrics[idx].guides.top = axes_guide_packers[idx].top.total_depth();
        metrics[idx].guides.bottom = axes_guide_packers[idx].bottom.total_depth();
    }
    fig_guides_res.left = fig_guide_packers
        .left
        .total_depth()
        .max(fig_anchored_overhang.left);
    fig_guides_res.right = fig_guide_packers
        .right
        .total_depth()
        .max(fig_anchored_overhang.right);
    fig_guides_res.top = fig_guide_packers
        .top
        .total_depth()
        .max(fig_anchored_overhang.top);
    fig_guides_res.bottom = fig_guide_packers
        .bottom
        .total_depth()
        .max(fig_anchored_overhang.bottom);

    // 7. Compute per-column and per-row gutter reservations
    let mut col_left_axes_pad = vec![0.0_f64; ncols];
    let mut col_right_axes_pad = vec![0.0_f64; ncols];
    let mut row_top_axes_pad = vec![0.0_f64; nrows];
    let mut row_bottom_axes_pad = vec![0.0_f64; nrows];
    let mut row_max_above_plot = vec![0.0_f64; nrows];
    let mut row_max_top_text_space = vec![0.0_f64; nrows];

    for (i, ax) in spec.axes.iter().enumerate() {
        let m = &metrics[i];
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;
        let ax_abc_loc = abc_locs[i];

        let y_ticks_on_right = resolve_wcs_tick_placement(ax).y_tick_loc == Some(Side::Right);
        let ytick_left = if y_ticks_on_right { 0.0 } else { m.ytick_space };
        let ytick_right = if y_ticks_on_right { m.ytick_space } else { 0.0 };

        let outer_left_abc_space =
            if matches!(ax_abc_loc, Some(AbcLocation::OuterLeft)) && m.abc_w > 0.0 {
                ytick_left + 4.0 + m.abc_w
            } else {
                0.0
            };
        let outer_right_abc_space =
            if matches!(ax_abc_loc, Some(AbcLocation::OuterRight)) && m.abc_w > 0.0 {
                ytick_right + m.twin_x_space + 4.0 + m.abc_w
            } else {
                0.0
            };

        let chrome = m.side_chrome(ax);

        let ov = &anchored_legend_overhang[i];
        let left_need = (chrome.left + m.sec_axes.left + m.panels.left + m.guides.left)
            .max(m.first_xtick_half_w)
            .max(outer_left_abc_space)
            .max(ov.left);
        let right_need = (chrome.right + m.sec_axes.right + m.panels.right + m.guides.right)
            .max(m.last_xtick_half_w)
            .max(outer_right_abc_space)
            .max(ov.right);
        let above_plot = chrome.top + m.sec_axes.top + m.panels.top + m.guides.top;
        let top_need = (above_plot + m.top_text_space)
            .max(m.top_ytick_half_h)
            .max(ov.top);
        let bottom_need = (chrome.bottom + m.sec_axes.bottom + m.panels.bottom + m.guides.bottom)
            .max(m.bot_ytick_half_h)
            .max(ov.bottom);

        col_left_axes_pad[c_start] = col_left_axes_pad[c_start].max(left_need);
        col_right_axes_pad[c_end] = col_right_axes_pad[c_end].max(right_need);
        row_top_axes_pad[r_start] = row_top_axes_pad[r_start].max(top_need);
        row_bottom_axes_pad[r_end] = row_bottom_axes_pad[r_end].max(bottom_need);
        row_max_above_plot[r_start] = row_max_above_plot[r_start].max(above_plot);
        row_max_top_text_space[r_start] = row_max_top_text_space[r_start].max(m.top_text_space);
    }

    if spec.grid.align_row_titles {
        for r in 0..nrows {
            row_top_axes_pad[r] =
                row_top_axes_pad[r].max(row_max_above_plot[r] + row_max_top_text_space[r]);
        }
    }

    let mut col_left_pad: Vec<f64> = (0..ncols)
        .map(|c| {
            col_left_axes_pad[c] + gridspan_col_left[c].iter().copied().fold(0.0_f64, f64::max)
        })
        .collect();
    let mut col_right_pad: Vec<f64> = (0..ncols)
        .map(|c| {
            col_right_axes_pad[c]
                + gridspan_col_right[c]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();
    let mut row_top_pad: Vec<f64> = (0..nrows)
        .map(|r| row_top_axes_pad[r] + gridspan_row_top[r].iter().copied().fold(0.0_f64, f64::max))
        .collect();
    let mut row_bottom_pad: Vec<f64> = (0..nrows)
        .map(|r| {
            row_bottom_axes_pad[r]
                + gridspan_row_bottom[r]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max)
        })
        .collect();

    // 8. Outer figure margins (suptitle, span labels, grid super-labels, figure-level guides, outer_pad_pt)
    let outer_pad = spec.grid.outer_pad_pt.max(0.0);
    let mut left_pad = spec
        .grid
        .left_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut right_pad = spec
        .grid
        .right_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut top_pad = spec
        .grid
        .top_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let mut bottom_pad = spec
        .grid
        .bottom_pad_pt
        .filter(|v| v.is_finite())
        .unwrap_or(outer_pad)
        .max(0.0);
    let inner_pad = spec.grid.inner_pad_pt.max(0.0);
    let explicit_wspace = spec
        .grid
        .wspace_pt
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0));
    let explicit_hspace = spec
        .grid
        .hspace_pt
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0));
    let has_explicit_wspace = explicit_wspace.is_some();
    let has_explicit_hspace = explicit_hspace.is_some();
    let mut wspace = explicit_wspace.unwrap_or(inner_pad);
    let mut hspace = explicit_hspace.unwrap_or(inner_pad);

    let suptitle_clean = spec
        .suptitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (suptitle_w, suptitle_h) = suptitle_clean
        .map(|s| {
            measure_text(
                s,
                theme.suptitle_size,
                theme.suptitle_weight == FontWeight::Bold,
                theme,
            )
        })
        .unwrap_or((0.0, 0.0));
    let mut suptitle_band = if suptitle_clean.is_some() {
        suptitle_h + theme.suptitle_pad
    } else {
        0.0
    };

    let span_x_h = span_x_text
        .as_ref()
        .map(|(s, rot)| {
            let (w, h) = measure_text(s, theme.label_size, false, theme);
            rotated_label_extents(w, h, *rot).1
        })
        .unwrap_or(0.0);
    let mut span_x_band = if span_x_text.is_some() {
        theme.label_pad + span_x_h
    } else {
        0.0
    };

    let span_y_h = span_y_text
        .as_ref()
        .map(|(s, rot)| {
            let (w, h) = measure_text(s, theme.label_size, false, theme);
            rotated_label_extents(w, h, *rot).0
        })
        .unwrap_or(0.0);
    let mut span_y_band = if span_y_text.is_some() {
        theme.label_pad + span_y_h
    } else {
        0.0
    };

    let grid_label_h = |labels: &[String]| -> f64 {
        labels
            .iter()
            .filter_map(|s| {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(measure_text(t, theme.label_size, true, theme).1)
                }
            })
            .fold(0.0_f64, f64::max)
    };
    let left_labels_h = grid_label_h(&spec.grid.left_labels);
    let right_labels_h = grid_label_h(&spec.grid.right_labels);
    let top_labels_h = grid_label_h(&spec.grid.top_labels);
    let bottom_labels_h = grid_label_h(&spec.grid.bottom_labels);

    let mut left_labels_band = if left_labels_h > 0.0 {
        theme.label_pad + left_labels_h
    } else {
        0.0
    };
    let mut right_labels_band = if right_labels_h > 0.0 {
        theme.label_pad + right_labels_h
    } else {
        0.0
    };
    let mut top_labels_band = if top_labels_h > 0.0 {
        theme.label_pad + top_labels_h
    } else {
        0.0
    };
    let mut bottom_labels_band = if bottom_labels_h > 0.0 {
        theme.label_pad + bottom_labels_h
    } else {
        0.0
    };

    let mut fig_left =
        left_pad + fig_guides_res.left + left_labels_band + span_y_band + col_left_pad[0];
    let mut fig_right =
        col_right_pad[ncols - 1] + right_labels_band + fig_guides_res.right + right_pad;
    let mut fig_top =
        top_pad + suptitle_band + fig_guides_res.top + top_labels_band + row_top_pad[0];
    let mut fig_bottom = row_bottom_pad[nrows - 1]
        + span_x_band
        + bottom_labels_band
        + fig_guides_res.bottom
        + bottom_pad;

    let mut inter_col_gaps: f64 = if has_explicit_wspace {
        (ncols.saturating_sub(1) as f64) * wspace
    } else {
        (0..ncols.saturating_sub(1))
            .map(|c| col_right_pad[c] + wspace + col_left_pad[c + 1])
            .sum()
    };
    let mut inter_row_gaps: f64 = if has_explicit_hspace {
        (nrows.saturating_sub(1) as f64) * hspace
    } else {
        (0..nrows.saturating_sub(1))
            .map(|r| row_bottom_pad[r] + hspace + row_top_pad[r + 1])
            .sum()
    };

    let mut chrome_sx = 1.0_f64;
    let mut chrome_sy = 1.0_f64;

    // 9. Determine column widths, row heights, and figure size
    let (col_w, row_h, mut figure_width_pt, mut figure_height_pt) = if let Some((w_in, h_in)) =
        spec.size_in
    {
        const MIN_CELL_PT: f64 = 10.0;
        let fw = inches_to_pt(w_in).max(1.0);
        let fh = inches_to_pt(h_in).max(1.0);
        let min_avail_w = (MIN_CELL_PT * ncols as f64).min(0.5 * fw);
        let min_avail_h = (MIN_CELL_PT * nrows as f64).min(0.5 * fh);

        let overhead_w = fig_left + inter_col_gaps + fig_right;
        let (pad_sx, c_sx) = if fw - overhead_w >= min_avail_w {
            (1.0, 1.0)
        } else {
            let pad_w = left_pad + right_pad + (ncols.saturating_sub(1) as f64) * wspace;
            let chrome_w = (overhead_w - pad_w).max(0.0);
            let budget_w = (fw - min_avail_w).max(0.0);
            if chrome_w <= budget_w {
                let psx = if pad_w > 0.0 {
                    ((budget_w - chrome_w) / pad_w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (psx, 1.0)
            } else {
                let csx = if chrome_w > 0.0 {
                    (budget_w / chrome_w).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.0, csx)
            }
        };

        let overhead_h = fig_top + inter_row_gaps + fig_bottom;
        let (pad_sy, c_sy) = if fh - overhead_h >= min_avail_h {
            (1.0, 1.0)
        } else {
            let pad_h = top_pad + bottom_pad + (nrows.saturating_sub(1) as f64) * hspace;
            let chrome_h = (overhead_h - pad_h).max(0.0);
            let budget_h = (fh - min_avail_h).max(0.0);
            if chrome_h <= budget_h {
                let psy = if pad_h > 0.0 {
                    ((budget_h - chrome_h) / pad_h).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (psy, 1.0)
            } else {
                let csy = if chrome_h > 0.0 {
                    (budget_h / chrome_h).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (0.0, csy)
            }
        };

        chrome_sx = c_sx;
        chrome_sy = c_sy;

        if pad_sx < 1.0 || chrome_sx < 1.0 {
            left_pad *= pad_sx;
            right_pad *= pad_sx;
            wspace *= pad_sx;
            if chrome_sx < 1.0 {
                for v in &mut col_left_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_left_axes_pad {
                    *v *= chrome_sx;
                }
                for v in &mut col_right_axes_pad {
                    *v *= chrome_sx;
                }
                left_labels_band *= chrome_sx;
                right_labels_band *= chrome_sx;
                span_y_band *= chrome_sx;
                fig_guides_res.left *= chrome_sx;
                fig_guides_res.right *= chrome_sx;
            }
            fig_left =
                left_pad + fig_guides_res.left + left_labels_band + span_y_band + col_left_pad[0];
            fig_right =
                col_right_pad[ncols - 1] + right_labels_band + fig_guides_res.right + right_pad;
            inter_col_gaps = if has_explicit_wspace {
                (ncols.saturating_sub(1) as f64) * wspace
            } else {
                (0..ncols.saturating_sub(1))
                    .map(|c| col_right_pad[c] + wspace + col_left_pad[c + 1])
                    .sum()
            };
        }

        if pad_sy < 1.0 || chrome_sy < 1.0 {
            top_pad *= pad_sy;
            bottom_pad *= pad_sy;
            hspace *= pad_sy;
            if chrome_sy < 1.0 {
                for v in &mut row_top_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_top_axes_pad {
                    *v *= chrome_sy;
                }
                for v in &mut row_bottom_axes_pad {
                    *v *= chrome_sy;
                }
                suptitle_band *= chrome_sy;
                top_labels_band *= chrome_sy;
                bottom_labels_band *= chrome_sy;
                span_x_band *= chrome_sy;
                fig_guides_res.top *= chrome_sy;
                fig_guides_res.bottom *= chrome_sy;
            }
            fig_top =
                top_pad + suptitle_band + fig_guides_res.top + top_labels_band + row_top_pad[0];
            fig_bottom = row_bottom_pad[nrows - 1]
                + span_x_band
                + bottom_labels_band
                + fig_guides_res.bottom
                + bottom_pad;
            inter_row_gaps = if has_explicit_hspace {
                (nrows.saturating_sub(1) as f64) * hspace
            } else {
                (0..nrows.saturating_sub(1))
                    .map(|r| row_bottom_pad[r] + hspace + row_top_pad[r + 1])
                    .sum()
            };
        }

        let avail_w = (fw - fig_left - inter_col_gaps - fig_right).max(0.0);
        let avail_h = (fh - fig_top - inter_row_gaps - fig_bottom).max(0.0);
        let sum_wr: f64 = width_ratios.iter().sum();
        let sum_hr: f64 = height_ratios.iter().sum();
        let cw: Vec<f64> = width_ratios
            .iter()
            .map(|r| avail_w * (r / sum_wr))
            .collect();
        let rh: Vec<f64> = height_ratios
            .iter()
            .map(|r| avail_h * (r / sum_hr))
            .collect();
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
        let min_fw = max_fig_outer_horiz_legend_w.max(suptitle_w) + left_pad + right_pad;
        if fw < min_fw {
            let extra = 0.5 * (min_fw - fw);
            fig_left += extra;
            fw = min_fw;
        }
        let min_fh = max_fig_outer_vert_legend_h + top_pad + bottom_pad;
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
            cur_x += if has_explicit_wspace {
                wspace
            } else {
                col_right_pad[c] + wspace + col_left_pad[c + 1]
            };
        }
    }

    let mut row_y = Vec::with_capacity(nrows);
    let mut cur_y = fig_top;
    for r in 0..nrows {
        row_y.push(cur_y);
        cur_y += row_h[r];
        if r + 1 < nrows {
            cur_y += if has_explicit_hspace {
                hspace
            } else {
                row_bottom_pad[r] + hspace + row_top_pad[r + 1]
            };
        }
    }

    // Clamp figure dimensions cleanly if size_in was tiny
    figure_width_pt = figure_width_pt.max(1.0);
    figure_height_pt = figure_height_pt.max(1.0);

    let grid_x0 = col_x[0];
    let grid_x1 = (col_x[ncols - 1] + col_w[ncols - 1]).min(figure_width_pt);
    let grid_y0 = row_y[0];
    let grid_y1 = (row_y[nrows - 1] + row_h[nrows - 1]).min(figure_height_pt);
    let grid_rect = Rect::new(
        grid_x0,
        grid_y0,
        (grid_x1 - grid_x0).max(0.0),
        (grid_y1 - grid_y0).max(0.0),
    );

    // 11. Build AxesLayout for every axes
    let mut axes_layouts = Vec::with_capacity(n_axes);
    for (i, ax) in spec.axes.iter().enumerate() {
        let c_start = ax.cell.col;
        let c_end = ax.cell.col + ax.cell.colspan - 1;
        let r_start = ax.cell.row;
        let r_end = ax.cell.row + ax.cell.rowspan - 1;

        let px = col_x[c_start];
        let py = row_y[r_start];
        let pr = (col_x[c_end] + col_w[c_end]).min(figure_width_pt);
        let pb = (row_y[r_end] + row_h[r_end]).min(figure_height_pt);
        let cell_w = if pr - px >= 1.0 {
            pr - px
        } else {
            (pr - px).max(1.0).min((figure_width_pt - px).max(0.0))
        };
        let cell_h = if pb - py >= 1.0 {
            pb - py
        } else {
            (pb - py).max(1.0).min((figure_height_pt - py).max(0.0))
        };
        let cell_rect = Rect::new(px, py, cell_w, cell_h);

        let rb = &resolved_bounds[i];
        let plot_box = adjust_plot_box_for_axes(cell_rect, ax, rb.x_bounds, rb.y_bounds);
        let m = &metrics[i];
        let ax_abc_loc = abc_locs[i];

        let wp = resolve_wcs_tick_placement(ax);
        let (x_tick_bot, x_tick_top) = resolve_x_tick_sides(wp.x_tick_loc, ax.config.xtick_loc);
        let (x_lbl_bot, x_lbl_top) = resolve_x_tick_label_sides(
            wp.show_x_ticklabels,
            wp.x_tick_loc,
            ax.config.xtick_loc,
            ax.config.xtick_label_loc,
        );
        let (y_tick_left, y_tick_right) = resolve_y_tick_sides(wp.y_tick_loc, ax.config.ytick_loc);
        let (y_lbl_left, y_lbl_right) = resolve_y_tick_label_sides(
            wp.show_y_ticklabels,
            wp.y_tick_loc,
            ax.config.ytick_loc,
            ax.config.ytick_label_loc,
        );
        let x_ticks_on_top = (x_lbl_top || x_tick_top) && !(x_lbl_bot || x_tick_bot);
        let y_ticks_on_right = (y_lbl_right || y_tick_right) && !(y_lbl_left || y_tick_left);
        let xtick_bottom = if x_lbl_bot || x_tick_bot {
            m.xtick_space
        } else {
            0.0
        };
        let xtick_top = if x_lbl_top || x_tick_top {
            m.xtick_space
        } else {
            0.0
        };
        let ytick_left = if y_lbl_left || y_tick_left {
            m.ytick_space
        } else {
            0.0
        };
        let ytick_right = if y_lbl_right || y_tick_right {
            m.ytick_space
        } else {
            0.0
        };

        let outer_left_abc_space =
            if matches!(ax_abc_loc, Some(AbcLocation::OuterLeft)) && m.abc_w > 0.0 {
                ytick_left + 4.0 + m.abc_w
            } else {
                0.0
            };
        let outer_right_abc_space =
            if matches!(ax_abc_loc, Some(AbcLocation::OuterRight)) && m.abc_w > 0.0 {
                ytick_right + m.twin_x_space + 4.0 + m.abc_w
            } else {
                0.0
            };
        let chrome = m.side_chrome(ax);
        let above_plot = chrome.top + m.sec_axes.top + m.panels.top + m.guides.top;

        let ox = (plot_box.x
            - (chrome.left + m.sec_axes.left + m.panels.left + m.guides.left)
                .max(m.first_xtick_half_w)
                .max(outer_left_abc_space))
        .max(0.0);
        let oy = (plot_box.y - (above_plot + m.top_text_space).max(m.top_ytick_half_h)).max(0.0);
        let oright = (plot_box.right()
            + (chrome.right + m.sec_axes.right + m.panels.right + m.guides.right)
                .max(m.last_xtick_half_w)
                .max(outer_right_abc_space))
        .min(figure_width_pt);
        let obottom = (plot_box.bottom()
            + (chrome.bottom + m.sec_axes.bottom + m.panels.bottom + m.guides.bottom)
                .max(m.bot_ytick_half_h))
        .min(figure_height_pt);
        let outer_box = Rect::new(
            ox,
            oy,
            (oright - ox).max(plot_box.width),
            (obottom - oy).max(plot_box.height),
        );

        let title_pad = effective_title_pad(ax, theme);
        let has_top_panels = ax.panels.iter().any(|p| p.side == Side::Top);
        let title_deflected_below = !ax.config.title_above && has_top_panels;
        let title_base_y = if title_deflected_below {
            plot_box.y - xtick_top - m.extra_pad.top - m.twin_y_space - m.sec_axes.top
        } else {
            plot_box.y - above_plot
        };
        let outer_title_y = title_base_y - title_pad - 0.5 * m.top_text_h;

        let abc_label = abc_texts[i].as_ref().map(|text| {
            let loc = ax_abc_loc.unwrap_or(AbcLocation::UpperLeftOuter);
            let outer_y = outer_title_y;
            let side_y = if m.top_text_h > 0.0 {
                outer_y
            } else {
                plot_box.y + 0.5 * m.abc_h
            };
            let (x, y, align) = match loc {
                AbcLocation::UpperLeftOuter => (plot_box.x, outer_y, TextAlign::Left),
                AbcLocation::CenterOuter => (plot_box.center_x(), outer_y, TextAlign::Center),
                AbcLocation::UpperRightOuter => (plot_box.right(), outer_y, TextAlign::Right),
                AbcLocation::OuterLeft => (plot_box.x - ytick_left - 4.0, side_y, TextAlign::Right),
                AbcLocation::OuterRight => (
                    plot_box.right() + ytick_right + m.twin_x_space + 4.0,
                    side_y,
                    TextAlign::Left,
                ),
                AbcLocation::UpperLeftInner => (
                    plot_box.x + 5.0,
                    plot_box.y + 5.0 + 0.5 * m.abc_h,
                    TextAlign::Left,
                ),
                AbcLocation::UpperCenterInner => (
                    plot_box.center_x(),
                    plot_box.y + 5.0 + 0.5 * m.abc_h,
                    TextAlign::Center,
                ),
                AbcLocation::UpperRightInner => (
                    plot_box.right() - 5.0,
                    plot_box.y + 5.0 + 0.5 * m.abc_h,
                    TextAlign::Right,
                ),
                AbcLocation::LowerLeftInner => (
                    plot_box.x + 5.0,
                    plot_box.bottom() - 5.0 - 0.5 * m.abc_h,
                    TextAlign::Left,
                ),
                AbcLocation::LowerCenterInner => (
                    plot_box.center_x(),
                    plot_box.bottom() - 5.0 - 0.5 * m.abc_h,
                    TextAlign::Center,
                ),
                AbcLocation::LowerRightInner => (
                    plot_box.right() - 5.0,
                    plot_box.bottom() - 5.0 - 0.5 * m.abc_h,
                    TextAlign::Right,
                ),
            };
            PositionedText {
                text: text.clone(),
                x,
                y,
                font_size: effective_abc_size(ax, theme),
                weight: theme.abc_weight,
                color: effective_abc_color(ax, theme),
                align,
                rotation_deg: 0.0,
            }
        });

        let eff_title_weight = effective_title_weight(ax, theme);
        let eff_title_color = effective_title_color(ax, theme);
        let eff_label_pad_x = effective_label_pad_x(ax, theme);
        let eff_label_pad_y = effective_label_pad_y(ax, theme);

        let title = ax
            .config
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| {
                let outer_abc_offset = if abc_label.is_some()
                    && matches!(ax_abc_loc, Some(AbcLocation::UpperLeftOuter))
                {
                    m.abc_w + 4.0
                } else {
                    0.0
                };
                let tx = match ax.config.title_align {
                    TextAlign::Left => plot_box.x + outer_abc_offset,
                    TextAlign::Center => plot_box.center_x(),
                    TextAlign::Right => plot_box.right(),
                };
                let ty = outer_title_y;
                PositionedText {
                    text: text.to_string(),
                    x: tx,
                    y: ty,
                    font_size: theme.title_size,
                    weight: eff_title_weight,
                    color: eff_title_color,
                    align: ax.config.title_align,
                    rotation_deg: 0.0,
                }
            });

        let bottom_spine_y = resolve_spine_coord(plot_box, Side::Bottom, &ax.config.spine_offsets);
        let left_spine_x = resolve_spine_coord(plot_box, Side::Left, &ax.config.spine_offsets);

        let xlabel = if keep_xlabel[i] {
            ax.config
                .xlabel
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|text| PositionedText {
                    text: text.to_string(),
                    x: ax
                        .config
                        .xlabel_pos
                        .filter(|v| v.is_finite())
                        .map(|f| plot_box.x + f * plot_box.width)
                        .unwrap_or_else(|| plot_box.center_x()),
                    y: bottom_spine_y
                        + xtick_bottom
                        + m.extra_pad.bottom
                        + eff_label_pad_x
                        + 0.5 * m.xlabel_h,
                    font_size: ax
                        .config
                        .xlabel_size
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .unwrap_or(theme.label_size),
                    weight: FontWeight::Normal,
                    color: ax
                        .config
                        .xlabel_color
                        .or(ax.config.x_color)
                        .unwrap_or(theme.label_color),
                    align: TextAlign::Center,
                    rotation_deg: effective_xlabel_rotation(ax),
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
                    x: left_spine_x
                        - ytick_left
                        - m.extra_pad.left
                        - eff_label_pad_y
                        - 0.5 * m.ylabel_h,
                    y: ax
                        .config
                        .ylabel_pos
                        .filter(|v| v.is_finite())
                        .map(|f| plot_box.y + (1.0 - f) * plot_box.height)
                        .unwrap_or_else(|| plot_box.center_y()),
                    font_size: ax
                        .config
                        .ylabel_size
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .unwrap_or(theme.label_size),
                    weight: FontWeight::Normal,
                    color: ax
                        .config
                        .ylabel_color
                        .or(ax.config.y_color)
                        .unwrap_or(theme.label_color),
                    align: TextAlign::Center,
                    rotation_deg: effective_ylabel_rotation(ax),
                })
        } else {
            None
        };

        let twin_x = match (
            ax.twin_x.as_deref(),
            rb.twin_x_bounds,
            twin_x_ticks_all[i].as_ref(),
        ) {
            (Some(tx), Some(tb), Some(ticks)) => Some(Box::new(build_twin_axis_layout(
                tx,
                TwinKind::TwinX,
                tb,
                ticks,
                plot_box,
                theme,
            ))),
            _ => None,
        };

        let twin_y = match (
            ax.twin_y.as_deref(),
            rb.twin_y_bounds,
            twin_y_ticks_all[i].as_ref(),
        ) {
            (Some(ty), Some(tb), Some(ticks)) => Some(Box::new(build_twin_axis_layout(
                ty,
                TwinKind::TwinY,
                tb,
                ticks,
                plot_box,
                theme,
            ))),
            _ => None,
        };

        let extra_twins: Vec<TwinAxisLayout> = ax
            .extra_twins
            .iter()
            .zip(rb.extra_twin_bounds.iter())
            .zip(extra_twin_ticks_all[i].iter())
            .map(|((twin, &(kind, tb)), &(_, ref ticks))| {
                build_twin_axis_layout(twin, kind, tb, ticks, plot_box, theme)
            })
            .collect();

        let secondary_axes = build_secondary_axes_layouts(plot_box, m, theme);

        let mut panel_layouts = Vec::with_capacity(ax.panels.len());
        let last_left_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Left && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let last_right_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Right && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let last_top_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Top && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let last_bottom_panel = ax
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.side == Side::Bottom && p.share)
            .map(|(idx, _)| idx)
            .next_back();
        let has_shared_left_panels = last_left_panel.is_some();
        let has_shared_right_panels = last_right_panel.is_some();
        let has_shared_top_panels = last_top_panel.is_some();
        let has_shared_bottom_panels = last_bottom_panel.is_some();

        let mut p_right = plot_box.right() + m.twin_x_space + m.sec_axes.right;
        let mut p_left = plot_box.x - m.sec_axes.left;
        let mut p_top = plot_box.y
            - m.twin_y_space
            - m.sec_axes.top
            - if title_deflected_below {
                xtick_top + m.extra_pad.top + m.top_text_space
            } else {
                0.0
            };
        let mut p_bottom = plot_box.bottom() + m.sec_axes.bottom;
        let mut outermost_left_x: Option<f64> = None;
        let mut outermost_bottom_y: Option<f64> = None;
        for (p_idx, panel) in ax.panels.iter().enumerate() {
            let pw = if panel.width_pt.is_finite() {
                panel.width_pt.max(1.0)
            } else {
                1.0
            };
            let gap = compute_panel_gap_pt(panel, ax, m, theme);
            let outer_extra = panel_outer_extra_pt(panel, theme);
            let panel_box = match panel.side {
                Side::Right => {
                    let r = Rect::new(p_right + gap, plot_box.y, pw, plot_box.height);
                    p_right += gap + pw + outer_extra;
                    r
                }
                Side::Left => {
                    let r = Rect::new(p_left - gap - pw, plot_box.y, pw, plot_box.height);
                    p_left -= gap + pw + outer_extra;
                    if panel.share {
                        outermost_left_x = Some(r.x);
                    }
                    r
                }
                Side::Top => {
                    let r = Rect::new(plot_box.x, p_top - gap - pw, plot_box.width, pw);
                    p_top -= gap + pw + outer_extra;
                    r
                }
                Side::Bottom => {
                    let r = Rect::new(plot_box.x, p_bottom + gap, plot_box.width, pw);
                    p_bottom += gap + pw + outer_extra;
                    if panel.share {
                        outermost_bottom_y = Some(r.bottom());
                    }
                    r
                }
            };
            let mut p_axes =
                build_panel_axes_layout(panel, &rb.panel_bounds[p_idx], panel_box, theme);
            let same_y_bounds = (rb.panel_bounds[p_idx].y_bounds.0 - rb.y_bounds.0).abs() < 1e-9
                && (rb.panel_bounds[p_idx].y_bounds.1 - rb.y_bounds.1).abs() < 1e-9;
            let same_x_bounds = (rb.panel_bounds[p_idx].x_bounds.0 - rb.x_bounds.0).abs() < 1e-9
                && (rb.panel_bounds[p_idx].x_bounds.1 - rb.x_bounds.1).abs() < 1e-9;

            if matches!(panel.side, Side::Left | Side::Right)
                && panel.share
                && panel.axes.config.yticks.is_none()
                && panel.axes.config.y_locator.is_none()
                && same_y_bounds
            {
                p_axes.y_ticks = y_ticks_all[i].clone();
            }
            if matches!(panel.side, Side::Top | Side::Bottom)
                && panel.share
                && panel.axes.config.xticks.is_none()
                && panel.axes.config.x_locator.is_none()
                && same_x_bounds
            {
                p_axes.x_ticks = x_ticks_all[i].clone();
            }

            if panel.side == Side::Left && panel.share {
                if !y_ticks_on_right && Some(p_idx) == last_left_panel {
                    p_axes.show_y_ticklabels = rb.show_y_ticklabels;
                } else {
                    p_axes.show_y_ticklabels = false;
                }
            } else if panel.side == Side::Right && panel.share {
                if y_ticks_on_right && Some(p_idx) == last_right_panel {
                    p_axes.show_y_ticklabels = rb.show_y_ticklabels;
                    p_axes.y_tick_loc = Some(Side::Right);
                } else {
                    p_axes.show_y_ticklabels = false;
                }
            } else if panel.side == Side::Bottom && panel.share {
                if !x_ticks_on_top && Some(p_idx) == last_bottom_panel {
                    p_axes.show_x_ticklabels = rb.show_x_ticklabels;
                } else {
                    p_axes.show_x_ticklabels = false;
                }
            } else if panel.side == Side::Top && panel.share {
                if x_ticks_on_top && Some(p_idx) == last_top_panel {
                    p_axes.show_x_ticklabels = rb.show_x_ticklabels;
                    p_axes.x_tick_loc = Some(Side::Top);
                } else {
                    p_axes.show_x_ticklabels = false;
                }
            }
            panel_layouts.push(PanelLayout {
                side: panel.side,
                axes: Box::new(p_axes),
            });
        }
        let mut ylabel = ylabel;
        if let (Some(lx), Some(yl)) = (outermost_left_x, ylabel.as_mut()) {
            yl.x = lx - m.ytick_space - eff_label_pad_y - 0.5 * m.ylabel_h;
        }
        let mut xlabel = xlabel;
        if let (Some(by), Some(xl)) = (outermost_bottom_y, xlabel.as_mut()) {
            xl.y = by + m.xtick_space + eff_label_pad_x + 0.5 * m.xlabel_h;
        }
        let eff_show_y_ticklabels = rb.show_y_ticklabels
            && wp.show_y_ticklabels
            && !(if y_ticks_on_right {
                has_shared_right_panels
            } else {
                has_shared_left_panels
            });
        let eff_show_x_ticklabels = rb.show_x_ticklabels
            && wp.show_x_ticklabels
            && !(if x_ticks_on_top {
                has_shared_top_panels
            } else {
                has_shared_bottom_panels
            });

        let inset_layouts: Vec<InsetLayout> = ax
            .insets
            .iter()
            .enumerate()
            .map(|(ins_idx, inset)| {
                build_inset_layout(ax, plot_box, rb, inset, &rb.inset_bounds[ins_idx], theme)
            })
            .collect();

        let mut extra_titles = Vec::new();
        let outer_ty = outer_title_y;
        let outer_abc_offset =
            if abc_label.is_some() && matches!(ax_abc_loc, Some(AbcLocation::UpperLeftOuter)) {
                m.abc_w + 4.0
            } else {
                0.0
            };
        if let Some(t) = ax
            .config
            .ltitle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            extra_titles.push(PositionedText {
                text: t.to_string(),
                x: plot_box.x + outer_abc_offset,
                y: outer_ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: TextAlign::Left,
                rotation_deg: 0.0,
            });
        }
        if let Some(t) = ax
            .config
            .rtitle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            extra_titles.push(PositionedText {
                text: t.to_string(),
                x: plot_box.right(),
                y: outer_ty,
                font_size: theme.title_size,
                weight: eff_title_weight,
                color: eff_title_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
            });
        }
        let in_pad = 5.0;
        let is_bold_t = eff_title_weight == FontWeight::Bold;
        let inner_specs: [(&Option<String>, f64, bool, TextAlign); 6] = [
            (
                &ax.config.ultitle,
                plot_box.x + in_pad,
                true,
                TextAlign::Left,
            ),
            (
                &ax.config.uctitle,
                plot_box.center_x(),
                true,
                TextAlign::Center,
            ),
            (
                &ax.config.urtitle,
                plot_box.right() - in_pad,
                true,
                TextAlign::Right,
            ),
            (
                &ax.config.lltitle,
                plot_box.x + in_pad,
                false,
                TextAlign::Left,
            ),
            (
                &ax.config.lctitle,
                plot_box.center_x(),
                false,
                TextAlign::Center,
            ),
            (
                &ax.config.lrtitle,
                plot_box.right() - in_pad,
                false,
                TextAlign::Right,
            ),
        ];
        for (opt_s, tx, is_top, align) in inner_specs {
            if let Some(t) = opt_s.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let (_, th) = measure_text(t, theme.title_size, is_bold_t, theme);
                let ty = if is_top {
                    plot_box.y + in_pad + 0.5 * th
                } else {
                    plot_box.bottom() - in_pad - 0.5 * th
                };
                extra_titles.push(PositionedText {
                    text: t.to_string(),
                    x: tx,
                    y: ty,
                    font_size: theme.title_size,
                    weight: eff_title_weight,
                    color: eff_title_color,
                    align,
                    rotation_deg: 0.0,
                });
            }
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
            show_x_ticklabels: eff_show_x_ticklabels,
            show_y_ticklabels: eff_show_y_ticklabels,
            title,
            extra_titles,
            abc_label,
            xlabel,
            ylabel,
            twin_x,
            twin_y,
            extra_twins,
            spine_offsets: ax.config.spine_offsets.clone(),
            panels: panel_layouts,
            insets: inset_layouts,
            secondary_axes,
            grid_minor_x: ax.config.grid_minor_x.unwrap_or(default_grid_minor),
            grid_minor_y: ax.config.grid_minor_y.unwrap_or(default_grid_minor),
            tick_rotation_x: ax.config.tick_rotation_x,
            tick_rotation_y: ax.config.tick_rotation_y,
            spine_x_bounds: ax.config.x_bounds,
            spine_y_bounds: ax.config.y_bounds,
            x_spine_loc: ax.config.x_spine_loc.clone(),
            y_spine_loc: ax.config.y_spine_loc.clone(),
            x_tick_loc: wp.x_tick_loc,
            y_tick_loc: wp.y_tick_loc,
            xtick_loc: ax.config.xtick_loc,
            ytick_loc: ax.config.ytick_loc,
            xtick_label_loc: ax.config.xtick_label_loc,
            ytick_label_loc: ax.config.ytick_label_loc,
            tick_dir_x: ax.config.tick_dir_x,
            tick_dir_y: ax.config.tick_dir_y,
            tick_label_size_x: ax.config.tick_label_size_x,
            tick_label_size_y: ax.config.tick_label_size_y,
            tick_label_weight_x: ax.config.tick_label_weight_x,
            tick_label_weight_y: ax.config.tick_label_weight_y,
            xtick_len_pt: ax.config.xtick_len_pt,
            ytick_len_pt: ax.config.ytick_len_pt,
            xtick_minor_len_pt: ax.config.xtick_minor_len_pt,
            ytick_minor_len_pt: ax.config.ytick_minor_len_pt,
            xtick_width_pt: ax.config.xtick_width_pt,
            ytick_width_pt: ax.config.ytick_width_pt,
            title_border: ax.config.title_border,
            title_bbox: ax.config.title_bbox,
            abc_border: ax.config.abc_border,
            abc_bbox: ax.config.abc_bbox,
            grid_linestyle: ax.config.grid_linestyle,
            grid_linewidth: ax.config.grid_linewidth,
            grid_alpha: ax.config.grid_alpha,
            title_weight: ax.config.title_weight,
            title_color: ax.config.title_color,
            label_pad_x: ax.config.label_pad_x,
            label_pad_y: ax.config.label_pad_y,
            abc_size: ax.config.abc_size,
            abc_color: ax.config.abc_color,
            spine_linewidth: ax.config.spine_linewidth,
            spine_lw_bottom: ax.config.spine_lw_bottom,
            spine_lw_top: ax.config.spine_lw_top,
            spine_lw_left: ax.config.spine_lw_left,
            spine_lw_right: ax.config.spine_lw_right,
            grid_linestyle_x: ax.config.grid_linestyle_x,
            grid_linestyle_y: ax.config.grid_linestyle_y,
            grid_linewidth_x: ax.config.grid_linewidth_x,
            grid_linewidth_y: ax.config.grid_linewidth_y,
            grid_alpha_x: ax.config.grid_alpha_x,
            grid_alpha_y: ax.config.grid_alpha_y,
            grid_color_x: ax.config.grid_color_x,
            grid_color_y: ax.config.grid_color_y,
        });
    }

    // Align sibling titles & outer top abc labels per grid row when requested
    if spec.grid.align_row_titles {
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
                    let xtick_top = if resolve_wcs_tick_placement(ax).x_tick_loc == Some(Side::Top)
                    {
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

    // Align bottom x-labels horizontally across each row and left y-labels vertically across each column
    if spec.grid.align_labels {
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

    let scale_x = |v: f64| if chrome_sx < 1.0 { v * chrome_sx } else { v };
    let scale_y = |v: f64| if chrome_sy < 1.0 { v * chrome_sy } else { v };
    let scale_side = |side: Side, v: f64| match side {
        Side::Left | Side::Right => scale_x(v),
        Side::Top | Side::Bottom => scale_y(v),
    };

    // 12. Suptitle, spanning labels & row/column super-labels
    let suptitle = suptitle_clean.map(|text| {
        let min_x = left_pad + 0.5 * suptitle_w;
        let max_x = figure_width_pt - right_pad - 0.5 * suptitle_w;
        let sx = if min_x <= max_x {
            grid_rect.center_x().clamp(min_x, max_x)
        } else {
            0.5 * figure_width_pt
        };
        let sy = (top_pad + scale_y(0.5 * suptitle_h)).clamp(0.0, figure_height_pt);
        PositionedText {
            text: text.to_string(),
            x: sx.clamp(0.0, figure_width_pt),
            y: sy,
            font_size: theme.suptitle_size,
            weight: theme.suptitle_weight,
            color: theme.title_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
        }
    });

    let label_pad_x = scale_x(theme.label_pad);
    let label_pad_y = scale_y(theme.label_pad);

    let mut span_labels = Vec::new();
    if let Some((sx, sx_rot)) = span_x_text {
        span_labels.push(PositionedText {
            text: sx,
            x: grid_rect.center_x().clamp(0.0, figure_width_pt),
            y: (grid_y1 + row_bottom_pad[nrows - 1] + label_pad_y + scale_y(0.5 * span_x_h))
                .clamp(0.0, figure_height_pt),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: sx_rot,
        });
    }
    if let Some((sy, sy_rot)) = span_y_text {
        span_labels.push(PositionedText {
            text: sy,
            x: (grid_x0 - col_left_pad[0] - label_pad_x - scale_x(0.5 * span_y_h))
                .clamp(0.0, figure_width_pt),
            y: grid_rect.center_y().clamp(0.0, figure_height_pt),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: sy_rot,
        });
    }

    // Grid row/column super-labels (left_labels, right_labels, top_labels, bottom_labels)
    for (r, raw_lbl) in spec.grid.left_labels.iter().take(nrows).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (grid_x0
                    - col_left_pad[0]
                    - span_y_band
                    - label_pad_x
                    - scale_x(0.5 * left_labels_h))
                .clamp(0.0, figure_width_pt),
                y: (row_y[r] + 0.5 * row_h[r]).clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    for (r, raw_lbl) in spec.grid.right_labels.iter().take(nrows).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (grid_x1
                    + col_right_pad[ncols - 1]
                    + label_pad_x
                    + scale_x(0.5 * right_labels_h))
                .clamp(0.0, figure_width_pt),
                y: (row_y[r] + 0.5 * row_h[r]).clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    for (c, raw_lbl) in spec.grid.top_labels.iter().take(ncols).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (col_x[c] + 0.5 * col_w[c]).clamp(0.0, figure_width_pt),
                y: (grid_y0 - row_top_pad[0] - label_pad_y - scale_y(0.5 * top_labels_h))
                    .clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }
    for (c, raw_lbl) in spec.grid.bottom_labels.iter().take(ncols).enumerate() {
        let t = raw_lbl.trim();
        if !t.is_empty() {
            span_labels.push(PositionedText {
                text: t.to_string(),
                x: (col_x[c] + 0.5 * col_w[c]).clamp(0.0, figure_width_pt),
                y: (grid_y1
                    + row_bottom_pad[nrows - 1]
                    + span_x_band
                    + label_pad_y
                    + scale_y(0.5 * bottom_labels_h))
                .clamp(0.0, figure_height_pt),
                font_size: theme.label_size,
                weight: FontWeight::Bold,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }

    // 13. Lay out all colorbars and legends with 1D interval track packing per (target, side)
    let axes_base_cursors: Vec<SideReservation> = (0..n_axes)
        .map(|i| {
            let m = &metrics[i];
            let ax = &spec.axes[i];
            let chrome = m.side_chrome(ax);
            let deflected_top =
                if !ax.config.title_above && ax.panels.iter().any(|p| p.side == Side::Top) {
                    m.top_text_space
                } else {
                    0.0
                };
            SideReservation {
                left: scale_x(chrome.left + m.sec_axes.left + m.panels.left),
                right: scale_x(chrome.right + m.sec_axes.right + m.panels.right),
                top: scale_y(chrome.top + m.sec_axes.top + m.panels.top + deflected_top),
                bottom: scale_y(chrome.bottom + m.sec_axes.bottom + m.panels.bottom),
            }
        })
        .collect();

    let mut gridspan_col_left_cursors: Vec<Vec<f64>> = (0..ncols)
        .map(|c| vec![col_left_axes_pad[c]; nrows])
        .collect();
    let mut gridspan_col_right_cursors: Vec<Vec<f64>> = (0..ncols)
        .map(|c| vec![col_right_axes_pad[c]; nrows])
        .collect();
    let mut gridspan_row_top_cursors: Vec<Vec<f64>> = (0..nrows)
        .map(|r| vec![row_top_axes_pad[r]; ncols])
        .collect();
    let mut gridspan_row_bottom_cursors: Vec<Vec<f64>> = (0..nrows)
        .map(|r| vec![row_bottom_axes_pad[r]; ncols])
        .collect();

    let fig_base_cursors = SideReservation {
        left: col_left_pad[0] + span_y_band + left_labels_band,
        right: col_right_pad[ncols - 1] + right_labels_band,
        top: row_top_pad[0] + top_labels_band,
        bottom: row_bottom_pad[nrows - 1] + span_x_band + bottom_labels_band,
    };

    // Pass 13a: Pack non-overlapping outer guides into tracks per (target, side) using final geometry
    let mut place_axes_packers: Vec<SideTrackPackers> = vec![SideTrackPackers::default(); n_axes];
    let mut place_fig_packers = SideTrackPackers::default();
    let mut guide_track_indices: Vec<Option<usize>> = Vec::with_capacity(measured_guides.len());
    for mg in &measured_guides {
        let track_idx = match mg {
            MeasuredGuide::Colorbar {
                target,
                target_axes_id,
                measured,
            } if measured.inset.is_none() => {
                let amount = scale_side(measured.side, measured.pad_pt + measured.total_extent_pt);
                match *target {
                    ResolvedTarget::Axes(idx) => {
                        let pb = target_axes_id
                            .and_then(|id| find_subaxes_plot_box(&axes_layouts[idx], id))
                            .unwrap_or(axes_layouts[idx].plot_box);
                        let par_len = match measured.side {
                            Side::Top | Side::Bottom => pb.width,
                            Side::Left | Side::Right => pb.height,
                        };
                        let span = colorbar_parallel_span(measured, par_len);
                        Some(
                            place_axes_packers[idx]
                                .for_side_mut(measured.side)
                                .place(span, amount),
                        )
                    }
                    ResolvedTarget::Figure => {
                        let par_len = match measured.side {
                            Side::Top | Side::Bottom => grid_rect.width,
                            Side::Left | Side::Right => grid_rect.height,
                        };
                        let span = colorbar_parallel_span(measured, par_len);
                        Some(
                            place_fig_packers
                                .for_side_mut(measured.side)
                                .place(span, amount),
                        )
                    }
                    ResolvedTarget::GridSpan { .. } => None,
                }
            }
            MeasuredGuide::Legend { target, measured }
                if measured.bbox_to_anchor.is_none()
                    && (measured.box_width > 0.0 || measured.box_height > 0.0) =>
            {
                if let Some(side) = legend_outer_side(measured.loc) {
                    let ext = match side {
                        Side::Left | Side::Right => measured.box_width,
                        Side::Top | Side::Bottom => measured.box_height,
                    };
                    let amount = scale_side(side, measured.pad_pt + ext);
                    match *target {
                        ResolvedTarget::Axes(idx) => {
                            let pb = axes_layouts[idx].plot_box;
                            let par_len = match side {
                                Side::Top | Side::Bottom => pb.width,
                                Side::Left | Side::Right => pb.height,
                            };
                            let span = legend_parallel_span(measured, side, par_len);
                            Some(
                                place_axes_packers[idx]
                                    .for_side_mut(side)
                                    .place(span, amount),
                            )
                        }
                        ResolvedTarget::Figure => {
                            let par_len = match side {
                                Side::Top | Side::Bottom => grid_rect.width,
                                Side::Left | Side::Right => grid_rect.height,
                            };
                            let span = legend_parallel_span(measured, side, par_len);
                            Some(place_fig_packers.for_side_mut(side).place(span, amount))
                        }
                        ResolvedTarget::GridSpan { .. } => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        guide_track_indices.push(track_idx);
    }

    let mut colorbars: Vec<ColorbarLayout> = Vec::new();
    let mut legends: Vec<LegendLayout> = Vec::new();

    // Pass 13b: Place guides at each track's resolved outward offset
    for (mg_idx, mg) in measured_guides.iter().enumerate() {
        match mg {
            MeasuredGuide::Colorbar {
                target,
                target_axes_id,
                measured,
            } => {
                let anchor_rect = if measured.inset.is_some() {
                    match *target {
                        ResolvedTarget::Axes(idx) => target_axes_id
                            .and_then(|id| find_subaxes_plot_box(&axes_layouts[idx], id))
                            .unwrap_or(axes_layouts[idx].plot_box),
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
                            Rect::new(sx, sy, sr - sx, sb - sy)
                        }
                        ResolvedTarget::Figure => grid_rect,
                    }
                } else {
                    match *target {
                        ResolvedTarget::Axes(idx) => {
                            let is_subaxes =
                                target_axes_id.is_some_and(|id| id != axes_layouts[idx].axes_id);
                            let pb = target_axes_id
                                .and_then(|id| find_subaxes_plot_box(&axes_layouts[idx], id))
                                .unwrap_or(axes_layouts[idx].plot_box);
                            let base = &axes_base_cursors[idx];
                            let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                            let track_off = place_axes_packers[idx]
                                .for_side(measured.side)
                                .track_offset(track_idx);
                            match measured.side {
                                Side::Left => {
                                    let off = if is_subaxes { 0.0 } else { base.left } + track_off;
                                    Rect::new(pb.x - off, pb.y, pb.width + off, pb.height)
                                }
                                Side::Right => {
                                    let off = if is_subaxes { 0.0 } else { base.right } + track_off;
                                    Rect::new(pb.x, pb.y, pb.width + off, pb.height)
                                }
                                Side::Top => {
                                    let off = if is_subaxes { 0.0 } else { base.top } + track_off;
                                    Rect::new(pb.x, pb.y - off, pb.width, pb.height + off)
                                }
                                Side::Bottom => {
                                    let off =
                                        if is_subaxes { 0.0 } else { base.bottom } + track_off;
                                    Rect::new(pb.x, pb.y, pb.width, pb.height + off)
                                }
                            }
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
                            let amount = scale_side(
                                measured.side,
                                measured.pad_pt + measured.total_extent_pt,
                            );

                            match measured.side {
                                Side::Left => {
                                    let off = (row_start..=row_end)
                                        .map(|r| gridspan_col_left_cursors[col_start][r])
                                        .fold(0.0_f64, f64::max);
                                    for r in row_start..=row_end {
                                        gridspan_col_left_cursors[col_start][r] = off + amount;
                                    }
                                    Rect::new(sx - off, sy, sr - sx + off, sb - sy)
                                }
                                Side::Right => {
                                    let off = (row_start..=row_end)
                                        .map(|r| gridspan_col_right_cursors[col_end][r])
                                        .fold(0.0_f64, f64::max);
                                    for r in row_start..=row_end {
                                        gridspan_col_right_cursors[col_end][r] = off + amount;
                                    }
                                    Rect::new(sx, sy, (sr - sx) + off, sb - sy)
                                }
                                Side::Top => {
                                    let off = (col_start..=col_end)
                                        .map(|c| gridspan_row_top_cursors[row_start][c])
                                        .fold(0.0_f64, f64::max);
                                    for c in col_start..=col_end {
                                        gridspan_row_top_cursors[row_start][c] = off + amount;
                                    }
                                    Rect::new(sx, sy - off, sr - sx, sb - sy + off)
                                }
                                Side::Bottom => {
                                    let off = (col_start..=col_end)
                                        .map(|c| gridspan_row_bottom_cursors[row_end][c])
                                        .fold(0.0_f64, f64::max);
                                    for c in col_start..=col_end {
                                        gridspan_row_bottom_cursors[row_end][c] = off + amount;
                                    }
                                    Rect::new(sx, sy, sr - sx, (sb - sy) + off)
                                }
                            }
                        }
                        ResolvedTarget::Figure => {
                            let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                            let track_off = place_fig_packers
                                .for_side(measured.side)
                                .track_offset(track_idx);
                            match measured.side {
                                Side::Left => {
                                    let off = fig_base_cursors.left + track_off;
                                    Rect::new(
                                        grid_rect.x - off,
                                        grid_rect.y,
                                        grid_rect.width + off,
                                        grid_rect.height,
                                    )
                                }
                                Side::Right => {
                                    let off = fig_base_cursors.right + track_off;
                                    Rect::new(
                                        grid_rect.x,
                                        grid_rect.y,
                                        grid_rect.width + off,
                                        grid_rect.height,
                                    )
                                }
                                Side::Top => {
                                    let off = fig_base_cursors.top + track_off;
                                    Rect::new(
                                        grid_rect.x,
                                        grid_rect.y - off,
                                        grid_rect.width,
                                        grid_rect.height + off,
                                    )
                                }
                                Side::Bottom => {
                                    let off = fig_base_cursors.bottom + track_off;
                                    Rect::new(
                                        grid_rect.x,
                                        grid_rect.y,
                                        grid_rect.width,
                                        grid_rect.height + off,
                                    )
                                }
                            }
                        }
                    }
                };
                let mut cb = if measured.inset.is_none() {
                    let side_scale = match measured.side {
                        Side::Left | Side::Right => chrome_sx,
                        Side::Top | Side::Bottom => chrome_sy,
                    };
                    if side_scale < 1.0 {
                        let mut scaled = measured.clone();
                        scaled.pad_pt *= side_scale;
                        layout_colorbar(&scaled, anchor_rect, theme)
                    } else {
                        layout_colorbar(measured, anchor_rect, theme)
                    }
                } else {
                    layout_colorbar(measured, anchor_rect, theme)
                };

                if measured.inset.is_none() {
                    let clamped_w = cb.bar_rect.width.min(figure_width_pt).max(0.0);
                    let clamped_h = cb.bar_rect.height.min(figure_height_pt).max(0.0);
                    let clamped_x = cb
                        .bar_rect
                        .x
                        .clamp(0.0, (figure_width_pt - clamped_w).max(0.0));
                    let clamped_y = cb
                        .bar_rect
                        .y
                        .clamp(0.0, (figure_height_pt - clamped_h).max(0.0));
                    if (clamped_x - cb.bar_rect.x).abs() > 1e-6
                        || (clamped_y - cb.bar_rect.y).abs() > 1e-6
                        || (clamped_w - cb.bar_rect.width).abs() > 1e-6
                        || (clamped_h - cb.bar_rect.height).abs() > 1e-6
                    {
                        let dx = clamped_x - cb.bar_rect.x;
                        let dy = clamped_y - cb.bar_rect.y;
                        cb.bar_rect = Rect::new(clamped_x, clamped_y, clamped_w, clamped_h);
                        if let Some(lbl) = cb.label.as_mut() {
                            lbl.x = (lbl.x + dx).clamp(0.0, figure_width_pt);
                            lbl.y = (lbl.y + dy).clamp(0.0, figure_height_pt);
                        }
                    } else if (chrome_sx < 1.0 || chrome_sy < 1.0)
                        && let Some(lbl) = cb.label.as_mut()
                    {
                        lbl.x = lbl.x.clamp(0.0, figure_width_pt);
                        lbl.y = lbl.y.clamp(0.0, figure_height_pt);
                    }
                }
                colorbars.push(cb);
            }
            MeasuredGuide::Legend { target, measured } => {
                if measured.box_width <= 0.0 && measured.box_height <= 0.0 {
                    continue;
                }
                let outer_side = if measured.bbox_to_anchor.is_some() {
                    None
                } else {
                    legend_outer_side(measured.loc)
                };
                let scaled_legend_owned;
                let eff_legend = if let Some(side) = outer_side {
                    let side_scale = match side {
                        Side::Left | Side::Right => chrome_sx,
                        Side::Top | Side::Bottom => chrome_sy,
                    };
                    if side_scale < 1.0 {
                        let mut s = measured.clone();
                        s.pad_pt *= side_scale;
                        scaled_legend_owned = s;
                        &scaled_legend_owned
                    } else {
                        measured
                    }
                } else {
                    measured
                };
                let mut ll = match (*target, outer_side) {
                    // Inner legend
                    (ResolvedTarget::Axes(idx), None) => {
                        layout_legend(eff_legend, axes_layouts[idx].plot_box, theme)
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
                        layout_legend(eff_legend, Rect::new(sx, sy, sr - sx, sb - sy), theme)
                    }
                    (ResolvedTarget::Figure, None) => layout_legend(eff_legend, grid_rect, theme),

                    // Outer legend
                    (ResolvedTarget::Axes(idx), Some(side)) => {
                        let pb = axes_layouts[idx].plot_box;
                        let base = &axes_base_cursors[idx];
                        let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                        let track_off = place_axes_packers[idx]
                            .for_side(side)
                            .track_offset(track_idx);
                        let anchor = match side {
                            Side::Left => {
                                let off = base.left + track_off;
                                Rect::new(pb.x - off, pb.y, pb.width + off, pb.height)
                            }
                            Side::Right => {
                                let off = base.right + track_off;
                                Rect::new(pb.x, pb.y, pb.width + off, pb.height)
                            }
                            Side::Top => {
                                let off = base.top + track_off;
                                Rect::new(pb.x, pb.y - off, pb.width, pb.height + off)
                            }
                            Side::Bottom => {
                                let off = base.bottom + track_off;
                                Rect::new(pb.x, pb.y, pb.width, pb.height + off)
                            }
                        };
                        layout_legend(eff_legend, anchor, theme)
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
                        let amount = scale_side(side, measured.pad_pt + ext);
                        let anchor = match side {
                            Side::Left => {
                                let off = (row_start..=row_end)
                                    .map(|r| gridspan_col_left_cursors[col_start][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_left_cursors[col_start][r] = off + amount;
                                }
                                Rect::new(sx - off, sy, sr - sx + off, sb - sy)
                            }
                            Side::Right => {
                                let off = (row_start..=row_end)
                                    .map(|r| gridspan_col_right_cursors[col_end][r])
                                    .fold(0.0_f64, f64::max);
                                for r in row_start..=row_end {
                                    gridspan_col_right_cursors[col_end][r] = off + amount;
                                }
                                Rect::new(sx, sy, (sr - sx) + off, sb - sy)
                            }
                            Side::Top => {
                                let off = (col_start..=col_end)
                                    .map(|c| gridspan_row_top_cursors[row_start][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_top_cursors[row_start][c] = off + amount;
                                }
                                Rect::new(sx, sy - off, sr - sx, sb - sy + off)
                            }
                            Side::Bottom => {
                                let off = (col_start..=col_end)
                                    .map(|c| gridspan_row_bottom_cursors[row_end][c])
                                    .fold(0.0_f64, f64::max);
                                for c in col_start..=col_end {
                                    gridspan_row_bottom_cursors[row_end][c] = off + amount;
                                }
                                Rect::new(sx, sy, sr - sx, (sb - sy) + off)
                            }
                        };
                        layout_legend(eff_legend, anchor, theme)
                    }
                    (ResolvedTarget::Figure, Some(side)) => {
                        let track_idx = guide_track_indices[mg_idx].unwrap_or(0);
                        let track_off = place_fig_packers.for_side(side).track_offset(track_idx);
                        let anchor = match side {
                            Side::Left => {
                                let off = fig_base_cursors.left + track_off;
                                Rect::new(
                                    grid_rect.x - off,
                                    grid_rect.y,
                                    grid_rect.width + off,
                                    grid_rect.height,
                                )
                            }
                            Side::Right => {
                                let off = fig_base_cursors.right + track_off;
                                Rect::new(
                                    grid_rect.x,
                                    grid_rect.y,
                                    grid_rect.width + off,
                                    grid_rect.height,
                                )
                            }
                            Side::Top => {
                                let off = fig_base_cursors.top + track_off;
                                Rect::new(
                                    grid_rect.x,
                                    grid_rect.y - off,
                                    grid_rect.width,
                                    grid_rect.height + off,
                                )
                            }
                            Side::Bottom => {
                                let off = fig_base_cursors.bottom + track_off;
                                Rect::new(
                                    grid_rect.x,
                                    grid_rect.y,
                                    grid_rect.width,
                                    grid_rect.height + off,
                                )
                            }
                        };
                        layout_legend(eff_legend, anchor, theme)
                    }
                };

                // Clamp legend box inside figure canvas if outer/default legend overflows
                // (preserve exact user-specified bbox_to_anchor placement when set).
                if measured.bbox_to_anchor.is_none() {
                    let clamped_w = ll.box_rect.width.min(figure_width_pt).max(0.0);
                    let clamped_h = ll.box_rect.height.min(figure_height_pt).max(0.0);
                    let clamped_x = ll
                        .box_rect
                        .x
                        .clamp(0.0, (figure_width_pt - clamped_w).max(0.0));
                    let clamped_y = ll
                        .box_rect
                        .y
                        .clamp(0.0, (figure_height_pt - clamped_h).max(0.0));
                    if (clamped_x - ll.box_rect.x).abs() > 1e-6
                        || (clamped_y - ll.box_rect.y).abs() > 1e-6
                        || (clamped_w - ll.box_rect.width).abs() > 1e-6
                        || (clamped_h - ll.box_rect.height).abs() > 1e-6
                    {
                        let clamped_rect = Rect::new(clamped_x, clamped_y, clamped_w, clamped_h);
                        ll = layout_legend_in_box(eff_legend, clamped_rect, theme);
                    }
                }
                legends.push(ll);
            }
        }
    }

    Ok(LayoutResult {
        figure_width_pt,
        figure_height_pt,
        dpi: spec.dpi,
        theme: eff_theme,
        suptitle,
        axes: axes_layouts,
        span_labels,
        colorbars,
        legends,
    })
}
