use super::*;

#[derive(Debug, Clone)]
pub(super) enum MeasuredGuide {
    Colorbar {
        target: ResolvedTarget,
        target_axes_id: Option<usize>,
        measured: MeasuredColorbar,
    },
    Legend {
        target: ResolvedTarget,
        target_axes_id: Option<usize>,
        measured: MeasuredLegend,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ResolvedTarget {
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
pub(super) struct SideReservation {
    pub(super) left: f64,
    pub(super) right: f64,
    pub(super) top: f64,
    pub(super) bottom: f64,
}

impl SideReservation {
    pub(super) fn add(&mut self, side: Side, amount: f64) {
        match side {
            Side::Left => self.left += amount,
            Side::Right => self.right += amount,
            Side::Top => self.top += amount,
            Side::Bottom => self.bottom += amount,
        }
    }

    pub(super) fn max_side(&mut self, side: Side, amount: f64) {
        match side {
            Side::Left => self.left = self.left.max(amount),
            Side::Right => self.right = self.right.max(amount),
            Side::Top => self.top = self.top.max(amount),
            Side::Bottom => self.bottom = self.bottom.max(amount),
        }
    }
}

pub(super) const GUIDE_TRACK_GAP_PT: f64 = 4.0;

#[derive(Debug, Clone, Default)]
pub(super) struct GuideTrack {
    pub(super) spans: Vec<(f64, f64)>,
    pub(super) max_depth: f64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct GuideTrackPacker {
    pub(super) tracks: Vec<GuideTrack>,
}

impl GuideTrackPacker {
    pub(super) fn place(&mut self, span: (f64, f64), depth: f64) -> usize {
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

    pub(super) fn track_offset(&self, track_idx: usize) -> f64 {
        self.tracks[..track_idx].iter().map(|t| t.max_depth).sum()
    }

    pub(super) fn total_depth(&self) -> f64 {
        self.tracks.iter().map(|t| t.max_depth).sum()
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct SideTrackPackers {
    pub(super) left: GuideTrackPacker,
    pub(super) right: GuideTrackPacker,
    pub(super) top: GuideTrackPacker,
    pub(super) bottom: GuideTrackPacker,
}

impl SideTrackPackers {
    pub(super) fn for_side(&self, side: Side) -> &GuideTrackPacker {
        match side {
            Side::Left => &self.left,
            Side::Right => &self.right,
            Side::Top => &self.top,
            Side::Bottom => &self.bottom,
        }
    }

    pub(super) fn for_side_mut(&mut self, side: Side) -> &mut GuideTrackPacker {
        match side {
            Side::Left => &mut self.left,
            Side::Right => &mut self.right,
            Side::Top => &mut self.top,
            Side::Bottom => &mut self.bottom,
        }
    }
}

pub(super) fn aligned_interval(parallel_len: f64, span_len: f64, align: GuideAlign) -> (f64, f64) {
    let l = parallel_len.max(1.0);
    let s = span_len.max(0.0);
    match align {
        GuideAlign::Start => (0.0, s),
        GuideAlign::Center => (0.5 * (l - s), 0.5 * (l + s)),
        GuideAlign::End => (l - s, l),
    }
}

pub(super) fn colorbar_parallel_span(mc: &MeasuredColorbar, parallel_len: f64) -> (f64, f64) {
    let frac = mc
        .length_frac
        .filter(|f| f.is_finite() && *f > 0.0)
        .map(|f| f.clamp(0.05, 1.0))
        .unwrap_or(1.0);
    let len = (parallel_len * frac).max(1.0);
    aligned_interval(parallel_len, len, mc.align)
}

pub(super) fn legend_parallel_span(
    ml: &MeasuredLegend,
    side: Side,
    parallel_len: f64,
) -> (f64, f64) {
    let len = match side {
        Side::Top | Side::Bottom => ml.box_width,
        Side::Left | Side::Right => ml.box_height,
    };
    aligned_interval(parallel_len, len, ml.align)
}

pub(super) fn twin_active_side(twin: &AxesSpec, kind: TwinKind) -> Side {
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
pub(super) fn spine_outward_pt_and_frac(side: Side, offsets: &[SpineOffset]) -> (f64, f64) {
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

pub(super) fn max_outward_fracs_for_axes(ax: &AxesSpec) -> (f64, f64, f64, f64) {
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

pub(super) fn effective_xlabel_rotation(ax: &AxesSpec) -> f64 {
    ax.config
        .xlabel_rotation
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
}

pub(super) fn effective_ylabel_rotation(ax: &AxesSpec) -> f64 {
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
pub(super) fn rotated_label_extents(w: f64, h: f64, rotation_deg: f64) -> (f64, f64) {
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

pub(super) fn measure_twin_chrome(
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

pub(super) fn build_twin_axis_layout(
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

pub(super) fn legend_outer_side(loc: LegendLocation) -> Option<Side> {
    match loc {
        LegendLocation::OuterTop => Some(Side::Top),
        LegendLocation::OuterBottom => Some(Side::Bottom),
        LegendLocation::OuterLeft => Some(Side::Left),
        LegendLocation::OuterRight => Some(Side::Right),
        _ => None,
    }
}

pub(super) fn axes_contains_id(ax: &AxesSpec, id: usize) -> bool {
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

pub(super) fn find_subaxes_plot_box(layout: &AxesLayout, target_id: usize) -> Option<Rect> {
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

pub(super) fn resolve_guide_target(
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
