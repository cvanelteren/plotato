use super::super::*;
use super::dimensions::SolvedDimensions;
use std::collections::HashMap;

pub(super) struct GuidePlacementContext<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) metrics: &'a [AxesMetrics],
    pub(super) axes_layouts: &'a [AxesLayout],
    pub(super) dims: &'a SolvedDimensions,
    pub(super) measured_guides: &'a [MeasuredGuide],
    pub(super) theme: &'a Theme,
}

struct PackedGuideTracks {
    place_axes_packers: Vec<SideTrackPackers>,
    place_subaxes_packers: HashMap<usize, SideTrackPackers>,
    place_fig_packers: SideTrackPackers,
    guide_track_indices: Vec<Option<usize>>,
}

struct GridSpanCursors {
    col_left: Vec<Vec<f64>>,
    col_right: Vec<Vec<f64>>,
    row_top: Vec<Vec<f64>>,
    row_bottom: Vec<Vec<f64>>,
}

impl GridSpanCursors {
    fn new(dims: &SolvedDimensions, nrows: usize, ncols: usize) -> Self {
        Self {
            col_left: (0..ncols)
                .map(|c| vec![dims.col_left_axes_pad[c]; nrows])
                .collect(),
            col_right: (0..ncols)
                .map(|c| vec![dims.col_right_axes_pad[c]; nrows])
                .collect(),
            row_top: (0..nrows)
                .map(|r| vec![dims.row_top_axes_pad[r]; ncols])
                .collect(),
            row_bottom: (0..nrows)
                .map(|r| vec![dims.row_bottom_axes_pad[r]; ncols])
                .collect(),
        }
    }

    fn advance_and_anchor(
        &mut self,
        side: Side,
        span: (usize, usize, usize, usize),
        rect: [f64; 4],
        amount: f64,
    ) -> Rect {
        let (row_start, row_end, col_start, col_end) = span;
        let [sx, sr, sy, sb] = rect;
        match side {
            Side::Left => {
                let off = self.col_left[col_start][row_start..=row_end]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                self.col_left[col_start][row_start..=row_end].fill(off + amount);
                Rect::new(sx - off, sy, sr - sx + off, sb - sy)
            }
            Side::Right => {
                let off = self.col_right[col_end][row_start..=row_end]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                self.col_right[col_end][row_start..=row_end].fill(off + amount);
                Rect::new(sx, sy, (sr - sx) + off, sb - sy)
            }
            Side::Top => {
                let off = self.row_top[row_start][col_start..=col_end]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                self.row_top[row_start][col_start..=col_end].fill(off + amount);
                Rect::new(sx, sy - off, sr - sx, sb - sy + off)
            }
            Side::Bottom => {
                let off = self.row_bottom[row_end][col_start..=col_end]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                self.row_bottom[row_end][col_start..=col_end].fill(off + amount);
                Rect::new(sx, sy, sr - sx, (sb - sy) + off)
            }
        }
    }
}

pub(super) fn place_all_guides(
    ctx: &GuidePlacementContext<'_>,
) -> (Vec<ColorbarLayout>, Vec<LegendLayout>) {
    let spec = ctx.spec;
    let dims = ctx.dims;
    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    let n_axes = spec.axes.len();

    let axes_base_cursors: Vec<SideReservation> = (0..n_axes)
        .map(|i| {
            let m = &ctx.metrics[i];
            let ax = &spec.axes[i];
            let chrome = m.side_chrome(ax);
            let deflected_top =
                if !ax.config.title_above && ax.panels.iter().any(|p| p.side == Side::Top) {
                    m.top_text_space
                } else {
                    0.0
                };
            SideReservation {
                left: dims.scale_x(chrome.left + m.sec_axes.left + m.panels.left),
                right: dims.scale_x(chrome.right + m.sec_axes.right + m.panels.right),
                top: dims.scale_y(chrome.top + m.sec_axes.top + m.panels.top + deflected_top),
                bottom: dims.scale_y(chrome.bottom + m.sec_axes.bottom + m.panels.bottom),
            }
        })
        .collect();

    let mut gridspan_cursors = GridSpanCursors::new(dims, nrows, ncols);

    let fig_base_cursors = SideReservation {
        left: dims.col_left_pad[0] + dims.bands.span_y_band + dims.bands.left_labels_band,
        right: dims.col_right_pad[ncols - 1] + dims.bands.right_labels_band,
        top: dims.row_top_pad[0] + dims.bands.top_labels_band,
        bottom: dims.row_bottom_pad[nrows - 1]
            + dims.bands.span_x_band
            + dims.bands.bottom_labels_band,
    };

    // Pass 13a: Pack non-overlapping outer guides into tracks per (target, side) using final geometry
    let packed = pack_final_guide_tracks(ctx);

    let mut colorbars: Vec<ColorbarLayout> = Vec::new();
    let mut legends: Vec<LegendLayout> = Vec::new();

    let mut cursors = GuideCursors {
        axes_base: &axes_base_cursors,
        fig_base: &fig_base_cursors,
        packed: &packed,
        gridspan: &mut gridspan_cursors,
    };

    // Pass 13b: Place guides at each track's resolved outward offset
    for (mg_idx, mg) in ctx.measured_guides.iter().enumerate() {
        match mg {
            MeasuredGuide::Colorbar {
                target,
                target_axes_id,
                measured,
            } => {
                colorbars.push(place_colorbar_guide(
                    ctx,
                    mg_idx,
                    *target,
                    *target_axes_id,
                    measured,
                    &mut cursors,
                ));
            }
            MeasuredGuide::Legend {
                target,
                target_axes_id,
                measured,
            } => {
                if let Some(ll) = place_legend_guide(
                    ctx,
                    mg_idx,
                    *target,
                    *target_axes_id,
                    measured,
                    &mut cursors,
                ) {
                    legends.push(ll);
                }
            }
        }
    }

    (colorbars, legends)
}

fn pack_final_guide_tracks(ctx: &GuidePlacementContext<'_>) -> PackedGuideTracks {
    let n_axes = ctx.spec.axes.len();
    let dims = ctx.dims;
    let grid_rect = dims.grid_rect;

    let mut place_axes_packers: Vec<SideTrackPackers> = vec![SideTrackPackers::default(); n_axes];
    let mut place_subaxes_packers: HashMap<usize, SideTrackPackers> = HashMap::new();
    let mut place_fig_packers = SideTrackPackers::default();
    let mut guide_track_indices: Vec<Option<usize>> = Vec::with_capacity(ctx.measured_guides.len());

    for mg in ctx.measured_guides {
        let track_idx = match mg {
            MeasuredGuide::Colorbar {
                target,
                target_axes_id,
                measured,
            } if measured.inset.is_none() => {
                let amount =
                    dims.scale_side(measured.side, measured.pad_pt + measured.total_extent_pt);
                match *target {
                    ResolvedTarget::Axes(idx) => {
                        let pb = target_axes_id
                            .and_then(|id| find_subaxes_plot_box(&ctx.axes_layouts[idx], id))
                            .unwrap_or(ctx.axes_layouts[idx].plot_box);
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
            MeasuredGuide::Legend {
                target,
                target_axes_id,
                measured,
            } if measured.bbox_to_anchor.is_none()
                && (measured.box_width > 0.0 || measured.box_height > 0.0) =>
            {
                if let Some(side) = legend_outer_side(measured.loc) {
                    let ext = match side {
                        Side::Left | Side::Right => measured.box_width,
                        Side::Top | Side::Bottom => measured.box_height,
                    };
                    let amount = dims.scale_side(side, measured.pad_pt + ext);
                    match *target {
                        ResolvedTarget::Axes(idx) => {
                            let is_subaxes = target_axes_id
                                .is_some_and(|id| id != ctx.axes_layouts[idx].axes_id);
                            let pb = target_axes_id
                                .and_then(|id| find_subaxes_plot_box(&ctx.axes_layouts[idx], id))
                                .unwrap_or(ctx.axes_layouts[idx].plot_box);
                            let par_len = match side {
                                Side::Top | Side::Bottom => pb.width,
                                Side::Left | Side::Right => pb.height,
                            };
                            let span = legend_parallel_span(measured, side, par_len);
                            let packer = if let (true, Some(sub_id)) = (is_subaxes, *target_axes_id)
                            {
                                place_subaxes_packers.entry(sub_id).or_default()
                            } else {
                                &mut place_axes_packers[idx]
                            };
                            Some(packer.for_side_mut(side).place(span, amount))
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

    PackedGuideTracks {
        place_axes_packers,
        place_subaxes_packers,
        place_fig_packers,
        guide_track_indices,
    }
}

#[inline]
fn offset_anchor_rect(rect: Rect, side: Side, off: f64) -> Rect {
    match side {
        Side::Left => Rect::new(rect.x - off, rect.y, rect.width + off, rect.height),
        Side::Right => Rect::new(rect.x, rect.y, rect.width + off, rect.height),
        Side::Top => Rect::new(rect.x, rect.y - off, rect.width, rect.height + off),
        Side::Bottom => Rect::new(rect.x, rect.y, rect.width, rect.height + off),
    }
}

#[inline]
fn base_side_offset(base: &SideReservation, side: Side) -> f64 {
    match side {
        Side::Left => base.left,
        Side::Right => base.right,
        Side::Top => base.top,
        Side::Bottom => base.bottom,
    }
}

struct GuideCursors<'a> {
    axes_base: &'a [SideReservation],
    fig_base: &'a SideReservation,
    packed: &'a PackedGuideTracks,
    gridspan: &'a mut GridSpanCursors,
}

fn place_colorbar_guide(
    ctx: &GuidePlacementContext<'_>,
    mg_idx: usize,
    target: ResolvedTarget,
    target_axes_id: Option<usize>,
    measured: &MeasuredColorbar,
    cursors: &mut GuideCursors<'_>,
) -> ColorbarLayout {
    let axes_base_cursors = cursors.axes_base;
    let fig_base_cursors = cursors.fig_base;
    let packed = cursors.packed;
    let gridspan_cursors = &mut *cursors.gridspan;
    let dims = ctx.dims;
    let theme = ctx.theme;
    let grid_rect = dims.grid_rect;
    let figure_width_pt = dims.figure_width_pt;
    let figure_height_pt = dims.figure_height_pt;

    let anchor_rect = if measured.inset.is_some() {
        match target {
            ResolvedTarget::Axes(idx) => target_axes_id
                .and_then(|id| find_subaxes_plot_box(&ctx.axes_layouts[idx], id))
                .unwrap_or(ctx.axes_layouts[idx].plot_box),
            ResolvedTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => {
                let sx = dims.col_x[col_start];
                let sr = dims.col_x[col_end] + dims.col_w[col_end];
                let sy = dims.row_y[row_start];
                let sb = dims.row_y[row_end] + dims.row_h[row_end];
                Rect::new(sx, sy, sr - sx, sb - sy)
            }
            ResolvedTarget::Figure => grid_rect,
        }
    } else {
        match target {
            ResolvedTarget::Axes(idx) => {
                let is_subaxes =
                    target_axes_id.is_some_and(|id| id != ctx.axes_layouts[idx].axes_id);
                let pb = target_axes_id
                    .and_then(|id| find_subaxes_plot_box(&ctx.axes_layouts[idx], id))
                    .unwrap_or(ctx.axes_layouts[idx].plot_box);
                let base = &axes_base_cursors[idx];
                let track_idx = packed.guide_track_indices[mg_idx].unwrap_or(0);
                let track_off = packed.place_axes_packers[idx]
                    .for_side(measured.side)
                    .track_offset(track_idx);
                let base_off = if is_subaxes {
                    0.0
                } else {
                    base_side_offset(base, measured.side)
                };
                offset_anchor_rect(pb, measured.side, base_off + track_off)
            }
            ResolvedTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => {
                let sx = dims.col_x[col_start];
                let sr = dims.col_x[col_end] + dims.col_w[col_end];
                let sy = dims.row_y[row_start];
                let sb = dims.row_y[row_end] + dims.row_h[row_end];
                let amount =
                    dims.scale_side(measured.side, measured.pad_pt + measured.total_extent_pt);
                gridspan_cursors.advance_and_anchor(
                    measured.side,
                    (row_start, row_end, col_start, col_end),
                    [sx, sr, sy, sb],
                    amount,
                )
            }
            ResolvedTarget::Figure => {
                let track_idx = packed.guide_track_indices[mg_idx].unwrap_or(0);
                let track_off = packed
                    .place_fig_packers
                    .for_side(measured.side)
                    .track_offset(track_idx);
                let base_off = base_side_offset(fig_base_cursors, measured.side);
                offset_anchor_rect(grid_rect, measured.side, base_off + track_off)
            }
        }
    };

    let mut cb = if measured.inset.is_none() {
        let side_scale = match measured.side {
            Side::Left | Side::Right => dims.chrome_sx,
            Side::Top | Side::Bottom => dims.chrome_sy,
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
        } else if (dims.chrome_sx < 1.0 || dims.chrome_sy < 1.0)
            && let Some(lbl) = cb.label.as_mut()
        {
            lbl.x = lbl.x.clamp(0.0, figure_width_pt);
            lbl.y = lbl.y.clamp(0.0, figure_height_pt);
        }
    }

    cb
}

fn place_legend_guide(
    ctx: &GuidePlacementContext<'_>,
    mg_idx: usize,
    target: ResolvedTarget,
    target_axes_id: Option<usize>,
    measured: &MeasuredLegend,
    cursors: &mut GuideCursors<'_>,
) -> Option<LegendLayout> {
    let axes_base_cursors = cursors.axes_base;
    let fig_base_cursors = cursors.fig_base;
    let packed = cursors.packed;
    let gridspan_cursors = &mut *cursors.gridspan;
    if measured.box_width <= 0.0 && measured.box_height <= 0.0 {
        return None;
    }

    let dims = ctx.dims;
    let theme = ctx.theme;
    let grid_rect = dims.grid_rect;
    let figure_width_pt = dims.figure_width_pt;
    let figure_height_pt = dims.figure_height_pt;

    let outer_side = if measured.bbox_to_anchor.is_some() {
        None
    } else {
        legend_outer_side(measured.loc)
    };
    let scaled_legend_owned;
    let eff_legend = if let Some(side) = outer_side {
        let side_scale = match side {
            Side::Left | Side::Right => dims.chrome_sx,
            Side::Top | Side::Bottom => dims.chrome_sy,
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

    let mut ll = match (target, outer_side) {
        // Inner legend
        (ResolvedTarget::Axes(idx), None) => {
            let pb = target_axes_id
                .and_then(|id| find_subaxes_plot_box(&ctx.axes_layouts[idx], id))
                .unwrap_or(ctx.axes_layouts[idx].plot_box);
            layout_legend(eff_legend, pb, theme)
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
            let sx = dims.col_x[col_start];
            let sr = dims.col_x[col_end] + dims.col_w[col_end];
            let sy = dims.row_y[row_start];
            let sb = dims.row_y[row_end] + dims.row_h[row_end];
            layout_legend(eff_legend, Rect::new(sx, sy, sr - sx, sb - sy), theme)
        }
        (ResolvedTarget::Figure, None) => layout_legend(eff_legend, grid_rect, theme),

        // Outer legend
        (ResolvedTarget::Axes(idx), Some(side)) => {
            let is_subaxes = target_axes_id.is_some_and(|id| id != ctx.axes_layouts[idx].axes_id);
            let pb = target_axes_id
                .and_then(|id| find_subaxes_plot_box(&ctx.axes_layouts[idx], id))
                .unwrap_or(ctx.axes_layouts[idx].plot_box);
            let base = &axes_base_cursors[idx];
            let track_idx = packed.guide_track_indices[mg_idx].unwrap_or(0);
            let track_off = if let (true, Some(sub_id)) = (is_subaxes, target_axes_id) {
                packed
                    .place_subaxes_packers
                    .get(&sub_id)
                    .map(|p| p.for_side(side).track_offset(track_idx))
                    .unwrap_or(0.0)
            } else {
                packed.place_axes_packers[idx]
                    .for_side(side)
                    .track_offset(track_idx)
            };
            let base_off = if is_subaxes {
                0.0
            } else {
                base_side_offset(base, side)
            };
            let anchor = offset_anchor_rect(pb, side, base_off + track_off);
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
            let sx = dims.col_x[col_start];
            let sr = dims.col_x[col_end] + dims.col_w[col_end];
            let sy = dims.row_y[row_start];
            let sb = dims.row_y[row_end] + dims.row_h[row_end];
            let ext = match side {
                Side::Left | Side::Right => measured.box_width,
                Side::Top | Side::Bottom => measured.box_height,
            };
            let amount = dims.scale_side(side, measured.pad_pt + ext);
            let anchor = gridspan_cursors.advance_and_anchor(
                side,
                (row_start, row_end, col_start, col_end),
                [sx, sr, sy, sb],
                amount,
            );
            layout_legend(eff_legend, anchor, theme)
        }
        (ResolvedTarget::Figure, Some(side)) => {
            let track_idx = packed.guide_track_indices[mg_idx].unwrap_or(0);
            let track_off = packed
                .place_fig_packers
                .for_side(side)
                .track_offset(track_idx);
            let anchor = offset_anchor_rect(
                grid_rect,
                side,
                base_side_offset(fig_base_cursors, side) + track_off,
            );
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

    Some(ll)
}
