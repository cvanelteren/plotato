use super::super::*;

pub(super) fn side_to_outer_legend_loc(side: Side) -> LegendLocation {
    match side {
        Side::Top => LegendLocation::OuterTop,
        Side::Bottom => LegendLocation::OuterBottom,
        Side::Left => LegendLocation::OuterLeft,
        Side::Right => LegendLocation::OuterRight,
    }
}

pub(super) fn is_outer_legend_loc(loc: LegendLocation) -> bool {
    matches!(
        loc,
        LegendLocation::OuterTop
            | LegendLocation::OuterBottom
            | LegendLocation::OuterLeft
            | LegendLocation::OuterRight
    )
}

pub(super) fn assign_non_figure_ids_recursive(
    ax: &AxesSpec,
    next_id: &mut usize,
    id_map: &mut HashMap<usize, usize>,
) {
    let new_id = *next_id;
    *next_id += 1;
    id_map.insert(ax.id, new_id);

    if let Some(tx) = &ax.twin_x {
        assign_non_figure_ids_recursive(tx, next_id, id_map);
    }
    if let Some(ty) = &ax.twin_y {
        assign_non_figure_ids_recursive(ty, next_id, id_map);
    }
    for twin in &ax.extra_twins {
        assign_non_figure_ids_recursive(twin, next_id, id_map);
    }
    for panel in &ax.panels {
        assign_non_figure_ids_recursive(&panel.axes, next_id, id_map);
    }
    for inset in &ax.insets {
        if !inset.bounds_in_figure {
            assign_non_figure_ids_recursive(&inset.axes, next_id, id_map);
        }
    }
}

pub(super) fn collect_figure_inset_roots<'a>(
    ax: &'a AxesSpec,
    out: &mut Vec<(usize, &'a AxesSpec)>,
) {
    if let Some(tx) = &ax.twin_x {
        collect_figure_inset_roots(tx, out);
    }
    if let Some(ty) = &ax.twin_y {
        collect_figure_inset_roots(ty, out);
    }
    for twin in &ax.extra_twins {
        collect_figure_inset_roots(twin, out);
    }
    for panel in &ax.panels {
        collect_figure_inset_roots(&panel.axes, out);
    }
    for inset in &ax.insets {
        if inset.bounds_in_figure {
            out.push((inset.axes.id, &inset.axes));
        }
        collect_figure_inset_roots(&inset.axes, out);
    }
}

pub(super) fn build_child_id_map(
    child_axes: &[AxesSpec],
    next_id: &mut usize,
) -> HashMap<usize, usize> {
    let mut id_map = HashMap::new();
    // Pass 1: assign IDs to grid hosts, twins, panels, and host-owned insets in DFS order.
    for ax in child_axes {
        assign_non_figure_ids_recursive(ax, next_id, &mut id_map);
    }
    // Pass 2: assign IDs to all `bounds_in_figure` inset roots in ascending original ID order
    // so relative overlay stacking order is strictly preserved even after `delaxes`/reparenting.
    let mut fig_roots = Vec::new();
    for ax in child_axes {
        collect_figure_inset_roots(ax, &mut fig_roots);
    }
    fig_roots.sort_by_key(|(old_id, _)| *old_id);
    for (_, root_ax) in fig_roots {
        assign_non_figure_ids_recursive(root_ax, next_id, &mut id_map);
    }
    id_map
}

pub(super) fn remap_axes_recursive(
    ax: &mut AxesSpec,
    new_cell: GridCell,
    child_fig_rect: [f64; 4],
    id_map: &HashMap<usize, usize>,
) {
    if let Some(&new_id) = id_map.get(&ax.id) {
        ax.id = new_id;
    }
    ax.cell = new_cell;

    if let Some(tx) = &mut ax.twin_x {
        remap_axes_recursive(tx, new_cell, child_fig_rect, id_map);
    }
    if let Some(ty) = &mut ax.twin_y {
        remap_axes_recursive(ty, new_cell, child_fig_rect, id_map);
    }
    for twin in &mut ax.extra_twins {
        remap_axes_recursive(twin, new_cell, child_fig_rect, id_map);
    }
    for panel in &mut ax.panels {
        remap_axes_recursive(&mut panel.axes, new_cell, child_fig_rect, id_map);
    }
    for inset in &mut ax.insets {
        if inset.bounds_in_figure {
            let [bx, by, bw, bh] = inset.bounds_frac;
            let [cx, cy, cw, ch] = child_fig_rect;
            inset.bounds_frac = [cx + bx * cw, cy + by * ch, bw * cw, bh * ch];
            // A composed child's artist overlay covers only that child's sub-plate, not
            // the full destination figure canvas.
            inset.is_figure_artist_overlay = false;
        }
        remap_axes_recursive(&mut inset.axes, new_cell, child_fig_rect, id_map);
    }
}

/// Preserve per-child visual theme differences while guaranteeing legible text contrast
/// against the composed plate's `base_theme.figure_facecolor`.
pub(super) fn apply_child_theme_diff(ax: &mut AxesSpec, child_theme: &Theme, base_theme: &Theme) {
    if child_theme == base_theme {
        return;
    }
    let same_polarity = is_dark_theme(child_theme) == is_dark_theme(base_theme);

    // Interior plot-box appearance (drawn inside the axes rectangle)
    if child_theme.axes_facecolor != base_theme.axes_facecolor && ax.config.facecolor.is_none() {
        ax.config.facecolor = Some(child_theme.axes_facecolor);
    }
    if child_theme.axes_spines != base_theme.axes_spines && ax.config.spines.is_none() {
        ax.config.spines = Some(child_theme.axes_spines);
    }
    if child_theme.axes_grid != base_theme.axes_grid {
        if ax.config.grid_x.is_none() {
            ax.config.grid_x = Some(child_theme.axes_grid);
        }
        if ax.config.grid_y.is_none() {
            ax.config.grid_y = Some(child_theme.axes_grid);
        }
    }
    if child_theme.grid_color != base_theme.grid_color && ax.config.grid_color.is_none() {
        ax.config.grid_color = Some(child_theme.grid_color);
    }
    if (child_theme.grid_alpha - base_theme.grid_alpha).abs() > 1e-6
        && ax.config.grid_alpha.is_none()
    {
        ax.config.grid_alpha = Some(child_theme.grid_alpha as f64);
    }

    // Outer chrome (title, axis labels, tick labels, spines) sits on top of
    // `base_theme.figure_facecolor`: only carry child outer text/spine colors when
    // the child shares light/dark polarity with the plate canvas, preventing near-white
    // titles on white canvases or near-black text on dark canvases.
    if same_polarity {
        if child_theme.axes_edgecolor != base_theme.axes_edgecolor {
            if ax.config.spine_color_bottom.is_none() {
                ax.config.spine_color_bottom = Some(child_theme.axes_edgecolor);
            }
            if ax.config.spine_color_top.is_none() {
                ax.config.spine_color_top = Some(child_theme.axes_edgecolor);
            }
            if ax.config.spine_color_left.is_none() {
                ax.config.spine_color_left = Some(child_theme.axes_edgecolor);
            }
            if ax.config.spine_color_right.is_none() {
                ax.config.spine_color_right = Some(child_theme.axes_edgecolor);
            }
        }
        if child_theme.title_color != base_theme.title_color && ax.config.title_color.is_none() {
            ax.config.title_color = Some(child_theme.title_color);
        }
        if child_theme.label_color != base_theme.label_color {
            if ax.config.xlabel_color.is_none() {
                ax.config.xlabel_color = Some(child_theme.label_color);
            }
            if ax.config.ylabel_color.is_none() {
                ax.config.ylabel_color = Some(child_theme.label_color);
            }
        }
        if child_theme.tick_color != base_theme.tick_color {
            if ax.config.tick_color_x.is_none() {
                ax.config.tick_color_x = Some(child_theme.tick_color);
            }
            if ax.config.tick_color_y.is_none() {
                ax.config.tick_color_y = Some(child_theme.tick_color);
            }
            if ax.config.tick_label_color_x.is_none() {
                ax.config.tick_label_color_x = Some(child_theme.tick_color);
            }
            if ax.config.tick_label_color_y.is_none() {
                ax.config.tick_label_color_y = Some(child_theme.tick_color);
            }
        }
    }

    if let Some(tx) = &mut ax.twin_x {
        apply_child_theme_diff(tx, child_theme, base_theme);
    }
    if let Some(ty) = &mut ax.twin_y {
        apply_child_theme_diff(ty, child_theme, base_theme);
    }
    for twin in &mut ax.extra_twins {
        apply_child_theme_diff(twin, child_theme, base_theme);
    }
    for panel in &mut ax.panels {
        apply_child_theme_diff(&mut panel.axes, child_theme, base_theme);
    }
    for inset in &mut ax.insets {
        apply_child_theme_diff(&mut inset.axes, child_theme, base_theme);
    }
}

/// Compute unique `share_group_x` / `share_group_y` group IDs for a child figure's axes
/// so the real layout solver (`plotato-layout::bounds`) preserves that child's exact shared
/// axis bounds (including twins, histograms, zero-anchored bars, logit/symlog, explicit
/// limits, and margins) inside an unshared composed plate.
pub(super) fn assign_child_share_groups(
    child: &FigureSpec,
    is_x: bool,
    next_group_id: &mut u32,
) -> Vec<Option<u32>> {
    let n = child.axes.len();
    let mut out = vec![None; n];
    if n <= 1 {
        return out;
    }

    let (raw_mode, raw_level) = if is_x {
        (child.grid.share_x, child.grid.share_x_level)
    } else {
        (child.grid.share_y, child.grid.share_y_level)
    };
    let lvl = raw_level
        .map(|l| l.min(4))
        .unwrap_or(if raw_mode == ShareMode::None { 0 } else { 3 });
    let eff_mode = if lvl < 2 {
        ShareMode::None
    } else if lvl >= 4 {
        ShareMode::All
    } else if raw_mode == ShareMode::None {
        ShareMode::Auto
    } else {
        raw_mode
    };

    if eff_mode == ShareMode::None {
        // Preserve and remap any pre-existing per-axes share groups from an already-composed child.
        let mut remap: HashMap<u32, u32> = HashMap::new();
        for (idx, ax) in child.axes.iter().enumerate() {
            let existing = if is_x {
                ax.share_group_x
            } else {
                ax.share_group_y
            };
            if let Some(old_gid) = existing {
                let new_gid = *remap.entry(old_gid).or_insert_with(|| {
                    let g = *next_group_id;
                    *next_group_id = next_group_id.saturating_add(1);
                    g
                });
                out[idx] = Some(new_gid);
            }
        }
        return out;
    }

    // Mirror `plotato-layout::bounds::build_share_groups` bucketing (bucket + exact ScaleKind).
    let mut groups: Vec<((usize, ScaleKind), Vec<usize>)> = Vec::new();
    for (idx, ax) in child.axes.iter().enumerate() {
        let is_pie_only = !ax.series.is_empty()
            && ax
                .series
                .iter()
                .all(|s| matches!(s, SeriesSpec::Pie { .. }));
        if !matches!(
            ax.projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) || is_pie_only
        {
            continue;
        }
        let bucket = match eff_mode {
            ShareMode::None => continue,
            ShareMode::All => 0,
            ShareMode::Auto => {
                if is_x {
                    ax.cell.col * 100_000 + ax.cell.colspan
                } else {
                    ax.cell.row * 100_000 + ax.cell.rowspan
                }
            }
            ShareMode::Col => ax.cell.col * 100_000 + ax.cell.colspan,
            ShareMode::Row => ax.cell.row * 100_000 + ax.cell.rowspan,
        };
        let scale = if is_x {
            ax.config.xscale.clone()
        } else {
            ax.config.yscale.clone()
        };
        let key = (bucket, scale);
        if let Some((_, members)) = groups.iter_mut().find(|(k, _)| *k == key) {
            members.push(idx);
        } else {
            groups.push((key, vec![idx]));
        }
    }

    for (_, members) in groups {
        if members.len() > 1 {
            let gid = *next_group_id;
            *next_group_id = next_group_id.saturating_add(1);
            for idx in members {
                out[idx] = Some(gid);
            }
        }
    }
    out
}

/// Push `entry` unless an entry with identical appearance is already collected (identity
/// metadata — `entry_id` / `source` — never makes two otherwise equal handles distinct).
pub(super) fn push_unique_legend_entry(out: &mut Vec<LegendEntry>, entry: LegendEntry) {
    let look = |e: &LegendEntry| LegendEntry {
        entry_id: None,
        source: None,
        ..e.clone()
    };
    let probe = look(&entry);
    if !out.iter().any(|e| look(e) == probe) {
        out.push(entry);
    }
}

/// Rewrite a child entry's provenance key (`"s:<axes>:<idx>"` / `"p:<axes>:<idx>"`) to the
/// plate's remapped axes id; keys that cannot be remapped are cleared so two children can
/// never alias on the same key.
pub(super) fn remap_entry_source(entry: &mut LegendEntry, id_map: &HashMap<usize, usize>) {
    let Some(src) = entry.source.as_deref() else {
        return;
    };
    let mut parts = src.splitn(3, ':');
    let remapped = match (parts.next(), parts.next(), parts.next()) {
        (Some(kind @ ("s" | "p")), Some(aid), Some(idx)) => aid
            .parse::<usize>()
            .ok()
            .and_then(|a| id_map.get(&a))
            .map(|new| format!("{kind}:{new}:{idx}")),
        _ => None,
    };
    entry.source = remapped;
}
