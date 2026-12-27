use super::colormaps::{
    analyze_child_cmap_usage, collect_builtin_reserved_keys, rewrite_axes_colormaps_recursive,
    rewrite_colormap_name,
};
use super::grid::{normalized_boundaries, resolve_tree};
use super::*;

fn side_to_outer_legend_loc(side: Side) -> LegendLocation {
    match side {
        Side::Top => LegendLocation::OuterTop,
        Side::Bottom => LegendLocation::OuterBottom,
        Side::Left => LegendLocation::OuterLeft,
        Side::Right => LegendLocation::OuterRight,
    }
}

fn is_outer_legend_loc(loc: LegendLocation) -> bool {
    matches!(
        loc,
        LegendLocation::OuterTop
            | LegendLocation::OuterBottom
            | LegendLocation::OuterLeft
            | LegendLocation::OuterRight
    )
}

fn assign_non_figure_ids_recursive(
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

fn collect_figure_inset_roots<'a>(ax: &'a AxesSpec, out: &mut Vec<(usize, &'a AxesSpec)>) {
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

fn build_child_id_map(child_axes: &[AxesSpec], next_id: &mut usize) -> HashMap<usize, usize> {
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

fn remap_axes_recursive(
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
fn apply_child_theme_diff(ax: &mut AxesSpec, child_theme: &Theme, base_theme: &Theme) {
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
fn assign_child_share_groups(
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
fn push_unique_legend_entry(out: &mut Vec<LegendEntry>, entry: LegendEntry) {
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
fn remap_entry_source(entry: &mut LegendEntry, id_map: &HashMap<usize, usize>) {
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

impl ComposeState {
    fn place_node(
        &mut self,
        node: &ResolvedNode<'_>,
        row_map: &[(usize, usize)],
        col_map: &[(usize, usize)],
    ) -> Result<(), CoreError> {
        match &node.kind {
            ResolvedKind::Empty => Ok(()),
            ResolvedKind::Figure(child) => {
                let child_r0 = row_map
                    .first()
                    .ok_or_else(|| CoreError::InvalidSpec("empty row map".to_string()))?
                    .0;
                let child_r1 = row_map
                    .get(child.grid.nrows.saturating_sub(1))
                    .ok_or_else(|| CoreError::InvalidSpec("row map out of bounds".to_string()))?
                    .1;
                let child_c0 = col_map
                    .first()
                    .ok_or_else(|| CoreError::InvalidSpec("empty col map".to_string()))?
                    .0;
                let child_c1 = col_map
                    .get(child.grid.ncols.saturating_sub(1))
                    .ok_or_else(|| CoreError::InvalidSpec("col map out of bounds".to_string()))?
                    .1;

                let (cmap_usage, _) = analyze_child_cmap_usage(child);
                let cmap_renames = self.merge_child_colormaps(child, &cmap_usage);
                let child_theme = child.effective_theme();

                // Assign per-axes share group IDs so `plotato-layout` preserves this child's
                // exact shared axis bounds inside an unshared plate without clipping or drift.
                let share_groups_x = if self.plate_share_x == ShareMode::None {
                    assign_child_share_groups(child, true, &mut self.next_share_group_x)
                } else {
                    vec![None; child.axes.len()]
                };
                let share_groups_y = if self.plate_share_y == ShareMode::None {
                    assign_child_share_groups(child, false, &mut self.next_share_group_y)
                } else {
                    vec![None; child.axes.len()]
                };

                if let Some(pre) = &child.typst_preamble {
                    let trimmed = pre.trim();
                    if !trimmed.is_empty()
                        && !self.typst_preambles.iter().any(|p| p.trim() == trimmed)
                    {
                        self.typst_preambles.push(pre.clone());
                    }
                }

                let id_map = build_child_id_map(&child.axes, &mut self.next_axes_id);
                let fx0 = self.col_cum[child_c0];
                let fx1 = self.col_cum[child_c1];
                let top0 = self.row_cum[child_r0];
                let top1 = self.row_cum[child_r1];
                let fy_bot = 1.0 - top1;
                let fy_top = 1.0 - top0;
                let child_fig_rect = [fx0, fy_bot, fx1 - fx0, fy_top - fy_bot];
                for (ax_idx, orig_ax) in child.axes.iter().enumerate() {
                    let r0 = row_map
                        .get(orig_ax.cell.row)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes row out of bounds".to_string())
                        })?
                        .0;
                    let r1 = row_map
                        .get(orig_ax.cell.row + orig_ax.cell.rowspan - 1)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes rowspan out of bounds".to_string())
                        })?
                        .1;
                    let c0 = col_map
                        .get(orig_ax.cell.col)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes col out of bounds".to_string())
                        })?
                        .0;
                    let c1 = col_map
                        .get(orig_ax.cell.col + orig_ax.cell.colspan - 1)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes colspan out of bounds".to_string())
                        })?
                        .1;
                    let new_cell = GridCell {
                        row: r0,
                        col: c0,
                        rowspan: r1 - r0,
                        colspan: c1 - c0,
                    };
                    let mut ax = orig_ax.clone();
                    ax.share_group_x = share_groups_x[ax_idx];
                    ax.share_group_y = share_groups_y[ax_idx];
                    remap_axes_recursive(&mut ax, new_cell, child_fig_rect, &id_map);
                    rewrite_axes_colormaps_recursive(
                        &mut ax,
                        &child.custom_colormaps,
                        &cmap_renames,
                    );
                    apply_child_theme_diff(&mut ax, &child_theme, &self.base_theme);
                    self.axes.push(ax);
                }

                // Remap child guides (and collect legends consistently when requested).
                let mut child_has_figure_legend = false;
                let mut child_legend_covered_ids: HashSet<usize> = HashSet::new();

                for orig_guide in &child.guides {
                    if self.collect_legends
                        && let GuideSpec::Legend {
                            target,
                            entries,
                            label_color,
                            ..
                        } = orig_guide
                    {
                        match target {
                            GuideTarget::Axes(old_id) => {
                                child_legend_covered_ids.insert(*old_id);
                            }
                            GuideTarget::Figure => {
                                child_has_figure_legend = true;
                            }
                            GuideTarget::GridSpan {
                                row_start,
                                row_end,
                                col_start,
                                col_end,
                            } => {
                                for ax in &child.axes {
                                    if ax.cell.row >= *row_start
                                        && ax.cell.row <= *row_end
                                        && ax.cell.col >= *col_start
                                        && ax.cell.col <= *col_end
                                    {
                                        child_legend_covered_ids.insert(ax.id);
                                    }
                                }
                            }
                        }
                        let source_entries = if entries.is_empty() {
                            child.auto_legend_entries(target)
                        } else {
                            entries.clone()
                        };
                        for mut entry in source_entries {
                            // Preserve an explicit child legend-wide label color on the
                            // collected entries (the unified legend has no single owner).
                            if entry.text_color.is_none() {
                                entry.text_color = *label_color;
                            }
                            remap_entry_source(&mut entry, &id_map);
                            push_unique_legend_entry(&mut self.collected_legend_entries, entry);
                        }
                        continue;
                    }

                    let mut guide = orig_guide.clone();
                    let target_mut = match &mut guide {
                        GuideSpec::Colorbar {
                            target,
                            colormap,
                            id,
                            ..
                        } => {
                            rewrite_colormap_name(colormap, &child.custom_colormaps, &cmap_renames);
                            if id.is_some() {
                                *id = Some(self.next_colorbar_id);
                                self.next_colorbar_id = self.next_colorbar_id.saturating_add(1);
                            }
                            target
                        }
                        GuideSpec::Legend {
                            target,
                            loc,
                            facecolor,
                            edgecolor,
                            id,
                            entries,
                            ..
                        } => {
                            for e in entries.iter_mut() {
                                remap_entry_source(e, &id_map);
                                // Child entry ids are per-figure too: renumber them uniquely
                                // across the whole plate (ids from a single counter, so no
                                // two legends of the plate ever share an entry id).
                                if e.entry_id.is_some() {
                                    e.entry_id = Some(self.next_entry_id);
                                    self.next_entry_id = self.next_entry_id.saturating_add(1);
                                }
                            }
                            // Child legend ids are per-figure: reassign uniquely in the plate.
                            *id = Some(self.next_legend_id);
                            self.next_legend_id = self.next_legend_id.saturating_add(1);
                            // Legend labels render using `base_theme.label_color`, so only carry
                            // child legend box colors when child & plate share light/dark polarity.
                            let same_polarity =
                                is_dark_theme(&child_theme) == is_dark_theme(&self.base_theme);
                            if !is_outer_legend_loc(*loc)
                                && same_polarity
                                && child_theme != self.base_theme
                            {
                                if facecolor.is_none()
                                    && child_theme.legend_facecolor
                                        != self.base_theme.legend_facecolor
                                {
                                    *facecolor = Some(child_theme.legend_facecolor);
                                }
                                if edgecolor.is_none()
                                    && child_theme.legend_edgecolor
                                        != self.base_theme.legend_edgecolor
                                {
                                    *edgecolor = Some(child_theme.legend_edgecolor);
                                }
                            }
                            target
                        }
                    };

                    *target_mut = match target_mut {
                        GuideTarget::Axes(old_id) => {
                            let new_id = *id_map.get(old_id).ok_or_else(|| {
                                CoreError::InvalidSpec(format!(
                                    "guide references unknown axes id {old_id} in composed child {}",
                                    self.child_idx
                                ))
                            })?;
                            GuideTarget::Axes(new_id)
                        }
                        GuideTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => GuideTarget::GridSpan {
                            row_start: row_map[*row_start].0,
                            row_end: row_map[*row_end].1 - 1,
                            col_start: col_map[*col_start].0,
                            col_end: col_map[*col_end].1 - 1,
                        },
                        GuideTarget::Figure => GuideTarget::GridSpan {
                            row_start: child_r0,
                            row_end: child_r1 - 1,
                            col_start: child_c0,
                            col_end: child_c1 - 1,
                        },
                    };

                    self.guides.push(guide);
                }

                // When collecting legends, also include labeled series from any child axes
                // that did not have an explicit legend targeting it.
                if self.collect_legends && !child_has_figure_legend {
                    for orig_ax in &child.axes {
                        if !child_legend_covered_ids.contains(&orig_ax.id) {
                            for mut entry in orig_ax.auto_legend_entries() {
                                remap_entry_source(&mut entry, &id_map);
                                push_unique_legend_entry(&mut self.collected_legend_entries, entry);
                            }
                        }
                    }
                }

                // Remap figure-level annotations from child [0,1]^2 (bottom-left origin)
                // into the child's fractional sub-rect inside the composed plate.
                if !child.annotations.is_empty() {
                    let fx0 = self.col_cum[child_c0];
                    let fx1 = self.col_cum[child_c1];
                    let top0 = self.row_cum[child_r0];
                    let top1 = self.row_cum[child_r1];
                    let fy_bot = 1.0 - top1;
                    let fy_top = 1.0 - top0;
                    for orig_ann in &child.annotations {
                        let mut ann = orig_ann.clone();
                        ann.x = fx0 + ann.x * (fx1 - fx0);
                        ann.y = fy_bot + ann.y * (fy_top - fy_bot);
                        self.annotations.push(ann);
                    }
                }

                self.child_idx += 1;
                Ok(())
            }
            ResolvedKind::HStack {
                children,
                child_row_maps,
                child_col_offsets,
            } => {
                for (i, child) in children.iter().enumerate() {
                    let mut c_row_map = Vec::with_capacity(child_row_maps[i].len());
                    for &(r0, r1) in &child_row_maps[i] {
                        let lo = row_map
                            .get(r0)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "HStack row mapping out of bounds".to_string(),
                                )
                            })?
                            .0;
                        let hi = row_map
                            .get(r1.checked_sub(1).ok_or_else(|| {
                                CoreError::InvalidSpec("HStack empty row span".to_string())
                            })?)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "HStack row span mapping out of bounds".to_string(),
                                )
                            })?
                            .1;
                        c_row_map.push((lo, hi));
                    }
                    let col_off = child_col_offsets[i];
                    let c_col_map =
                        col_map.get(col_off..col_off + child.ncols).ok_or_else(|| {
                            CoreError::InvalidSpec("HStack col slice out of bounds".to_string())
                        })?;
                    self.place_node(child, &c_row_map, c_col_map)?;
                }
                Ok(())
            }
            ResolvedKind::VStack {
                children,
                child_row_offsets,
                child_col_maps,
            } => {
                for (i, child) in children.iter().enumerate() {
                    let row_off = child_row_offsets[i];
                    let c_row_map =
                        row_map.get(row_off..row_off + child.nrows).ok_or_else(|| {
                            CoreError::InvalidSpec("VStack row slice out of bounds".to_string())
                        })?;
                    let mut c_col_map = Vec::with_capacity(child_col_maps[i].len());
                    for &(c0, c1) in &child_col_maps[i] {
                        let lo = col_map
                            .get(c0)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "VStack col mapping out of bounds".to_string(),
                                )
                            })?
                            .0;
                        let hi = col_map
                            .get(c1.checked_sub(1).ok_or_else(|| {
                                CoreError::InvalidSpec("VStack empty col span".to_string())
                            })?)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "VStack col span mapping out of bounds".to_string(),
                                )
                            })?
                            .1;
                        c_col_map.push((lo, hi));
                    }
                    self.place_node(child, c_row_map, &c_col_map)?;
                }
                Ok(())
            }
        }
    }
}

/// Compose a [`ComposeNode`] tree into a single unified, validated [`FigureSpec`].
///
/// This operation is strictly non-destructive: all leaf [`FigureSpec`] values are cloned
/// and never mutated.
pub fn compose_specs(root: &ComposeNode, opts: &ComposeOptions) -> Result<FigureSpec, CoreError> {
    if let Some((w, h)) = opts.size_in
        && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "invalid ComposeOptions.size_in: ({w}, {h})"
        )));
    }
    if let Some(ws) = opts.wspace_pt
        && (!ws.is_finite() || ws < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "invalid ComposeOptions.wspace_pt: {ws}"
        )));
    }
    if let Some(hs) = opts.hspace_pt
        && (!hs.is_finite() || hs < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "invalid ComposeOptions.hspace_pt: {hs}"
        )));
    }

    let mut leaf_specs: Vec<&FigureSpec> = Vec::new();
    let resolved = resolve_tree(root, &mut leaf_specs)?;

    if leaf_specs.is_empty() {
        return Err(CoreError::InvalidSpec(
            "cannot compose layout containing no figures".to_string(),
        ));
    }

    let text_mode: TextMode = leaf_specs[0].text_mode;
    for (idx, leaf) in leaf_specs.iter().enumerate().skip(1) {
        if leaf.text_mode != text_mode {
            return Err(CoreError::InvalidSpec(format!(
                "cannot compose figures with incompatible text_mode: leaf 0 uses '{}' while leaf {idx} uses '{}'",
                text_mode.as_str(),
                leaf.text_mode.as_str()
            )));
        }
    }

    let first = leaf_specs[0];
    let base_theme = opts
        .theme
        .clone()
        .unwrap_or_else(|| first.effective_theme());
    let share_x = opts.share_x.unwrap_or(ShareMode::None);
    let share_y = opts.share_y.unwrap_or(ShareMode::None);

    let forbid_literal_keys_lower = collect_builtin_reserved_keys(&leaf_specs);
    let col_cum = normalized_boundaries(&resolved.col_weights)?;
    let row_cum = normalized_boundaries(&resolved.row_weights)?;

    let mut state = ComposeState {
        base_theme: base_theme.clone(),
        plate_share_x: share_x,
        plate_share_y: share_y,
        forbid_literal_keys_lower,
        col_cum,
        row_cum,
        next_axes_id: 0,
        next_colorbar_id: 1,
        next_legend_id: 1,
        next_entry_id: 1,
        next_share_group_x: 1,
        next_share_group_y: 1,
        child_idx: 0,
        axes: Vec::new(),
        guides: Vec::new(),
        annotations: Vec::new(),
        custom_colormaps: HashMap::new(),
        typst_preambles: Vec::new(),
        collect_legends: opts.collect_legends.is_some(),
        collected_legend_entries: Vec::new(),
    };

    let root_row_map: Vec<(usize, usize)> = (0..resolved.nrows).map(|r| (r, r + 1)).collect();
    let root_col_map: Vec<(usize, usize)> = (0..resolved.ncols).map(|c| (c, c + 1)).collect();
    state.place_node(&resolved, &root_row_map, &root_col_map)?;

    // Emit unified collected figure-level legend when requested.
    if let Some(side) = opts.collect_legends
        && !state.collected_legend_entries.is_empty()
    {
        // Entries gathered from several children may share child-local entry ids: give the
        // unified legend fresh ids (from the plate-wide entry counter) so every collected entry
        // stays individually addressable and distinct from any child legend's entries.
        for e in state.collected_legend_entries.iter_mut() {
            e.entry_id = Some(state.next_entry_id);
            state.next_entry_id = state.next_entry_id.saturating_add(1);
        }
        state.guides.push(GuideSpec::Legend {
            target: GuideTarget::Figure,
            loc: side_to_outer_legend_loc(side),
            entries: state.collected_legend_entries,
            title: None,
            ncols: None,
            frameon: None,
            fontsize: None,
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: None,
            edgecolor: None,
            frame_alpha: None,
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
            label_color: None,
            title_color: None,
            id: Some(state.next_legend_id),
        });
    }

    let mut grid = GridSpec::new(resolved.nrows, resolved.ncols, &base_theme);
    grid.width_ratios = resolved.col_weights;
    grid.height_ratios = resolved.row_weights;
    grid.ref_width_in = first.grid.ref_width_in;
    grid.ref_aspect = 1.0;
    grid.share_x = share_x;
    grid.share_y = share_y;
    grid.span_x = share_x != ShareMode::None;
    grid.span_y = share_y != ShareMode::None;
    grid.wspace_pt = opts.wspace_pt;
    grid.hspace_pt = opts.hspace_pt;
    grid.align_labels = opts.align_labels.unwrap_or(false);
    grid.align_row_titles = opts.align_row_titles.unwrap_or(false);

    let typst_preamble = if state.typst_preambles.is_empty() {
        None
    } else {
        Some(state.typst_preambles.join("\n"))
    };

    let spec = FigureSpec {
        spec_version: crate::FIGURE_SPEC_VERSION.to_string(),
        schema_version: FIGURE_SPEC_SCHEMA_VERSION,
        theme: base_theme,
        size_in: opts.size_in,
        dpi: first.dpi,
        grid,
        axes: state.axes,
        guides: state.guides,
        suptitle: opts.suptitle.clone(),
        suptitle_color: None,
        suptitle_x: None,
        suptitle_y: None,
        suptitle_ha: None,
        suptitle_va: None,
        abc: opts.abc.clone(),
        annotations: state.annotations,
        custom_colormaps: state.custom_colormaps,
        // The first figure owns the shared canvas: keep its *explicit* figure facecolor
        // (e.g. `facecolor="white"`) marked explicit so adaptive embeds respect it. An
        // explicit composition theme (`opts.theme`) takes precedence.
        theme_override: if opts.theme.is_none() {
            first
                .theme_override
                .as_ref()
                .and_then(|ov| ov.figure_facecolor)
                .map(|fc| crate::spec::ThemeOverride {
                    figure_facecolor: Some(fc),
                    ..crate::spec::ThemeOverride::default()
                })
        } else {
            None
        },
        text_mode,
        typst_preamble,
        interactive: None,
    };

    spec.validate()?;
    Ok(spec)
}
