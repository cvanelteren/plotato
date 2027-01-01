use super::super::colormaps::{
    analyze_child_cmap_usage, collect_builtin_reserved_keys, rewrite_axes_colormaps_recursive,
    rewrite_colormap_name,
};
use super::super::grid::{normalized_boundaries, resolve_tree};
use super::super::*;
use super::remap::*;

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
            borderpad_pt: None,
            handlelength_pt: None,
            handletextpad_pt: None,
            labelspacing_pt: None,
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
