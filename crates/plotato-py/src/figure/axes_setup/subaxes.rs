//! Twin axes, panels, insets, secondary axes, clearing, and layout cell assignment.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (axes_id, allow_multiple = None))]
    pub fn create_twin_x(
        &mut self,
        axes_id: usize,
        allow_multiple: Option<bool>,
    ) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        if let Some(existing) = &ax.twin_x {
            if allow_multiple == Some(true) {
                let mut twin = AxesSpec::new(new_id, ax.cell);
                twin.twin_kind = Some(TwinKind::TwinX);
                ax.extra_twins.push(twin);
                return Ok(new_id);
            }
            return Ok(existing.id);
        }
        let mut twin = AxesSpec::new(new_id, ax.cell);
        twin.twin_kind = Some(TwinKind::TwinX);
        ax.twin_x = Some(Box::new(twin));
        Ok(new_id)
    }

    #[pyo3(signature = (axes_id, allow_multiple = None))]
    pub fn create_twin_y(
        &mut self,
        axes_id: usize,
        allow_multiple: Option<bool>,
    ) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        if let Some(existing) = &ax.twin_y {
            if allow_multiple == Some(true) {
                let mut twin = AxesSpec::new(new_id, ax.cell);
                twin.twin_kind = Some(TwinKind::TwinY);
                ax.extra_twins.push(twin);
                return Ok(new_id);
            }
            return Ok(existing.id);
        }
        let mut twin = AxesSpec::new(new_id, ax.cell);
        twin.twin_kind = Some(TwinKind::TwinY);
        ax.twin_y = Some(Box::new(twin));
        Ok(new_id)
    }

    #[pyo3(signature = (axes_id, side, axes_frac = None, outward_pt = None))]
    pub fn set_spine_offset(
        &mut self,
        axes_id: usize,
        side: &str,
        axes_frac: Option<f64>,
        outward_pt: Option<f64>,
    ) -> PyResult<()> {
        let side_val = parse_side(side)?;
        if let Some(f) = axes_frac
            && !f.is_finite()
        {
            return Err(PyValueError::new_err("axes_frac must be finite"));
        }
        if let Some(pt) = outward_pt
            && !pt.is_finite()
        {
            return Err(PyValueError::new_err("outward_pt must be finite"));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.config.spine_offsets.retain(|o| o.side != side_val);
        if axes_frac.is_some() || outward_pt.is_some() {
            ax.config.spine_offsets.push(SpineOffset {
                side: side_val,
                axes_frac,
                outward_pt,
            });
        }
        Ok(())
    }

    #[pyo3(signature = (axes_id, side = "r", width_in = None, pad_pt = None, share = None))]
    pub fn create_panel(
        &mut self,
        axes_id: usize,
        side: &str,
        width_in: Option<f64>,
        pad_pt: Option<f64>,
        share: Option<bool>,
    ) -> PyResult<usize> {
        let side_val = parse_side(side)?;
        let w_in = width_in.unwrap_or(self.spec.theme.panel_width_in);
        if !w_in.is_finite() || w_in <= 0.0 {
            return Err(PyValueError::new_err(
                "panel width_in must be positive and finite",
            ));
        }
        let width_pt = inches_to_pt(w_in);
        let default_pad = self
            .spec
            .grid
            .panel_pad_pt
            .unwrap_or(self.spec.theme.panel_pad_em * self.spec.theme.font_size);
        let pad = match pad_pt {
            Some(p) => p,
            None if matches!(side_val, Side::Left) && self.spec.grid.panel_pad_pt.is_none() => {
                default_pad.max(9.0)
            }
            None => default_pad,
        };
        if !pad.is_finite() || pad < 0.0 {
            return Err(PyValueError::new_err(
                "panel pad_pt must be non-negative and finite",
            ));
        }
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        let panel_ax = AxesSpec::new(new_id, ax.cell);
        ax.panels.push(PanelSpec {
            side: side_val,
            width_pt,
            pad_pt: pad,
            axes: Box::new(panel_ax),
            share: share.unwrap_or(true),
        });
        Ok(new_id)
    }

    #[pyo3(signature = (
        axes_id,
        bounds,
        indicate_zoom = true,
        indicator_color = None,
        indicator_linewidth = None,
        indicator_facecolor = None,
        indicator_dashed = false,
        bounds_in_figure = false,
        is_figure_artist_overlay = false,
        is_positioned_axes = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn create_inset(
        &mut self,
        axes_id: usize,
        bounds: [f64; 4],
        indicate_zoom: bool,
        indicator_color: Option<&str>,
        indicator_linewidth: Option<f64>,
        indicator_facecolor: Option<&str>,
        indicator_dashed: bool,
        bounds_in_figure: bool,
        is_figure_artist_overlay: bool,
        is_positioned_axes: bool,
    ) -> PyResult<usize> {
        if bounds.iter().any(|v| !v.is_finite()) || bounds[2] <= 0.0 || bounds[3] <= 0.0 {
            return Err(PyValueError::new_err(
                "inset bounds [x, y, width, height] must be finite with positive width and height",
            ));
        }
        let new_id = self.next_axes_id();
        let default_ind = self.spec.theme.axes_edgecolor;
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ind_col = match indicator_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => default_ind,
        };
        let ind_fc = match indicator_facecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(active_cycle))?)
            }
            _ => None,
        };
        let inset_ax = AxesSpec::new(new_id, ax.cell);
        ax.insets.push(InsetSpec {
            bounds_frac: bounds,
            bounds_in_figure,
            is_figure_artist_overlay,
            is_positioned_axes,
            indicate_zoom,
            indicator_color: ind_col,
            indicator_linewidth,
            indicator_facecolor: ind_fc,
            indicator_dashed,
            axes: Box::new(inset_ax),
        });
        Ok(new_id)
    }

    pub fn reparent_figure_insets(
        &mut self,
        from_axes_id: usize,
        to_axes_id: usize,
    ) -> PyResult<Vec<usize>> {
        if from_axes_id == to_axes_id {
            return Ok(Vec::new());
        }
        // Validate both source and target exist, and reject cycles (destination inside any
        // moved `bounds_in_figure` inset subtree) atomically BEFORE draining `from_axes_id`.
        fn collect_subtree(ax: &AxesSpec, out: &mut Vec<usize>) {
            out.push(ax.id);
            if let Some(tx) = &ax.twin_x {
                collect_subtree(tx, out);
            }
            if let Some(ty) = &ax.twin_y {
                collect_subtree(ty, out);
            }
            for twin in &ax.extra_twins {
                collect_subtree(twin, out);
            }
            for panel in &ax.panels {
                collect_subtree(&panel.axes, out);
            }
            for inset in &ax.insets {
                collect_subtree(&inset.axes, out);
            }
        }
        let _ = self.axes_ref(to_axes_id)?;
        {
            let src = self.axes_ref(from_axes_id)?;
            let mut forbidden = Vec::new();
            for ins in &src.insets {
                if ins.bounds_in_figure {
                    collect_subtree(&ins.axes, &mut forbidden);
                }
            }
            if forbidden.contains(&to_axes_id) {
                return Err(PyValueError::new_err(format!(
                    "cannot reparent figure insets from axes {from_axes_id} into its own moved inset subtree (target {to_axes_id})"
                )));
            }
        }
        let mut moved = Vec::new();
        let mut moved_ids = Vec::new();
        {
            let src = self.axes_mut(from_axes_id)?;
            let mut keep = Vec::with_capacity(src.insets.len());
            for ins in src.insets.drain(..) {
                if ins.bounds_in_figure {
                    moved_ids.push(ins.axes.id);
                    moved.push(ins);
                } else {
                    keep.push(ins);
                }
            }
            src.insets = keep;
        }
        if !moved.is_empty() {
            let dst = self.axes_mut(to_axes_id)?;
            dst.insets.extend(moved);
        }
        Ok(moved_ids)
    }

    pub fn create_hidden_backing_host(&mut self) -> usize {
        let new_id = self.next_axes_id();
        let mut ax = AxesSpec::new(
            new_id,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax.config.axis_on = false;
        ax.config.frame_on = false;
        ax.config.internal_backing_canvas = true;
        ax.config.spines = Some(plotato_style::SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        ax.config.xticks = Some(Vec::new());
        ax.config.yticks = Some(Vec::new());
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.config.minor_ticks_x = Some(false);
        ax.config.minor_ticks_y = Some(false);
        ax.config.facecolor = Some(Color::rgba(0.0, 0.0, 0.0, 0.0));
        self.spec.axes.push(ax);
        new_id
    }

    #[pyo3(signature = (axes_id, side, tick_values, tick_labels = Vec::new(), label = None))]
    pub fn add_secondary_axis(
        &mut self,
        axes_id: usize,
        side: &str,
        tick_values: Vec<f64>,
        tick_labels: Vec<String>,
        label: Option<String>,
    ) -> PyResult<()> {
        let side_val = parse_side(side)?;
        if tick_values.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "secondary axis tick_values must be finite",
            ));
        }
        if !tick_labels.is_empty() && tick_labels.len() != tick_values.len() {
            return Err(PyValueError::new_err(format!(
                "secondary axis tick_labels length ({}) != tick_values length ({})",
                tick_labels.len(),
                tick_values.len()
            )));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: side_val,
            tick_values,
            tick_labels,
            label,
        });
        Ok(())
    }

    pub fn inset_descendant_ids(&self, axes_id: usize) -> PyResult<Vec<usize>> {
        fn collect_subtree_ids(ax: &AxesSpec, out: &mut Vec<usize>) {
            out.push(ax.id);
            if let Some(tx) = &ax.twin_x {
                collect_subtree_ids(tx, out);
            }
            if let Some(ty) = &ax.twin_y {
                collect_subtree_ids(ty, out);
            }
            for twin in &ax.extra_twins {
                collect_subtree_ids(twin, out);
            }
            for panel in &ax.panels {
                collect_subtree_ids(&panel.axes, out);
            }
            for inset in &ax.insets {
                collect_subtree_ids(&inset.axes, out);
            }
        }
        let ax = self.axes_ref(axes_id)?;
        let mut out = Vec::new();
        for inset in &ax.insets {
            collect_subtree_ids(&inset.axes, &mut out);
        }
        Ok(out)
    }

    pub fn descendant_ids(&self, axes_id: usize) -> PyResult<Vec<usize>> {
        fn collect_descendant_ids(ax: &AxesSpec, out: &mut Vec<usize>) {
            if let Some(tx) = &ax.twin_x {
                out.push(tx.id);
                collect_descendant_ids(tx, out);
            }
            if let Some(ty) = &ax.twin_y {
                out.push(ty.id);
                collect_descendant_ids(ty, out);
            }
            for twin in &ax.extra_twins {
                out.push(twin.id);
                collect_descendant_ids(twin, out);
            }
            for panel in &ax.panels {
                out.push(panel.axes.id);
                collect_descendant_ids(&panel.axes, out);
            }
            for inset in &ax.insets {
                out.push(inset.axes.id);
                collect_descendant_ids(&inset.axes, out);
            }
        }
        let ax = self.axes_ref(axes_id)?;
        let mut out = Vec::new();
        collect_descendant_ids(ax, &mut out);
        Ok(out)
    }

    #[pyo3(signature = (axes_id, keep_colormaps = None, clear_figure_insets = false))]
    pub fn clear_axes(
        &mut self,
        axes_id: usize,
        keep_colormaps: Option<Vec<String>>,
        clear_figure_insets: bool,
    ) -> PyResult<()> {
        let mut preserved_fig_insets: Vec<InsetSpec> = Vec::new();
        let mut preserved_ids: std::collections::HashSet<usize> = std::collections::HashSet::new();
        if !clear_figure_insets {
            let ax = self.axes_mut(axes_id)?;
            let mut rest = Vec::with_capacity(ax.insets.len());
            for ins in ax.insets.drain(..) {
                if ins.bounds_in_figure {
                    fn collect_ids_rec(a: &AxesSpec, out: &mut std::collections::HashSet<usize>) {
                        out.insert(a.id);
                        if let Some(tx) = &a.twin_x {
                            collect_ids_rec(tx, out);
                        }
                        if let Some(ty) = &a.twin_y {
                            collect_ids_rec(ty, out);
                        }
                        for tw in &a.extra_twins {
                            collect_ids_rec(tw, out);
                        }
                        for p in &a.panels {
                            collect_ids_rec(&p.axes, out);
                        }
                        for child in &a.insets {
                            collect_ids_rec(&child.axes, out);
                        }
                    }
                    collect_ids_rec(&ins.axes, &mut preserved_ids);
                    preserved_fig_insets.push(ins);
                } else {
                    rest.push(ins);
                }
            }
            ax.insets = rest;
        }
        let mut cleared_ids = self.descendant_ids(axes_id)?;
        cleared_ids.push(axes_id);
        {
            let ax = self.axes_mut(axes_id)?;
            ax.series.clear();
            ax.annotations.clear();
            ax.patches.clear();
            ax.insets = preserved_fig_insets;
            ax.panels.clear();
            ax.twin_x = None;
            ax.twin_y = None;
            ax.extra_twins.clear();
            ax.external_image = None;
            ax.config = AxesConfig::default();
        }
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Colorbar {
                    target: GuideTarget::Axes(id),
                    ..
                } | GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    ..
                } if cleared_ids.contains(id) && !preserved_ids.contains(id)
            )
        });
        prune_unused_datashade_colormaps_with_protected(
            &mut self.spec,
            keep_colormaps.as_deref().unwrap_or(&[]),
        );
        Ok(())
    }

    pub fn set_inset_bounds(
        &mut self,
        host_axes_id: usize,
        inset_axes_id: usize,
        bounds: [f64; 4],
    ) -> PyResult<bool> {
        if bounds.iter().any(|v| !v.is_finite()) || bounds[2] <= 0.0 || bounds[3] <= 0.0 {
            return Err(PyValueError::new_err(
                "inset bounds [x, y, width, height] must be finite with positive width and height",
            ));
        }
        let host = self.axes_mut(host_axes_id)?;
        for inset in &mut host.insets {
            if inset.axes.id == inset_axes_id {
                inset.bounds_frac = bounds;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn inherit_geo_projection(
        &mut self,
        host_axes_id: usize,
        target_axes_id: usize,
    ) -> PyResult<bool> {
        let host_proj = self.axes_ref(host_axes_id)?.projection.clone();
        let mut cloned_geo = match host_proj {
            AxesProjection::Geo { .. } => host_proj,
            _ => return Ok(false),
        };
        if let AxesProjection::Geo {
            show_labels,
            show_lon_labels,
            show_lat_labels,
            show_minor_graticules,
            ..
        } = &mut cloned_geo
        {
            *show_labels = false;
            *show_lon_labels = Some(false);
            *show_lat_labels = Some(false);
            *show_minor_graticules = Some(false);
        }
        let target = self.axes_mut(target_axes_id)?;
        target.projection = cloned_geo;
        Ok(true)
    }

    pub fn remove_axes(&mut self, axes_id: usize) -> bool {
        fn collect_subtree_ids(ax: &AxesSpec, out: &mut std::collections::HashSet<usize>) {
            out.insert(ax.id);
            if let Some(tw) = &ax.twin_x {
                collect_subtree_ids(tw, out);
            }
            if let Some(tw) = &ax.twin_y {
                collect_subtree_ids(tw, out);
            }
            for tw in &ax.extra_twins {
                collect_subtree_ids(tw, out);
            }
            for p in &ax.panels {
                collect_subtree_ids(&p.axes, out);
            }
            for ins in &ax.insets {
                collect_subtree_ids(&ins.axes, out);
            }
        }
        let mut removed_ids = std::collections::HashSet::new();
        if let Ok(target_ax) = self.axes_ref(axes_id) {
            collect_subtree_ids(target_ax, &mut removed_ids);
        } else {
            removed_ids.insert(axes_id);
        }
        let mut removed = false;
        let prev_len = self.spec.axes.len();
        self.spec.axes.retain(|ax| ax.id != axes_id);
        if self.spec.axes.len() != prev_len {
            removed = true;
        }
        for ax in &mut self.spec.axes {
            if Self::remove_axes_recursive(ax, axes_id) {
                removed = true;
            }
        }
        self.spec.guides.retain(|g| {
            let target = match g {
                GuideSpec::Colorbar { target, .. } | GuideSpec::Legend { target, .. } => target,
            };
            !matches!(target, GuideTarget::Axes(id) if removed_ids.contains(id))
        });
        removed
    }

    pub fn set_axes_cell(
        &mut self,
        axes_id: usize,
        row: usize,
        col: usize,
        rowspan: usize,
        colspan: usize,
    ) -> PyResult<bool> {
        if rowspan == 0 || colspan == 0 {
            return Err(PyValueError::new_err("rowspan and colspan must be >= 1"));
        }
        if row + rowspan > self.spec.grid.nrows || col + colspan > self.spec.grid.ncols {
            return Err(PyValueError::new_err(format!(
                "cell ({row}, {col}, {rowspan}, {colspan}) exceeds {}x{} grid",
                self.spec.grid.nrows, self.spec.grid.ncols
            )));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.cell = GridCell {
            row,
            col,
            rowspan,
            colspan,
        };
        Ok(true)
    }
}
