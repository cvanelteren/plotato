//! Internal `FigureHandle` helpers, standalone PyO3 math/layout helpers, and compose extractors.

use super::FigureHandle;
pub(super) mod prelude {
    pub(crate) use crate::numpy_extract::{
        borrow_1d_f64, borrow_1d_u32, extract_1d_f64, extract_1d_or_2d_flat_f64, extract_2d_f64,
        extract_mesh_indices, extract_mesh_vertices, extract_points_2d, extract_scalar_or_1d_f64,
    };
    pub(crate) use crate::parse::{
        GeoProjectionExtra, parse_abc_location, parse_aspect, parse_backend_kind, parse_color_norm,
        parse_color_spec, parse_cycle, parse_font_weight, parse_formatter_spec,
        parse_geo_projection_with_extra, parse_guide_target, parse_hatch, parse_interpolation,
        parse_legend_entries, parse_legend_location, parse_line_cap, parse_linestyle,
        parse_locator_spec, parse_marker, parse_scale_kind, parse_share_mode, parse_side,
        parse_spines, parse_step_mode, parse_text_align, parse_text_valign, parse_theme_override,
        parse_tick_direction,
    };
    pub(crate) use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1};
    pub(crate) use plotato_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesConfig, AxesProjection, AxesSpec, BackendKind,
        BasemapPreset, BeeswarmConfig, BifurcationConfig, BivariateBinning,
        BivariateChoroplethConfig, BivariateLegendShape, BivariatePalette, BlandAltmanConfig,
        BlendMode, BoxGroupData, Camera3D, CardSpec, CartogramConfig, CartogramKind,
        CelestialFrame, ChordConfig, ChoroplethConfig, ColorNorm, ColorbarExtend, ColorbarInset,
        ColorbarInsetLoc, ComposeNode, ComposeOptions, CurvedQuiverConfig, DatashadeAgg,
        DatashadeConfig, DatashadeHow, DirectionalLight, DrapeTerrainConfig, FigureSpec,
        FixedPoint, FixedPointsConfig, ForestConfig, ForestEntry, FormatterSpec,
        GeoInsetZoomConfig, GeoProjection, GeoRasterConfig, GeoRasterExtent, GeoScalebarConfig,
        GreatCircleConfig, GridCell, GridSpec, GroupedBoxConfig, GroupedViolinConfig, GuideAlign,
        GuideSpec, GuideTarget, HillshadeConfig, InputCrs, InsetSpec, IntegratorKind, LightSource,
        NaturalEarthResolution, NorthArrowConfig, PanelSpec, ParallelCoordsConfig, PatchSpec,
        QqPlotConfig, RadarConfig, RaincloudConfig, RasterInterp, RidgelineConfig, SankeyAlign,
        SankeyConfig, SankeyFlow, ScalebarUnit, SecondaryAxisSpec, SeriesSpec, ShareMode, Side,
        SpineOffset, StabilityKind, StepMode, TernaryConfig, TickLoc, TissotConfig,
        TrajectoryConfig, TreemapConfig, TwinKind, ViolinGroupData, VolcanoConfig, WcsBeamSpec,
        WcsOverlaySpec, WcsScalebarSpec, WcsSip, WcsSpec, WcsTickFormat, add_curved_arrow,
        add_rounded_rect, apply_beeswarm_with_theme, apply_bifurcation, apply_bivariate_choropleth,
        apply_bland_altman, apply_card, apply_cartogram, apply_chord,
        apply_country_bivariate_choropleth, apply_country_cartogram, apply_country_choropleth,
        apply_curved_quiver, apply_datashade_categorical_at_protected,
        apply_datashade_lines_at_protected, apply_datashade_points_at_protected,
        apply_drape_terrain, apply_fixed_points, apply_forest, apply_geo_inset_zoom,
        apply_geo_raster, apply_geo_rgba_raster, apply_geo_scalebar,
        apply_geojson_bivariate_choropleth, apply_geojson_cartogram, apply_geojson_choropleth,
        apply_great_circle, apply_grouped_boxplot, apply_grouped_violin, apply_hillshade,
        apply_north_arrow, apply_parallel_coords, apply_qqplot, apply_radar, apply_raincloud,
        apply_ridgeline, apply_sankey, apply_ternary_frame, apply_tissot, apply_trajectory,
        apply_treemap, apply_volcano, barycentric_to_cartesian as core_barycentric_to_cartesian,
        barycentric_to_cartesian_slice, cartesian_to_barycentric as core_cartesian_to_barycentric,
        cartesian_to_barycentric_slice, compose_grid as core_compose_grid,
        compose_specs as core_compose_specs,
        compute_beeswarm_offsets as core_compute_beeswarm_offsets,
        compute_beeswarm_offsets_elliptical as core_compute_beeswarm_offsets_elliptical,
        compute_curved_quiver as core_compute_curved_quiver,
        compute_dodged_offsets as core_compute_dodged_offsets,
        compute_dodged_positions as core_compute_dodged_positions, compute_hexbin,
        compute_sankey_layout as core_compute_sankey_layout, is_dark_theme,
        prune_unused_datashade_colormaps_with_protected, squarify_treemap as core_squarify_treemap,
    };
    pub(crate) use plotato_style::{
        Color, ColorCycle, HatchPattern, LineStyle, MarkerShape, Theme, inches_to_pt,
    };
    pub(crate) use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
    pub(crate) use pyo3::prelude::*;
    pub(crate) use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PySequence};
    pub(crate) use std::collections::HashMap;
}

use prelude::*;

impl FigureHandle {
    pub fn from_spec(spec: FigureSpec) -> Self {
        let max_id = spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Colorbar { id, .. } => *id,
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let next_axes = spec
            .axes
            .iter()
            .map(Self::max_axes_id_in_ax)
            .max()
            .map_or(0, |m| m + 1);
        let mut handle = Self {
            spec,
            next_colorbar_id: max_id.saturating_add(1).max(1),
            next_axes_id_counter: next_axes,
            next_legend_id: Some(1),
            seen_legend_ids: std::collections::BTreeSet::new(),
            next_legend_entry_id: Some(1),
            seen_entry_ids_by_legend: std::collections::BTreeMap::new(),
            streams: plotato_core::StreamRegistry::new(),
            cached_stream_layout: None,
            stream_layout_solves: 0,
        };
        handle.sync_next_legend_id();
        handle
    }

    /// Legend ids present in `spec`, in guide order.
    fn legend_ids_of(spec: &FigureSpec) -> impl Iterator<Item = Option<u64>> + '_ {
        spec.guides.iter().filter_map(|g| match g {
            GuideSpec::Legend { id, .. } => Some(*id),
            _ => None,
        })
    }

    /// Ensure every id-less legend in `spec` can receive a fresh id above both the ids in
    /// `spec` and the handle counter `next` (`None` = fresh handle), without overflowing.
    pub(super) fn check_legend_id_capacity(
        spec: &FigureSpec,
        next: Option<Option<u64>>,
    ) -> Result<(), String> {
        let legacy = Self::legend_ids_of(spec).filter(|i| i.is_none()).count() as u64;
        if legacy == 0 {
            return Ok(());
        }
        let has_any = Self::legend_ids_of(spec).any(|i| i.is_some());
        let above_spec = if has_any {
            plotato_core::max_legend_id(&spec.guides).checked_add(1)
        } else {
            Some(1)
        };
        let base = match next {
            Some(None) => None,
            Some(Some(n)) => above_spec.map(|m| m.max(n)),
            None => above_spec,
        };
        match base.and_then(|b| b.checked_add(legacy - 1)) {
            Some(_) => Ok(()),
            None => Err("legend id space exhausted: cannot assign ids to id-less legends".into()),
        }
    }

    /// Every legend entry id present in `spec` (across all legends).
    fn entry_ids_of(spec: &FigureSpec) -> impl Iterator<Item = u64> + '_ {
        spec.guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend { entries, .. } => {
                    Some(entries.iter().filter_map(|e| e.entry_id))
                }
                _ => None,
            })
            .flatten()
    }

    /// Reject a replacement spec whose legend or entry ids collide or reuse a retired id.
    ///
    /// Duplicate legend ids (and duplicate entry ids within one legend) are refused, as is any
    /// legend or entry id this handle held before that is no longer present (a removed
    /// legend's or entry's id is never handed to a different one), and id-less legends that
    /// can no longer be numbered.
    pub(super) fn check_legend_ids(&self, candidate: &FigureSpec) -> Result<(), String> {
        let mut seen_now = std::collections::HashSet::new();
        let live: std::collections::HashSet<u64> =
            Self::legend_ids_of(&self.spec).flatten().collect();
        for id in Self::legend_ids_of(candidate).flatten() {
            if !seen_now.insert(id) {
                return Err(format!(
                    "duplicate legend id {id}: legend ids must be unique"
                ));
            }
            if !live.contains(&id) && self.seen_legend_ids.contains(&id) {
                return Err(format!(
                    "legend id {id} belonged to a removed legend and cannot be reused"
                ));
            }
        }
        for g in &candidate.guides {
            if let GuideSpec::Legend { id, entries, .. } = g {
                // Retirement is tracked per legend: an id retired from legend L may not come
                // back in L (it may still be live in, or move from, another legend).
                let live_entries = id
                    .map(|l| self.live_entry_ids_of_legend(l))
                    .unwrap_or_default();
                let retired = id.and_then(|l| self.seen_entry_ids_by_legend.get(&l));
                let mut in_legend = std::collections::HashSet::new();
                for eid in entries.iter().filter_map(|e| e.entry_id) {
                    if !in_legend.insert(eid) {
                        return Err(format!(
                            "duplicate legend entry id {eid}: entry ids must be unique per legend"
                        ));
                    }
                    if !live_entries.contains(&eid) && retired.is_some_and(|s| s.contains(&eid)) {
                        return Err(format!(
                            "legend entry id {eid} belonged to a removed entry and cannot be reused"
                        ));
                    }
                }
            }
        }
        Self::check_legend_id_capacity(candidate, Some(self.next_legend_id))
    }

    /// Entry ids currently live in the legend with id `legend_id` of this handle's spec.
    fn live_entry_ids_of_legend(&self, legend_id: u64) -> std::collections::HashSet<u64> {
        self.spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend {
                    id: Some(l),
                    entries,
                    ..
                } if *l == legend_id => Some(entries.iter().filter_map(|e| e.entry_id)),
                _ => None,
            })
            .flatten()
            .collect()
    }

    /// Keep the legend / entry id counters above every id ever seen, record live ids as seen,
    /// and give id-less (legacy) legends a fresh stable id.
    pub(super) fn sync_next_legend_id(&mut self) {
        if Self::legend_ids_of(&self.spec).any(|i| i.is_some()) {
            let max_id = plotato_core::max_legend_id(&self.spec.guides);
            self.next_legend_id = match (self.next_legend_id, max_id.checked_add(1)) {
                (Some(n), Some(m)) => Some(n.max(m)),
                _ => None,
            };
        }
        if let Some(max_entry) = Self::entry_ids_of(&self.spec).max() {
            self.next_legend_entry_id = match (self.next_legend_entry_id, max_entry.checked_add(1))
            {
                (Some(n), Some(m)) => Some(n.max(m)),
                _ => None,
            };
        }
        for g in &mut self.spec.guides {
            if let GuideSpec::Legend { id, entries, .. } = g {
                if id.is_none()
                    && let Some(n) = self.next_legend_id
                {
                    *id = Some(n);
                    self.next_legend_id = n.checked_add(1);
                }
                if let Some(i) = id {
                    self.seen_legend_ids.insert(*i);
                    self.seen_entry_ids_by_legend
                        .entry(*i)
                        .or_default()
                        .extend(entries.iter().filter_map(|e| e.entry_id));
                }
            }
        }
    }

    /// `OverflowError` unless one more legend id and `n_entries` more entry ids are available.
    /// Checked before any mutation so a rejected add (or same-location replacement) is atomic.
    pub(super) fn check_legend_capacity(&mut self, n_entries: usize) -> PyResult<()> {
        self.sync_next_legend_id();
        if self.next_legend_id.is_none() {
            return Err(pyo3::exceptions::PyOverflowError::new_err(
                "legend id space exhausted",
            ));
        }
        if n_entries > 0 {
            let ok = self
                .next_legend_entry_id
                .and_then(|n| n.checked_add(n_entries as u64 - 1))
                .is_some();
            if !ok {
                return Err(pyo3::exceptions::PyOverflowError::new_err(
                    "legend entry id space exhausted",
                ));
            }
        }
        Ok(())
    }

    /// Give every id-less entry of the legend at `guide_index` a fresh stable entry id.
    /// Capacity must have been checked with [`Self::check_legend_capacity`].
    pub(super) fn assign_entry_ids(&mut self, guide_index: usize) -> PyResult<()> {
        let mut next = self.next_legend_entry_id;
        let mut assigned = Vec::new();
        let mut owner = None;
        if let Some(GuideSpec::Legend { id, entries, .. }) = self.spec.guides.get_mut(guide_index) {
            owner = *id;
            for e in entries.iter_mut().filter(|e| e.entry_id.is_none()) {
                let Some(eid) = next else {
                    return Err(pyo3::exceptions::PyOverflowError::new_err(
                        "legend entry id space exhausted",
                    ));
                };
                e.entry_id = Some(eid);
                assigned.push(eid);
                next = eid.checked_add(1);
            }
        }
        self.next_legend_entry_id = next;
        if let Some(l) = owner {
            self.seen_entry_ids_by_legend
                .entry(l)
                .or_default()
                .extend(assigned);
        }
        Ok(())
    }

    /// Allocate the next stable legend id (`OverflowError` once the id space is exhausted).
    pub(super) fn alloc_legend_id(&mut self) -> PyResult<u64> {
        self.sync_next_legend_id();
        let Some(id) = self.next_legend_id else {
            return Err(pyo3::exceptions::PyOverflowError::new_err(
                "legend id space exhausted",
            ));
        };
        self.next_legend_id = id.checked_add(1);
        self.seen_legend_ids.insert(id);
        Ok(id)
    }
    pub(super) fn sync_next_colorbar_id(&mut self) {
        let max_id = self
            .spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Colorbar { id, .. } => *id,
                _ => None,
            })
            .max()
            .unwrap_or(0);
        self.next_colorbar_id = self.next_colorbar_id.max(max_id.saturating_add(1)).max(1);
        self.sync_next_legend_id();
        let next_axes = self
            .spec
            .axes
            .iter()
            .map(Self::max_axes_id_in_ax)
            .max()
            .map_or(0, |m| m + 1);
        self.next_axes_id_counter = self.next_axes_id_counter.max(next_axes);
    }
    pub(super) fn axes_ref_recursive(ax: &AxesSpec, id: usize) -> Option<&AxesSpec> {
        if ax.id == id {
            return Some(ax);
        }
        if let Some(tx) = &ax.twin_x
            && let Some(found) = Self::axes_ref_recursive(tx, id)
        {
            return Some(found);
        }
        if let Some(ty) = &ax.twin_y
            && let Some(found) = Self::axes_ref_recursive(ty, id)
        {
            return Some(found);
        }
        for twin in &ax.extra_twins {
            if let Some(found) = Self::axes_ref_recursive(twin, id) {
                return Some(found);
            }
        }
        for panel in &ax.panels {
            if let Some(found) = Self::axes_ref_recursive(&panel.axes, id) {
                return Some(found);
            }
        }
        for inset in &ax.insets {
            if let Some(found) = Self::axes_ref_recursive(&inset.axes, id) {
                return Some(found);
            }
        }
        None
    }

    pub(crate) fn axes_mut_recursive(ax: &mut AxesSpec, id: usize) -> Option<&mut AxesSpec> {
        if ax.id == id {
            return Some(ax);
        }
        if let Some(tx) = &mut ax.twin_x
            && let Some(found) = Self::axes_mut_recursive(tx, id)
        {
            return Some(found);
        }
        if let Some(ty) = &mut ax.twin_y
            && let Some(found) = Self::axes_mut_recursive(ty, id)
        {
            return Some(found);
        }
        for twin in &mut ax.extra_twins {
            if let Some(found) = Self::axes_mut_recursive(twin, id) {
                return Some(found);
            }
        }
        for panel in &mut ax.panels {
            if let Some(found) = Self::axes_mut_recursive(&mut panel.axes, id) {
                return Some(found);
            }
        }
        for inset in &mut ax.insets {
            if let Some(found) = Self::axes_mut_recursive(&mut inset.axes, id) {
                return Some(found);
            }
        }
        None
    }

    pub(super) fn remove_axes_recursive(ax: &mut AxesSpec, target_id: usize) -> bool {
        let mut removed = false;
        if let Some(tx) = &mut ax.twin_x {
            if tx.id == target_id {
                ax.twin_x = None;
                removed = true;
            } else if Self::remove_axes_recursive(tx, target_id) {
                removed = true;
            }
        }
        if let Some(ty) = &mut ax.twin_y {
            if ty.id == target_id {
                ax.twin_y = None;
                removed = true;
            } else if Self::remove_axes_recursive(ty, target_id) {
                removed = true;
            }
        }
        let prev_twins = ax.extra_twins.len();
        ax.extra_twins.retain(|t| t.id != target_id);
        if ax.extra_twins.len() != prev_twins {
            removed = true;
        }
        for twin in &mut ax.extra_twins {
            if Self::remove_axes_recursive(twin, target_id) {
                removed = true;
            }
        }
        let prev_panels = ax.panels.len();
        ax.panels.retain(|p| p.axes.id != target_id);
        if ax.panels.len() != prev_panels {
            removed = true;
        }
        for panel in &mut ax.panels {
            if Self::remove_axes_recursive(&mut panel.axes, target_id) {
                removed = true;
            }
        }
        let prev_insets = ax.insets.len();
        ax.insets.retain(|ins| ins.axes.id != target_id);
        if ax.insets.len() != prev_insets {
            removed = true;
        }
        for inset in &mut ax.insets {
            if Self::remove_axes_recursive(&mut inset.axes, target_id) {
                removed = true;
            }
        }
        removed
    }

    pub(super) fn has_labeled_mappable_or_panel_recursive(ax: &AxesSpec, in_panel: bool) -> bool {
        for ser in &ax.series {
            let Some(lbl) = ser.label() else {
                continue;
            };
            if lbl.is_empty() || lbl.starts_with('_') {
                continue;
            }
            if in_panel
                || matches!(
                    ser,
                    SeriesSpec::Contour { .. }
                        | SeriesSpec::QuadMesh { .. }
                        | SeriesSpec::Image { .. }
                        | SeriesSpec::GeoRaster { .. }
                )
            {
                return true;
            }
        }
        if let Some(tx) = &ax.twin_x
            && Self::has_labeled_mappable_or_panel_recursive(tx, in_panel)
        {
            return true;
        }
        if let Some(ty) = &ax.twin_y
            && Self::has_labeled_mappable_or_panel_recursive(ty, in_panel)
        {
            return true;
        }
        for panel in &ax.panels {
            if Self::has_labeled_mappable_or_panel_recursive(&panel.axes, true) {
                return true;
            }
        }
        for inset in &ax.insets {
            if Self::has_labeled_mappable_or_panel_recursive(&inset.axes, true) {
                return true;
            }
        }
        false
    }

    pub(super) fn max_axes_id_in_ax(ax: &AxesSpec) -> usize {
        let mut max_id = ax.id;
        if let Some(tx) = &ax.twin_x {
            max_id = max_id.max(Self::max_axes_id_in_ax(tx));
        }
        if let Some(ty) = &ax.twin_y {
            max_id = max_id.max(Self::max_axes_id_in_ax(ty));
        }
        for twin in &ax.extra_twins {
            max_id = max_id.max(Self::max_axes_id_in_ax(twin));
        }
        for panel in &ax.panels {
            max_id = max_id.max(Self::max_axes_id_in_ax(&panel.axes));
        }
        for inset in &ax.insets {
            max_id = max_id.max(Self::max_axes_id_in_ax(&inset.axes));
        }
        max_id
    }

    pub(super) fn next_axes_id(&mut self) -> usize {
        let cur_next = self
            .spec
            .axes
            .iter()
            .map(Self::max_axes_id_in_ax)
            .max()
            .map_or(0, |m| m + 1);
        let id = self.next_axes_id_counter.max(cur_next);
        self.next_axes_id_counter = id + 1;
        id
    }

    pub(crate) fn axes_ref(&self, axes_id: usize) -> PyResult<&AxesSpec> {
        self.spec
            .axes
            .iter()
            .find_map(|ax| Self::axes_ref_recursive(ax, axes_id))
            .ok_or_else(|| PyValueError::new_err(format!("unknown axes id: {axes_id}")))
    }

    pub(crate) fn axes_mut(&mut self, axes_id: usize) -> PyResult<&mut AxesSpec> {
        self.spec
            .axes
            .iter_mut()
            .find_map(|ax| Self::axes_mut_recursive(ax, axes_id))
            .ok_or_else(|| PyValueError::new_err(format!("unknown axes id: {axes_id}")))
    }

    pub(super) fn resolve_axes_color(
        &self,
        axes_id: usize,
        color: Option<&str>,
    ) -> PyResult<Color> {
        let ax = self.axes_ref(axes_id)?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&self.spec.theme.cycle);
        match color {
            Some(c) => parse_color_spec(c, Some(cycle)),
            None => Ok(ax.next_cycle_color(&self.spec.theme)),
        }
    }

    pub(super) fn resolve_axes_color_hex(
        &self,
        axes_id: usize,
        color: Option<&str>,
    ) -> PyResult<Option<String>> {
        let Some(c) = color else {
            return Ok(None);
        };
        let ax = self.axes_ref(axes_id)?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&self.spec.theme.cycle);
        Ok(Some(parse_color_spec(c, Some(cycle))?.to_hex()))
    }

    pub(super) fn wcs_ref(&self, axes_id: usize) -> PyResult<&WcsSpec> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs),
            _ => Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a WCS projection"
            ))),
        }
    }

    pub(super) fn wcs_mut(&mut self, axes_id: usize) -> PyResult<&mut WcsSpec> {
        let ax = self.axes_mut(axes_id)?;
        match &mut ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs),
            _ => Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a WCS projection"
            ))),
        }
    }

    pub(super) fn ensure_3d_axes(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if matches!(ax.projection, AxesProjection::Cartesian2D) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
        }
        Ok(())
    }

    pub(super) fn validate_colormap(&self, name: &str) -> PyResult<()> {
        self.spec
            .validate_colormap(name)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

pub(super) fn ensure_positive_finite(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be positive and finite"
        )));
    }
    Ok(())
}

pub(super) fn ensure_non_negative_finite(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be non-negative and finite"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_choropleth_config(
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<&str>,
    edgewidth: Option<f64>,
    alpha: Option<f64>,
    missing_color: Option<&str>,
    missing_alpha: Option<f64>,
    zorder: Option<i32>,
    cycle: &ColorCycle,
) -> PyResult<ChoroplethConfig> {
    let mut cfg = ChoroplethConfig::default();
    if let Some(cm) = colormap {
        cfg.colormap = cm.to_string();
    }
    cfg.vmin = vmin;
    cfg.vmax = vmax;
    if let Some(ec) = edgecolor {
        cfg.edgecolor = Some(parse_color_spec(ec, Some(cycle))?);
    }
    if let Some(ew) = edgewidth {
        ensure_non_negative_finite(ew, "edgewidth")?;
        cfg.edgewidth = ew;
    }
    if let Some(a) = alpha {
        if !a.is_finite() {
            return Err(PyValueError::new_err("alpha must be finite"));
        }
        cfg.alpha = a as f32;
    }
    if let Some(mc) = missing_color {
        cfg.missing_color = Some(parse_color_spec(mc, Some(cycle))?);
    }
    if let Some(ma) = missing_alpha {
        if !ma.is_finite() {
            return Err(PyValueError::new_err("missing_alpha must be finite"));
        }
        cfg.missing_alpha = ma as f32;
    }
    if let Some(z) = zorder {
        cfg.zorder = z;
    }
    Ok(cfg)
}

pub(super) fn set_projection_center_lon(proj: &mut GeoProjection, clon: f64) {
    match proj {
        GeoProjection::Orthographic { center_lon, .. }
        | GeoProjection::NorthPolarStereo { center_lon }
        | GeoProjection::SouthPolarStereo { center_lon }
        | GeoProjection::KavrayskiyVII { center_lon }
        | GeoProjection::WinkelTripel { center_lon }
        | GeoProjection::NorthPolarAeqd { center_lon }
        | GeoProjection::SouthPolarAeqd { center_lon }
        | GeoProjection::NorthPolarLaea { center_lon }
        | GeoProjection::SouthPolarLaea { center_lon }
        | GeoProjection::NorthPolarGnomonic { center_lon }
        | GeoProjection::SouthPolarGnomonic { center_lon }
        | GeoProjection::LambertConformal { center_lon, .. }
        | GeoProjection::AlbersEqualArea { center_lon, .. }
        | GeoProjection::LambertAzimuthalEqualArea { center_lon, .. }
        | GeoProjection::AzimuthalEquidistant { center_lon, .. }
        | GeoProjection::Stereographic { center_lon, .. }
        | GeoProjection::Gnomonic { center_lon, .. }
        | GeoProjection::TransverseMercator { center_lon, .. }
        | GeoProjection::Miller { center_lon }
        | GeoProjection::EquidistantConic { center_lon, .. }
        | GeoProjection::Geostationary { center_lon, .. }
        | GeoProjection::InterruptedGoodeHomolosine { center_lon }
        | GeoProjection::NearsidePerspective { center_lon, .. }
        | GeoProjection::EckertI { center_lon }
        | GeoProjection::EckertII { center_lon }
        | GeoProjection::EckertIII { center_lon }
        | GeoProjection::EckertV { center_lon }
        | GeoProjection::EckertVI { center_lon }
        | GeoProjection::Cassini { center_lon, .. }
        | GeoProjection::Polyconic { center_lon, .. }
        | GeoProjection::CylindricalEqualArea { center_lon, .. }
        | GeoProjection::Healpix { center_lon }
        | GeoProjection::ObliqueMercator { center_lon, .. }
        | GeoProjection::NaturalEarth { center_lon }
        | GeoProjection::NaturalEarthII { center_lon }
        | GeoProjection::WagnerIV { center_lon }
        | GeoProjection::WagnerVII { center_lon }
        | GeoProjection::Bonne { center_lon, .. } => {
            *center_lon = clon;
        }
        GeoProjection::PlateCarree
        | GeoProjection::Mercator
        | GeoProjection::Robinson
        | GeoProjection::Mollweide
        | GeoProjection::EqualEarth
        | GeoProjection::Hammer
        | GeoProjection::Aitoff
        | GeoProjection::Sinusoidal
        | GeoProjection::EckertIV
        | GeoProjection::RotatedPole { .. }
        | GeoProjection::UTM { .. }
        | GeoProjection::Spilhaus
        | GeoProjection::TwoPointEquidistant { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn configure_figure_grid(
    mut spec: FigureSpec,
    width_ratios: Option<Vec<f64>>,
    height_ratios: Option<Vec<f64>>,
    ref_width_in: Option<f64>,
    ref_aspect: Option<f64>,
    share_x: Option<&Bound<'_, PyAny>>,
    share_y: Option<&Bound<'_, PyAny>>,
    span_x: bool,
    span_y: bool,
    size_in: Option<(f64, f64)>,
    dpi: f64,
    theme_name: Option<&str>,
    align_row_titles: Option<bool>,
    align_labels: Option<bool>,
    outer_pad_pt: Option<f64>,
    inner_pad_pt: Option<f64>,
    panel_pad_pt: Option<f64>,
) -> PyResult<FigureSpec> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(PyValueError::new_err("dpi must be positive and finite"));
    }
    if let Some((w, h)) = size_in
        && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
    {
        return Err(PyValueError::new_err(
            "size_in values must be positive and finite",
        ));
    }
    let theme = match theme_name {
        Some(name) => Theme::by_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown theme: {name}")))?,
        None => Theme::ultraplot(),
    };

    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    spec.theme = theme.clone();
    spec.grid = GridSpec::new(nrows, ncols, &theme);
    spec.dpi = dpi;
    spec.size_in = size_in;
    spec.grid.span_x = span_x;
    spec.grid.span_y = span_y;

    if let Some(wr) = width_ratios {
        if wr.len() != ncols {
            return Err(PyValueError::new_err(format!(
                "width_ratios length {} != ncols {}",
                wr.len(),
                ncols
            )));
        }
        if wr.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(PyValueError::new_err(
                "width_ratios must be positive and finite",
            ));
        }
        spec.grid.width_ratios = wr;
    }
    if let Some(hr) = height_ratios {
        if hr.len() != nrows {
            return Err(PyValueError::new_err(format!(
                "height_ratios length {} != nrows {}",
                hr.len(),
                nrows
            )));
        }
        if hr.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(PyValueError::new_err(
                "height_ratios must be positive and finite",
            ));
        }
        spec.grid.height_ratios = hr;
    }
    if let Some(rw) = ref_width_in {
        ensure_positive_finite(rw, "ref_width_in")?;
        spec.grid.ref_width_in = rw;
    }
    if let Some(ra) = ref_aspect {
        ensure_positive_finite(ra, "ref_aspect")?;
        spec.grid.ref_aspect = ra;
    }
    if let Some(sx) = share_x {
        spec.grid.share_x = parse_share_mode(sx)?;
    }
    if let Some(sy) = share_y {
        spec.grid.share_y = parse_share_mode(sy)?;
    }
    if let Some(align) = align_row_titles {
        spec.grid.align_row_titles = align;
    }
    if let Some(align) = align_labels {
        spec.grid.align_labels = align;
    }
    if let Some(op) = outer_pad_pt {
        ensure_non_negative_finite(op, "outer_pad_pt")?;
        spec.grid.outer_pad_pt = op;
    }
    if let Some(ip) = inner_pad_pt {
        ensure_non_negative_finite(ip, "inner_pad_pt")?;
        spec.grid.inner_pad_pt = ip;
    }
    if let Some(pp) = panel_pad_pt {
        ensure_non_negative_finite(pp, "panel_pad_pt")?;
        spec.grid.panel_pad_pt = Some(pp);
    }

    spec.validate()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok(spec)
}

pub(super) fn finite_minmax(vals: &[f64]) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if min_v.is_finite() && max_v.is_finite() {
        (min_v, max_v)
    } else {
        (0.0, 1.0)
    }
}

pub(super) fn auto_contour_levels(z: &[f64], count: usize) -> Vec<f64> {
    let n = count.max(1);
    let (zmin, zmax) = finite_minmax(z);
    if (zmax - zmin).abs() < 1e-15 {
        return vec![zmin];
    }
    if n == 1 {
        return vec![0.5 * (zmin + zmax)];
    }
    (0..n)
        .map(|i| zmin + (zmax - zmin) * (i as f64) / ((n - 1) as f64))
        .collect()
}

pub(super) fn extract_grouped_1d(groups_obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let seq = groups_obj
        .cast::<PySequence>()
        .map_err(|_| PyValueError::new_err("groups must be a sequence of 1D arrays"))?;
    let len = seq.len()?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let item = seq.get_item(i)?;
        out.push(extract_1d_f64(&item)?);
    }
    Ok(out)
}

pub(super) fn extract_grouped_2d(
    hue_groups_obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let seq = hue_groups_obj.cast::<PySequence>().map_err(|_| {
        PyValueError::new_err("hue_groups must be a sequence of per-hue category sample lists")
    })?;
    let len = seq.len()?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let item = seq.get_item(i)?;
        out.push(extract_grouped_1d(&item)?);
    }
    Ok(out)
}

pub(super) fn extract_vertex_colors(
    obj: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<Color>> {
    if let Ok(strs) = obj.extract::<Vec<String>>() {
        let mut out = Vec::with_capacity(strs.len());
        for s in &strs {
            out.push(parse_color_spec(s, Some(cycle))?);
        }
        return Ok(out);
    }
    let (flat, nrows, ncols) = extract_2d_f64(obj)?;
    if nrows > 0 && ncols != 3 && ncols != 4 {
        return Err(PyValueError::new_err(format!(
            "vertex_colors 2D array must have 3 or 4 columns, got {ncols}"
        )));
    }
    let mut out = Vec::with_capacity(nrows);
    for chunk in flat.chunks_exact(ncols.max(1)) {
        let r = chunk[0] as f32;
        let g = chunk[1] as f32;
        let b = chunk[2] as f32;
        let a = if ncols == 4 { chunk[3] as f32 } else { 1.0 };
        out.push(Color::rgba(r, g, b, a));
    }
    Ok(out)
}

/// Convert Python scalar or 1D array-like barycentric `(t, l, r)` to Cartesian `(x, y)` via `plotato-core`.
pub fn py_barycentric_to_cartesian(
    py: Python<'_>,
    t: &Bound<'_, PyAny>,
    l: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
    scale: Option<f64>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    if let (Ok(tf), Ok(lf), Ok(rf)) = (t.extract::<f64>(), l.extract::<f64>(), r.extract::<f64>()) {
        let (x, y) = core_barycentric_to_cartesian(tf, lf, rf, scale);
        return Ok((
            x.into_pyobject(py)?.into_any().unbind(),
            y.into_pyobject(py)?.into_any().unbind(),
        ));
    }

    let t_vec = extract_1d_f64(t).ok();
    let l_vec = extract_1d_f64(l).ok();
    let r_vec = extract_1d_f64(r).ok();
    let len = t_vec
        .as_ref()
        .map(Vec::len)
        .or_else(|| l_vec.as_ref().map(Vec::len))
        .or_else(|| r_vec.as_ref().map(Vec::len))
        .ok_or_else(|| {
            PyValueError::new_err("t, l, r must be scalars or 1D numeric sequences/arrays")
        })?;

    let tv = match t_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(t, len)?,
    };
    let lv = match l_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(l, len)?,
    };
    let rv = match r_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(r, len)?,
    };
    if tv.len() != len || lv.len() != len || rv.len() != len {
        return Err(PyValueError::new_err(format!(
            "barycentric_to_cartesian length mismatch: t={}, l={}, r={}",
            tv.len(),
            lv.len(),
            rv.len()
        )));
    }
    let (xs, ys) = barycentric_to_cartesian_slice(&tv, &lv, &rv, scale);
    Ok((
        PyArray1::from_vec(py, xs).into_any().unbind(),
        PyArray1::from_vec(py, ys).into_any().unbind(),
    ))
}

/// Convert Python scalar or 1D array-like Cartesian `(x, y)` back to barycentric `(t, l, r)` via `plotato-core`.
pub fn py_cartesian_to_barycentric(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    scale: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    if let (Ok(xf), Ok(yf)) = (x.extract::<f64>(), y.extract::<f64>()) {
        let (t, l, r) = core_cartesian_to_barycentric(xf, yf, scale);
        return Ok((
            t.into_pyobject(py)?.into_any().unbind(),
            l.into_pyobject(py)?.into_any().unbind(),
            r.into_pyobject(py)?.into_any().unbind(),
        ));
    }

    let x_vec = extract_1d_f64(x).ok();
    let y_vec = extract_1d_f64(y).ok();
    let len = x_vec
        .as_ref()
        .map(Vec::len)
        .or_else(|| y_vec.as_ref().map(Vec::len))
        .ok_or_else(|| {
            PyValueError::new_err("x and y must be scalars or 1D numeric sequences/arrays")
        })?;

    let xv = match x_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(x, len)?,
    };
    let yv = match y_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(y, len)?,
    };
    if xv.len() != len || yv.len() != len {
        return Err(PyValueError::new_err(format!(
            "cartesian_to_barycentric length mismatch: x={}, y={}",
            xv.len(),
            yv.len()
        )));
    }
    let (ts, ls, rs) = cartesian_to_barycentric_slice(&xv, &yv, scale);
    Ok((
        PyArray1::from_vec(py, ts).into_any().unbind(),
        PyArray1::from_vec(py, ls).into_any().unbind(),
        PyArray1::from_vec(py, rs).into_any().unbind(),
    ))
}

/// Compute deterministic beeswarm offsets via `plotato-core` and return a 1D NumPy `float64` array.
pub fn py_compute_beeswarm_offsets(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    max_width: f64,
    point_radius: f64,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    let offsets = py.detach(|| core_compute_beeswarm_offsets(&vals, max_width, point_radius));
    Ok(PyArray1::from_vec(py, offsets).into_any().unbind())
}

/// Compute deterministic elliptical beeswarm offsets via `plotato-core` and return a 1D NumPy `float64` array.
pub fn py_compute_beeswarm_offsets_elliptical(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    half_width: f64,
    rx: f64,
    ry: f64,
    seed: u64,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    let offsets =
        py.detach(|| core_compute_beeswarm_offsets_elliptical(&vals, half_width, rx, ry, seed));
    Ok(PyArray1::from_vec(py, offsets).into_any().unbind())
}

/// Compute dodged center offsets and per-group width via `plotato-core`.
pub fn py_compute_dodged_offsets(n_groups: usize, total_width: f64) -> (Vec<f64>, f64) {
    core_compute_dodged_offsets(n_groups, total_width)
}

/// Compute dodged `[hue_idx][cat_idx]` positions via `plotato-core`.
pub fn py_compute_dodged_positions(
    n_categories: usize,
    n_hues: usize,
    group_width: f64,
) -> Vec<Vec<f64>> {
    core_compute_dodged_positions(n_categories, n_hues, group_width)
}

pub(super) fn parse_sankey_align(s: &str) -> PyResult<SankeyAlign> {
    match s.trim().to_ascii_lowercase().as_str() {
        "center" | "middle" => Ok(SankeyAlign::Center),
        "top" => Ok(SankeyAlign::Top),
        "bottom" => Ok(SankeyAlign::Bottom),
        other => Err(PyValueError::new_err(format!(
            "unknown sankey align `{other}`; expected 'center', 'top', or 'bottom'"
        ))),
    }
}

pub(super) fn parse_integrator_kind(s: &str) -> PyResult<IntegratorKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rk2" | "midpoint" => Ok(IntegratorKind::Rk2),
        "rk4" => Ok(IntegratorKind::Rk4),
        other => Err(PyValueError::new_err(format!(
            "unknown curved_quiver integrator `{other}`; expected 'rk2' or 'rk4'"
        ))),
    }
}

/// Compute squarified treemap rectangles `(index, x, y, width, height)` via `plotato-core`.
#[allow(clippy::type_complexity)]
pub fn py_squarify_treemap(
    values: &Bound<'_, PyAny>,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) -> PyResult<Vec<(usize, f64, f64, f64, f64)>> {
    let vals = extract_1d_f64(values)?;
    let rects = core_squarify_treemap(&vals, x, y, w, h);
    Ok(rects
        .into_iter()
        .map(|r| (r.index, r.x, r.y, r.width, r.height))
        .collect())
}

/// Compute layered Sankey layout (node boxes and cubic-Bezier ribbon polygons) via `plotato-core`.
#[allow(clippy::too_many_arguments)]
pub fn py_compute_sankey_layout(
    py: Python<'_>,
    sources: Vec<String>,
    targets: Vec<String>,
    values: &Bound<'_, PyAny>,
    node_width: f64,
    node_pad: f64,
    margin: f64,
    align: &str,
    flow_curvature: f64,
    smooth_steps: usize,
    explicit_nodes: Option<Vec<String>>,
    explicit_layers: Option<HashMap<String, usize>>,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    if sources.len() != targets.len() || sources.len() != vals.len() {
        return Err(PyValueError::new_err(format!(
            "compute_sankey_layout length mismatch: sources={}, targets={}, values={}",
            sources.len(),
            targets.len(),
            vals.len()
        )));
    }
    let flows: Vec<SankeyFlow> = sources
        .into_iter()
        .zip(targets)
        .zip(vals)
        .map(|((s, t), v)| SankeyFlow::new(s, t, v))
        .collect();
    let cfg = SankeyConfig {
        node_width,
        node_pad,
        margin,
        align: parse_sankey_align(align)?,
        flow_curvature,
        smooth_steps,
        ..SankeyConfig::default()
    };
    let layout = py
        .detach(|| {
            let explicit_node_refs: Option<Vec<&str>> = explicit_nodes
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            core_compute_sankey_layout(
                &flows,
                &cfg,
                explicit_node_refs.as_deref(),
                explicit_layers.as_ref(),
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    let py_nodes = PyList::empty(py);
    for n in layout.nodes {
        py_nodes.append((n.id, n.layer, n.x, n.y, n.width, n.height, n.value))?;
    }
    let py_ribbons = PyList::empty(py);
    for r in layout.ribbons {
        py_ribbons.append((
            r.flow_index,
            r.source,
            r.target,
            r.value,
            r.polygon,
            (r.label_pos[0], r.label_pos[1]),
        ))?;
    }
    out.set_item("nodes", py_nodes)?;
    out.set_item("ribbons", py_ribbons)?;
    out.set_item("scale", layout.scale)?;
    out.set_item("num_layers", layout.num_layers)?;
    Ok(out.into_any().unbind())
}

/// Integrate curved quiver streamlines and arrowheads via `plotato-core`.
#[allow(clippy::too_many_arguments)]
pub fn py_compute_curved_quiver(
    py: Python<'_>,
    xg: &Bound<'_, PyAny>,
    yg: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    density: f64,
    grains: Option<(usize, usize)>,
    start_points: Option<&Bound<'_, PyAny>>,
    scale: f64,
    uniform_length: bool,
    n_steps: usize,
    integrator: &str,
    arrow_size: f64,
) -> PyResult<Py<PyAny>> {
    let x_vec = extract_1d_f64(xg)?;
    let y_vec = extract_1d_f64(yg)?;
    let (u_vec, u_rows, u_cols) = extract_2d_f64(u)?;
    let (v_vec, v_rows, v_cols) = extract_2d_f64(v)?;
    if (u_rows, u_cols) != (v_rows, v_cols) || u_rows != y_vec.len() || u_cols != x_vec.len() {
        return Err(PyValueError::new_err(format!(
            "compute_curved_quiver shape mismatch: xg={}, yg={}, u=({u_rows},{u_cols}), v=({v_rows},{v_cols})",
            x_vec.len(),
            y_vec.len()
        )));
    }
    let seeds = match start_points {
        Some(obj) => Some(extract_points_2d(obj)?),
        None => None,
    };
    let cfg = CurvedQuiverConfig {
        density,
        grains,
        start_points: seeds,
        scale,
        uniform_length,
        n_steps,
        integrator: parse_integrator_kind(integrator)?,
        arrow_size,
        ..CurvedQuiverConfig::default()
    };
    let result = py
        .detach(|| core_compute_curved_quiver(&x_vec, &y_vec, &u_vec, &v_vec, &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    let py_trajs = PyList::empty(py);
    for traj in result.trajectories {
        let x_arr = PyArray1::from_vec(py, traj.x).into_any().unbind();
        let y_arr = PyArray1::from_vec(py, traj.y).into_any().unbind();
        let head = vec![traj.arrowhead[0], traj.arrowhead[1], traj.arrowhead[2]];
        py_trajs.append((
            x_arr,
            y_arr,
            (traj.end_tangent[0], traj.end_tangent[1]),
            traj.seed_speed,
            head,
        ))?;
    }
    out.set_item("trajectories", py_trajs)?;
    out.set_item("cell_len", result.cell_len)?;
    out.set_item("xmin", result.xmin)?;
    out.set_item("xmax", result.xmax)?;
    out.set_item("ymin", result.ymin)?;
    out.set_item("ymax", result.ymax)?;
    Ok(out.into_any().unbind())
}

pub(super) fn extract_compose_node(obj: &Bound<'_, PyAny>) -> PyResult<ComposeNode> {
    if obj.is_none() {
        return Ok(ComposeNode::Empty);
    }
    if let Ok(handle) = obj.extract::<PyRef<'_, FigureHandle>>() {
        return Ok(ComposeNode::Figure(Box::new(handle.spec.clone())));
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyValueError::new_err(
            "compose tree nodes must be FigureHandle, None, or (kind, children, ratios)",
        )
    })?;
    let len = seq.len()?;
    if len != 3 {
        return Err(PyValueError::new_err(format!(
            "compose group tuple must have 3 elements (kind, children, ratios), got {len}"
        )));
    }
    let kind: String = seq.get_item(0)?.extract()?;
    let children_any = seq.get_item(1)?;
    let children_seq = children_any
        .cast::<PySequence>()
        .map_err(|_| PyValueError::new_err("compose group children must be a sequence"))?;
    let n_children = children_seq.len()?;
    let mut children = Vec::with_capacity(n_children);
    for i in 0..n_children {
        children.push(extract_compose_node(&children_seq.get_item(i)?)?);
    }
    let ratios_any = seq.get_item(2)?;
    let ratios: Option<Vec<f64>> = if ratios_any.is_none() {
        None
    } else {
        Some(ratios_any.extract::<Vec<f64>>()?)
    };
    match kind.trim().to_ascii_lowercase().as_str() {
        "h" | "hstack" | "row" | "horizontal" => Ok(ComposeNode::HStack { children, ratios }),
        "v" | "vstack" | "col" | "vertical" => Ok(ComposeNode::VStack { children, ratios }),
        other => Err(PyValueError::new_err(format!(
            "unknown compose group kind {other:?}; expected 'h' or 'v'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_compose_options(
    abc: Option<String>,
    abc_loc: Option<String>,
    suptitle: Option<String>,
    collect_legends: Option<String>,
    wspace_pt: Option<f64>,
    hspace_pt: Option<f64>,
    size_in: Option<(f64, f64)>,
    theme: Option<String>,
    align_labels: Option<bool>,
    align_row_titles: Option<bool>,
    share_x: Option<&Bound<'_, PyAny>>,
    share_y: Option<&Bound<'_, PyAny>>,
) -> PyResult<ComposeOptions> {
    let abc_cfg = match abc {
        Some(style) if !style.is_empty() => {
            let loc = match abc_loc {
                Some(ref l) if !l.trim().is_empty() => parse_abc_location(l)?,
                _ => AbcLocation::UpperLeftOuter,
            };
            Some(AbcConfig { style, loc })
        }
        _ => None,
    };
    let collect_side = match collect_legends {
        Some(ref s) if !s.trim().is_empty() => Some(parse_side(s)?),
        _ => None,
    };
    let parsed_theme = match theme {
        Some(ref name) if !name.trim().is_empty() => Some(
            Theme::by_name(name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown theme {name:?}")))?,
        ),
        _ => None,
    };
    let sx = match share_x {
        Some(obj) if !obj.is_none() => Some(parse_share_mode(obj)?),
        _ => None,
    };
    let sy = match share_y {
        Some(obj) if !obj.is_none() => Some(parse_share_mode(obj)?),
        _ => None,
    };
    Ok(ComposeOptions {
        abc: abc_cfg,
        suptitle,
        collect_legends: collect_side,
        wspace_pt,
        hspace_pt,
        size_in,
        theme: parsed_theme,
        align_labels,
        align_row_titles,
        share_x: sx,
        share_y: sy,
    })
}
