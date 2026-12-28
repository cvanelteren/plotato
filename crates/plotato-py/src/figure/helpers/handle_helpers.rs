//! `FigureHandle` state, ID management, axes tree lookup, and validation helpers.

use super::prelude::*;
use crate::figure::FigureHandle;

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
    pub(in crate::figure) fn check_legend_id_capacity(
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
    pub(in crate::figure) fn check_legend_ids(&self, candidate: &FigureSpec) -> Result<(), String> {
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
    pub(in crate::figure) fn sync_next_legend_id(&mut self) {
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
    pub(in crate::figure) fn check_legend_capacity(&mut self, n_entries: usize) -> PyResult<()> {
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
    pub(in crate::figure) fn assign_entry_ids(&mut self, guide_index: usize) -> PyResult<()> {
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
    pub(in crate::figure) fn alloc_legend_id(&mut self) -> PyResult<u64> {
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
    pub(in crate::figure) fn sync_next_colorbar_id(&mut self) {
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
    pub(in crate::figure) fn axes_ref_recursive(ax: &AxesSpec, id: usize) -> Option<&AxesSpec> {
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

    pub(in crate::figure) fn remove_axes_recursive(ax: &mut AxesSpec, target_id: usize) -> bool {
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

    pub(in crate::figure) fn has_labeled_mappable_or_panel_recursive(
        ax: &AxesSpec,
        in_panel: bool,
    ) -> bool {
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

    pub(in crate::figure) fn max_axes_id_in_ax(ax: &AxesSpec) -> usize {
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

    pub(in crate::figure) fn next_axes_id(&mut self) -> usize {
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

    pub(in crate::figure) fn resolve_axes_color(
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

    pub(in crate::figure) fn resolve_axes_color_hex(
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

    pub(in crate::figure) fn wcs_ref(&self, axes_id: usize) -> PyResult<&WcsSpec> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs),
            _ => Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a WCS projection"
            ))),
        }
    }

    pub(in crate::figure) fn wcs_mut(&mut self, axes_id: usize) -> PyResult<&mut WcsSpec> {
        let ax = self.axes_mut(axes_id)?;
        match &mut ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs),
            _ => Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a WCS projection"
            ))),
        }
    }

    pub(in crate::figure) fn ensure_3d_axes(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if matches!(ax.projection, AxesProjection::Cartesian2D) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
        }
        Ok(())
    }

    pub(in crate::figure) fn validate_colormap(&self, name: &str) -> PyResult<()> {
        self.spec
            .validate_colormap(name)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}
