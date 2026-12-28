use super::super::*;

impl FigureSpec {
    /// Validate schema version, grid dimensions, unique axes/legend IDs, guides, and interactivity.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.spec_version != FIGURE_SPEC_VERSION {
            return Err(CoreError::InvalidSpec(format!(
                "unsupported FigureSpec spec_version {:?} (expected {FIGURE_SPEC_VERSION:?})",
                self.spec_version
            )));
        }
        if self.schema_version == 0 || self.schema_version > FIGURE_SPEC_SCHEMA_VERSION {
            return Err(CoreError::InvalidSpec(format!(
                "unsupported FigureSpec schema_version {} (supported: 1..={FIGURE_SPEC_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if !self.dpi.is_finite() || self.dpi <= 0.0 {
            return Err(CoreError::InvalidSpec(format!("invalid dpi: {}", self.dpi)));
        }
        if let Some((w, h)) = self.size_in
            && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
        {
            return Err(CoreError::InvalidSpec(format!(
                "invalid size_in: ({w}, {h})"
            )));
        }
        if self.grid.nrows == 0 || self.grid.ncols == 0 {
            return Err(CoreError::InvalidSpec(
                "grid nrows and ncols must be >= 1".to_string(),
            ));
        }
        if self.grid.nrows.checked_mul(self.grid.ncols).is_none() {
            return Err(CoreError::InvalidSpec(format!(
                "grid dimensions {}x{} overflow",
                self.grid.nrows, self.grid.ncols
            )));
        }
        if !self.grid.ref_width_in.is_finite() || self.grid.ref_width_in <= 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "invalid grid.ref_width_in: {}",
                self.grid.ref_width_in
            )));
        }
        if !self.grid.ref_aspect.is_finite() || self.grid.ref_aspect <= 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "invalid grid.ref_aspect: {}",
                self.grid.ref_aspect
            )));
        }
        if self.grid.width_ratios.len() != self.grid.ncols {
            return Err(CoreError::DataLengthMismatch(format!(
                "grid.width_ratios length {} != grid.ncols {}",
                self.grid.width_ratios.len(),
                self.grid.ncols
            )));
        }
        if self
            .grid
            .width_ratios
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err(CoreError::InvalidSpec(
                "grid.width_ratios must contain only finite positive values".to_string(),
            ));
        }
        if self.grid.height_ratios.len() != self.grid.nrows {
            return Err(CoreError::DataLengthMismatch(format!(
                "grid.height_ratios length {} != grid.nrows {}",
                self.grid.height_ratios.len(),
                self.grid.nrows
            )));
        }
        if self
            .grid
            .height_ratios
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err(CoreError::InvalidSpec(
                "grid.height_ratios must contain only finite positive values".to_string(),
            ));
        }

        fn collect_unique_ids(ax: &AxesSpec, ids: &mut HashSet<usize>) -> Result<(), CoreError> {
            if !ids.insert(ax.id) {
                return Err(CoreError::InvalidSpec(format!(
                    "duplicate axes id {}",
                    ax.id
                )));
            }
            if let Some(tx) = &ax.twin_x {
                collect_unique_ids(tx, ids)?;
            }
            if let Some(ty) = &ax.twin_y {
                collect_unique_ids(ty, ids)?;
            }
            for twin in &ax.extra_twins {
                collect_unique_ids(twin, ids)?;
            }
            for panel in &ax.panels {
                collect_unique_ids(&panel.axes, ids)?;
            }
            for inset in &ax.insets {
                collect_unique_ids(&inset.axes, ids)?;
            }
            Ok(())
        }

        let mut valid_axes_ids = HashSet::with_capacity(self.axes.len());
        for ax in &self.axes {
            collect_unique_ids(ax, &mut valid_axes_ids)?;
            let row_end = ax.cell.row.checked_add(ax.cell.rowspan);
            let col_end = ax.cell.col.checked_add(ax.cell.colspan);
            if row_end.is_none_or(|r| r > self.grid.nrows)
                || col_end.is_none_or(|c| c > self.grid.ncols)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} cell {:?} exceeds {}x{} grid",
                    ax.id, ax.cell, self.grid.nrows, self.grid.ncols
                )));
            }
            ax.validate()?;
        }

        let mut legend_ids = std::collections::HashSet::new();
        for guide in &self.guides {
            if let GuideSpec::Legend { id, entries, .. } = guide {
                if let Some(id) = id
                    && !legend_ids.insert(*id)
                {
                    return Err(CoreError::InvalidSpec(format!(
                        "duplicate legend id {id}: legend ids must be unique"
                    )));
                }
                let mut entry_ids = std::collections::HashSet::new();
                for eid in entries.iter().filter_map(|e| e.entry_id) {
                    if !entry_ids.insert(eid) {
                        return Err(CoreError::InvalidSpec(format!(
                            "duplicate legend entry id {eid}: entry ids must be unique per legend"
                        )));
                    }
                }
            }
        }
        for guide in &self.guides {
            let target = match guide {
                GuideSpec::Colorbar {
                    target,
                    colormap,
                    vmin,
                    vmax,
                    ..
                } => {
                    if !vmin.is_finite() || !vmax.is_finite() {
                        return Err(CoreError::InvalidSpec(
                            "colorbar vmin/vmax must be finite".to_string(),
                        ));
                    }
                    self.validate_colormap(colormap)?;
                    target
                }
                GuideSpec::Legend { target, .. } => target,
            };
            match target {
                GuideTarget::Axes(id) => {
                    if !valid_axes_ids.contains(id) {
                        return Err(CoreError::InvalidSpec(format!(
                            "guide references unknown axes id {id}"
                        )));
                    }
                }
                GuideTarget::GridSpan {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                } => {
                    if row_start > row_end
                        || *row_end >= self.grid.nrows
                        || col_start > col_end
                        || *col_end >= self.grid.ncols
                    {
                        return Err(CoreError::InvalidSpec(format!(
                            "guide GridSpan ({row_start}..={row_end}, {col_start}..={col_end}) is out of bounds for {}x{} grid",
                            self.grid.nrows, self.grid.ncols
                        )));
                    }
                }
                GuideTarget::Figure => {}
            }
        }

        if let Some(ref inter) = self.interactive {
            inter.validate(&valid_axes_ids, &self.axes)?;
        }

        Ok(())
    }
}
