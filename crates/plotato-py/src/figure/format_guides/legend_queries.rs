//! Legend query filters and colorbar/legend inspection and mutation methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

/// Target filter of a [`LegendQuery`].
pub(in crate::figure) enum LegendTargetFilter {
    Any,
    Exact(GuideTarget),
    /// Figure-level legends: `GuideTarget::Figure` or `GuideTarget::GridSpan`.
    FigureOrSpan,
}

/// Locates a legend guide from Python.
///
/// With `legend_id`, only the legend carrying that stable id matches (no fallback, so a
/// removed legend's proxy becomes a no-op instead of retargeting another legend). With
/// `guide_index`, only a matching legend at that exact index matches. Otherwise the last
/// legend matching the target / `loc` filters is used (discovery).
pub(in crate::figure) struct LegendQuery {
    pub legend_id: Option<u64>,
    pub guide_index: Option<usize>,
    pub target: LegendTargetFilter,
    pub loc: Option<plotato_core::LegendLocation>,
}

impl LegendQuery {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::figure) fn parse(
        legend_id: Option<u64>,
        guide_index: Option<usize>,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: Option<&str>,
    ) -> PyResult<Self> {
        let target = match target_kind.map(|k| k.trim().to_ascii_lowercase()) {
            None => LegendTargetFilter::Any,
            Some(k) if matches!(k.as_str(), "figure_or_span" | "figure_any") => {
                LegendTargetFilter::FigureOrSpan
            }
            Some(k) => LegendTargetFilter::Exact(parse_guide_target(
                &k, axes_id, row_start, row_end, col_start, col_end,
            )?),
        };
        let loc = loc.map(parse_legend_location).transpose()?;
        Ok(Self {
            legend_id,
            guide_index,
            target,
            loc,
        })
    }

    pub(in crate::figure) fn matches_filters(&self, guide: &GuideSpec) -> bool {
        match guide {
            GuideSpec::Legend { target, loc, .. } => {
                let target_ok = match &self.target {
                    LegendTargetFilter::Any => true,
                    LegendTargetFilter::Exact(t) => t == target,
                    LegendTargetFilter::FigureOrSpan => {
                        matches!(target, GuideTarget::Figure | GuideTarget::GridSpan { .. })
                    }
                };
                target_ok && self.loc.is_none_or(|l| l == *loc)
            }
            _ => false,
        }
    }
}

impl FigureHandle {
    /// Index of the legend guide addressed by `q` (see [`LegendQuery`]).
    pub(in crate::figure) fn find_legend_guide(&self, q: &LegendQuery) -> Option<usize> {
        if let Some(want) = q.legend_id {
            return self
                .spec
                .guides
                .iter()
                .position(|g| matches!(g, GuideSpec::Legend { id: Some(id), .. } if *id == want));
        }
        if let Some(gi) = q.guide_index {
            return self
                .spec
                .guides
                .get(gi)
                .is_some_and(|g| q.matches_filters(g))
                .then_some(gi);
        }
        self.spec.guides.iter().rposition(|g| q.matches_filters(g))
    }

    pub(in crate::figure) fn impl_legend_text_info(
        &self,
        py: Python<'_>,
        q: &LegendQuery,
    ) -> PyResult<Option<Py<PyAny>>> {
        let Some(gi) = self.find_legend_guide(q) else {
            return Ok(None);
        };
        let GuideSpec::Legend {
            entries,
            title,
            alphabetize,
            reverse,
            label_color,
            title_color,
            id,
            ..
        } = &self.spec.guides[gi]
        else {
            return Ok(None);
        };
        let order = plotato_core::legend_display_order(entries, *alphabetize, *reverse);
        let labels = PyList::empty(py);
        let text_colors = PyList::empty(py);
        let entry_colors = PyList::empty(py);
        let entry_mfcs = PyList::empty(py);
        let entry_edgecolors = PyList::empty(py);
        let entry_kinds = PyList::empty(py);
        let entry_ids = PyList::empty(py);
        let entry_sources = PyList::empty(py);
        for &i in &order {
            let e = &entries[i];
            entry_ids.append(e.entry_id)?;
            entry_sources.append(e.source.clone())?;
            labels.append(&e.label)?;
            text_colors.append(e.text_color.map(|c| c.to_hex()))?;
            entry_colors.append(e.color.to_hex())?;
            entry_mfcs.append(e.markerfacecolor.map(|c| c.to_hex()))?;
            entry_edgecolors.append(e.edgecolor.map(|c| c.to_hex()))?;
            entry_kinds.append(match &e.kind {
                plotato_core::LegendSwatchKind::Line { .. } => "line",
                plotato_core::LegendSwatchKind::Marker { .. } => "marker",
                plotato_core::LegendSwatchKind::Patch => "patch",
                plotato_core::LegendSwatchKind::Tuple(_) => "tuple",
            })?;
        }
        let out = PyDict::new(py);
        out.set_item("guide_index", gi)?;
        out.set_item("legend_id", *id)?;
        out.set_item("labels", labels)?;
        out.set_item("order", order)?;
        out.set_item("title", title.clone())?;
        out.set_item("label_color", label_color.map(|c| c.to_hex()))?;
        out.set_item("title_color", title_color.map(|c| c.to_hex()))?;
        out.set_item("text_colors", text_colors)?;
        out.set_item("entry_colors", entry_colors)?;
        out.set_item("entry_markerfacecolors", entry_mfcs)?;
        out.set_item("entry_edgecolors", entry_edgecolors)?;
        out.set_item("entry_kinds", entry_kinds)?;
        out.set_item("entry_ids", entry_ids)?;
        out.set_item("entry_sources", entry_sources)?;
        Ok(Some(out.into_any().unbind()))
    }

    pub(in crate::figure) fn impl_set_legend_text_color(
        &mut self,
        color: &str,
        q: &LegendQuery,
        item_index: Option<usize>,
        entry_id: Option<u64>,
        is_title: bool,
    ) -> PyResult<bool> {
        let col = parse_color_spec(color, Some(&self.spec.theme.cycle))?;
        let Some(gi) = self.find_legend_guide(q) else {
            return Ok(false);
        };
        let GuideSpec::Legend {
            entries,
            alphabetize,
            reverse,
            label_color,
            title_color,
            ..
        } = &mut self.spec.guides[gi]
        else {
            return Ok(false);
        };
        if is_title {
            *title_color = Some(col);
            return Ok(true);
        }
        if let Some(want) = entry_id {
            let Some(e) = entries.iter_mut().find(|e| e.entry_id == Some(want)) else {
                return Ok(false);
            };
            e.text_color = Some(col);
            return Ok(true);
        }
        match item_index {
            Some(disp_idx) => {
                let order = plotato_core::legend_display_order(entries, *alphabetize, *reverse);
                let Some(&orig_idx) = order.get(disp_idx) else {
                    return Err(PyIndexError::new_err(format!(
                        "legend item index {disp_idx} out of range for {} entries",
                        order.len()
                    )));
                };
                entries[orig_idx].text_color = Some(col);
            }
            None => *label_color = Some(col),
        }
        Ok(true)
    }
}
#[pymethods]
impl FigureHandle {
    /// Remove the legend with stable id `legend_id`; returns `False` if it no longer exists.
    pub fn remove_legend(&mut self, legend_id: u64) -> bool {
        let before = self.spec.guides.len();
        self.spec
            .guides
            .retain(|g| !matches!(g, GuideSpec::Legend { id: Some(id), .. } if *id == legend_id));
        self.spec.guides.len() != before
    }

    /// Remove all figure-level (`Figure` / grid-span) legends; returns how many were removed.
    pub fn remove_figure_legends(&mut self) -> usize {
        let before = self.spec.guides.len();
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Legend {
                    target: GuideTarget::Figure | GuideTarget::GridSpan { .. },
                    ..
                }
            )
        });
        before - self.spec.guides.len()
    }

    /// Stable id of the most recently added legend still present (`None` if no legend).
    pub fn last_legend_id(&self) -> Option<u64> {
        self.spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend { id, .. } => *id,
                _ => None,
            })
            .max()
    }

    pub fn clear_figure_annotations(&mut self) {
        self.spec.annotations.clear();
    }

    pub fn last_colorbar_id(&self) -> Option<u64> {
        self.spec.guides.iter().rev().find_map(|g| match g {
            GuideSpec::Colorbar { id, .. } => *id,
            _ => None,
        })
    }

    pub fn next_colorbar_id(&self) -> u64 {
        self.next_colorbar_id
    }

    pub fn set_next_colorbar_id(&mut self, min_next: u64) {
        if min_next > self.next_colorbar_id {
            self.next_colorbar_id = min_next;
        }
    }

    pub fn colorbar_count(&self) -> usize {
        self.spec
            .guides
            .iter()
            .filter(|g| matches!(g, GuideSpec::Colorbar { .. }))
            .count()
    }

    /// Text-color metadata for a legend guide (display-ordered labels and color overrides).
    ///
    /// Locates the legend by `guide_index` when it names a matching legend, otherwise the last
    /// legend matching the optional target / `loc` filters. Returns `None` when none matches.
    #[pyo3(signature = (
        guide_index = None,
        target_kind = None,
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = None,
        legend_id = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn legend_text_info(
        &self,
        py: Python<'_>,
        guide_index: Option<usize>,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: Option<&str>,
        legend_id: Option<u64>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let q = LegendQuery::parse(
            legend_id,
            guide_index,
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
            loc,
        )?;
        self.impl_legend_text_info(py, &q)
    }

    /// Set a legend text color: the title (`is_title`), a single entry by stable `entry_id`
    /// or by display index (`item_index`), or the legend-wide label color. Returns `False`
    /// if no legend (or no entry with `entry_id`) matched.
    #[pyo3(signature = (
        color,
        guide_index = None,
        target_kind = None,
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = None,
        item_index = None,
        is_title = false,
        legend_id = None,
        entry_id = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_legend_text_color(
        &mut self,
        color: &str,
        guide_index: Option<usize>,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: Option<&str>,
        item_index: Option<usize>,
        is_title: bool,
        legend_id: Option<u64>,
        entry_id: Option<u64>,
    ) -> PyResult<bool> {
        let q = LegendQuery::parse(
            legend_id,
            guide_index,
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
            loc,
        )?;
        self.impl_set_legend_text_color(color, &q, item_index, entry_id, is_title)
    }

    /// Stable ids of the legends on `axes_id` at `loc` (same matching as
    /// `remove_axes_legend_at`), in guide order.
    pub fn axes_legend_ids_at(&self, axes_id: usize, loc: &str) -> Vec<u64> {
        let Ok(want_loc) = parse_legend_location(loc) else {
            return Vec::new();
        };
        self.spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    loc,
                    id: Some(lid),
                    ..
                } if *id == axes_id && *loc == want_loc => Some(*lid),
                _ => None,
            })
            .collect()
    }

    /// Stable ids of every legend matching the optional target filter (`target_kind` as in
    /// `legend_text_info`, including `"figure_or_span"`), in guide order.
    #[pyo3(signature = (target_kind = None, axes_id = None))]
    pub fn legend_ids(
        &self,
        target_kind: Option<&str>,
        axes_id: Option<usize>,
    ) -> PyResult<Vec<u64>> {
        let q = LegendQuery::parse(
            None,
            None,
            target_kind,
            axes_id,
            None,
            None,
            None,
            None,
            None,
        )?;
        Ok(self
            .spec
            .guides
            .iter()
            .filter(|g| q.matches_filters(g))
            .filter_map(|g| match g {
                GuideSpec::Legend { id, .. } => *id,
                _ => None,
            })
            .collect())
    }
}
