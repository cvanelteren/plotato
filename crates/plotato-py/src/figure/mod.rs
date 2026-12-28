//! PyO3 `FigureHandle` class wrapping `plotato_core::FigureSpec`.

mod axes_setup;
mod display_list;
pub(crate) mod export_compose;
mod format_guides;
mod helpers;
mod interactive;
mod layers;
mod series_1d;
mod series_2d_3d;
mod specialized_bio;
mod specialized_chem;
mod specialized_geo;
mod specialized_sci;
mod streaming;
#[cfg(test)]
mod tests;

pub use helpers::{
    py_barycentric_to_cartesian, py_cartesian_to_barycentric, py_compute_beeswarm_offsets,
    py_compute_beeswarm_offsets_elliptical, py_compute_curved_quiver, py_compute_dodged_offsets,
    py_compute_dodged_positions, py_compute_sankey_layout, py_squarify_treemap,
};

use helpers::prelude::*;

#[pyclass(name = "FigureHandle")]
#[derive(Debug, Clone)]
pub struct FigureHandle {
    pub spec: FigureSpec,
    pub next_colorbar_id: u64,
    pub next_axes_id_counter: usize,
    /// Next stable legend id (strictly monotonic: ids of removed legends are never reused).
    /// `None` once the `u64` id space is exhausted.
    pub next_legend_id: Option<u64>,
    /// Every legend id this handle has ever held (retired ids may never be reassigned).
    pub seen_legend_ids: std::collections::BTreeSet<u64>,
    /// Next stable legend-entry id (strictly monotonic, shared across legends); `None` once
    /// the `u64` id space is exhausted.
    pub next_legend_entry_id: Option<u64>,
    /// Every entry id each legend (keyed by legend id) has ever held: an entry id retired
    /// from a legend may never be reassigned to a different entry of that legend.
    pub seen_entry_ids_by_legend: std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>>,
    /// Zero-allocation ring-buffer streaming telemetry registry attached to this figure.
    pub streams: plotato_core::StreamRegistry,
    /// Cached layout reused across steady-state streaming frames when bounds are unchanged.
    pub cached_stream_layout: Option<plotato_layout::LayoutResult>,
    /// Number of layout solves performed by streaming frame rendering.
    pub stream_layout_solves: u64,
}

#[pymethods]
impl FigureHandle {
    pub fn set_size_in(&mut self, width_in: f64, height_in: f64) -> PyResult<()> {
        if !width_in.is_finite() || !height_in.is_finite() || width_in <= 0.0 || height_in <= 0.0 {
            return Err(PyValueError::new_err(
                "size_in width and height must be positive and finite",
            ));
        }
        self.spec.size_in = Some((width_in, height_in));
        Ok(())
    }

    pub fn set_dpi(&mut self, dpi: f64) -> PyResult<()> {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        self.spec.dpi = dpi;
        Ok(())
    }

    pub fn set_theme(&mut self, theme_name: &str) -> PyResult<()> {
        let theme = Theme::by_name(theme_name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown theme: {theme_name}")))?;
        self.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        self.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        self.spec.theme = theme;
        Ok(())
    }

    #[pyo3(signature = (title = None))]
    pub fn set_suptitle(&mut self, title: Option<String>) {
        if title.is_none() {
            self.spec.suptitle_color = None;
            self.spec.suptitle_x = None;
            self.spec.suptitle_y = None;
            self.spec.suptitle_ha = None;
            self.spec.suptitle_va = None;
        }
        self.spec.suptitle = title;
    }

    #[pyo3(signature = (color = None, x = None, y = None, ha = None, va = None))]
    pub fn set_suptitle_style(
        &mut self,
        color: Option<String>,
        x: Option<f64>,
        y: Option<f64>,
        ha: Option<String>,
        va: Option<String>,
    ) -> PyResult<()> {
        if let Some(c) = color {
            self.spec.suptitle_color = Some(parse_color_spec(&c, None)?);
        }
        if let Some(xv) = x {
            if !xv.is_finite() {
                return Err(PyValueError::new_err("suptitle x must be finite"));
            }
            self.spec.suptitle_x = Some(xv);
        }
        if let Some(yv) = y {
            if !yv.is_finite() {
                return Err(PyValueError::new_err("suptitle y must be finite"));
            }
            self.spec.suptitle_y = Some(yv);
        }
        if let Some(h) = ha {
            self.spec.suptitle_ha = Some(parse_text_align(&h)?);
        }
        if let Some(v) = va {
            self.spec.suptitle_va = Some(parse_text_valign(&v)?);
        }
        Ok(())
    }

    pub fn set_text_mode(&mut self, mode: &str) -> PyResult<()> {
        let parsed: plotato_core::TextMode = mode
            .parse()
            .map_err(|e: plotato_core::CoreError| PyValueError::new_err(e.to_string()))?;
        self.spec.text_mode = parsed;
        Ok(())
    }

    pub fn get_text_mode(&self) -> String {
        self.spec.text_mode.as_str().to_string()
    }

    #[pyo3(signature = (preamble = None))]
    pub fn set_typst_preamble(&mut self, preamble: Option<String>) {
        self.spec.typst_preamble = preamble.filter(|s| !s.trim().is_empty());
    }

    pub fn get_typst_preamble(&self) -> Option<String> {
        self.spec.typst_preamble.clone()
    }

    pub fn set_align_row_titles(&mut self, align: bool) {
        self.spec.grid.align_row_titles = align;
    }

    pub fn register_colormap(&mut self, name: String, lut: Vec<[u8; 4]>) -> PyResult<()> {
        if name.trim().is_empty() {
            return Err(PyValueError::new_err("colormap name must not be empty"));
        }
        if lut.is_empty() {
            return Err(PyValueError::new_err(
                "colormap LUT must contain at least one RGBA entry",
            ));
        }
        self.spec.custom_colormaps.insert(name, lut);
        Ok(())
    }

    #[pyo3(signature = (share_x_level = None, share_y_level = None))]
    pub fn set_share_levels(&mut self, share_x_level: Option<u8>, share_y_level: Option<u8>) {
        if let Some(v) = share_x_level {
            self.spec.grid.share_x_level = Some(v);
        }
        if let Some(v) = share_y_level {
            self.spec.grid.share_y_level = Some(v);
        }
    }

    #[pyo3(signature = (keep_colormaps = None))]
    pub fn prune_datashade_colormaps(&mut self, keep_colormaps: Option<Vec<String>>) {
        prune_unused_datashade_colormaps_with_protected(
            &mut self.spec,
            keep_colormaps.as_deref().unwrap_or(&[]),
        );
    }

    pub fn axes_count(&self) -> usize {
        self.spec.axes.len()
    }

    pub fn axes_ids(&self) -> Vec<usize> {
        self.spec.axes.iter().map(|a| a.id).collect()
    }

    pub fn next_cycle_color(&self, axes_id: usize) -> PyResult<String> {
        let ax = self.axes_ref(axes_id)?;
        Ok(ax.next_cycle_color(&self.spec.theme).to_hex())
    }

    /// Restore this handle in place (spec and every internal id counter / retired-id set)
    /// from `other`, e.g. a `clone_handle()` taken before a failed export.
    pub fn restore_from_handle(&mut self, other: PyRef<'_, FigureHandle>) {
        *self = other.clone();
    }

    pub fn clone_handle(&self) -> Self {
        self.clone()
    }

    pub fn dpi(&self) -> f64 {
        self.spec.dpi
    }

    pub fn has_suptitle(&self) -> bool {
        self.spec.suptitle.is_some()
    }

    pub fn axes_inversion(&self, axes_id: usize) -> PyResult<(bool, bool)> {
        let ax = self.axes_ref(axes_id)?;
        Ok((ax.config.invert_x, ax.config.invert_y))
    }

    pub fn axes_series_count(&self, axes_id: usize) -> usize {
        self.spec
            .axes
            .iter()
            .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            .map_or(0, |ax| ax.series.len())
    }

    pub fn axes_labels(&self, axes_id: usize) -> (Option<String>, Option<String>) {
        self.spec
            .axes
            .iter()
            .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            .map_or((None, None), |ax| {
                (ax.config.xlabel.clone(), ax.config.ylabel.clone())
            })
    }

    /// Return all axes IDs recursively (top-level axes, twins, panels, insets) in exact DFS order.
    pub fn all_axes_ids(&self) -> Vec<usize> {
        self.spec.all_axes_ids()
    }

    #[pyo3(signature = (share_x = None, share_y = None))]
    pub fn set_share_modes(
        &mut self,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if let Some(sx) = share_x {
            self.spec.grid.share_x = parse_share_mode(sx)?;
        }
        if let Some(sy) = share_y {
            self.spec.grid.share_y = parse_share_mode(sy)?;
        }
        Ok(())
    }
}
