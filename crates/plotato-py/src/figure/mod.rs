//! PyO3 `FigureHandle` class wrapping `plotato_core::FigureSpec`.

mod axes_setup;
pub(crate) mod export_compose;
mod format_guides;
mod helpers;
mod series_1d;
mod series_2d_3d;
mod specialized_geo;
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
    #[new]
    #[pyo3(signature = (
        nrows = 1,
        ncols = 1,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nrows: usize,
        ncols: usize,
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
    ) -> PyResult<Self> {
        Self::impl_new(
            nrows,
            ncols,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (
        nrows = 1,
        ncols = 1,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn subplots(
        nrows: usize,
        ncols: usize,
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
    ) -> PyResult<Self> {
        Self::impl_subplots(
            nrows,
            ncols,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (
        nrows,
        ncols,
        cells,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_mosaic(
        nrows: usize,
        ncols: usize,
        cells: Vec<(usize, usize, usize, usize)>,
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
    ) -> PyResult<Self> {
        Self::impl_from_mosaic(
            nrows,
            ncols,
            cells,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )
    }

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

    pub fn set_theme_override(&mut self, overrides: &Bound<'_, PyAny>) -> PyResult<()> {
        self.impl_set_theme_override(overrides)
    }

    #[pyo3(signature = (
        wspace_pt = None,
        hspace_pt = None,
        left_pad_pt = None,
        right_pad_pt = None,
        top_pad_pt = None,
        bottom_pad_pt = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None,
        align_labels = None,
        clear_wspace = false,
        clear_hspace = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_grid_spacing(
        &mut self,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        left_pad_pt: Option<f64>,
        right_pad_pt: Option<f64>,
        top_pad_pt: Option<f64>,
        bottom_pad_pt: Option<f64>,
        outer_pad_pt: Option<f64>,
        inner_pad_pt: Option<f64>,
        panel_pad_pt: Option<f64>,
        align_labels: Option<bool>,
        clear_wspace: bool,
        clear_hspace: bool,
    ) -> PyResult<()> {
        self.impl_set_grid_spacing(
            wspace_pt,
            hspace_pt,
            left_pad_pt,
            right_pad_pt,
            top_pad_pt,
            bottom_pad_pt,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
            align_labels,
            clear_wspace,
            clear_hspace,
        )
    }

    #[pyo3(signature = (left = None, right = None, top = None, bottom = None))]
    pub fn set_grid_super_labels(
        &mut self,
        left: Option<Vec<String>>,
        right: Option<Vec<String>>,
        top: Option<Vec<String>>,
        bottom: Option<Vec<String>>,
    ) {
        self.impl_set_grid_super_labels(left, right, top, bottom)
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

    #[pyo3(signature = (style = Some("a".to_string()), loc = None))]
    pub fn set_abc(&mut self, style: Option<String>, loc: Option<&str>) -> PyResult<()> {
        self.impl_set_abc(style, loc)
    }

    #[pyo3(signature = (axes_id, elev = None, azim = None, distance = None, fov = None, orthographic = None))]
    pub fn set_axes_projection_3d(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        fov: Option<f64>,
        orthographic: Option<bool>,
    ) -> PyResult<()> {
        self.impl_set_axes_projection_3d(axes_id, elev, azim, distance, fov, orthographic)
    }

    #[pyo3(signature = (axes_id, elev = None, azim = None, distance = None, fov = None, orthographic = None))]
    pub fn set_camera3d(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        fov: Option<f64>,
        orthographic: Option<bool>,
    ) -> PyResult<()> {
        self.impl_set_camera3d(axes_id, elev, azim, distance, fov, orthographic)
    }

    pub fn set_axes_projection_polar(&mut self, axes_id: usize) -> PyResult<()> {
        self.impl_set_axes_projection_polar(axes_id)
    }

    #[pyo3(signature = (
        axes_id,
        theta0_deg = None,
        theta_dir = None,
        thetalim = None,
        r0 = None,
        r_label_pos_deg = None,
        show_r_border = None,
        r_scale_log = None,
        theta_step_deg = None,
        theta_label = None,
        r_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_polar(
        &mut self,
        axes_id: usize,
        theta0_deg: Option<f64>,
        theta_dir: Option<f64>,
        thetalim: Option<(f64, f64)>,
        r0: Option<f64>,
        r_label_pos_deg: Option<f64>,
        show_r_border: Option<bool>,
        r_scale_log: Option<bool>,
        theta_step_deg: Option<f64>,
        theta_label: Option<String>,
        r_label: Option<String>,
    ) -> PyResult<()> {
        self.impl_configure_polar(
            axes_id,
            theta0_deg,
            theta_dir,
            thetalim,
            r0,
            r_label_pos_deg,
            show_r_border,
            r_scale_log,
            theta_step_deg,
            theta_label,
            r_label,
        )
    }

    #[pyo3(signature = (
        axes_id,
        projection = "robinson",
        center_lon = None,
        center_lat = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None,
        std_parallels = None,
        satellite_height = None,
        lonlim = None,
        latlim = None,
        boundinglat = None,
        lon_step = None,
        lat_step = None,
        show_labels = None,
        show_lon_labels = None,
        show_lat_labels = None,
        dms = None,
        show_lakes = None,
        round_boundary = None,
        show_minor_graticules = None,
        coast_color = None,
        border_color = None,
        river_color = None,
        lake_color = None,
        show_innerborders = None,
        innerborders_color = None,
        pole_lon = None,
        pole_lat = None,
        central_rotated_lon = None,
        zone = None,
        southern = None,
        std_parallel = None,
        azimuth_deg = None,
        lon1 = None,
        lat1 = None,
        lon2 = None,
        lat2 = None,
        lon_label_sides = None,
        lat_label_sides = None,
        rotate_labels = None,
        lon_lines = None,
        lat_lines = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_geo(
        &mut self,
        axes_id: usize,
        projection: &str,
        center_lon: Option<f64>,
        center_lat: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
        std_parallels: Option<(f64, f64)>,
        satellite_height: Option<f64>,
        lonlim: Option<(f64, f64)>,
        latlim: Option<(f64, f64)>,
        boundinglat: Option<f64>,
        lon_step: Option<f64>,
        lat_step: Option<f64>,
        show_labels: Option<bool>,
        show_lon_labels: Option<bool>,
        show_lat_labels: Option<bool>,
        dms: Option<bool>,
        show_lakes: Option<bool>,
        round_boundary: Option<bool>,
        show_minor_graticules: Option<bool>,
        coast_color: Option<&str>,
        border_color: Option<&str>,
        river_color: Option<&str>,
        lake_color: Option<&str>,
        show_innerborders: Option<bool>,
        innerborders_color: Option<&str>,
        pole_lon: Option<f64>,
        pole_lat: Option<f64>,
        central_rotated_lon: Option<f64>,
        zone: Option<u8>,
        southern: Option<bool>,
        std_parallel: Option<f64>,
        azimuth_deg: Option<f64>,
        lon1: Option<f64>,
        lat1: Option<f64>,
        lon2: Option<f64>,
        lat2: Option<f64>,
        lon_label_sides: Option<&str>,
        lat_label_sides: Option<&str>,
        rotate_labels: Option<bool>,
        lon_lines: Option<Vec<f64>>,
        lat_lines: Option<Vec<f64>>,
    ) -> PyResult<()> {
        self.impl_set_axes_projection_geo(
            axes_id,
            projection,
            center_lon,
            center_lat,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
            std_parallels,
            satellite_height,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
            pole_lon,
            pole_lat,
            central_rotated_lon,
            zone,
            southern,
            std_parallel,
            azimuth_deg,
            lon1,
            lat1,
            lon2,
            lat2,
            lon_label_sides,
            lat_label_sides,
            rotate_labels,
            lon_lines,
            lat_lines,
        )
    }

    #[pyo3(signature = (
        axes_id,
        center_lon = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None,
        lonlim = None,
        latlim = None,
        boundinglat = None,
        lon_step = None,
        lat_step = None,
        show_labels = None,
        show_lon_labels = None,
        show_lat_labels = None,
        dms = None,
        show_lakes = None,
        round_boundary = None,
        show_minor_graticules = None,
        coast_color = None,
        border_color = None,
        river_color = None,
        lake_color = None,
        innerborders = None,
        show_innerborders = None,
        innerborders_color = None,
        basemap = None,
        lon_label_sides = None,
        lat_label_sides = None,
        rotate_labels = None,
        lon_lines = None,
        lat_lines = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_geo(
        &mut self,
        axes_id: usize,
        center_lon: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
        lonlim: Option<(f64, f64)>,
        latlim: Option<(f64, f64)>,
        boundinglat: Option<f64>,
        lon_step: Option<f64>,
        lat_step: Option<f64>,
        show_labels: Option<bool>,
        show_lon_labels: Option<bool>,
        show_lat_labels: Option<bool>,
        dms: Option<bool>,
        show_lakes: Option<bool>,
        round_boundary: Option<bool>,
        show_minor_graticules: Option<bool>,
        coast_color: Option<&str>,
        border_color: Option<&str>,
        river_color: Option<&str>,
        lake_color: Option<&str>,
        innerborders: Option<bool>,
        show_innerborders: Option<bool>,
        innerborders_color: Option<&str>,
        basemap: Option<&str>,
        lon_label_sides: Option<&str>,
        lat_label_sides: Option<&str>,
        rotate_labels: Option<bool>,
        lon_lines: Option<Vec<f64>>,
        lat_lines: Option<Vec<f64>>,
    ) -> PyResult<()> {
        self.impl_configure_geo(
            axes_id,
            center_lon,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            innerborders,
            show_innerborders,
            innerborders_color,
            basemap,
            lon_label_sides,
            lat_label_sides,
            rotate_labels,
            lon_lines,
            lat_lines,
        )
    }

    #[pyo3(signature = (
        axes_id,
        elev = None,
        azim = None,
        distance = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_globe(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
    ) -> PyResult<()> {
        self.impl_set_axes_projection_globe(
            axes_id,
            elev,
            azim,
            distance,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
        )
    }

    #[pyo3(signature = (
        axes_id,
        quadrant = 1,
        std_max = None,
        ref_std = None,
        show_rmsd = true,
        corr_ticks = None,
        theta_unit = None,
        corr_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_taylor(
        &mut self,
        axes_id: usize,
        quadrant: u8,
        std_max: Option<f64>,
        ref_std: Option<f64>,
        show_rmsd: bool,
        corr_ticks: Option<Vec<f64>>,
        theta_unit: Option<String>,
        corr_label: Option<String>,
    ) -> PyResult<()> {
        self.impl_set_axes_projection_taylor(
            axes_id, quadrant, std_max, ref_std, show_rmsd, corr_ticks, theta_unit, corr_label,
        )
    }

    #[pyo3(signature = (
        axes_id,
        quadrant = None,
        ref_std = None,
        show_rmsd = None,
        std_max = None,
        corr_ticks = None,
        theta_unit = None,
        corr_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_taylor(
        &mut self,
        axes_id: usize,
        quadrant: Option<u8>,
        ref_std: Option<f64>,
        show_rmsd: Option<bool>,
        std_max: Option<f64>,
        corr_ticks: Option<Vec<f64>>,
        theta_unit: Option<String>,
        corr_label: Option<String>,
    ) -> PyResult<()> {
        self.impl_configure_taylor(
            axes_id, quadrant, ref_std, show_rmsd, std_max, corr_ticks, theta_unit, corr_label,
        )
    }

    #[pyo3(signature = (
        axes_id,
        projection = "TAN",
        crpix = (128.0, 128.0),
        crval = (180.0, 30.0),
        cd = ((-0.01, 0.0), (0.0, 0.01)),
        frame = "ICRS",
        show_grid = true,
        grid_color = None,
        grid_alpha = 0.45,
        sip_a = None,
        sip_b = None,
        sip_ap = None,
        sip_bp = None,
        grid_linestyle = None,
        grid_linewidth = None,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_wcs_projection(
        &mut self,
        axes_id: usize,
        projection: &str,
        crpix: (f64, f64),
        crval: (f64, f64),
        cd: ((f64, f64), (f64, f64)),
        frame: &str,
        show_grid: bool,
        grid_color: Option<&str>,
        grid_alpha: f32,
        sip_a: Option<Vec<Vec<f64>>>,
        sip_b: Option<Vec<Vec<f64>>>,
        sip_ap: Option<Vec<Vec<f64>>>,
        sip_bp: Option<Vec<Vec<f64>>>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
    ) -> PyResult<()> {
        self.impl_set_wcs_projection(
            axes_id,
            projection,
            crpix,
            crval,
            cd,
            frame,
            show_grid,
            grid_color,
            grid_alpha,
            sip_a,
            sip_b,
            sip_ap,
            sip_bp,
            grid_linestyle,
            grid_linewidth,
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon,
            formatter_lat,
        )
    }

    #[pyo3(signature = (
        axes_id,
        show_grid = None,
        grid_color = None,
        grid_alpha = None,
        grid_linestyle = None,
        grid_linewidth = None,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None,
        ticklabel_visible_lon = None,
        ticklabel_visible_lat = None,
        tick_values_lon_deg = None,
        tick_values_lat_deg = None,
        ticklabel_position_lon = None,
        ticklabel_position_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_wcs(
        &mut self,
        axes_id: usize,
        show_grid: Option<bool>,
        grid_color: Option<&str>,
        grid_alpha: Option<f32>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
        ticklabel_visible_lon: Option<bool>,
        ticklabel_visible_lat: Option<bool>,
        tick_values_lon_deg: Option<Vec<f64>>,
        tick_values_lat_deg: Option<Vec<f64>>,
        ticklabel_position_lon: Option<String>,
        ticklabel_position_lat: Option<String>,
    ) -> PyResult<()> {
        self.impl_configure_wcs(
            axes_id,
            show_grid,
            grid_color,
            grid_alpha,
            grid_linestyle,
            grid_linewidth,
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon,
            formatter_lat,
            ticklabel_visible_lon,
            ticklabel_visible_lat,
            tick_values_lon_deg,
            tick_values_lat_deg,
            ticklabel_position_lon,
            ticklabel_position_lat,
        )
    }

    #[pyo3(signature = (
        axes_id,
        frame,
        show_grid = true,
        grid_color = None,
        grid_alpha = 0.65,
        grid_linestyle = ":",
        grid_linewidth = 0.6,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None,
        show_top_ticks = true,
        show_right_ticks = true,
        label_lon = None,
        label_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_wcs_overlay(
        &mut self,
        axes_id: usize,
        frame: &str,
        show_grid: bool,
        grid_color: Option<&str>,
        grid_alpha: f32,
        grid_linestyle: &str,
        grid_linewidth: f64,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
        show_top_ticks: bool,
        show_right_ticks: bool,
        label_lon: Option<String>,
        label_lat: Option<String>,
    ) -> PyResult<usize> {
        self.impl_add_wcs_overlay(
            axes_id,
            frame,
            show_grid,
            grid_color,
            grid_alpha,
            grid_linestyle,
            grid_linewidth,
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon,
            formatter_lat,
            show_top_ticks,
            show_right_ticks,
            label_lon,
            label_lat,
        )
    }

    #[pyo3(signature = (
        axes_id,
        overlay_idx,
        frame = None,
        show_grid = None,
        grid_color = None,
        grid_alpha = None,
        grid_linestyle = None,
        grid_linewidth = None,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None,
        show_top_ticks = None,
        show_right_ticks = None,
        label_lon = None,
        label_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_wcs_overlay(
        &mut self,
        axes_id: usize,
        overlay_idx: usize,
        frame: Option<&str>,
        show_grid: Option<bool>,
        grid_color: Option<&str>,
        grid_alpha: Option<f32>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
        show_top_ticks: Option<bool>,
        show_right_ticks: Option<bool>,
        label_lon: Option<String>,
        label_lat: Option<String>,
    ) -> PyResult<()> {
        self.impl_configure_wcs_overlay(
            axes_id,
            overlay_idx,
            frame,
            show_grid,
            grid_color,
            grid_alpha,
            grid_linestyle,
            grid_linewidth,
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon,
            formatter_lat,
            show_top_ticks,
            show_right_ticks,
            label_lon,
            label_lat,
        )
    }

    #[pyo3(signature = (
        axes_id,
        major_deg,
        minor_deg,
        pa_deg = 0.0,
        corner = "bottom left",
        facecolor = None,
        edgecolor = None,
        frame = true,
        pad_frac = 0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_wcs_beam(
        &mut self,
        axes_id: usize,
        major_deg: f64,
        minor_deg: f64,
        pa_deg: f64,
        corner: &str,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        frame: bool,
        pad_frac: f64,
    ) -> PyResult<()> {
        self.impl_set_wcs_beam(
            axes_id, major_deg, minor_deg, pa_deg, corner, facecolor, edgecolor, frame, pad_frac,
        )
    }

    #[pyo3(signature = (
        axes_id,
        length_deg,
        label = None,
        corner = "bottom right",
        color = None,
        linewidth = 1.8,
        frame = true,
        pad_frac = 0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_wcs_scalebar(
        &mut self,
        axes_id: usize,
        length_deg: f64,
        label: Option<String>,
        corner: &str,
        color: Option<&str>,
        linewidth: f64,
        frame: bool,
        pad_frac: f64,
    ) -> PyResult<()> {
        self.impl_set_wcs_scalebar(
            axes_id, length_deg, label, corner, color, linewidth, frame, pad_frac,
        )
    }

    /// Convert pixel `(px, py)` to sky `(ra_deg, dec_deg)` using the axes' native Rust WCS.
    pub fn wcs_pixel_to_world(
        &self,
        axes_id: usize,
        px: f64,
        py: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        self.impl_wcs_pixel_to_world(axes_id, px, py)
    }

    /// Convert sky `(ra_deg, dec_deg)` to pixel `(px, py)` using the axes' native Rust WCS.
    pub fn wcs_world_to_pixel(
        &self,
        axes_id: usize,
        ra: f64,
        dec: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        self.impl_wcs_world_to_pixel(axes_id, ra, dec)
    }

    /// Vectorized WCS transform from sky `(lon_deg, lat_deg)` arrays to `(px, py)` NumPy arrays.
    /// Out-of-domain coordinates produce `NaN`.
    #[pyo3(signature = (axes_id, lon, lat, frame = None))]
    pub fn wcs_world_to_pixel_batch<'py>(
        &self,
        py: Python<'py>,
        axes_id: usize,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        frame: Option<&str>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        self.impl_wcs_world_to_pixel_batch(py, axes_id, lon, lat, frame)
    }

    /// Vectorized WCS transform from pixel `(px, py)` arrays to `(lon_deg, lat_deg)` NumPy arrays.
    /// Out-of-domain coordinates produce `NaN`.
    #[pyo3(signature = (axes_id, px, py, frame = None))]
    pub fn wcs_pixel_to_world_batch<'py>(
        &self,
        py_ctx: Python<'py>,
        axes_id: usize,
        px: PyReadonlyArray1<'py, f64>,
        py: PyReadonlyArray1<'py, f64>,
        frame: Option<&str>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        self.impl_wcs_pixel_to_world_batch(py_ctx, axes_id, px, py, frame)
    }

    #[pyo3(signature = (axes_id, allow_multiple = None))]
    pub fn create_twin_x(
        &mut self,
        axes_id: usize,
        allow_multiple: Option<bool>,
    ) -> PyResult<usize> {
        self.impl_create_twin_x(axes_id, allow_multiple)
    }

    #[pyo3(signature = (axes_id, allow_multiple = None))]
    pub fn create_twin_y(
        &mut self,
        axes_id: usize,
        allow_multiple: Option<bool>,
    ) -> PyResult<usize> {
        self.impl_create_twin_y(axes_id, allow_multiple)
    }

    #[pyo3(signature = (axes_id, side, axes_frac = None, outward_pt = None))]
    pub fn set_spine_offset(
        &mut self,
        axes_id: usize,
        side: &str,
        axes_frac: Option<f64>,
        outward_pt: Option<f64>,
    ) -> PyResult<()> {
        self.impl_set_spine_offset(axes_id, side, axes_frac, outward_pt)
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
        self.impl_create_panel(axes_id, side, width_in, pad_pt, share)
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
        self.impl_create_inset(
            axes_id,
            bounds,
            indicate_zoom,
            indicator_color,
            indicator_linewidth,
            indicator_facecolor,
            indicator_dashed,
            bounds_in_figure,
            is_figure_artist_overlay,
            is_positioned_axes,
        )
    }

    pub fn reparent_figure_insets(
        &mut self,
        from_axes_id: usize,
        to_axes_id: usize,
    ) -> PyResult<Vec<usize>> {
        self.impl_reparent_figure_insets(from_axes_id, to_axes_id)
    }

    pub fn create_hidden_backing_host(&mut self) -> usize {
        self.impl_create_hidden_backing_host()
    }

    pub fn clear_figure_annotations(&mut self) {
        self.spec.annotations.clear();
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
        self.impl_add_secondary_axis(axes_id, side, tick_values, tick_labels, label)
    }

    pub fn inset_descendant_ids(&self, axes_id: usize) -> PyResult<Vec<usize>> {
        self.impl_inset_descendant_ids(axes_id)
    }

    pub fn descendant_ids(&self, axes_id: usize) -> PyResult<Vec<usize>> {
        self.impl_descendant_ids(axes_id)
    }

    #[pyo3(signature = (axes_id, keep_colormaps = None, clear_figure_insets = false))]
    pub fn clear_axes(
        &mut self,
        axes_id: usize,
        keep_colormaps: Option<Vec<String>>,
        clear_figure_insets: bool,
    ) -> PyResult<()> {
        self.impl_clear_axes(axes_id, keep_colormaps, clear_figure_insets)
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

    #[pyo3(signature = (
        axes_id,
        ltitle = None,
        rtitle = None,
        ultitle = None,
        uctitle = None,
        urtitle = None,
        lltitle = None,
        lctitle = None,
        lrtitle = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_extra_titles(
        &mut self,
        axes_id: usize,
        ltitle: Option<String>,
        rtitle: Option<String>,
        ultitle: Option<String>,
        uctitle: Option<String>,
        urtitle: Option<String>,
        lltitle: Option<String>,
        lctitle: Option<String>,
        lrtitle: Option<String>,
    ) -> PyResult<()> {
        self.impl_set_axes_extra_titles(
            axes_id, ltitle, rtitle, ultitle, uctitle, urtitle, lltitle, lctitle, lrtitle,
        )
    }

    #[pyo3(signature = (
        axes_id,
        clear_facecolor = false,
        clear_xticks = false,
        clear_yticks = false,
        clear_grid = false,
        clear_minor_ticks = false
    ))]
    pub fn clear_axes_overrides(
        &mut self,
        axes_id: usize,
        clear_facecolor: bool,
        clear_xticks: bool,
        clear_yticks: bool,
        clear_grid: bool,
        clear_minor_ticks: bool,
    ) -> PyResult<()> {
        self.impl_clear_axes_overrides(
            axes_id,
            clear_facecolor,
            clear_xticks,
            clear_yticks,
            clear_grid,
            clear_minor_ticks,
        )
    }

    #[pyo3(signature = (axes_id, axis_on = None, frame_on = None, internal_backing_canvas = None))]
    pub fn set_axes_visibility(
        &mut self,
        axes_id: usize,
        axis_on: Option<bool>,
        frame_on: Option<bool>,
        internal_backing_canvas: Option<bool>,
    ) -> PyResult<()> {
        self.impl_set_axes_visibility(axes_id, axis_on, frame_on, internal_backing_canvas)
    }

    pub fn set_axes_axisbelow(&mut self, axes_id: usize, mode: &str) -> PyResult<()> {
        self.impl_set_axes_axisbelow(axes_id, mode)
    }

    #[pyo3(signature = (
        axes_id,
        title = None,
        title_align = None,
        xlabel = None,
        ylabel = None,
        zlabel = None,
        xlim = None,
        ylim = None,
        zlim = None,
        xscale = None,
        yscale = None,
        zscale = None,
        invert_x = None,
        invert_y = None,
        aspect = None,
        grid_x = None,
        grid_y = None,
        minor_ticks_x = None,
        minor_ticks_y = None,
        spines = None,
        xticks = None,
        yticks = None,
        xticklabels = None,
        yticklabels = None,
        tick_rotation_x = None,
        facecolor = None,
        margin_x = None,
        margin_y = None,
        cycle = None,
        color_norm = None,
        hatch = None,
        grid_minor_x = None,
        grid_minor_y = None,
        tick_rotation_y = None,
        x_tick_loc = None,
        y_tick_loc = None,
        tick_dir_x = None,
        tick_dir_y = None,
        x_bounds = None,
        y_bounds = None,
        x_spine_loc = None,
        y_spine_loc = None,
        xlabel_size = None,
        ylabel_size = None,
        xlabel_color = None,
        ylabel_color = None,
        xlabel_pos = None,
        ylabel_pos = None,
        tick_label_size_x = None,
        tick_label_size_y = None,
        abc = None,
        abcloc = None,
        x_locator = None,
        y_locator = None,
        x_formatter = None,
        y_formatter = None,
        x_color = None,
        y_color = None,
        xtick_len_pt = None,
        ytick_len_pt = None,
        xtick_width_pt = None,
        ytick_width_pt = None,
        title_pad_pt = None,
        title_above = None,
        title_border = None,
        title_bbox = None,
        abc_border = None,
        abc_bbox = None,
        x_spine_bounds = None,
        y_spine_bounds = None,
        inbounds = None,
        xtick_minor_len_pt = None,
        ytick_minor_len_pt = None,
        xtick_loc = None,
        ytick_loc = None,
        xtick_label_loc = None,
        ytick_label_loc = None,
        tick_label_weight_x = None,
        tick_label_weight_y = None,
        grid_linestyle = None,
        grid_linewidth = None,
        grid_alpha = None,
        title_weight = None,
        title_color = None,
        label_pad_x = None,
        label_pad_y = None,
        abc_size = None,
        abc_color = None,
        spine_linewidth = None,
        spine_lw_bottom = None,
        spine_lw_top = None,
        spine_lw_left = None,
        spine_lw_right = None,
        grid_linestyle_x = None,
        grid_linestyle_y = None,
        grid_linewidth_x = None,
        grid_linewidth_y = None,
        grid_alpha_x = None,
        grid_alpha_y = None,
        grid_color_x = None,
        grid_color_y = None,
        xlabel_rotation = None,
        ylabel_rotation = None,
        spine_color_bottom = None,
        spine_color_top = None,
        spine_color_left = None,
        spine_color_right = None,
        tick_color_x = None,
        tick_color_y = None,
        tick_minor_color_x = None,
        tick_minor_color_y = None,
        tick_label_color_x = None,
        tick_label_color_y = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn format_axes(
        &mut self,
        axes_id: usize,
        title: Option<String>,
        title_align: Option<&str>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zlabel: Option<String>,
        xlim: Option<(f64, f64)>,
        ylim: Option<(f64, f64)>,
        zlim: Option<(f64, f64)>,
        xscale: Option<&Bound<'_, PyAny>>,
        yscale: Option<&Bound<'_, PyAny>>,
        zscale: Option<&Bound<'_, PyAny>>,
        invert_x: Option<bool>,
        invert_y: Option<bool>,
        aspect: Option<&Bound<'_, PyAny>>,
        grid_x: Option<bool>,
        grid_y: Option<bool>,
        minor_ticks_x: Option<bool>,
        minor_ticks_y: Option<bool>,
        spines: Option<&Bound<'_, PyAny>>,
        xticks: Option<&Bound<'_, PyAny>>,
        yticks: Option<&Bound<'_, PyAny>>,
        xticklabels: Option<Vec<String>>,
        yticklabels: Option<Vec<String>>,
        tick_rotation_x: Option<f64>,
        facecolor: Option<&str>,
        margin_x: Option<f64>,
        margin_y: Option<f64>,
        cycle: Option<&Bound<'_, PyAny>>,
        color_norm: Option<&Bound<'_, PyAny>>,
        hatch: Option<&str>,
        grid_minor_x: Option<bool>,
        grid_minor_y: Option<bool>,
        tick_rotation_y: Option<f64>,
        x_tick_loc: Option<&str>,
        y_tick_loc: Option<&str>,
        tick_dir_x: Option<&str>,
        tick_dir_y: Option<&str>,
        x_bounds: Option<(f64, f64)>,
        y_bounds: Option<(f64, f64)>,
        x_spine_loc: Option<String>,
        y_spine_loc: Option<String>,
        xlabel_size: Option<f64>,
        ylabel_size: Option<f64>,
        xlabel_color: Option<&str>,
        ylabel_color: Option<&str>,
        xlabel_pos: Option<f64>,
        ylabel_pos: Option<f64>,
        tick_label_size_x: Option<f64>,
        tick_label_size_y: Option<f64>,
        abc: Option<String>,
        abcloc: Option<&str>,
        x_locator: Option<&Bound<'_, PyAny>>,
        y_locator: Option<&Bound<'_, PyAny>>,
        x_formatter: Option<&Bound<'_, PyAny>>,
        y_formatter: Option<&Bound<'_, PyAny>>,
        x_color: Option<&str>,
        y_color: Option<&str>,
        xtick_len_pt: Option<f64>,
        ytick_len_pt: Option<f64>,
        xtick_width_pt: Option<f64>,
        ytick_width_pt: Option<f64>,
        title_pad_pt: Option<f64>,
        title_above: Option<bool>,
        title_border: Option<bool>,
        title_bbox: Option<bool>,
        abc_border: Option<bool>,
        abc_bbox: Option<bool>,
        x_spine_bounds: Option<(f64, f64)>,
        y_spine_bounds: Option<(f64, f64)>,
        inbounds: Option<bool>,
        xtick_minor_len_pt: Option<f64>,
        ytick_minor_len_pt: Option<f64>,
        xtick_loc: Option<&str>,
        ytick_loc: Option<&str>,
        xtick_label_loc: Option<&str>,
        ytick_label_loc: Option<&str>,
        tick_label_weight_x: Option<&str>,
        tick_label_weight_y: Option<&str>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        grid_alpha: Option<f64>,
        title_weight: Option<&str>,
        title_color: Option<&str>,
        label_pad_x: Option<f64>,
        label_pad_y: Option<f64>,
        abc_size: Option<f64>,
        abc_color: Option<&str>,
        spine_linewidth: Option<f64>,
        spine_lw_bottom: Option<f64>,
        spine_lw_top: Option<f64>,
        spine_lw_left: Option<f64>,
        spine_lw_right: Option<f64>,
        grid_linestyle_x: Option<&str>,
        grid_linestyle_y: Option<&str>,
        grid_linewidth_x: Option<f64>,
        grid_linewidth_y: Option<f64>,
        grid_alpha_x: Option<f64>,
        grid_alpha_y: Option<f64>,
        grid_color_x: Option<&str>,
        grid_color_y: Option<&str>,
        xlabel_rotation: Option<f64>,
        ylabel_rotation: Option<f64>,
        spine_color_bottom: Option<&str>,
        spine_color_top: Option<&str>,
        spine_color_left: Option<&str>,
        spine_color_right: Option<&str>,
        tick_color_x: Option<&str>,
        tick_color_y: Option<&str>,
        tick_minor_color_x: Option<&str>,
        tick_minor_color_y: Option<&str>,
        tick_label_color_x: Option<&str>,
        tick_label_color_y: Option<&str>,
    ) -> PyResult<()> {
        self.impl_format_axes(
            axes_id,
            title,
            title_align,
            xlabel,
            ylabel,
            zlabel,
            xlim,
            ylim,
            zlim,
            xscale,
            yscale,
            zscale,
            invert_x,
            invert_y,
            aspect,
            grid_x,
            grid_y,
            minor_ticks_x,
            minor_ticks_y,
            spines,
            xticks,
            yticks,
            xticklabels,
            yticklabels,
            tick_rotation_x,
            facecolor,
            margin_x,
            margin_y,
            cycle,
            color_norm,
            hatch,
            grid_minor_x,
            grid_minor_y,
            tick_rotation_y,
            x_tick_loc,
            y_tick_loc,
            tick_dir_x,
            tick_dir_y,
            x_bounds,
            y_bounds,
            x_spine_loc,
            y_spine_loc,
            xlabel_size,
            ylabel_size,
            xlabel_color,
            ylabel_color,
            xlabel_pos,
            ylabel_pos,
            tick_label_size_x,
            tick_label_size_y,
            abc,
            abcloc,
            x_locator,
            y_locator,
            x_formatter,
            y_formatter,
            x_color,
            y_color,
            xtick_len_pt,
            ytick_len_pt,
            xtick_width_pt,
            ytick_width_pt,
            title_pad_pt,
            title_above,
            title_border,
            title_bbox,
            abc_border,
            abc_bbox,
            x_spine_bounds,
            y_spine_bounds,
            inbounds,
            xtick_minor_len_pt,
            ytick_minor_len_pt,
            xtick_loc,
            ytick_loc,
            xtick_label_loc,
            ytick_label_loc,
            tick_label_weight_x,
            tick_label_weight_y,
            grid_linestyle,
            grid_linewidth,
            grid_alpha,
            title_weight,
            title_color,
            label_pad_x,
            label_pad_y,
            abc_size,
            abc_color,
            spine_linewidth,
            spine_lw_bottom,
            spine_lw_top,
            spine_lw_left,
            spine_lw_right,
            grid_linestyle_x,
            grid_linestyle_y,
            grid_linewidth_x,
            grid_linewidth_y,
            grid_alpha_x,
            grid_alpha_y,
            grid_color_x,
            grid_color_y,
            xlabel_rotation,
            ylabel_rotation,
            spine_color_bottom,
            spine_color_top,
            spine_color_left,
            spine_color_right,
            tick_color_x,
            tick_color_y,
            tick_minor_color_x,
            tick_minor_color_y,
            tick_label_color_x,
            tick_label_color_y,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        label = None,
        color = None,
        linewidth = None,
        linestyle = None,
        marker = None,
        markersize = None,
        markerfacecolor = None,
        markeredgecolor = None,
        markeredgewidth = None,
        alpha = 1.0,
        step = None,
        zorder = None,
        dash_pattern = None,
        dash_offset = None,
        capstyle = None,
        bounds_override = None,
        exclude_from_bounds = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_line(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        label: Option<String>,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        marker: Option<&str>,
        markersize: Option<f64>,
        markerfacecolor: Option<&str>,
        markeredgecolor: Option<&str>,
        markeredgewidth: Option<f64>,
        alpha: f32,
        step: Option<&str>,
        zorder: Option<i32>,
        dash_pattern: Option<Vec<f64>>,
        dash_offset: Option<f64>,
        capstyle: Option<&str>,
        bounds_override: Option<([f64; 2], [f64; 2])>,
        exclude_from_bounds: bool,
    ) -> PyResult<usize> {
        self.impl_add_line(
            axes_id,
            x,
            y,
            label,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            zorder,
            dash_pattern,
            dash_offset,
            capstyle,
            bounds_override,
            exclude_from_bounds,
        )
    }

    pub fn set_series_step(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        step: Option<&str>,
    ) -> PyResult<()> {
        self.impl_set_series_step(axes_id, series_idx, step)
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        sizes = None,
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        marker = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_len = None,
        source_indices = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_scatter(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sizes: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        source_len: Option<usize>,
        source_indices: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.impl_add_scatter(
            axes_id,
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
            source_len,
            source_indices,
        )
    }

    #[pyo3(signature = (
        axes_id,
        positions,
        heights,
        width = 0.8,
        bottoms = None,
        horizontal = false,
        color = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        category_labels = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bar(
        &mut self,
        axes_id: usize,
        positions: &Bound<'_, PyAny>,
        heights: &Bound<'_, PyAny>,
        width: f64,
        bottoms: Option<&Bound<'_, PyAny>>,
        horizontal: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        category_labels: Option<Vec<String>>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_bar(
            axes_id,
            positions,
            heights,
            width,
            bottoms,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            label,
            category_labels,
            zorder,
            hatch,
        )
    }

    #[pyo3(signature = (
        axes_id,
        values,
        bins = None,
        range = None,
        density = false,
        cumulative = false,
        horizontal = false,
        color = None,
        edgecolor = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_histogram(
        &mut self,
        axes_id: usize,
        values: &Bound<'_, PyAny>,
        bins: Option<usize>,
        range: Option<(f64, f64)>,
        density: bool,
        cumulative: bool,
        horizontal: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_histogram(
            axes_id, values, bins, range, density, cumulative, horizontal, color, edgecolor, alpha,
            label, zorder, hatch,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        positions = None,
        width = 0.5,
        horizontal = false,
        show_fliers = true,
        show_means = false,
        color = None,
        edgecolor = None,
        alpha = 0.8,
        label = None,
        labels = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_boxplot(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        positions: Option<&Bound<'_, PyAny>>,
        width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        alpha: f32,
        label: Option<String>,
        labels: Option<Vec<Option<String>>>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_boxplot(
            axes_id,
            groups,
            positions,
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            label,
            labels,
            zorder,
            hatch,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        positions = None,
        width = 0.7,
        horizontal = false,
        show_box = true,
        show_median = true,
        color = None,
        edgecolor = None,
        alpha = 0.75,
        label = None,
        labels = None,
        zorder = None,
        side = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_violinplot(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        positions: Option<&Bound<'_, PyAny>>,
        width: f64,
        horizontal: bool,
        show_box: bool,
        show_median: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        alpha: f32,
        label: Option<String>,
        labels: Option<Vec<Option<String>>>,
        zorder: Option<i32>,
        side: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_violinplot(
            axes_id,
            groups,
            positions,
            width,
            horizontal,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            label,
            labels,
            zorder,
            side,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        labels = None,
        positions = None,
        max_width = 0.72,
        marker_size = 22.0,
        alpha = 0.85,
        horizontal = false,
        seed = 0,
        colors = None,
        edgecolor = None,
        edgewidth = 0.0,
        point_radius = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_beeswarm(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        positions: Option<&Bound<'_, PyAny>>,
        max_width: f64,
        marker_size: f64,
        alpha: f32,
        horizontal: bool,
        seed: u64,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        edgewidth: f64,
        point_radius: Option<f64>,
    ) -> PyResult<()> {
        self.impl_add_beeswarm(
            axes_id,
            groups,
            labels,
            positions,
            max_width,
            marker_size,
            alpha,
            horizontal,
            seed,
            colors,
            edgecolor,
            edgewidth,
            point_radius,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        labels = None,
        horizontal = true,
        width = 0.38,
        box_width = 0.10,
        cloud_offset = 0.07,
        rain_offset = 0.24,
        jitter = 0.10,
        cloud_alpha = 0.68,
        rain_alpha = 0.72,
        box_alpha = 0.92,
        marker_size = 14.0,
        show_cloud = true,
        show_box = true,
        show_rain = true,
        show_means = false,
        kde_points = 128,
        seed = 0,
        positions = None,
        colors = None,
        edgecolor = None,
        edgewidth = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_raincloud(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        horizontal: bool,
        width: f64,
        box_width: f64,
        cloud_offset: f64,
        rain_offset: f64,
        jitter: f64,
        cloud_alpha: f32,
        rain_alpha: f32,
        box_alpha: f32,
        marker_size: f64,
        show_cloud: bool,
        show_box: bool,
        show_rain: bool,
        show_means: bool,
        kde_points: usize,
        seed: u64,
        positions: Option<&Bound<'_, PyAny>>,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        edgewidth: f64,
    ) -> PyResult<()> {
        self.impl_add_raincloud(
            axes_id,
            groups,
            labels,
            horizontal,
            width,
            box_width,
            cloud_offset,
            rain_offset,
            jitter,
            cloud_alpha,
            rain_alpha,
            box_alpha,
            marker_size,
            show_cloud,
            show_box,
            show_rain,
            show_means,
            kde_points,
            seed,
            positions,
            colors,
            edgecolor,
            edgewidth,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        labels = None,
        overlap = 1.5,
        bandwidth = None,
        show_medians = false,
        cmap = None,
        colors = None,
        alpha = 0.85,
        edgecolor = None,
        linewidth = 1.1,
        kde_points = 160,
        normalize_each = true,
        baseline_step = 1.0,
        positions = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ridgeline(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        overlap: f64,
        bandwidth: Option<f64>,
        show_medians: bool,
        cmap: Option<&str>,
        colors: Option<Vec<String>>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: f64,
        kde_points: usize,
        normalize_each: bool,
        baseline_step: f64,
        positions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.impl_add_ridgeline(
            axes_id,
            groups,
            labels,
            overlap,
            bandwidth,
            show_medians,
            cmap,
            colors,
            alpha,
            edgecolor,
            linewidth,
            kde_points,
            normalize_each,
            baseline_step,
            positions,
        )
    }

    #[pyo3(signature = (
        axes_id,
        categories,
        hue_labels,
        hue_groups,
        group_width = 0.78,
        horizontal = false,
        show_fliers = true,
        show_means = false,
        alpha = 0.8,
        category_centers = None,
        colors = None,
        edgecolor = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_grouped_boxplot(
        &mut self,
        axes_id: usize,
        categories: Vec<String>,
        hue_labels: Vec<String>,
        hue_groups: &Bound<'_, PyAny>,
        group_width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        alpha: f32,
        category_centers: Option<&Bound<'_, PyAny>>,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_grouped_boxplot(
            axes_id,
            categories,
            hue_labels,
            hue_groups,
            group_width,
            horizontal,
            show_fliers,
            show_means,
            alpha,
            category_centers,
            colors,
            edgecolor,
            hatch,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        categories,
        hue_labels,
        hue_groups,
        group_width = 0.80,
        horizontal = false,
        show_box = true,
        show_median = true,
        alpha = 0.75,
        category_centers = None,
        colors = None,
        edgecolor = None,
        zorder = None,
        side = None,
        split = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_grouped_violin(
        &mut self,
        axes_id: usize,
        categories: Vec<String>,
        hue_labels: Vec<String>,
        hue_groups: &Bound<'_, PyAny>,
        group_width: f64,
        horizontal: bool,
        show_box: bool,
        show_median: bool,
        alpha: f32,
        category_centers: Option<&Bound<'_, PyAny>>,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        zorder: Option<i32>,
        side: Option<&str>,
        split: bool,
    ) -> PyResult<()> {
        self.impl_add_grouped_violin(
            axes_id,
            categories,
            hue_labels,
            hue_groups,
            group_width,
            horizontal,
            show_box,
            show_median,
            alpha,
            category_centers,
            colors,
            edgecolor,
            zorder,
            side,
            split,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y1,
        y2 = None,
        color = None,
        alpha = 0.35,
        edgecolor = None,
        edgewidth = None,
        label = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_fill_between(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y1: &Bound<'_, PyAny>,
        y2: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_fill_between(
            axes_id, x, y1, y2, color, alpha, edgecolor, edgewidth, label, zorder, hatch,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        xerr = None,
        yerr = None,
        color = None,
        linewidth = None,
        capsize = 3.0,
        marker = None,
        markersize = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        yerr_low = None,
        xerr_low = None,
        ecolor = None,
        elinewidth = None,
        capthick = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_errorbar(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        xerr: Option<&Bound<'_, PyAny>>,
        yerr: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        linewidth: Option<f64>,
        capsize: f64,
        marker: Option<&str>,
        markersize: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        yerr_low: Option<&Bound<'_, PyAny>>,
        xerr_low: Option<&Bound<'_, PyAny>>,
        ecolor: Option<&str>,
        elinewidth: Option<f64>,
        capthick: Option<f64>,
    ) -> PyResult<()> {
        self.impl_add_errorbar(
            axes_id, x, y, xerr, yerr, color, linewidth, capsize, marker, markersize, alpha, label,
            zorder, yerr_low, xerr_low, ecolor, elinewidth, capthick,
        )
    }

    #[pyo3(signature = (
        axes_id,
        data,
        extent = None,
        colormap = None,
        vmin = None,
        vmax = None,
        origin_lower = false,
        interpolation = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_image(
        &mut self,
        axes_id: usize,
        data: &Bound<'_, PyAny>,
        extent: Option<[f64; 4]>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        origin_lower: bool,
        interpolation: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_image(
            axes_id,
            data,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x_edges,
        y_edges,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        edgecolor = None,
        linewidth = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quadmesh(
        &mut self,
        axes_id: usize,
        x_edges: &Bound<'_, PyAny>,
        y_edges: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
    ) -> PyResult<()> {
        self.impl_add_quadmesh(
            axes_id, x_edges, y_edges, z, colormap, vmin, vmax, alpha, label, zorder, edgecolor,
            linewidth,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        levels = None,
        filled = false,
        colormap = None,
        vmin = None,
        vmax = None,
        linewidth = 1.0,
        alpha = 1.0,
        label = None,
        zorder = None,
        extend = None,
        linestyles = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_contour(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        levels: Option<&Bound<'_, PyAny>>,
        filled: bool,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        extend: Option<&str>,
        linestyles: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.impl_add_contour(
            axes_id, x, y, z, levels, filled, colormap, vmin, vmax, linewidth, alpha, label,
            zorder, extend, linestyles,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        color = None,
        scale = None,
        linewidth = None,
        head_length = 4.0,
        head_width = 3.0,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quiver(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        color: Option<&str>,
        scale: Option<f64>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_quiver(
            axes_id,
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        color = None,
        length_pt = 14.0,
        linewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        increments = None,
        flip_barb = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_barbs(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        color: Option<&str>,
        length_pt: f64,
        linewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        increments: Option<(f64, f64, f64)>,
        flip_barb: Option<&Bound<'_, PyAny>>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
    ) -> PyResult<()> {
        self.impl_add_barbs(
            axes_id, x, y, u, v, color, length_pt, linewidth, alpha, label, zorder, increments,
            flip_barb, c_values, colormap, vmin, vmax,
        )
    }

    /// Transform zonal/meridional vectors `(u, v)` at `(lon, lat)` into the projected map
    /// tangent frame of Geo axes `axes_id`.
    pub fn transform_vectors_axes(
        &self,
        axes_id: usize,
        lon: &Bound<'_, PyAny>,
        lat: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let ax = self.axes_ref(axes_id)?;
        let (projection, center_lon) = match ax.projection {
            plotato_core::AxesProjection::Geo {
                projection,
                center_lon,
                ..
            } => (projection, center_lon),
            _ => (plotato_geo::GeoProjection::PlateCarree, 0.0),
        };
        let lon_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(lon)?;
        let lat_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(lat)?;
        let u_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(u)?;
        let v_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(v)?;
        if lon_v.len() != lat_v.len() || lon_v.len() != u_v.len() || lon_v.len() != v_v.len() {
            return Err(PyValueError::new_err(format!(
                "transform_vectors: lon ({}), lat ({}), u ({}), v ({}) must have equal lengths",
                lon_v.len(),
                lat_v.len(),
                u_v.len(),
                v_v.len()
            )));
        }
        Ok(plotato_geo::transform_vectors(
            &lon_v, &lat_v, &u_v, &v_v, projection, center_lon,
        ))
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        triangles = None,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tripcolor(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        triangles: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_tripcolor(
            axes_id, x, y, z, triangles, colormap, vmin, vmax, edgecolor, edgewidth, alpha, label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        triangles = None,
        levels = None,
        filled = false,
        colormap = None,
        vmin = None,
        vmax = None,
        linewidth = 1.0,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tricontour(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        triangles: Option<&Bound<'_, PyAny>>,
        levels: Option<&Bound<'_, PyAny>>,
        filled: bool,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_tricontour(
            axes_id, x, y, z, triangles, levels, filled, colormap, vmin, vmax, linewidth, alpha,
            label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        wireframe = false,
        alpha = 1.0,
        label = None,
        vertex_colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_surface3d(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        wireframe: bool,
        alpha: f32,
        label: Option<String>,
        vertex_colors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.impl_add_surface3d(
            axes_id,
            x,
            y,
            z,
            colormap,
            vmin,
            vmax,
            wireframe,
            alpha,
            label,
            vertex_colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        sizes = None,
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_scatter3d(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        sizes: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        self.impl_add_scatter3d(
            axes_id, x, y, z, sizes, color, c_values, colormap, vmin, vmax, alpha, label,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        color = None,
        linewidth = None,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_line3d(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        self.impl_add_line3d(axes_id, x, y, z, color, linewidth, alpha, label)
    }

    #[pyo3(signature = (
        axes_id,
        vertices,
        indices,
        vertex_colors = None,
        face_color = None,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_mesh3d(
        &mut self,
        axes_id: usize,
        vertices: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        vertex_colors: Option<&Bound<'_, PyAny>>,
        face_color: Option<&str>,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        self.impl_add_mesh3d(
            axes_id,
            vertices,
            indices,
            vertex_colors,
            face_color,
            alpha,
            label,
        )
    }

    pub fn get_figure_facecolor_override(&self) -> Option<String> {
        self.impl_get_figure_facecolor_override()
    }

    pub fn set_figure_facecolor_override(&mut self, color: Option<&str>) -> PyResult<()> {
        self.impl_set_figure_facecolor_override(color)
    }

    #[pyo3(signature = (
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_figure_annotation(
        &mut self,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
    ) -> PyResult<()> {
        self.impl_add_figure_annotation(
            text,
            x,
            y,
            color,
            font_size,
            align,
            valign,
            font_weight,
            linespacing,
            rotation_deg,
            border_color,
            border_width,
            bbox_facecolor,
            bbox_edgecolor,
            bbox_pad,
            bbox_radius_pt,
            bbox_linewidth,
            italic,
        )
    }

    #[pyo3(signature = (
        axes_id,
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        in_axes_fraction = false,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false,
        clip_on = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_annotation(
        &mut self,
        axes_id: usize,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        in_axes_fraction: bool,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
        clip_on: Option<bool>,
    ) -> PyResult<()> {
        self.impl_add_annotation(
            axes_id,
            text,
            x,
            y,
            color,
            font_size,
            align,
            valign,
            font_weight,
            linespacing,
            in_axes_fraction,
            rotation_deg,
            border_color,
            border_width,
            bbox_facecolor,
            bbox_edgecolor,
            bbox_pad,
            bbox_radius_pt,
            bbox_linewidth,
            italic,
            clip_on,
        )
    }

    #[pyo3(signature = (
        target_kind = "axes",
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        side = "right",
        colormap = None,
        vmin = 0.0,
        vmax = 1.0,
        label = None,
        ticks = None,
        width_pt = None,
        pad_pt = None,
        extend = None,
        length = None,
        frameon = None,
        framealpha = None,
        norm = None,
        length_frac = None,
        draw_edges = None,
        reverse = None,
        tick_loc = None,
        locator = None,
        formatter = None,
        align = None,
        tick_len_pt = None,
        tick_dir = None,
        minor_ticks = None,
        label_loc = None,
        label_weight = None,
        label_rotation = None,
        extend_size_pt = None,
        extend_rect = None,
        label_size = None,
        tick_label_size = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_colorbar(
        &mut self,
        target_kind: &str,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        side: &str,
        colormap: Option<String>,
        vmin: f64,
        vmax: f64,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
        extend: Option<&str>,
        length: Option<f64>,
        frameon: Option<bool>,
        framealpha: Option<f64>,
        norm: Option<&Bound<'_, PyAny>>,
        length_frac: Option<f64>,
        draw_edges: Option<bool>,
        reverse: Option<bool>,
        tick_loc: Option<&str>,
        locator: Option<&Bound<'_, PyAny>>,
        formatter: Option<&Bound<'_, PyAny>>,
        align: Option<&str>,
        tick_len_pt: Option<f64>,
        tick_dir: Option<&str>,
        minor_ticks: Option<bool>,
        label_loc: Option<&str>,
        label_weight: Option<&str>,
        label_rotation: Option<f64>,
        extend_size_pt: Option<f64>,
        extend_rect: Option<bool>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
    ) -> PyResult<()> {
        self.impl_add_colorbar(
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
            side,
            colormap,
            vmin,
            vmax,
            label,
            ticks,
            width_pt,
            pad_pt,
            extend,
            length,
            frameon,
            framealpha,
            norm,
            length_frac,
            draw_edges,
            reverse,
            tick_loc,
            locator,
            formatter,
            align,
            tick_len_pt,
            tick_dir,
            minor_ticks,
            label_loc,
            label_weight,
            label_rotation,
            extend_size_pt,
            extend_rect,
            label_size,
            tick_label_size,
        )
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

    #[pyo3(signature = (
        cb_id,
        label = None,
        ticks = None,
        ticklabels = None,
        label_size = None,
        tick_label_size = None,
        minor_ticks = None,
        vmin = None,
        vmax = None,
        colormap = None,
        norm = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_colorbar_by_id(
        &mut self,
        cb_id: u64,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        ticklabels: Option<Vec<String>>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
        minor_ticks: Option<bool>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        colormap: Option<String>,
        norm: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.impl_update_colorbar_by_id(
            cb_id,
            label,
            ticks,
            ticklabels,
            label_size,
            tick_label_size,
            minor_ticks,
            vmin,
            vmax,
            colormap,
            norm,
        )
    }

    pub fn colorbar_count(&self) -> usize {
        self.spec
            .guides
            .iter()
            .filter(|g| matches!(g, GuideSpec::Colorbar { .. }))
            .count()
    }

    #[pyo3(signature = (
        index,
        label = None,
        ticks = None,
        ticklabels = None,
        label_size = None,
        tick_label_size = None,
        minor_ticks = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_colorbar(
        &mut self,
        index: usize,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        ticklabels: Option<Vec<String>>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
        minor_ticks: Option<bool>,
    ) -> PyResult<()> {
        self.impl_update_colorbar(
            index,
            label,
            ticks,
            ticklabels,
            label_size,
            tick_label_size,
            minor_ticks,
        )
    }

    #[pyo3(signature = (
        target_kind = "axes",
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = "ur",
        title = None,
        ncols = None,
        frameon = None,
        fontsize = None,
        auto_entries_from_axes_ids = None,
        entries = None,
        order = None,
        center = None,
        alphabetize = None,
        reverse = None,
        facecolor = None,
        edgecolor = None,
        frame_alpha = None,
        align = None,
        fancybox = None,
        shadow = None,
        columnspacing = None,
        pad = None,
        bbox_to_anchor = None,
        bbox_to_anchor_size = None,
        label_color = None,
        title_color = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_legend(
        &mut self,
        target_kind: &str,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: &str,
        title: Option<String>,
        ncols: Option<usize>,
        frameon: Option<bool>,
        fontsize: Option<f64>,
        auto_entries_from_axes_ids: Option<Vec<usize>>,
        entries: Option<&Bound<'_, PyAny>>,
        order: Option<String>,
        center: Option<bool>,
        alphabetize: Option<bool>,
        reverse: Option<bool>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        frame_alpha: Option<f32>,
        align: Option<&str>,
        fancybox: Option<bool>,
        shadow: Option<bool>,
        columnspacing: Option<f64>,
        pad: Option<f64>,
        bbox_to_anchor: Option<(f64, f64)>,
        bbox_to_anchor_size: Option<(f64, f64)>,
        label_color: Option<&str>,
        title_color: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_legend(
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
            loc,
            title,
            ncols,
            frameon,
            fontsize,
            auto_entries_from_axes_ids,
            entries,
            order,
            center,
            alphabetize,
            reverse,
            facecolor,
            edgecolor,
            frame_alpha,
            align,
            fancybox,
            shadow,
            columnspacing,
            pad,
            bbox_to_anchor,
            bbox_to_anchor_size,
            label_color,
            title_color,
        )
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
        let q = format_guides::LegendQuery::parse(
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
        let q = format_guides::LegendQuery::parse(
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

    /// Restore this handle in place (spec and every internal id counter / retired-id set)
    /// from `other`, e.g. a `clone_handle()` taken before a failed export.
    pub fn restore_from_handle(&mut self, other: PyRef<'_, FigureHandle>) {
        *self = other.clone();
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
        let q = format_guides::LegendQuery::parse(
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

    /// Remove the legend with stable id `legend_id`; returns `False` if it no longer exists.
    pub fn remove_legend(&mut self, legend_id: u64) -> bool {
        self.impl_remove_legend(legend_id)
    }

    /// Remove all figure-level (`Figure` / grid-span) legends; returns how many were removed.
    pub fn remove_figure_legends(&mut self) -> usize {
        self.impl_remove_figure_legends()
    }

    /// Stable id of the most recently added legend still present (`None` if no legend).
    pub fn last_legend_id(&self) -> Option<u64> {
        self.impl_last_legend_id()
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        gridsize = 20,
        colormap = None,
        vmin = None,
        vmax = None,
        norm = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hexbin(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        gridsize: usize,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        norm: Option<&Bound<'_, PyAny>>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_hexbin(
            axes_id, x, y, gridsize, colormap, vmin, vmax, norm, alpha, label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        baseline = 0.0,
        line_color = None,
        marker_color = None,
        linewidth = None,
        markersize = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stem(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        baseline: f64,
        line_color: Option<&str>,
        marker_color: Option<&str>,
        linewidth: Option<f64>,
        markersize: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_stem(
            axes_id,
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        values,
        labels = None,
        colors = None,
        explode = None,
        start_angle_deg = 90.0,
        show_pct = false,
        alpha = 1.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_pie(
        &mut self,
        axes_id: usize,
        values: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        colors: Option<Vec<String>>,
        explode: Option<&Bound<'_, PyAny>>,
        start_angle_deg: f64,
        show_pct: bool,
        alpha: f32,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_pie(
            axes_id,
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            alpha,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        density = 1.0,
        color = None,
        colormap = None,
        linewidth = None,
        arrow_size = 4.0,
        alpha = 1.0,
        label = None,
        zorder = None,
        vmin = None,
        vmax = None,
        linewidth_range = None,
        linewidth_field = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_streamplot(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        density: f64,
        color: Option<&str>,
        colormap: Option<String>,
        linewidth: Option<f64>,
        arrow_size: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth_range: Option<(f64, f64)>,
        linewidth_field: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.impl_add_streamplot(
            axes_id,
            x,
            y,
            u,
            v,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            label,
            zorder,
            vmin,
            vmax,
            linewidth_range,
            linewidth_field,
        )
    }

    #[pyo3(signature = (
        axes_id,
        y,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hline(
        &mut self,
        axes_id: usize,
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_hline(
            axes_id, y, xmin_frac, xmax_frac, color, linewidth, linestyle, alpha, label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vline(
        &mut self,
        axes_id: usize,
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_vline(
            axes_id, x, ymin_frac, ymax_frac, color, linewidth, linestyle, alpha, label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        ymin,
        ymax,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hspan(
        &mut self,
        axes_id: usize,
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_hspan(
            axes_id, ymin, ymax, xmin_frac, xmax_frac, color, alpha, edgecolor, linewidth, label,
            hatch, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        xmin,
        xmax,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vspan(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_vspan(
            axes_id, xmin, xmax, ymin_frac, ymax_frac, color, alpha, edgecolor, linewidth, label,
            hatch, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_rect(
            axes_id, x, y, width, height, facecolor, edgecolor, edgewidth, alpha, hatch, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        cx,
        cy,
        radius,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_circle(
        &mut self,
        axes_id: usize,
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_circle(
            axes_id, cx, cy, radius, facecolor, edgecolor, edgewidth, alpha, hatch, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        points,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None,
        exclude_from_bounds = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_polygon(
        &mut self,
        axes_id: usize,
        points: &Bound<'_, PyAny>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
        exclude_from_bounds: bool,
    ) -> PyResult<()> {
        self.impl_add_polygon(
            axes_id,
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            zorder,
            exclude_from_bounds,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        xytext,
        text = None,
        color = None,
        linewidth = None,
        head_length = 6.0,
        head_width = 4.0,
        font_size = None,
        clip_text = None,
        clip_ha = None,
        clip_va = None,
        clip_pad_pt = None,
        zorder = None,
        clip_rotation_deg = None,
        clip_bold = false,
        clip_italic = false,
        clip_linespacing = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_arrow(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
        clip_text: Option<String>,
        clip_ha: Option<&str>,
        clip_va: Option<&str>,
        clip_pad_pt: Option<f64>,
        zorder: Option<i32>,
        clip_rotation_deg: Option<f64>,
        clip_bold: bool,
        clip_italic: bool,
        clip_linespacing: Option<f64>,
    ) -> PyResult<()> {
        self.impl_add_arrow(
            axes_id,
            x,
            y,
            xytext,
            text,
            color,
            linewidth,
            head_length,
            head_width,
            font_size,
            clip_text,
            clip_ha,
            clip_va,
            clip_pad_pt,
            zorder,
            clip_rotation_deg,
            clip_bold,
            clip_italic,
            clip_linespacing,
        )
    }

    #[pyo3(signature = (
        axes_id,
        scale = 1.0,
        nticks = 5,
        grid = true,
        show_ticks = true,
        gridcolor = None,
        gridalpha = 0.32,
        edgecolor = None,
        tlabel = None,
        llabel = None,
        rlabel = None,
        facecolor = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_ternary(
        &mut self,
        axes_id: usize,
        scale: f64,
        nticks: usize,
        grid: bool,
        show_ticks: bool,
        gridcolor: Option<&str>,
        gridalpha: f32,
        edgecolor: Option<&str>,
        tlabel: Option<String>,
        llabel: Option<String>,
        rlabel: Option<String>,
        facecolor: Option<&str>,
    ) -> PyResult<()> {
        self.impl_set_axes_projection_ternary(
            axes_id, scale, nticks, grid, show_ticks, gridcolor, gridalpha, edgecolor, tlabel,
            llabel, rlabel, facecolor,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (t, l, r, scale = None))]
    pub fn barycentric_to_cartesian(
        py: Python<'_>,
        t: &Bound<'_, PyAny>,
        l: &Bound<'_, PyAny>,
        r: &Bound<'_, PyAny>,
        scale: Option<f64>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        py_barycentric_to_cartesian(py, t, l, r, scale)
    }

    #[staticmethod]
    #[pyo3(signature = (x, y, scale = 1.0))]
    pub fn cartesian_to_barycentric(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        scale: f64,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        py_cartesian_to_barycentric(py, x, y, scale)
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        title = None,
        body = None,
        subtitle = None,
        footer = None,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        accent = None,
        accent_left = true,
        divider = true,
        shadow = true,
        alpha = 0.96,
        title_size = 10.5,
        body_size = 8.5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_card(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        title: Option<String>,
        body: Option<String>,
        subtitle: Option<String>,
        footer: Option<String>,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        accent: Option<&str>,
        accent_left: bool,
        divider: bool,
        shadow: bool,
        alpha: f32,
        title_size: f32,
        body_size: f32,
    ) -> PyResult<()> {
        self.impl_add_card(
            axes_id,
            x,
            y,
            width,
            height,
            title,
            body,
            subtitle,
            footer,
            radius,
            facecolor,
            edgecolor,
            accent,
            accent_left,
            divider,
            shadow,
            alpha,
            title_size,
            body_size,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        n_arc = 12
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rounded_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        n_arc: usize,
    ) -> PyResult<()> {
        self.impl_add_rounded_rect(
            axes_id, x, y, width, height, radius, facecolor, edgecolor, edgewidth, alpha, n_arc,
        )
    }

    #[pyo3(signature = (
        axes_id,
        start,
        end,
        rad = 0.2,
        color = None,
        linewidth = None,
        head_length = 0.0,
        head_width = 0.0,
        alpha = 1.0,
        n_steps = 24
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_curved_arrow(
        &mut self,
        axes_id: usize,
        start: [f64; 2],
        end: [f64; 2],
        rad: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        n_steps: usize,
    ) -> PyResult<()> {
        self.impl_add_curved_arrow(
            axes_id,
            start,
            end,
            rad,
            color,
            linewidth,
            head_length,
            head_width,
            alpha,
            n_steps,
        )
    }

    #[pyo3(signature = (
        axes_id,
        labels,
        values,
        pad = 0.015,
        alpha = 0.9,
        edgecolor = Some("#ffffff"),
        edgewidth = 1.2,
        fontsize = 8.0,
        show_values = false,
        colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_treemap(
        &mut self,
        axes_id: usize,
        labels: Vec<String>,
        values: &Bound<'_, PyAny>,
        pad: f64,
        alpha: f32,
        edgecolor: Option<&str>,
        edgewidth: f64,
        fontsize: f64,
        show_values: bool,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.impl_add_treemap(
            axes_id,
            labels,
            values,
            pad,
            alpha,
            edgecolor,
            edgewidth,
            fontsize,
            show_values,
            colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        sources,
        targets,
        values,
        node_width = 0.035,
        node_pad = 0.04,
        margin = 0.06,
        align = "center",
        flow_alpha = 0.72,
        flow_curvature = 0.5,
        smooth_steps = 32,
        show_node_labels = true,
        show_flow_labels = false,
        show_values = false,
        fontsize = 8.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_sankey(
        &mut self,
        axes_id: usize,
        sources: Vec<String>,
        targets: Vec<String>,
        values: &Bound<'_, PyAny>,
        node_width: f64,
        node_pad: f64,
        margin: f64,
        align: &str,
        flow_alpha: f32,
        flow_curvature: f64,
        smooth_steps: usize,
        show_node_labels: bool,
        show_flow_labels: bool,
        show_values: bool,
        fontsize: f64,
    ) -> PyResult<()> {
        self.impl_add_sankey(
            axes_id,
            sources,
            targets,
            values,
            node_width,
            node_pad,
            margin,
            align,
            flow_alpha,
            flow_curvature,
            smooth_steps,
            show_node_labels,
            show_flow_labels,
            show_values,
            fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        xg,
        yg,
        u,
        v,
        density = 1.2,
        grains = None,
        scale = 1.0,
        uniform_length = false,
        n_steps = 16,
        integrator = "rk4",
        arrow_at_end = true,
        arrow_size = 6.5,
        linewidth = 1.6,
        alpha = 1.0,
        color = None,
        cmap = None,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_curved_quiver(
        &mut self,
        axes_id: usize,
        xg: &Bound<'_, PyAny>,
        yg: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        density: f64,
        grains: Option<(usize, usize)>,
        scale: f64,
        uniform_length: bool,
        n_steps: usize,
        integrator: &str,
        arrow_at_end: bool,
        arrow_size: f64,
        linewidth: f64,
        alpha: f32,
        color: Option<&str>,
        cmap: Option<String>,
        label: Option<String>,
    ) -> PyResult<()> {
        self.impl_add_curved_quiver(
            axes_id,
            xg,
            yg,
            u,
            v,
            density,
            grains,
            scale,
            uniform_length,
            n_steps,
            integrator,
            arrow_at_end,
            arrow_size,
            linewidth,
            alpha,
            color,
            cmap,
            label,
        )
    }

    #[pyo3(signature = (
        axes_id,
        log2fc,
        pvalues,
        labels = None,
        fc_thresh = 1.0,
        p_thresh = 0.05,
        top_n_labels = 10,
        up_color = None,
        down_color = None,
        ns_color = None,
        marker_size = 22.0,
        ns_marker_size = 14.0,
        alpha = 0.88,
        ns_alpha = 0.50,
        show_thresholds = true,
        label_fontsize = 7.5,
        up_label = "Up",
        down_label = "Down",
        ns_label = "NS"
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_volcano(
        &mut self,
        axes_id: usize,
        log2fc: &Bound<'_, PyAny>,
        pvalues: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        fc_thresh: f64,
        p_thresh: f64,
        top_n_labels: usize,
        up_color: Option<&str>,
        down_color: Option<&str>,
        ns_color: Option<&str>,
        marker_size: f64,
        ns_marker_size: f64,
        alpha: f32,
        ns_alpha: f32,
        show_thresholds: bool,
        label_fontsize: f64,
        up_label: &str,
        down_label: &str,
        ns_label: &str,
    ) -> PyResult<()> {
        self.impl_add_volcano(
            axes_id,
            log2fc,
            pvalues,
            labels,
            fc_thresh,
            p_thresh,
            top_n_labels,
            up_color,
            down_color,
            ns_color,
            marker_size,
            ns_marker_size,
            alpha,
            ns_alpha,
            show_thresholds,
            label_fontsize,
            up_label,
            down_label,
            ns_label,
        )
    }

    #[pyo3(signature = (
        axes_id,
        labels,
        estimates,
        ci_low,
        ci_high,
        weights = None,
        is_summary = None,
        null_value = 0.0,
        show_null_line = true,
        show_ci_text = true,
        decimals = 2,
        show_pooled = false,
        pooled_label = "Overall",
        pooled_override = None,
        color = None,
        summary_color = None,
        min_marker_size = 24.0,
        max_marker_size = 120.0,
        whisker_linewidth = 1.3,
        capsize = 3.0,
        fontsize = 8.0,
        xlabel = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_forest(
        &mut self,
        axes_id: usize,
        labels: Vec<String>,
        estimates: &Bound<'_, PyAny>,
        ci_low: &Bound<'_, PyAny>,
        ci_high: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
        is_summary: Option<Vec<bool>>,
        null_value: f64,
        show_null_line: bool,
        show_ci_text: bool,
        decimals: usize,
        show_pooled: bool,
        pooled_label: &str,
        pooled_override: Option<(f64, f64, f64)>,
        color: Option<&str>,
        summary_color: Option<&str>,
        min_marker_size: f64,
        max_marker_size: f64,
        whisker_linewidth: f64,
        capsize: f64,
        fontsize: f64,
        xlabel: Option<String>,
    ) -> PyResult<()> {
        self.impl_add_forest(
            axes_id,
            labels,
            estimates,
            ci_low,
            ci_high,
            weights,
            is_summary,
            null_value,
            show_null_line,
            show_ci_text,
            decimals,
            show_pooled,
            pooled_label,
            pooled_override,
            color,
            summary_color,
            min_marker_size,
            max_marker_size,
            whisker_linewidth,
            capsize,
            fontsize,
            xlabel,
        )
    }

    #[pyo3(signature = (
        axes_id,
        samples,
        quartile_line = true,
        show_ci = true,
        ci_level = 0.95,
        point_color = None,
        line_color = None,
        band_color = None,
        marker_size = 20.0,
        linewidth = 1.4,
        alpha = 0.82,
        band_alpha = 0.18
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_qqplot(
        &mut self,
        axes_id: usize,
        samples: &Bound<'_, PyAny>,
        quartile_line: bool,
        show_ci: bool,
        ci_level: f64,
        point_color: Option<&str>,
        line_color: Option<&str>,
        band_color: Option<&str>,
        marker_size: f64,
        linewidth: f64,
        alpha: f32,
        band_alpha: f32,
    ) -> PyResult<()> {
        self.impl_add_qqplot(
            axes_id,
            samples,
            quartile_line,
            show_ci,
            ci_level,
            point_color,
            line_color,
            band_color,
            marker_size,
            linewidth,
            alpha,
            band_alpha,
        )
    }

    #[pyo3(signature = (
        axes_id,
        m1,
        m2,
        loa_sd = 1.96,
        show_band = true,
        show_annotations = true,
        decimals = 2,
        point_color = None,
        mean_color = None,
        loa_color = None,
        band_color = None,
        marker_size = 24.0,
        alpha = 0.80,
        band_alpha = 0.10,
        fontsize = 7.8
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bland_altman(
        &mut self,
        axes_id: usize,
        m1: &Bound<'_, PyAny>,
        m2: &Bound<'_, PyAny>,
        loa_sd: f64,
        show_band: bool,
        show_annotations: bool,
        decimals: usize,
        point_color: Option<&str>,
        mean_color: Option<&str>,
        loa_color: Option<&str>,
        band_color: Option<&str>,
        marker_size: f64,
        alpha: f32,
        band_alpha: f32,
        fontsize: f64,
    ) -> PyResult<()> {
        self.impl_add_bland_altman(
            axes_id,
            m1,
            m2,
            loa_sd,
            show_band,
            show_annotations,
            decimals,
            point_color,
            mean_color,
            loa_color,
            band_color,
            marker_size,
            alpha,
            band_alpha,
            fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        matrix,
        labels = None,
        colors = None,
        gap_deg = 1.2,
        alpha = 0.52,
        radius = 1.0,
        inner_radius = 0.94,
        fontsize = 8.2,
        show_labels = true,
        rotate_labels = false,
        start_angle_deg = 90.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_chord(
        &mut self,
        axes_id: usize,
        matrix: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        colors: Option<Vec<String>>,
        gap_deg: f64,
        alpha: f32,
        radius: f64,
        inner_radius: f64,
        fontsize: f64,
        show_labels: bool,
        rotate_labels: bool,
        start_angle_deg: f64,
    ) -> PyResult<()> {
        self.impl_add_chord(
            axes_id,
            matrix,
            labels,
            colors,
            gap_deg,
            alpha,
            radius,
            inner_radius,
            fontsize,
            show_labels,
            rotate_labels,
            start_angle_deg,
        )
    }

    #[pyo3(signature = (
        axes_id,
        columns,
        rows,
        group_ids = None,
        group_labels = None,
        normalize = true,
        curved = false,
        curve_steps = 16,
        linewidth = 1.25,
        alpha = 0.65,
        show_bounds = true,
        colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_parallel_coords(
        &mut self,
        axes_id: usize,
        columns: Vec<String>,
        rows: &Bound<'_, PyAny>,
        group_ids: Option<Vec<usize>>,
        group_labels: Option<Vec<String>>,
        normalize: bool,
        curved: bool,
        curve_steps: usize,
        linewidth: f64,
        alpha: f32,
        show_bounds: bool,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.impl_add_parallel_coords(
            axes_id,
            columns,
            rows,
            group_ids,
            group_labels,
            normalize,
            curved,
            curve_steps,
            linewidth,
            alpha,
            show_bounds,
            colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        axes_labels,
        series_values,
        series_labels = None,
        n_rings = 4,
        circular = false,
        r_lim = None,
        fill = true,
        fill_alpha = 0.24,
        linewidth = 1.8,
        marker = "o",
        markersize = 3.8,
        start_angle_deg = 90.0,
        show_labels = true,
        show_ring_labels = true,
        fontsize = 8.2,
        bg_color = None,
        colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_radar(
        &mut self,
        axes_id: usize,
        axes_labels: Vec<String>,
        series_values: &Bound<'_, PyAny>,
        series_labels: Option<Vec<String>>,
        n_rings: usize,
        circular: bool,
        r_lim: Option<(f64, f64)>,
        fill: bool,
        fill_alpha: f32,
        linewidth: f64,
        marker: &str,
        markersize: f64,
        start_angle_deg: f64,
        show_labels: bool,
        show_ring_labels: bool,
        fontsize: f64,
        bg_color: Option<&str>,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.impl_add_radar(
            axes_id,
            axes_labels,
            series_values,
            series_labels,
            n_rings,
            circular,
            r_lim,
            fill,
            fill_alpha,
            linewidth,
            marker,
            markersize,
            start_angle_deg,
            show_labels,
            show_ring_labels,
            fontsize,
            bg_color,
            colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        stability,
        labels = None,
        color = None,
        bifurcation_color = None,
        marker_size = 48.0,
        edge_width = 1.6,
        label_fontsize = 8.5,
        show_legend = false,
        stable_label = "Stable",
        unstable_label = "Unstable",
        saddle_label = "Saddle / half-stable",
        bifurcation_label = "Bifurcation",
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_fixed_points(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        stability: &Bound<'_, PyAny>,
        labels: Option<Vec<Option<String>>>,
        color: Option<&str>,
        bifurcation_color: Option<&str>,
        marker_size: f64,
        edge_width: f64,
        label_fontsize: f64,
        show_legend: bool,
        stable_label: &str,
        unstable_label: &str,
        saddle_label: &str,
        bifurcation_label: &str,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_fixed_points(
            axes_id,
            x,
            y,
            stability,
            labels,
            color,
            bifurcation_color,
            marker_size,
            edge_width,
            label_fontsize,
            show_legend,
            stable_label,
            unstable_label,
            saddle_label,
            bifurcation_label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        stable,
        color = None,
        unstable_color = None,
        linewidth = 2.0,
        unstable_linestyle = "--",
        mark_bifurcations = true,
        bifurcation_color = None,
        bifurcation_size = 48.0,
        stable_label = Some("Stable".to_string()),
        unstable_label = Some("Unstable".to_string()),
        alpha = 1.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bifurcation(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        stable: &Bound<'_, PyAny>,
        color: Option<&str>,
        unstable_color: Option<&str>,
        linewidth: f64,
        unstable_linestyle: &str,
        mark_bifurcations: bool,
        bifurcation_color: Option<&str>,
        bifurcation_size: f64,
        stable_label: Option<String>,
        unstable_label: Option<String>,
        alpha: f32,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_bifurcation(
            axes_id,
            x,
            y,
            stable,
            color,
            unstable_color,
            linewidth,
            unstable_linestyle,
            mark_bifurcations,
            bifurcation_color,
            bifurcation_size,
            stable_label,
            unstable_label,
            alpha,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        color = None,
        linewidth = 1.6,
        linestyle = "-",
        alpha = 0.9,
        n_arrows = 3,
        arrow_positions = None,
        arrow_size = 7.0,
        start_marker = false,
        end_marker = false,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_trajectory(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        n_arrows: usize,
        arrow_positions: Option<&Bound<'_, PyAny>>,
        arrow_size: f64,
        start_marker: bool,
        end_marker: bool,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.impl_add_trajectory(
            axes_id,
            x,
            y,
            color,
            linewidth,
            linestyle,
            alpha,
            n_arrows,
            arrow_positions,
            arrow_size,
            start_marker,
            end_marker,
            label,
            zorder,
        )
    }

    pub fn set_basemap(&mut self, axes_id: usize, preset: &str) -> PyResult<()> {
        self.impl_set_basemap(axes_id, preset)
    }

    #[pyo3(signature = (
        axes_id,
        codes,
        values,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_country_choropleth(
        &mut self,
        axes_id: usize,
        codes: Vec<String>,
        values: Vec<f64>,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_country_choropleth(
            axes_id,
            codes,
            values,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        geojson,
        value_property,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geojson_choropleth(
        &mut self,
        axes_id: usize,
        geojson: &str,
        value_property: &str,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_geojson_choropleth(
            axes_id,
            geojson,
            value_property,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        data,
        lon_min = -180.0,
        lon_max = 180.0,
        lat_min = -90.0,
        lat_max = 90.0,
        colormap = None,
        vmin = None,
        vmax = None,
        interp = "bilinear",
        nodata = None,
        out_rows = 256,
        out_cols = 512,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_crs = None,
        affine = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_raster(
        &mut self,
        axes_id: usize,
        data: &Bound<'_, PyAny>,
        lon_min: f64,
        lon_max: f64,
        lat_min: f64,
        lat_max: f64,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        interp: &str,
        nodata: Option<f64>,
        out_rows: usize,
        out_cols: usize,
        alpha: f64,
        label: Option<String>,
        zorder: Option<i32>,
        source_crs: Option<&str>,
        affine: Option<[f64; 6]>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_geo_raster(
            axes_id, data, lon_min, lon_max, lat_min, lat_max, colormap, vmin, vmax, interp,
            nodata, out_rows, out_cols, alpha, label, zorder, source_crs, affine,
        )
    }

    #[pyo3(signature = (
        axes_id,
        rgba,
        nrows,
        ncols,
        lon_min = -180.0,
        lon_max = 180.0,
        lat_min = -90.0,
        lat_max = 90.0,
        interp = "bilinear",
        out_rows = 256,
        out_cols = 512,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_crs = None,
        affine = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_rgba_raster(
        &mut self,
        axes_id: usize,
        rgba: &[u8],
        nrows: usize,
        ncols: usize,
        lon_min: f64,
        lon_max: f64,
        lat_min: f64,
        lat_max: f64,
        interp: &str,
        out_rows: usize,
        out_cols: usize,
        alpha: f64,
        label: Option<String>,
        zorder: Option<i32>,
        source_crs: Option<&str>,
        affine: Option<[f64; 6]>,
    ) -> PyResult<()> {
        self.impl_add_geo_rgba_raster(
            axes_id, rgba, nrows, ncols, lon_min, lon_max, lat_min, lat_max, interp, out_rows,
            out_cols, alpha, label, zorder, source_crs, affine,
        )
    }

    #[pyo3(signature = (
        axes_id,
        lons,
        lats,
        cell_offsets,
        values,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        edgecolor = None,
        linewidth = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_mesh(
        &mut self,
        axes_id: usize,
        lons: &Bound<'_, PyAny>,
        lats: &Bound<'_, PyAny>,
        cell_offsets: Vec<usize>,
        values: &Bound<'_, PyAny>,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f64,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_geo_mesh(
            axes_id,
            lons,
            lats,
            cell_offsets,
            values,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        lons,
        lats,
        triangles,
        values,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        edgecolor = None,
        linewidth = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_trimesh(
        &mut self,
        axes_id: usize,
        lons: &Bound<'_, PyAny>,
        lats: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f64,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_geo_trimesh(
            axes_id, lons, lats, triangles, values, colormap, vmin, vmax, alpha, edgecolor,
            linewidth, label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        values,
        nest = false,
        colormap = None,
        vmin = None,
        vmax = None,
        rasterize = true,
        out_rows = 256,
        out_cols = 512,
        boundary_step = 2,
        nodata = None,
        alpha = 1.0,
        edgecolor = None,
        linewidth = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_healpix(
        &mut self,
        axes_id: usize,
        values: &Bound<'_, PyAny>,
        nest: bool,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        rasterize: bool,
        out_rows: usize,
        out_cols: usize,
        boundary_step: usize,
        nodata: Option<f64>,
        alpha: f64,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_healpix(
            axes_id,
            values,
            nest,
            colormap,
            vmin,
            vmax,
            rasterize,
            out_rows,
            out_cols,
            boundary_step,
            nodata,
            alpha,
            edgecolor,
            linewidth,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        elevation,
        colormap = None,
        vmin = None,
        vmax = None,
        color_norm = None,
        azdeg = 315.0,
        altdeg = 45.0,
        multidirectional = true,
        lights = None,
        blend_mode = "soft",
        vert_exag = 1.0,
        dx = 1.0,
        dy = 1.0,
        fraction = 1.0,
        extent = None,
        origin_lower = false,
        interp = "bilinear",
        nodata = None,
        out_rows = 256,
        out_cols = 512,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_crs = None,
        affine = None,
        hsv_min_val = 0.0,
        hsv_max_val = 1.0,
        hsv_min_sat = 1.0,
        hsv_max_sat = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hillshade(
        &mut self,
        axes_id: usize,
        elevation: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        color_norm: Option<&Bound<'_, PyAny>>,
        azdeg: f64,
        altdeg: f64,
        multidirectional: bool,
        lights: Option<Vec<(f64, f64, f64)>>,
        blend_mode: &str,
        vert_exag: f64,
        dx: f64,
        dy: f64,
        fraction: f64,
        extent: Option<[f64; 4]>,
        origin_lower: bool,
        interp: &str,
        nodata: Option<f64>,
        out_rows: usize,
        out_cols: usize,
        alpha: f64,
        label: Option<String>,
        zorder: Option<i32>,
        source_crs: Option<&str>,
        affine: Option<[f64; 6]>,
        hsv_min_val: f64,
        hsv_max_val: f64,
        hsv_min_sat: f64,
        hsv_max_sat: f64,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_hillshade(
            axes_id,
            elevation,
            colormap,
            vmin,
            vmax,
            color_norm,
            azdeg,
            altdeg,
            multidirectional,
            lights,
            blend_mode,
            vert_exag,
            dx,
            dy,
            fraction,
            extent,
            origin_lower,
            interp,
            nodata,
            out_rows,
            out_cols,
            alpha,
            label,
            zorder,
            source_crs,
            affine,
            hsv_min_val,
            hsv_max_val,
            hsv_min_sat,
            hsv_max_sat,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        color_norm = None,
        azdeg = 315.0,
        altdeg = 45.0,
        multidirectional = true,
        lights = None,
        blend_mode = "soft",
        vert_exag = 1.0,
        dx = None,
        dy = None,
        fraction = 1.0,
        wireframe = false,
        alpha = 1.0,
        label = None,
        hsv_min_val = 0.0,
        hsv_max_val = 1.0,
        hsv_min_sat = 1.0,
        hsv_max_sat = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_drape_terrain(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        color_norm: Option<&Bound<'_, PyAny>>,
        azdeg: f64,
        altdeg: f64,
        multidirectional: bool,
        lights: Option<Vec<(f64, f64, f64)>>,
        blend_mode: &str,
        vert_exag: f64,
        dx: Option<f64>,
        dy: Option<f64>,
        fraction: f64,
        wireframe: bool,
        alpha: f64,
        label: Option<String>,
        hsv_min_val: f64,
        hsv_max_val: f64,
        hsv_min_sat: f64,
        hsv_max_sat: f64,
    ) -> PyResult<(f64, f64)> {
        self.impl_add_drape_terrain(
            axes_id,
            x,
            y,
            z,
            colormap,
            vmin,
            vmax,
            color_norm,
            azdeg,
            altdeg,
            multidirectional,
            lights,
            blend_mode,
            vert_exag,
            dx,
            dy,
            fraction,
            wireframe,
            alpha,
            label,
            hsv_min_val,
            hsv_max_val,
            hsv_min_sat,
            hsv_max_sat,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        values = None,
        nx = 600,
        ny = 400,
        x_range = None,
        y_range = None,
        vmin = None,
        vmax = None,
        agg = "count",
        how = "eq_hist",
        cmap = "viridis",
        spread_px = 0,
        dynspread = false,
        max_spread_px = 3,
        alpha = 1.0,
        min_alpha = 0.15,
        zorder = None,
        label = None,
        replace_idx = None,
        protected_colormaps = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_datashade_points(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        values: Option<&Bound<'_, PyAny>>,
        nx: usize,
        ny: usize,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        agg: &str,
        how: &str,
        cmap: &str,
        spread_px: usize,
        dynspread: bool,
        max_spread_px: usize,
        alpha: f64,
        min_alpha: f64,
        zorder: Option<i32>,
        label: Option<String>,
        replace_idx: Option<usize>,
        protected_colormaps: Option<Vec<String>>,
    ) -> PyResult<(f64, f64, u64, String, usize, bool)> {
        self.impl_add_datashade_points(
            axes_id,
            x,
            y,
            values,
            nx,
            ny,
            x_range,
            y_range,
            vmin,
            vmax,
            agg,
            how,
            cmap,
            spread_px,
            dynspread,
            max_spread_px,
            alpha,
            min_alpha,
            zorder,
            label,
            replace_idx,
            protected_colormaps,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        values = None,
        nx = 600,
        ny = 400,
        x_range = None,
        y_range = None,
        vmin = None,
        vmax = None,
        agg = "count",
        how = "eq_hist",
        cmap = "viridis",
        spread_px = 0,
        dynspread = false,
        max_spread_px = 3,
        alpha = 1.0,
        min_alpha = 0.15,
        zorder = None,
        label = None,
        replace_idx = None,
        protected_colormaps = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_datashade_lines(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        values: Option<&Bound<'_, PyAny>>,
        nx: usize,
        ny: usize,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        agg: &str,
        how: &str,
        cmap: &str,
        spread_px: usize,
        dynspread: bool,
        max_spread_px: usize,
        alpha: f64,
        min_alpha: f64,
        zorder: Option<i32>,
        label: Option<String>,
        replace_idx: Option<usize>,
        protected_colormaps: Option<Vec<String>>,
    ) -> PyResult<(f64, f64, u64, String, usize, bool)> {
        self.impl_add_datashade_lines(
            axes_id,
            x,
            y,
            values,
            nx,
            ny,
            x_range,
            y_range,
            vmin,
            vmax,
            agg,
            how,
            cmap,
            spread_px,
            dynspread,
            max_spread_px,
            alpha,
            min_alpha,
            zorder,
            label,
            replace_idx,
            protected_colormaps,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        categories,
        colors,
        nx = 600,
        ny = 400,
        x_range = None,
        y_range = None,
        how = "eq_hist",
        spread_px = 0,
        dynspread = false,
        max_spread_px = 3,
        alpha = 1.0,
        min_alpha = 0.15,
        zorder = None,
        label = None,
        replace_idx = None,
        protected_colormaps = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_datashade_categorical(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        categories: &Bound<'_, PyAny>,
        colors: Vec<[u8; 4]>,
        nx: usize,
        ny: usize,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        how: &str,
        spread_px: usize,
        dynspread: bool,
        max_spread_px: usize,
        alpha: f64,
        min_alpha: f64,
        zorder: Option<i32>,
        label: Option<String>,
        replace_idx: Option<usize>,
        protected_colormaps: Option<Vec<String>>,
    ) -> PyResult<(f64, f64, u64, String, usize, bool)> {
        self.impl_add_datashade_categorical(
            axes_id,
            x,
            y,
            categories,
            colors,
            nx,
            ny,
            x_range,
            y_range,
            how,
            spread_px,
            dynspread,
            max_spread_px,
            alpha,
            min_alpha,
            zorder,
            label,
            replace_idx,
            protected_colormaps,
        )
    }

    #[pyo3(signature = (
        axes_id,
        lon0,
        lat0,
        lon1,
        lat1,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = None,
        n_points = None,
        n_arrows = None,
        arrow_size = None,
        endpoint_markers = None,
        marker_size = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_great_circle(
        &mut self,
        axes_id: usize,
        lon0: f64,
        lat0: f64,
        lon1: f64,
        lat1: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: Option<f64>,
        n_points: Option<usize>,
        n_arrows: Option<usize>,
        arrow_size: Option<f64>,
        endpoint_markers: Option<bool>,
        marker_size: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<f64> {
        self.impl_add_great_circle(
            axes_id,
            lon0,
            lat0,
            lon1,
            lat1,
            color,
            linewidth,
            linestyle,
            alpha,
            n_points,
            n_arrows,
            arrow_size,
            endpoint_markers,
            marker_size,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        lons,
        lats,
        radius_km,
        color = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        n_points = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tissot(
        &mut self,
        axes_id: usize,
        lons: Vec<f64>,
        lats: Vec<f64>,
        radius_km: f64,
        color: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        n_points: Option<usize>,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        self.impl_add_tissot(
            axes_id, lons, lats, radius_km, color, edgecolor, edgewidth, alpha, n_points, zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x_frac = None,
        y_frac = None,
        size_frac = None,
        label = None,
        color = None,
        accent_color = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_north_arrow(
        &mut self,
        axes_id: usize,
        x_frac: Option<f64>,
        y_frac: Option<f64>,
        size_frac: Option<f64>,
        label: Option<String>,
        color: Option<&str>,
        accent_color: Option<&str>,
    ) -> PyResult<()> {
        self.impl_add_north_arrow(
            axes_id,
            x_frac,
            y_frac,
            size_frac,
            label,
            color,
            accent_color,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x_frac = None,
        y_frac = None,
        length = None,
        units = None,
        color = None,
        bg_color = None,
        segments = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_scalebar(
        &mut self,
        axes_id: usize,
        x_frac: Option<f64>,
        y_frac: Option<f64>,
        length: Option<f64>,
        units: Option<&str>,
        color: Option<&str>,
        bg_color: Option<&str>,
        segments: Option<usize>,
    ) -> PyResult<f64> {
        self.impl_add_geo_scalebar(
            axes_id, x_frac, y_frac, length, units, color, bg_color, segments,
        )
    }

    #[pyo3(signature = (
        axes_id,
        codes,
        x_values,
        y_values,
        n_bins = 3,
        palette = "stevens_blue_pink",
        custom_colors = None,
        binning = "quantile",
        x_breaks = None,
        y_breaks = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        show_legend = true,
        legend_shape = "diamond",
        legend_bounds = None,
        legend_loc = "lower left",
        legend_size = 0.26,
        x_label = "X",
        y_label = "Y",
        legend_fontsize = None,
        legend_bg_color = None,
        zorder = None,
        resolution = "110m",
        cache_dir = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_country_bivariate_choropleth(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        codes: Vec<String>,
        x_values: Vec<f64>,
        y_values: Vec<f64>,
        n_bins: usize,
        palette: &str,
        custom_colors: Option<Vec<Vec<String>>>,
        binning: &str,
        x_breaks: Option<Vec<f64>>,
        y_breaks: Option<Vec<f64>>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        show_legend: bool,
        legend_shape: &str,
        legend_bounds: Option<[f64; 4]>,
        legend_loc: &str,
        legend_size: f64,
        x_label: &str,
        y_label: &str,
        legend_fontsize: Option<f64>,
        legend_bg_color: Option<&str>,
        zorder: Option<i32>,
        resolution: &str,
        cache_dir: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        self.impl_add_country_bivariate_choropleth(
            py,
            axes_id,
            codes,
            x_values,
            y_values,
            n_bins,
            palette,
            custom_colors,
            binning,
            x_breaks,
            y_breaks,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            show_legend,
            legend_shape,
            legend_bounds,
            legend_loc,
            legend_size,
            x_label,
            y_label,
            legend_fontsize,
            legend_bg_color,
            zorder,
            resolution,
            cache_dir,
        )
    }

    #[pyo3(signature = (
        axes_id,
        geojson,
        x_property,
        y_property,
        n_bins = 3,
        palette = "stevens_blue_pink",
        custom_colors = None,
        binning = "quantile",
        x_breaks = None,
        y_breaks = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        show_legend = true,
        legend_shape = "diamond",
        legend_bounds = None,
        legend_loc = "lower left",
        legend_size = 0.26,
        x_label = "X",
        y_label = "Y",
        legend_fontsize = None,
        legend_bg_color = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geojson_bivariate_choropleth(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        geojson: &str,
        x_property: &str,
        y_property: &str,
        n_bins: usize,
        palette: &str,
        custom_colors: Option<Vec<Vec<String>>>,
        binning: &str,
        x_breaks: Option<Vec<f64>>,
        y_breaks: Option<Vec<f64>>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        show_legend: bool,
        legend_shape: &str,
        legend_bounds: Option<[f64; 4]>,
        legend_loc: &str,
        legend_size: f64,
        x_label: &str,
        y_label: &str,
        legend_fontsize: Option<f64>,
        legend_bg_color: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.impl_add_geojson_bivariate_choropleth(
            py,
            axes_id,
            geojson,
            x_property,
            y_property,
            n_bins,
            palette,
            custom_colors,
            binning,
            x_breaks,
            y_breaks,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            show_legend,
            legend_shape,
            legend_bounds,
            legend_loc,
            legend_size,
            x_label,
            y_label,
            legend_fontsize,
            legend_bg_color,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        rings_per_feature,
        x_values,
        y_values,
        n_bins = 3,
        palette = "stevens_blue_pink",
        custom_colors = None,
        binning = "quantile",
        x_breaks = None,
        y_breaks = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        show_legend = true,
        legend_shape = "diamond",
        legend_bounds = None,
        legend_loc = "lower left",
        legend_size = 0.26,
        x_label = "X",
        y_label = "Y",
        legend_fontsize = None,
        legend_bg_color = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rings_bivariate_choropleth(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        rings_per_feature: Vec<Vec<Vec<(f64, f64)>>>,
        x_values: Vec<f64>,
        y_values: Vec<f64>,
        n_bins: usize,
        palette: &str,
        custom_colors: Option<Vec<Vec<String>>>,
        binning: &str,
        x_breaks: Option<Vec<f64>>,
        y_breaks: Option<Vec<f64>>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        show_legend: bool,
        legend_shape: &str,
        legend_bounds: Option<[f64; 4]>,
        legend_loc: &str,
        legend_size: f64,
        x_label: &str,
        y_label: &str,
        legend_fontsize: Option<f64>,
        legend_bg_color: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.impl_add_rings_bivariate_choropleth(
            py,
            axes_id,
            rings_per_feature,
            x_values,
            y_values,
            n_bins,
            palette,
            custom_colors,
            binning,
            x_breaks,
            y_breaks,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            show_legend,
            legend_shape,
            legend_bounds,
            legend_loc,
            legend_size,
            x_label,
            y_label,
            legend_fontsize,
            legend_bg_color,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        codes,
        values,
        color_codes = None,
        color_values = None,
        kind = "dorling",
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        max_iter = 450,
        padding = 0.0,
        area_scale = 0.24,
        show_background = true,
        show_labels = false,
        label_fontsize = 7.0,
        grid_size = 48,
        diffusion_passes = 3,
        zorder = None,
        resolution = "110m",
        cache_dir = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_country_cartogram(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        codes: Vec<String>,
        values: Vec<f64>,
        color_codes: Option<Vec<String>>,
        color_values: Option<Vec<f64>>,
        kind: &str,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        max_iter: usize,
        padding: f64,
        area_scale: f64,
        show_background: bool,
        show_labels: bool,
        label_fontsize: f64,
        grid_size: usize,
        diffusion_passes: usize,
        zorder: Option<i32>,
        resolution: &str,
        cache_dir: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        self.impl_add_country_cartogram(
            py,
            axes_id,
            codes,
            values,
            color_codes,
            color_values,
            kind,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            max_iter,
            padding,
            area_scale,
            show_background,
            show_labels,
            label_fontsize,
            grid_size,
            diffusion_passes,
            zorder,
            resolution,
            cache_dir,
        )
    }

    #[pyo3(signature = (
        axes_id,
        geojson,
        value_property,
        color_property = None,
        label_property = None,
        kind = "dorling",
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        max_iter = 450,
        padding = 0.0,
        area_scale = 0.24,
        show_background = true,
        show_labels = false,
        label_fontsize = 7.0,
        grid_size = 48,
        diffusion_passes = 3,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geojson_cartogram(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        geojson: &str,
        value_property: &str,
        color_property: Option<&str>,
        label_property: Option<&str>,
        kind: &str,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        max_iter: usize,
        padding: f64,
        area_scale: f64,
        show_background: bool,
        show_labels: bool,
        label_fontsize: f64,
        grid_size: usize,
        diffusion_passes: usize,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.impl_add_geojson_cartogram(
            py,
            axes_id,
            geojson,
            value_property,
            color_property,
            label_property,
            kind,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            max_iter,
            padding,
            area_scale,
            show_background,
            show_labels,
            label_fontsize,
            grid_size,
            diffusion_passes,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        rings_per_feature,
        values,
        color_values = None,
        labels = None,
        kind = "dorling",
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        max_iter = 450,
        padding = 0.0,
        area_scale = 0.24,
        show_background = true,
        show_labels = false,
        label_fontsize = 7.0,
        grid_size = 48,
        diffusion_passes = 3,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rings_cartogram(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        rings_per_feature: Vec<Vec<Vec<(f64, f64)>>>,
        values: Vec<f64>,
        color_values: Option<Vec<f64>>,
        labels: Option<Vec<String>>,
        kind: &str,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        max_iter: usize,
        padding: f64,
        area_scale: f64,
        show_background: bool,
        show_labels: bool,
        label_fontsize: f64,
        grid_size: usize,
        diffusion_passes: usize,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.impl_add_rings_cartogram(
            py,
            axes_id,
            rings_per_feature,
            values,
            color_values,
            labels,
            kind,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            max_iter,
            padding,
            area_scale,
            show_background,
            show_labels,
            label_fontsize,
            grid_size,
            diffusion_passes,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        extent,
        bounds,
        inset_projection = None,
        edgecolor = None,
        facecolor = None,
        fill_alpha = 0.14,
        linewidth = 1.2,
        dashed = false,
        show_connectors = true,
        title = None,
        copy_parent_layers = true,
        show_coastlines = None,
        show_borders = None,
        show_graticules = None,
        show_labels = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_inset_zoom(
        &mut self,
        axes_id: usize,
        extent: [f64; 4],
        bounds: [f64; 4],
        inset_projection: Option<&str>,
        edgecolor: Option<&str>,
        facecolor: Option<&str>,
        fill_alpha: f64,
        linewidth: f64,
        dashed: bool,
        show_connectors: bool,
        title: Option<String>,
        copy_parent_layers: bool,
        show_coastlines: Option<bool>,
        show_borders: Option<bool>,
        show_graticules: Option<bool>,
        show_labels: bool,
    ) -> PyResult<usize> {
        self.impl_add_geo_inset_zoom(
            axes_id,
            extent,
            bounds,
            inset_projection,
            edgecolor,
            facecolor,
            fill_alpha,
            linewidth,
            dashed,
            show_connectors,
            title,
            copy_parent_layers,
            show_coastlines,
            show_borders,
            show_graticules,
            show_labels,
        )
    }

    pub fn to_svg(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_export_svg::render_svg(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (backend = None))]
    pub fn to_svg_with_backend(&self, py: Python<'_>, backend: Option<&str>) -> PyResult<String> {
        self.impl_to_svg_with_backend(py, backend)
    }

    #[pyo3(signature = (standalone = true, svg_passthrough = false))]
    pub fn to_typst(
        &self,
        py: Python<'_>,
        standalone: bool,
        svg_passthrough: bool,
    ) -> PyResult<String> {
        let spec = &self.spec;
        let opts = plotato_export_typst::TypstExportOptions {
            standalone,
            svg_passthrough,
        };
        py.detach(|| {
            plotato_export_typst::render_typst_with_options(spec, opts).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (standalone = false))]
    pub fn to_typst_svg_passthrough(&self, py: Python<'_>, standalone: bool) -> PyResult<String> {
        self.to_typst(py, standalone, true)
    }

    #[pyo3(signature = (compress = true))]
    pub fn to_pdf<'py>(&self, py: Python<'py>, compress: bool) -> PyResult<Bound<'py, PyBytes>> {
        let spec = &self.spec;
        let bytes = py
            .detach(|| {
                plotato_export_pdf::render_pdf_with_compression(spec, compress)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (backend = None, compress = true))]
    pub fn to_pdf_with_backend(
        &self,
        py: Python<'_>,
        backend: Option<&str>,
        compress: bool,
    ) -> PyResult<Py<PyBytes>> {
        self.impl_to_pdf_with_backend(py, backend, compress)
    }

    #[pyo3(signature = (dpi = None))]
    pub fn to_png<'py>(&self, py: Python<'py>, dpi: Option<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        let opts = plotato_core::RenderOptions::quality(eff_dpi);
        let bytes = py
            .detach(|| {
                plotato_render_wgpu::render_png_auto_with_options(spec, &opts)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (dpi = None, backend = None))]
    pub fn to_png_with_backend(
        &self,
        py: Python<'_>,
        dpi: Option<f64>,
        backend: Option<&str>,
    ) -> PyResult<Py<PyBytes>> {
        self.impl_to_png_with_backend(py, dpi, backend)
    }

    #[pyo3(signature = (dpi = None, compression = None, backend = None, alpha = None))]
    pub fn to_tiff(
        &self,
        py: Python<'_>,
        dpi: Option<f64>,
        compression: Option<&str>,
        backend: Option<&str>,
        alpha: Option<bool>,
    ) -> PyResult<Py<PyBytes>> {
        self.impl_to_tiff(py, dpi, compression, backend, alpha)
    }

    #[pyo3(signature = (dpi = None, fast = None, backend = None))]
    pub fn to_rgba<'py>(
        &self,
        py: Python<'py>,
        dpi: Option<f64>,
        fast: Option<bool>,
        backend: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        self.impl_to_rgba(py, dpi, fast, backend)
    }

    pub fn to_html(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_wasm::render_interactive_html(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (include_js = true, facecolor = None, linked_brush = false))]
    pub fn to_embed_html(
        &self,
        py: Python<'_>,
        include_js: bool,
        facecolor: Option<&str>,
        linked_brush: bool,
    ) -> PyResult<String> {
        self.impl_to_embed_html(py, include_js, facecolor, linked_brush)
    }

    /// Atomically apply an RFC 6902 JSON Patch string in place to this figure's `FigureSpec`.
    pub fn apply_patch(&mut self, patch_json: &str) -> PyResult<()> {
        let patch: serde_json::Value =
            serde_json::from_str(patch_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        // Entries created by `copy` get a fresh id (and no provenance) as soon as that op
        // runs, so later ops in the same patch already treat them as distinct entries.
        let (candidate, _) = plotato_core::json_patch_candidate_with_entry_ids(
            &self.spec,
            &patch,
            self.next_legend_entry_id,
            &self.seen_entry_ids_by_legend,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.check_legend_ids(&candidate)
            .map_err(PyValueError::new_err)?;
        self.spec = candidate;
        self.sync_next_colorbar_id();
        Ok(())
    }

    /// Fast direct in-place mutation of series `x`, `y`, and/or `z` arrays without JSON
    /// serialization round-trips (for 60 FPS interactive slider callbacks).
    #[pyo3(signature = (axes_id, series_idx, x = None, y = None, z = None))]
    pub fn patch_series_data(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        x: Option<&Bound<'_, PyAny>>,
        y: Option<&Bound<'_, PyAny>>,
        z: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.impl_patch_series_data(axes_id, series_idx, x, y, z)
    }

    /// Fast direct in-place mutation of `PatchSpec::Polygon` points or `PatchSpec::Arrow`
    /// coordinates without JSON serialization round-trips.
    #[pyo3(signature = (axes_id, patch_idx, points = None, arrow_xy = None, arrow_xytext = None))]
    pub fn patch_patch_geometry(
        &mut self,
        axes_id: usize,
        patch_idx: usize,
        points: Option<&Bound<'_, PyAny>>,
        arrow_xy: Option<(f64, f64)>,
        arrow_xytext: Option<(f64, f64)>,
    ) -> PyResult<()> {
        self.impl_patch_patch_geometry(axes_id, patch_idx, points, arrow_xy, arrow_xytext)
    }

    pub fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| spec.to_json().map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    /// Read-only metadata-only JSON representation of the figure specification with all
    /// series data arrays stripped empty while preserving exact axes/series ordering, indices,
    /// styling, config, theme, grid, patches, annotations, and guides.
    ///
    /// Tagged with `"__plotato_meta_only__": true`, which `from_json` and `restore_from_json`
    /// reject so stripped payloads can never overwrite live figure data.
    pub fn spec_meta_json(&self, py: Python<'_>) -> PyResult<String> {
        self.impl_spec_meta_json(py)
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

    pub fn axes_projection(&self, axes_id: usize) -> Option<&'static str> {
        self.impl_axes_projection(axes_id)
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

    pub fn axes_has_labeled_mappable_or_panel(&self, axes_ids: Vec<usize>) -> bool {
        self.impl_axes_has_labeled_mappable_or_panel(axes_ids)
    }

    /// Remove any existing `GuideSpec::Legend` attached to `GuideTarget::Axes(axes_id)`
    /// at the given location string without roundtripping the full spec through JSON.
    pub fn remove_axes_legend_at(&mut self, axes_id: usize, loc: &str) -> PyResult<bool> {
        self.impl_remove_axes_legend_at(axes_id, loc)
    }

    /// Apply cheap in-place pre-render fixups directly in Rust memory and report whether
    /// Python's full JSON-based `_sync_spec_for_render` still has work to do.
    pub fn apply_fast_render_sync(&mut self, is_mosaic: bool) -> bool {
        self.impl_apply_fast_render_sync(is_mosaic)
    }

    #[getter]
    pub fn schema_version(&self) -> u32 {
        self.spec.schema_version
    }

    #[getter]
    pub fn spec_version(&self) -> &str {
        &self.spec.spec_version
    }

    #[staticmethod]
    pub fn from_json(py: Python<'_>, json: &str) -> PyResult<Self> {
        let spec = py
            .detach(|| {
                export_compose::reject_meta_only_spec(json)?;
                let spec = FigureSpec::from_json(json).map_err(|e| e.to_string())?;
                spec.validate().map_err(|e| e.to_string())?;
                Ok::<FigureSpec, String>(spec)
            })
            .map_err(PyValueError::new_err)?;
        Self::check_legend_id_capacity(&spec, None).map_err(PyValueError::new_err)?;
        Ok(Self::from_spec(spec))
    }

    /// Return all axes IDs recursively (top-level axes, twins, panels, insets) in exact DFS order.
    pub fn all_axes_ids(&self) -> Vec<usize> {
        self.spec.all_axes_ids()
    }

    /// Return `(nrows, ncols, dpi, [(ax_id, (row, col, rowspan, colspan), is_3d, [(panel_side, panel_ax_id), ...]), ...])`
    /// for zero-JSON Python `Figure` construction after native Rust composition.
    #[allow(clippy::type_complexity)]
    pub fn compose_meta(
        &self,
    ) -> (
        usize,
        usize,
        f64,
        Vec<(
            usize,
            (usize, usize, usize, usize),
            bool,
            Vec<(String, usize)>,
        )>,
    ) {
        self.impl_compose_meta()
    }

    /// Compose a recursive Python tree (`FigureHandle`, `None`, or `("h"|"v", children, ratios)`)
    /// directly in Rust without JSON serialization overhead.
    #[staticmethod]
    #[pyo3(signature = (
        tree,
        abc = None,
        abc_loc = None,
        suptitle = None,
        collect_legends = None,
        wspace_pt = None,
        hspace_pt = None,
        size_in = None,
        theme = None,
        align_labels = None,
        align_row_titles = None,
        share_x = None,
        share_y = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compose_tree(
        tree: &Bound<'_, PyAny>,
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
    ) -> PyResult<Self> {
        Self::impl_compose_tree(
            tree,
            abc,
            abc_loc,
            suptitle,
            collect_legends,
            wspace_pt,
            hspace_pt,
            size_in,
            theme,
            align_labels,
            align_row_titles,
            share_x,
            share_y,
        )
    }

    /// Compose a 2D list of rows of optional `FigureHandle`s (supports rectangular and jagged
    /// rows, with `None` as an empty spacer) directly in Rust.
    #[staticmethod]
    #[pyo3(signature = (
        handles_2d,
        width_ratios = None,
        height_ratios = None,
        abc = None,
        abc_loc = None,
        suptitle = None,
        collect_legends = None,
        wspace_pt = None,
        hspace_pt = None,
        size_in = None,
        theme = None,
        align_labels = None,
        align_row_titles = None,
        share_x = None,
        share_y = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compose_grid(
        handles_2d: Vec<Vec<Option<PyRef<'_, FigureHandle>>>>,
        width_ratios: Option<Vec<f64>>,
        height_ratios: Option<Vec<f64>>,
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
    ) -> PyResult<Self> {
        Self::impl_compose_grid(
            handles_2d,
            width_ratios,
            height_ratios,
            abc,
            abc_loc,
            suptitle,
            collect_legends,
            wspace_pt,
            hspace_pt,
            size_in,
            theme,
            align_labels,
            align_row_titles,
            share_x,
            share_y,
        )
    }

    /// Replace this handle's `FigureSpec` in place from JSON, preserving Python handle
    /// identity across all axes, twins, panels, and insets attached to the figure.
    pub fn restore_from_json(&mut self, py: Python<'_>, json: &str) -> PyResult<()> {
        let spec = py
            .detach(|| {
                export_compose::reject_meta_only_spec(json)?;
                let spec = FigureSpec::from_json(json).map_err(|e| e.to_string())?;
                spec.validate().map_err(|e| e.to_string())?;
                Ok::<FigureSpec, String>(spec)
            })
            .map_err(PyValueError::new_err)?;
        self.check_legend_ids(&spec)
            .map_err(PyValueError::new_err)?;
        self.spec = spec;
        self.sync_next_colorbar_id();
        Ok(())
    }

    /// Remove annotations at the given 0-based indices on `axes_id` in place.
    pub fn remove_axes_annotations_at(
        &mut self,
        axes_id: usize,
        indices: Vec<usize>,
    ) -> PyResult<usize> {
        self.impl_remove_axes_annotations_at(axes_id, indices)
    }

    pub fn layout_json(&self, py: Python<'_>) -> PyResult<String> {
        self.impl_layout_json(py)
    }

    #[pyo3(signature = (
        journal = None,
        strict = false,
        cvd = true,
        cvd_severity = 1.0,
        min_font_pt = None,
        min_contrast = 3.0,
        min_series_contrast = 1.5,
        min_cvd_delta_e = 12.0,
        journal_spec_json = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn check_json(
        &self,
        py: Python<'_>,
        journal: Option<String>,
        strict: bool,
        cvd: bool,
        cvd_severity: f64,
        min_font_pt: Option<f64>,
        min_contrast: f64,
        min_series_contrast: f64,
        min_cvd_delta_e: f64,
        journal_spec_json: Option<String>,
    ) -> PyResult<String> {
        self.impl_check_json(
            py,
            journal,
            strict,
            cvd,
            cvd_severity,
            min_font_pt,
            min_contrast,
            min_series_contrast,
            min_cvd_delta_e,
            journal_spec_json,
        )
    }

    #[pyo3(signature = (kind = "deuteranopia", severity = 1.0, dpi = None))]
    pub fn to_cvd_png<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        severity: f64,
        dpi: Option<f64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.impl_to_cvd_png(py, kind, severity, dpi)
    }

    #[pyo3(signature = (severity = 1.0, dpi = 120.0))]
    pub fn cvd_preview(&self, py: Python<'_>, severity: f64, dpi: f64) -> PyResult<FigureHandle> {
        self.impl_cvd_preview(py, severity, dpi)
    }

    #[pyo3(signature = (title = None))]
    pub fn show(&self, py: Python<'_>, title: Option<&str>) -> PyResult<()> {
        #[cfg(feature = "in-process-window")]
        {
            let spec = self.spec.clone();
            let title_owned = title.map(str::to_owned);
            py.detach(move || plotato_window::show_figure(spec, title_owned.as_deref()))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
        #[cfg(not(feature = "in-process-window"))]
        {
            let _ = (py, title);
            Err(PyRuntimeError::new_err(
                "in-process gpui window is disabled in _plotato (use fig.show() which launches standalone plotato-view, or build with --features in-process-window)",
            ))
        }
    }

    pub fn set_series_color(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> PyResult<bool> {
        self.impl_set_series_color(axes_id, series_indices, r, g, b, a)
    }

    pub fn set_scatter_facecolors(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        rgba: Vec<(f32, f32, f32, f32)>,
    ) -> PyResult<Option<(Vec<usize>, Option<Vec<Vec<usize>>>)>> {
        self.impl_set_scatter_facecolors(axes_id, series_idx, rgba)
    }

    #[pyo3(signature = (axes_id, series_indices, sizes, split_masks = None))]
    pub fn set_scatter_sizes(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        sizes: &Bound<'_, PyAny>,
        split_masks: Option<Vec<Vec<usize>>>,
    ) -> PyResult<bool> {
        self.impl_set_scatter_sizes(axes_id, series_indices, sizes, split_masks)
    }

    #[pyo3(signature = (axes_id, series_indices, offsets, split_masks = None))]
    pub fn set_scatter_offsets(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        offsets: &Bound<'_, PyAny>,
        split_masks: Option<Vec<Vec<usize>>>,
    ) -> PyResult<bool> {
        self.impl_set_scatter_offsets(axes_id, series_indices, offsets, split_masks)
    }

    pub fn set_inset_bounds(
        &mut self,
        host_axes_id: usize,
        inset_axes_id: usize,
        bounds: [f64; 4],
    ) -> PyResult<bool> {
        self.impl_set_inset_bounds(host_axes_id, inset_axes_id, bounds)
    }

    pub fn inherit_geo_projection(
        &mut self,
        host_axes_id: usize,
        target_axes_id: usize,
    ) -> PyResult<bool> {
        self.impl_inherit_geo_projection(host_axes_id, target_axes_id)
    }

    pub fn axes_1d_series_colors_labels(
        &self,
        axes_id: usize,
    ) -> PyResult<Vec<(String, Option<String>)>> {
        self.impl_axes_1d_series_colors_labels(axes_id)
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

    pub fn remove_axes(&mut self, axes_id: usize) -> bool {
        self.impl_remove_axes(axes_id)
    }

    pub fn set_axes_cell(
        &mut self,
        axes_id: usize,
        row: usize,
        col: usize,
        rowspan: usize,
        colspan: usize,
    ) -> PyResult<bool> {
        self.impl_set_axes_cell(axes_id, row, col, rowspan, colspan)
    }

    #[pyo3(signature = (
        axes_id,
        kind = "schmidt",
        grid_spacing_deg = 10.0,
        major_spacing_deg = Some(30.0),
        show_grid = true,
        show_cardinals = true,
        show_azimuth_ticks = false,
        azimuth_tick_spacing_deg = 30.0,
        n_pts = 121,
        primitive_color = None,
        primitive_linewidth = 1.35,
        grid_color = None,
        grid_linewidth = 0.45,
        grid_alpha = 0.34,
        major_grid_alpha = 0.56,
        cardinal_fontsize = 10.0,
        facecolor = None,
        zorder = 2
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_grid(
        &mut self,
        axes_id: usize,
        kind: &str,
        grid_spacing_deg: f64,
        major_spacing_deg: Option<f64>,
        show_grid: bool,
        show_cardinals: bool,
        show_azimuth_ticks: bool,
        azimuth_tick_spacing_deg: f64,
        n_pts: usize,
        primitive_color: Option<&str>,
        primitive_linewidth: f64,
        grid_color: Option<&str>,
        grid_linewidth: f64,
        grid_alpha: f32,
        major_grid_alpha: f32,
        cardinal_fontsize: f64,
        facecolor: Option<&str>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stereonet_grid(
            axes_id,
            kind,
            grid_spacing_deg,
            major_spacing_deg,
            show_grid,
            show_cardinals,
            show_azimuth_ticks,
            azimuth_tick_spacing_deg,
            n_pts,
            primitive_color,
            primitive_linewidth,
            grid_color,
            grid_linewidth,
            grid_alpha,
            major_grid_alpha,
            cardinal_fontsize,
            facecolor,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        strikes_deg,
        dips_deg,
        kind = "schmidt",
        n_pts = 121,
        color = None,
        cycle_colors = false,
        linewidth = 1.35,
        linestyle = "-",
        alpha = 0.92,
        label = None,
        show_poles = false,
        pole_marker = "o",
        pole_markersize = 30.0,
        zorder = 8
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_planes(
        &mut self,
        axes_id: usize,
        strikes_deg: &Bound<'_, PyAny>,
        dips_deg: &Bound<'_, PyAny>,
        kind: &str,
        n_pts: usize,
        color: Option<&str>,
        cycle_colors: bool,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_poles: bool,
        pole_marker: &str,
        pole_markersize: f64,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stereonet_planes(
            axes_id,
            strikes_deg,
            dips_deg,
            kind,
            n_pts,
            color,
            cycle_colors,
            linewidth,
            linestyle,
            alpha,
            label,
            show_poles,
            pole_marker,
            pole_markersize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        trends_deg,
        plunges_deg,
        kind = "schmidt",
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        marker = "o",
        markersize = 36.0,
        edgecolor = None,
        edgewidth = 0.75,
        alpha = 0.95,
        label = None,
        point_labels = None,
        label_fontsize = 8.0,
        zorder = 10,
        from_strike_dip = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_poles(
        &mut self,
        axes_id: usize,
        trends_deg: &Bound<'_, PyAny>,
        plunges_deg: &Bound<'_, PyAny>,
        kind: &str,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: &str,
        markersize: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        point_labels: Option<Vec<String>>,
        label_fontsize: f64,
        zorder: i32,
        from_strike_dip: bool,
    ) -> PyResult<()> {
        self.sci_add_stereonet_poles(
            axes_id,
            trends_deg,
            plunges_deg,
            kind,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            markersize,
            edgecolor,
            edgewidth,
            alpha,
            label,
            point_labels,
            label_fontsize,
            zorder,
            from_strike_dip,
        )
    }

    #[pyo3(signature = (
        axes_id,
        trend_deg,
        plunge_deg,
        half_angle_deg,
        kind = "schmidt",
        n_pts = 121,
        color = None,
        linewidth = 1.35,
        linestyle = "--",
        alpha = 0.92,
        label = None,
        zorder = 8
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_small_circle(
        &mut self,
        axes_id: usize,
        trend_deg: f64,
        plunge_deg: f64,
        half_angle_deg: f64,
        kind: &str,
        n_pts: usize,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stereonet_small_circle(
            axes_id,
            trend_deg,
            plunge_deg,
            half_angle_deg,
            kind,
            n_pts,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        directions = None,
        kind = "wulff",
        show_grid = true,
        grid_spacing_deg = 15.0,
        show_vertex_labels = true,
        label_001 = "[001]",
        label_101 = "[101]",
        label_111 = "[111]",
        n_arc_pts = 96,
        edge_color = None,
        edge_linewidth = 1.35,
        grid_color = None,
        grid_alpha = 0.34,
        facecolor = None,
        vertex_fontsize = 10.0,
        color_by_ipf = true,
        color = None,
        marker = "o",
        markersize = 38.0,
        edgecolor = None,
        edgewidth = 0.75,
        alpha = 0.95,
        label = None,
        direction_labels = None,
        label_fontsize = 8.0,
        zorder = 4
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ipf_triangle(
        &mut self,
        axes_id: usize,
        directions: Option<&Bound<'_, PyAny>>,
        kind: &str,
        show_grid: bool,
        grid_spacing_deg: f64,
        show_vertex_labels: bool,
        label_001: &str,
        label_101: &str,
        label_111: &str,
        n_arc_pts: usize,
        edge_color: Option<&str>,
        edge_linewidth: f64,
        grid_color: Option<&str>,
        grid_alpha: f32,
        facecolor: Option<&str>,
        vertex_fontsize: f64,
        color_by_ipf: bool,
        color: Option<&str>,
        marker: &str,
        markersize: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        direction_labels: Option<Vec<String>>,
        label_fontsize: f64,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_ipf_triangle(
            axes_id,
            directions,
            kind,
            show_grid,
            grid_spacing_deg,
            show_vertex_labels,
            label_001,
            label_101,
            label_111,
            n_arc_pts,
            edge_color,
            edge_linewidth,
            grid_color,
            grid_alpha,
            facecolor,
            vertex_fontsize,
            color_by_ipf,
            color,
            marker,
            markersize,
            edgecolor,
            edgewidth,
            alpha,
            label,
            direction_labels,
            label_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        resistance_circles = None,
        reactance_arcs = None,
        admittance_grid = false,
        vswr_circles = None,
        show_labels = true,
        show_vswr_labels = true,
        border_color = None,
        border_linewidth = 1.25,
        grid_color = None,
        grid_linewidth = 0.65,
        grid_alpha = 0.65,
        admittance_color = None,
        admittance_linewidth = 0.55,
        admittance_linestyle = "--",
        admittance_alpha = 0.38,
        vswr_color = None,
        vswr_linewidth = 0.85,
        vswr_linestyle = "--",
        vswr_alpha = 0.78,
        label_color = None,
        label_fontsize = 7.8,
        curve_samples = 160
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_smith_grid(
        &mut self,
        axes_id: usize,
        resistance_circles: Option<&Bound<'_, PyAny>>,
        reactance_arcs: Option<&Bound<'_, PyAny>>,
        admittance_grid: bool,
        vswr_circles: Option<&Bound<'_, PyAny>>,
        show_labels: bool,
        show_vswr_labels: bool,
        border_color: Option<&str>,
        border_linewidth: f64,
        grid_color: Option<&str>,
        grid_linewidth: f64,
        grid_alpha: f32,
        admittance_color: Option<&str>,
        admittance_linewidth: f64,
        admittance_linestyle: &str,
        admittance_alpha: f32,
        vswr_color: Option<&str>,
        vswr_linewidth: f64,
        vswr_linestyle: &str,
        vswr_alpha: f32,
        label_color: Option<&str>,
        label_fontsize: f64,
        curve_samples: usize,
    ) -> PyResult<()> {
        self.sci_add_smith_grid(
            axes_id,
            resistance_circles,
            reactance_arcs,
            admittance_grid,
            vswr_circles,
            show_labels,
            show_vswr_labels,
            border_color,
            border_linewidth,
            grid_color,
            grid_linewidth,
            grid_alpha,
            admittance_color,
            admittance_linewidth,
            admittance_linestyle,
            admittance_alpha,
            vswr_color,
            vswr_linewidth,
            vswr_linestyle,
            vswr_alpha,
            label_color,
            label_fontsize,
            curve_samples,
        )
    }

    #[pyo3(signature = (
        axes_id,
        z_real,
        z_imag,
        z0 = 50.0,
        color = None,
        linewidth = 1.8,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        marker = "none",
        markersize = 4.0,
        freq_markers = None,
        freq_marker_size = 36.0,
        freq_marker_shape = "o",
        freq_label_fontsize = 7.8,
        show_start_marker = true,
        show_end_marker = true,
        endpoint_marker_size = 48.0,
        start_label = None,
        end_label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_smith_impedance(
        &mut self,
        axes_id: usize,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        z0: f64,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        marker: &str,
        markersize: f64,
        freq_markers: Option<Vec<(usize, String)>>,
        freq_marker_size: f64,
        freq_marker_shape: &str,
        freq_label_fontsize: f64,
        show_start_marker: bool,
        show_end_marker: bool,
        endpoint_marker_size: f64,
        start_label: Option<String>,
        end_label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Vec<(f64, f64)>> {
        self.sci_add_smith_impedance(
            axes_id,
            z_real,
            z_imag,
            z0,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            marker,
            markersize,
            freq_markers,
            freq_marker_size,
            freq_marker_shape,
            freq_label_fontsize,
            show_start_marker,
            show_end_marker,
            endpoint_marker_size,
            start_label,
            end_label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        p_bottom = 1050.0,
        p_top = 100.0,
        p_ref = 1000.0,
        skew_deg = 45.0,
        tlim = (-40.0, 50.0),
        pressure_levels = None,
        isotherms = None,
        dry_adiabats = None,
        moist_adiabats = None,
        mixing_ratios = None,
        mixing_ratio_p_top = 400.0,
        show_isobars = true,
        show_isotherms = true,
        highlight_zero_isotherm = true,
        show_dry_adiabats = true,
        show_moist_adiabats = true,
        show_mixing_ratios = true,
        show_labels = true,
        curve_steps = 80,
        isobar_color = None,
        isotherm_color = None,
        zero_isotherm_color = None,
        dry_adiabat_color = None,
        moist_adiabat_color = None,
        mixing_ratio_color = None,
        label_fontsize = 7.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_skewt_grid(
        &mut self,
        axes_id: usize,
        p_bottom: f64,
        p_top: f64,
        p_ref: f64,
        skew_deg: f64,
        tlim: (f64, f64),
        pressure_levels: Option<&Bound<'_, PyAny>>,
        isotherms: Option<&Bound<'_, PyAny>>,
        dry_adiabats: Option<&Bound<'_, PyAny>>,
        moist_adiabats: Option<&Bound<'_, PyAny>>,
        mixing_ratios: Option<&Bound<'_, PyAny>>,
        mixing_ratio_p_top: f64,
        show_isobars: bool,
        show_isotherms: bool,
        highlight_zero_isotherm: bool,
        show_dry_adiabats: bool,
        show_moist_adiabats: bool,
        show_mixing_ratios: bool,
        show_labels: bool,
        curve_steps: usize,
        isobar_color: Option<&str>,
        isotherm_color: Option<&str>,
        zero_isotherm_color: Option<&str>,
        dry_adiabat_color: Option<&str>,
        moist_adiabat_color: Option<&str>,
        mixing_ratio_color: Option<&str>,
        label_fontsize: f64,
    ) -> PyResult<()> {
        self.sci_add_skewt_grid(
            axes_id,
            p_bottom,
            p_top,
            p_ref,
            skew_deg,
            tlim,
            pressure_levels,
            isotherms,
            dry_adiabats,
            moist_adiabats,
            mixing_ratios,
            mixing_ratio_p_top,
            show_isobars,
            show_isotherms,
            highlight_zero_isotherm,
            show_dry_adiabats,
            show_moist_adiabats,
            show_mixing_ratios,
            show_labels,
            curve_steps,
            isobar_color,
            isotherm_color,
            zero_isotherm_color,
            dry_adiabat_color,
            moist_adiabat_color,
            mixing_ratio_color,
            label_fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        pressure_hpa,
        temp_c,
        dewpoint_c = None,
        p_ref = 1000.0,
        skew_deg = 45.0,
        temp_color = None,
        dewpoint_color = None,
        parcel_color = None,
        cape_color = None,
        cin_color = None,
        cape_alpha = 0.22,
        cin_alpha = 0.18,
        linewidth = 2.0,
        parcel_linewidth = 1.4,
        show_parcel = false,
        shade_cape = false,
        shade_cin = false,
        show_lcl_marker = false,
        show_legend = true,
        temp_label = None,
        dewpoint_label = None,
        parcel_label = None,
        zorder = 10
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_skewt_sounding(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        pressure_hpa: &Bound<'_, PyAny>,
        temp_c: &Bound<'_, PyAny>,
        dewpoint_c: Option<&Bound<'_, PyAny>>,
        p_ref: f64,
        skew_deg: f64,
        temp_color: Option<&str>,
        dewpoint_color: Option<&str>,
        parcel_color: Option<&str>,
        cape_color: Option<&str>,
        cin_color: Option<&str>,
        cape_alpha: f32,
        cin_alpha: f32,
        linewidth: f64,
        parcel_linewidth: f64,
        show_parcel: bool,
        shade_cape: bool,
        shade_cin: bool,
        show_lcl_marker: bool,
        show_legend: bool,
        temp_label: Option<String>,
        dewpoint_label: Option<String>,
        parcel_label: Option<String>,
        zorder: i32,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_skewt_sounding(
            py,
            axes_id,
            pressure_hpa,
            temp_c,
            dewpoint_c,
            p_ref,
            skew_deg,
            temp_color,
            dewpoint_color,
            parcel_color,
            cape_color,
            cin_color,
            cape_alpha,
            cin_alpha,
            linewidth,
            parcel_linewidth,
            show_parcel,
            shade_cape,
            shade_cin,
            show_lcl_marker,
            show_legend,
            temp_label,
            dewpoint_label,
            parcel_label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        distance_rings = None,
        n_radial_rays = 12,
        show_ring_labels = true,
        ring_label_angle_deg = 45.0,
        disk_facecolor = None,
        disk_face_alpha = 0.12,
        boundary_color = None,
        boundary_linewidth = 1.4,
        grid_color = None,
        grid_linewidth = 0.65,
        grid_alpha = 0.38,
        grid_linestyle = "--",
        horocycles = None,
        horocycle_color = None,
        horocycle_linewidth = 0.85,
        horocycle_alpha = 0.55,
        tiling = None,
        origin = None,
        pad = 0.08,
        n_circle_pts = 180
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_poincare_grid(
        &mut self,
        axes_id: usize,
        distance_rings: Option<&Bound<'_, PyAny>>,
        n_radial_rays: usize,
        show_ring_labels: bool,
        ring_label_angle_deg: f64,
        disk_facecolor: Option<&str>,
        disk_face_alpha: f32,
        boundary_color: Option<&str>,
        boundary_linewidth: f64,
        grid_color: Option<&str>,
        grid_linewidth: f64,
        grid_alpha: f32,
        grid_linestyle: &str,
        horocycles: Option<Vec<(f64, f64)>>,
        horocycle_color: Option<&str>,
        horocycle_linewidth: f64,
        horocycle_alpha: f32,
        tiling: Option<&Bound<'_, PyAny>>,
        origin: Option<(f64, f64)>,
        pad: f64,
        n_circle_pts: usize,
    ) -> PyResult<()> {
        self.sci_add_poincare_grid(
            axes_id,
            distance_rings,
            n_radial_rays,
            show_ring_labels,
            ring_label_angle_deg,
            disk_facecolor,
            disk_face_alpha,
            boundary_color,
            boundary_linewidth,
            grid_color,
            grid_linewidth,
            grid_alpha,
            grid_linestyle,
            horocycles,
            horocycle_color,
            horocycle_linewidth,
            horocycle_alpha,
            tiling,
            origin,
            pad,
            n_circle_pts,
        )
    }

    #[pyo3(signature = (
        axes_id,
        edges,
        color = None,
        colors = None,
        linewidth = 1.2,
        linestyle = "-",
        alpha = 0.82,
        n_pts = 48,
        origin = None,
        label = None,
        zorder = 10
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_poincare_geodesics(
        &mut self,
        axes_id: usize,
        edges: &Bound<'_, PyAny>,
        color: Option<&str>,
        colors: Option<Vec<String>>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        n_pts: usize,
        origin: Option<(f64, f64)>,
        label: Option<String>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_poincare_geodesics(
            axes_id, edges, color, colors, linewidth, linestyle, alpha, n_pts, origin, label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        nodes,
        labels = None,
        color = None,
        colors = None,
        marker = "o",
        marker_size = 42.0,
        scale_by_conformal_factor = false,
        min_marker_size = 6.0,
        edgecolor = None,
        edgewidth = 0.8,
        alpha = 0.95,
        label = None,
        show_labels = true,
        label_fontsize = 8.0,
        label_color = None,
        label_offset = 0.045,
        origin = None,
        zorder = 15
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_poincare_nodes(
        &mut self,
        axes_id: usize,
        nodes: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        color: Option<&str>,
        colors: Option<Vec<String>>,
        marker: &str,
        marker_size: f64,
        scale_by_conformal_factor: bool,
        min_marker_size: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        show_labels: bool,
        label_fontsize: f64,
        label_color: Option<&str>,
        label_offset: f64,
        origin: Option<(f64, f64)>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_poincare_nodes(
            axes_id,
            nodes,
            labels,
            color,
            colors,
            marker,
            marker_size,
            scale_by_conformal_factor,
            min_marker_size,
            edgecolor,
            edgewidth,
            alpha,
            label,
            show_labels,
            label_fontsize,
            label_color,
            label_offset,
            origin,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        azim_deg = -45.0,
        elev_deg = 20.0,
        labels = None,
        show_grid = true,
        grid_steps = 5,
        edge_color = None,
        front_edge_width = 1.25,
        back_edge_width = 0.95,
        back_edge_alpha = 0.55,
        grid_color = None,
        grid_width = 0.55,
        grid_alpha = 0.24,
        label_color = None,
        label_fontsize = 9.5,
        pad_frac = 0.22
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quaternary_frame(
        &mut self,
        axes_id: usize,
        azim_deg: f64,
        elev_deg: f64,
        labels: Option<[String; 4]>,
        show_grid: bool,
        grid_steps: usize,
        edge_color: Option<&str>,
        front_edge_width: f64,
        back_edge_width: f64,
        back_edge_alpha: f32,
        grid_color: Option<&str>,
        grid_width: f64,
        grid_alpha: f32,
        label_color: Option<&str>,
        label_fontsize: f64,
        pad_frac: f64,
    ) -> PyResult<()> {
        self.sci_add_quaternary_frame(
            axes_id,
            azim_deg,
            elev_deg,
            labels,
            show_grid,
            grid_steps,
            edge_color,
            front_edge_width,
            back_edge_width,
            back_edge_alpha,
            grid_color,
            grid_width,
            grid_alpha,
            label_color,
            label_fontsize,
            pad_frac,
        )
    }

    #[pyo3(signature = (
        axes_id,
        a,
        b,
        c,
        d,
        azim_deg = -45.0,
        elev_deg = 20.0,
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        sizes = None,
        marker_size = 36.0,
        marker = "o",
        edgecolor = None,
        edgewidth = 0.6,
        alpha = 0.9,
        label = None,
        drop_lines = false,
        drop_line_color = None,
        drop_line_width = 0.7,
        drop_line_style = ":",
        drop_line_alpha = 0.45,
        depth_size_scale = 0.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quaternary_scatter(
        &mut self,
        axes_id: usize,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        c: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        azim_deg: f64,
        elev_deg: f64,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        sizes: Option<&Bound<'_, PyAny>>,
        marker_size: f64,
        marker: &str,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        drop_lines: bool,
        drop_line_color: Option<&str>,
        drop_line_width: f64,
        drop_line_style: &str,
        drop_line_alpha: f32,
        depth_size_scale: f64,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        self.sci_add_quaternary_scatter(
            axes_id,
            a,
            b,
            c,
            d,
            azim_deg,
            elev_deg,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            sizes,
            marker_size,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            drop_lines,
            drop_line_color,
            drop_line_width,
            drop_line_style,
            drop_line_alpha,
            depth_size_scale,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        a,
        b,
        c,
        d,
        azim_deg = -45.0,
        elev_deg = 20.0,
        color = None,
        linewidth = 1.5,
        linestyle = "-",
        marker = "none",
        markersize = 4.5,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quaternary_line(
        &mut self,
        axes_id: usize,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        c: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        azim_deg: f64,
        elev_deg: f64,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        marker: &str,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        self.sci_add_quaternary_line(
            axes_id, a, b, c, d, azim_deg, elev_deg, color, linewidth, linestyle, marker,
            markersize, alpha, label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_ids,
        segments,
        axis = "x",
        diagonal_slash_size = 0.015,
        apply_ratios = true
    ))]
    pub fn configure_broken_axes(
        &mut self,
        axes_ids: Vec<usize>,
        segments: &Bound<'_, PyAny>,
        axis: &str,
        diagonal_slash_size: f64,
        apply_ratios: bool,
    ) -> PyResult<Vec<f64>> {
        self.sci_configure_broken_axes(axes_ids, segments, axis, diagonal_slash_size, apply_ratios)
    }

    #[pyo3(signature = (
        axes_id,
        pathways,
        brackets = None,
        connector_style = "dashed",
        level_width = 0.42,
        level_linewidth = 3.2,
        connector_linewidth = 1.35,
        connector_alpha = 0.85,
        smooth_samples = 32,
        show_values = true,
        show_labels = true,
        value_decimals = 1,
        show_sign = false,
        units = Some("kcal/mol".to_string()),
        energy_label = "Relative free energy",
        energy_symbol = r"\Delta G",
        label_fontsize = 8.5,
        value_fontsize = 8.0,
        bracket_fontsize = 8.0,
        bracket_color = None,
        bracket_linewidth = 1.0,
        bracket_head_size = 5.5,
        show_zero_line = false,
        show_transition_state_dagger = true,
        show_legend = true,
        clean_axes = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_energy_diagram(
        &mut self,
        axes_id: usize,
        pathways: &Bound<'_, PyAny>,
        brackets: Option<&Bound<'_, PyAny>>,
        connector_style: &str,
        level_width: f64,
        level_linewidth: f64,
        connector_linewidth: f64,
        connector_alpha: f32,
        smooth_samples: usize,
        show_values: bool,
        show_labels: bool,
        value_decimals: usize,
        show_sign: bool,
        units: Option<String>,
        energy_label: &str,
        energy_symbol: &str,
        label_fontsize: f64,
        value_fontsize: f64,
        bracket_fontsize: f64,
        bracket_color: Option<&str>,
        bracket_linewidth: f64,
        bracket_head_size: f64,
        show_zero_line: bool,
        show_transition_state_dagger: bool,
        show_legend: bool,
        clean_axes: bool,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.sci_add_energy_diagram(
            axes_id,
            pathways,
            brackets,
            connector_style,
            level_width,
            level_linewidth,
            connector_linewidth,
            connector_alpha,
            smooth_samples,
            show_values,
            show_labels,
            value_decimals,
            show_sign,
            units,
            energy_label,
            energy_symbol,
            label_fontsize,
            value_fontsize,
            bracket_fontsize,
            bracket_color,
            bracket_linewidth,
            bracket_head_size,
            show_zero_line,
            show_transition_state_dagger,
            show_legend,
            clean_axes,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        ppm,
        intensity,
        color = None,
        linewidth = 1.1,
        invert_x = true,
        auto_pick_peaks = true,
        peak_prominence = None,
        peak_min_distance_ppm = None,
        max_peaks = 12,
        peak_label_decimals = 2,
        peak_label_fontsize = 7.5,
        peak_color = None,
        integrals = None,
        integral_reference_area = None,
        integral_color = None,
        integral_linewidth = 1.2,
        integral_y_offset_frac = 0.08,
        integral_height_frac = 0.30,
        multiplets = None,
        multiplet_color = None,
        multiplet_linewidth = 0.9,
        show_baseline = true,
        label = None,
        xlabel = None,
        ylabel = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_nmr_spectrum(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        ppm: &Bound<'_, PyAny>,
        intensity: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        invert_x: bool,
        auto_pick_peaks: bool,
        peak_prominence: Option<f64>,
        peak_min_distance_ppm: Option<f64>,
        max_peaks: usize,
        peak_label_decimals: usize,
        peak_label_fontsize: f64,
        peak_color: Option<&str>,
        integrals: Option<&Bound<'_, PyAny>>,
        integral_reference_area: Option<f64>,
        integral_color: Option<&str>,
        integral_linewidth: f64,
        integral_y_offset_frac: f64,
        integral_height_frac: f64,
        multiplets: Option<&Bound<'_, PyAny>>,
        multiplet_color: Option<&str>,
        multiplet_linewidth: f64,
        show_baseline: bool,
        label: Option<String>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_nmr_spectrum(
            py,
            axes_id,
            ppm,
            intensity,
            color,
            linewidth,
            invert_x,
            auto_pick_peaks,
            peak_prominence,
            peak_min_distance_ppm,
            max_peaks,
            peak_label_decimals,
            peak_label_fontsize,
            peak_color,
            integrals,
            integral_reference_area,
            integral_color,
            integral_linewidth,
            integral_y_offset_frac,
            integral_height_frac,
            multiplets,
            multiplet_color,
            multiplet_linewidth,
            show_baseline,
            label,
            xlabel,
            ylabel,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        wavenumber_cm1,
        response,
        mode = "transmittance",
        color = None,
        linewidth = 1.2,
        invert_x = true,
        show_functional_groups = true,
        functional_groups = None,
        band_alpha = 0.13,
        auto_pick_peaks = true,
        peak_prominence = None,
        peak_min_distance_cm1 = None,
        max_peaks = 10,
        peak_label_fontsize = 7.5,
        peak_color = None,
        label = None,
        xlabel = None,
        ylabel = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ir_spectrum(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        wavenumber_cm1: &Bound<'_, PyAny>,
        response: &Bound<'_, PyAny>,
        mode: &str,
        color: Option<&str>,
        linewidth: f64,
        invert_x: bool,
        show_functional_groups: bool,
        functional_groups: Option<&Bound<'_, PyAny>>,
        band_alpha: f32,
        auto_pick_peaks: bool,
        peak_prominence: Option<f64>,
        peak_min_distance_cm1: Option<f64>,
        max_peaks: usize,
        peak_label_fontsize: f64,
        peak_color: Option<&str>,
        label: Option<String>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ir_spectrum(
            py,
            axes_id,
            wavenumber_cm1,
            response,
            mode,
            color,
            linewidth,
            invert_x,
            show_functional_groups,
            functional_groups,
            band_alpha,
            auto_pick_peaks,
            peak_prominence,
            peak_min_distance_cm1,
            max_peaks,
            peak_label_fontsize,
            peak_color,
            label,
            xlabel,
            ylabel,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        query_mz,
        query_int,
        ref_mz,
        ref_int,
        mz_tolerance = 0.02,
        query_matched_color = None,
        query_unmatched_color = None,
        ref_matched_color = None,
        ref_unmatched_color = None,
        matched_linewidth = 1.6,
        unmatched_linewidth = 1.0,
        unmatched_alpha = 0.55,
        show_cosine_badge = true,
        show_peak_labels = true,
        max_labels_per_side = 8,
        min_label_rel_intensity = 10.0,
        peak_label_decimals = 2,
        peak_label_fontsize = 7.5,
        neutral_losses = None,
        neutral_loss_color = None,
        query_label = None,
        ref_label = None,
        unmatched_label = None,
        xlabel = None,
        ylabel = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ms_mirror(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        query_mz: &Bound<'_, PyAny>,
        query_int: &Bound<'_, PyAny>,
        ref_mz: &Bound<'_, PyAny>,
        ref_int: &Bound<'_, PyAny>,
        mz_tolerance: f64,
        query_matched_color: Option<&str>,
        query_unmatched_color: Option<&str>,
        ref_matched_color: Option<&str>,
        ref_unmatched_color: Option<&str>,
        matched_linewidth: f64,
        unmatched_linewidth: f64,
        unmatched_alpha: f32,
        show_cosine_badge: bool,
        show_peak_labels: bool,
        max_labels_per_side: usize,
        min_label_rel_intensity: f64,
        peak_label_decimals: usize,
        peak_label_fontsize: f64,
        neutral_losses: Option<&Bound<'_, PyAny>>,
        neutral_loss_color: Option<&str>,
        query_label: Option<String>,
        ref_label: Option<String>,
        unmatched_label: Option<String>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ms_mirror(
            py,
            axes_id,
            query_mz,
            query_int,
            ref_mz,
            ref_int,
            mz_tolerance,
            query_matched_color,
            query_unmatched_color,
            ref_matched_color,
            ref_unmatched_color,
            matched_linewidth,
            unmatched_linewidth,
            unmatched_alpha,
            show_cosine_badge,
            show_peak_labels,
            max_labels_per_side,
            min_label_rel_intensity,
            peak_label_decimals,
            peak_label_fontsize,
            neutral_losses,
            neutral_loss_color,
            query_label,
            ref_label,
            unmatched_label,
            xlabel,
            ylabel,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        potential,
        current,
        convention = "iupac",
        cathodic_positive = false,
        color = None,
        linewidth = 1.8,
        alpha = 0.95,
        label = None,
        n_arrows_per_sweep = 2,
        arrow_positions = None,
        arrow_size = 7.0,
        annotate_peaks = true,
        show_e_half = true,
        show_zero_line = true,
        show_summary_badge = true,
        potential_unit = "V",
        current_unit = "mA",
        reference_electrode = None,
        label_fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_cyclic_voltammetry(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        potential: &Bound<'_, PyAny>,
        current: &Bound<'_, PyAny>,
        convention: &str,
        cathodic_positive: bool,
        color: Option<&str>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        n_arrows_per_sweep: usize,
        arrow_positions: Option<&Bound<'_, PyAny>>,
        arrow_size: f64,
        annotate_peaks: bool,
        show_e_half: bool,
        show_zero_line: bool,
        show_summary_badge: bool,
        potential_unit: &str,
        current_unit: &str,
        reference_electrode: Option<String>,
        label_fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_cyclic_voltammetry(
            py,
            axes_id,
            potential,
            current,
            convention,
            cathodic_positive,
            color,
            linewidth,
            alpha,
            label,
            n_arrows_per_sweep,
            arrow_positions,
            arrow_size,
            annotate_peaks,
            show_e_half,
            show_zero_line,
            show_summary_badge,
            potential_unit,
            current_unit,
            reference_electrode,
            label_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        z_real,
        z_imag,
        frequencies = None,
        negate_imag = true,
        color = None,
        linewidth = 1.6,
        markersize = 4.5,
        marker = "o",
        alpha = 0.95,
        label = None,
        annotate_frequencies = true,
        max_frequency_labels = 7,
        frequency_decade_tolerance = 0.30,
        fit_randles = false,
        randles_fit_max_z_real = None,
        fit_color = None,
        show_fit_badge = true,
        unit = r"$\Omega$",
        label_fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_nyquist(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        frequencies: Option<&Bound<'_, PyAny>>,
        negate_imag: bool,
        color: Option<&str>,
        linewidth: f64,
        markersize: f64,
        marker: &str,
        alpha: f32,
        label: Option<String>,
        annotate_frequencies: bool,
        max_frequency_labels: usize,
        frequency_decade_tolerance: f64,
        fit_randles: bool,
        randles_fit_max_z_real: Option<f64>,
        fit_color: Option<&str>,
        show_fit_badge: bool,
        unit: &str,
        label_fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_nyquist(
            py,
            axes_id,
            z_real,
            z_imag,
            frequencies,
            negate_imag,
            color,
            linewidth,
            markersize,
            marker,
            alpha,
            label,
            annotate_frequencies,
            max_frequency_labels,
            frequency_decade_tolerance,
            fit_randles,
            randles_fit_max_z_real,
            fit_color,
            show_fit_badge,
            unit,
            label_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        frequencies,
        z_real,
        z_imag,
        color = None,
        linewidth = 1.6,
        marker = "o",
        markersize = 3.5,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        show_grid = true,
        impedance_unit = r"$\Omega$",
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bode_magnitude(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        frequencies: &Bound<'_, PyAny>,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        marker: &str,
        markersize: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_grid: bool,
        impedance_unit: &str,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_bode(
            py,
            axes_id,
            frequencies,
            z_real,
            z_imag,
            false,
            color,
            linewidth,
            marker,
            markersize,
            linestyle,
            alpha,
            label,
            true,
            false,
            show_grid,
            impedance_unit,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        frequencies,
        z_real,
        z_imag,
        color = None,
        linewidth = 1.6,
        marker = "o",
        markersize = 3.5,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        negate_phase = true,
        show_45deg_line = false,
        show_grid = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bode_phase(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        frequencies: &Bound<'_, PyAny>,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        marker: &str,
        markersize: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        negate_phase: bool,
        show_45deg_line: bool,
        show_grid: bool,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_bode(
            py,
            axes_id,
            frequencies,
            z_real,
            z_imag,
            true,
            color,
            linewidth,
            marker,
            markersize,
            linestyle,
            alpha,
            label,
            negate_phase,
            show_45deg_line,
            show_grid,
            r"$\Omega$",
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        temperatures_k,
        rate_constants,
        mode = "arrhenius_ln",
        color = None,
        fit_color = None,
        marker_size = 38.0,
        linewidth = 1.8,
        show_confidence_band = true,
        confidence_level = 0.95,
        band_alpha = 0.20,
        show_badge = true,
        show_top_celsius_axis = true,
        top_celsius_ticks = None,
        data_label = None,
        fit_label = None,
        badge_fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_arrhenius(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        temperatures_k: &Bound<'_, PyAny>,
        rate_constants: &Bound<'_, PyAny>,
        mode: &str,
        color: Option<&str>,
        fit_color: Option<&str>,
        marker_size: f64,
        linewidth: f64,
        show_confidence_band: bool,
        confidence_level: f64,
        band_alpha: f32,
        show_badge: bool,
        show_top_celsius_axis: bool,
        top_celsius_ticks: Option<&Bound<'_, PyAny>>,
        data_label: Option<String>,
        fit_label: Option<String>,
        badge_fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_arrhenius(
            py,
            axes_id,
            temperatures_k,
            rate_constants,
            mode,
            color,
            fit_color,
            marker_size,
            linewidth,
            show_confidence_band,
            confidence_level,
            band_alpha,
            show_badge,
            show_top_celsius_axis,
            top_celsius_ticks,
            data_label,
            fit_label,
            badge_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x_alpha,
        x_beta,
        temperature,
        x0,
        color = None,
        linewidth = 1.8,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        show_endpoints = true,
        show_overall = true,
        overall_color = None,
        marker_size = 42.0,
        show_brackets = true,
        bracket_color = None,
        bracket_offset = 0.06,
        bracket_tick_height = 0.024,
        drop_y = None,
        alpha_phase_name = r"\alpha",
        beta_phase_name = r"\beta",
        overall_label = None,
        percent_decimals = 1,
        font_size = 8.5,
        ternary_scale = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tie_line(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x_alpha: f64,
        x_beta: f64,
        temperature: f64,
        x0: f64,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_endpoints: bool,
        show_overall: bool,
        overall_color: Option<&str>,
        marker_size: f64,
        show_brackets: bool,
        bracket_color: Option<&str>,
        bracket_offset: f64,
        bracket_tick_height: f64,
        drop_y: Option<f64>,
        alpha_phase_name: &str,
        beta_phase_name: &str,
        overall_label: Option<String>,
        percent_decimals: usize,
        font_size: f64,
        ternary_scale: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_tie_line(
            py,
            axes_id,
            x_alpha,
            x_beta,
            temperature,
            x0,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            show_endpoints,
            show_overall,
            overall_color,
            marker_size,
            show_brackets,
            bracket_color,
            bracket_offset,
            bracket_tick_height,
            drop_y,
            alpha_phase_name,
            beta_phase_name,
            overall_label,
            percent_decimals,
            font_size,
            ternary_scale,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        alpha_comp,
        beta_comp,
        overall_comp,
        color = None,
        linewidth = 1.8,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        show_endpoints = true,
        show_overall = true,
        overall_color = None,
        marker_size = 42.0,
        show_brackets = true,
        bracket_color = None,
        bracket_offset = 0.06,
        bracket_tick_height = 0.024,
        drop_y = None,
        alpha_phase_name = r"\alpha",
        beta_phase_name = r"\beta",
        overall_label = None,
        percent_decimals = 1,
        font_size = 8.5,
        ternary_scale = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ternary_tie_line(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        alpha_comp: (f64, f64, f64),
        beta_comp: (f64, f64, f64),
        overall_comp: (f64, f64, f64),
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_endpoints: bool,
        show_overall: bool,
        overall_color: Option<&str>,
        marker_size: f64,
        show_brackets: bool,
        bracket_color: Option<&str>,
        bracket_offset: f64,
        bracket_tick_height: f64,
        drop_y: Option<f64>,
        alpha_phase_name: &str,
        beta_phase_name: &str,
        overall_label: Option<String>,
        percent_decimals: usize,
        font_size: f64,
        ternary_scale: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ternary_tie_line(
            py,
            axes_id,
            alpha_comp,
            beta_comp,
            overall_comp,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            show_endpoints,
            show_overall,
            overall_color,
            marker_size,
            show_brackets,
            bracket_color,
            bracket_offset,
            bracket_tick_height,
            drop_y,
            alpha_phase_name,
            beta_phase_name,
            overall_label,
            percent_decimals,
            font_size,
            ternary_scale,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        atoms = None,
        bonds = None,
        preset = None,
        name = None,
        formula = None,
        placement = None,
        bond_color = None,
        bond_width = 1.6,
        bond_offset = 0.15,
        wedge_half_width = 0.11,
        dash_count = 6,
        label_trim = 0.24,
        font_size = 10.0,
        halo_color = None,
        halo_width = 2.8,
        show_terminal_carbons = true,
        show_all_carbons = false,
        cpk_coloring = true,
        color_bonds_by_atom = false,
        show_title = false,
        box_facecolor = None,
        box_edgecolor = None,
        box_edgewidth = 0.9,
        padding = 0.16,
        scale = 1.0,
        offset = (0.0, 0.0),
        auto_configure_axes = true,
        alpha = 1.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_molecule2d(
        &mut self,
        axes_id: usize,
        atoms: Option<&Bound<'_, PyAny>>,
        bonds: Option<&Bound<'_, PyAny>>,
        preset: Option<&str>,
        name: Option<String>,
        formula: Option<String>,
        placement: Option<&Bound<'_, PyAny>>,
        bond_color: Option<&str>,
        bond_width: f64,
        bond_offset: f64,
        wedge_half_width: f64,
        dash_count: usize,
        label_trim: f64,
        font_size: f64,
        halo_color: Option<&str>,
        halo_width: f64,
        show_terminal_carbons: bool,
        show_all_carbons: bool,
        cpk_coloring: bool,
        color_bonds_by_atom: bool,
        show_title: bool,
        box_facecolor: Option<&str>,
        box_edgecolor: Option<&str>,
        box_edgewidth: f64,
        padding: f64,
        scale: f64,
        offset: (f64, f64),
        auto_configure_axes: bool,
        alpha: f32,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.sci_add_molecule2d(
            axes_id,
            atoms,
            bonds,
            preset,
            name,
            formula,
            placement,
            bond_color,
            bond_width,
            bond_offset,
            wedge_half_width,
            dash_count,
            label_trim,
            font_size,
            halo_color,
            halo_width,
            show_terminal_carbons,
            show_all_carbons,
            cpk_coloring,
            color_bonds_by_atom,
            show_title,
            box_facecolor,
            box_edgecolor,
            box_edgewidth,
            padding,
            scale,
            offset,
            auto_configure_axes,
            alpha,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        brackets,
        color = None,
        text_color = None,
        linewidth = 0.9,
        linestyle = "-",
        fontsize = 8.5,
        font_weight = "normal",
        pvalue_format = "stars",
        tip_height_frac = 0.025,
        tier_step_frac = 0.09,
        base_offset_frac = 0.06,
        text_offset_frac = 0.015,
        top_headroom_frac = 0.08,
        hide_ns = false,
        alpha = 0.05,
        auto_expand_ylim = true,
        y_base = None,
        zorder = 15
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stat_brackets(
        &mut self,
        axes_id: usize,
        brackets: &Bound<'_, PyAny>,
        color: Option<&str>,
        text_color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        fontsize: f64,
        font_weight: &str,
        pvalue_format: &str,
        tip_height_frac: f64,
        tier_step_frac: f64,
        base_offset_frac: f64,
        text_offset_frac: f64,
        top_headroom_frac: f64,
        hide_ns: bool,
        alpha: f64,
        auto_expand_ylim: bool,
        y_base: Option<f64>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stat_brackets(
            axes_id,
            brackets,
            color,
            text_color,
            linewidth,
            linestyle,
            fontsize,
            font_weight,
            pvalue_format,
            tip_height_frac,
            tier_step_frac,
            base_offset_frac,
            text_offset_frac,
            top_headroom_frac,
            hide_ns,
            alpha,
            auto_expand_ylim,
            y_base,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        layout_or_data,
        orientation = "top",
        color = None,
        linewidth = 1.0,
        metric = "euclidean",
        method = "ward"
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_dendrogram(
        &mut self,
        axes_id: usize,
        layout_or_data: &Bound<'_, PyAny>,
        orientation: &str,
        color: Option<&str>,
        linewidth: f64,
        metric: &str,
        method: &str,
    ) -> PyResult<Vec<usize>> {
        self.sci_add_dendrogram(
            axes_id,
            layout_or_data,
            orientation,
            color,
            linewidth,
            metric,
            method,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        alpha_ci = 0.05,
        show_ci = true,
        ci_alpha = 0.18,
        show_censors = true,
        censor_size = 28.0,
        show_median = true,
        show_pvalue = true,
        linewidth = 2.0,
        fontsize = 8.5,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_kaplan_meier(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        alpha_ci: f64,
        show_ci: bool,
        ci_alpha: f32,
        show_censors: bool,
        censor_size: f64,
        show_median: bool,
        show_pvalue: bool,
        linewidth: f64,
        fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_kaplan_meier(
            py,
            axes_id,
            groups,
            alpha_ci,
            show_ci,
            ci_alpha,
            show_censors,
            censor_size,
            show_median,
            show_pvalue,
            linewidth,
            fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (axes_id, group_names, eval_times, counts, colors = None))]
    pub fn add_risk_table(
        &mut self,
        axes_id: usize,
        group_names: Vec<String>,
        eval_times: &Bound<'_, PyAny>,
        counts: Vec<Vec<usize>>,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.sci_add_risk_table(axes_id, group_names, eval_times, counts, colors)
    }

    #[pyo3(signature = (
        axes_id,
        curves,
        curve_points = 200,
        show_replicates = true,
        show_errorbars = true,
        use_sem = false,
        show_ic50_lines = true,
        show_ic50_badge = true,
        dose_unit = None,
        linewidth = 2.0,
        replicate_size = 18.0,
        mean_marker_size = 5.0,
        capsize = 3.0,
        fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_dose_response(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        curves: &Bound<'_, PyAny>,
        curve_points: usize,
        show_replicates: bool,
        show_errorbars: bool,
        use_sem: bool,
        show_ic50_lines: bool,
        show_ic50_badge: bool,
        dose_unit: Option<String>,
        linewidth: f64,
        replicate_size: f64,
        mean_marker_size: f64,
        capsize: f64,
        fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        self.sci_add_dose_response(
            py,
            axes_id,
            curves,
            curve_points,
            show_replicates,
            show_errorbars,
            use_sem,
            show_ic50_lines,
            show_ic50_badge,
            dose_unit,
            linewidth,
            replicate_size,
            mean_marker_size,
            capsize,
            fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        chroms,
        positions,
        pvalues,
        labels = None,
        chrom_order = None,
        chrom_gap = None,
        chrom_gap_frac = 0.015,
        min_p_clamp = 1e-300,
        max_neg_log10_p = None,
        genome_wide_p = 5e-8,
        suggestive_p = Some(1e-5),
        show_thresholds = true,
        colors = None,
        highlight_significant = true,
        highlight_color = None,
        marker_size = 12.0,
        sig_marker_size = 20.0,
        alpha = 0.85,
        top_n_labels = 10,
        label_p_thresh = None,
        clump_window_frac = 0.04,
        label_fontsize = 7.5,
        tick_rotation_x = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_manhattan(
        &mut self,
        axes_id: usize,
        chroms: Vec<String>,
        positions: &Bound<'_, PyAny>,
        pvalues: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        chrom_order: Option<Vec<String>>,
        chrom_gap: Option<f64>,
        chrom_gap_frac: f64,
        min_p_clamp: f64,
        max_neg_log10_p: Option<f64>,
        genome_wide_p: f64,
        suggestive_p: Option<f64>,
        show_thresholds: bool,
        colors: Option<Vec<String>>,
        highlight_significant: bool,
        highlight_color: Option<&str>,
        marker_size: f64,
        sig_marker_size: f64,
        alpha: f32,
        top_n_labels: usize,
        label_p_thresh: Option<f64>,
        clump_window_frac: f64,
        label_fontsize: f64,
        tick_rotation_x: f64,
    ) -> PyResult<()> {
        self.sci_add_manhattan(
            axes_id,
            chroms,
            positions,
            pvalues,
            labels,
            chrom_order,
            chrom_gap,
            chrom_gap_frac,
            min_p_clamp,
            max_neg_log10_p,
            genome_wide_p,
            suggestive_p,
            show_thresholds,
            colors,
            highlight_significant,
            highlight_color,
            marker_size,
            sig_marker_size,
            alpha,
            top_n_labels,
            label_p_thresh,
            clump_window_frac,
            label_fontsize,
            tick_rotation_x,
        )
    }

    #[pyo3(signature = (
        axes_id,
        chroms_top,
        pos_top,
        p_top,
        chroms_bottom,
        pos_bottom,
        p_bottom,
        labels_top = None,
        labels_bottom = None,
        chrom_order = None,
        chrom_gap = None,
        chrom_gap_frac = 0.015,
        min_p_clamp = 1e-300,
        max_neg_log10_p = None,
        genome_wide_p = 5e-8,
        suggestive_p = Some(1e-5),
        show_thresholds = true,
        top_colors = None,
        bottom_colors = None,
        highlight_significant = true,
        top_highlight_color = None,
        bottom_highlight_color = None,
        top_label = None,
        bottom_label = None,
        marker_size = 12.0,
        sig_marker_size = 20.0,
        alpha = 0.85,
        top_n_labels = 10,
        label_p_thresh = None,
        clump_window_frac = 0.04,
        label_fontsize = 7.5,
        tick_rotation_x = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_miami(
        &mut self,
        axes_id: usize,
        chroms_top: Vec<String>,
        pos_top: &Bound<'_, PyAny>,
        p_top: &Bound<'_, PyAny>,
        chroms_bottom: Vec<String>,
        pos_bottom: &Bound<'_, PyAny>,
        p_bottom: &Bound<'_, PyAny>,
        labels_top: Option<Vec<String>>,
        labels_bottom: Option<Vec<String>>,
        chrom_order: Option<Vec<String>>,
        chrom_gap: Option<f64>,
        chrom_gap_frac: f64,
        min_p_clamp: f64,
        max_neg_log10_p: Option<f64>,
        genome_wide_p: f64,
        suggestive_p: Option<f64>,
        show_thresholds: bool,
        top_colors: Option<Vec<String>>,
        bottom_colors: Option<Vec<String>>,
        highlight_significant: bool,
        top_highlight_color: Option<&str>,
        bottom_highlight_color: Option<&str>,
        top_label: Option<String>,
        bottom_label: Option<String>,
        marker_size: f64,
        sig_marker_size: f64,
        alpha: f32,
        top_n_labels: usize,
        label_p_thresh: Option<f64>,
        clump_window_frac: f64,
        label_fontsize: f64,
        tick_rotation_x: f64,
    ) -> PyResult<()> {
        self.sci_add_miami(
            axes_id,
            chroms_top,
            pos_top,
            p_top,
            chroms_bottom,
            pos_bottom,
            p_bottom,
            labels_top,
            labels_bottom,
            chrom_order,
            chrom_gap,
            chrom_gap_frac,
            min_p_clamp,
            max_neg_log10_p,
            genome_wide_p,
            suggestive_p,
            show_thresholds,
            top_colors,
            bottom_colors,
            highlight_significant,
            top_highlight_color,
            bottom_highlight_color,
            top_label,
            bottom_label,
            marker_size,
            sig_marker_size,
            alpha,
            top_n_labels,
            label_p_thresh,
            clump_window_frac,
            label_fontsize,
            tick_rotation_x,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        genes,
        pct_expressed,
        mean_expr,
        colormap = "Reds",
        color_norm = None,
        vmin = None,
        vmax = None,
        min_dot_size = 8.0,
        max_dot_size = 220.0,
        min_pct_threshold = 0.0,
        edgecolor = None,
        edgewidth = 0.55,
        alpha = 0.95,
        show_grid = true,
        gene_label_rotation = 45.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_scrna_dotplot(
        &mut self,
        axes_id: usize,
        groups: Vec<String>,
        genes: Vec<String>,
        pct_expressed: &Bound<'_, PyAny>,
        mean_expr: &Bound<'_, PyAny>,
        colormap: &str,
        color_norm: Option<&Bound<'_, PyAny>>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        min_dot_size: f64,
        max_dot_size: f64,
        min_pct_threshold: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        show_grid: bool,
        gene_label_rotation: f64,
        label: Option<String>,
    ) -> PyResult<()> {
        self.sci_add_scrna_dotplot(
            axes_id,
            groups,
            genes,
            pct_expressed,
            mean_expr,
            colormap,
            color_norm,
            vmin,
            vmax,
            min_dot_size,
            max_dot_size,
            min_pct_threshold,
            edgecolor,
            edgewidth,
            alpha,
            show_grid,
            gene_label_rotation,
            label,
        )
    }

    #[pyo3(signature = (
        bars_axes_id,
        matrix_axes_id,
        set_names,
        masks = None,
        sets = None,
        set_sizes_axes_id = None,
        sort_by = "frequency",
        min_count = 1,
        min_degree = 1,
        max_intersections = None,
        bar_color = None,
        set_size_color = None,
        active_dot_color = None,
        inactive_dot_color = None,
        stripe_color = None,
        stripe_alpha = 0.08,
        dot_size = 52.0,
        connector_linewidth = 2.0,
        bar_width = 0.62,
        show_counts = true,
        count_fontsize = 7.5,
        invert_set_size_x = true,
        show_set_labels_on_matrix = true,
        show_set_labels_on_bars = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_upset_panels(
        &mut self,
        py: Python<'_>,
        bars_axes_id: usize,
        matrix_axes_id: usize,
        set_names: Vec<String>,
        masks: Option<&Bound<'_, PyAny>>,
        sets: Option<&Bound<'_, PyAny>>,
        set_sizes_axes_id: Option<usize>,
        sort_by: &str,
        min_count: usize,
        min_degree: usize,
        max_intersections: Option<usize>,
        bar_color: Option<&str>,
        set_size_color: Option<&str>,
        active_dot_color: Option<&str>,
        inactive_dot_color: Option<&str>,
        stripe_color: Option<&str>,
        stripe_alpha: f32,
        dot_size: f64,
        connector_linewidth: f64,
        bar_width: f64,
        show_counts: bool,
        count_fontsize: f64,
        invert_set_size_x: bool,
        show_set_labels_on_matrix: bool,
        show_set_labels_on_bars: bool,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_upset_panels(
            py,
            bars_axes_id,
            matrix_axes_id,
            set_names,
            masks,
            sets,
            set_sizes_axes_id,
            sort_by,
            min_count,
            min_degree,
            max_intersections,
            bar_color,
            set_size_color,
            active_dot_color,
            inactive_dot_color,
            stripe_color,
            stripe_alpha,
            dot_size,
            connector_linewidth,
            bar_width,
            show_counts,
            count_fontsize,
            invert_set_size_x,
            show_set_labels_on_matrix,
            show_set_labels_on_bars,
        )
    }

    #[pyo3(signature = (
        axes_id,
        gene_name,
        exons,
        strand = "+",
        coverage_positions = None,
        coverage_depth = None,
        junctions = None,
        exon_color = None,
        utr_color = None,
        intron_color = None,
        coverage_color = None,
        coverage_alpha = 0.40,
        junction_color = None,
        junction_alpha = 0.88,
        min_junction_reads = 1,
        min_arc_linewidth = 0.9,
        max_arc_linewidth = 3.4,
        arc_samples = 40,
        chevron_spacing_frac = 0.065,
        show_junction_labels = true,
        show_gene_name = true,
        label_fontsize = 7.5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_gene_track(
        &mut self,
        axes_id: usize,
        gene_name: &str,
        exons: &Bound<'_, PyAny>,
        strand: &str,
        coverage_positions: Option<&Bound<'_, PyAny>>,
        coverage_depth: Option<&Bound<'_, PyAny>>,
        junctions: Option<&Bound<'_, PyAny>>,
        exon_color: Option<&str>,
        utr_color: Option<&str>,
        intron_color: Option<&str>,
        coverage_color: Option<&str>,
        coverage_alpha: f32,
        junction_color: Option<&str>,
        junction_alpha: f32,
        min_junction_reads: usize,
        min_arc_linewidth: f64,
        max_arc_linewidth: f64,
        arc_samples: usize,
        chevron_spacing_frac: f64,
        show_junction_labels: bool,
        show_gene_name: bool,
        label_fontsize: f64,
    ) -> PyResult<()> {
        self.sci_add_gene_track(
            axes_id,
            gene_name,
            exons,
            strand,
            coverage_positions,
            coverage_depth,
            junctions,
            exon_color,
            utr_color,
            intron_color,
            coverage_color,
            coverage_alpha,
            junction_color,
            junction_alpha,
            min_junction_reads,
            min_arc_linewidth,
            max_arc_linewidth,
            arc_samples,
            chevron_spacing_frac,
            show_junction_labels,
            show_gene_name,
            label_fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        pwm,
        alphabet = None,
        column_width = 0.86,
        start_position = 1,
        position_labels = None,
        sample_size = None,
        min_letter_height = 0.015,
        custom_colors = None,
        alpha = 0.96,
        show_grid = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_seqlogo(
        &mut self,
        axes_id: usize,
        pwm: &Bound<'_, PyAny>,
        alphabet: Option<&Bound<'_, PyAny>>,
        column_width: f64,
        start_position: i64,
        position_labels: Option<Vec<String>>,
        sample_size: Option<usize>,
        min_letter_height: f64,
        custom_colors: Option<HashMap<String, String>>,
        alpha: f32,
        show_grid: bool,
    ) -> PyResult<()> {
        self.sci_add_seqlogo(
            axes_id,
            pwm,
            alphabet,
            column_width,
            start_position,
            position_labels,
            sample_size,
            min_letter_height,
            custom_colors,
            alpha,
            show_grid,
        )
    }

    #[pyo3(signature = (
        axes_id,
        newick,
        layout = "rectangular",
        ladderize = true,
        use_branch_lengths = true,
        branch_color = None,
        branch_width = 1.25,
        show_tip_labels = true,
        tip_fontsize = 8.5,
        tip_color = None,
        show_support = true,
        min_support = 0.0,
        support_fontsize = 6.8,
        support_color = None,
        clade_highlights = None,
        highlight_alpha = 0.18,
        align_tip_labels = false,
        show_scale_bar = true,
        circular_start_deg = 90.0,
        circular_span_deg = 345.0,
        circular_inner_radius = 0.06,
        zorder = 4
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_phylo_tree(
        &mut self,
        axes_id: usize,
        newick: &str,
        layout: &str,
        ladderize: bool,
        use_branch_lengths: bool,
        branch_color: Option<&str>,
        branch_width: f64,
        show_tip_labels: bool,
        tip_fontsize: f64,
        tip_color: Option<&str>,
        show_support: bool,
        min_support: f64,
        support_fontsize: f64,
        support_color: Option<&str>,
        clade_highlights: Option<&Bound<'_, PyAny>>,
        highlight_alpha: f32,
        align_tip_labels: bool,
        show_scale_bar: bool,
        circular_start_deg: f64,
        circular_span_deg: f64,
        circular_inner_radius: f64,
        zorder: i32,
    ) -> PyResult<Vec<(String, f64, f64)>> {
        self.sci_add_phylo_tree(
            axes_id,
            newick,
            layout,
            ladderize,
            use_branch_lengths,
            branch_color,
            branch_width,
            show_tip_labels,
            tip_fontsize,
            tip_color,
            show_support,
            min_support,
            support_fontsize,
            support_color,
            clade_highlights,
            highlight_alpha,
            align_tip_labels,
            show_scale_bar,
            circular_start_deg,
            circular_span_deg,
            circular_inner_radius,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        patient_ids,
        change_pct,
        responses = None,
        sort_descending = true,
        bar_width = 0.78,
        alpha = 0.92,
        edgecolor = None,
        edgewidth = 0.45,
        pd_threshold = 20.0,
        pr_threshold = -30.0,
        show_thresholds = true,
        show_zero_line = true,
        show_threshold_labels = true,
        show_patient_labels = None,
        show_legend = true,
        clamp_pct = None,
        cr_color = None,
        pr_color = None,
        sd_color = None,
        pd_color = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_waterfall(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        patient_ids: Vec<String>,
        change_pct: &Bound<'_, PyAny>,
        responses: Option<Vec<Option<String>>>,
        sort_descending: bool,
        bar_width: f64,
        alpha: f32,
        edgecolor: Option<&str>,
        edgewidth: f64,
        pd_threshold: f64,
        pr_threshold: f64,
        show_thresholds: bool,
        show_zero_line: bool,
        show_threshold_labels: bool,
        show_patient_labels: Option<bool>,
        show_legend: bool,
        clamp_pct: Option<(f64, f64)>,
        cr_color: Option<&str>,
        pr_color: Option<&str>,
        sd_color: Option<&str>,
        pd_color: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_waterfall(
            py,
            axes_id,
            patient_ids,
            change_pct,
            responses,
            sort_descending,
            bar_width,
            alpha,
            edgecolor,
            edgewidth,
            pd_threshold,
            pr_threshold,
            show_thresholds,
            show_zero_line,
            show_threshold_labels,
            show_patient_labels,
            show_legend,
            clamp_pct,
            cr_color,
            pr_color,
            sd_color,
            pd_color,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        patients,
        sort_by_duration = true,
        bar_height = 0.68,
        alpha = 0.86,
        edgewidth = 0.45,
        marker_size = 46.0,
        arrow_length_frac = 0.055,
        arrow_head_length = 6.8,
        arrow_head_width = 5.2,
        cohort_colors = None,
        show_patient_labels = true,
        show_legend = true,
        time_unit = "months",
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_swimmer(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        patients: &Bound<'_, PyAny>,
        sort_by_duration: bool,
        bar_height: f64,
        alpha: f32,
        edgewidth: f64,
        marker_size: f64,
        arrow_length_frac: f64,
        arrow_head_length: f64,
        arrow_head_width: f64,
        cohort_colors: Option<Vec<String>>,
        show_patient_labels: bool,
        show_legend: bool,
        time_unit: &str,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_swimmer(
            py,
            axes_id,
            patients,
            sort_by_duration,
            bar_height,
            alpha,
            edgewidth,
            marker_size,
            arrow_length_frac,
            arrow_head_length,
            arrow_head_width,
            cohort_colors,
            show_patient_labels,
            show_legend,
            time_unit,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        gene_names,
        sample_names,
        alterations,
        sort_genes_by_freq = true,
        sort_samples_memo = true,
        col_gap = 0.14,
        row_gap = 0.18,
        mutation_height_frac = 0.42,
        background_color = None,
        show_frequency_labels = true,
        frequency_fontsize = 8.2,
        show_sample_labels = false,
        show_legend = true,
        custom_colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_oncoprint(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        gene_names: Vec<String>,
        sample_names: Vec<String>,
        alterations: &Bound<'_, PyAny>,
        sort_genes_by_freq: bool,
        sort_samples_memo: bool,
        col_gap: f64,
        row_gap: f64,
        mutation_height_frac: f64,
        background_color: Option<&str>,
        show_frequency_labels: bool,
        frequency_fontsize: f64,
        show_sample_labels: bool,
        show_legend: bool,
        custom_colors: Option<HashMap<String, String>>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_oncoprint(
            py,
            axes_id,
            gene_names,
            sample_names,
            alterations,
            sort_genes_by_freq,
            sort_samples_memo,
            col_gap,
            row_gap,
            mutation_height_frac,
            background_color,
            show_frequency_labels,
            frequency_fontsize,
            show_sample_labels,
            show_legend,
            custom_colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        phi,
        psi,
        labels = None,
        favored_region_color = None,
        favored_region_alpha = 0.36,
        allowed_region_color = None,
        allowed_region_alpha = 0.20,
        favored_point_color = None,
        allowed_point_color = None,
        outlier_point_color = None,
        marker_size = 18.0,
        outlier_marker_size = 32.0,
        point_alpha = 0.82,
        show_crosshairs = true,
        show_region_labels = true,
        label_outliers = true,
        show_legend = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ramachandran(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        phi: &Bound<'_, PyAny>,
        psi: &Bound<'_, PyAny>,
        labels: Option<Vec<Option<String>>>,
        favored_region_color: Option<&str>,
        favored_region_alpha: f32,
        allowed_region_color: Option<&str>,
        allowed_region_alpha: f32,
        favored_point_color: Option<&str>,
        allowed_point_color: Option<&str>,
        outlier_point_color: Option<&str>,
        marker_size: f64,
        outlier_marker_size: f64,
        point_alpha: f32,
        show_crosshairs: bool,
        show_region_labels: bool,
        label_outliers: bool,
        show_legend: bool,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ramachandran(
            py,
            axes_id,
            phi,
            psi,
            labels,
            favored_region_color,
            favored_region_alpha,
            allowed_region_color,
            allowed_region_alpha,
            favored_point_color,
            allowed_point_color,
            outlier_point_color,
            marker_size,
            outlier_marker_size,
            point_alpha,
            show_crosshairs,
            show_region_labels,
            label_outliers,
            show_legend,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        chromosomes,
        tracks = None,
        ribbons = None,
        ideogram_r_inner = 0.90,
        ideogram_r_outer = 1.00,
        gap_deg = 2.5,
        start_angle_deg = 90.0,
        ribbon_radius = None,
        bezier_tension = 0.18,
        ribbon_alpha = 0.45,
        bezier_steps = 28,
        tick_step = None,
        show_ticks = true,
        show_labels = true,
        label_fontsize = 8.5,
        tick_fontsize = 6.2
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_circos_ideogram(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        chromosomes: &Bound<'_, PyAny>,
        tracks: Option<&Bound<'_, PyAny>>,
        ribbons: Option<&Bound<'_, PyAny>>,
        ideogram_r_inner: f64,
        ideogram_r_outer: f64,
        gap_deg: f64,
        start_angle_deg: f64,
        ribbon_radius: Option<f64>,
        bezier_tension: f64,
        ribbon_alpha: f32,
        bezier_steps: usize,
        tick_step: Option<f64>,
        show_ticks: bool,
        show_labels: bool,
        label_fontsize: f64,
        tick_fontsize: f64,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_circos_ideogram(
            py,
            axes_id,
            chromosomes,
            tracks,
            ribbons,
            ideogram_r_inner,
            ideogram_r_outer,
            gap_deg,
            start_angle_deg,
            ribbon_radius,
            bezier_tension,
            ribbon_alpha,
            bezier_steps,
            tick_step,
            show_ticks,
            show_labels,
            label_fontsize,
            tick_fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        gate_polygon,
        gate_name = None,
        plot_mode = "scatter",
        x_logicle = None,
        y_logicle = None,
        transform_gate_vertices = false,
        gate_edgecolor = None,
        gate_facecolor = None,
        gate_fill_alpha = 0.14,
        gate_linewidth = 1.7,
        gate_linestyle = "-",
        gated_color = None,
        ungated_color = None,
        marker_size = 8.0,
        point_alpha = 0.62,
        hexbin_gridsize = 40,
        hexbin_colormap = "viridis",
        show_counts = false,
        label_fontsize = 8.8,
        show_legend = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_cytometry_gate(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        gate_polygon: &Bound<'_, PyAny>,
        gate_name: Option<String>,
        plot_mode: &str,
        x_logicle: Option<&Bound<'_, PyAny>>,
        y_logicle: Option<&Bound<'_, PyAny>>,
        transform_gate_vertices: bool,
        gate_edgecolor: Option<&str>,
        gate_facecolor: Option<&str>,
        gate_fill_alpha: f32,
        gate_linewidth: f64,
        gate_linestyle: &str,
        gated_color: Option<&str>,
        ungated_color: Option<&str>,
        marker_size: f64,
        point_alpha: f32,
        hexbin_gridsize: usize,
        hexbin_colormap: &str,
        show_counts: bool,
        label_fontsize: f64,
        show_legend: bool,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_cytometry_gate(
            py,
            axes_id,
            x,
            y,
            gate_polygon,
            gate_name,
            plot_mode,
            x_logicle,
            y_logicle,
            transform_gate_vertices,
            gate_edgecolor,
            gate_facecolor,
            gate_fill_alpha,
            gate_linewidth,
            gate_linestyle,
            gated_color,
            ungated_color,
            marker_size,
            point_alpha,
            hexbin_gridsize,
            hexbin_colormap,
            show_counts,
            label_fontsize,
            show_legend,
            zorder,
        )
    }

    #[pyo3(signature = (name, columns = 1.0, aspect = None))]
    pub fn apply_journal_preset(
        &mut self,
        name: &str,
        columns: f64,
        aspect: Option<f64>,
    ) -> PyResult<(f64, f64, f64)> {
        self.sci_apply_journal_preset(name, columns, aspect)
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        labels,
        obstacles = None,
        pad_pt = 2.5,
        point_pad_pt = 4.0,
        max_iter = 150,
        repel_force = 1.0,
        pull_force = 0.08,
        min_arrow_len_pt = 6.0,
        draw_arrows = true,
        arrow_color = None,
        arrow_width = 0.7,
        text_color = None,
        font_size = None,
        bold = false,
        clamp_to_box = true
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_adjusted_labels(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        labels: Vec<String>,
        obstacles: Option<&Bound<'_, PyAny>>,
        pad_pt: f64,
        point_pad_pt: f64,
        max_iter: usize,
        repel_force: f64,
        pull_force: f64,
        min_arrow_len_pt: f64,
        draw_arrows: bool,
        arrow_color: Option<&str>,
        arrow_width: f64,
        text_color: Option<&str>,
        font_size: Option<f64>,
        bold: bool,
        clamp_to_box: bool,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_adjusted_labels(
            py,
            axes_id,
            x,
            y,
            labels,
            obstacles,
            pad_pt,
            point_pad_pt,
            max_iter,
            repel_force,
            pull_force,
            min_arrow_len_pt,
            draw_arrows,
            arrow_color,
            arrow_width,
            text_color,
            font_size,
            bold,
            clamp_to_box,
        )
    }

    #[pyo3(signature = (
        axes_id,
        capacity = 4096,
        window = None,
        channels = 1,
        labels = None,
        colors = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        autoscale_y = true,
        y_pad = 0.08,
        y_hysteresis = 0.2,
        ylim = None,
        downsample = Some("minmax"),
        max_points = 2048
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn register_stream(
        &mut self,
        axes_id: usize,
        capacity: usize,
        window: Option<f64>,
        channels: usize,
        labels: Option<Vec<Option<String>>>,
        colors: Option<Vec<Option<String>>>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f64,
        autoscale_y: bool,
        y_pad: f64,
        y_hysteresis: f64,
        ylim: Option<(f64, f64)>,
        downsample: Option<&str>,
        max_points: usize,
    ) -> PyResult<u64> {
        self.impl_register_stream(
            axes_id,
            capacity,
            window,
            channels,
            labels,
            colors,
            linewidth,
            linestyle,
            alpha,
            autoscale_y,
            y_pad,
            y_hysteresis,
            ylim,
            downsample,
            max_points,
        )
    }

    pub fn stream_push(&mut self, stream_id: u64, x: f64, y: f64) -> PyResult<()> {
        self.impl_stream_push(stream_id, x, y)
    }

    pub fn stream_push_multi(
        &mut self,
        stream_id: u64,
        x: f64,
        ys: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.impl_stream_push_multi(stream_id, x, ys)
    }

    pub fn stream_push_batch(
        &mut self,
        stream_id: u64,
        xs: &Bound<'_, PyAny>,
        ys: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.impl_stream_push_batch(stream_id, xs, ys)
    }

    pub fn stream_push_batch_multi(
        &mut self,
        stream_id: u64,
        xs: &Bound<'_, PyAny>,
        ys: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.impl_stream_push_batch_multi(stream_id, xs, ys)
    }

    pub fn stream_clear(&mut self, stream_id: u64) -> PyResult<()> {
        self.impl_stream_clear(stream_id)
    }

    pub fn stream_len(&self, stream_id: u64) -> PyResult<usize> {
        self.impl_stream_len(stream_id)
    }

    pub fn stream_capacity(&self, stream_id: u64) -> PyResult<usize> {
        self.impl_stream_capacity(stream_id)
    }

    pub fn stream_channel_count(&self, stream_id: u64) -> PyResult<usize> {
        self.impl_stream_channel_count(stream_id)
    }

    pub fn stream_generation(&self, stream_id: u64) -> PyResult<u64> {
        self.impl_stream_generation(stream_id)
    }

    pub fn stream_total_pushed(&self, stream_id: u64) -> PyResult<u64> {
        self.impl_stream_total_pushed(stream_id)
    }

    pub fn stream_window_bounds(
        &mut self,
        stream_id: u64,
    ) -> PyResult<Option<((f64, f64), (f64, f64))>> {
        self.impl_stream_window_bounds(stream_id)
    }

    #[pyo3(signature = (target_points = None))]
    pub fn stream_sync(&mut self, target_points: Option<usize>) -> PyResult<(bool, bool, u64)> {
        self.impl_stream_sync(target_points)
    }

    #[pyo3(signature = (target_points = None))]
    pub fn stream_frame_delta_json(&mut self, target_points: Option<usize>) -> PyResult<String> {
        self.impl_stream_frame_delta_json(target_points)
    }

    #[pyo3(signature = (dpi = None, target_points = None))]
    pub fn stream_render_rgba<'py>(
        &mut self,
        py: Python<'py>,
        dpi: Option<f64>,
        target_points: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        self.impl_stream_render_rgba(py, dpi, target_points)
    }

    #[pyo3(signature = (dpi = None, target_points = None))]
    pub fn stream_render_png(
        &mut self,
        py: Python<'_>,
        dpi: Option<f64>,
        target_points: Option<usize>,
    ) -> PyResult<Py<PyBytes>> {
        self.impl_stream_render_png(py, dpi, target_points)
    }

    #[pyo3(signature = (target_points = None))]
    pub fn stream_render_svg(
        &mut self,
        py: Python<'_>,
        target_points: Option<usize>,
    ) -> PyResult<String> {
        self.impl_stream_render_svg(py, target_points)
    }

    pub fn stream_layout_solve_count(&self) -> u64 {
        self.stream_layout_solves
    }

    pub fn stream_invalidate_layout(&mut self) {
        self.cached_stream_layout = None;
    }

    #[pyo3(signature = (stream_id, target_points = None))]
    pub fn stream_snapshot_data(
        &mut self,
        stream_id: u64,
        target_points: Option<usize>,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
        self.impl_stream_snapshot_data(stream_id, target_points)
    }
}
