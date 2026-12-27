//! Figure construction, grid layout, projections, WCS, twins, panels, and insets.

use super::FigureHandle;
use super::helpers::prelude::*;
use super::helpers::*;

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
        Self::subplots(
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
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        let spec = configure_figure_grid(
            FigureSpec::subplots(nrows, ncols),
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
        )?;
        Ok(Self::from_spec(spec))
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
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        if cells.is_empty() {
            return Err(PyValueError::new_err("mosaic cells must not be empty"));
        }
        let theme = Theme::ultraplot();
        let grid = GridSpec::new(nrows, ncols, &theme);
        let mut axes = Vec::with_capacity(cells.len());
        for (id, (row, col, rowspan, colspan)) in cells.into_iter().enumerate() {
            if rowspan == 0 || colspan == 0 {
                return Err(PyValueError::new_err(format!(
                    "mosaic cell {id} has zero rowspan or colspan"
                )));
            }
            if row + rowspan > nrows || col + colspan > ncols {
                return Err(PyValueError::new_err(format!(
                    "mosaic cell {id} ({row}, {col}, {rowspan}, {colspan}) exceeds {nrows}x{ncols} grid"
                )));
            }
            axes.push(AxesSpec::new(
                id,
                GridCell {
                    row,
                    col,
                    rowspan,
                    colspan,
                },
            ));
        }
        let base_spec = FigureSpec {
            spec_version: plotato_core::FIGURE_SPEC_VERSION.to_string(),
            schema_version: plotato_core::FIGURE_SPEC_SCHEMA_VERSION,
            theme,
            size_in: None,
            dpi,
            grid,
            axes,
            guides: Vec::new(),
            suptitle: None,
            suptitle_color: None,
            suptitle_x: None,
            suptitle_y: None,
            suptitle_ha: None,
            suptitle_va: None,
            abc: None,
            annotations: Vec::new(),
            custom_colormaps: Default::default(),
            theme_override: None,
            text_mode: plotato_core::TextMode::default(),
            typst_preamble: None,
            interactive: None,
        };
        let spec = configure_figure_grid(
            base_spec,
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
        )?;
        Ok(Self::from_spec(spec))
    }

    pub fn set_theme_override(&mut self, overrides: &Bound<'_, PyAny>) -> PyResult<()> {
        let ov = parse_theme_override(overrides)?;
        if let Some(existing) = &mut self.spec.theme_override {
            if let Some(v) = ov.font_size {
                existing.font_size = Some(v);
            }
            if let Some(v) = ov.title_size {
                existing.title_size = Some(v);
            }
            if let Some(v) = ov.label_size {
                existing.label_size = Some(v);
            }
            if let Some(v) = ov.tick_label_size {
                existing.tick_label_size = Some(v);
            }
            if let Some(v) = ov.axes_linewidth {
                existing.axes_linewidth = Some(v);
            }
            if let Some(v) = ov.axes_edgecolor {
                existing.axes_edgecolor = Some(v);
            }
            if let Some(v) = ov.axes_facecolor {
                existing.axes_facecolor = Some(v);
            }
            if let Some(v) = ov.figure_facecolor {
                existing.figure_facecolor = Some(v);
            }
            if let Some(v) = ov.grid_color {
                existing.grid_color = Some(v);
            }
            if let Some(v) = ov.grid_alpha {
                existing.grid_alpha = Some(v);
            }
            if let Some(v) = ov.grid_linewidth {
                existing.grid_linewidth = Some(v);
            }
            if let Some(v) = ov.grid_minor_alpha {
                existing.grid_minor_alpha = Some(v);
            }
            if let Some(v) = ov.grid_linestyle {
                existing.grid_linestyle = Some(v);
            }
            if let Some(v) = ov.title_weight {
                existing.title_weight = Some(v);
            }
            if let Some(v) = ov.title_color {
                existing.title_color = Some(v);
            }
            if let Some(v) = ov.label_color {
                existing.label_color = Some(v);
            }
            if let Some(v) = ov.label_pad {
                existing.label_pad = Some(v);
            }
            if let Some(v) = ov.suptitle_size {
                existing.suptitle_size = Some(v);
            }
            if let Some(v) = ov.suptitle_weight {
                existing.suptitle_weight = Some(v);
            }
            if let Some(v) = ov.suptitle_pad {
                existing.suptitle_pad = Some(v);
            }
            if let Some(v) = ov.suptitle_color {
                existing.suptitle_color = Some(v);
            }
            if let Some(v) = ov.abc_size {
                existing.abc_size = Some(v);
            }
            if let Some(v) = ov.abc_weight {
                existing.abc_weight = Some(v);
            }
            if let Some(v) = ov.abc_color {
                existing.abc_color = Some(v);
            }
            if let Some(v) = ov.line_width {
                existing.line_width = Some(v);
            }
            if let Some(v) = ov.tick_major_size {
                existing.tick_major_size = Some(v);
            }
            if let Some(v) = ov.tick_minor_size {
                existing.tick_minor_size = Some(v);
            }
            if let Some(v) = ov.tick_minor_visible {
                existing.tick_minor_visible = Some(v);
            }
            if let Some(v) = ov.tick_direction {
                existing.tick_direction = Some(v);
            }
            if let Some(v) = ov.legend_frameon {
                existing.legend_frameon = Some(v);
            }
            if let Some(v) = ov.legend_font_size {
                existing.legend_font_size = Some(v);
            }
            if let Some(v) = ov.colorbar_width_pt {
                existing.colorbar_width_pt = Some(v);
            }
            if let Some(v) = ov.colorbar_pad_em {
                existing.colorbar_pad_em = Some(v);
            }
            if let Some(v) = ov.font_family {
                existing.font_family = Some(v);
            }
            if let Some(v) = ov.spines_top {
                existing.spines_top = Some(v);
            }
            if let Some(v) = ov.spines_right {
                existing.spines_right = Some(v);
            }
            if let Some(v) = ov.spines_bottom {
                existing.spines_bottom = Some(v);
            }
            if let Some(v) = ov.spines_left {
                existing.spines_left = Some(v);
            }
            if let Some(v) = ov.axes_grid {
                existing.axes_grid = Some(v);
            }
            if let Some(v) = ov.axes_grid_minor {
                existing.axes_grid_minor = Some(v);
            }
            if let Some(v) = ov.cycle {
                existing.cycle = Some(v);
            }
            if let Some(v) = ov.cmap_sequential {
                existing.cmap_sequential = Some(v);
            }
            if let Some(v) = ov.cmap_diverging {
                existing.cmap_diverging = Some(v);
            }
        } else {
            self.spec.theme_override = Some(ov);
        }
        Ok(())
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
        if clear_wspace {
            self.spec.grid.wspace_pt = None;
        }
        if clear_hspace {
            self.spec.grid.hspace_pt = None;
        }
        if let Some(v) = wspace_pt {
            ensure_non_negative_finite(v, "wspace_pt")?;
            self.spec.grid.wspace_pt = Some(v);
        }
        if let Some(v) = hspace_pt {
            ensure_non_negative_finite(v, "hspace_pt")?;
            self.spec.grid.hspace_pt = Some(v);
        }
        if let Some(v) = left_pad_pt {
            ensure_non_negative_finite(v, "left_pad_pt")?;
            self.spec.grid.left_pad_pt = Some(v);
        }
        if let Some(v) = right_pad_pt {
            ensure_non_negative_finite(v, "right_pad_pt")?;
            self.spec.grid.right_pad_pt = Some(v);
        }
        if let Some(v) = top_pad_pt {
            ensure_non_negative_finite(v, "top_pad_pt")?;
            self.spec.grid.top_pad_pt = Some(v);
        }
        if let Some(v) = bottom_pad_pt {
            ensure_non_negative_finite(v, "bottom_pad_pt")?;
            self.spec.grid.bottom_pad_pt = Some(v);
        }
        if let Some(v) = outer_pad_pt {
            ensure_non_negative_finite(v, "outer_pad_pt")?;
            self.spec.grid.outer_pad_pt = v;
        }
        if let Some(v) = inner_pad_pt {
            ensure_non_negative_finite(v, "inner_pad_pt")?;
            self.spec.grid.inner_pad_pt = v;
        }
        if let Some(v) = panel_pad_pt {
            ensure_non_negative_finite(v, "panel_pad_pt")?;
            self.spec.grid.panel_pad_pt = Some(v);
        }
        if let Some(v) = align_labels {
            self.spec.grid.align_labels = v;
        }
        Ok(())
    }

    #[pyo3(signature = (left = None, right = None, top = None, bottom = None))]
    pub fn set_grid_super_labels(
        &mut self,
        left: Option<Vec<String>>,
        right: Option<Vec<String>>,
        top: Option<Vec<String>>,
        bottom: Option<Vec<String>>,
    ) {
        if let Some(v) = left {
            self.spec.grid.left_labels = v;
        }
        if let Some(v) = right {
            self.spec.grid.right_labels = v;
        }
        if let Some(v) = top {
            self.spec.grid.top_labels = v;
        }
        if let Some(v) = bottom {
            self.spec.grid.bottom_labels = v;
        }
    }

    #[pyo3(signature = (style = Some("a".to_string()), loc = None))]
    pub fn set_abc(&mut self, style: Option<String>, loc: Option<&str>) -> PyResult<()> {
        match style {
            None => self.spec.abc = None,
            Some(s) if s.is_empty() => self.spec.abc = None,
            Some(s) => {
                let abc_loc = match loc {
                    Some(l) => parse_abc_location(l)?,
                    None => self
                        .spec
                        .abc
                        .as_ref()
                        .map(|a| a.loc)
                        .unwrap_or(AbcLocation::UpperLeftOuter),
                };
                self.spec.abc = Some(AbcConfig {
                    style: s,
                    loc: abc_loc,
                });
            }
        }
        Ok(())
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
        let mut cam = Camera3D::default();
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        if let Some(v) = fov {
            cam.fov_deg = v;
        }
        if let Some(v) = orthographic {
            cam.orthographic = v;
        }
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::ThreeD(cam);
        Ok(())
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
        let ax = self.axes_mut(axes_id)?;
        let mut cam = match &ax.projection {
            AxesProjection::ThreeD(c) => c.clone(),
            AxesProjection::Globe3D { camera, .. } => camera.clone(),
            AxesProjection::Cartesian2D
            | AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Wcs(_)
            | AxesProjection::Taylor { .. } => Camera3D::default(),
        };
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        if let Some(v) = fov {
            cam.fov_deg = v;
        }
        if let Some(v) = orthographic {
            cam.orthographic = v;
        }
        match &mut ax.projection {
            AxesProjection::Globe3D { camera, .. } => {
                *camera = cam;
            }
            _ => {
                ax.projection = AxesProjection::ThreeD(cam);
            }
        }
        Ok(())
    }

    pub fn set_axes_projection_polar(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Polar;
        Ok(())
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
        if let Some(v) = theta0_deg
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("theta0_deg must be finite"));
        }
        if let Some(v) = theta_dir
            && (!v.is_finite() || v == 0.0)
        {
            return Err(PyValueError::new_err(
                "theta_dir must be finite and non-zero",
            ));
        }
        if let Some((a, b)) = thetalim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("thetalim values must be finite"));
        }
        if let Some(v) = r0
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("r0 must be finite"));
        }
        if let Some(v) = r_label_pos_deg
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("r_label_pos_deg must be finite"));
        }
        if let Some(v) = theta_step_deg {
            ensure_positive_finite(v, "theta_step_deg")?;
        }
        let ax = self.axes_mut(axes_id)?;
        let p = &mut ax.config.polar;
        if let Some(v) = theta0_deg {
            p.theta0_deg = v;
        }
        if let Some(v) = theta_dir {
            p.theta_dir = v;
        }
        if let Some(v) = thetalim {
            p.thetalim = Some(v);
        }
        if let Some(v) = r0 {
            p.r0 = Some(v);
        }
        if let Some(v) = r_label_pos_deg {
            p.r_label_pos_deg = v;
        }
        if let Some(v) = show_r_border {
            p.show_r_border = v;
        }
        if let Some(v) = r_scale_log {
            p.r_scale_log = v;
        }
        if let Some(v) = theta_step_deg {
            p.theta_step_deg = Some(v);
        }
        if let Some(v) = theta_label {
            p.theta_label = Some(v);
        }
        if let Some(v) = r_label {
            p.r_label = Some(v);
        }
        Ok(())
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
        if let Some((a, b)) = lonlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("lonlim values must be finite"));
        }
        if let Some((a, b)) = latlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("latlim values must be finite"));
        }
        if let Some(b) = boundinglat
            && !b.is_finite()
        {
            return Err(PyValueError::new_err("boundinglat must be finite"));
        }
        if let Some(step) = lon_step {
            ensure_positive_finite(step, "lon_step")?;
        }
        if let Some(step) = lat_step {
            ensure_positive_finite(step, "lat_step")?;
        }
        let geo_proj = parse_geo_projection_with_extra(
            projection,
            center_lon,
            center_lat,
            std_parallels,
            satellite_height,
            GeoProjectionExtra {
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
            },
        )?;
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ocean = ocean_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let land = land_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_coast = coast_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_border = border_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_river = river_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_lake = lake_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_innerborders = innerborders_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_lon_sides = match lon_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => None,
            Some(s) => Some(
                plotato_core::GeoLabelSides::from_side_str(s, true).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lon_label_sides: {s:?}"))
                })?,
            ),
            None => None,
        };
        let parsed_lat_sides = match lat_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => None,
            Some(s) => Some(
                plotato_core::GeoLabelSides::from_side_str(s, false).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lat_label_sides: {s:?}"))
                })?,
            ),
            None => None,
        };
        if let Some(ref vals) = lon_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lon_lines values must be finite"));
        }
        if let Some(ref vals) = lat_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lat_lines values must be finite"));
        }
        ax.projection = AxesProjection::Geo {
            projection: geo_proj,
            show_coastlines: show_coastlines.unwrap_or(false),
            show_graticules: show_graticules.unwrap_or(true),
            ocean_color: ocean,
            land_color: land,
            show_borders: show_borders.unwrap_or(false),
            show_rivers: show_rivers.unwrap_or(false),
            center_lon: center_lon.unwrap_or(0.0),
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels: show_labels.unwrap_or(false),
            show_lon_labels,
            show_lat_labels,
            dms: dms.unwrap_or(false),
            show_lakes: show_lakes.unwrap_or(false),
            round_boundary: round_boundary.unwrap_or(true),
            show_minor_graticules,
            coast_color: parsed_coast,
            border_color: parsed_border,
            river_color: parsed_river,
            lake_color: parsed_lake,
            show_innerborders: show_innerborders.unwrap_or(false),
            innerborders_color: parsed_innerborders,
            lon_label_sides: parsed_lon_sides,
            lat_label_sides: parsed_lat_sides,
            rotate_labels: rotate_labels.unwrap_or(false),
            lon_lines,
            lat_lines,
        };
        Ok(())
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
        if let Some(clon) = center_lon
            && !clon.is_finite()
        {
            return Err(PyValueError::new_err("center_lon must be finite"));
        }
        if let Some((a, b)) = lonlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("lonlim values must be finite"));
        }
        if let Some((a, b)) = latlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("latlim values must be finite"));
        }
        if let Some(b) = boundinglat
            && !b.is_finite()
        {
            return Err(PyValueError::new_err("boundinglat must be finite"));
        }
        if let Some(step) = lon_step {
            ensure_positive_finite(step, "lon_step")?;
        }
        if let Some(step) = lat_step {
            ensure_positive_finite(step, "lat_step")?;
        }
        let parsed_basemap = basemap
            .map(|name| {
                BasemapPreset::from_name(name).map_err(|e| PyValueError::new_err(e.to_string()))
            })
            .transpose()?;

        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        if !matches!(ax.projection, AxesProjection::Geo { .. }) {
            return Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a Geo projection"
            )));
        }
        let active_cycle = ax.config.cycle.clone().unwrap_or(theme_cycle);
        let parsed_ocean = ocean_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_land = land_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_coast = coast_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_border = border_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_river = river_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_lake = lake_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_innerborders = innerborders_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;

        if let Some(preset) = parsed_basemap {
            ax.apply_basemap(preset);
        }

        let parsed_lon_sides = match lon_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => {
                Some(None)
            }
            Some(s) => Some(Some(
                plotato_core::GeoLabelSides::from_side_str(s, true).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lon_label_sides: {s:?}"))
                })?,
            )),
            None => None,
        };
        let parsed_lat_sides = match lat_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => {
                Some(None)
            }
            Some(s) => Some(Some(
                plotato_core::GeoLabelSides::from_side_str(s, false).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lat_label_sides: {s:?}"))
                })?,
            )),
            None => None,
        };
        if let Some(ref vals) = lon_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lon_lines values must be finite"));
        }
        if let Some(ref vals) = lat_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lat_lines values must be finite"));
        }

        let AxesProjection::Geo {
            projection,
            show_coastlines: sc,
            show_graticules: sg,
            ocean_color: oc,
            land_color: lc,
            show_borders: sb,
            show_rivers: sr,
            center_lon: clon_field,
            lonlim: lonlim_field,
            latlim: latlim_field,
            boundinglat: blat_field,
            lon_step: lons_field,
            lat_step: lats_field,
            show_labels: sl_field,
            show_lon_labels: sllon_field,
            show_lat_labels: sllat_field,
            dms: dms_field,
            show_lakes: slakes_field,
            round_boundary: rb_field,
            show_minor_graticules: smg_field,
            coast_color: cc_field,
            border_color: bc_field,
            river_color: rc_field,
            lake_color: lk_field,
            show_innerborders: sib_field,
            innerborders_color: ibc_field,
            lon_label_sides: lls_field,
            lat_label_sides: lats_sides_field,
            rotate_labels: rot_lbl_field,
            lon_lines: lon_lines_field,
            lat_lines: lat_lines_field,
        } = &mut ax.projection
        else {
            unreachable!("checked Geo projection above");
        };

        if let Some(clon) = center_lon {
            *clon_field = clon;
            set_projection_center_lon(projection, clon);
        }
        if let Some(v) = show_coastlines {
            *sc = v;
        }
        if let Some(v) = show_graticules {
            *sg = v;
        }
        if let Some(v) = parsed_ocean {
            *oc = Some(v);
        }
        if let Some(v) = parsed_land {
            *lc = Some(v);
        }
        if let Some(v) = show_borders {
            *sb = v;
        }
        if let Some(v) = show_rivers {
            *sr = v;
        }
        if let Some(v) = lonlim {
            *lonlim_field = Some(v);
        }
        if let Some(v) = latlim {
            *latlim_field = Some(v);
        }
        if let Some(v) = boundinglat {
            *blat_field = Some(v);
        }
        if let Some(v) = lon_step {
            *lons_field = Some(v);
        }
        if let Some(v) = lat_step {
            *lats_field = Some(v);
        }
        if let Some(v) = show_labels {
            *sl_field = v;
        }
        if let Some(v) = show_lon_labels {
            *sllon_field = Some(v);
        }
        if let Some(v) = show_lat_labels {
            *sllat_field = Some(v);
        }
        if let Some(v) = dms {
            *dms_field = v;
        }
        if let Some(v) = show_lakes {
            *slakes_field = v;
        }
        if let Some(v) = round_boundary {
            *rb_field = v;
        }
        if let Some(v) = show_minor_graticules {
            *smg_field = Some(v);
        }
        if let Some(v) = parsed_coast {
            *cc_field = Some(v);
        }
        if let Some(v) = parsed_border {
            *bc_field = Some(v);
        }
        if let Some(v) = parsed_river {
            *rc_field = Some(v);
        }
        if let Some(v) = parsed_lake {
            *lk_field = Some(v);
        }
        if let Some(v) = innerborders.or(show_innerborders) {
            *sib_field = v;
        }
        if let Some(v) = parsed_innerborders {
            *ibc_field = Some(v);
        }
        if let Some(sides_opt) = parsed_lon_sides {
            *lls_field = sides_opt;
        }
        if let Some(sides_opt) = parsed_lat_sides {
            *lats_sides_field = sides_opt;
        }
        if let Some(v) = rotate_labels {
            *rot_lbl_field = v;
        }
        if let Some(vals) = lon_lines {
            *lon_lines_field = if vals.is_empty() { None } else { Some(vals) };
        } else if lon_step.is_some() {
            *lon_lines_field = None;
        }
        if let Some(vals) = lat_lines {
            *lat_lines_field = if vals.is_empty() { None } else { Some(vals) };
        } else if lat_step.is_some() {
            *lat_lines_field = None;
        }
        Ok(())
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
        let mut cam = Camera3D::default();
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ocean = match ocean_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => Color::from_rgba8(216, 234, 246, 255),
        };
        let land = match land_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => Color::from_rgba8(213, 222, 200, 255),
        };
        ax.projection = AxesProjection::Globe3D {
            camera: cam,
            show_coastlines: show_coastlines.unwrap_or(true),
            show_graticules: show_graticules.unwrap_or(true),
            ocean_color: ocean,
            land_color: land,
            show_borders: show_borders.unwrap_or(false),
            show_rivers: show_rivers.unwrap_or(false),
        };
        Ok(())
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
        if !(1..=4).contains(&quadrant) {
            return Err(PyValueError::new_err(format!(
                "Taylor diagram quadrant must be in 1..=4, got {quadrant}"
            )));
        }
        if let Some(s) = std_max {
            ensure_positive_finite(s, "std_max")?;
        }
        if let Some(r) = ref_std {
            ensure_non_negative_finite(r, "ref_std")?;
        }
        if let Some(ref ticks) = corr_ticks
            && ticks
                .iter()
                .any(|&v| !v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Taylor corr_ticks values must be finite and in [-1.0, 1.0]",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks: corr_ticks.unwrap_or_default(),
            theta_unit,
            corr_label,
        };
        Ok(())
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
        if let Some(q) = quadrant
            && !(1..=4).contains(&q)
        {
            return Err(PyValueError::new_err(format!(
                "Taylor diagram quadrant must be in 1..=4, got {q}"
            )));
        }
        if let Some(s) = std_max {
            ensure_positive_finite(s, "std_max")?;
        }
        if let Some(r) = ref_std {
            ensure_non_negative_finite(r, "ref_std")?;
        }
        if let Some(ref ticks) = corr_ticks
            && ticks
                .iter()
                .any(|&v| !v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Taylor corr_ticks values must be finite and in [-1.0, 1.0]",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        let AxesProjection::Taylor {
            quadrant: q_field,
            std_max: sm_field,
            ref_std: rs_field,
            show_rmsd: sr_field,
            corr_ticks: ct_field,
            theta_unit: tu_field,
            corr_label: cl_field,
        } = &mut ax.projection
        else {
            return Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a Taylor projection"
            )));
        };
        if let Some(q) = quadrant {
            *q_field = q;
        }
        if let Some(r) = ref_std {
            *rs_field = Some(r);
        }
        if let Some(sr) = show_rmsd {
            *sr_field = sr;
        }
        if let Some(s) = std_max {
            *sm_field = Some(s);
        }
        if let Some(ct) = corr_ticks {
            *ct_field = ct;
        }
        if let Some(tu) = theta_unit {
            *tu_field = Some(tu);
        }
        if let Some(cl) = corr_label {
            *cl_field = Some(cl);
        }
        Ok(())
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
        let proj = plotato_core::WcsProjection::from_ctype(projection).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unsupported native WCS projection '{projection}' (supported: TAN, SIN, ARC, STG, ZEA, AIT, MOL, CAR, NCP)"
            ))
        })?;
        if !grid_alpha.is_finite() {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        if let Some(lw) = grid_linewidth {
            ensure_positive_finite(lw, "grid_linewidth")?;
        }
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        let grid_color_hex = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let sip = if sip_a.is_some() || sip_b.is_some() || sip_ap.is_some() || sip_bp.is_some() {
            Some(WcsSip {
                a: sip_a.unwrap_or_default(),
                b: sip_b.unwrap_or_default(),
                ap: sip_ap.unwrap_or_default(),
                bp: sip_bp.unwrap_or_default(),
            })
        } else {
            None
        };
        let defaults = WcsSpec::default();
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Wcs(WcsSpec {
            projection: proj,
            crpix: [crpix.0, crpix.1],
            crval: [crval.0, crval.1],
            cd: [[cd.0.0, cd.0.1], [cd.1.0, cd.1.1]],
            frame: frame.to_string(),
            sip,
            show_grid,
            grid_color_hex,
            grid_alpha,
            grid_linestyle: grid_linestyle
                .map(ToString::to_string)
                .unwrap_or(defaults.grid_linestyle),
            grid_linewidth: grid_linewidth.unwrap_or(defaults.grid_linewidth),
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon: formatter_lon
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            formatter_lat: formatter_lat
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            ..defaults
        });
        Ok(())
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
        if let Some(a) = grid_alpha
            && !a.is_finite()
        {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        if let Some(lw) = grid_linewidth {
            ensure_positive_finite(lw, "grid_linewidth")?;
        }
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        if let Some(ref vals) = tick_values_lon_deg
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err(
                "tick_values_lon_deg values must be finite",
            ));
        }
        if let Some(ref vals) = tick_values_lat_deg
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err(
                "tick_values_lat_deg values must be finite",
            ));
        }
        let parsed_color = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let wcs = self.wcs_mut(axes_id)?;
        if let Some(sg) = show_grid {
            wcs.show_grid = sg;
        }
        if let Some(col) = parsed_color {
            wcs.grid_color_hex = Some(col);
        }
        if let Some(a) = grid_alpha {
            wcs.grid_alpha = a;
        }
        if let Some(ls) = grid_linestyle {
            wcs.grid_linestyle = ls.to_string();
        }
        if let Some(lw) = grid_linewidth {
            wcs.grid_linewidth = lw;
        }
        if let Some(slon) = spacing_lon_deg {
            wcs.spacing_lon_deg = Some(slon);
            if tick_values_lon_deg.is_none() {
                wcs.tick_values_lon_deg = None;
            }
        }
        if let Some(slat) = spacing_lat_deg {
            wcs.spacing_lat_deg = Some(slat);
            if tick_values_lat_deg.is_none() {
                wcs.tick_values_lat_deg = None;
            }
        }
        if let Some(flon) = formatter_lon {
            wcs.formatter_lon = WcsTickFormat::from_spec(flon);
        }
        if let Some(flat) = formatter_lat {
            wcs.formatter_lat = WcsTickFormat::from_spec(flat);
        }
        if let Some(vlon) = ticklabel_visible_lon {
            wcs.ticklabel_visible_lon = vlon;
        }
        if let Some(vlat) = ticklabel_visible_lat {
            wcs.ticklabel_visible_lat = vlat;
        }
        if let Some(tv_lon) = tick_values_lon_deg {
            wcs.tick_values_lon_deg = if tv_lon.is_empty() {
                None
            } else {
                Some(tv_lon)
            };
        }
        if let Some(tv_lat) = tick_values_lat_deg {
            wcs.tick_values_lat_deg = if tv_lat.is_empty() {
                None
            } else {
                Some(tv_lat)
            };
        }
        if let Some(pos_lon) = ticklabel_position_lon {
            wcs.ticklabel_position_lon = Some(pos_lon.trim().to_ascii_lowercase());
        }
        if let Some(pos_lat) = ticklabel_position_lat {
            wcs.ticklabel_position_lat = Some(pos_lat.trim().to_ascii_lowercase());
        }
        Ok(())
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
        if !grid_alpha.is_finite() {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        ensure_positive_finite(grid_linewidth, "grid_linewidth")?;
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        let grid_color_hex = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let wcs = self.wcs_mut(axes_id)?;
        let idx = wcs.overlays.len();
        wcs.overlays.push(WcsOverlaySpec {
            frame: frame.to_string(),
            show_grid,
            grid_color_hex,
            grid_alpha,
            grid_linestyle: grid_linestyle.to_string(),
            grid_linewidth,
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon: formatter_lon
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            formatter_lat: formatter_lat
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            show_top_ticks,
            show_right_ticks,
            label_lon,
            label_lat,
        });
        Ok(idx)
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
        if let Some(a) = grid_alpha
            && !a.is_finite()
        {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        if let Some(lw) = grid_linewidth {
            ensure_positive_finite(lw, "grid_linewidth")?;
        }
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        let parsed_color = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let wcs = self.wcs_mut(axes_id)?;
        let overlay = wcs.overlays.get_mut(overlay_idx).ok_or_else(|| {
            PyValueError::new_err(format!("WCS overlay index {overlay_idx} out of range"))
        })?;
        if let Some(f) = frame {
            overlay.frame = f.to_string();
        }
        if let Some(sg) = show_grid {
            overlay.show_grid = sg;
        }
        if let Some(col) = parsed_color {
            overlay.grid_color_hex = Some(col);
        }
        if let Some(a) = grid_alpha {
            overlay.grid_alpha = a;
        }
        if let Some(ls) = grid_linestyle {
            overlay.grid_linestyle = ls.to_string();
        }
        if let Some(lw) = grid_linewidth {
            overlay.grid_linewidth = lw;
        }
        if let Some(slon) = spacing_lon_deg {
            overlay.spacing_lon_deg = Some(slon);
        }
        if let Some(slat) = spacing_lat_deg {
            overlay.spacing_lat_deg = Some(slat);
        }
        if let Some(flon) = formatter_lon {
            overlay.formatter_lon = WcsTickFormat::from_spec(flon);
        }
        if let Some(flat) = formatter_lat {
            overlay.formatter_lat = WcsTickFormat::from_spec(flat);
        }
        if let Some(stt) = show_top_ticks {
            overlay.show_top_ticks = stt;
        }
        if let Some(srt) = show_right_ticks {
            overlay.show_right_ticks = srt;
        }
        if let Some(llon) = label_lon {
            overlay.label_lon = Some(llon);
        }
        if let Some(llat) = label_lat {
            overlay.label_lat = Some(llat);
        }
        Ok(())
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
        ensure_positive_finite(major_deg, "major_deg")?;
        ensure_positive_finite(minor_deg, "minor_deg")?;
        if !pa_deg.is_finite() {
            return Err(PyValueError::new_err("pa_deg must be finite"));
        }
        ensure_non_negative_finite(pad_frac, "pad_frac")?;
        let facecolor_hex = self.resolve_axes_color_hex(axes_id, facecolor)?;
        let edgecolor_hex = self.resolve_axes_color_hex(axes_id, edgecolor)?;
        let wcs = self.wcs_mut(axes_id)?;
        wcs.beam = Some(WcsBeamSpec {
            major_deg,
            minor_deg,
            pa_deg,
            corner: corner.to_string(),
            facecolor_hex,
            edgecolor_hex,
            frame,
            pad_frac,
        });
        Ok(())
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
        ensure_positive_finite(length_deg, "length_deg")?;
        ensure_positive_finite(linewidth, "linewidth")?;
        ensure_non_negative_finite(pad_frac, "pad_frac")?;
        let color_hex = self.resolve_axes_color_hex(axes_id, color)?;
        let wcs = self.wcs_mut(axes_id)?;
        wcs.scalebar = Some(WcsScalebarSpec {
            length_deg,
            label,
            corner: corner.to_string(),
            color_hex,
            linewidth,
            frame,
            pad_frac,
        });
        Ok(())
    }

    /// Convert pixel `(px, py)` to sky `(ra_deg, dec_deg)` using the axes' native Rust WCS.
    pub fn wcs_pixel_to_world(
        &self,
        axes_id: usize,
        px: f64,
        py: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs.pixel_to_world(px, py)),
            _ => Ok(None),
        }
    }

    /// Convert sky `(ra_deg, dec_deg)` to pixel `(px, py)` using the axes' native Rust WCS.
    pub fn wcs_world_to_pixel(
        &self,
        axes_id: usize,
        ra: f64,
        dec: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs.world_to_pixel(ra, dec)),
            _ => Ok(None),
        }
    }

    /// Vectorized WCS transform from sky `(lon_deg, lat_deg)` arrays to `(px, py)` NumPy arrays.
    /// Out-of-domain coordinates produce `NaN`.
    #[pyo3(signature = (axes_id, lon, lat, frame = None))]
    #[allow(clippy::type_complexity)]
    pub fn wcs_world_to_pixel_batch<'py>(
        &self,
        py: Python<'py>,
        axes_id: usize,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        frame: Option<&str>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        let wcs = self.wcs_ref(axes_id)?;
        let lon_view = lon.as_array();
        let lat_view = lat.as_array();
        let n = lon_view.len();
        if lat_view.len() != n {
            return Err(PyValueError::new_err(format!(
                "lon length ({n}) != lat length ({})",
                lat_view.len()
            )));
        }
        let parsed_frame = frame.map(CelestialFrame::parse);
        let mut px_out = Vec::with_capacity(n);
        let mut py_out = Vec::with_capacity(n);
        for (&lo, &la) in lon_view.iter().zip(lat_view.iter()) {
            let res = match parsed_frame {
                Some(src_frame) => wcs.world_to_pixel_in_frame(lo, la, src_frame),
                None => wcs.world_to_pixel(lo, la),
            };
            match res {
                Some((px, py_val)) => {
                    px_out.push(px);
                    py_out.push(py_val);
                }
                None => {
                    px_out.push(f64::NAN);
                    py_out.push(f64::NAN);
                }
            }
        }
        Ok((
            PyArray1::from_vec(py, px_out).unbind(),
            PyArray1::from_vec(py, py_out).unbind(),
        ))
    }

    /// Vectorized WCS transform from pixel `(px, py)` arrays to `(lon_deg, lat_deg)` NumPy arrays.
    /// Out-of-domain coordinates produce `NaN`.
    #[pyo3(signature = (axes_id, px, py, frame = None))]
    #[allow(clippy::type_complexity)]
    pub fn wcs_pixel_to_world_batch<'py>(
        &self,
        py_ctx: Python<'py>,
        axes_id: usize,
        px: PyReadonlyArray1<'py, f64>,
        py: PyReadonlyArray1<'py, f64>,
        frame: Option<&str>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        let wcs = self.wcs_ref(axes_id)?;
        let px_view = px.as_array();
        let py_view = py.as_array();
        let n = px_view.len();
        if py_view.len() != n {
            return Err(PyValueError::new_err(format!(
                "px length ({n}) != py length ({})",
                py_view.len()
            )));
        }
        let parsed_frame = frame.map(CelestialFrame::parse);
        let mut lon_out = Vec::with_capacity(n);
        let mut lat_out = Vec::with_capacity(n);
        for (&px_val, &py_val) in px_view.iter().zip(py_view.iter()) {
            let res = match parsed_frame {
                Some(target_frame) => wcs.pixel_to_world_in_frame(px_val, py_val, target_frame),
                None => wcs.pixel_to_world(px_val, py_val),
            };
            match res {
                Some((lon, lat)) => {
                    lon_out.push(lon);
                    lat_out.push(lat);
                }
                None => {
                    lon_out.push(f64::NAN);
                    lat_out.push(f64::NAN);
                }
            }
        }
        Ok((
            PyArray1::from_vec(py_ctx, lon_out).unbind(),
            PyArray1::from_vec(py_ctx, lat_out).unbind(),
        ))
    }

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
        if !scale.is_finite() || scale <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "ternary scale must be positive and finite, got {scale}"
            )));
        }
        let theme = self.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let grid_color = gridcolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let edge_color = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let face_color = facecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;

        let cfg = TernaryConfig {
            scale,
            nticks: nticks.max(2),
            grid,
            show_ticks,
            grid_color,
            grid_alpha: gridalpha,
            edge_color,
            tlabel,
            llabel,
            rlabel,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_ternary_frame(ax, &cfg, dark);
        if let Some(fc) = face_color {
            ax.config.facecolor = Some(fc);
        }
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
