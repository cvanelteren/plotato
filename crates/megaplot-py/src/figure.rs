//! PyO3 `FigureHandle` class wrapping `megaplot_core::FigureSpec`.

use crate::numpy_extract::{
    extract_1d_f64, extract_1d_or_2d_flat_f64, extract_2d_f64, extract_mesh_indices,
    extract_mesh_vertices, extract_points_2d, extract_scalar_or_1d_f64,
};
use crate::parse::{
    parse_abc_location, parse_aspect, parse_backend_kind, parse_color_norm, parse_color_spec,
    parse_cycle, parse_geo_projection, parse_guide_target, parse_interpolation,
    parse_legend_location, parse_linestyle, parse_marker, parse_scale_kind, parse_share_mode,
    parse_side, parse_spines, parse_step_mode, parse_text_align,
};
use megaplot_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AxesProjection, AxesSpec, BackendKind, BoxGroupData,
    Camera3D, ColorNorm, FigureSpec, GridSpec, GuideSpec, GuideTarget, PanelSpec, PatchSpec,
    RenderOptions, SeriesSpec, StepMode, ViolinGroupData, compute_hexbin,
};
use megaplot_style::{
    Color, ColorCycle, Colormap, LineStyle, MarkerShape, Theme, inches_to_pt,
};
use numpy::{PyArray1, PyArray3, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PySequence};

#[pyclass(name = "FigureHandle")]
#[derive(Debug, Clone)]
pub struct FigureHandle {
    pub spec: FigureSpec,
}

impl FigureHandle {
    fn axes_ref_recursive(ax: &AxesSpec, id: usize) -> Option<&AxesSpec> {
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
        for panel in &ax.panels {
            if let Some(found) = Self::axes_ref_recursive(&panel.axes, id) {
                return Some(found);
            }
        }
        None
    }

    fn axes_mut_recursive(ax: &mut AxesSpec, id: usize) -> Option<&mut AxesSpec> {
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
        for panel in &mut ax.panels {
            if let Some(found) = Self::axes_mut_recursive(&mut panel.axes, id) {
                return Some(found);
            }
        }
        None
    }

    fn max_axes_id_in_ax(ax: &AxesSpec) -> usize {
        let mut max_id = ax.id;
        if let Some(tx) = &ax.twin_x {
            max_id = max_id.max(Self::max_axes_id_in_ax(tx));
        }
        if let Some(ty) = &ax.twin_y {
            max_id = max_id.max(Self::max_axes_id_in_ax(ty));
        }
        for panel in &ax.panels {
            max_id = max_id.max(Self::max_axes_id_in_ax(&panel.axes));
        }
        max_id
    }

    fn next_axes_id(&self) -> usize {
        self.spec
            .axes
            .iter()
            .map(Self::max_axes_id_in_ax)
            .max()
            .map_or(0, |m| m + 1)
    }

    fn axes_ref(&self, axes_id: usize) -> PyResult<&AxesSpec> {
        self.spec
            .axes
            .iter()
            .find_map(|ax| Self::axes_ref_recursive(ax, axes_id))
            .ok_or_else(|| PyValueError::new_err(format!("unknown axes id: {axes_id}")))
    }

    fn axes_mut(&mut self, axes_id: usize) -> PyResult<&mut AxesSpec> {
        self.spec
            .axes
            .iter_mut()
            .find_map(|ax| Self::axes_mut_recursive(ax, axes_id))
            .ok_or_else(|| PyValueError::new_err(format!("unknown axes id: {axes_id}")))
    }

    fn resolve_axes_color(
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

    fn ensure_3d_axes(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if matches!(ax.projection, AxesProjection::Cartesian2D) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
        }
        Ok(())
    }
}

fn validate_colormap(name: &str) -> PyResult<()> {
    Colormap::by_name(name)
        .map(|_| ())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn finite_minmax(vals: &[f64]) -> (f64, f64) {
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

fn auto_contour_levels(z: &[f64], count: usize) -> Vec<f64> {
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

fn extract_grouped_1d(groups_obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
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

fn extract_vertex_colors(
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
        theme_name = None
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
        theme_name = None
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
    ) -> PyResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        if let Some((w, h)) = size_in
            && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
        {
            return Err(PyValueError::new_err("size_in values must be positive and finite"));
        }
        let theme = match theme_name {
            Some(name) => Theme::by_name(name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown theme: {name}")))?,
            None => Theme::ultraplot(),
        };

        let mut spec = FigureSpec::subplots(nrows, ncols);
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
            if !rw.is_finite() || rw <= 0.0 {
                return Err(PyValueError::new_err(
                    "ref_width_in must be positive and finite",
                ));
            }
            spec.grid.ref_width_in = rw;
        }
        if let Some(ra) = ref_aspect {
            if !ra.is_finite() || ra <= 0.0 {
                return Err(PyValueError::new_err(
                    "ref_aspect must be positive and finite",
                ));
            }
            spec.grid.ref_aspect = ra;
        }
        if let Some(sx) = share_x {
            spec.grid.share_x = parse_share_mode(sx)?;
        }
        if let Some(sy) = share_y {
            spec.grid.share_y = parse_share_mode(sy)?;
        }

        spec.validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(Self { spec })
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
        self.spec.suptitle = title;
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
            | AxesProjection::Geo { .. } => Camera3D::default(),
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
        projection = "robinson",
        center_lon = None,
        center_lat = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None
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
    ) -> PyResult<()> {
        let geo_proj = parse_geo_projection(projection, center_lon, center_lat)?;
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ocean = ocean_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let land = land_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        ax.projection = AxesProjection::Geo {
            projection: geo_proj,
            show_coastlines: show_coastlines.unwrap_or(true),
            show_graticules: show_graticules.unwrap_or(true),
            ocean_color: ocean,
            land_color: land,
        };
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
        land_color = None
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
        };
        Ok(())
    }

    pub fn create_twin_x(&mut self, axes_id: usize) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        if let Some(existing) = &ax.twin_x {
            return Ok(existing.id);
        }
        let twin = AxesSpec::new(new_id, ax.cell);
        ax.twin_x = Some(Box::new(twin));
        Ok(new_id)
    }

    pub fn create_twin_y(&mut self, axes_id: usize) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        if let Some(existing) = &ax.twin_y {
            return Ok(existing.id);
        }
        let twin = AxesSpec::new(new_id, ax.cell);
        ax.twin_y = Some(Box::new(twin));
        Ok(new_id)
    }

    #[pyo3(signature = (axes_id, side = "r", width_in = None, pad_pt = None))]
    pub fn create_panel(
        &mut self,
        axes_id: usize,
        side: &str,
        width_in: Option<f64>,
        pad_pt: Option<f64>,
    ) -> PyResult<usize> {
        let side_val = parse_side(side)?;
        let w_in = width_in.unwrap_or(self.spec.theme.panel_width_in);
        if !w_in.is_finite() || w_in <= 0.0 {
            return Err(PyValueError::new_err(
                "panel width_in must be positive and finite",
            ));
        }
        let width_pt = inches_to_pt(w_in);
        let pad = pad_pt.unwrap_or(self.spec.theme.panel_pad_em * self.spec.theme.font_size);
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
        });
        Ok(new_id)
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
        color_norm = None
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
    ) -> PyResult<()> {
        let default_spines = self.spec.theme.axes_spines;
        let theme_cycle = self.spec.theme.cycle.clone();

        let parsed_title_align = title_align.map(parse_text_align).transpose()?;
        let parsed_xscale = xscale.map(parse_scale_kind).transpose()?;
        let parsed_yscale = yscale.map(parse_scale_kind).transpose()?;
        let parsed_zscale = zscale.map(parse_scale_kind).transpose()?;
        let parsed_aspect = aspect.map(parse_aspect).transpose()?;
        let parsed_xticks = xticks.map(extract_1d_f64).transpose()?;
        let parsed_yticks = yticks.map(extract_1d_f64).transpose()?;
        let parsed_cycle = cycle.map(parse_cycle).transpose()?;
        let parsed_norm = color_norm.map(parse_color_norm).transpose()?;

        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let parsed_facecolor = facecolor
            .map(|fc| parse_color_spec(fc, Some(active_cycle)))
            .transpose()?;
        let parsed_spines = match spines {
            Some(sp) => Some(parse_spines(sp, ax.config.spines.unwrap_or(default_spines))?),
            None => None,
        };

        if let Some((a, b)) = xlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("xlim values must be finite"));
        }
        if let Some((a, b)) = ylim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("ylim values must be finite"));
        }
        if let Some((a, b)) = zlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("zlim values must be finite"));
        }

        if let Some(t) = title {
            ax.config.title = Some(t);
        }
        if let Some(ta) = parsed_title_align {
            ax.config.title_align = ta;
        }
        if let Some(xl) = xlabel {
            ax.config.xlabel = Some(xl);
        }
        if let Some(yl) = ylabel {
            ax.config.ylabel = Some(yl);
        }
        if let Some(zl) = zlabel {
            ax.config.zlabel = Some(zl);
        }
        if let Some(lim) = xlim {
            ax.config.xlim = Some(lim);
        }
        if let Some(lim) = ylim {
            ax.config.ylim = Some(lim);
        }
        if let Some(lim) = zlim {
            ax.config.zlim = Some(lim);
        }
        if let Some(xs) = parsed_xscale {
            ax.config.xscale = xs;
        }
        if let Some(ys) = parsed_yscale {
            ax.config.yscale = ys;
        }
        if let Some(zs) = parsed_zscale {
            ax.config.zscale = zs;
        }
        if let Some(ix) = invert_x {
            ax.config.invert_x = ix;
        }
        if let Some(iy) = invert_y {
            ax.config.invert_y = iy;
        }
        if let Some(asp) = parsed_aspect {
            ax.config.aspect = asp;
        }
        if let Some(gx) = grid_x {
            ax.config.grid_x = Some(gx);
        }
        if let Some(gy) = grid_y {
            ax.config.grid_y = Some(gy);
        }
        if let Some(mx) = minor_ticks_x {
            ax.config.minor_ticks_x = Some(mx);
        }
        if let Some(my) = minor_ticks_y {
            ax.config.minor_ticks_y = Some(my);
        }
        if let Some(sp) = parsed_spines {
            ax.config.spines = Some(sp);
        }
        if let Some(xt) = parsed_xticks {
            ax.config.xticks = Some(xt);
        }
        if let Some(yt) = parsed_yticks {
            ax.config.yticks = Some(yt);
        }
        if let Some(xtl) = xticklabels {
            ax.config.xticklabels = Some(xtl);
        }
        if let Some(ytl) = yticklabels {
            ax.config.yticklabels = Some(ytl);
        }
        if let Some(rot) = tick_rotation_x {
            ax.config.tick_rotation_x = rot;
        }
        if let Some(fc) = parsed_facecolor {
            ax.config.facecolor = Some(fc);
        }
        if let Some(mx) = margin_x {
            ax.config.margin_x = Some(mx);
        }
        if let Some(my) = margin_y {
            ax.config.margin_y = Some(my);
        }
        if let Some(c) = parsed_cycle {
            ax.config.cycle = Some(c);
        }
        if let Some(cn) = parsed_norm {
            ax.config.color_norm = cn;
        }
        Ok(())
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
        alpha = 1.0,
        step = None,
        zorder = None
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
        alpha: f32,
        step: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Line: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::None);
        let st = step
            .map(parse_step_mode)
            .transpose()?
            .unwrap_or(StepMode::None);
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Line {
            x: xv,
            y: yv,
            label,
            color: col,
            linewidth: lw,
            linestyle: ls,
            marker: mk,
            markersize: ms,
            alpha,
            step: st,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Scatter: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let default_area = self.spec.theme.marker_size * self.spec.theme.marker_size;
        let sizes_vec = match sizes {
            Some(s_obj) => {
                if let Ok(scalar) = s_obj.extract::<f64>() {
                    vec![scalar]
                } else {
                    let v = extract_1d_f64(s_obj)?;
                    if !v.is_empty() && v.len() != 1 && v.len() != xv.len() {
                        return Err(PyValueError::new_err(format!(
                            "Scatter: sizes length ({}) incompatible with x length ({})",
                            v.len(),
                            xv.len()
                        )));
                    }
                    v
                }
            }
            None => vec![default_area],
        };
        let cv = c_values.map(extract_1d_f64).transpose()?;
        if let Some(ref cvec) = cv
            && cvec.len() != xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "Scatter: c_values length ({}) != x length ({})",
                cvec.len(),
                xv.len()
            )));
        }
        if let Some(ref cm) = colormap {
            validate_colormap(cm)?;
        }
        let resolved_cmap = if cv.is_some() {
            Some(colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone()))
        } else {
            colormap
        };
        let col = self.resolve_axes_color(axes_id, color)?;
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::Circle);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|s| parse_color_spec(s, Some(cycle)))
            .transpose()?;
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Scatter {
            x: xv,
            y: yv,
            sizes: sizes_vec,
            color: col,
            c_values: cv,
            colormap: resolved_cmap,
            vmin,
            vmax,
            marker: mk,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let pos = extract_1d_f64(positions)?;
        let h = extract_1d_f64(heights)?;
        if pos.len() != h.len() {
            return Err(PyValueError::new_err(format!(
                "Bar: positions length ({}) != heights length ({})",
                pos.len(),
                h.len()
            )));
        }
        let bots = bottoms
            .map(|b| extract_scalar_or_1d_f64(b, h.len()))
            .transpose()?;
        if let Some(ref bvec) = bots
            && bvec.len() != h.len()
        {
            return Err(PyValueError::new_err(format!(
                "Bar: bottoms length ({}) != heights length ({})",
                bvec.len(),
                h.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let default_ec = Some(self.spec.theme.patch_edgecolor);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => Some(parse_color_spec(s, Some(cycle))?),
            None => default_ec,
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Bar {
            positions: pos,
            heights: h,
            bottoms: bots,
            width,
            horizontal,
            color: col,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            label,
            category_labels,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let vals = extract_1d_f64(values)?;
        let col = self.resolve_axes_color(axes_id, color)?;
        let default_ec = Some(self.spec.theme.patch_edgecolor);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => Some(parse_color_spec(s, Some(cycle))?),
            None => default_ec,
        };
        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Histogram {
            values: vals,
            bins: bins.unwrap_or(0),
            range,
            density,
            cumulative,
            horizontal,
            color: col,
            edgecolor: ec,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => extract_1d_f64(p)?,
            None => (1..=n).map(|i| i as f64).collect(),
        };
        if pos.len() != n {
            return Err(PyValueError::new_err(format!(
                "BoxPlot: positions length ({}) != groups count ({n})",
                pos.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => parse_color_spec(s, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let box_groups = raw_groups
            .into_iter()
            .enumerate()
            .map(|(i, values)| BoxGroupData {
                label: labels
                    .as_ref()
                    .and_then(|ls| ls.get(i).cloned().flatten()),
                values,
            })
            .collect();

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::BoxPlot {
            groups: box_groups,
            positions: pos,
            width,
            horizontal,
            show_fliers,
            show_means,
            color: col,
            edgecolor: ec,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => extract_1d_f64(p)?,
            None => (1..=n).map(|i| i as f64).collect(),
        };
        if pos.len() != n {
            return Err(PyValueError::new_err(format!(
                "ViolinPlot: positions length ({}) != groups count ({n})",
                pos.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => parse_color_spec(s, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let violin_groups = raw_groups
            .into_iter()
            .enumerate()
            .map(|(i, values)| ViolinGroupData {
                label: labels
                    .as_ref()
                    .and_then(|ls| ls.get(i).cloned().flatten()),
                values,
            })
            .collect();

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::ViolinPlot {
            groups: violin_groups,
            positions: pos,
            width,
            horizontal,
            show_box,
            show_median,
            color: col,
            edgecolor: ec,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let y1v = extract_1d_f64(y1)?;
        let y2v = match y2 {
            Some(obj) => extract_scalar_or_1d_f64(obj, xv.len())?,
            None => vec![0.0; xv.len()],
        };
        if xv.len() != y1v.len() || xv.len() != y2v.len() {
            return Err(PyValueError::new_err(format!(
                "FillBetween: lengths x={}, y1={}, y2={} do not match",
                xv.len(),
                y1v.len(),
                y2v.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|s| parse_color_spec(s, Some(cycle)))
            .transpose()?;
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::FillBetween {
            x: xv,
            y1: y1v,
            y2: y2v,
            color: col,
            alpha,
            edgecolor: ec,
            edgewidth: ew,
            label,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let xe = xerr
            .map(|o| extract_scalar_or_1d_f64(o, xv.len()))
            .transpose()?;
        if let Some(ref xev) = xe
            && xev.len() != xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: xerr length ({}) != x length ({})",
                xev.len(),
                xv.len()
            )));
        }
        let ye = yerr
            .map(|o| extract_scalar_or_1d_f64(o, yv.len()))
            .transpose()?;
        if let Some(ref yev) = ye
            && yev.len() != yv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: yerr length ({}) != y length ({})",
                yev.len(),
                yv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::Circle);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::ErrorBar {
            x: xv,
            y: yv,
            xerr: xe,
            yerr: ye,
            color: col,
            linewidth: lw,
            capsize,
            marker: mk,
            markersize: ms,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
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
        let (flat, nrows, ncols) = extract_2d_f64(data)?;
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        validate_colormap(&cmap)?;
        let interp = interpolation
            .map(parse_interpolation)
            .transpose()?
            .unwrap_or(megaplot_core::Interpolation::Nearest);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Image {
            data: flat,
            nrows,
            ncols,
            extent,
            colormap: cmap,
            vmin,
            vmax,
            origin_lower,
            interpolation: interp,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let xe = extract_1d_f64(x_edges)?;
        let ye = extract_1d_f64(y_edges)?;
        let (z_flat, nrows, ncols) = extract_2d_f64(z)?;
        if xe.len() != ncols + 1 || ye.len() != nrows + 1 {
            return Err(PyValueError::new_err(format!(
                "QuadMesh: expected x_edges len {} and y_edges len {}, got {} and {}",
                ncols + 1,
                nrows + 1,
                xe.len(),
                ye.len()
            )));
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        validate_colormap(&cmap)?;

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: xe,
            y_edges: ye,
            z: z_flat,
            nrows,
            ncols,
            colormap: cmap,
            vmin,
            vmax,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "Contour: incompatible x ({}), y ({}) for z shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        let levels_vec = match levels {
            None => auto_contour_levels(&zv, 8),
            Some(lobj) => {
                if !lobj.is_instance_of::<PyBool>()
                    && let Ok(count) = lobj.extract::<usize>()
                {
                    auto_contour_levels(&zv, count)
                } else {
                    extract_1d_f64(lobj)?
                }
            }
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        validate_colormap(&cmap)?;

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Contour {
            x: xv,
            y: yv,
            z: zv,
            nrows,
            ncols,
            levels: levels_vec,
            filled,
            colormap: cmap,
            vmin,
            vmax,
            linewidth,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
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
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let uv = extract_1d_or_2d_flat_f64(u)?;
        let vv = extract_1d_or_2d_flat_f64(v)?;
        if xv.len() != yv.len() || xv.len() != uv.len() || xv.len() != vv.len() {
            return Err(PyValueError::new_err(format!(
                "Quiver: x ({}), y ({}), u ({}), v ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                uv.len(),
                vv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Quiver {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            color: col,
            scale,
            linewidth: lw,
            head_length,
            head_width,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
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
        label = None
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
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "Surface3D: incompatible x ({}), y ({}) for z shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        validate_colormap(&cmap)?;

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Surface3D {
            x: xv,
            y: yv,
            z: zv,
            nrows,
            ncols,
            colormap: cmap,
            vmin,
            vmax,
            wireframe,
            alpha,
            label,
        });
        Ok(())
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
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "Scatter3D: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let default_area = self.spec.theme.marker_size * self.spec.theme.marker_size;
        let sizes_vec = match sizes {
            Some(s_obj) => {
                if let Ok(scalar) = s_obj.extract::<f64>() {
                    vec![scalar]
                } else {
                    let v = extract_1d_f64(s_obj)?;
                    if !v.is_empty() && v.len() != 1 && v.len() != xv.len() {
                        return Err(PyValueError::new_err(
                            "Scatter3D: incompatible sizes length",
                        ));
                    }
                    v
                }
            }
            None => vec![default_area],
        };
        let cv = c_values.map(extract_1d_f64).transpose()?;
        if let Some(ref cvec) = cv
            && cvec.len() != xv.len()
        {
            return Err(PyValueError::new_err(
                "Scatter3D: c_values length != x length",
            ));
        }
        if let Some(ref cm) = colormap {
            validate_colormap(cm)?;
        }
        let resolved_cmap = if cv.is_some() {
            Some(colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone()))
        } else {
            colormap
        };
        let col = self.resolve_axes_color(axes_id, color)?;

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Scatter3D {
            x: xv,
            y: yv,
            z: zv,
            sizes: sizes_vec,
            color: col,
            c_values: cv,
            colormap: resolved_cmap,
            vmin,
            vmax,
            alpha,
            label,
        });
        Ok(())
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
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "Line3D: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Line3D {
            x: xv,
            y: yv,
            z: zv,
            color: col,
            linewidth: lw,
            alpha,
            label,
        });
        Ok(())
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
        let verts = extract_mesh_vertices(vertices)?;
        let tris = extract_mesh_indices(indices)?;
        let n = verts.len();
        for tri in &tris {
            if tri.iter().any(|&idx| idx as usize >= n) {
                return Err(PyValueError::new_err(format!(
                    "Mesh3D: triangle index out of bounds for {n} vertices"
                )));
            }
        }
        let fc = self.resolve_axes_color(axes_id, face_color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let vc = vertex_colors
            .map(|o| extract_vertex_colors(o, cycle))
            .transpose()?;
        if let Some(ref vcol) = vc
            && vcol.len() != verts.len()
        {
            return Err(PyValueError::new_err(format!(
                "Mesh3D: vertex_colors length ({}) != vertices length ({n})",
                vcol.len()
            )));
        }

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: verts,
            indices: tris,
            vertex_colors: vc,
            face_color: fc,
            alpha,
            label,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        in_axes_fraction = false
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
        in_axes_fraction: bool,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(megaplot_style::TextAlign::Left);

        let ax = self.axes_mut(axes_id)?;
        ax.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            in_axes_fraction,
        });
        Ok(())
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
        pad_pt = None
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
    ) -> PyResult<()> {
        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(PyValueError::new_err("colorbar vmin/vmax must be finite"));
        }
        let target = parse_guide_target(
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
        )?;
        let side_val = parse_side(side)?;
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        validate_colormap(&cmap)?;
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;

        self.spec.guides.push(GuideSpec::Colorbar {
            target,
            side: side_val,
            colormap: cmap,
            vmin,
            vmax,
            label,
            ticks: ticks_vec,
            width_pt,
            pad_pt,
        });
        Ok(())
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
        auto_entries_from_axes_ids = None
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
    ) -> PyResult<()> {
        let target = parse_guide_target(
            target_kind,
            axes_id,
            row_start,
            row_end,
            col_start,
            col_end,
        )?;
        let loc_val = parse_legend_location(loc)?;
        let entries = match auto_entries_from_axes_ids {
            Some(ids) => {
                let mut collected = Vec::new();
                for id in ids {
                    let ax = self.axes_ref(id)?;
                    collected.extend(ax.auto_legend_entries());
                }
                collected
            }
            None => match &target {
                GuideTarget::Axes(id) => self.axes_ref(*id)?.auto_legend_entries(),
                _ => self.spec.auto_legend_entries(&target),
            },
        };

        self.spec.guides.push(GuideSpec::Legend {
            target,
            loc: loc_val,
            entries,
            title,
            ncols,
            frameon,
            fontsize,
        });
        Ok(())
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
        if gridsize == 0 {
            return Err(PyValueError::new_err("HexBin: gridsize must be >= 1"));
        }
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "HexBin: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        validate_colormap(&cmap)?;
        let parsed_norm = norm
            .map(parse_color_norm)
            .transpose()?
            .unwrap_or(ColorNorm::Linear);

        let (eff_vmin, eff_vmax) = match (vmin, vmax) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                let cells = compute_hexbin(&xv, &yv, gridsize);
                let mut cmin = f64::INFINITY;
                let mut cmax = f64::NEG_INFINITY;
                for cell in &cells {
                    let c = cell.count as f64;
                    cmin = cmin.min(c);
                    cmax = cmax.max(c);
                }
                if !cmin.is_finite() || !cmax.is_finite() {
                    cmin = 0.0;
                    cmax = 1.0;
                }
                (vmin.unwrap_or(cmin), vmax.unwrap_or(cmax))
            }
        };

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::HexBin {
            x: xv,
            y: yv,
            gridsize,
            colormap: cmap,
            vmin,
            vmax,
            norm: parsed_norm,
            alpha,
            label,
            zorder: zo,
        });
        Ok((eff_vmin, eff_vmax))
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
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Stem: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        if !baseline.is_finite() {
            return Err(PyValueError::new_err("Stem: baseline must be finite"));
        }
        let lc = self.resolve_axes_color(axes_id, line_color)?;
        let mc = match marker_color {
            Some(s) => {
                let cycle = self
                    .axes_ref(axes_id)?
                    .config
                    .cycle
                    .as_ref()
                    .unwrap_or(&self.spec.theme.cycle);
                parse_color_spec(s, Some(cycle))?
            }
            None => lc,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Stem {
            x: xv,
            y: yv,
            baseline,
            line_color: lc,
            marker_color: mc,
            linewidth: lw,
            markersize: ms,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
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
        let vals = extract_1d_f64(values)?;
        let lbls = labels.unwrap_or_default();
        if !lbls.is_empty() && lbls.len() != vals.len() {
            return Err(PyValueError::new_err(format!(
                "Pie: labels length ({}) != values length ({})",
                lbls.len(),
                vals.len()
            )));
        }
        let exp = explode.map(extract_1d_f64).transpose()?.unwrap_or_default();
        if !exp.is_empty() && exp.len() != vals.len() {
            return Err(PyValueError::new_err(format!(
                "Pie: explode length ({}) != values length ({})",
                exp.len(),
                vals.len()
            )));
        }
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle)
            .clone();
        let cols = match colors {
            Some(cs) => {
                if !cs.is_empty() && cs.len() != vals.len() {
                    return Err(PyValueError::new_err(format!(
                        "Pie: colors length ({}) != values length ({})",
                        cs.len(),
                        vals.len()
                    )));
                }
                let mut out = Vec::with_capacity(cs.len());
                for c in &cs {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                out
            }
            None => Vec::new(),
        };

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Pie {
            values: vals,
            labels: lbls,
            colors: cols,
            explode: exp,
            start_angle_deg,
            show_pct,
            alpha,
            zorder: zo,
        });
        Ok(())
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
        zorder = None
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
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (uv, nrows, ncols) = extract_2d_f64(u)?;
        let (vv, vnrows, vncols) = extract_2d_f64(v)?;
        if nrows != vnrows || ncols != vncols {
            return Err(PyValueError::new_err(format!(
                "StreamPlot: u shape ({nrows}, {ncols}) != v shape ({vnrows}, {vncols})"
            )));
        }
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "StreamPlot: incompatible x ({}), y ({}) for u/v shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        if let Some(ref cm) = colormap {
            validate_colormap(cm)?;
        }
        let col = match (color, colormap.as_ref()) {
            (Some(c), _) => Some(self.resolve_axes_color(axes_id, Some(c))?),
            (None, None) => Some(self.resolve_axes_color(axes_id, None)?),
            (None, Some(_)) => None,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::StreamPlot {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            nrows,
            ncols,
            density,
            color: col,
            colormap,
            linewidth: lw,
            arrow_size,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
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
        label = None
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
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
        });
        Ok(())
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
        label = None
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
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
        });
        Ok(())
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
        label = None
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
        label: Option<String>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            label,
        });
        Ok(())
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
        label = None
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
        label: Option<String>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            label,
        });
        Ok(())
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
        alpha = 1.0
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
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        cx,
        cy,
        radius,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0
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
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        points,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0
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
    ) -> PyResult<()> {
        let pts = extract_points_2d(points)?;
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Polygon {
            points: pts,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
        });
        Ok(())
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
        font_size = None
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
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color: col,
            linewidth: lw,
            head_length,
            head_width,
            font_size,
        });
        Ok(())
    }

    pub fn to_svg(&self) -> PyResult<String> {
        megaplot_export_svg::render_svg(&self.spec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (backend = None))]
    pub fn to_svg_with_backend(&self, backend: Option<&str>) -> PyResult<String> {
        let use_typst = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Typst),
            None => false,
        };
        if use_typst {
            megaplot_export_typst::compile_typst_svg(&self.spec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        } else {
            megaplot_export_svg::render_svg(&self.spec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
    }

    pub fn to_typst(&self) -> PyResult<String> {
        megaplot_export_typst::render_typst(&self.spec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub fn to_pdf<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = megaplot_export_pdf::render_pdf(&self.spec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (backend = None))]
    pub fn to_pdf_with_backend(
        &self,
        py: Python<'_>,
        backend: Option<&str>,
    ) -> PyResult<Py<PyBytes>> {
        let use_typst = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Typst),
            None => false,
        };
        let bytes = if use_typst {
            megaplot_export_typst::compile_typst_pdf(&self.spec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        } else {
            megaplot_export_pdf::render_pdf(&self.spec)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        };
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    #[pyo3(signature = (dpi = None))]
    pub fn to_png<'py>(&self, py: Python<'py>, dpi: Option<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let bytes = megaplot_render_wgpu::render_png(&self.spec, eff_dpi)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (dpi = None, backend = None))]
    pub fn to_png_with_backend(
        &self,
        py: Python<'_>,
        dpi: Option<f64>,
        backend: Option<&str>,
    ) -> PyResult<Py<PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        if let Some(b) = backend
            && matches!(parse_backend_kind(b)?, BackendKind::Typst)
        {
            let bytes = megaplot_export_typst::compile_typst_png(&self.spec, eff_dpi)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            return Ok(PyBytes::new(py, &bytes).unbind());
        }
        let opts = match backend {
            None => RenderOptions::quality(eff_dpi),
            Some(b) => match parse_backend_kind(b)? {
                BackendKind::WgpuFast => RenderOptions::fast(eff_dpi),
                BackendKind::WgpuQuality | BackendKind::Auto => RenderOptions::quality(eff_dpi),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "backend '{b}' ({other:?}) does not produce raster PNG bytes"
                    )));
                }
            },
        };
        let bytes = megaplot_render_wgpu::render_png_with_options(&self.spec, &opts)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    #[pyo3(signature = (dpi = None, fast = None))]
    pub fn to_rgba<'py>(
        &self,
        py: Python<'py>,
        dpi: Option<f64>,
        fast: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let opts = if fast.unwrap_or(true) {
            RenderOptions::fast(eff_dpi)
        } else {
            RenderOptions::quality(eff_dpi)
        };
        let img = megaplot_render_wgpu::render_rgba_with_options(&self.spec, &opts)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let arr1 = PyArray1::from_vec(py, img.pixels);
        arr1.reshape([img.height as usize, img.width as usize, 4])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub fn to_html(&self) -> PyResult<String> {
        megaplot_wasm::render_interactive_html(&self.spec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub fn to_json(&self) -> PyResult<String> {
        self.spec
            .to_json()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[staticmethod]
    pub fn from_json(json: &str) -> PyResult<Self> {
        let spec = FigureSpec::from_json(json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        spec.validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { spec })
    }

    pub fn layout_json(&self) -> PyResult<String> {
        let layout = megaplot_layout::solve_layout(&self.spec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        serde_json::to_string_pretty(&layout)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}
