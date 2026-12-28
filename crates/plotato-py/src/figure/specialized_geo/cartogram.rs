//! Cartogram configuration helpers and PyO3 methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

impl FigureHandle {
    #[allow(clippy::too_many_arguments)]
    fn build_cartogram_config(
        &self,
        axes_id: usize,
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
    ) -> PyResult<CartogramConfig> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_kind =
            CartogramKind::from_name(kind).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ec = match edgecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };
        Ok(CartogramConfig {
            kind: parsed_kind,
            colormap: colormap.unwrap_or("Viridis").to_string(),
            vmin,
            vmax,
            edgecolor: ec,
            edgewidth: edgewidth.unwrap_or(0.65),
            alpha: alpha.unwrap_or(0.90).clamp(0.0, 1.0) as f32,
            max_iter,
            padding,
            area_scale,
            show_background,
            show_labels,
            label_fontsize,
            grid_size,
            diffusion_passes,
            zorder: zorder.unwrap_or(3),
        })
    }

    fn cartogram_result_to_py(
        py: Python<'_>,
        res: plotato_core::CartogramResult,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item(
            "kind",
            match res.kind {
                CartogramKind::Dorling => "dorling",
                CartogramKind::Contiguous => "contiguous",
            },
        )?;
        d.set_item("vmin", res.vmin)?;
        d.set_item("vmax", res.vmax)?;
        d.set_item("max_overlap", res.max_overlap)?;
        d.set_item("initial_area_error", res.initial_area_error)?;
        d.set_item("final_area_error", res.final_area_error)?;
        d.set_item("deformed_areas", res.deformed_areas)?;
        d.set_item("target_areas", res.target_areas)?;
        let circles_list = PyList::empty(py);
        for c in res.circles {
            let cd = PyDict::new(py);
            cd.set_item("x", c.x)?;
            cd.set_item("y", c.y)?;
            cd.set_item("radius", c.radius)?;
            cd.set_item("orig_x", c.orig_x)?;
            cd.set_item("orig_y", c.orig_y)?;
            cd.set_item("value", c.value)?;
            cd.set_item("color_value", c.color_value)?;
            cd.set_item("label", c.label)?;
            cd.set_item("color", c.color_hex)?;
            circles_list.append(cd)?;
        }
        d.set_item("circles", circles_list)?;
        Ok(d.into_any().unbind())
    }
}

#[pymethods]
impl FigureHandle {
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
        if codes.len() != values.len() {
            return Err(PyValueError::new_err(format!(
                "cartogram codes ({}) and values ({}) must have equal length",
                codes.len(),
                values.len()
            )));
        }
        let cfg = self.build_cartogram_config(
            axes_id,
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
        )?;
        let ne_res =
            NaturalEarthResolution::from_name(resolution).map_err(PyValueError::new_err)?;
        let theme = self.spec.effective_theme();
        let pairs: Vec<(&str, f64)> = codes
            .iter()
            .map(String::as_str)
            .zip(values.iter().copied())
            .collect();
        let col_pairs_owned: Option<Vec<(&str, f64)>> = match (&color_codes, &color_values) {
            (Some(cc), Some(cv)) => {
                if cc.len() != cv.len() {
                    return Err(PyValueError::new_err(
                        "color_codes and color_values must have equal length",
                    ));
                }
                Some(
                    cc.iter()
                        .map(String::as_str)
                        .zip(cv.iter().copied())
                        .collect(),
                )
            }
            _ => None,
        };
        let ax = self.axes_mut(axes_id)?;
        let res = apply_country_cartogram(
            ax,
            &pairs,
            col_pairs_owned.as_deref(),
            &cfg,
            &theme,
            ne_res,
            cache_dir.map(std::path::Path::new),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::cartogram_result_to_py(py, res)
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
        let cfg = self.build_cartogram_config(
            axes_id,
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
        )?;
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        let res = apply_geojson_cartogram(
            ax,
            geojson,
            value_property,
            color_property,
            label_property,
            &cfg,
            &theme,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::cartogram_result_to_py(py, res)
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
        let cfg = self.build_cartogram_config(
            axes_id,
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
        )?;
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        let res = apply_cartogram(
            ax,
            &rings_per_feature,
            &values,
            color_values.as_deref(),
            labels.as_deref(),
            &cfg,
            &theme,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::cartogram_result_to_py(py, res)
    }
}
