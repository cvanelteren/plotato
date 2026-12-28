//! Bivariate choropleth configuration helpers and PyO3 methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

impl FigureHandle {
    #[allow(clippy::too_many_arguments)]
    fn build_bivariate_config(
        &self,
        axes_id: usize,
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
    ) -> PyResult<BivariateChoroplethConfig> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());

        let parsed_palette = if let Some(matrix) = custom_colors {
            let mut rows = Vec::with_capacity(matrix.len());
            for row in matrix {
                let mut r = Vec::with_capacity(row.len());
                for c in row {
                    r.push(parse_color_spec(&c, Some(&cycle))?);
                }
                rows.push(r);
            }
            BivariatePalette::Custom(rows)
        } else {
            BivariatePalette::from_name(palette)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
        };

        let parsed_binning = match binning.trim().to_ascii_lowercase().as_str() {
            "quantile" | "quantiles" => BivariateBinning::Quantile,
            "equal" | "linear" | "uniform" => BivariateBinning::Equal,
            "manual" | "custom" => {
                let xb = x_breaks.ok_or_else(|| {
                    PyValueError::new_err("manual bivariate binning requires x_breaks")
                })?;
                let yb = y_breaks.ok_or_else(|| {
                    PyValueError::new_err("manual bivariate binning requires y_breaks")
                })?;
                BivariateBinning::Manual {
                    x_breaks: xb,
                    y_breaks: yb,
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid bivariate binning {other:?}; expected 'quantile', 'equal', or 'manual'"
                )));
            }
        };

        let parsed_shape = BivariateLegendShape::from_name(legend_shape)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let ec = match edgecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };
        let mc = match missing_color {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };
        let bg = match legend_bg_color {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };

        Ok(BivariateChoroplethConfig {
            n_bins,
            palette: parsed_palette,
            binning: parsed_binning,
            edgecolor: ec,
            edgewidth: edgewidth.unwrap_or(0.45),
            alpha: alpha.unwrap_or(0.95).clamp(0.0, 1.0) as f32,
            missing_color: mc,
            missing_alpha: missing_alpha.unwrap_or(1.0).clamp(0.0, 1.0) as f32,
            show_legend,
            legend_shape: parsed_shape,
            legend_bounds,
            legend_loc: legend_loc.to_string(),
            legend_size,
            x_label: x_label.to_string(),
            y_label: y_label.to_string(),
            legend_fontsize,
            legend_bg_color: bg,
            zorder: zorder.unwrap_or(2),
        })
    }

    fn bivariate_result_to_py(
        py: Python<'_>,
        res: plotato_core::BivariateChoroplethResult,
    ) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("n_bins", res.n_bins)?;
        d.set_item("x_edges", res.x_edges)?;
        d.set_item("y_edges", res.y_edges)?;
        d.set_item("bins", res.bins)?;
        d.set_item("palette", res.palette_hex)?;
        Ok(d.into_any().unbind())
    }
}

#[pymethods]
impl FigureHandle {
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
        if codes.len() != x_values.len() || codes.len() != y_values.len() {
            return Err(PyValueError::new_err(format!(
                "bivariate codes ({}), x_values ({}), and y_values ({}) must have equal length",
                codes.len(),
                x_values.len(),
                y_values.len()
            )));
        }
        let cfg = self.build_bivariate_config(
            axes_id,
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
        )?;
        let ne_res =
            NaturalEarthResolution::from_name(resolution).map_err(PyValueError::new_err)?;
        let theme = self.spec.effective_theme();
        let triples: Vec<(&str, f64, f64)> = codes
            .iter()
            .zip(x_values.iter())
            .zip(y_values.iter())
            .map(|((c, &x), &y)| (c.as_str(), x, y))
            .collect();
        let ax = self.axes_mut(axes_id)?;
        let res = apply_country_bivariate_choropleth(
            ax,
            &triples,
            &cfg,
            &theme,
            ne_res,
            cache_dir.map(std::path::Path::new),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::bivariate_result_to_py(py, res)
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
        let cfg = self.build_bivariate_config(
            axes_id,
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
        )?;
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        let res =
            apply_geojson_bivariate_choropleth(ax, geojson, x_property, y_property, &cfg, &theme)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::bivariate_result_to_py(py, res)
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
        let cfg = self.build_bivariate_config(
            axes_id,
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
        )?;
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        let res =
            apply_bivariate_choropleth(ax, &rings_per_feature, &x_values, &y_values, &cfg, &theme)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::bivariate_result_to_py(py, res)
    }
}
