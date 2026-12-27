//! Specialized statistical/network/dynamical plots, datashade, and geographic layers.

use super::FigureHandle;
use super::helpers::prelude::*;
use super::helpers::*;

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
        let vals = extract_1d_f64(values)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let ec = match edgecolor {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let cfg = TreemapConfig {
            pad,
            alpha,
            edgecolor: ec,
            edgewidth,
            fontsize,
            show_values,
            colors: parsed_colors,
            ..TreemapConfig::default()
        };
        let lbl_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let ax = self.axes_mut(axes_id)?;
        apply_treemap(ax, &lbl_refs, &vals, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let vals = extract_1d_f64(values)?;
        if sources.len() != targets.len() || sources.len() != vals.len() {
            return Err(PyValueError::new_err(format!(
                "sankey length mismatch: sources={}, targets={}, values={}",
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
            flow_alpha,
            flow_curvature,
            smooth_steps,
            show_node_labels,
            show_flow_labels,
            show_values,
            fontsize,
            ..SankeyConfig::default()
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        apply_sankey(ax, &flows, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let x_vec = extract_1d_f64(xg)?;
        let y_vec = extract_1d_f64(yg)?;
        let (u_vec, u_rows, u_cols) = extract_2d_f64(u)?;
        let (v_vec, v_rows, v_cols) = extract_2d_f64(v)?;
        if (u_rows, u_cols) != (v_rows, v_cols) || u_rows != y_vec.len() || u_cols != x_vec.len() {
            return Err(PyValueError::new_err(format!(
                "curved_quiver shape mismatch: xg={}, yg={}, u=({u_rows},{u_cols}), v=({v_rows},{v_cols})",
                x_vec.len(),
                y_vec.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_color = color
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let cfg = CurvedQuiverConfig {
            density,
            grains,
            scale,
            uniform_length,
            n_steps,
            integrator: parse_integrator_kind(integrator)?,
            arrow_at_end,
            arrow_size,
            linewidth,
            alpha,
            color: parsed_color,
            colormap: cmap,
            label,
            ..CurvedQuiverConfig::default()
        };
        let ax = self.axes_mut(axes_id)?;
        apply_curved_quiver(ax, &x_vec, &y_vec, &u_vec, &v_vec, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let fcs = extract_1d_f64(log2fc)?;
        let pvals = extract_1d_f64(pvalues)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = VolcanoConfig {
            fc_thresh,
            p_thresh,
            top_n_labels,
            up_color: up_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            down_color: down_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            ns_color: ns_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            ns_marker_size,
            alpha,
            ns_alpha,
            show_thresholds,
            label_fontsize,
            up_label: up_label.to_string(),
            down_label: down_label.to_string(),
            ns_label: ns_label.to_string(),
        };
        let lbl_refs: Option<Vec<&str>> = labels
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let ax = self.axes_mut(axes_id)?;
        apply_volcano(ax, &fcs, &pvals, lbl_refs.as_deref(), &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let ests = extract_1d_f64(estimates)?;
        let lows = extract_1d_f64(ci_low)?;
        let highs = extract_1d_f64(ci_high)?;
        let n = ests.len();
        if labels.len() != n || lows.len() != n || highs.len() != n {
            return Err(PyValueError::new_err(format!(
                "forest length mismatch: labels={}, estimates={}, ci_low={}, ci_high={}",
                labels.len(),
                n,
                lows.len(),
                highs.len()
            )));
        }
        let wts = match weights {
            Some(obj) => {
                let v = extract_1d_f64(obj)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "forest weights length ({}) != estimates length ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        if let Some(ref flags) = is_summary
            && flags.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "forest is_summary length ({}) != estimates length ({n})",
                flags.len()
            )));
        }

        let entries: Vec<ForestEntry> = (0..n)
            .map(|i| ForestEntry {
                label: labels[i].clone(),
                estimate: ests[i],
                ci_low: lows[i],
                ci_high: highs[i],
                weight: wts.as_ref().and_then(|v| {
                    let w = v[i];
                    (w.is_finite() && w > 0.0).then_some(w)
                }),
                is_summary: is_summary.as_ref().is_some_and(|f| f[i]),
            })
            .collect();

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = ForestConfig {
            null_value,
            show_null_line,
            show_ci_text,
            decimals,
            show_pooled,
            pooled_label: pooled_label.to_string(),
            pooled_override,
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            summary_color: summary_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            min_marker_size,
            max_marker_size,
            whisker_linewidth,
            capsize,
            fontsize,
            xlabel,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_forest(ax, &entries, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let vals = extract_1d_f64(samples)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = QqPlotConfig {
            quartile_line,
            show_ci,
            ci_level,
            point_color: point_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            line_color: line_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            band_color: band_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            linewidth,
            alpha,
            band_alpha,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_qqplot(ax, &vals, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let v1 = extract_1d_f64(m1)?;
        let v2 = extract_1d_f64(m2)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = BlandAltmanConfig {
            loa_sd,
            show_band,
            show_annotations,
            decimals,
            point_color: point_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            mean_color: mean_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            loa_color: loa_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            band_color: band_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            alpha,
            band_alpha,
            fontsize,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_bland_altman(ax, &v1, &v2, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let (flat, nrows, ncols) = extract_2d_f64(matrix)?;
        if nrows != ncols {
            return Err(PyValueError::new_err(format!(
                "chord expects a square 2D matrix, got ({nrows}, {ncols})"
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let cfg = ChordConfig {
            gap_deg,
            radius,
            inner_radius,
            alpha,
            fontsize,
            show_labels,
            rotate_labels,
            start_angle_deg,
            colors: parsed_colors,
            ..ChordConfig::default()
        };
        let lbl_owned = labels.unwrap_or_default();
        let lbl_refs: Vec<&str> = lbl_owned.iter().map(String::as_str).collect();
        let ax = self.axes_mut(axes_id)?;
        apply_chord(ax, &flat, nrows, &lbl_refs, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let (flat, nrows, ncols) = extract_2d_f64(rows)?;
        if ncols != columns.len() {
            return Err(PyValueError::new_err(format!(
                "parallel_coords columns length ({}) != rows width ({ncols})",
                columns.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let cfg = ParallelCoordsConfig {
            normalize,
            curved,
            curve_steps,
            linewidth,
            alpha,
            show_bounds,
            colors: parsed_colors,
            ..ParallelCoordsConfig::default()
        };
        let col_refs: Vec<&str> = columns.iter().map(String::as_str).collect();
        let row_slices: Vec<&[f64]> = (0..nrows)
            .map(|r| &flat[r * ncols..(r + 1) * ncols])
            .collect();
        let gids = group_ids.unwrap_or_default();
        let glbl_owned = group_labels.unwrap_or_default();
        let glbl_refs: Vec<&str> = glbl_owned.iter().map(String::as_str).collect();
        let ax = self.axes_mut(axes_id)?;
        apply_parallel_coords(ax, &col_refs, &row_slices, &gids, &glbl_refs, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let (flat, n_series, n_axes) = extract_2d_f64(series_values)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_bg = match bg_color {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let parsed_marker = parse_marker(marker)?;
        let cfg = RadarConfig {
            n_rings,
            circular,
            r_lim,
            fill,
            fill_alpha,
            linewidth,
            marker: parsed_marker,
            markersize,
            start_angle_deg,
            show_labels,
            show_ring_labels,
            fontsize,
            bg_color: parsed_bg,
            colors: parsed_colors,
            ..RadarConfig::default()
        };
        let ax_lbl_refs: Vec<&str> = axes_labels.iter().map(String::as_str).collect();
        let ser_lbl_owned = series_labels.unwrap_or_else(|| vec![String::new(); n_series]);
        let series_vec: Vec<(&str, &[f64])> = (0..n_series)
            .map(|s| {
                let lbl = ser_lbl_owned.get(s).map(String::as_str).unwrap_or("");
                (lbl, &flat[s * n_axes..(s + 1) * n_axes])
            })
            .collect();
        let ax = self.axes_mut(axes_id)?;
        apply_radar(ax, &ax_lbl_refs, &series_vec, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        let n = xs.len();
        if ys.len() != n {
            return Err(PyValueError::new_err(format!(
                "fixed_points length mismatch: x={n}, y={}",
                ys.len()
            )));
        }

        // Parse stability from a single broadcast value or a 1D sequence of str / bool / int.
        let parse_one_stability = |obj: &Bound<'_, PyAny>| -> PyResult<StabilityKind> {
            if obj.is_instance_of::<PyBool>() {
                let b: bool = obj.extract()?;
                return Ok(if b {
                    StabilityKind::Stable
                } else {
                    StabilityKind::Unstable
                });
            }
            if let Ok(s) = obj.extract::<String>() {
                return StabilityKind::from_name(&s)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
            if let Ok(code) = obj.extract::<i32>() {
                return StabilityKind::from_code(code)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
            // Handle numpy scalar bool / int / str via .item()
            if let Ok(item) = obj.call_method0("item") {
                if item.is_instance_of::<PyBool>() {
                    let b: bool = item.extract()?;
                    return Ok(if b {
                        StabilityKind::Stable
                    } else {
                        StabilityKind::Unstable
                    });
                }
                if let Ok(s) = item.extract::<String>() {
                    return StabilityKind::from_name(&s)
                        .map_err(|e| PyValueError::new_err(e.to_string()));
                }
                if let Ok(code) = item.extract::<i32>() {
                    return StabilityKind::from_code(code)
                        .map_err(|e| PyValueError::new_err(e.to_string()));
                }
            }
            Err(PyValueError::new_err(format!(
                "invalid stability entry {obj:?}; expected str, bool, or int code (1, -1, 0, 2)"
            )))
        };

        let stabilities: Vec<StabilityKind> = if stability.is_instance_of::<PyBool>()
            || stability.extract::<String>().is_ok()
            || stability.extract::<i32>().is_ok()
        {
            vec![parse_one_stability(stability)?; n]
        } else {
            let mut out = Vec::with_capacity(n);
            for item in stability.try_iter()? {
                out.push(parse_one_stability(&item?)?);
            }
            if out.len() != n {
                return Err(PyValueError::new_err(format!(
                    "fixed_points length mismatch: x={n}, stability={}",
                    out.len()
                )));
            }
            out
        };

        if let Some(ref lbls) = labels
            && lbls.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "fixed_points length mismatch: x={n}, labels={}",
                lbls.len()
            )));
        }

        let mut points = Vec::with_capacity(n);
        for i in 0..n {
            let mut pt = FixedPoint::new(xs[i], ys[i], stabilities[i]);
            if let Some(ref lbls) = labels
                && let Some(ref s) = lbls[i]
                && !s.trim().is_empty()
            {
                pt.label = Some(s.clone());
            }
            points.push(pt);
        }

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = FixedPointsConfig {
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            bifurcation_color: bifurcation_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            edge_width,
            label_fontsize,
            show_legend,
            stable_label: stable_label.to_string(),
            unstable_label: unstable_label.to_string(),
            saddle_label: saddle_label.to_string(),
            bifurcation_label: bifurcation_label.to_string(),
            zorder,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_fixed_points(ax, &points, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        let mut stab_vec = Vec::with_capacity(xs.len());
        for item in stable.try_iter()? {
            let obj = item?;
            stab_vec.push(obj.is_truthy()?);
        }

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = BifurcationConfig {
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            unstable_color: unstable_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            linewidth,
            unstable_linestyle: parse_linestyle(unstable_linestyle)?,
            mark_bifurcations,
            bifurcation_color: bifurcation_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            bifurcation_size,
            stable_label,
            unstable_label,
            alpha,
            zorder,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_bifurcation(ax, &xs, &ys, &stab_vec, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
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
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        let pos_vec = match arrow_positions {
            Some(obj) => Some(extract_1d_f64(obj)?),
            None => None,
        };

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = TrajectoryConfig {
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            linewidth,
            linestyle: parse_linestyle(linestyle)?,
            alpha,
            n_arrows,
            arrow_positions: pos_vec,
            arrow_size,
            start_marker,
            end_marker,
            label,
            zorder,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_trajectory(ax, &xs, &ys, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    pub fn set_basemap(&mut self, axes_id: usize, preset: &str) -> PyResult<()> {
        let parsed =
            BasemapPreset::from_name(preset).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ax = self.axes_mut(axes_id)?;
        ax.apply_basemap(parsed);
        Ok(())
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
        if codes.len() != values.len() {
            return Err(PyValueError::new_err(format!(
                "country_choropleth codes ({}) and values ({}) must have equal length",
                codes.len(),
                values.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = build_choropleth_config(
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            zorder,
            &cycle,
        )?;
        let pairs: Vec<(&str, f64)> = codes
            .iter()
            .map(String::as_str)
            .zip(values.iter().copied())
            .collect();
        let ax = self.axes_mut(axes_id)?;
        apply_country_choropleth(ax, &pairs, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = build_choropleth_config(
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            zorder,
            &cycle,
        )?;
        let ax = self.axes_mut(axes_id)?;
        apply_geojson_choropleth(ax, geojson, value_property, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let (values, nrows, ncols) = extract_2d_f64(data)?;
        let parsed_interp = RasterInterp::from_name(interp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown interp `{interp}`")))?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_crs = match source_crs {
            None => InputCrs::Geographic,
            Some(s) => InputCrs::parse(s).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unsupported built-in source_crs {s:?}; install `pyproj` for exotic projected CRSs"
                ))
            })?,
        };
        let mut cfg = GeoRasterConfig {
            vmin,
            vmax,
            interp: parsed_interp,
            nodata,
            out_rows,
            out_cols,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
            zorder: zorder.unwrap_or(1),
            source_crs: parsed_crs,
            affine,
            ..GeoRasterConfig::default()
        };
        if let Some(cm) = colormap {
            cfg.colormap = cm.to_string();
        }
        let extent = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        apply_geo_raster(ax, &values, nrows, ncols, extent, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let parsed_interp = RasterInterp::from_name(interp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown interp `{interp}`")))?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_crs = match source_crs {
            None => InputCrs::Geographic,
            Some(s) => InputCrs::parse(s).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unsupported built-in source_crs {s:?}; install `pyproj` for exotic projected CRSs"
                ))
            })?,
        };
        let cfg = GeoRasterConfig {
            interp: parsed_interp,
            out_rows,
            out_cols,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
            zorder: zorder.unwrap_or(1),
            source_crs: parsed_crs,
            affine,
            ..GeoRasterConfig::default()
        };
        let extent = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
        let ax = self.axes_mut(axes_id)?;
        apply_geo_rgba_raster(ax, rgba, nrows, ncols, extent, &cfg)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let (values, nrows, ncols) = extract_2d_f64(elevation)?;
        let parsed_blend = BlendMode::from_name(blend_mode).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
            ))
        })?;
        let parsed_interp = RasterInterp::from_name(interp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown interp `{interp}`")))?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_crs = match source_crs {
            None => InputCrs::Geographic,
            Some(s) => InputCrs::parse(s).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unsupported built-in source_crs {s:?}; install `pyproj` for exotic projected CRSs"
                ))
            })?,
        };
        let parsed_norm = match color_norm {
            Some(n) if !n.is_none() => Some(parse_color_norm(n)?),
            _ => None,
        };
        if let Some(ref cm) = colormap
            && !cm.trim().is_empty()
        {
            self.validate_colormap(cm)?;
        }
        let mut light = if let Some(ls) = lights {
            let dls = ls
                .into_iter()
                .map(|(az, alt, w)| DirectionalLight::new(az, alt, w))
                .collect();
            LightSource::with_lights(dls)
        } else if multidirectional {
            LightSource::swiss(azdeg, altdeg)
        } else {
            LightSource::new(azdeg, altdeg)
        };
        light.hsv_min_val = hsv_min_val;
        light.hsv_max_val = hsv_max_val;
        light.hsv_min_sat = hsv_min_sat;
        light.hsv_max_sat = hsv_max_sat;

        let cfg = HillshadeConfig {
            colormap,
            vmin,
            vmax,
            color_norm: parsed_norm,
            light,
            blend_mode: parsed_blend,
            vert_exag,
            dx,
            dy,
            fraction,
            extent,
            origin_lower,
            interp: parsed_interp,
            nodata,
            out_rows,
            out_cols,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
            zorder: zorder.unwrap_or(1),
            source_crs: parsed_crs,
            affine,
        };
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        let ax = self.axes_mut(axes_id)?;
        apply_hillshade(ax, &values, nrows, ncols, &cfg, &custom_cmaps, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let parsed_blend = BlendMode::from_name(blend_mode).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
            ))
        })?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_norm = match color_norm {
            Some(n) if !n.is_none() => Some(parse_color_norm(n)?),
            _ => None,
        };
        if let Some(ref cm) = colormap
            && !cm.trim().is_empty()
        {
            self.validate_colormap(cm)?;
        }
        let mut light = if let Some(ls) = lights {
            let dls = ls
                .into_iter()
                .map(|(az, alt, w)| DirectionalLight::new(az, alt, w))
                .collect();
            LightSource::with_lights(dls)
        } else if multidirectional {
            LightSource::swiss(azdeg, altdeg)
        } else {
            LightSource::new(azdeg, altdeg)
        };
        light.hsv_min_val = hsv_min_val;
        light.hsv_max_val = hsv_max_val;
        light.hsv_min_sat = hsv_min_sat;
        light.hsv_max_sat = hsv_max_sat;

        let cfg = DrapeTerrainConfig {
            colormap,
            vmin,
            vmax,
            color_norm: parsed_norm,
            light,
            blend_mode: parsed_blend,
            vert_exag,
            dx,
            dy,
            fraction,
            wireframe,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
        };
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        apply_drape_terrain(ax, &xv, &yv, &zv, nrows, ncols, &cfg, &custom_cmaps, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        if !alpha.is_finite() || !min_alpha.is_finite() {
            return Err(PyValueError::new_err(
                "datashade alpha and min_alpha must be finite",
            ));
        }
        let x_buf = borrow_1d_f64(x)?;
        let y_buf = borrow_1d_f64(y)?;
        let v_buf = match values {
            Some(v) => Some(borrow_1d_f64(v)?),
            None => None,
        };
        let agg_parsed = agg
            .parse::<DatashadeAgg>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let how_parsed = how
            .parse::<DatashadeHow>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range,
            y_range,
            vmin,
            vmax,
            agg: agg_parsed,
            how: how_parsed,
            cmap: cmap.to_string(),
            spread_px,
            dynspread,
            max_spread_px,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            min_alpha: min_alpha.clamp(0.0, 1.0) as f32,
            zorder,
            label,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_points_at_protected(
            &mut self.spec,
            axes_id,
            x_buf.as_slice(),
            y_buf.as_slice(),
            v_buf.as_ref().map(|b| b.as_slice()),
            &cfg,
            replace_idx,
            protected_colormaps.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.vmin,
            res.vmax,
            res.total_binned,
            res.cmap,
            res.series_index,
            res.colorbar_log_scale,
        ))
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
        if !alpha.is_finite() || !min_alpha.is_finite() {
            return Err(PyValueError::new_err(
                "datashade alpha and min_alpha must be finite",
            ));
        }
        let x_buf = borrow_1d_f64(x)?;
        let y_buf = borrow_1d_f64(y)?;
        let v_buf = match values {
            Some(v) => Some(borrow_1d_f64(v)?),
            None => None,
        };
        let agg_parsed = agg
            .parse::<DatashadeAgg>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let how_parsed = how
            .parse::<DatashadeHow>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range,
            y_range,
            vmin,
            vmax,
            agg: agg_parsed,
            how: how_parsed,
            cmap: cmap.to_string(),
            spread_px,
            dynspread,
            max_spread_px,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            min_alpha: min_alpha.clamp(0.0, 1.0) as f32,
            zorder,
            label,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_lines_at_protected(
            &mut self.spec,
            axes_id,
            x_buf.as_slice(),
            y_buf.as_slice(),
            v_buf.as_ref().map(|b| b.as_slice()),
            &cfg,
            replace_idx,
            protected_colormaps.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.vmin,
            res.vmax,
            res.total_binned,
            res.cmap,
            res.series_index,
            res.colorbar_log_scale,
        ))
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
        if !alpha.is_finite() || !min_alpha.is_finite() {
            return Err(PyValueError::new_err(
                "datashade alpha and min_alpha must be finite",
            ));
        }
        let x_buf = borrow_1d_f64(x)?;
        let y_buf = borrow_1d_f64(y)?;
        let cat_buf = borrow_1d_u32(categories)?;
        let how_parsed = how
            .parse::<DatashadeHow>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range,
            y_range,
            how: how_parsed,
            spread_px,
            dynspread,
            max_spread_px,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            min_alpha: min_alpha.clamp(0.0, 1.0) as f32,
            zorder,
            label,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_categorical_at_protected(
            &mut self.spec,
            axes_id,
            x_buf.as_slice(),
            y_buf.as_slice(),
            cat_buf.as_slice(),
            &colors,
            &cfg,
            replace_idx,
            protected_colormaps.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.vmin,
            res.vmax,
            res.total_binned,
            res.cmap,
            res.series_index,
            res.colorbar_log_scale,
        ))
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
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = GreatCircleConfig::default();
        if let Some(c) = color {
            cfg.color = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(lw) = linewidth {
            ensure_positive_finite(lw, "linewidth")?;
            cfg.linewidth = lw;
        }
        if let Some(ls) = linestyle {
            cfg.linestyle = parse_linestyle(ls)?;
        }
        if let Some(a) = alpha {
            if !a.is_finite() {
                return Err(PyValueError::new_err("alpha must be finite"));
            }
            cfg.alpha = a as f32;
        }
        if let Some(n) = n_points {
            cfg.n_points = n;
        }
        if let Some(n) = n_arrows {
            cfg.arrows = n;
        }
        if let Some(sz) = arrow_size {
            ensure_positive_finite(sz, "arrow_size")?;
            cfg.arrow_head_length = sz;
            cfg.arrow_head_width = sz * (5.5 / 7.5);
        }
        if let Some(show) = endpoint_markers {
            cfg.show_endpoints = show;
        }
        if let Some(ms) = marker_size {
            ensure_positive_finite(ms, "marker_size")?;
            cfg.endpoint_size = ms;
        }
        cfg.label = label;
        cfg.zorder = zorder;

        let ax = self.axes_mut(axes_id)?;
        apply_great_circle(ax, lon0, lat0, lon1, lat1, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let _ = zorder;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = TissotConfig::default();
        if let Some(c) = color {
            cfg.facecolor = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(ec) = edgecolor {
            cfg.edgecolor = Some(parse_color_spec(ec, Some(&cycle))?);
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
        if let Some(n) = n_points {
            cfg.n_points = n;
        }
        let ax = self.axes_mut(axes_id)?;
        apply_tissot(ax, &lons, &lats, radius_km, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = NorthArrowConfig::default();
        if let Some(x) = x_frac {
            cfg.x = x;
        }
        if let Some(y) = y_frac {
            cfg.y = y;
        }
        if let Some(sz) = size_frac {
            cfg.size = sz;
        }
        if let Some(lbl) = label {
            cfg.label = lbl;
        }
        if let Some(c) = color {
            cfg.primary_color = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(ac) = accent_color {
            cfg.secondary_color = Some(parse_color_spec(ac, Some(&cycle))?);
        }
        let ax = self.axes_mut(axes_id)?;
        apply_north_arrow(ax, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))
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
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = GeoScalebarConfig::default();
        if let Some(x) = x_frac {
            cfg.x = x;
        }
        if let Some(y) = y_frac {
            cfg.y = y;
        }
        cfg.length = length;
        if let Some(u) = units {
            cfg.unit =
                ScalebarUnit::from_name(u).map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        if let Some(c) = color {
            cfg.primary_color = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(bg) = bg_color {
            cfg.secondary_color = Some(parse_color_spec(bg, Some(&cycle))?);
        }
        if let Some(s) = segments {
            cfg.segments = s;
        }
        let ax = self.axes_mut(axes_id)?;
        apply_geo_scalebar(ax, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))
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
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("geo_mesh alpha must be finite"));
        }
        let lon_v = extract_1d_f64(lons)?;
        let lat_v = extract_1d_f64(lats)?;
        let val_v = extract_1d_f64(values)?;
        let cmap_str = colormap
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap_str)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        let cfg = plotato_core::GeoMeshConfig {
            colormap: cmap_str,
            vmin,
            vmax,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zorder.unwrap_or(1),
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        plotato_core::apply_geo_mesh(ax, lon_v, lat_v, cell_offsets, val_v, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("geo_trimesh alpha must be finite"));
        }
        let lon_v = extract_1d_f64(lons)?;
        let lat_v = extract_1d_f64(lats)?;
        let tris = extract_mesh_indices(triangles)?;
        let val_v = extract_1d_f64(values)?;
        let cmap_str = colormap
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap_str)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        let cfg = plotato_core::GeoMeshConfig {
            colormap: cmap_str,
            vmin,
            vmax,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zorder.unwrap_or(1),
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        plotato_core::apply_geo_trimesh(ax, &lon_v, &lat_v, &tris, &val_v, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("healpix alpha must be finite"));
        }
        let val_v = extract_1d_f64(values)?;
        let cmap_str = colormap
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap_str)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        let cfg = plotato_core::HealpixConfig {
            order: if nest {
                plotato_core::HealpixOrder::Nested
            } else {
                plotato_core::HealpixOrder::Ring
            },
            colormap: cmap_str,
            vmin,
            vmax,
            rasterize,
            out_rows,
            out_cols,
            boundary_step,
            nodata,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zorder.unwrap_or(1),
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        plotato_core::apply_healpix(ax, &val_v, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
        let new_id = self.next_axes_id();
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());

        let parsed_proj = match inset_projection {
            Some(name) if !name.trim().is_empty() => {
                let clon = 0.5 * (extent[0] + extent[1]);
                let clat = 0.5 * (extent[2] + extent[3]);
                let p = parse_geo_projection_with_extra(
                    name,
                    Some(clon),
                    Some(clat),
                    None,
                    None,
                    GeoProjectionExtra::default(),
                )?;
                Some(p)
            }
            _ => None,
        };
        let ec = match edgecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };
        let fc = match facecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };

        let mut cfg = GeoInsetZoomConfig::new(extent, bounds);
        cfg.inset_projection = parsed_proj;
        cfg.edgecolor = ec;
        cfg.facecolor = fc;
        cfg.fill_alpha = fill_alpha.clamp(0.0, 1.0) as f32;
        cfg.linewidth = linewidth;
        cfg.dashed = dashed;
        cfg.show_connectors = show_connectors;
        cfg.title = title;
        cfg.copy_parent_layers = copy_parent_layers;
        cfg.show_coastlines = show_coastlines;
        cfg.show_borders = show_borders;
        cfg.show_graticules = show_graticules;
        cfg.show_labels = show_labels;

        let ax = self.axes_mut(axes_id)?;
        apply_geo_inset_zoom(ax, new_id, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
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
}
