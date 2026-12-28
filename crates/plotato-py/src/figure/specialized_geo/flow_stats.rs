//! Volcano, forest, Q-Q, and Bland-Altman methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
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
}
