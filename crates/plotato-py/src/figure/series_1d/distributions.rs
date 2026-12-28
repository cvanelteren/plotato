//! Violin, beeswarm, raincloud, ridgeline, and grouped boxplot methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
                label: labels.as_ref().and_then(|ls| ls.get(i).cloned().flatten()),
                values,
            })
            .collect();

        let parsed_side = match side {
            Some(s) => plotato_core::ViolinSide::from_name(s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => plotato_core::ViolinSide::Both,
        };
        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(1);
        ax.series.push(SeriesSpec::ViolinPlot {
            groups: violin_groups,
            positions: pos,
            width,
            horizontal,
            side: parsed_side,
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
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => {
                let v = extract_1d_f64(p)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "Beeswarm: positions length ({}) != groups count ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let owned_labels: Vec<String> = match labels {
            Some(ls) => ls,
            None => vec![String::new(); n],
        };
        let group_refs: Vec<(&str, &[f64])> = raw_groups
            .iter()
            .enumerate()
            .map(|(i, vals)| {
                let lbl = owned_labels.get(i).map(String::as_str).unwrap_or("");
                (lbl, vals.as_slice())
            })
            .collect();

        let cfg = BeeswarmConfig {
            max_width,
            marker_size,
            alpha,
            point_radius,
            horizontal,
            seed,
            positions: pos,
            colors: parsed_colors,
            edgecolor: ec,
            edgewidth,
            ..BeeswarmConfig::default()
        };

        let ax = self.axes_mut(axes_id)?;
        apply_beeswarm_with_theme(ax, &group_refs, &cfg, &theme);
        Ok(())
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
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => {
                let v = extract_1d_f64(p)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "positions length ({}) != number of groups ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        if let Some(ref ls) = labels
            && ls.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "labels length ({}) != number of groups ({n})",
                ls.len()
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
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = match edgecolor {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let owned_labels: Vec<String> = labels.unwrap_or_else(|| vec![String::new(); n]);
        let group_refs: Vec<(&str, &[f64])> = raw_groups
            .iter()
            .enumerate()
            .map(|(i, vals)| {
                let lbl = owned_labels.get(i).map(String::as_str).unwrap_or("");
                (lbl, vals.as_slice())
            })
            .collect();

        let cfg = RaincloudConfig {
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
            positions: pos,
            colors: parsed_colors,
            edgecolor: ec,
            edgewidth,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_raincloud(ax, &group_refs, &cfg, &theme);
        Ok(())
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
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let has_any_finite = raw_groups.iter().any(|g| g.iter().any(|v| v.is_finite()));
        if n == 0 || !has_any_finite {
            return Err(PyValueError::new_err("No valid distributions to plot"));
        }
        if let Some(ref ls) = labels
            && ls.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "Number of labels ({}) must match number of distributions ({n})",
                ls.len()
            )));
        }
        let pos = match positions {
            Some(p) => {
                let v = extract_1d_f64(p)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "Number of positions ({}) must match number of distributions ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        if let Some(bw) = bandwidth
            && (!bw.is_finite() || bw <= 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "bandwidth must be a positive finite number, got {bw}"
            )));
        }
        if !overlap.is_finite() || overlap <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "overlap must be a positive finite number, got {overlap}"
            )));
        }

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let cmap_owned = cmap
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if parsed_colors.is_none()
            && let Some(ref cm_name) = cmap_owned
        {
            let cm = self
                .spec
                .resolve_colormap(cm_name)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let cols = (0..n)
                .map(|i| {
                    let t = if n == 1 {
                        0.5
                    } else {
                        0.08 + 0.84 * (i as f64 / (n - 1) as f64)
                    };
                    cm.sample(t)
                })
                .collect();
            parsed_colors = Some(cols);
        }
        let ec = match edgecolor {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let owned_labels: Vec<String> = labels.unwrap_or_else(|| vec![String::new(); n]);
        let group_refs: Vec<(&str, &[f64])> = raw_groups
            .iter()
            .enumerate()
            .map(|(i, vals)| {
                let lbl = owned_labels.get(i).map(String::as_str).unwrap_or("");
                (lbl, vals.as_slice())
            })
            .collect();

        let cfg = RidgelineConfig {
            overlap,
            bandwidth,
            show_medians,
            colormap: cmap_owned,
            colors: parsed_colors,
            alpha,
            edgecolor: ec,
            linewidth,
            kde_points,
            normalize_each,
            baseline_step,
            positions: pos,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_ridgeline(ax, &group_refs, &cfg, &theme);
        Ok(())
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
        let raw_hues = extract_grouped_2d(hue_groups)?;
        if raw_hues.len() != hue_labels.len() {
            return Err(PyValueError::new_err(format!(
                "GroupedBoxPlot: hue_labels length ({}) != hue_groups count ({})",
                hue_labels.len(),
                raw_hues.len()
            )));
        }
        let centers = match category_centers {
            Some(c) => Some(extract_1d_f64(c)?),
            None => None,
        };
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);

        let cat_refs: Vec<&str> = categories.iter().map(String::as_str).collect();
        let per_hue_slices: Vec<Vec<&[f64]>> = raw_hues
            .iter()
            .map(|cat_list| cat_list.iter().map(Vec::as_slice).collect())
            .collect();
        let hue_refs: Vec<(&str, &[&[f64]])> = hue_labels
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let cfg = GroupedBoxConfig {
            group_width,
            horizontal,
            show_fliers,
            show_means,
            alpha,
            category_centers: centers,
            colors: parsed_colors,
            edgecolor: ec,
            hatch: ht,
            zorder,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_grouped_boxplot(ax, &cat_refs, &hue_refs, &cfg, &theme);
        Ok(())
    }
}
