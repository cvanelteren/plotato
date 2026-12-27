//! 1D, categorical, distribution, errorbar, stem, and pie series builders.

use super::FigureHandle;
use super::helpers::prelude::*;
use super::helpers::*;

#[pymethods]
impl FigureHandle {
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
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle)
            .clone();
        let parse_opt_col = |raw: Option<&str>| -> PyResult<Option<Color>> {
            match raw {
                None => Ok(None),
                Some(s) => {
                    let t = s.trim();
                    if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("transparent") {
                        Ok(Some(Color::TRANSPARENT))
                    } else {
                        Ok(Some(parse_color_spec(t, Some(&cycle))?))
                    }
                }
            }
        };
        let mfc = parse_opt_col(markerfacecolor)?;
        let mec = match parse_opt_col(markeredgecolor)? {
            Some(c) => Some(c),
            None if mfc.is_some() => Some(col),
            None => None,
        };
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
        let parsed_capstyle = capstyle.map(parse_line_cap).transpose()?;
        if let Some(ref pat) = dash_pattern
            && pat.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(PyValueError::new_err(
                "dash_pattern must contain only finite positive values",
            ));
        }
        if let Some(off) = dash_offset
            && !off.is_finite()
        {
            return Err(PyValueError::new_err("dash_offset must be finite"));
        }

        let ax = self.axes_mut(axes_id)?;
        let idx = ax.series.len();
        let z = zorder.unwrap_or(2);
        ax.series.push(SeriesSpec::Line {
            x: xv,
            y: yv,
            label,
            color: col,
            linewidth: lw,
            linestyle: ls,
            dash_pattern,
            dash_offset,
            capstyle: parsed_capstyle,
            marker: mk,
            markersize: ms,
            markerfacecolor: mfc,
            markeredgecolor: mec,
            markeredgewidth,
            alpha,
            step: st,
            zorder: z,
            bounds_override,
            exclude_from_bounds,
        });
        Ok(idx)
    }

    pub fn set_series_step(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        step: Option<&str>,
    ) -> PyResult<()> {
        let st = step
            .map(parse_step_mode)
            .transpose()?
            .unwrap_or(StepMode::None);
        let ax = self.axes_mut(axes_id)?;
        let Some(series) = ax.series.get_mut(series_idx) else {
            return Err(PyValueError::new_err(format!(
                "series index {series_idx} out of range"
            )));
        };
        if let SeriesSpec::Line { step: s, .. } = series {
            *s = st;
        }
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
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Scatter: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        if let Some(slen) = source_len
            && slen < xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "Scatter: source_len ({slen}) < x length ({})",
                xv.len()
            )));
        }
        if let Some(ref idxs) = source_indices {
            if idxs.len() != xv.len() {
                return Err(PyValueError::new_err(format!(
                    "Scatter: source_indices length ({}) != x length ({})",
                    idxs.len(),
                    xv.len()
                )));
            }
            if let Some(slen) = source_len
                && idxs.iter().any(|&i| i >= slen)
            {
                return Err(PyValueError::new_err(format!(
                    "Scatter: source_indices contains index >= source_len ({slen})"
                )));
            }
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
            self.validate_colormap(cm)?;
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
        let z = zorder.unwrap_or(2);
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
            source_len,
            source_indices,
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
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(1);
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
            hatch: ht,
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
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(1);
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
            hatch: ht,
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
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let box_groups = raw_groups
            .into_iter()
            .enumerate()
            .map(|(i, values)| BoxGroupData {
                label: labels.as_ref().and_then(|ls| ls.get(i).cloned().flatten()),
                values,
            })
            .collect();

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(1);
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
            hatch: ht,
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
        let raw_hues = extract_grouped_2d(hue_groups)?;
        if raw_hues.len() != hue_labels.len() {
            return Err(PyValueError::new_err(format!(
                "GroupedViolinPlot: hue_labels length ({}) != hue_groups count ({})",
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

        let parsed_side = match side {
            Some(s) => plotato_core::ViolinSide::from_name(s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => plotato_core::ViolinSide::Both,
        };
        let cfg = GroupedViolinConfig {
            group_width,
            horizontal,
            side: parsed_side,
            split,
            show_box,
            show_median,
            alpha,
            category_centers: centers,
            colors: parsed_colors,
            edgecolor: ec,
            zorder,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_grouped_violin(ax, &cat_refs, &hue_refs, &cfg, &theme);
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
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(1);
        ax.series.push(SeriesSpec::FillBetween {
            x: xv,
            y1: y1v,
            y2: y2v,
            color: col,
            alpha,
            edgecolor: ec,
            edgewidth: ew,
            label,
            hatch: ht,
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
        let xel = xerr_low
            .map(|o| extract_scalar_or_1d_f64(o, xv.len()))
            .transpose()?;
        if let Some(ref xev) = xel
            && xev.len() != xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: xerr_low length ({}) != x length ({})",
                xev.len(),
                xv.len()
            )));
        }
        let yel = yerr_low
            .map(|o| extract_scalar_or_1d_f64(o, yv.len()))
            .transpose()?;
        if let Some(ref yev) = yel
            && yev.len() != yv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: yerr_low length ({}) != y length ({})",
                yev.len(),
                yv.len()
            )));
        }
        if let Some(ew) = elinewidth {
            ensure_non_negative_finite(ew, "elinewidth")?;
        }
        if let Some(ct) = capthick {
            ensure_non_negative_finite(ct, "capthick")?;
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle)
            .clone();
        let parsed_ecolor = ecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::Circle);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(2);
        ax.series.push(SeriesSpec::ErrorBar {
            x: xv,
            y: yv,
            xerr: xe,
            yerr: ye,
            xerr_low: xel,
            yerr_low: yel,
            color: col,
            ecolor: parsed_ecolor,
            linewidth: lw,
            elinewidth,
            capsize,
            capthick,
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
        let zo = zorder.unwrap_or(2);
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
}
