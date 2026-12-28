//! Line, scatter, bar, histogram, and boxplot `FigureHandle` methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

struct LineAddArgs<'a> {
    label: Option<String>,
    color: Option<&'a str>,
    linewidth: Option<f64>,
    linestyle: Option<&'a str>,
    marker: Option<&'a str>,
    markersize: Option<f64>,
    markerfacecolor: Option<&'a str>,
    markeredgecolor: Option<&'a str>,
    markeredgewidth: Option<f64>,
    alpha: f32,
    step: Option<&'a str>,
    zorder: Option<i32>,
    dash_pattern: Option<Vec<f64>>,
    dash_offset: Option<f64>,
    capstyle: Option<&'a str>,
    bounds_override: Option<([f64; 2], [f64; 2])>,
    exclude_from_bounds: bool,
    split_nonfinite: bool,
}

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
        self.add_line_impl(
            axes_id,
            xv,
            yv,
            LineAddArgs {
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
                split_nonfinite: false,
            },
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
        capstyle = None
    ))]
    pub fn add_line_split(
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
    ) -> PyResult<usize> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        self.add_line_impl(
            axes_id,
            xv,
            yv,
            LineAddArgs {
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
                bounds_override: None,
                exclude_from_bounds: false,
                split_nonfinite: true,
            },
        )
    }
}

impl FigureHandle {
    fn add_line_impl(
        &mut self,
        axes_id: usize,
        xv: Vec<f64>,
        yv: Vec<f64>,
        args: LineAddArgs<'_>,
    ) -> PyResult<usize> {
        let LineAddArgs {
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
            split_nonfinite,
        } = args;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Line: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let (mfc, mec) = if markerfacecolor.is_some() || markeredgecolor.is_some() {
            let cycle = self
                .axes_ref(axes_id)?
                .config
                .cycle
                .as_ref()
                .unwrap_or(&self.spec.theme.cycle);
            let parse_opt_col = |raw: Option<&str>| -> PyResult<Option<Color>> {
                match raw {
                    None => Ok(None),
                    Some(s) => {
                        let t = s.trim();
                        if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("transparent") {
                            Ok(Some(Color::TRANSPARENT))
                        } else {
                            Ok(Some(parse_color_spec(t, Some(cycle))?))
                        }
                    }
                }
            };
            let parsed_mfc = parse_opt_col(markerfacecolor)?;
            let parsed_mec = match parse_opt_col(markeredgecolor)? {
                Some(c) => Some(c),
                None if parsed_mfc.is_some() => Some(col),
                None => None,
            };
            (parsed_mfc, parsed_mec)
        } else {
            (None, None)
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
        if split_nonfinite
            && !xv.is_empty()
            && (!xv.iter().all(|v| v.is_finite()) || !yv.iter().all(|v| v.is_finite()))
        {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut run_start: Option<usize> = None;
            for (i, (&a, &b)) in xv.iter().zip(yv.iter()).enumerate() {
                if a.is_finite() && b.is_finite() {
                    if run_start.is_none() {
                        run_start = Some(i);
                    }
                } else if let Some(s) = run_start.take() {
                    runs.push((s, i));
                }
            }
            if let Some(s) = run_start {
                runs.push((s, xv.len()));
            }
            if runs.is_empty() {
                ax.series.push(SeriesSpec::Line {
                    x: Vec::new(),
                    y: Vec::new(),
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
                return Ok(idx);
            }
            let mut first_label = label;
            for (s, e) in runs {
                ax.series.push(SeriesSpec::Line {
                    x: xv[s..e].to_vec(),
                    y: yv[s..e].to_vec(),
                    label: first_label.take(),
                    color: col,
                    linewidth: lw,
                    linestyle: ls,
                    dash_pattern: dash_pattern.clone(),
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
            }
            return Ok(idx);
        }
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
}

#[pymethods]
impl FigureHandle {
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
}
