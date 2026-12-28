//! Grouped violin, fill-between, errorbar, stem, and pie methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
        zorder: Option<f64>,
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

        let z = match zorder {
            Some(v) => {
                if !v.is_finite() {
                    return Err(PyValueError::new_err("FillBetween: zorder must be finite"));
                }
                v.round() as i32
            }
            None => 1,
        };
        let ax = self.axes_mut(axes_id)?;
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
