//! Chord, parallel coordinates, radar, fixed points, bifurcation, and trajectory methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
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
}
