//! In-place series color and scatter collection mutators.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
    pub fn set_series_color(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> PyResult<bool> {
        if !r.is_finite() || !g.is_finite() || !b.is_finite() || !a.is_finite() {
            return Err(PyValueError::new_err(
                "RGBA color components must be finite",
            ));
        }
        let col = Color::rgba(
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            a.clamp(0.0, 1.0),
        );
        let ax = self.axes_mut(axes_id)?;
        let mut changed = false;
        for s_idx in series_indices {
            if let Some(ser) = ax.series.get_mut(s_idx) {
                match ser {
                    SeriesSpec::Line { color, .. }
                    | SeriesSpec::Scatter { color, .. }
                    | SeriesSpec::Bar { color, .. }
                    | SeriesSpec::Histogram { color, .. }
                    | SeriesSpec::BoxPlot { color, .. }
                    | SeriesSpec::ViolinPlot { color, .. }
                    | SeriesSpec::FillBetween { color, .. }
                    | SeriesSpec::ErrorBar { color, .. }
                    | SeriesSpec::Quiver { color, .. }
                    | SeriesSpec::Scatter3D { color, .. }
                    | SeriesSpec::Line3D { color, .. }
                    | SeriesSpec::Barbs { color, .. } => {
                        *color = col;
                        changed = true;
                    }
                    SeriesSpec::StreamPlot { color, .. } => {
                        *color = Some(col);
                        changed = true;
                    }
                    SeriesSpec::Stem {
                        line_color,
                        marker_color,
                        ..
                    } => {
                        *line_color = col;
                        *marker_color = col;
                        changed = true;
                    }
                    SeriesSpec::Mesh3D { face_color, .. } => {
                        *face_color = col;
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
        Ok(changed)
    }

    pub fn set_scatter_facecolors(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        rgba: Vec<(f32, f32, f32, f32)>,
    ) -> PyResult<Option<(Vec<usize>, Option<Vec<Vec<usize>>>)>> {
        if rgba.is_empty() {
            return Ok(None);
        }
        for &(r, g, b, a) in &rgba {
            if !r.is_finite() || !g.is_finite() || !b.is_finite() || !a.is_finite() {
                return Err(PyValueError::new_err(
                    "RGBA color components must be finite",
                ));
            }
        }
        let quantize = |r: f32, g: f32, b: f32, a: f32| -> (u8, u8, u8, u8) {
            (
                (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                (a.clamp(0.0, 1.0) * 255.0).round() as u8,
            )
        };
        let to_color = |(r, g, b, a): (f32, f32, f32, f32)| -> Color {
            Color::rgba(
                r.clamp(0.0, 1.0),
                g.clamp(0.0, 1.0),
                b.clamp(0.0, 1.0),
                a.clamp(0.0, 1.0),
            )
        };

        let ax = self.axes_mut(axes_id)?;
        let Some(entry) = ax.series.get(series_idx) else {
            return Ok(None);
        };
        if !matches!(entry, SeriesSpec::Scatter { .. }) {
            return Ok(None);
        }

        let first_key = quantize(rgba[0].0, rgba[0].1, rgba[0].2, rgba[0].3);
        let all_same = rgba
            .iter()
            .all(|&(r, g, b, a)| quantize(r, g, b, a) == first_key);
        if rgba.len() == 1 || all_same {
            if let SeriesSpec::Scatter { color, .. } = &mut ax.series[series_idx] {
                *color = to_color(rgba[0]);
            }
            return Ok(Some((vec![series_idx], None)));
        }

        let (
            xs,
            ys,
            sizes,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
        ) = match &ax.series[series_idx] {
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                c_values,
                colormap,
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                label,
                zorder,
                ..
            } => (
                x.clone(),
                y.clone(),
                sizes.clone(),
                c_values.clone(),
                colormap.clone(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                label.clone(),
                *zorder,
            ),
            _ => unreachable!(),
        };

        let n_pts = xs.len();
        if rgba.len() != n_pts || n_pts == 0 {
            return Ok(None);
        }

        type ColorGroup = ((u8, u8, u8, u8), Color, Vec<usize>);
        let mut groups: Vec<ColorGroup> = Vec::new();
        let mut group_pos: HashMap<(u8, u8, u8, u8), usize> = HashMap::new();
        for (i, &tup) in rgba.iter().enumerate() {
            let k = quantize(tup.0, tup.1, tup.2, tup.3);
            if let Some(&pos) = group_pos.get(&k) {
                groups[pos].2.push(i);
            } else {
                let pos = groups.len();
                group_pos.insert(k, pos);
                groups.push((k, to_color(tup), vec![i]));
            }
        }

        let mut new_entries = Vec::with_capacity(groups.len());
        let mut split_masks = Vec::with_capacity(groups.len());
        for (_, col, pt_idxs) in groups {
            let sub_x: Vec<f64> = pt_idxs.iter().map(|&i| xs[i]).collect();
            let sub_y: Vec<f64> = pt_idxs.iter().map(|&i| ys[i]).collect();
            let sub_sizes: Vec<f64> = if sizes.len() == n_pts {
                pt_idxs.iter().map(|&i| sizes[i]).collect()
            } else {
                sizes.clone()
            };
            let sub_c = c_values.as_ref().map(|cv| {
                if cv.len() == n_pts {
                    pt_idxs.iter().map(|&i| cv[i]).collect()
                } else {
                    cv.clone()
                }
            });
            let entry_label = if new_entries.is_empty() {
                label.clone()
            } else {
                None
            };
            new_entries.push(SeriesSpec::Scatter {
                x: sub_x,
                y: sub_y,
                sizes: sub_sizes,
                color: col,
                c_values: sub_c,
                colormap: colormap.clone(),
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                label: entry_label,
                zorder,
                source_len: None,
                source_indices: None,
            });
            split_masks.push(pt_idxs);
        }

        // Replace `series_idx` in place with group 0 and append groups 1.. so sibling
        // artist series indices on this axes never shift.
        let mut iter = new_entries.into_iter();
        let mut new_indices: Vec<usize> = Vec::new();
        if let Some(first) = iter.next() {
            ax.series[series_idx] = first;
            new_indices.push(series_idx);
            for extra in iter {
                new_indices.push(ax.series.len());
                ax.series.push(extra);
            }
        }
        Ok(Some((new_indices, Some(split_masks))))
    }

    #[pyo3(signature = (axes_id, series_indices, sizes, split_masks = None))]
    pub fn set_scatter_sizes(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        sizes: &Bound<'_, PyAny>,
        split_masks: Option<Vec<Vec<usize>>>,
    ) -> PyResult<bool> {
        let sz_vec = if let Ok(scalar) = sizes.extract::<f64>() {
            vec![scalar]
        } else {
            extract_1d_f64(sizes)?
        };
        if sz_vec.is_empty() {
            return Ok(false);
        }
        let ax = self.axes_mut(axes_id)?;
        let mut changed = false;
        for (grp_i, s_idx) in series_indices.into_iter().enumerate() {
            if let Some(SeriesSpec::Scatter {
                x, sizes: sc_sizes, ..
            }) = ax.series.get_mut(s_idx)
            {
                if let Some(ref masks) = split_masks
                    && grp_i < masks.len()
                    && sz_vec.len() > 1
                {
                    let pt_idxs = &masks[grp_i];
                    *sc_sizes = pt_idxs
                        .iter()
                        .map(|&i| sz_vec.get(i).copied().unwrap_or(sz_vec[0]))
                        .collect();
                    changed = true;
                } else if sz_vec.len() == 1 {
                    *sc_sizes = vec![sz_vec[0]];
                    changed = true;
                } else if sz_vec.len() == x.len() {
                    *sc_sizes = sz_vec.clone();
                    changed = true;
                }
            }
        }
        Ok(changed)
    }

    #[pyo3(signature = (axes_id, series_indices, offsets, split_masks = None))]
    pub fn set_scatter_offsets(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        offsets: &Bound<'_, PyAny>,
        split_masks: Option<Vec<Vec<usize>>>,
    ) -> PyResult<bool> {
        let (flat, nrows, ncols) = extract_2d_f64(offsets)?;
        if nrows > 0 && ncols < 2 {
            return Err(PyValueError::new_err(format!(
                "offsets must have at least 2 columns, got {ncols}"
            )));
        }
        let ax = self.axes_mut(axes_id)?;
        // Validate every target series and index before mutating any series so failures are atomic.
        if let Some(ref masks) = split_masks {
            if masks.len() != series_indices.len() {
                return Err(PyValueError::new_err(format!(
                    "split_masks length ({}) does not match series_indices length ({})",
                    masks.len(),
                    series_indices.len()
                )));
            }
            for (grp_i, &s_idx) in series_indices.iter().enumerate() {
                if let Some(SeriesSpec::Scatter { .. }) = ax.series.get(s_idx) {
                    for &pt_idx in &masks[grp_i] {
                        if pt_idx >= nrows {
                            return Err(PyValueError::new_err(format!(
                                "offsets length ({nrows}) is too small for row index {pt_idx}"
                            )));
                        }
                    }
                }
            }
        } else {
            for &s_idx in &series_indices {
                if let Some(SeriesSpec::Scatter { x, .. }) = ax.series.get(s_idx)
                    && nrows != x.len()
                {
                    return Err(PyValueError::new_err(format!(
                        "offsets length ({nrows}) does not match scatter size ({})",
                        x.len()
                    )));
                }
            }
        }
        let mut changed = false;
        for (grp_i, s_idx) in series_indices.into_iter().enumerate() {
            if let Some(SeriesSpec::Scatter { x, y, .. }) = ax.series.get_mut(s_idx) {
                if let Some(ref masks) = split_masks {
                    let pt_idxs = &masks[grp_i];
                    let mut nx = Vec::with_capacity(pt_idxs.len());
                    let mut ny = Vec::with_capacity(pt_idxs.len());
                    for &i in pt_idxs {
                        nx.push(flat[i * ncols]);
                        ny.push(flat[i * ncols + 1]);
                    }
                    *x = nx;
                    *y = ny;
                    changed = true;
                } else {
                    let mut nx = Vec::with_capacity(nrows);
                    let mut ny = Vec::with_capacity(nrows);
                    for i in 0..nrows {
                        nx.push(flat[i * ncols]);
                        ny.push(flat[i * ncols + 1]);
                    }
                    *x = nx;
                    *y = ny;
                    changed = true;
                }
            }
        }
        Ok(changed)
    }

    pub fn axes_1d_series_colors_labels(
        &self,
        axes_id: usize,
    ) -> PyResult<Vec<(String, Option<String>)>> {
        let ax = self.axes_ref(axes_id)?;
        let mut out = Vec::new();
        for ser in &ax.series {
            let (color, label) = match ser {
                SeriesSpec::Line { color, label, .. }
                | SeriesSpec::Scatter { color, label, .. }
                | SeriesSpec::Bar { color, label, .. }
                | SeriesSpec::FillBetween { color, label, .. }
                | SeriesSpec::Histogram { color, label, .. }
                | SeriesSpec::ErrorBar { color, label, .. } => (*color, label.as_deref()),
                SeriesSpec::Stem {
                    line_color, label, ..
                } => (*line_color, label.as_deref()),
                _ => continue,
            };
            let clean_label = label
                .filter(|s| !s.is_empty() && !s.starts_with('_'))
                .map(str::to_string);
            out.push((color.to_hex(), clean_label));
        }
        Ok(out)
    }
}
