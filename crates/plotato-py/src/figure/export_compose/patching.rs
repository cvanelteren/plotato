//! Live data/geometry patching and lightweight metadata queries.

use super::strip_meta::serialize_spec_meta_json;
use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

type NativeBoundsTuple = (Option<(f64, f64)>, Option<(f64, f64)>, bool);

#[pymethods]
impl FigureHandle {
    /// Fast direct in-place mutation of series `x`, `y`, and/or `z` arrays without JSON
    /// serialization round-trips (for 60 FPS interactive slider callbacks).
    #[pyo3(signature = (axes_id, series_idx, x = None, y = None, z = None))]
    pub fn patch_series_data(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        x: Option<&Bound<'_, PyAny>>,
        y: Option<&Bound<'_, PyAny>>,
        z: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let x_vec = match x {
            Some(obj) => {
                let v = extract_1d_f64(obj)?;
                if v.iter().any(|val| !val.is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'x' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        let y_vec = match y {
            Some(obj) => {
                let v = extract_1d_f64(obj)?;
                if v.iter().any(|val| !val.is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'y' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        let z_data = match z {
            Some(obj) => {
                let (flat, shape) = if let Ok((flat, nr, nc)) = extract_2d_f64(obj) {
                    (flat, Some((nr, nc)))
                } else {
                    (extract_1d_f64(obj)?, None)
                };
                if flat.iter().any(|val| !val.is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some((flat, shape))
            }
            None => None,
        };
        let ax = self.axes_mut(axes_id)?;
        let n_series = ax.series.len();
        let ser = ax.series.get_mut(series_idx).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "series_idx {series_idx} out of range for axes {axes_id} (has {n_series} series)"
            ))
        })?;
        match ser {
            SeriesSpec::Line { x: sx, y: sy, .. } | SeriesSpec::Stem { x: sx, y: sy, .. } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for 2D line/stem series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(sy.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched x ({new_x_len}) and y ({new_y_len}) lengths"
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
            }
            SeriesSpec::ErrorBar {
                x: sx,
                y: sy,
                xerr,
                yerr,
                xerr_low,
                yerr_low,
                ..
            } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for errorbar series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(sy.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched errorbar x ({new_x_len}) and y ({new_y_len}) lengths"
                    )));
                }
                for (name, opt_arr) in [
                    ("xerr", xerr.as_ref()),
                    ("yerr", yerr.as_ref()),
                    ("xerr_low", xerr_low.as_ref()),
                    ("yerr_low", yerr_low.as_ref()),
                ] {
                    if let Some(arr) = opt_arr
                        && arr.len() != new_x_len
                    {
                        return Err(PyValueError::new_err(format!(
                            "errorbar {name} length ({}) does not match updated data length ({new_x_len})",
                            arr.len()
                        )));
                    }
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
            }
            SeriesSpec::Scatter {
                x: sx,
                y: sy,
                sizes,
                c_values,
                source_len,
                source_indices,
                ..
            } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for 2D scatter series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(sy.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched scatter x ({new_x_len}) and y ({new_y_len}) lengths"
                    )));
                }
                if sizes.len() > 1 && sizes.len() != new_x_len {
                    return Err(PyValueError::new_err(format!(
                        "scatter sizes length ({}) does not match updated data length ({new_x_len})",
                        sizes.len()
                    )));
                }
                if let Some(cv) = c_values
                    && cv.len() != new_x_len
                {
                    return Err(PyValueError::new_err(format!(
                        "scatter c_values length ({}) does not match updated data length ({new_x_len})",
                        cv.len()
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
                *source_len = None;
                *source_indices = None;
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                category_labels,
                ..
            } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for bar series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(positions.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(heights.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched bar positions ({new_x_len}) and heights ({new_y_len}) lengths"
                    )));
                }
                if let Some(b) = bottoms
                    && b.len() != new_x_len
                {
                    return Err(PyValueError::new_err(format!(
                        "bar bottoms length ({}) does not match updated data length ({new_x_len})",
                        b.len()
                    )));
                }
                if let Some(cl) = category_labels
                    && cl.len() != new_x_len
                {
                    return Err(PyValueError::new_err(format!(
                        "bar category_labels length ({}) does not match updated data length ({new_x_len})",
                        cl.len()
                    )));
                }
                if let Some(nx) = x_vec {
                    *positions = nx;
                }
                if let Some(ny) = y_vec {
                    *heights = ny;
                }
            }
            SeriesSpec::FillBetween { x: sx, y1, y2, .. } => {
                let z_vec = match z_data {
                    Some((v, None)) => Some(v),
                    Some((_, Some(_))) => {
                        return Err(PyValueError::new_err(
                            "patch_series_data: fill_between 'z' (y2) must be 1D",
                        ));
                    }
                    None => None,
                };
                let lx = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let ly1 = y_vec.as_ref().map_or(y1.len(), Vec::len);
                let ly2 = z_vec.as_ref().map_or(y2.len(), Vec::len);
                if lx != ly1 || lx != ly2 {
                    return Err(PyValueError::new_err(format!(
                        "mismatched fill_between lengths: x={lx}, y1={ly1}, y2={ly2}"
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *y1 = ny;
                }
                if let Some(nz) = z_vec {
                    *y2 = nz;
                }
            }
            SeriesSpec::Line3D {
                x: sx,
                y: sy,
                z: sz,
                ..
            } => {
                let z_vec = match z_data {
                    Some((v, None)) => Some(v),
                    Some((_, Some(_))) => {
                        return Err(PyValueError::new_err(
                            "patch_series_data: 3D line 'z' must be 1D",
                        ));
                    }
                    None => None,
                };
                let lx = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let ly = y_vec.as_ref().map_or(sy.len(), Vec::len);
                let lz = z_vec.as_ref().map_or(sz.len(), Vec::len);
                if lx != ly || lx != lz {
                    return Err(PyValueError::new_err(format!(
                        "mismatched 3D lengths: x={lx}, y={ly}, z={lz}"
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
                if let Some(nz) = z_vec {
                    *sz = nz;
                }
            }
            SeriesSpec::Scatter3D {
                x: sx,
                y: sy,
                z: sz,
                sizes,
                c_values,
                ..
            } => {
                let z_vec = match z_data {
                    Some((v, None)) => Some(v),
                    Some((_, Some(_))) => {
                        return Err(PyValueError::new_err(
                            "patch_series_data: 3D scatter 'z' must be 1D",
                        ));
                    }
                    None => None,
                };
                let lx = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let ly = y_vec.as_ref().map_or(sy.len(), Vec::len);
                let lz = z_vec.as_ref().map_or(sz.len(), Vec::len);
                if lx != ly || lx != lz {
                    return Err(PyValueError::new_err(format!(
                        "mismatched 3D lengths: x={lx}, y={ly}, z={lz}"
                    )));
                }
                if sizes.len() > 1 && sizes.len() != lx {
                    return Err(PyValueError::new_err(format!(
                        "scatter3d sizes length ({}) does not match updated data length ({lx})",
                        sizes.len()
                    )));
                }
                if let Some(cv) = c_values
                    && cv.len() != lx
                {
                    return Err(PyValueError::new_err(format!(
                        "scatter3d c_values length ({}) does not match updated data length ({lx})",
                        cv.len()
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
                if let Some(nz) = z_vec {
                    *sz = nz;
                }
            }
            SeriesSpec::Image {
                data, nrows, ncols, ..
            } => {
                if x_vec.is_some() || y_vec.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: Image series only accepts 'z' data",
                    ));
                }
                if let Some((flat, shape)) = z_data {
                    if let Some((nr, nc)) = shape {
                        if nr == 0 || nc == 0 {
                            return Err(PyValueError::new_err("Image z array must be non-empty"));
                        }
                        *nrows = nr;
                        *ncols = nc;
                        *data = flat;
                    } else {
                        if flat.len() != (*nrows) * (*ncols) {
                            return Err(PyValueError::new_err(format!(
                                "Image z length ({}) != nrows*ncols ({}*{})",
                                flat.len(),
                                *nrows,
                                *ncols
                            )));
                        }
                        *data = flat;
                    }
                }
            }
            SeriesSpec::Surface3D {
                x: sx,
                y: sy,
                z: sz,
                nrows,
                ncols,
                ..
            }
            | SeriesSpec::Contour {
                x: sx,
                y: sy,
                z: sz,
                nrows,
                ncols,
                ..
            } => {
                let target_nc = x_vec.as_ref().map_or(*ncols, Vec::len);
                let target_nr = y_vec.as_ref().map_or(*nrows, Vec::len);
                if let Some((flat, shape)) = z_data {
                    if let Some((nr, nc)) = shape
                        && (nr != target_nr || nc != target_nc)
                    {
                        return Err(PyValueError::new_err(format!(
                            "z shape ({nr}, {nc}) does not match expected ({target_nr}, {target_nc})"
                        )));
                    }
                    if flat.len() != target_nr * target_nc {
                        return Err(PyValueError::new_err(format!(
                            "z length ({}) != nrows*ncols ({}*{})",
                            flat.len(),
                            target_nr,
                            target_nc
                        )));
                    }
                    if let Some(nx) = x_vec {
                        *sx = nx;
                    }
                    if let Some(ny) = y_vec {
                        *sy = ny;
                    }
                    *nrows = target_nr;
                    *ncols = target_nc;
                    *sz = flat;
                } else {
                    if target_nr * target_nc != sz.len() {
                        return Err(PyValueError::new_err(format!(
                            "updated grid ({target_nr}*{target_nc}) does not match existing z length ({})",
                            sz.len()
                        )));
                    }
                    if let Some(nx) = x_vec {
                        *sx = nx;
                    }
                    if let Some(ny) = y_vec {
                        *sy = ny;
                    }
                    *nrows = target_nr;
                    *ncols = target_nc;
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "patch_series_data does not support series variant {:?}; use apply_patch instead",
                    std::mem::discriminant(other)
                )));
            }
        }
        Ok(())
    }

    /// Fast direct in-place mutation of `PatchSpec::Polygon` points or `PatchSpec::Arrow`
    /// coordinates without JSON serialization round-trips.
    #[pyo3(signature = (axes_id, patch_idx, points = None, arrow_xy = None, arrow_xytext = None))]
    pub fn patch_patch_geometry(
        &mut self,
        axes_id: usize,
        patch_idx: usize,
        points: Option<&Bound<'_, PyAny>>,
        arrow_xy: Option<(f64, f64)>,
        arrow_xytext: Option<(f64, f64)>,
    ) -> PyResult<()> {
        let parsed_pts = match points {
            Some(obj) => {
                let pts = extract_points_2d(obj)?;
                if pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_patch_geometry: 'points' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some(pts)
            }
            None => None,
        };
        if let Some((ax_x, ax_y)) = arrow_xy
            && (!ax_x.is_finite() || !ax_y.is_finite())
        {
            return Err(PyValueError::new_err(
                "patch_patch_geometry: 'arrow_xy' contains non-finite values",
            ));
        }
        if let Some((tx, ty)) = arrow_xytext
            && (!tx.is_finite() || !ty.is_finite())
        {
            return Err(PyValueError::new_err(
                "patch_patch_geometry: 'arrow_xytext' contains non-finite values",
            ));
        }

        let ax = self.axes_mut(axes_id)?;
        let n_patches = ax.patches.len();
        let patch = ax.patches.get_mut(patch_idx).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "patch_idx {patch_idx} out of range for axes {axes_id} (has {n_patches} patches)"
            ))
        })?;

        match patch {
            PatchSpec::Polygon { points: dst, .. } => {
                if arrow_xy.is_some() || arrow_xytext.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_patch_geometry: 'arrow_xy'/'arrow_xytext' are only valid for Arrow patches",
                    ));
                }
                if let Some(pts) = parsed_pts {
                    *dst = pts;
                }
            }
            PatchSpec::Arrow { x, y, xytext, .. } => {
                if parsed_pts.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_patch_geometry: 'points' is only valid for Polygon patches",
                    ));
                }
                if let Some((nx, ny)) = arrow_xy {
                    *x = nx;
                    *y = ny;
                }
                if let Some((tx, ty)) = arrow_xytext {
                    *xytext = [tx, ty];
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "patch_patch_geometry does not support patch variant {:?}",
                    std::mem::discriminant(other)
                )));
            }
        }
        Ok(())
    }

    /// Read-only metadata-only JSON representation of the figure specification with all
    /// series data arrays stripped empty while preserving exact axes/series ordering, indices,
    /// styling, config, theme, grid, patches, annotations, and guides.
    ///
    /// Tagged with `"__plotato_meta_only__": true`, which `from_json` and `restore_from_json`
    /// reject so stripped payloads can never overwrite live figure data.
    pub fn spec_meta_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| serialize_spec_meta_json(spec))
            .map_err(PyRuntimeError::new_err)
    }

    pub fn axes_projection(&self, axes_id: usize) -> Option<&'static str> {
        let ax = self
            .spec
            .axes
            .iter()
            .find(|a| a.id == axes_id)
            .or_else(|| {
                self.spec
                    .axes
                    .iter()
                    .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            })?;
        Some(match &ax.projection {
            AxesProjection::Cartesian2D => "cartesian2d",
            AxesProjection::ThreeD(_) => "threed",
            AxesProjection::Polar => "polar",
            AxesProjection::Geo { .. } => "geo",
            AxesProjection::Globe3D { .. } => "globe3d",
            AxesProjection::Wcs(_) => "wcs",
            AxesProjection::Taylor { .. } => "taylor",
        })
    }

    /// Fast in-place update of a single annotation's anchor coordinates `(x, y)`.
    pub fn patch_annotation_pos(
        &mut self,
        axes_id: usize,
        ann_idx: usize,
        x: f64,
        y: f64,
    ) -> PyResult<()> {
        if !x.is_finite() || !y.is_finite() {
            return Err(PyValueError::new_err(
                "patch_annotation_pos: x and y must be finite",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        let n_anns = ax.annotations.len();
        let ann = ax.annotations.get_mut(ann_idx).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "ann_idx {ann_idx} out of range for axes {axes_id} (has {n_anns} annotations)"
            ))
        })?;
        ann.x = x;
        ann.y = y;
        Ok(())
    }

    /// Return native finite data bounds `(x_bounds, y_bounds, has_tight_series)` for an axes
    /// using the exact same series/patch accumulator as layout resolution.
    pub fn native_data_bounds(&self, axes_id: usize) -> PyResult<NativeBoundsTuple> {
        let ax = self
            .spec
            .axes
            .iter()
            .find(|a| a.id == axes_id)
            .or_else(|| {
                self.spec
                    .axes
                    .iter()
                    .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            })
            .ok_or_else(|| PyValueError::new_err(format!("Unknown axes id: {axes_id}")))?;
        Ok(plotato_layout::bounds::native_raw_xy_bounds(ax))
    }

    /// Set or clear per-tickline visibility mask (`[side0_tick0, side1_tick0, ...]`) on an axes.
    pub fn set_tickline_visibility(
        &mut self,
        axes_id: usize,
        axis: &str,
        visible: Option<Vec<bool>>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        match axis {
            "x" | "X" => ax.config.xtick_visible = visible,
            "y" | "Y" => ax.config.ytick_visible = visible,
            other => {
                return Err(PyValueError::new_err(format!(
                    "set_tickline_visibility: expected 'x' or 'y', got {other:?}"
                )));
            }
        }
        Ok(())
    }

    /// Set or clear per-tick-label visibility mask (`[tick0, tick1, ...]`) on an axes.
    pub fn set_ticklabel_visibility(
        &mut self,
        axes_id: usize,
        axis: &str,
        visible: Option<Vec<bool>>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        match axis {
            "x" | "X" => ax.config.xtick_label_visible = visible,
            "y" | "Y" => ax.config.ytick_label_visible = visible,
            other => {
                return Err(PyValueError::new_err(format!(
                    "set_ticklabel_visibility: expected 'x' or 'y', got {other:?}"
                )));
            }
        }
        Ok(())
    }

    pub fn axes_has_labeled_mappable_or_panel(&self, axes_ids: Vec<usize>) -> bool {
        for aid in axes_ids {
            if let Some(ax) = self
                .spec
                .axes
                .iter()
                .find_map(|a| Self::axes_ref_recursive(a, aid))
                && Self::has_labeled_mappable_or_panel_recursive(ax, false)
            {
                return true;
            }
        }
        false
    }
}
