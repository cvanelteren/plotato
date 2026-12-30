//! Image, quadmesh, contour, quiver, barbs, and tripcolor methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        data,
        extent = None,
        colormap = None,
        vmin = None,
        vmax = None,
        origin_lower = false,
        interpolation = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    pub fn add_image(
        &mut self,
        axes_id: usize,
        data: &Bound<'_, PyAny>,
        extent: Option<[f64; 4]>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        origin_lower: bool,
        interpolation: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let (flat, nrows, ncols) = extract_2d_f64(data)?;
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let interp = interpolation
            .map(parse_interpolation)
            .transpose()?
            .unwrap_or(plotato_core::Interpolation::Nearest);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(0);
        ax.series.push(SeriesSpec::Image {
            data: flat,
            nrows,
            ncols,
            extent,
            colormap: cmap,
            vmin,
            vmax,
            origin_lower,
            interpolation: interp,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x_edges,
        y_edges,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        edgecolor = None,
        linewidth = None
    ))]
    pub fn add_quadmesh(
        &mut self,
        axes_id: usize,
        x_edges: &Bound<'_, PyAny>,
        y_edges: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
    ) -> PyResult<()> {
        let xe_raw = extract_1d_or_2d_flat_f64(x_edges)?;
        let ye_raw = extract_1d_or_2d_flat_f64(y_edges)?;
        let (z_flat, nrows, ncols) = extract_2d_f64(z)?;
        let n_cells = nrows.checked_mul(ncols).ok_or_else(|| {
            PyValueError::new_err(format!("QuadMesh: shape {nrows}x{ncols} overflows"))
        })?;
        let n_corners = (nrows + 1).checked_mul(ncols + 1).ok_or_else(|| {
            PyValueError::new_err(format!(
                "QuadMesh: corner shape ({}+1)x({}+1) overflows",
                nrows, ncols
            ))
        })?;

        let is_1d = xe_raw.len() == ncols + 1 && ye_raw.len() == nrows + 1;
        let is_2d_corners = xe_raw.len() == n_corners && ye_raw.len() == n_corners;
        let is_2d_centers =
            nrows > 0 && ncols > 0 && xe_raw.len() == n_cells && ye_raw.len() == n_cells;

        let is_geo = matches!(
            self.axes_ref(axes_id)?.projection,
            AxesProjection::Geo { .. }
        );

        let (xe, ye) = if is_1d || is_2d_corners {
            (xe_raw, ye_raw)
        } else if is_2d_centers {
            plotato_core::centers_to_corners_2d(&xe_raw, &ye_raw, nrows, ncols, is_geo).ok_or_else(
                || {
                    PyValueError::new_err(
                        "QuadMesh: failed to extrapolate 2D cell centers to corners",
                    )
                },
            )?
        } else {
            return Err(PyValueError::new_err(format!(
                "QuadMesh: expected 1D edges ({}, {}) or 2D corners ({n_corners}, {n_corners}) or 2D centers ({n_cells}, {n_cells}), got {} and {}",
                ncols + 1,
                nrows + 1,
                xe_raw.len(),
                ye_raw.len()
            )));
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        if let Some(lw) = linewidth
            && (!lw.is_finite() || lw < 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "QuadMesh: linewidth must be finite and >= 0, got {lw}"
            )));
        }

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(0);
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: xe,
            y_edges: ye,
            z: z_flat,
            nrows,
            ncols,
            colormap: cmap,
            vmin,
            vmax,
            alpha,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        levels = None,
        filled = false,
        colormap = None,
        vmin = None,
        vmax = None,
        linewidth = 1.0,
        alpha = 1.0,
        label = None,
        zorder = None,
        extend = None,
        linestyles = None
    ))]
    pub fn add_contour(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        levels: Option<&Bound<'_, PyAny>>,
        filled: bool,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        extend: Option<&str>,
        linestyles: Option<Vec<String>>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "Contour: incompatible x ({}), y ({}) for z shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        let levels_vec = match levels {
            None => auto_contour_levels(&zv, 8, vmin, vmax),
            Some(lobj) => {
                if !lobj.is_instance_of::<PyBool>()
                    && let Ok(count) = lobj.extract::<usize>()
                {
                    auto_contour_levels(&zv, count, vmin, vmax)
                } else {
                    extract_1d_f64(lobj)?
                }
            }
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let parsed_extend = extend
            .map(ColorbarExtend::from_name)
            .unwrap_or(ColorbarExtend::Neither);
        let parsed_linestyles = linestyles
            .map(|lss| {
                lss.iter()
                    .map(|s| parse_linestyle(s))
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(if filled { 0 } else { ax.series.len() as i32 });
        ax.series.push(SeriesSpec::Contour {
            x: xv,
            y: yv,
            z: zv,
            nrows,
            ncols,
            levels: levels_vec,
            filled,
            extend: parsed_extend,
            colormap: cmap,
            vmin,
            vmax,
            linewidth,
            linewidths: None,
            linestyles: parsed_linestyles,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    pub fn set_last_contour_linewidths(
        &mut self,
        axes_id: usize,
        linewidths: Vec<f64>,
    ) -> PyResult<()> {
        if linewidths.is_empty() {
            return Err(PyValueError::new_err(
                "Contour: linewidths sequence must not be empty",
            ));
        }
        if linewidths.iter().any(|&w| !w.is_finite() || w <= 0.0) {
            return Err(PyValueError::new_err(
                "Contour: linewidths entries must be finite and positive",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        if let Some(SeriesSpec::Contour {
            linewidths: slot, ..
        }) = ax.series.last_mut()
        {
            *slot = Some(linewidths);
            Ok(())
        } else {
            Err(PyValueError::new_err(
                "Contour: last series on axes is not a Contour",
            ))
        }
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        color = None,
        scale = None,
        linewidth = None,
        head_length = 4.0,
        head_width = 3.0,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    pub fn add_quiver(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        color: Option<&str>,
        scale: Option<f64>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let uv = extract_1d_or_2d_flat_f64(u)?;
        let vv = extract_1d_or_2d_flat_f64(v)?;
        if xv.len() != yv.len() || xv.len() != uv.len() || xv.len() != vv.len() {
            return Err(PyValueError::new_err(format!(
                "Quiver: x ({}), y ({}), u ({}), v ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                uv.len(),
                vv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Quiver {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            color: col,
            scale,
            linewidth: lw,
            head_length,
            head_width,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        color = None,
        length_pt = 14.0,
        linewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        increments = None,
        flip_barb = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None
    ))]
    pub fn add_barbs(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        color: Option<&str>,
        length_pt: f64,
        linewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        increments: Option<(f64, f64, f64)>,
        flip_barb: Option<&Bound<'_, PyAny>>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let uv = extract_1d_or_2d_flat_f64(u)?;
        let vv = extract_1d_or_2d_flat_f64(v)?;
        if xv.len() != yv.len() || xv.len() != uv.len() || xv.len() != vv.len() {
            return Err(PyValueError::new_err(format!(
                "Barbs: x ({}), y ({}), u ({}), v ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                uv.len(),
                vv.len()
            )));
        }
        if !length_pt.is_finite() || length_pt <= 0.0 {
            return Err(PyValueError::new_err(
                "Barbs: length_pt must be positive and finite",
            ));
        }
        let inc = increments.map(|(h, f, fl)| plotato_core::BarbIncrements::new(h, f, fl));
        let flip = match flip_barb {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                if let Ok(b) = obj.extract::<bool>() {
                    Some(plotato_core::BarbFlip::Uniform(b))
                } else {
                    let vals = extract_1d_or_2d_flat_f64(obj)?;
                    if vals.len() != xv.len() {
                        return Err(PyValueError::new_err(format!(
                            "Barbs: flip_barb length ({}) != barb count ({})",
                            vals.len(),
                            xv.len()
                        )));
                    }
                    Some(plotato_core::BarbFlip::PerPoint(
                        vals.into_iter().map(|v| v != 0.0).collect(),
                    ))
                }
            }
        };
        let cv = match c_values {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                let vals = extract_1d_or_2d_flat_f64(obj)?;
                if vals.len() != xv.len() {
                    return Err(PyValueError::new_err(format!(
                        "Barbs: c_values length ({}) != barb count ({})",
                        vals.len(),
                        xv.len()
                    )));
                }
                Some(vals)
            }
        };
        if let Some(ref cm) = colormap {
            self.validate_colormap(cm)?;
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Barbs {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            color: col,
            length_pt,
            linewidth: lw,
            alpha,
            label,
            zorder: zo,
            increments: inc,
            flip_barb: flip,
            c_values: cv,
            colormap,
            vmin,
            vmax,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        triangles = None,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    pub fn add_tripcolor(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        triangles: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "TriColor: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let tris = triangles.map(extract_mesh_indices).transpose()?;
        if let Some(ref tri_vec) = tris {
            let n = xv.len();
            for tri in tri_vec {
                if tri.iter().any(|&idx| idx as usize >= n) {
                    return Err(PyValueError::new_err(format!(
                        "TriColor: triangle index out of bounds for {n} vertices"
                    )));
                }
            }
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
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
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::TriColor {
            x: xv,
            y: yv,
            z: zv,
            triangles: tris,
            colormap: cmap,
            vmin,
            vmax,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }
}
