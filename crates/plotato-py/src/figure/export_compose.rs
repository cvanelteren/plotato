//! Export pipelines, live patching, composition, CVD simulation, and in-place mutators.

use super::FigureHandle;
use super::helpers::prelude::*;
use super::helpers::*;
#[cfg(feature = "wgpu")]
use plotato_core::RenderOptions;

impl FigureHandle {
    pub(super) fn impl_to_svg_with_backend(
        &self,
        py: Python<'_>,
        backend: Option<&str>,
    ) -> PyResult<String> {
        let use_typst = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Typst),
            None => false,
        };
        let spec = &self.spec;
        py.detach(|| {
            if use_typst {
                plotato_export_typst::compile_typst_svg(spec).map_err(|e| e.to_string())
            } else {
                plotato_export_svg::render_svg(spec).map_err(|e| e.to_string())
            }
        })
        .map_err(PyRuntimeError::new_err)
    }

    pub(super) fn impl_to_pdf_with_backend(
        &self,
        py: Python<'_>,
        backend: Option<&str>,
        compress: bool,
    ) -> PyResult<Py<PyBytes>> {
        let use_typst = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Typst),
            None => false,
        };
        let spec = &self.spec;
        let bytes = py
            .detach(|| {
                if use_typst {
                    plotato_export_typst::compile_typst_pdf(spec).map_err(|e| e.to_string())
                } else {
                    plotato_export_pdf::render_pdf_with_compression(spec, compress)
                        .map_err(|e| e.to_string())
                }
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    pub(super) fn impl_to_png_with_backend(
        &self,
        py: Python<'_>,
        dpi: Option<f64>,
        backend: Option<&str>,
    ) -> PyResult<Py<PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        #[cfg(feature = "wgpu")]
        let (opts, allow_cpu_fallback) = match backend {
            None => (RenderOptions::quality(eff_dpi), true),
            Some(b) => match parse_backend_kind(b)? {
                BackendKind::Typst => {
                    let bytes = py
                        .detach(|| {
                            plotato_export_typst::compile_typst_png(spec, eff_dpi)
                                .map_err(|e| e.to_string())
                        })
                        .map_err(PyRuntimeError::new_err)?;
                    return Ok(PyBytes::new(py, &bytes).unbind());
                }
                BackendKind::Cpu => {
                    let bytes = py
                        .detach(|| {
                            plotato_render_wgpu::render_png_cpu(spec, eff_dpi)
                                .map_err(|e| e.to_string())
                        })
                        .map_err(PyRuntimeError::new_err)?;
                    return Ok(PyBytes::new(py, &bytes).unbind());
                }
                BackendKind::WgpuFast => (RenderOptions::fast(eff_dpi), false),
                BackendKind::WgpuQuality => (RenderOptions::quality(eff_dpi), false),
                BackendKind::Auto => (RenderOptions::quality(eff_dpi), true),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "backend '{b}' ({other:?}) does not produce raster PNG bytes"
                    )));
                }
            },
        };
        #[cfg(feature = "wgpu")]
        let bytes = py
            .detach(|| {
                if allow_cpu_fallback {
                    plotato_render_wgpu::render_png_auto_with_options(spec, &opts)
                        .map_err(|e| e.to_string())
                } else {
                    plotato_render_wgpu::render_png_with_options(spec, &opts)
                        .map_err(|e| e.to_string())
                }
            })
            .map_err(PyRuntimeError::new_err)?;
        #[cfg(not(feature = "wgpu"))]
        let bytes = match backend {
            None => py
                .detach(|| {
                    plotato_render_wgpu::render_png_cpu(spec, eff_dpi).map_err(|e| e.to_string())
                })
                .map_err(PyRuntimeError::new_err)?,
            Some(b) => match parse_backend_kind(b)? {
                BackendKind::Typst => py
                    .detach(|| {
                        plotato_export_typst::compile_typst_png(spec, eff_dpi)
                            .map_err(|e| e.to_string())
                    })
                    .map_err(PyRuntimeError::new_err)?,
                BackendKind::Cpu | BackendKind::Auto => py
                    .detach(|| {
                        plotato_render_wgpu::render_png_cpu(spec, eff_dpi)
                            .map_err(|e| e.to_string())
                    })
                    .map_err(PyRuntimeError::new_err)?,
                BackendKind::WgpuFast | BackendKind::WgpuQuality => {
                    return Err(PyRuntimeError::new_err(format!(
                        "backend '{b}' requires the `wgpu` feature; rebuild with `wgpu` enabled or use backend='cpu'"
                    )));
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "backend '{b}' ({other:?}) does not produce raster PNG bytes"
                    )));
                }
            },
        };
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    pub(super) fn impl_to_rgba<'py>(
        &self,
        py: Python<'py>,
        dpi: Option<f64>,
        fast: Option<bool>,
        backend: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        #[cfg(feature = "wgpu")]
        let img = {
            let (use_cpu, allow_cpu_fallback) = match backend {
                None => (false, true),
                Some(b) => match parse_backend_kind(b)? {
                    BackendKind::Cpu => (true, true),
                    BackendKind::Auto => (false, true),
                    BackendKind::WgpuFast | BackendKind::WgpuQuality => (false, false),
                    _ => (false, true),
                },
            };
            if use_cpu {
                py.detach(|| {
                    plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi).map_err(|e| e.to_string())
                })
                .map_err(PyRuntimeError::new_err)?
            } else {
                let opts = if fast.unwrap_or(true) {
                    RenderOptions::fast(eff_dpi)
                } else {
                    RenderOptions::quality(eff_dpi)
                };
                py.detach(|| {
                    if allow_cpu_fallback {
                        plotato_render_wgpu::render_rgba_auto_with_options(spec, &opts)
                            .map_err(|e| e.to_string())
                    } else {
                        plotato_render_wgpu::render_rgba_with_options(spec, &opts)
                            .map_err(|e| e.to_string())
                    }
                })
                .map_err(PyRuntimeError::new_err)?
            }
        };
        #[cfg(not(feature = "wgpu"))]
        let img = {
            let _ = fast;
            if let Some(b) = backend {
                match parse_backend_kind(b)? {
                    BackendKind::Cpu | BackendKind::Auto => {}
                    BackendKind::WgpuFast | BackendKind::WgpuQuality => {
                        return Err(PyRuntimeError::new_err(format!(
                            "backend '{b}' requires the `wgpu` feature; rebuild with `wgpu` enabled or use backend='cpu'"
                        )));
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "backend '{b}' ({other:?}) does not produce raster RGBA pixels"
                        )));
                    }
                }
            }
            py.detach(|| {
                plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi).map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?
        };
        let arr1 = PyArray1::from_vec(py, img.pixels);
        arr1.reshape([img.height as usize, img.width as usize, 4])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub(super) fn impl_to_embed_html(
        &self,
        py: Python<'_>,
        include_js: bool,
        facecolor: Option<&str>,
        linked_brush: bool,
    ) -> PyResult<String> {
        let parsed_fc = match facecolor {
            Some(s) => {
                let low = s.trim().to_ascii_lowercase();
                if low == "none" || low == "transparent" {
                    Some(Color::TRANSPARENT)
                } else {
                    Some(parse_color_spec(s, Some(&self.spec.theme.cycle))?)
                }
            }
            None => None,
        };
        let opts = plotato_wasm::EmbedHtmlOptions {
            include_js,
            facecolor: parsed_fc,
            linked_brush,
            ..plotato_wasm::EmbedHtmlOptions::default()
        };
        let spec = &self.spec;
        py.detach(|| {
            plotato_wasm::render_embed_html_with_options(spec, &opts).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    pub(super) fn impl_patch_series_data(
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

    pub(super) fn impl_axes_projection(&self, axes_id: usize) -> Option<&'static str> {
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

    pub(super) fn impl_axes_has_labeled_mappable_or_panel(&self, axes_ids: Vec<usize>) -> bool {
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

    pub(super) fn impl_apply_fast_render_sync(&mut self, is_mosaic: bool) -> bool {
        let n_axes = self.spec.axes.len();
        if n_axes == 0 {
            return false;
        }

        let sx_lvl = self
            .spec
            .grid
            .share_x_level
            .unwrap_or(match self.spec.grid.share_x {
                ShareMode::None => 0,
                _ => 3,
            });
        let sy_lvl = self
            .spec
            .grid
            .share_y_level
            .unwrap_or(match self.spec.grid.share_y {
                ShareMode::None => 0,
                _ => 3,
            });

        let mut needs_json = false;
        let mut all_x_top = n_axes > 1 && sx_lvl >= 3;
        let mut all_y_right = n_axes > 1 && sy_lvl >= 3;

        if n_axes > 1 && is_mosaic && self.spec.abc.as_ref().is_some_and(|a| !a.style.is_empty()) {
            needs_json = true;
        }

        for (idx, ax) in self.spec.axes.iter_mut().enumerate() {
            if !ax.panels.is_empty() || !ax.insets.is_empty() {
                needs_json = true;
            }
            if let AxesProjection::Geo {
                projection,
                show_coastlines,
                land_color,
                lonlim,
                latlim,
                ..
            } = &mut ax.projection
            {
                if *show_coastlines && land_color.is_none() {
                    *land_color = Some(Color::rgba(0.0, 0.0, 0.0, 0.0));
                }
                let is_rectilinear = matches!(
                    projection,
                    GeoProjection::PlateCarree | GeoProjection::Mercator
                );
                if is_rectilinear
                    && ((lonlim.is_some() && latlim.is_some() && self.spec.size_in.is_none())
                        || (n_axes > 1 && (sx_lvl >= 3 || sy_lvl >= 3)))
                {
                    needs_json = true;
                }
            }
            if n_axes > 1 {
                if idx > 0 && self.spec.abc.is_none() && ax.config.abc_override.is_some() {
                    needs_json = true;
                }
                if ax.config.x_tick_loc != Some(Side::Top) {
                    all_x_top = false;
                }
                if ax.config.y_tick_loc != Some(Side::Right) {
                    all_y_right = false;
                }
                if sx_lvl >= 1
                    && ax
                        .config
                        .xlabel
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                {
                    needs_json = true;
                }
                if sy_lvl >= 1
                    && ax
                        .config
                        .ylabel
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                {
                    needs_json = true;
                }
            }
        }

        needs_json || all_x_top || all_y_right
    }

    pub(super) fn impl_compose_meta(
        &self,
    ) -> (
        usize,
        usize,
        f64,
        Vec<(
            usize,
            (usize, usize, usize, usize),
            bool,
            Vec<(String, usize)>,
        )>,
    ) {
        let axes_meta = self
            .spec
            .axes
            .iter()
            .map(|ax| {
                let is_3d = matches!(
                    ax.projection,
                    AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }
                );
                let panels: Vec<(String, usize)> = ax
                    .panels
                    .iter()
                    .map(|p| {
                        let side_str = match p.side {
                            Side::Left => "left",
                            Side::Right => "right",
                            Side::Top => "top",
                            Side::Bottom => "bottom",
                        };
                        (side_str.to_string(), p.axes.id)
                    })
                    .collect();
                (
                    ax.id,
                    (ax.cell.row, ax.cell.col, ax.cell.rowspan, ax.cell.colspan),
                    is_3d,
                    panels,
                )
            })
            .collect();
        (
            self.spec.grid.nrows,
            self.spec.grid.ncols,
            self.spec.dpi,
            axes_meta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn impl_compose_tree(
        tree: &Bound<'_, PyAny>,
        abc: Option<String>,
        abc_loc: Option<String>,
        suptitle: Option<String>,
        collect_legends: Option<String>,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        size_in: Option<(f64, f64)>,
        theme: Option<String>,
        align_labels: Option<bool>,
        align_row_titles: Option<bool>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let root = extract_compose_node(tree)?;
        let opts = build_compose_options(
            abc,
            abc_loc,
            suptitle,
            collect_legends,
            wspace_pt,
            hspace_pt,
            size_in,
            theme,
            align_labels,
            align_row_titles,
            share_x,
            share_y,
        )?;
        let spec =
            core_compose_specs(&root, &opts).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self::from_spec(spec))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn impl_compose_grid(
        handles_2d: Vec<Vec<Option<PyRef<'_, FigureHandle>>>>,
        width_ratios: Option<Vec<f64>>,
        height_ratios: Option<Vec<f64>>,
        abc: Option<String>,
        abc_loc: Option<String>,
        suptitle: Option<String>,
        collect_legends: Option<String>,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        size_in: Option<(f64, f64)>,
        theme: Option<String>,
        align_labels: Option<bool>,
        align_row_titles: Option<bool>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let rows: Vec<Vec<Option<&FigureSpec>>> = handles_2d
            .iter()
            .map(|r| {
                r.iter()
                    .map(|opt| opt.as_deref().map(|h| &h.spec))
                    .collect()
            })
            .collect();
        let opts = build_compose_options(
            abc,
            abc_loc,
            suptitle,
            collect_legends,
            wspace_pt,
            hspace_pt,
            size_in,
            theme,
            align_labels,
            align_row_titles,
            share_x,
            share_y,
        )?;
        let spec = core_compose_grid(
            &rows,
            width_ratios.as_deref(),
            height_ratios.as_deref(),
            &opts,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self::from_spec(spec))
    }

    pub(super) fn impl_layout_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| {
            let layout = plotato_layout::solve_layout(spec).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&layout).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn impl_check_json(
        &self,
        py: Python<'_>,
        journal: Option<String>,
        strict: bool,
        cvd: bool,
        cvd_severity: f64,
        min_font_pt: Option<f64>,
        min_contrast: f64,
        min_series_contrast: f64,
        min_cvd_delta_e: f64,
        journal_spec_json: Option<String>,
    ) -> PyResult<String> {
        let journal_spec = match journal_spec_json {
            Some(raw) => {
                let parsed: plotato_layout::JournalQaSpec = serde_json::from_str(&raw)
                    .map_err(|e| PyValueError::new_err(format!("invalid journal_spec: {e}")))?;
                Some(parsed)
            }
            None => None,
        };
        let opts = plotato_layout::CheckOptions {
            journal,
            journal_spec,
            strict,
            cvd,
            cvd_severity,
            min_font_pt,
            min_contrast,
            min_series_contrast,
            min_cvd_delta_e,
        };
        let spec = &self.spec;
        let res = py.detach(|| plotato_layout::check_figure_with(spec, &opts));
        match res {
            Ok(report) => {
                serde_json::to_string(&report).map_err(|e| PyRuntimeError::new_err(e.to_string()))
            }
            Err(plotato_layout::LintError::UnknownJournal(msg))
            | Err(plotato_layout::LintError::InvalidOption(msg)) => Err(PyValueError::new_err(msg)),
            Err(plotato_layout::LintError::Layout(e)) => {
                Err(PyRuntimeError::new_err(e.to_string()))
            }
        }
    }

    pub(super) fn impl_to_cvd_png<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        severity: f64,
        dpi: Option<f64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let cvd = kind
            .parse::<plotato_style::CvdType>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(PyValueError::new_err(format!(
                "severity must be finite and in [0.0, 1.0], got {severity}"
            )));
        }
        let eff_dpi = match dpi {
            Some(d) => {
                if !d.is_finite() || d <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "dpi must be finite and > 0.0, got {d}"
                    )));
                }
                d
            }
            None => self.spec.dpi,
        };
        let spec = &self.spec;
        let bytes = py
            .detach(|| -> Result<Vec<u8>, String> {
                let mut img = plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi)
                    .map_err(|e| e.to_string())?;
                plotato_style::simulate_cvd_rgba_buffer(&mut img.pixels, cvd, severity);
                plotato_render_wgpu::encode_png(&img).map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub(super) fn impl_cvd_preview(
        &self,
        py: Python<'_>,
        severity: f64,
        dpi: f64,
    ) -> PyResult<FigureHandle> {
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(PyValueError::new_err(format!(
                "severity must be finite and in [0.0, 1.0], got {severity}"
            )));
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "dpi must be finite and > 0.0, got {dpi}"
            )));
        }
        let spec = &self.spec;
        let preview_spec = py
            .detach(|| -> Result<FigureSpec, String> {
                let base_img =
                    plotato_render_wgpu::render_rgba_cpu(spec, dpi).map_err(|e| e.to_string())?;
                let w = base_img.width as usize;
                let h = base_img.height as usize;
                if w == 0 || h == 0 {
                    return Err("rendered figure has zero dimensions".to_string());
                }

                let mut preview = FigureSpec::subplots(2, 2);
                preview.dpi = dpi;
                preview.grid.share_x = ShareMode::None;
                preview.grid.share_y = ShareMode::None;
                preview.grid.span_x = false;
                preview.grid.span_y = false;
                let aspect = (w as f64 / h as f64).clamp(0.25, 4.0);
                preview.grid.ref_aspect = aspect;
                let panel_w_in = (w as f64 / dpi).clamp(2.4, 5.5);
                preview.grid.ref_width_in = panel_w_in;
                preview.suptitle = Some(if (severity - 1.0).abs() < 1e-6 {
                    "Color Vision Deficiency (CVD) Preview".to_string()
                } else {
                    format!("Color Vision Deficiency (CVD) Preview (severity={severity:.2})")
                });

                let panels: [(&str, Option<plotato_style::CvdType>); 4] = [
                    ("Normal Vision", None),
                    ("Protanopia", Some(plotato_style::CvdType::Protanopia)),
                    ("Deuteranopia", Some(plotato_style::CvdType::Deuteranopia)),
                    ("Tritanopia", Some(plotato_style::CvdType::Tritanopia)),
                ];

                for (idx, (title, cvd_opt)) in panels.into_iter().enumerate() {
                    let mut pixels = base_img.pixels.clone();
                    if let Some(cvd) = cvd_opt {
                        plotato_style::simulate_cvd_rgba_buffer(&mut pixels, cvd, severity);
                    }
                    let ax = &mut preview.axes[idx];
                    ax.config.title = Some(title.to_string());
                    ax.config.spines = Some(plotato_style::SpineVisibility {
                        left: false,
                        right: false,
                        top: false,
                        bottom: false,
                    });
                    ax.config.xtick_loc = Some(TickLoc::Neither);
                    ax.config.ytick_loc = Some(TickLoc::Neither);
                    ax.config.xtick_label_loc = Some(TickLoc::Neither);
                    ax.config.ytick_label_loc = Some(TickLoc::Neither);
                    ax.config.grid_x = Some(false);
                    ax.config.grid_y = Some(false);
                    ax.config.margin_x = Some(0.0);
                    ax.config.margin_y = Some(0.0);
                    ax.config.aspect = Some(1.0);
                    ax.series.push(SeriesSpec::GeoRaster {
                        values: Vec::new(),
                        rgba: Some(pixels),
                        nrows: h,
                        ncols: w,
                        x_bounds: (0.0, w as f64),
                        y_bounds: (0.0, h as f64),
                        colormap: "Viridis".to_string(),
                        vmin: None,
                        vmax: None,
                        interpolation: plotato_core::Interpolation::Bilinear,
                        alpha: 1.0,
                        label: None,
                        zorder: 0,
                        source_crs: None,
                        affine: None,
                    });
                }
                Ok(preview)
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(FigureHandle::from_spec(preview_spec))
    }

    pub(super) fn impl_set_series_color(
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

    pub(super) fn impl_set_scatter_facecolors(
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

        let mut groups: Vec<((u8, u8, u8, u8), Color, Vec<usize>)> = Vec::new();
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

    pub(super) fn impl_set_scatter_sizes(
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

    pub(super) fn impl_set_scatter_offsets(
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
        let mut changed = false;
        for (grp_i, s_idx) in series_indices.into_iter().enumerate() {
            if let Some(SeriesSpec::Scatter { x, y, .. }) = ax.series.get_mut(s_idx) {
                if let Some(ref masks) = split_masks
                    && grp_i < masks.len()
                {
                    let pt_idxs = &masks[grp_i];
                    let mut nx = Vec::with_capacity(pt_idxs.len());
                    let mut ny = Vec::with_capacity(pt_idxs.len());
                    for &i in pt_idxs {
                        if i < nrows {
                            nx.push(flat[i * ncols]);
                            ny.push(flat[i * ncols + 1]);
                        }
                    }
                    *x = nx;
                    *y = ny;
                    changed = true;
                } else if nrows == x.len() {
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

    pub(super) fn impl_axes_1d_series_colors_labels(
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
