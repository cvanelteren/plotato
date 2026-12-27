//! Export pipelines, live patching, composition, CVD simulation, and in-place mutators.

use super::FigureHandle;
use super::helpers::prelude::*;
use super::helpers::*;
#[cfg(feature = "wgpu")]
use plotato_core::RenderOptions;

pub(crate) fn parse_tiff_compression(
    compression: Option<&str>,
) -> PyResult<plotato_geo::TiffCompression> {
    match compression {
        None => Ok(plotato_geo::TiffCompression::Lzw),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "lzw" => Ok(plotato_geo::TiffCompression::Lzw),
            "deflate" | "zlib" => Ok(plotato_geo::TiffCompression::Deflate),
            "none" | "uncompressed" => Ok(plotato_geo::TiffCompression::None),
            other => Err(PyValueError::new_err(format!(
                "unsupported TIFF compression '{other}'; expected 'lzw', 'deflate', or 'none'"
            ))),
        },
    }
}

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (backend = None))]
    pub fn to_svg_with_backend(&self, py: Python<'_>, backend: Option<&str>) -> PyResult<String> {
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

    #[pyo3(signature = (backend = None, compress = true))]
    pub fn to_pdf_with_backend(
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

    #[pyo3(signature = (dpi = None, backend = None))]
    pub fn to_png_with_backend(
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

    #[pyo3(signature = (dpi = None, fast = None, backend = None))]
    pub fn to_rgba<'py>(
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

    #[pyo3(signature = (dpi = None, compression = None, backend = None, alpha = None))]
    pub fn to_tiff(
        &self,
        py: Python<'_>,
        dpi: Option<f64>,
        compression: Option<&str>,
        backend: Option<&str>,
        alpha: Option<bool>,
    ) -> PyResult<Py<PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let comp = parse_tiff_compression(compression)?;
        let include_alpha =
            alpha.unwrap_or_else(|| self.spec.effective_theme_cow().figure_facecolor.a < 0.999);
        let opts_tiff = plotato_geo::TiffEncodeOptions {
            dpi: eff_dpi,
            compression: comp,
            include_alpha,
        };
        let spec = &self.spec;

        #[cfg(feature = "wgpu")]
        let img = {
            let has_layers = spec
                .axes
                .iter()
                .any(|ax| ax.series.iter().any(|s| matches!(s, SeriesSpec::Layer(_))));
            let (use_cpu, allow_cpu_fallback, render_opts) = match backend {
                None => (has_layers, true, RenderOptions::quality(eff_dpi)),
                Some(b) => match parse_backend_kind(b)? {
                    BackendKind::Cpu => (true, true, RenderOptions::quality(eff_dpi)),
                    BackendKind::Auto => (has_layers, true, RenderOptions::quality(eff_dpi)),
                    BackendKind::WgpuFast => (false, false, RenderOptions::fast(eff_dpi)),
                    BackendKind::WgpuQuality => (false, false, RenderOptions::quality(eff_dpi)),
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "backend '{b}' ({other:?}) does not produce raster TIFF bytes"
                        )));
                    }
                },
            };
            py.detach(|| {
                let img = if use_cpu {
                    plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi)
                        .map_err(|e| e.to_string())?
                } else if allow_cpu_fallback {
                    plotato_render_wgpu::render_rgba_auto_with_options(spec, &render_opts)
                        .map_err(|e| e.to_string())?
                } else {
                    plotato_render_wgpu::render_rgba_with_options(spec, &render_opts)
                        .map_err(|e| e.to_string())?
                };
                plotato_geo::encode_rgba_tiff_bytes(
                    &img.pixels,
                    img.width as usize,
                    img.height as usize,
                    opts_tiff,
                )
            })
            .map_err(PyRuntimeError::new_err)?
        };
        #[cfg(not(feature = "wgpu"))]
        let img = {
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
                            "backend '{b}' ({other:?}) does not produce raster TIFF bytes"
                        )));
                    }
                }
            }
            py.detach(|| {
                let img = plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi)
                    .map_err(|e| e.to_string())?;
                plotato_geo::encode_rgba_tiff_bytes(
                    &img.pixels,
                    img.width as usize,
                    img.height as usize,
                    opts_tiff,
                )
            })
            .map_err(PyRuntimeError::new_err)?
        };
        Ok(PyBytes::new(py, &img).unbind())
    }

    #[pyo3(signature = (include_js = true, facecolor = None, linked_brush = false))]
    pub fn to_embed_html(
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

    /// Apply cheap in-place pre-render fixups directly in Rust memory and report whether
    /// Python's full JSON-based `_sync_spec_for_render` still has work to do.
    pub fn apply_fast_render_sync(&mut self, is_mosaic: bool) -> bool {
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

    /// Return `(nrows, ncols, dpi, [(ax_id, (row, col, rowspan, colspan), is_3d, [(panel_side, panel_ax_id), ...]), ...])`
    /// for zero-JSON Python `Figure` construction after native Rust composition.
    #[allow(clippy::type_complexity)]
    pub fn compose_meta(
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

    /// Compose a recursive Python tree (`FigureHandle`, `None`, or `("h"|"v", children, ratios)`)
    /// directly in Rust without JSON serialization overhead.
    #[staticmethod]
    #[pyo3(signature = (
        tree,
        abc = None,
        abc_loc = None,
        suptitle = None,
        collect_legends = None,
        wspace_pt = None,
        hspace_pt = None,
        size_in = None,
        theme = None,
        align_labels = None,
        align_row_titles = None,
        share_x = None,
        share_y = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compose_tree(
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

    /// Compose a 2D list of rows of optional `FigureHandle`s (supports rectangular and jagged
    /// rows, with `None` as an empty spacer) directly in Rust.
    #[staticmethod]
    #[pyo3(signature = (
        handles_2d,
        width_ratios = None,
        height_ratios = None,
        abc = None,
        abc_loc = None,
        suptitle = None,
        collect_legends = None,
        wspace_pt = None,
        hspace_pt = None,
        size_in = None,
        theme = None,
        align_labels = None,
        align_row_titles = None,
        share_x = None,
        share_y = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compose_grid(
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

    pub fn layout_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| {
            let layout = plotato_layout::solve_layout(spec).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&layout).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (
        journal = None,
        strict = false,
        cvd = true,
        cvd_severity = 1.0,
        min_font_pt = None,
        min_contrast = 3.0,
        min_series_contrast = 1.5,
        min_cvd_delta_e = 12.0,
        journal_spec_json = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn check_json(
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

    #[pyo3(signature = (kind = "deuteranopia", severity = 1.0, dpi = None))]
    pub fn to_cvd_png<'py>(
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

    #[pyo3(signature = (severity = 1.0, dpi = 120.0))]
    pub fn cvd_preview(&self, py: Python<'_>, severity: f64, dpi: f64) -> PyResult<FigureHandle> {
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

    #[allow(clippy::type_complexity)]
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

    pub fn to_svg(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_export_svg::render_svg(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (standalone = true, svg_passthrough = false))]
    pub fn to_typst(
        &self,
        py: Python<'_>,
        standalone: bool,
        svg_passthrough: bool,
    ) -> PyResult<String> {
        let spec = &self.spec;
        let opts = plotato_export_typst::TypstExportOptions {
            standalone,
            svg_passthrough,
        };
        py.detach(|| {
            plotato_export_typst::render_typst_with_options(spec, opts).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (standalone = false))]
    pub fn to_typst_svg_passthrough(&self, py: Python<'_>, standalone: bool) -> PyResult<String> {
        self.to_typst(py, standalone, true)
    }

    #[pyo3(signature = (compress = true))]
    pub fn to_pdf<'py>(&self, py: Python<'py>, compress: bool) -> PyResult<Bound<'py, PyBytes>> {
        let spec = &self.spec;
        let bytes = py
            .detach(|| {
                plotato_export_pdf::render_pdf_with_compression(spec, compress)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (dpi = None))]
    pub fn to_png<'py>(&self, py: Python<'py>, dpi: Option<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        let opts = plotato_core::RenderOptions::quality(eff_dpi);
        let bytes = py
            .detach(|| {
                plotato_render_wgpu::render_png_auto_with_options(spec, &opts)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub fn to_html(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_wasm::render_interactive_html(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    /// Atomically apply an RFC 6902 JSON Patch string in place to this figure's `FigureSpec`.
    pub fn apply_patch(&mut self, patch_json: &str) -> PyResult<()> {
        let patch: serde_json::Value =
            serde_json::from_str(patch_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        // Entries created by `copy` get a fresh id (and no provenance) as soon as that op
        // runs, so later ops in the same patch already treat them as distinct entries.
        let (candidate, _) = plotato_core::json_patch_candidate_with_entry_ids(
            &self.spec,
            &patch,
            self.next_legend_entry_id,
            &self.seen_entry_ids_by_legend,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        candidate
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.check_legend_ids(&candidate)
            .map_err(PyValueError::new_err)?;
        self.spec = candidate;
        self.sync_next_colorbar_id();
        Ok(())
    }

    pub fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| spec.to_json().map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[getter]
    pub fn schema_version(&self) -> u32 {
        self.spec.schema_version
    }

    #[getter]
    pub fn spec_version(&self) -> &str {
        &self.spec.spec_version
    }

    #[staticmethod]
    pub fn from_json(py: Python<'_>, json: &str) -> PyResult<Self> {
        let spec = py
            .detach(|| {
                reject_meta_only_spec(json)?;
                let spec = FigureSpec::from_json(json).map_err(|e| e.to_string())?;
                spec.validate().map_err(|e| e.to_string())?;
                Ok::<FigureSpec, String>(spec)
            })
            .map_err(PyValueError::new_err)?;
        Self::check_legend_id_capacity(&spec, None).map_err(PyValueError::new_err)?;
        Ok(Self::from_spec(spec))
    }

    /// Replace this handle's `FigureSpec` in place from JSON, preserving Python handle
    /// identity across all axes, twins, panels, and insets attached to the figure.
    pub fn restore_from_json(&mut self, py: Python<'_>, json: &str) -> PyResult<()> {
        let spec = py
            .detach(|| {
                reject_meta_only_spec(json)?;
                let spec = FigureSpec::from_json(json).map_err(|e| e.to_string())?;
                spec.validate().map_err(|e| e.to_string())?;
                Ok::<FigureSpec, String>(spec)
            })
            .map_err(PyValueError::new_err)?;
        self.check_legend_ids(&spec)
            .map_err(PyValueError::new_err)?;
        self.spec = spec;
        self.sync_next_colorbar_id();
        Ok(())
    }

    #[pyo3(signature = (title = None))]
    pub fn show(&self, py: Python<'_>, title: Option<&str>) -> PyResult<()> {
        #[cfg(feature = "in-process-window")]
        {
            let spec = self.spec.clone();
            let title_owned = title.map(str::to_owned);
            py.detach(move || plotato_window::show_figure(spec, title_owned.as_deref()))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
        #[cfg(not(feature = "in-process-window"))]
        {
            let _ = (py, title);
            Err(PyRuntimeError::new_err(
                "in-process gpui window is disabled in _plotato (use fig.show() which launches standalone plotato-view, or build with --features in-process-window)",
            ))
        }
    }
}

pub(crate) const SPEC_META_ONLY_MARKER: &str = "__plotato_meta_only__";

pub(crate) fn reject_meta_only_spec(json: &str) -> Result<(), String> {
    if json.contains(SPEC_META_ONLY_MARKER)
        && let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(json)
        && map
            .get(SPEC_META_ONLY_MARKER)
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    {
        return Err(
            "cannot deserialize or restore a stripped spec_meta_json() payload; use to_json() for full figure serialization"
                .to_string(),
        );
    }
    Ok(())
}

fn strip_series_meta(ser: &SeriesSpec) -> SeriesSpec {
    match ser {
        SeriesSpec::Line {
            label,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            zorder,
            bounds_override,
            exclude_from_bounds,
            ..
        } => SeriesSpec::Line {
            x: Vec::new(),
            y: Vec::new(),
            label: label.clone(),
            color: *color,
            linewidth: *linewidth,
            linestyle: *linestyle,
            dash_pattern: dash_pattern.clone(),
            dash_offset: *dash_offset,
            capstyle: *capstyle,
            marker: *marker,
            markersize: *markersize,
            markerfacecolor: *markerfacecolor,
            markeredgecolor: *markeredgecolor,
            markeredgewidth: *markeredgewidth,
            alpha: *alpha,
            step: *step,
            zorder: *zorder,
            bounds_override: *bounds_override,
            exclude_from_bounds: *exclude_from_bounds,
        },
        SeriesSpec::Scatter {
            color,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
            source_len,
            ..
        } => SeriesSpec::Scatter {
            x: Vec::new(),
            y: Vec::new(),
            sizes: Vec::new(),
            color: *color,
            c_values: None,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            marker: *marker,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
            source_len: *source_len,
            source_indices: None,
        },
        SeriesSpec::Bar {
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            label,
            category_labels,
            hatch,
            zorder,
            ..
        } => SeriesSpec::Bar {
            positions: Vec::new(),
            heights: Vec::new(),
            bottoms: None,
            width: *width,
            horizontal: *horizontal,
            color: *color,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            alpha: *alpha,
            label: label.clone(),
            category_labels: category_labels.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::Histogram {
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            label,
            hatch,
            zorder,
            ..
        } => SeriesSpec::Histogram {
            values: Vec::new(),
            bins: *bins,
            range: *range,
            density: *density,
            cumulative: *cumulative,
            horizontal: *horizontal,
            color: *color,
            edgecolor: *edgecolor,
            alpha: *alpha,
            label: label.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::BoxPlot {
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            label,
            hatch,
            zorder,
            ..
        } => SeriesSpec::BoxPlot {
            groups: Vec::new(),
            positions: Vec::new(),
            width: *width,
            horizontal: *horizontal,
            show_fliers: *show_fliers,
            show_means: *show_means,
            color: *color,
            edgecolor: *edgecolor,
            alpha: *alpha,
            label: label.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::ViolinPlot {
            width,
            horizontal,
            side,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::ViolinPlot {
            groups: Vec::new(),
            positions: Vec::new(),
            width: *width,
            horizontal: *horizontal,
            side: *side,
            show_box: *show_box,
            show_median: *show_median,
            color: *color,
            edgecolor: *edgecolor,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::FillBetween {
            color,
            alpha,
            edgecolor,
            edgewidth,
            label,
            hatch,
            zorder,
            ..
        } => SeriesSpec::FillBetween {
            x: Vec::new(),
            y1: Vec::new(),
            y2: Vec::new(),
            color: *color,
            alpha: *alpha,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            label: label.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::ErrorBar {
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
            marker,
            markersize,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::ErrorBar {
            x: Vec::new(),
            y: Vec::new(),
            xerr: None,
            yerr: None,
            xerr_low: None,
            yerr_low: None,
            color: *color,
            ecolor: *ecolor,
            linewidth: *linewidth,
            elinewidth: *elinewidth,
            capsize: *capsize,
            capthick: *capthick,
            marker: *marker,
            markersize: *markersize,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::Image {
            nrows,
            ncols,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::Image {
            data: Vec::new(),
            nrows: *nrows,
            ncols: *ncols,
            extent: *extent,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            origin_lower: *origin_lower,
            interpolation: *interpolation,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::GeoRaster {
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            label,
            zorder,
            source_crs,
            affine,
            ..
        } => SeriesSpec::GeoRaster {
            values: Vec::new(),
            rgba: None,
            nrows: *nrows,
            ncols: *ncols,
            x_bounds: *x_bounds,
            y_bounds: *y_bounds,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            interpolation: *interpolation,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
            source_crs: *source_crs,
            affine: *affine,
        },
        SeriesSpec::QuadMesh {
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            label,
            zorder,
            ..
        } => SeriesSpec::QuadMesh {
            x_edges: Vec::new(),
            y_edges: Vec::new(),
            z: Vec::new(),
            nrows: *nrows,
            ncols: *ncols,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            alpha: *alpha,
            edgecolor: *edgecolor,
            linewidth: *linewidth,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::GeoMesh {
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            label,
            zorder,
            ..
        } => SeriesSpec::GeoMesh {
            lons: Vec::new(),
            lats: Vec::new(),
            cell_offsets: Vec::new(),
            values: Vec::new(),
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            alpha: *alpha,
            edgecolor: *edgecolor,
            linewidth: *linewidth,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::Contour {
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::Contour {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            nrows: *nrows,
            ncols: *ncols,
            levels: levels.clone(),
            filled: *filled,
            extend: *extend,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            linewidth: *linewidth,
            linestyles: linestyles.clone(),
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::Quiver {
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::Quiver {
            x: Vec::new(),
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
            color: *color,
            scale: *scale,
            linewidth: *linewidth,
            head_length: *head_length,
            head_width: *head_width,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::Surface3D {
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            wireframe,
            alpha,
            label,
            ..
        } => SeriesSpec::Surface3D {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            nrows: *nrows,
            ncols: *ncols,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            wireframe: *wireframe,
            alpha: *alpha,
            label: label.clone(),
            vertex_colors: None,
        },
        SeriesSpec::Scatter3D {
            color,
            colormap,
            vmin,
            vmax,
            alpha,
            label,
            ..
        } => SeriesSpec::Scatter3D {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            sizes: Vec::new(),
            color: *color,
            c_values: None,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            alpha: *alpha,
            label: label.clone(),
        },
        SeriesSpec::Line3D {
            color,
            linewidth,
            alpha,
            label,
            ..
        } => SeriesSpec::Line3D {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            color: *color,
            linewidth: *linewidth,
            alpha: *alpha,
            label: label.clone(),
        },
        SeriesSpec::Mesh3D {
            face_color,
            alpha,
            label,
            ..
        } => SeriesSpec::Mesh3D {
            vertices: Vec::new(),
            indices: Vec::new(),
            vertex_colors: None,
            face_color: *face_color,
            alpha: *alpha,
            label: label.clone(),
        },
        SeriesSpec::HexBin {
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::HexBin {
            x: Vec::new(),
            y: Vec::new(),
            gridsize: *gridsize,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            norm: norm.clone(),
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::Stem {
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::Stem {
            x: Vec::new(),
            y: Vec::new(),
            baseline: *baseline,
            line_color: *line_color,
            marker_color: *marker_color,
            linewidth: *linewidth,
            markersize: *markersize,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::Pie {
            labels,
            colors,
            start_angle_deg,
            show_pct,
            alpha,
            zorder,
            ..
        } => SeriesSpec::Pie {
            values: Vec::new(),
            labels: labels.clone(),
            colors: colors.clone(),
            explode: Vec::new(),
            start_angle_deg: *start_angle_deg,
            show_pct: *show_pct,
            alpha: *alpha,
            zorder: *zorder,
        },
        SeriesSpec::StreamPlot {
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            label,
            zorder,
            vmin,
            vmax,
            linewidth_range,
            ..
        } => SeriesSpec::StreamPlot {
            x: Vec::new(),
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
            nrows: *nrows,
            ncols: *ncols,
            density: *density,
            color: *color,
            colormap: colormap.clone(),
            linewidth: *linewidth,
            arrow_size: *arrow_size,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
            vmin: *vmin,
            vmax: *vmax,
            linewidth_range: *linewidth_range,
            linewidth_field: None,
        },
        SeriesSpec::Barbs {
            color,
            length_pt,
            linewidth,
            alpha,
            label,
            zorder,
            increments,
            flip_barb,
            colormap,
            vmin,
            vmax,
            ..
        } => SeriesSpec::Barbs {
            x: Vec::new(),
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
            color: *color,
            length_pt: *length_pt,
            linewidth: *linewidth,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
            increments: *increments,
            flip_barb: flip_barb.clone(),
            c_values: None,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
        },
        SeriesSpec::TriColor {
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::TriColor {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            triangles: None,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::TriContour {
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::TriContour {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            triangles: None,
            levels: levels.clone(),
            filled: *filled,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            linewidth: *linewidth,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::DisplayList {
            label,
            legend_color,
            zorder,
            ..
        } => SeriesSpec::DisplayList {
            display_list: plotato_core::DisplayList::default(),
            label: label.clone(),
            legend_color: *legend_color,
            zorder: *zorder,
        },
        SeriesSpec::Layer(l) => SeriesSpec::Layer(l.clone()),
    }
}

fn strip_axes_meta(ax: &AxesSpec) -> AxesSpec {
    AxesSpec {
        id: ax.id,
        cell: ax.cell,
        projection: ax.projection.clone(),
        config: ax.config.clone(),
        series: ax.series.iter().map(strip_series_meta).collect(),
        annotations: ax.annotations.clone(),
        panels: ax
            .panels
            .iter()
            .map(|p| PanelSpec {
                side: p.side,
                width_pt: p.width_pt,
                pad_pt: p.pad_pt,
                axes: Box::new(strip_axes_meta(&p.axes)),
                share: p.share,
            })
            .collect(),
        twin_x: ax.twin_x.as_deref().map(|t| Box::new(strip_axes_meta(t))),
        twin_y: ax.twin_y.as_deref().map(|t| Box::new(strip_axes_meta(t))),
        extra_twins: ax.extra_twins.iter().map(strip_axes_meta).collect(),
        twin_kind: ax.twin_kind,
        patches: ax.patches.clone(),
        insets: ax
            .insets
            .iter()
            .map(|ins| InsetSpec {
                bounds_frac: ins.bounds_frac,
                bounds_in_figure: ins.bounds_in_figure,
                is_figure_artist_overlay: ins.is_figure_artist_overlay,
                is_positioned_axes: ins.is_positioned_axes,
                indicate_zoom: ins.indicate_zoom,
                indicator_color: ins.indicator_color,
                indicator_linewidth: ins.indicator_linewidth,
                indicator_facecolor: ins.indicator_facecolor,
                indicator_dashed: ins.indicator_dashed,
                axes: Box::new(strip_axes_meta(&ins.axes)),
            })
            .collect(),
        external_image: ax.external_image.clone(),
        share_group_x: ax.share_group_x,
        share_group_y: ax.share_group_y,
    }
}

fn strip_figure_spec_meta(spec: &FigureSpec) -> FigureSpec {
    FigureSpec {
        spec_version: spec.spec_version.clone(),
        schema_version: spec.schema_version,
        theme: spec.theme.clone(),
        size_in: spec.size_in,
        dpi: spec.dpi,
        grid: spec.grid.clone(),
        axes: spec.axes.iter().map(strip_axes_meta).collect(),
        guides: spec.guides.clone(),
        suptitle: spec.suptitle.clone(),
        suptitle_color: spec.suptitle_color,
        suptitle_x: spec.suptitle_x,
        suptitle_y: spec.suptitle_y,
        suptitle_ha: spec.suptitle_ha,
        suptitle_va: spec.suptitle_va,
        abc: spec.abc.clone(),
        annotations: spec.annotations.clone(),
        custom_colormaps: spec.custom_colormaps.clone(),
        theme_override: spec.theme_override.clone(),
        text_mode: spec.text_mode,
        typst_preamble: spec.typst_preamble.clone(),
        interactive: None,
    }
}

fn serialize_spec_meta_json(spec: &FigureSpec) -> Result<String, String> {
    let stripped = strip_figure_spec_meta(spec);
    let raw = serde_json::to_string(&stripped).map_err(|e| e.to_string())?;
    let mut out = String::with_capacity(raw.len() + SPEC_META_ONLY_MARKER.len() + 12);
    if let Some(rest) = raw.strip_prefix('{') {
        out.push_str("{\"");
        out.push_str(SPEC_META_ONLY_MARKER);
        out.push_str("\":true");
        if !rest.starts_with('}') {
            out.push(',');
        }
        out.push_str(rest);
        Ok(out)
    } else {
        Err("serialized FigureSpec did not produce a JSON object".to_string())
    }
}
