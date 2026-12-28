//! Export formats (SVG, PDF, PNG, RGBA, TIFF, Typst, HTML, JSON) and viewer launch.

use super::strip_meta::reject_meta_only_spec;
use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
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
