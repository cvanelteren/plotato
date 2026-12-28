//! Fast render sync, figure composition, layout/lint queries, and CVD simulation.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
}
