use super::*;

impl Figure {
    /// Obtain a chainable [`AxesHandle`] for subplot `idx` (0-based flat `usize` or 2D `(row, col)`).
    ///
    /// # Arguments
    /// - `idx`: Zero-based flat index `usize` or `(row, col)` grid coordinate.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.axes(0).title("Top-left");
    /// fig.axes((1, 1)).title("Bottom-right");
    /// ```
    ///
    /// # Panics
    /// Panics if `idx` does not match an axes id or grid cell in this figure.
    /// Use [`Figure::try_axes`] for fallible access.
    pub fn axes<I: AxesIndex>(&mut self, idx: I) -> AxesHandle<'_> {
        self.invalidate_layout_cache();
        let axes_id = idx.resolve(&self.spec).unwrap_or_else(|err| {
            panic!(
                "{err} (figure grid is {}x{} with {} axes)",
                self.spec.grid.nrows,
                self.spec.grid.ncols,
                self.spec.axes.len()
            )
        });
        AxesHandle {
            spec: &mut self.spec,
            axes_id,
        }
    }

    /// Fallibly obtain a chainable [`AxesHandle`] for subplot `idx` (`usize` or `(row, col)`).
    ///
    /// # Arguments
    /// - `idx`: Zero-based flat index `usize` or `(row, col)` grid coordinate.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// assert!(fig.try_axes((0, 1)).is_ok());
    /// assert!(fig.try_axes((2, 0)).is_err());
    /// ```
    pub fn try_axes<I: AxesIndex>(&mut self, idx: I) -> Result<AxesHandle<'_>, PlotatoError> {
        let axes_id = idx.resolve(&self.spec)?;
        self.invalidate_layout_cache();
        Ok(AxesHandle {
            spec: &mut self.spec,
            axes_id,
        })
    }

    /// Obtain a chainable [`AxesHandle`] by explicit `axes_id` (including nested twins,
    /// panels, and insets).
    ///
    /// # Arguments
    /// - `id`: Unique numeric axes identifier.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.axes_by_id(1)
    ///     .title("Secondary Panel")
    ///     .xlabel("Frequency ($f$, Hz)");
    /// ```
    ///
    /// # Panics
    /// Panics if no axes with `id` exists in this figure.
    /// Use [`Figure::try_axes_by_id`] for fallible access.
    pub fn axes_by_id(&mut self, id: usize) -> AxesHandle<'_> {
        let (nrows, ncols, count) = (
            self.spec.grid.nrows,
            self.spec.grid.ncols,
            self.spec.axes.len(),
        );
        self.try_axes_by_id(id).unwrap_or_else(|err| {
            panic!("{err} (figure grid is {nrows}x{ncols} with {count} axes)")
        })
    }

    /// Fallibly obtain a chainable [`AxesHandle`] by explicit `axes_id` (including nested
    /// twins, panels, and insets).
    ///
    /// # Arguments
    /// - `id`: Unique numeric axes identifier.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// assert!(fig.try_axes_by_id(0).is_ok());
    /// assert!(fig.try_axes_by_id(99).is_err());
    /// ```
    pub fn try_axes_by_id(&mut self, id: usize) -> Result<AxesHandle<'_>, PlotatoError> {
        if self.spec.axes_ref(id).is_some() {
            self.invalidate_layout_cache();
            Ok(AxesHandle {
                spec: &mut self.spec,
                axes_id: id,
            })
        } else {
            Err(PlotatoError::InvalidAxes(id))
        }
    }

    /// Broadcast formatting or plotting operations across every subplot in the figure.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.all_axes()
    ///     .grid(true)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn all_axes(&mut self) -> AxesGroup<'_> {
        self.invalidate_layout_cache();
        let ids = self.spec.axes.iter().map(|ax| ax.id).collect();
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across all unique subplots intersecting `row` (0-based),
    /// matching Python's `axs[row, :]`.
    ///
    /// # Arguments
    /// - `row`: Zero-based grid row index.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.row(1)
    ///     .xlabel("Frequency ($f$, Hz)")
    ///     .grid(true);
    /// ```
    pub fn row(&mut self, row: usize) -> AxesGroup<'_> {
        self.invalidate_layout_cache();
        let mut ids = Vec::new();
        for ax in &self.spec.axes {
            if row >= ax.cell.row
                && row < ax.cell.row.saturating_add(ax.cell.rowspan)
                && !ids.contains(&ax.id)
            {
                ids.push(ax.id);
            }
        }
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across all unique subplots intersecting `col` (0-based),
    /// matching Python's `axs[:, col]`.
    ///
    /// # Arguments
    /// - `col`: Zero-based grid column index.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(2, 2);
    /// fig.col(0)
    ///     .ylabel("Amplitude ($A$)")
    ///     .grid(true);
    /// ```
    pub fn col(&mut self, col: usize) -> AxesGroup<'_> {
        self.invalidate_layout_cache();
        let mut ids = Vec::new();
        for ax in &self.spec.axes {
            if col >= ax.cell.col
                && col < ax.cell.col.saturating_add(ax.cell.colspan)
                && !ids.contains(&ax.id)
            {
                ids.push(ax.id);
            }
        }
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Broadcast operations across a 0-based flat slice of subplots (e.g. `fig.axes_slice(0..2)`),
    /// matching Python's `axs[start:stop]`.
    ///
    /// # Arguments
    /// - `range`: Rust range selecting flat subplot indices.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 3);
    /// fig.axes_slice(0..2)
    ///     .ylim(-1.0, 1.0)
    ///     .grid(true);
    /// ```
    pub fn axes_slice<R: RangeBounds<usize>>(&mut self, range: R) -> AxesGroup<'_> {
        self.invalidate_layout_cache();
        let len = self.spec.axes.len();
        let start = match range.start_bound() {
            Bound::Included(&s) => s.min(len),
            Bound::Excluded(&s) => s.saturating_add(1).min(len),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&e) => e.saturating_add(1).min(len),
            Bound::Excluded(&e) => e.min(len),
            Bound::Unbounded => len,
        };
        let ids = if start < end {
            self.spec.axes[start..end].iter().map(|ax| ax.id).collect()
        } else {
            Vec::new()
        };
        AxesGroup {
            spec: &mut self.spec,
            axes_ids: ids,
        }
    }

    /// Render this figure to publication vector SVG.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t: Vec<f64> = (0..40).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|x| (-0.2 * x).exp() * (2.5 * x).cos()).collect();
    /// fig.axes(0).plot(&t, &y, Some("Oscillator"));
    /// let svg = fig.to_svg().unwrap();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    pub fn to_svg(&self) -> Result<String, PlotatoError> {
        let layout = self.layout_for_native()?;
        Ok(plotato_export_svg::render_svg_with_layout(
            &self.spec, &layout,
        )?)
    }

    /// Sync a standalone [`StreamSeries`] created via [`AxesHandle::stream_line`] into this figure
    /// in-place with zero steady-state heap allocations.
    ///
    /// # Arguments
    /// - `stream`: Mutable reference to the standalone [`StreamSeries`] ring buffer.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let mut stream = fig.axes(0).stream_line(512, Some(5.0)).unwrap();
    /// stream.push_batch(&[0.0, 0.5, 1.0, 1.5], &[0.1, 0.6, 0.9, 0.4]).unwrap();
    /// let report = fig.sync_stream(&mut stream).unwrap();
    /// assert!(report.updated);
    /// ```
    pub fn sync_stream(
        &mut self,
        stream: &mut StreamSeries,
    ) -> Result<StreamSyncReport, PlotatoError> {
        let report = stream.sync_into_spec(&mut self.spec, None)?;
        if report.layout_dirty {
            self.invalidate_layout_cache();
        }
        Ok(report)
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via `wgpu`, automatically falling back
    /// to the pure-Rust CPU rasterizer when no suitable GPU adapter is available (or when
    /// compiled without the `wgpu` feature).
    ///
    /// # Arguments
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let png = fig.to_png(96.0).unwrap();
    /// assert!(png.starts_with(&[137, 80, 78, 71]));
    /// ```
    pub fn to_png(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        let layout = self.layout_for_native()?;
        #[cfg(feature = "wgpu")]
        {
            let opts = plotato_core::RenderOptions::quality(dpi);
            match plotato_render_wgpu::GpuContext::shared().and_then(|_| {
                plotato_render_wgpu::render_rgba_with_layout_and_options(&self.spec, &layout, &opts)
            }) {
                Ok(img) => Ok(plotato_render_wgpu::encode_png(&img)?),
                Err(ref e) if plotato_render_wgpu::is_gpu_unavailable_error(e) => Ok(
                    plotato_render_wgpu::render_png_cpu_with_layout(&self.spec, &layout, dpi)?,
                ),
                Err(e) => Err(e.into()),
            }
        }
        #[cfg(not(feature = "wgpu"))]
        {
            Ok(plotato_render_wgpu::render_png_cpu_with_layout(
                &self.spec, &layout, dpi,
            )?)
        }
    }

    /// Render this figure to RGBA8 PNG bytes at `dpi` via the pure-Rust CPU rasterizer
    /// (zero GPU initialization overhead).
    ///
    /// # Arguments
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let png = fig.to_png_cpu(96.0).unwrap();
    /// assert!(png.starts_with(&[137, 80, 78, 71]));
    /// ```
    pub fn to_png_cpu(&self, dpi: f64) -> Result<Vec<u8>, PlotatoError> {
        let layout = self.layout_for_native()?;
        Ok(plotato_render_wgpu::render_png_cpu_with_layout(
            &self.spec, &layout, dpi,
        )?)
    }

    /// Render this figure to straight RGBA8 pixels at `dpi` via the pure-Rust CPU rasterizer
    /// (zero GPU initialization overhead).
    ///
    /// # Arguments
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let rgba = fig.to_rgba_cpu(96.0).unwrap();
    /// assert!(rgba.width > 0 && rgba.height > 0);
    /// ```
    pub fn to_rgba_cpu(&self, dpi: f64) -> Result<RgbaImage, PlotatoError> {
        let layout = self.layout_for_native()?;
        Ok(plotato_render_wgpu::render_rgba_cpu_with_layout(
            &self.spec, &layout, dpi,
        )?)
    }

    /// Run Plotato's pure-Rust publication & accessibility linter with default [`CheckOptions`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).xlabel("Time ($t$, s)").ylabel("Signal ($V$)");
    /// let report = fig.check();
    /// assert!(report.ok);
    /// ```
    pub fn check(&self) -> CheckReport {
        plotato_layout::check_figure(&self.spec)
    }

    /// Run Plotato's pure-Rust publication & accessibility linter with custom [`CheckOptions`].
    ///
    /// # Arguments
    /// - `opts`: Custom [`CheckOptions`] configuring journal targets, font minimums, and contrast limits.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CheckOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let report = fig.check_with(&CheckOptions::default());
    /// assert!(report.ok);
    /// ```
    pub fn check_with(&self, opts: &CheckOptions) -> CheckReport {
        plotato_layout::lint::check_figure_or_error(&self.spec, opts)
    }

    /// Fallibly run Plotato's publication & accessibility linter, returning an error on
    /// invalid [`CheckOptions`] (such as an unknown journal preset or out-of-range severity).
    ///
    /// # Arguments
    /// - `opts`: Custom [`CheckOptions`] validated prior to linting.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CheckOptions, subplots};
    ///
    /// let fig = subplots(1, 1);
    /// let report = fig.try_check_with(&CheckOptions::default()).unwrap();
    /// assert!(report.ok);
    /// ```
    pub fn try_check_with(&self, opts: &CheckOptions) -> Result<CheckReport, PlotatoError> {
        Ok(plotato_layout::check_figure_with(&self.spec, opts)?)
    }

    /// Run Plotato's publication QA engine in strict mode (warnings also fail `report.ok`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.5, 1.1, 0.9], Some("Signal"));
    /// let report = fig.check_strict();
    /// assert!(report.errors().is_empty() || !report.findings.is_empty());
    /// ```
    pub fn check_strict(&self) -> CheckReport {
        let opts = CheckOptions {
            strict: true,
            ..CheckOptions::default()
        };
        plotato_layout::lint::check_figure_or_error(&self.spec, &opts)
    }

    /// Run Plotato's publication QA engine against a named journal or page preset
    /// (e.g. `"nature"`, `"science"`, `"pnas"`, `"a4"`, `"single_col"`, `"double_col"`).
    ///
    /// # Arguments
    /// - `journal`: Named journal or page-column preset string.
    /// - `strict`: When `true`, warnings are promoted to failures in `report.ok`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.size_in(3.4, 2.4);
    /// let report = fig.check_journal("nature", false).unwrap();
    /// assert!(report.errors().is_empty() || !report.findings.is_empty());
    /// ```
    pub fn check_journal(&self, journal: &str, strict: bool) -> Result<CheckReport, PlotatoError> {
        let opts = CheckOptions {
            journal: Some(journal.to_string()),
            strict,
            ..CheckOptions::default()
        };
        Ok(plotato_layout::check_figure_with(&self.spec, &opts)?)
    }

    /// Render this figure at `dpi` via the pure-Rust CPU rasterizer and apply physiologically
    /// accurate Color Vision Deficiency simulation (`cvd`, `severity` in `[0.0, 1.0]`) directly
    /// to the rendered RGBA pixels before PNG encoding.
    ///
    /// # Arguments
    /// - `cvd`: Simulated deficiency type ([`CvdType::Deuteranopia`], `Protanopia`, `Tritanopia`, or `Achromatopsia`).
    /// - `severity`: Simulation intensity in `[0.0, 1.0]` (`1.0` = full dichromacy).
    /// - `dpi`: Output raster resolution in dots per inch.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CvdType, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let png = fig.to_cvd_png(CvdType::Deuteranopia, 1.0, 96.0).unwrap();
    /// assert!(png.starts_with(&[137, 80, 78, 71]));
    /// ```
    pub fn to_cvd_png(
        &self,
        cvd: CvdType,
        severity: f64,
        dpi: f64,
    ) -> Result<Vec<u8>, PlotatoError> {
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(CoreError::InvalidSpec(format!(
                "CVD severity must be finite and in [0.0, 1.0], got {severity}"
            ))
            .into());
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(
                CoreError::InvalidSpec(format!("dpi must be finite and > 0.0, got {dpi}")).into(),
            );
        }
        let mut img = self.to_rgba_cpu(dpi)?;
        plotato_style::simulate_cvd_rgba_buffer(&mut img.pixels, cvd, severity);
        Ok(plotato_render_wgpu::encode_png(&img)?)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[0.0, 1.5, 3.0], &[0.4, 1.2, 0.7], Some("Signal"));
    /// let pdf = fig.to_pdf().unwrap();
    /// assert!(pdf.starts_with(b"%PDF-"));
    /// ```
    pub fn to_pdf(&self) -> Result<Vec<u8>, PlotatoError> {
        self.to_pdf_with_compression(true)
    }

    /// Render this figure to publication vector PDF bytes via `krilla`,
    /// optionally disabling Flate content-stream compression (`compress = false`)
    /// for faster export at the cost of larger output size.
    ///
    /// # Arguments
    /// - `compress`: `true` to Flate-compress PDF streams, `false` for uncompressed fast output.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let fig = subplots(1, 1);
    /// let pdf = fig.to_pdf_with_compression(false).unwrap();
    /// assert!(pdf.starts_with(b"%PDF-"));
    /// ```
    pub fn to_pdf_with_compression(&self, compress: bool) -> Result<Vec<u8>, PlotatoError> {
        let layout = self.layout_for_native()?;
        Ok(plotato_export_pdf::render_pdf_with_layout_and_compression(
            &self.spec, &layout, compress,
        )?)
    }
}
