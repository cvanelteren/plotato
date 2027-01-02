use super::*;

impl<'a> AxesHandle<'a> {
    /// Add a violin distribution series from pre-built [`ViolinGroupData`] groups.
    ///
    /// # Arguments
    /// - `groups`: Vector of labeled sample distributions ([`ViolinGroupData`]).
    /// - `label`: Optional legend label for the violin series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ViolinGroupData, subplots};
    ///
    /// let groups = vec![
    ///     ViolinGroupData { label: Some("Baseline".into()), values: vec![2.1, 2.5, 2.8, 3.0, 3.4, 3.7] },
    ///     ViolinGroupData { label: Some("Post".into()), values: vec![3.6, 4.1, 4.5, 4.8, 5.2, 5.6] },
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).violin(groups, None);
    /// ```
    pub fn violin(&mut self, groups: Vec<ViolinGroupData>, label: Option<&str>) -> &mut Self {
        self.violin_with_side(groups, plotato_core::ViolinSide::Both, label)
    }

    /// Add a violin distribution series drawing either both halves or a single half (`Low` / `High`).
    ///
    /// # Arguments
    /// - `groups`: Vector of labeled sample distributions ([`ViolinGroupData`]).
    /// - `side`: Half-violin selection ([`plotato_core::ViolinSide::Both`], `Low`, or `High`).
    /// - `label`: Optional legend label for the violin series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ViolinGroupData, ViolinSide, subplots};
    ///
    /// let groups = vec![ViolinGroupData { label: Some("Cohort".into()), values: vec![1.2, 1.8, 2.1, 2.4, 2.9] }];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).violin_with_side(groups, ViolinSide::High, Some("Upper Half"));
    /// ```
    pub fn violin_with_side(
        &mut self,
        groups: Vec<ViolinGroupData>,
        side: plotato_core::ViolinSide,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        let positions: Vec<f64> = (1..=groups.len()).map(|i| i as f64).collect();
        ax.series.push(SeriesSpec::ViolinPlot {
            groups,
            positions,
            width: 0.7,
            horizontal: false,
            side,
            show_box: true,
            show_median: true,
            color,
            edgecolor: theme.axes_edgecolor,
            alpha: 0.75,
            label: label.map(ToString::to_string),
            zorder,
        });
        self
    }

    /// Convenience helper adding a violin plot from raw sample slices and corresponding group `labels`.
    ///
    /// # Arguments
    /// - `groups`: Slice of per-group sample observation slices.
    /// - `labels`: Categorical tick labels corresponding to `groups`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let a = [0.8, 1.1, 1.4, 1.6, 1.9, 2.2];
    /// let b = [2.1, 2.5, 2.9, 3.1, 3.4, 3.8];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).violin_values(&[&a, &b], &["Group A", "Group B"]);
    /// ```
    pub fn violin_values(&mut self, groups: &[&[f64]], labels: &[&str]) -> &mut Self {
        let violin_groups: Vec<ViolinGroupData> = groups
            .iter()
            .enumerate()
            .map(|(i, vals)| ViolinGroupData {
                label: labels.get(i).map(|s| (*s).to_string()),
                values: vals.to_vec(),
            })
            .collect();
        self.violin(violin_groups, None)
    }

    /// Add a 2D line contour series over grid `(x, y)` and row-major `z` (`nrows * ncols`).
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates of length `ncols`.
    /// - `y`: Vertical grid coordinates of length `nrows`.
    /// - `z`: Row-major `nrows * ncols` scalar field values.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `levels`: Ascending contour iso-values to extract.
    /// - `cmap`: Colormap name used to stroke contour levels.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let y: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let mut z = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         z.push((-(xv * xv + yv * yv) / 2.0).exp());
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).contour(&x, &y, &z, 4, 4, &[0.2, 0.4, 0.6, 0.8], "Viridis");
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn contour(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        levels: impl AsRef<[f64]>,
        cmap: &str,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Contour {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            levels: levels.as_ref().to_vec(),
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            linewidth: theme.line_width,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a filled 2D contour (`contourf`) series over grid `(x, y)` and row-major `z` (`nrows * ncols`)
    /// with out-of-range extension mode `extend`.
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates of length `ncols`.
    /// - `y`: Vertical grid coordinates of length `nrows`.
    /// - `z`: Row-major `nrows * ncols` scalar field values.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `levels`: Ascending contour band thresholds.
    /// - `cmap`: Colormap name filling each level band.
    /// - `extend`: Out-of-range fill policy ([`ColorbarExtend`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ColorbarExtend, subplots};
    ///
    /// let x: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let y: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let mut z = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         z.push((-(xv * xv + yv * yv) / 2.0).exp());
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).contourf(&x, &y, &z, 4, 4, &[0.1, 0.3, 0.5, 0.7, 0.9], "IceFire", ColorbarExtend::Both);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn contourf(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        levels: impl AsRef<[f64]>,
        cmap: &str,
        extend: ColorbarExtend,
    ) -> &mut Self {
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Contour {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            levels: levels.as_ref().to_vec(),
            filled: true,
            extend,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            linewidth: 0.0,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a 2D heatmap (`nrows * ncols` row-major values) rendered with colormap `cmap`.
    ///
    /// # Arguments
    /// - `z`: Row-major `nrows * ncols` scalar grid values.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `cmap`: Colormap name (e.g. `"Viridis"`, `"Magma"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let matrix = [0.95, 0.42, 0.15, 0.42, 0.98, 0.55, 0.15, 0.55, 0.92];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).heatmap(&matrix, 3, 3, "Viridis").title("Correlation Matrix");
    /// ```
    pub fn heatmap(
        &mut self,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: impl Into<String>,
    ) -> &mut Self {
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data: z.as_ref().to_vec(),
            nrows,
            ncols,
            extent: None,
            colormap: cmap.into(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a validated 2D heatmap (`nrows * ncols` row-major values) with full control over
    /// colormap, data limits, spatial `extent`, origin orientation, and `interpolation`.
    ///
    /// # Arguments
    /// - `z`: Row-major `nrows * ncols` scalar values.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `cmap`: Colormap name validated against built-in and custom colormaps.
    /// - `vmin`: Optional lower scalar bound for color normalization.
    /// - `vmax`: Optional upper scalar bound for color normalization.
    /// - `extent`: Optional spatial bounds `[xmin, xmax, ymin, ymax]`.
    /// - `origin_lower`: When `true`, row `0` sits at `ymin` instead of `ymax`.
    /// - `interpolation`: Resampling mode ([`Interpolation::Nearest`] or `Bilinear`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Interpolation, subplots};
    ///
    /// let grid = [0.2, 0.5, 0.8, 0.4, 0.9, 0.6];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .heatmap_with(&grid, 2, 3, "Magma", Some(0.0), Some(1.0), Some([0.0, 3.0, 0.0, 2.0]), true, Interpolation::Bilinear)
    ///     .unwrap();
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn heatmap_with(
        &mut self,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: &str,
        vmin: Option<f64>,
        vmax: Option<f64>,
        extent: Option<[f64; 4]>,
        origin_lower: bool,
        interpolation: Interpolation,
    ) -> Result<&mut Self, PlotatoError> {
        let data = z.as_ref();
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "heatmap_with: nrows * ncols ({nrows} x {ncols}) overflows"
            ))
        })?;
        if data.len() != expected {
            return Err(CoreError::DataLengthMismatch(format!(
                "heatmap_with: z.len() ({}) != nrows * ncols ({expected})",
                data.len()
            ))
            .into());
        }
        self.spec.validate_colormap(cmap)?;
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data: data.to_vec(),
            nrows,
            ncols,
            extent,
            colormap: cmap.to_string(),
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(self)
    }

    /// Add a 3D line series, automatically enabling [`AxesProjection::ThreeD`] if still 2D.
    ///
    /// # Arguments
    /// - `x`: X-coordinates along the 3D curve.
    /// - `y`: Y-coordinates along the 3D curve matching `x.len()`.
    /// - `z`: Z-coordinates along the 3D curve matching `x.len()`.
    /// - `label`: Optional legend label for this 3D line.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let t: Vec<f64> = (0..60).map(|i| i as f64 * 0.15).collect();
    /// let x: Vec<f64> = t.iter().map(|v| v.cos()).collect();
    /// let y: Vec<f64> = t.iter().map(|v| v.sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot3d(&x, &y, &t, Some("Helix"));
    /// ```
    pub fn plot3d(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.ensure_3d_projection();
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        ax.series.push(SeriesSpec::Line3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            color,
            linewidth: theme.line_width,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        });
        self
    }

    /// Add a 3D scatter series, automatically enabling [`AxesProjection::ThreeD`] if still 2D.
    ///
    /// # Arguments
    /// - `x`: 3D point x-coordinates.
    /// - `y`: 3D point y-coordinates matching `x.len()`.
    /// - `z`: 3D point z-coordinates matching `x.len()`.
    /// - `label`: Optional legend label for this 3D scatter cloud.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .scatter3d(&[0.2, 1.4, -0.8, 0.9], &[0.5, -0.3, 1.2, 0.7], &[1.1, 2.3, 0.4, 1.9], Some("Atoms"))
    ///     .title("3D Atomic Coordinates");
    /// ```
    pub fn scatter3d(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.ensure_3d_projection();
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let area = theme.marker_size * theme.marker_size;
        ax.series.push(SeriesSpec::Scatter3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            sizes: vec![area],
            color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: label.map(ToString::to_string),
        });
        self
    }

    /// Add a 3D surface series over grid `(x, y)` and row-major `z` (`nrows * ncols`),
    /// automatically enabling [`AxesProjection::ThreeD`] if still 2D.
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `z`: Row-major `nrows * ncols` surface elevations.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cmap`: Colormap name shading surface height.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let xs: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
    /// let ys: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
    /// let mut zs = Vec::with_capacity(16);
    /// for &y in &ys {
    ///     for &x in &xs {
    ///         zs.push((-(x * x + y * y)).exp());
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).surface3d(&xs, &ys, &zs, 4, 4, "Viridis");
    /// ```
    pub fn surface3d(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: &str,
    ) -> &mut Self {
        self.ensure_3d_projection();
        self.spec_mut().series.push(SeriesSpec::Surface3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
        self
    }

    /// Add a 3D surface series with explicit pre-shaded per-vertex colors (`nrows * ncols`).
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `z`: Row-major `nrows * ncols` surface elevations.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cmap`: Fallback colormap name recorded in metadata.
    /// - `vertex_colors`: Pre-shaded RGBA [`Color`] for every vertex (`nrows * ncols`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, subplots};
    ///
    /// let xs = [-1.0, 0.0, 1.0];
    /// let ys = [-1.0, 0.0, 1.0];
    /// let zs = [0.1, 0.4, 0.1, 0.4, 0.9, 0.4, 0.1, 0.4, 0.1];
    /// let cols = vec![Color::from_rgba8(64, 145, 198, 255); 9];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).surface3d_colored(&xs, &ys, &zs, 3, 3, "Viridis", cols).unwrap();
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn surface3d_colored(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: &str,
        vertex_colors: Vec<Color>,
    ) -> Result<&mut Self, PlotatoError> {
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            CoreError::InvalidSpec(format!("surface3d_colored: {nrows}x{ncols} overflows"))
        })?;
        if vertex_colors.len() != expected {
            return Err(CoreError::DataLengthMismatch(format!(
                "surface3d_colored: vertex_colors length ({}) != nrows*ncols ({expected})",
                vertex_colors.len()
            ))
            .into());
        }
        self.ensure_3d_projection();
        self.spec_mut().series.push(SeriesSpec::Surface3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: Some(vertex_colors),
        });
        Ok(self)
    }

    /// Add a histogram series with `bins` equal-width bins.
    ///
    /// # Arguments
    /// - `values`: Raw numeric observations to bin.
    /// - `bins`: Number of equal-width bins (`>= 1`).
    /// - `label`: Optional legend label for the histogram.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let samples = [12.1, 12.8, 13.0, 13.4, 13.7, 14.2, 14.5, 15.1, 13.6, 13.2];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).histogram(&samples, 6, Some("Residuals"));
    /// ```
    pub fn histogram(
        &mut self,
        values: impl AsRef<[f64]>,
        bins: usize,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_histogram(values.as_ref().to_vec(), bins, label, &theme);
        self
    }

    /// Add a shaded region between `y1` and `y2`.
    ///
    /// # Arguments
    /// - `x`: Shared horizontal coordinates.
    /// - `y1`: Lower (or first) bounding curve matching `x.len()`.
    /// - `y2`: Upper (or second) bounding curve matching `x.len()`.
    /// - `label`: Optional legend label for the shaded band.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let lo = [0.8, 1.3, 1.6, 1.4, 1.0];
    /// let hi = [1.2, 1.9, 2.2, 2.0, 1.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).fill_between(&x, &lo, &hi, Some("95% CI"));
    /// ```
    pub fn fill_between(
        &mut self,
        x: impl AsRef<[f64]>,
        y1: impl AsRef<[f64]>,
        y2: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().add_fill_between(
            x.as_ref().to_vec(),
            y1.as_ref().to_vec(),
            y2.as_ref().to_vec(),
            label,
            &theme,
        );
        self
    }
}
