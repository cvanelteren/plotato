#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    /// Drape pure-Rust hillshaded hypsometric coloring onto a 3D surface mesh across SVG, PDF,
    /// CPU PNG, and WGPU outputs. Returns the resolved `(vmin, vmax)` elevation bounds.
    ///
    /// # Arguments
    /// - `x`: 1D grid x-coordinates (length `ncols`) or flattened 2D x-grid.
    /// - `y`: 1D grid y-coordinates (length `nrows`) or flattened 2D y-grid.
    /// - `z`: Row-major `nrows * ncols` elevation surface heights.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Hillshade lighting and colormap [`DrapeTerrainConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DrapeTerrainConfig, subplots};
    ///
    /// let xs: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
    /// let ys: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
    /// let zs: Vec<f64> = (0..64).map(|k| 400.0 * (-(k as f64 * 0.04)).exp()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).drape_terrain(&xs, &ys, &zs, 8, 8, &DrapeTerrainConfig::default()).unwrap();
    /// ```
    pub fn drape_terrain(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &DrapeTerrainConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        let bounds = apply_drape_terrain(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            z.as_ref(),
            nrows,
            ncols,
            cfg,
            &custom_cmaps,
            &theme,
        )?;
        Ok(bounds)
    }

    /// Alias for [`AxesHandle::drape_terrain`].
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates.
    /// - `y`: Grid y-coordinates.
    /// - `z`: Row-major `nrows * ncols` elevation heights.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Hillshade lighting and colormap [`DrapeTerrainConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DrapeTerrainConfig, subplots};
    ///
    /// let xs: Vec<f64> = (0..6).map(|i| i as f64 * 0.4).collect();
    /// let ys: Vec<f64> = (0..6).map(|i| i as f64 * 0.4).collect();
    /// let zs: Vec<f64> = (0..36).map(|k| 250.0 + (k as f64 * 0.3).sin() * 80.0).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_drape_terrain(&xs, &ys, &zs, 6, 6, &DrapeTerrainConfig::default()).unwrap();
    /// ```
    pub fn try_drape_terrain(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &DrapeTerrainConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        self.drape_terrain(x, y, z, nrows, ncols, cfg)
    }

    /// Draw a country-level bivariate choropleth with automatic 3x3 / 4x4 diamond or square legend.
    ///
    /// # Arguments
    /// - `country_xy`: Slice of `(iso_or_name, x_value, y_value)` country tuples.
    /// - `cfg`: Bivariate palette, binning, and legend [`BivariateChoroplethConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BivariateChoroplethConfig, GeoProjection, subplots};
    ///
    /// let data = [("USA", 1.8, 0.72), ("DEU", 1.1, 0.85), ("IND", 0.4, 0.35), ("BRA", 0.9, 0.62)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).bivariate_choropleth_countries(&data, &BivariateChoroplethConfig::default()).unwrap();
    /// ```
    pub fn bivariate_choropleth_countries(
        &mut self,
        country_xy: &[(&str, f64, f64)],
        cfg: &BivariateChoroplethConfig,
    ) -> Result<BivariateChoroplethResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_country_bivariate_choropleth(
            self.spec_mut(),
            country_xy,
            cfg,
            &theme,
            plotato_core::NaturalEarthResolution::Res110m,
            None,
        )?;
        Ok(res)
    }

    /// Draw a GeoJSON or TopoJSON bivariate choropleth keyed by `x_property` and `y_property`.
    ///
    /// # Arguments
    /// - `geo_json`: UTF-8 GeoJSON or TopoJSON document string.
    /// - `x_property`: Feature property name for the first bivariate variable.
    /// - `y_property`: Feature property name for the second bivariate variable.
    /// - `cfg`: Bivariate palette, binning, and legend [`BivariateChoroplethConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{BivariateChoroplethConfig, GeoProjection, subplots};
    ///
    /// fn draw_bivar(geojson: &str) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).geo(GeoProjection::PlateCarree).bivariate_choropleth_geojson(geojson, "temp", "precip", &BivariateChoroplethConfig::default()).unwrap();
    /// }
    /// ```
    pub fn bivariate_choropleth_geojson(
        &mut self,
        geo_json: &str,
        x_property: &str,
        y_property: &str,
        cfg: &BivariateChoroplethConfig,
    ) -> Result<BivariateChoroplethResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_geojson_bivariate_choropleth(
            self.spec_mut(),
            geo_json,
            x_property,
            y_property,
            cfg,
            &theme,
        )?;
        Ok(res)
    }

    /// Draw a country-level Dorling or Contiguous area cartogram.
    ///
    /// # Arguments
    /// - `country_values`: Slice of `(iso_or_name, positive_area_value)` country pairs.
    /// - `country_color_values`: Optional secondary `(iso_or_name, color_value)` pairs for fill colormapping.
    /// - `cfg`: Cartogram algorithm, relaxation iterations, and colormap [`CartogramConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CartogramConfig, GeoProjection, subplots};
    ///
    /// let pop = [("USA", 331.0), ("DEU", 83.0), ("JPN", 125.0), ("BRA", 214.0)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).cartogram_countries(&pop, None, &CartogramConfig::default()).unwrap();
    /// ```
    pub fn cartogram_countries(
        &mut self,
        country_values: &[(&str, f64)],
        country_color_values: Option<&[(&str, f64)]>,
        cfg: &CartogramConfig,
    ) -> Result<CartogramResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_country_cartogram(
            self.spec_mut(),
            country_values,
            country_color_values,
            cfg,
            &theme,
            plotato_core::NaturalEarthResolution::Res110m,
            None,
        )?;
        Ok(res)
    }

    /// Draw a GeoJSON or TopoJSON Dorling or Contiguous area cartogram.
    ///
    /// # Arguments
    /// - `geo_json`: UTF-8 GeoJSON or TopoJSON document string.
    /// - `value_property`: Feature property name controlling scaled region area.
    /// - `color_property`: Optional secondary feature property name mapped to fill color.
    /// - `label_property`: Optional feature property name rendered as region labels.
    /// - `cfg`: Cartogram solver and styling [`CartogramConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{CartogramConfig, GeoProjection, subplots};
    ///
    /// fn draw_cartogram(geojson: &str) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).geo(GeoProjection::PlateCarree).cartogram_geojson(geojson, "population", None, Some("code"), &CartogramConfig::default()).unwrap();
    /// }
    /// ```
    pub fn cartogram_geojson(
        &mut self,
        geo_json: &str,
        value_property: &str,
        color_property: Option<&str>,
        label_property: Option<&str>,
        cfg: &CartogramConfig,
    ) -> Result<CartogramResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_geojson_cartogram(
            self.spec_mut(),
            geo_json,
            value_property,
            color_property,
            label_property,
            cfg,
            &theme,
        )?;
        Ok(res)
    }

    /// Add a regional geographic inset zoom callout with highlighted ROI box and leader lines.
    ///
    /// # Arguments
    /// - `cfg`: Region-of-interest bounds, inset placement, and styling [`GeoInsetZoomConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoInsetZoomConfig, GeoProjection, subplots};
    ///
    /// let cfg = GeoInsetZoomConfig::new([-10.0, 40.0, 35.0, 70.0], [0.62, 0.58, 0.34, 0.34]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_inset_zoom(&cfg).unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geo_inset_zoom(&mut self, cfg: &GeoInsetZoomConfig) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        let next_id = self.spec.axes.len() + 100 + self.spec_mut().insets.len();
        let id = apply_geo_inset_zoom(self.spec_mut(), next_id, cfg, &theme)?;
        Ok(id)
    }

    // ── Core 2D & 3D Series Helpers ──────────────────────────────────────────

    /// Add a 2D line series using the next color in the active cycle.
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinates (`NaN` inserts a pen-up break).
    /// - `y`: Vertical values matching `x.len()`.
    /// - `label`: Optional legend label for this line series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let t: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|v| (-0.2 * v).exp() * (2.0 * v).sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&t, &y, Some("Damped Wave")).xlabel("Time ($t$, s)").ylabel("Amplitude ($A$)");
    /// ```
    pub fn plot(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_line(x.as_ref().to_vec(), y.as_ref().to_vec(), label, &theme);
        self
    }

    /// Add a 2D scatter series using the next color in the active cycle.
    ///
    /// # Arguments
    /// - `x`: Horizontal sample coordinates.
    /// - `y`: Vertical sample coordinates matching `x.len()`.
    /// - `label`: Optional legend label for this scatter series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let conc = [0.5, 1.2, 2.4, 4.1, 6.8];
    /// let signal = [0.18, 0.44, 0.89, 1.52, 2.41];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).scatter(&conc, &signal, Some("Calibration")).xlabel("Concentration ($c$, mM)").ylabel("Absorbance ($A$)");
    /// ```
    pub fn scatter(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_scatter(x.as_ref().to_vec(), y.as_ref().to_vec(), label, &theme);
        self
    }

    /// Add a vertical bar series with default bar width (`0.8`).
    ///
    /// # Arguments
    /// - `x`: Bar center positions along the horizontal axis.
    /// - `h`: Bar heights matching `x.len()`.
    /// - `label`: Optional legend label for this bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .bar(&[0.0, 1.0, 2.0, 3.0], &[18.4, 24.7, 31.2, 27.9], Some("Throughput"))
    ///     .ylabel("Rate ($r$, ops/s)");
    /// ```
    pub fn bar(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.bar_with_width(x, h, 0.8, label)
    }

    /// Add a vertical bar series with an explicit bar `width`.
    ///
    /// # Arguments
    /// - `x`: Bar center positions along the horizontal axis.
    /// - `h`: Bar heights matching `x.len()`.
    /// - `width`: Bar width in x-axis data units.
    /// - `label`: Optional legend label for this bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .bar_with_width(&[0.0, 1.0, 2.0], &[42.0, 58.5, 49.0], 0.55, Some("Batch A"))
    ///     .ylabel("Yield ($y$, %)");
    /// ```
    pub fn bar_with_width(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        width: f64,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().add_bar(
            x.as_ref().to_vec(),
            h.as_ref().to_vec(),
            width,
            label,
            &theme,
        );
        self
    }

    /// Add a horizontal bar series at vertical positions `y` with bar lengths `widths`.
    ///
    /// # Arguments
    /// - `y`: Vertical bar center positions.
    /// - `widths`: Horizontal bar lengths matching `y.len()`.
    /// - `label`: Optional legend label for this bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .barh(&[0.0, 1.0, 2.0], &[0.74, 0.88, 0.93], Some("F1 Score"))
    ///     .xlabel("Macro F1 ($F_1$)");
    /// ```
    pub fn barh(
        &mut self,
        y: impl AsRef<[f64]>,
        widths: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions: y.as_ref().to_vec(),
            heights: widths.as_ref().to_vec(),
            bottoms: None,
            width: 0.8,
            horizontal: true,
            color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            category_labels: None,
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    /// Add a staircase / step line series using `mode` (`StepMode::Pre`, `Mid`, or `Post`).
    ///
    /// # Arguments
    /// - `x`: Horizontal step coordinates.
    /// - `y`: Vertical step levels matching `x.len()`.
    /// - `mode`: Transition position between adjacent points ([`StepMode`]).
    /// - `label`: Optional legend label for this step series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StepMode, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .step(&[0.0, 2.0, 5.0, 9.0], &[1.0, 0.82, 0.61, 0.45], StepMode::Post, Some("Survival"))
    ///     .ylabel("Survival Probability ($S(t)$)");
    /// ```
    pub fn step(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        mode: StepMode,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            label: label.map(ToString::to_string),
            color,
            linewidth: theme.line_width,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: theme.marker_size,
            alpha: 1.0,
            step: mode,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        self
    }

    /// Add a 2D error-bar series with symmetric vertical error bars `yerr`.
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinates.
    /// - `y`: Central vertical values matching `x.len()`.
    /// - `yerr`: Symmetric vertical half-error extents matching `x.len()`.
    /// - `label`: Optional legend label for this error-bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .errorbar(&[10.0, 20.0, 30.0, 40.0], &[1.4, 2.6, 3.9, 5.1], &[0.15, 0.22, 0.19, 0.28], Some("Mean +/- SD"))
    ///     .xlabel("Dose ($c$, uM)");
    /// ```
    pub fn errorbar(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        yerr: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::ErrorBar {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            xerr: None,
            yerr: Some(yerr.as_ref().to_vec()),
            color,
            linewidth: theme.line_width,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: theme.marker_size,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            zorder,
        });
        self
    }

    /// Add a box-and-whisker series from pre-built [`BoxGroupData`] groups.
    ///
    /// # Arguments
    /// - `groups`: Vector of labeled sample distributions ([`BoxGroupData`]).
    /// - `label`: Optional legend label for the boxplot series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{BoxGroupData, subplots};
    ///
    /// let groups = vec![
    ///     BoxGroupData { label: Some("WT".into()), values: vec![4.1, 4.5, 4.8, 5.0, 5.3] },
    ///     BoxGroupData { label: Some("Mutant".into()), values: vec![5.8, 6.2, 6.6, 6.9, 7.4] },
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).boxplot(groups, None);
    /// ```
    pub fn boxplot(&mut self, groups: Vec<BoxGroupData>, label: Option<&str>) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        let positions: Vec<f64> = (1..=groups.len()).map(|i| i as f64).collect();
        ax.series.push(SeriesSpec::BoxPlot {
            groups,
            positions,
            width: 0.6,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            color,
            edgecolor: theme.axes_edgecolor,
            alpha: 0.85,
            label: label.map(ToString::to_string),
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    /// Convenience helper adding a boxplot from raw sample slices and corresponding group `labels`.
    ///
    /// # Arguments
    /// - `groups`: Slice of per-group observation slices.
    /// - `labels`: Categorical tick labels corresponding to `groups`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let a = [11.2, 12.4, 12.9, 13.5, 14.1];
    /// let b = [14.8, 15.6, 16.1, 16.9, 17.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).boxplot_values(&[&a, &b], &["Control", "Treated"]);
    /// ```
    pub fn boxplot_values(&mut self, groups: &[&[f64]], labels: &[&str]) -> &mut Self {
        let box_groups: Vec<BoxGroupData> = groups
            .iter()
            .enumerate()
            .map(|(i, vals)| BoxGroupData {
                label: labels.get(i).map(|s| (*s).to_string()),
                values: vals.to_vec(),
            })
            .collect();
        self.boxplot(box_groups, None)
    }
}
