use super::*;

impl<'a> AxesHandle<'a> {
    /// Draw a squarified treemap with default styling on this subplot.
    ///
    /// # Arguments
    /// - `labels`: Category names rendered inside each tile.
    /// - `values`: Strictly positive finite area weights matching `labels.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .treemap(&["Solar", "Wind", "Hydro", "Nuclear"], &[38.0, 29.0, 19.0, 14.0])
    ///     .title("Clean Generation Mix");
    /// ```
    ///
    /// # Panics
    /// Panics if `values` contains negative entries or no positive finite values.
    /// Use [`AxesHandle::try_treemap`] for fallible error handling.
    pub fn treemap(&mut self, labels: &[&str], values: impl AsRef<[f64]>) -> &mut Self {
        self.treemap_config(labels, values, TreemapConfig::default())
    }

    /// Draw a squarified treemap with an explicit [`TreemapConfig`].
    ///
    /// # Arguments
    /// - `labels`: Category names rendered inside each tile.
    /// - `values`: Strictly positive finite area weights matching `labels.len()`.
    /// - `cfg`: Padding, border, and label formatting [`TreemapConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TreemapConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TreemapConfig::default();
    /// fig.axes(0).treemap_config(&["Metabolism", "Signaling", "Transport"], &[44.0, 33.0, 23.0], cfg);
    /// ```
    pub fn treemap_config(
        &mut self,
        labels: &[&str],
        values: impl AsRef<[f64]>,
        cfg: TreemapConfig,
    ) -> &mut Self {
        self.try_treemap(labels, values, &cfg)
            .unwrap_or_else(|e| panic!("treemap specification must be valid: {e}"))
    }

    /// Fallibly draw a squarified treemap on this subplot.
    ///
    /// # Arguments
    /// - `labels`: Category names rendered inside each tile.
    /// - `values`: Positive finite area weights matching `labels.len()`.
    /// - `cfg`: Padding, border, and label formatting [`TreemapConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TreemapConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TreemapConfig::default();
    /// fig.axes(0).try_treemap(&["Alpha", "Beta", "Gamma"], &[52.0, 31.0, 17.0], &cfg).unwrap();
    /// ```
    pub fn try_treemap(
        &mut self,
        labels: &[&str],
        values: impl AsRef<[f64]>,
        cfg: &TreemapConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_treemap(self.spec_mut(), labels, values.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a layered Sankey flow diagram with default styling on this subplot.
    ///
    /// # Arguments
    /// - `flows`: Directed weighted [`SankeyFlow`] edges forming a DAG.
    ///
    /// # Examples
    /// ```
    /// use plotato::{SankeyFlow, subplots};
    ///
    /// let flows = [
    ///     SankeyFlow::new("Primary", "Electricity", 42.0),
    ///     SankeyFlow::new("Primary", "Heat", 28.0),
    ///     SankeyFlow::new("Electricity", "Industry", 26.0),
    ///     SankeyFlow::new("Electricity", "Residential", 16.0),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).sankey(&flows);
    /// ```
    ///
    /// # Panics
    /// Panics if `flows` contains negative values, cycles, or no positive edges.
    /// Use [`AxesHandle::try_sankey`] for fallible error handling.
    pub fn sankey(&mut self, flows: &[SankeyFlow]) -> &mut Self {
        self.sankey_config(flows, SankeyConfig::default())
    }

    /// Draw a layered Sankey flow diagram with an explicit [`SankeyConfig`].
    ///
    /// # Arguments
    /// - `flows`: Directed weighted [`SankeyFlow`] edges forming a DAG.
    /// - `cfg`: Node width, alignment, and ribbon opacity [`SankeyConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SankeyConfig, SankeyFlow, subplots};
    ///
    /// let flows = [SankeyFlow::new("Intake", "Absorbed", 65.0), SankeyFlow::new("Intake", "Excreted", 35.0)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).sankey_config(&flows, SankeyConfig::default());
    /// ```
    pub fn sankey_config(&mut self, flows: &[SankeyFlow], cfg: SankeyConfig) -> &mut Self {
        self.try_sankey(flows, &cfg)
            .unwrap_or_else(|e| panic!("sankey specification must be valid: {e}"))
    }

    /// Fallibly draw a layered Sankey flow diagram on this subplot.
    ///
    /// # Arguments
    /// - `flows`: Directed weighted [`SankeyFlow`] edges forming a DAG.
    /// - `cfg`: Node width, alignment, and ribbon opacity [`SankeyConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SankeyConfig, SankeyFlow, subplots};
    ///
    /// let flows = [SankeyFlow::new("Source", "Sink A", 48.0), SankeyFlow::new("Source", "Sink B", 32.0)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_sankey(&flows, &SankeyConfig::default()).unwrap();
    /// ```
    pub fn try_sankey(
        &mut self,
        flows: &[SankeyFlow],
        cfg: &SankeyConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_sankey(self.spec_mut(), flows, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a curved quiver vector field (RK4 streamline arrows) with default styling.
    ///
    /// `u` and `v` are row-major slices of length `y.len() * x.len()`.
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates.
    /// - `y`: Vertical grid coordinates.
    /// - `u`: Row-major `y.len() * x.len()` horizontal velocity component.
    /// - `v`: Row-major `y.len() * x.len()` vertical velocity component.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x = [-1.5, -0.5, 0.5, 1.5];
    /// let y = [-1.5, -0.5, 0.5, 1.5];
    /// let mut u = Vec::with_capacity(16);
    /// let mut v = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         u.push(-yv);
    ///         v.push(xv);
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).curved_quiver(&x, &y, &u, &v);
    /// ```
    ///
    /// # Panics
    /// Panics if grid dimensions are invalid or mismatched.
    /// Use [`AxesHandle::try_curved_quiver`] for fallible error handling.
    pub fn curved_quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.curved_quiver_config(x, y, u, v, CurvedQuiverConfig::default())
    }

    /// Draw a curved quiver vector field with an explicit [`CurvedQuiverConfig`].
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates.
    /// - `y`: Vertical grid coordinates.
    /// - `u`: Row-major horizontal velocity field.
    /// - `v`: Row-major vertical velocity field.
    /// - `cfg`: Integration length, density, and arrowhead [`CurvedQuiverConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CurvedQuiverConfig, subplots};
    ///
    /// let x = [-1.0, 0.0, 1.0];
    /// let y = [-1.0, 0.0, 1.0];
    /// let u = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0];
    /// let v = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).curved_quiver_config(&x, &y, &u, &v, CurvedQuiverConfig::default());
    /// ```
    pub fn curved_quiver_config(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: CurvedQuiverConfig,
    ) -> &mut Self {
        self.try_curved_quiver(x, y, u, v, &cfg)
            .unwrap_or_else(|e| panic!("curved_quiver specification must be valid: {e}"))
    }

    /// Fallibly draw a curved quiver vector field on this subplot.
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates.
    /// - `y`: Vertical grid coordinates.
    /// - `u`: Row-major horizontal velocity field.
    /// - `v`: Row-major vertical velocity field.
    /// - `cfg`: Integration length, density, and arrowhead [`CurvedQuiverConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CurvedQuiverConfig, subplots};
    ///
    /// let x = [-1.0, 0.0, 1.0];
    /// let y = [-1.0, 0.0, 1.0];
    /// let u = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0];
    /// let v = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_curved_quiver(&x, &y, &u, &v, &CurvedQuiverConfig::default()).unwrap();
    /// ```
    pub fn try_curved_quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &CurvedQuiverConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_curved_quiver(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            u.as_ref(),
            v.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a 2D or projection-aware geographic vector arrow field (`quiver`) with default styling.
    ///
    /// On Geo axes, zonal/meridional `(u, v)` components are automatically rotated into the
    /// local projected map tangent frame using Plotato's pure-Rust geodesic Jacobian.
    ///
    /// # Arguments
    /// - `x`: Arrow tail x-coordinates (or longitudes on Geo axes).
    /// - `y`: Arrow tail y-coordinates (or latitudes on Geo axes).
    /// - `u`: Horizontal (or eastward zonal) vector components.
    /// - `v`: Vertical (or northward meridional) vector components.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .quiver(&[-1.0, 0.0, 1.0], &[0.0, 0.0, 0.0], &[0.4, 0.8, 0.4], &[0.6, 0.2, -0.5])
    ///     .title("Velocity Field ($\\vec{v}$)");
    /// ```
    pub fn quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.quiver_with(x, y, u, v, &QuiverConfig::default())
    }

    /// Draw a 2D or geographic `quiver` arrow field with explicit [`QuiverConfig`].
    ///
    /// # Arguments
    /// - `x`: Arrow tail x-coordinates.
    /// - `y`: Arrow tail y-coordinates.
    /// - `u`: Horizontal vector components.
    /// - `v`: Vertical vector components.
    /// - `cfg`: Scale, head geometry, color, and linewidth [`QuiverConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QuiverConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = QuiverConfig::default();
    /// fig.axes(0).quiver_with(&[-1.0, 0.0, 1.0], &[0.0, 0.5, 1.0], &[0.5, 0.7, 0.3], &[0.3, -0.4, 0.6], &cfg);
    /// ```
    pub fn quiver_with(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &QuiverConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let default_col = cfg.color.unwrap_or_else(|| {
            let idx = self.spec().series.len();
            self.spec()
                .config
                .cycle
                .as_ref()
                .unwrap_or(&theme.cycle)
                .color_at(idx)
        });
        let lw = cfg.linewidth.unwrap_or(theme.line_width);
        let ax = self.spec_mut();
        let zo = cfg.zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Quiver {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            u: u.as_ref().to_vec(),
            v: v.as_ref().to_vec(),
            color: default_col,
            scale: cfg.scale,
            linewidth: lw,
            head_length: cfg.head_length,
            head_width: cfg.head_width,
            alpha: cfg.alpha,
            label: cfg.label.clone(),
            zorder: zo,
        });
        self
    }

    /// Draw WMO meteorological wind barbs (`barbs`) with default styling.
    ///
    /// On Geo axes, `(u, v)` vectors are automatically rotated into the projected map tangent
    /// frame and Southern Hemisphere stations (`lat < 0`) automatically flip feathers to the
    /// right of the wind per WMO convention.
    ///
    /// # Arguments
    /// - `x`: Station x-coordinates (or longitudes in degrees on Geo axes).
    /// - `y`: Station y-coordinates (or latitudes in degrees on Geo axes).
    /// - `u`: Eastward zonal wind components (knots).
    /// - `v`: Northward meridional wind components (knots).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .barbs(&[-10.0, 0.0, 10.0], &[45.0, 50.0, 55.0], &[15.0, 25.0, 35.0], &[5.0, -10.0, 12.0])
    ///     .title("Synoptic Wind Field");
    /// ```
    pub fn barbs(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.barbs_with(x, y, u, v, &BarbsConfig::default())
    }

    /// Draw WMO meteorological wind barbs with explicit [`BarbsConfig`] (custom increments,
    /// flip control, and speed/scalar color-mapping).
    ///
    /// # Arguments
    /// - `x`: Station x-coordinates (or longitudes).
    /// - `y`: Station y-coordinates (or latitudes).
    /// - `u`: Eastward zonal wind components.
    /// - `v`: Northward meridional wind components.
    /// - `cfg`: Staff length, WMO increments, flip policy, and colormap [`BarbsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BarbsConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = BarbsConfig::default();
    /// fig.axes(0).barbs_with(&[-5.0, 5.0], &[40.0, 48.0], &[20.0, 45.0], &[10.0, -15.0], &cfg);
    /// ```
    pub fn barbs_with(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &BarbsConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let default_col = cfg.color.unwrap_or(theme.axes_edgecolor);
        let lw = cfg.linewidth.unwrap_or(theme.line_width);
        let ax = self.spec_mut();
        let zo = cfg.zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Barbs {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            u: u.as_ref().to_vec(),
            v: v.as_ref().to_vec(),
            color: default_col,
            length_pt: cfg.length_pt,
            linewidth: lw,
            alpha: cfg.alpha,
            label: cfg.label.clone(),
            zorder: zo,
            increments: cfg.increments,
            flip_barb: cfg.flip_barb.clone(),
            c_values: cfg.c_values.clone(),
            colormap: cfg.colormap.clone(),
            vmin: cfg.vmin,
            vmax: cfg.vmax,
        });
        self
    }

    /// Draw continuous streamlines (`streamplot`) on Cartesian or Geo axes.
    ///
    /// On Geo axes, streamlines integrate pole-safely via spherical RK4 on the unit sphere
    /// with projected-space density spacing and seamless antimeridian/pole continuation.
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `u`: Row-major `nrows * ncols` horizontal velocity field.
    /// - `v`: Row-major `nrows * ncols` vertical velocity field.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x = [-2.0, -0.5, 0.5, 2.0];
    /// let y = [-2.0, -0.5, 0.5, 2.0];
    /// let mut u = Vec::with_capacity(16);
    /// let mut v = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         u.push(-yv);
    ///         v.push(xv);
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).streamplot(&x, &y, &u, &v, 4, 4);
    /// ```
    pub fn streamplot(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
    ) -> &mut Self {
        self.streamplot_with(x, y, u, v, nrows, ncols, &StreamPlotConfig::default())
    }

    /// Draw continuous streamlines with explicit [`StreamPlotConfig`] (density, speed color map,
    /// variable linewidth by speed or 2D field, arrowheads).
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `u`: Row-major `nrows * ncols` horizontal velocity field.
    /// - `v`: Row-major `nrows * ncols` vertical velocity field.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Density, speed colormap, variable width, and arrowhead [`StreamPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamPlotConfig, subplots};
    ///
    /// let x = [-1.5, 0.0, 1.5];
    /// let y = [-1.5, 0.0, 1.5];
    /// let u = [1.5, 1.5, 1.5, 0.0, 0.0, 0.0, -1.5, -1.5, -1.5];
    /// let v = [-1.5, 0.0, 1.5, -1.5, 0.0, 1.5, -1.5, 0.0, 1.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).streamplot_with(&x, &y, &u, &v, 3, 3, &StreamPlotConfig::default());
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn streamplot_with(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &StreamPlotConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let lw = cfg.linewidth.unwrap_or(theme.line_width);
        let col = match (cfg.color, cfg.colormap.as_ref()) {
            (Some(c), _) => Some(c),
            (None, Some(_)) => None,
            (None, None) => Some(
                self.spec()
                    .config
                    .cycle
                    .as_ref()
                    .unwrap_or(&theme.cycle)
                    .color_at(self.spec().series.len()),
            ),
        };
        let ax = self.spec_mut();
        let zo = cfg.zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::StreamPlot {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            u: u.as_ref().to_vec(),
            v: v.as_ref().to_vec(),
            nrows,
            ncols,
            density: cfg.density,
            density_y: None,
            color: col,
            colormap: cfg.colormap.clone(),
            linewidth: lw,
            arrow_size: cfg.arrow_size,
            alpha: cfg.alpha,
            label: cfg.label.clone(),
            zorder: zo,
            vmin: cfg.vmin,
            vmax: cfg.vmax,
            linewidth_range: cfg.linewidth_range,
            linewidth_field: cfg.linewidth_field.clone(),
        });
        self
    }

    /// Draw pole-safe spherical RK4 streamlines on a geographic map projection.
    ///
    /// If the axes is still Cartesian, switches it to `GeoProjection::PlateCarree` first.
    ///
    /// # Arguments
    /// - `lon`: 1D longitude grid in degrees (length `ncols`).
    /// - `lat`: 1D latitude grid in degrees (length `nrows`).
    /// - `u`: Row-major `nrows * ncols` eastward zonal velocity field.
    /// - `v`: Row-major `nrows * ncols` northward meridional velocity field.
    /// - `nrows`: Number of latitude rows.
    /// - `ncols`: Number of longitude columns.
    /// - `cfg`: Streamline density, colormap, and arrowhead [`StreamPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, StreamPlotConfig, subplots};
    ///
    /// let lon = [-120.0, 0.0, 120.0];
    /// let lat = [-45.0, 0.0, 45.0];
    /// let u = [12.0; 9];
    /// let v = [3.0; 9];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_streamplot(&lon, &lat, &u, &v, 3, 3, &StreamPlotConfig::default());
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn geo_streamplot(
        &mut self,
        lon: impl AsRef<[f64]>,
        lat: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &StreamPlotConfig,
    ) -> &mut Self {
        if !matches!(self.spec().projection, AxesProjection::Geo { .. }) {
            self.geo(GeoProjection::PlateCarree);
        }
        self.streamplot_with(lon, lat, u, v, nrows, ncols, cfg)
    }
}
