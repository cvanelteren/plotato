use super::*;

impl<'a> AxesHandle<'a> {
    /// Draw a native parallel coordinates plot across `columns` and observation `rows`.
    ///
    /// # Arguments
    /// - `columns`: Feature axis names (`>= 2`).
    /// - `rows`: Slice of observation slices, each of length `columns.len()`.
    /// - `group_ids`: Per-row integer class index into `group_labels`.
    /// - `group_labels`: Class legend names.
    /// - `cfg`: Normalization, curve smoothness, and alpha [`ParallelCoordsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ParallelCoordsConfig, subplots};
    ///
    /// let r0 = [5.1, 3.5, 1.4];
    /// let r1 = [6.4, 3.2, 4.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).parallel_coords(&["Sepal L", "Sepal W", "Petal L"], &[&r0, &r1], &[0, 1], &["Setosa", "Versicolor"], &ParallelCoordsConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if fewer than 2 columns are provided or row/group lengths mismatch.
    /// Use [`AxesHandle::try_parallel_coords`] for fallible error handling.
    pub fn parallel_coords(
        &mut self,
        columns: &[&str],
        rows: &[&[f64]],
        group_ids: &[usize],
        group_labels: &[&str],
        cfg: &ParallelCoordsConfig,
    ) -> &mut Self {
        self.try_parallel_coords(columns, rows, group_ids, group_labels, cfg)
            .unwrap_or_else(|e| panic!("parallel_coords specification must be valid: {e}"))
    }

    /// Fallibly draw a native parallel coordinates plot on this subplot.
    ///
    /// # Arguments
    /// - `columns`: Feature axis names (`>= 2`).
    /// - `rows`: Slice of observation slices matching `columns.len()`.
    /// - `group_ids`: Per-row integer class indices.
    /// - `group_labels`: Legend names for each class.
    /// - `cfg`: Normalization and stroke [`ParallelCoordsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ParallelCoordsConfig, subplots};
    ///
    /// let r0 = [2.4, 8.1, 4.5];
    /// let r1 = [3.9, 6.2, 7.1];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_parallel_coords(&["F1", "F2", "F3"], &[&r0, &r1], &[0, 1], &["A", "B"], &ParallelCoordsConfig::default()).unwrap();
    /// ```
    pub fn try_parallel_coords(
        &mut self,
        columns: &[&str],
        rows: &[&[f64]],
        group_ids: &[usize],
        group_labels: &[&str],
        cfg: &ParallelCoordsConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_parallel_coords(
            self.spec_mut(),
            columns,
            rows,
            group_ids,
            group_labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a native radar / spider chart over `axes_labels` and named `series`.
    ///
    /// # Arguments
    /// - `axes_labels`: Spoke variable names (`>= 3`).
    /// - `series`: Slice of `(series_name, values)` pairs matching `axes_labels.len()`.
    /// - `cfg`: Radial range, grid rings, and fill opacity [`RadarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RadarConfig, subplots};
    ///
    /// let m1 = [0.92, 0.85, 0.78, 0.88];
    /// let m2 = [0.80, 0.91, 0.89, 0.75];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).radar(&["Speed", "Accuracy", "Recall", "Calibration"], &[("Model A", &m1), ("Model B", &m2)], &RadarConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if fewer than 3 axes are provided or any series length mismatches `axes_labels`.
    /// Use [`AxesHandle::try_radar`] for fallible error handling.
    pub fn radar(
        &mut self,
        axes_labels: &[&str],
        series: &[(&str, &[f64])],
        cfg: &RadarConfig,
    ) -> &mut Self {
        self.try_radar(axes_labels, series, cfg)
            .unwrap_or_else(|e| panic!("radar specification must be valid: {e}"))
    }

    /// Fallibly draw a native radar / spider chart on this subplot.
    ///
    /// # Arguments
    /// - `axes_labels`: Spoke variable names (`>= 3`).
    /// - `series`: Slice of `(series_name, values)` pairs.
    /// - `cfg`: Radial scale and styling [`RadarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RadarConfig, subplots};
    ///
    /// let vals = [0.82, 0.76, 0.91, 0.84];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_radar(&["A", "B", "C", "D"], &[("Run 1", &vals)], &RadarConfig::default()).unwrap();
    /// ```
    pub fn try_radar(
        &mut self,
        axes_labels: &[&str],
        series: &[(&str, &[f64])],
        cfg: &RadarConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_radar(self.spec_mut(), axes_labels, series, cfg, &theme)?;
        Ok(self)
    }

    /// Plot Strogatz-style equilibrium and bifurcation markers on this subplot.
    ///
    /// # Arguments
    /// - `points`: Slice of [`FixedPoint`] coordinates and stability classifications.
    /// - `cfg`: Marker size, outline width, and color [`FixedPointsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{FixedPoint, FixedPointsConfig, StabilityKind, subplots};
    ///
    /// let pts = [FixedPoint::new(0.0, 0.0, StabilityKind::Unstable), FixedPoint::new(1.0, 0.0, StabilityKind::Stable)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).fixed_points(&pts, &FixedPointsConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `cfg` has invalid parameters (e.g. non-positive `marker_size`).
    /// Use [`AxesHandle::try_fixed_points`] for fallible error handling.
    pub fn fixed_points(&mut self, points: &[FixedPoint], cfg: &FixedPointsConfig) -> &mut Self {
        self.try_fixed_points(points, cfg)
            .unwrap_or_else(|e| panic!("fixed_points specification must be valid: {e}"))
    }

    /// Fallibly plot Strogatz-style equilibrium and bifurcation markers on this subplot.
    ///
    /// # Arguments
    /// - `points`: Slice of [`FixedPoint`] equilibria.
    /// - `cfg`: Marker styling [`FixedPointsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{FixedPoint, FixedPointsConfig, StabilityKind, subplots};
    ///
    /// let pts = [FixedPoint::new(0.0, 0.0, StabilityKind::Saddle)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_fixed_points(&pts, &FixedPointsConfig::default()).unwrap();
    /// ```
    pub fn try_fixed_points(
        &mut self,
        points: &[FixedPoint],
        cfg: &FixedPointsConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_fixed_points(self.spec_mut(), points, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a bifurcation branch `(x, y)` partitioned by boolean `stable` flags into solid
    /// (stable) and dashed (unstable) segments with zero-gap transition midpoints.
    ///
    /// # Arguments
    /// - `x`: Control parameter values along the branch.
    /// - `y`: Equilibrium state values matching `x.len()`.
    /// - `stable`: Per-point stability booleans (`true` = solid stable, `false` = dashed unstable).
    /// - `cfg`: Linewidth, color, and legend [`BifurcationConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BifurcationConfig, subplots};
    ///
    /// let r = [-1.0, -0.5, 0.0, 0.5, 1.0];
    /// let eq = [0.0, 0.0, 0.0, 0.0, 0.0];
    /// let stable = [true, true, false, false, false];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bifurcation(&r, &eq, &stable, &BifurcationConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `x`, `y`, and `stable` lengths mismatch or `cfg.linewidth <= 0`.
    /// Use [`AxesHandle::try_bifurcation`] for fallible error handling.
    pub fn bifurcation(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        stable: impl AsRef<[bool]>,
        cfg: &BifurcationConfig,
    ) -> &mut Self {
        self.try_bifurcation(x, y, stable, cfg)
            .unwrap_or_else(|e| panic!("bifurcation specification must be valid: {e}"))
    }

    /// Fallibly plot a bifurcation branch on this subplot.
    ///
    /// # Arguments
    /// - `x`: Control parameter values.
    /// - `y`: Equilibrium state values matching `x.len()`.
    /// - `stable`: Per-point stability booleans matching `x.len()`.
    /// - `cfg`: Line styling [`BifurcationConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BifurcationConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = BifurcationConfig::default();
    /// fig.axes(0).try_bifurcation(&[-0.5, 0.0, 0.5], &[0.0, 0.0, 0.0], &[true, false, false], &cfg).unwrap();
    /// ```
    pub fn try_bifurcation(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        stable: impl AsRef<[bool]>,
        cfg: &BifurcationConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_bifurcation(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            stable.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot a phase-space trajectory `(x, y)` with normalized arc-length directional arrowheads.
    ///
    /// # Arguments
    /// - `x`: Horizontal state coordinates along the orbit.
    /// - `y`: Vertical state coordinates matching `x.len()`.
    /// - `cfg`: Arrow spacing, start/end markers, and styling [`TrajectoryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TrajectoryConfig, subplots};
    ///
    /// let t: Vec<f64> = (0..40).map(|i| i as f64 * 0.15).collect();
    /// let x: Vec<f64> = t.iter().map(|v| (-0.1 * v).exp() * v.cos()).collect();
    /// let y: Vec<f64> = t.iter().map(|v| (-0.1 * v).exp() * v.sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).trajectory(&x, &y, &TrajectoryConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `x` and `y` lengths mismatch or `cfg` has invalid numeric parameters.
    /// Use [`AxesHandle::try_trajectory`] for fallible error handling.
    pub fn trajectory(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        cfg: &TrajectoryConfig,
    ) -> &mut Self {
        self.try_trajectory(x, y, cfg)
            .unwrap_or_else(|e| panic!("trajectory specification must be valid: {e}"))
    }

    /// Fallibly plot a phase-space trajectory on this subplot.
    ///
    /// # Arguments
    /// - `x`: Horizontal state coordinates.
    /// - `y`: Vertical state coordinates matching `x.len()`.
    /// - `cfg`: Arrow spacing and styling [`TrajectoryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TrajectoryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TrajectoryConfig::default();
    /// fig.axes(0).try_trajectory(&[1.0, 0.7, 0.2, -0.3], &[0.0, 0.6, 0.8, 0.5], &cfg).unwrap();
    /// ```
    pub fn try_trajectory(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        cfg: &TrajectoryConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_trajectory(self.spec_mut(), x.as_ref(), y.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Attach a fixed-capacity ring-buffer streaming line to this subplot.
    ///
    /// Returns a bound [`StreamSeries`] that can be pushed to with zero steady-state allocations
    /// and synced back into the owning [`Figure`](crate::Figure) via
    /// [`Figure::sync_stream`](crate::Figure::sync_stream).
    ///
    /// # Arguments
    /// - `capacity`: Maximum number of buffered samples retained in the ring buffer.
    /// - `window`: Optional sliding x-axis window width in data units (`None` keeps all retained points).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let mut stream = fig.axes(0).stream_line(1024, Some(10.0)).unwrap();
    /// stream.push_batch(&[0.0, 0.2, 0.4], &[0.1, 0.5, 0.8]).unwrap();
    /// fig.sync_stream(&mut stream).unwrap();
    /// ```
    pub fn stream_line(
        &mut self,
        capacity: usize,
        window: Option<f64>,
    ) -> Result<StreamSeries, PlotatoError> {
        self.stream_line_with(StreamConfig::single(capacity, window))
    }

    /// Attach a ring-buffer streaming series configured by [`StreamConfig`] to this subplot.
    ///
    /// # Arguments
    /// - `config`: Full [`StreamConfig`] specifying capacity, sliding window, autoscale, and downsampling.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = StreamConfig::single(2048, Some(20.0)).with_label("Sensor A");
    /// let mut stream = fig.axes(0).stream_line_with(cfg).unwrap();
    /// stream.push(0.0, 1.25).unwrap();
    /// fig.sync_stream(&mut stream).unwrap();
    /// ```
    pub fn stream_line_with(&mut self, config: StreamConfig) -> Result<StreamSeries, PlotatoError> {
        let mut stream = StreamSeries::try_new(1, self.axes_id, config)?;
        stream.attach_to_spec(self.spec)?;
        Ok(stream)
    }
}
