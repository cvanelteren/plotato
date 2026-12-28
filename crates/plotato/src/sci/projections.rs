#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    // ── Geographic Projections & Logicle Scales ──────────────────────────────

    /// Parse a built-in geographic projection by name (all 51 projections, e.g.
    /// `"spilhaus"`, `"healpix"`, `"natural_earth"`, `"wagner4"`, `"bonne"`, etc.)
    /// with optional `(center_lon, center_lat)` overrides and enable geo mode.
    ///
    /// # Arguments
    /// - `name`: Case-insensitive projection name (see [`builtin_geo_projections`]).
    /// - `center_lon`: Optional central meridian longitude in degrees.
    /// - `center_lat`: Optional center latitude in degrees within `[-90.0, 90.0]`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo_named("natural_earth", Some(10.0), None)
    ///     .unwrap()
    ///     .title("Global Natural Earth Projection");
    /// ```
    pub fn geo_named(
        &mut self,
        name: &str,
        center_lon: Option<f64>,
        center_lat: Option<f64>,
    ) -> Result<&mut Self, PlotatoError> {
        if let Some(clon) = center_lon
            && !clon.is_finite()
        {
            return Err(
                CoreError::InvalidSpec(format!("center_lon must be finite, got {clon}")).into(),
            );
        }
        if let Some(clat) = center_lat
            && (!clat.is_finite() || !(-90.0..=90.0).contains(&clat))
        {
            return Err(CoreError::InvalidSpec(format!(
                "center_lat must be finite in [-90, 90], got {clat}"
            ))
            .into());
        }
        let proj = GeoProjection::from_name(name, center_lon, center_lat).ok_or_else(|| {
            CoreError::InvalidSpec(format!("unknown geographic projection: {name}"))
        })?;
        self.geo(proj);
        if let Some(clon) = center_lon
            && let AxesProjection::Geo {
                center_lon: ref mut cl,
                ..
            } = self.spec_mut().projection
        {
            *cl = clon;
        }
        Ok(self)
    }

    /// Reproject a 2D geographic scalar raster (`nrows * ncols`, row-major) onto this
    /// axes' map projection (all 51 projections) via inverse-projection scanlines with
    /// transparent outside-limb/nodata masking.
    ///
    /// Returns the resolved `(vmin, vmax)` normalization bounds for colorbar binding.
    ///
    /// # Arguments
    /// - `values`: Row-major `nrows * ncols` scalar field values (`NaN` or `nodata` renders transparent).
    /// - `nrows`: Number of latitude rows in `values`.
    /// - `ncols`: Number of longitude columns in `values`.
    /// - `extent`: Geographic bounding box [`GeoRasterExtent`] of the input grid.
    /// - `cfg`: Reprojection interpolation, colormap, and output resolution [`GeoRasterConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoRasterConfig, GeoRasterExtent, subplots};
    ///
    /// let field: Vec<f64> = (0..18 * 36)
    ///     .map(|i| ((i / 36) as f64 * 0.2).cos() * ((i % 36) as f64 * 0.15).sin())
    ///     .collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo_named("robinson", None, None).unwrap()
    ///     .geo_raster(&field, 18, 36, GeoRasterExtent::global(), &GeoRasterConfig::default()).unwrap();
    /// ```
    pub fn geo_raster(
        &mut self,
        values: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        extent: GeoRasterExtent,
        cfg: &GeoRasterConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_geo_raster(
            self.spec_mut(),
            values.as_ref(),
            nrows,
            ncols,
            extent,
            cfg,
            &theme,
        )?)
    }

    /// Aggregate and shade a large 2D point cloud `(x, y)` (with optional `values`) onto a
    /// transparent-background RGBA raster layer using Plotato's pure-Rust Datashader engine.
    ///
    /// # Arguments
    /// - `x`: Horizontal point coordinates.
    /// - `y`: Vertical point coordinates matching `x.len()`.
    /// - `values`: Optional per-point scalar weights for mean/sum/min/max reductions.
    /// - `cfg`: Binning resolution, reduction, transfer function, and colormap [`DatashadeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DatashadeConfig, subplots};
    ///
    /// let x: Vec<f64> = (0..200).map(|i| (i as f64 * 0.11).sin()).collect();
    /// let y: Vec<f64> = (0..200).map(|i| (i as f64 * 0.17).cos()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).datashade(&x, &y, None, &DatashadeConfig::default()).unwrap();
    /// ```
    pub fn datashade(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        values: Option<&[f64]>,
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeResult, PlotatoError> {
        Ok(apply_datashade_points(
            self.spec,
            self.axes_id,
            x.as_ref(),
            y.as_ref(),
            values,
            cfg,
        )?)
    }

    /// Rasterize and shade large 2D polylines `(x, y)` (splitting on `NaN`/`Inf`) onto a
    /// transparent-background RGBA raster layer.
    ///
    /// # Arguments
    /// - `x`: Polyline x-coordinates with `f64::NAN` separating disconnected trajectories.
    /// - `y`: Polyline y-coordinates matching `x.len()`.
    /// - `values`: Optional per-vertex scalar weights for line aggregation.
    /// - `cfg`: Binning resolution, transfer function, and colormap [`DatashadeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DatashadeConfig, subplots};
    ///
    /// let x: Vec<f64> = (0..120).map(|i| i as f64 * 0.05).collect();
    /// let y: Vec<f64> = x.iter().map(|t| (2.5 * t).sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).datashade_lines(&x, &y, None, &DatashadeConfig::default()).unwrap();
    /// ```
    pub fn datashade_lines(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        values: Option<&[f64]>,
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeResult, PlotatoError> {
        Ok(apply_datashade_lines(
            self.spec,
            self.axes_id,
            x.as_ref(),
            y.as_ref(),
            values,
            cfg,
        )?)
    }

    /// Aggregate and shade a categorical 2D point cloud `(x, y, categories)` with per-category
    /// RGBA8 colors onto a transparent-background raster layer.
    ///
    /// # Arguments
    /// - `x`: Horizontal point coordinates.
    /// - `y`: Vertical point coordinates matching `x.len()`.
    /// - `categories`: Zero-based category indices into `colors` matching `x.len()`.
    /// - `colors`: Slice of RGBA8 `[r, g, b, a]` colors for each category.
    /// - `cfg`: Binning resolution and shading [`DatashadeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DatashadeConfig, subplots};
    ///
    /// let x: Vec<f64> = (0..100).map(|i| (i as f64 * 0.13).sin()).collect();
    /// let y: Vec<f64> = (0..100).map(|i| (i as f64 * 0.19).cos()).collect();
    /// let cats: Vec<u32> = (0..100).map(|i| (i % 2) as u32).collect();
    /// let colors = [[59, 130, 246, 255], [239, 68, 68, 255]];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).datashade_categorical(&x, &y, &cats, &colors, &DatashadeConfig::default()).unwrap();
    /// ```
    pub fn datashade_categorical(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        categories: impl AsRef<[u32]>,
        colors: &[[u8; 4]],
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeResult, PlotatoError> {
        Ok(apply_datashade_categorical(
            self.spec,
            self.axes_id,
            x.as_ref(),
            y.as_ref(),
            categories.as_ref(),
            colors,
            cfg,
        )?)
    }

    /// Set the x-axis to the default Parks-Moore-Roederer Logicle biexponential scale.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .logicle_x()
    ///     .xlabel("Fluorescence ($I$, a.u.)");
    /// ```
    pub fn logicle_x(&mut self) -> &mut Self {
        self.xscale(ScaleKind::logicle_default())
    }

    /// Set the y-axis to the default Parks-Moore-Roederer Logicle biexponential scale.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .logicle_y()
    ///     .ylabel("Fluorescence ($I$, a.u.)");
    /// ```
    pub fn logicle_y(&mut self) -> &mut Self {
        self.yscale(ScaleKind::logicle_default())
    }

    /// Set the x-axis to a parameterized Logicle biexponential scale `(t, w, m, a)`.
    ///
    /// # Arguments
    /// - `t`: Top of scale value (`> 0.0`, e.g. `262_144.0` for 18-bit cytometry data).
    /// - `w`: Linearization width in decades (`0.0 <= w < m`).
    /// - `m`: Total display width in asymptotic decades (`> 0.0`, typically `4.5`).
    /// - `a`: Additional negative display decades (`a >= -w`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .logicle_x_with(262_144.0, 0.5, 4.5, 0.0)
    ///     .unwrap()
    ///     .xlabel("CD4 Intensity ($I$, a.u.)");
    /// ```
    pub fn logicle_x_with(
        &mut self,
        t: f64,
        w: f64,
        m: f64,
        a: f64,
    ) -> Result<&mut Self, PlotatoError> {
        validate_logicle_params(t, w, m, a)?;
        self.xscale(ScaleKind::Logicle { t, w, m, a });
        Ok(self)
    }

    /// Set the y-axis to a parameterized Logicle biexponential scale `(t, w, m, a)`.
    ///
    /// # Arguments
    /// - `t`: Top of scale value (`> 0.0`, e.g. `262_144.0`).
    /// - `w`: Linearization width in decades (`0.0 <= w < m`).
    /// - `m`: Total display width in asymptotic decades (`> 0.0`).
    /// - `a`: Additional negative display decades (`a >= -w`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .logicle_y_with(262_144.0, 0.5, 4.5, 0.0)
    ///     .unwrap()
    ///     .ylabel("CD8 Intensity ($I$, a.u.)");
    /// ```
    pub fn logicle_y_with(
        &mut self,
        t: f64,
        w: f64,
        m: f64,
        a: f64,
    ) -> Result<&mut Self, PlotatoError> {
        validate_logicle_params(t, w, m, a)?;
        self.yscale(ScaleKind::Logicle { t, w, m, a });
        Ok(self)
    }

    // ── Scientific Projections ───────────────────────────────────────────────

    /// Configure an equal-area (Schmidt) or equal-angle (Wulff) stereonet grid.
    ///
    /// # Arguments
    /// - `cfg`: Stereonet net type, grid spacing, and styling [`StereonetConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StereonetConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = StereonetConfig::default();
    /// fig.axes(0).stereonet_grid(&cfg).title("Wulff Stereonet");
    /// ```
    pub fn stereonet_grid(&mut self, cfg: &StereonetConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Project geological planes `(strikes_deg, dips_deg)` onto a stereonet.
    ///
    /// # Arguments
    /// - `strikes_deg`: Right-hand-rule strike azimuths in degrees (`0..360`).
    /// - `dips_deg`: Plane dip angles from horizontal in degrees (`0..=90`).
    /// - `cfg`: Great-circle arc styling [`StereonetPlanesConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StereonetConfig, StereonetPlanesConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .stereonet_grid(&StereonetConfig::default())
    ///     .stereonet_planes(&[35.0, 148.0, 220.0], &[42.0, 61.0, 28.0], &StereonetPlanesConfig::default());
    /// ```
    pub fn stereonet_planes(
        &mut self,
        strikes_deg: impl AsRef<[f64]>,
        dips_deg: impl AsRef<[f64]>,
        cfg: &StereonetPlanesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_planes(
            self.spec_mut(),
            strikes_deg.as_ref(),
            dips_deg.as_ref(),
            cfg,
            &theme,
        );
        self
    }

    /// Project linear poles `(trends_deg, plunges_deg)` onto a stereonet.
    ///
    /// # Arguments
    /// - `trends_deg`: Lineation trend azimuths in degrees (`0..360`).
    /// - `plunges_deg`: Lineation plunge angles below horizontal in degrees (`0..=90`).
    /// - `cfg`: Marker styling [`StereonetPolesConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StereonetConfig, StereonetPolesConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .stereonet_grid(&StereonetConfig::default())
    ///     .stereonet_poles(&[125.0, 238.0, 310.0], &[48.0, 29.0, 62.0], &StereonetPolesConfig::default());
    /// ```
    pub fn stereonet_poles(
        &mut self,
        trends_deg: impl AsRef<[f64]>,
        plunges_deg: impl AsRef<[f64]>,
        cfg: &StereonetPolesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_poles(
            self.spec_mut(),
            trends_deg.as_ref(),
            plunges_deg.as_ref(),
            cfg,
            &theme,
        );
        self
    }

    /// Project poles normal to geological planes `(strikes_deg, dips_deg)` onto a stereonet.
    ///
    /// # Arguments
    /// - `strikes_deg`: Right-hand-rule strike azimuths in degrees.
    /// - `dips_deg`: Plane dip angles in degrees (`0..=90`).
    /// - `cfg`: Pole marker styling [`StereonetPolesConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StereonetConfig, StereonetPolesConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .stereonet_grid(&StereonetConfig::default())
    ///     .stereonet_plane_poles(&[35.0, 148.0], &[42.0, 61.0], &StereonetPolesConfig::default());
    /// ```
    pub fn stereonet_plane_poles(
        &mut self,
        strikes_deg: impl AsRef<[f64]>,
        dips_deg: impl AsRef<[f64]>,
        cfg: &StereonetPolesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_plane_poles(
            self.spec_mut(),
            strikes_deg.as_ref(),
            dips_deg.as_ref(),
            cfg,
            &theme,
        );
        self
    }

    /// Project a stereonet small circle around `(trend_deg, plunge_deg)` with half-angle.
    ///
    /// # Arguments
    /// - `trend_deg`: Cone-axis trend azimuth in degrees.
    /// - `plunge_deg`: Cone-axis plunge angle in degrees.
    /// - `half_angle_deg`: Angular radius (half-apex angle) of the small circle in degrees.
    /// - `cfg`: Curve styling [`StereonetPlanesConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StereonetConfig, StereonetPlanesConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .stereonet_grid(&StereonetConfig::default())
    ///     .stereonet_small_circle(110.0, 35.0, 20.0, &StereonetPlanesConfig::default());
    /// ```
    pub fn stereonet_small_circle(
        &mut self,
        trend_deg: f64,
        plunge_deg: f64,
        half_angle_deg: f64,
        cfg: &StereonetPlanesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_small_circle(
            self.spec_mut(),
            trend_deg,
            plunge_deg,
            half_angle_deg,
            cfg,
            &theme,
        );
        self
    }

    /// Draw a cubic EBSD Inverse Pole Figure (IPF) standard triangle `[001]-[101]-[111]`.
    ///
    /// # Arguments
    /// - `directions`: Slice of crystallographic direction vectors `[h, k, l]`.
    /// - `cfg`: IPF triangle frame and marker styling [`IpfTriangleConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{IpfTriangleConfig, subplots};
    ///
    /// let dirs = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.3, 0.5, 0.8]];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).ipf_triangle(&dirs, &IpfTriangleConfig::default());
    /// ```
    pub fn ipf_triangle(&mut self, directions: &[[f64; 3]], cfg: &IpfTriangleConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_ipf_triangle(self.spec_mut(), directions, cfg, &theme);
        self
    }

    /// Configure an RF/microwave Smith Chart grid.
    ///
    /// # Arguments
    /// - `cfg`: Resistance/reactance circle and VSWR styling [`SmithConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SmithConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = SmithConfig::default();
    /// fig.axes(0).smith_grid(&cfg).title("Normalized Impedance ($Z/Z_0$)");
    /// ```
    pub fn smith_grid(&mut self, cfg: &SmithConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_smith_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Plot complex impedance `(z_real, z_imag)` normalized by `z0` onto a Smith Chart.
    ///
    /// # Arguments
    /// - `z_real`: Real resistance component `R` in ohms.
    /// - `z_imag`: Imaginary reactance component `X` in ohms matching `z_real.len()`.
    /// - `z0`: Characteristic reference impedance in ohms (typically `50.0`).
    /// - `cfg`: Impedance trace and frequency-marker styling [`SmithImpedanceConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SmithConfig, SmithImpedanceConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .smith_grid(&SmithConfig::default())
    ///     .smith_impedance(&[22.0, 48.0, 74.0, 95.0], &[-32.0, -4.0, 18.0, 35.0], 50.0, &SmithImpedanceConfig::default())
    ///     .unwrap();
    /// ```
    pub fn smith_impedance(
        &mut self,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        z0: f64,
        cfg: &SmithImpedanceConfig,
    ) -> Result<Vec<[f64; 2]>, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_smith_impedance(
            self.spec_mut(),
            z_real.as_ref(),
            z_imag.as_ref(),
            z0,
            cfg,
            &theme,
        )?)
    }
}
