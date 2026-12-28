#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    /// Configure a Skew-T Log-P atmospheric sounding diagram background grid.
    ///
    /// # Arguments
    /// - `cfg`: Isotherm, adiabat, and pressure-range [`SkewTConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SkewTConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = SkewTConfig::default();
    /// fig.axes(0).skewt_grid(&cfg).title("Atmospheric Sounding");
    /// ```
    pub fn skewt_grid(&mut self, cfg: &SkewTConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_skewt_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Plot an atmospheric Skew-T Log-P sounding `(pressure_hpa, temp_c, dewpoint_c)`.
    ///
    /// # Arguments
    /// - `pressure_hpa`: Atmospheric pressure levels in hectopascals (hPa).
    /// - `temp_c`: Ambient air temperature profile in degrees Celsius.
    /// - `dewpoint_c`: Optional dewpoint temperature profile in degrees Celsius.
    /// - `cfg`: Sounding trace, parcel-profile, and CAPE/CIN shading [`SkewTSoundingConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SkewTConfig, SkewTSoundingConfig, subplots};
    ///
    /// let p = [1000.0, 850.0, 700.0, 500.0, 300.0];
    /// let t = [24.0, 14.5, 4.2, -14.0, -42.0];
    /// let td = [19.0, 11.0, -1.5, -24.0, -52.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .skewt_grid(&SkewTConfig::default())
    ///     .skewt_sounding(&p, &t, Some(&td), &SkewTSoundingConfig::default())
    ///     .unwrap();
    /// ```
    pub fn skewt_sounding(
        &mut self,
        pressure_hpa: impl AsRef<[f64]>,
        temp_c: impl AsRef<[f64]>,
        dewpoint_c: Option<&[f64]>,
        cfg: &SkewTSoundingConfig,
    ) -> Result<SkewTSoundingSummary, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_skewt_sounding(
            self.spec_mut(),
            pressure_hpa.as_ref(),
            temp_c.as_ref(),
            dewpoint_c,
            cfg,
            &theme,
        )?)
    }

    /// Configure a Poincare hyperbolic disk background grid and optional `{p, q}` tiling.
    ///
    /// # Arguments
    /// - `cfg`: Unit-disk boundary, horocycle, and hyperbolic tiling [`PoincareConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{PoincareConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = PoincareConfig::default();
    /// fig.axes(0).poincare_grid(&cfg).title("Hyperbolic Disk ($\\mathbb{D}^2$)");
    /// ```
    pub fn poincare_grid(&mut self, cfg: &PoincareConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_poincare_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Plot hyperbolic geodesic arcs between point pairs in the Poincare unit disk.
    ///
    /// # Arguments
    /// - `edges`: Slice of endpoint coordinate pairs `([x1, y1], [x2, y2])` strictly inside the unit disk.
    /// - `cfg`: Geodesic stroke styling [`PoincareGeodesicConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{PoincareConfig, PoincareGeodesicConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .poincare_grid(&PoincareConfig::default())
    ///     .poincare_geodesics(&[([-0.45, 0.1], [0.42, 0.35])], &PoincareGeodesicConfig::default());
    /// ```
    pub fn poincare_geodesics(
        &mut self,
        edges: &[([f64; 2], [f64; 2])],
        cfg: &PoincareGeodesicConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_poincare_geodesics(self.spec_mut(), edges, cfg, &theme);
        self
    }

    /// Plot nodes and labels in the Poincare unit disk.
    ///
    /// # Arguments
    /// - `nodes`: Slice of `[x, y]` node coordinates strictly inside the unit disk.
    /// - `labels`: Slice of display labels aligned with `nodes` (or empty to omit labels).
    /// - `cfg`: Node marker and label styling [`PoincareNodesConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{PoincareConfig, PoincareNodesConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .poincare_grid(&PoincareConfig::default())
    ///     .poincare_nodes(&[[-0.35, 0.15], [0.4, -0.2]], &["Root".into(), "Leaf".into()], &PoincareNodesConfig::default());
    /// ```
    pub fn poincare_nodes(
        &mut self,
        nodes: &[[f64; 2]],
        labels: &[String],
        cfg: &PoincareNodesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_poincare_nodes(self.spec_mut(), nodes, labels, cfg, &theme);
        self
    }

    /// Configure a 3D projected quaternary tetrahedron composition frame.
    ///
    /// # Arguments
    /// - `cfg`: Vertex labels, projection angles, and edge styling [`QuaternaryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QuaternaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = QuaternaryConfig::default();
    /// fig.axes(0).quaternary_frame(&cfg).title("Quaternary Alloy Composition");
    /// ```
    pub fn quaternary_frame(&mut self, cfg: &QuaternaryConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_quaternary_frame(self.spec_mut(), cfg, &theme);
        self
    }

    /// Depth-sorted 3D scatter inside a quaternary composition tetrahedron.
    ///
    /// # Arguments
    /// - `a`: First component fraction or weight array.
    /// - `b`: Second component fraction or weight array.
    /// - `c`: Third component fraction or weight array.
    /// - `d`: Fourth component fraction or weight array matching `a.len()`.
    /// - `cfg`: Depth-shading and marker [`QuaternaryScatterConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QuaternaryConfig, QuaternaryScatterConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .quaternary_frame(&QuaternaryConfig::default())
    ///     .quaternary_scatter(&[0.4, 0.25], &[0.3, 0.25], &[0.2, 0.25], &[0.1, 0.25], &QuaternaryScatterConfig::default())
    ///     .unwrap();
    /// ```
    pub fn quaternary_scatter(
        &mut self,
        a: impl AsRef<[f64]>,
        b: impl AsRef<[f64]>,
        c: impl AsRef<[f64]>,
        d: impl AsRef<[f64]>,
        cfg: &QuaternaryScatterConfig,
    ) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_quaternary_scatter(
            self.spec_mut(),
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            d.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Projected 3D path inside a quaternary composition tetrahedron.
    ///
    /// # Arguments
    /// - `a`: First component coordinates along the path.
    /// - `b`: Second component coordinates along the path.
    /// - `c`: Third component coordinates along the path.
    /// - `d`: Fourth component coordinates along the path.
    /// - `cfg`: Line styling and projection [`QuaternaryLineConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QuaternaryConfig, QuaternaryLineConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .quaternary_frame(&QuaternaryConfig::default())
    ///     .quaternary_line(&[0.7, 0.4, 0.1], &[0.1, 0.2, 0.3], &[0.1, 0.2, 0.3], &[0.1, 0.2, 0.3], &QuaternaryLineConfig::default())
    ///     .unwrap();
    /// ```
    pub fn quaternary_line(
        &mut self,
        a: impl AsRef<[f64]>,
        b: impl AsRef<[f64]>,
        c: impl AsRef<[f64]>,
        d: impl AsRef<[f64]>,
        cfg: &QuaternaryLineConfig,
    ) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_quaternary_line(
            self.spec_mut(),
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            d.as_ref(),
            cfg,
            &theme,
        )?)
    }

    // ── Chemistry & Spectroscopy ─────────────────────────────────────────────

    /// Plot a reaction coordinate / Jablonski energy-level diagram.
    ///
    /// # Arguments
    /// - `pathways`: Slice of [`EnergyPathway`] sequences specifying stationary states and energies.
    /// - `cfg`: Connector style, units, and bracket configuration [`EnergyDiagramConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{EnergyDiagramConfig, EnergyPathway, EnergyState, subplots};
    ///
    /// let path = EnergyPathway::new(vec![
    ///     EnergyState::new("R", 0.0),
    ///     EnergyState::new("TS1", 14.2),
    ///     EnergyState::new("P", -8.5),
    /// ]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).energy_diagram(&[path], &EnergyDiagramConfig::default()).unwrap();
    /// ```
    pub fn energy_diagram(
        &mut self,
        pathways: &[EnergyPathway],
        cfg: &EnergyDiagramConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_energy_diagram(self.spec_mut(), pathways, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a 1D NMR spectrum with chemical-shift inversion, peak picking, and integral curves.
    ///
    /// # Arguments
    /// - `ppm`: Chemical shift axis ($\delta$) in parts per million (ppm).
    /// - `intensity`: Spectral signal intensity matching `ppm.len()`.
    /// - `cfg`: Peak picking, integration, and solvent suppression [`NmrSpectrumConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{NmrSpectrumConfig, subplots};
    ///
    /// let ppm: Vec<f64> = (0..120).map(|i| i as f64 * 0.1).collect();
    /// let inten: Vec<f64> = ppm.iter().map(|&p| (-(p - 7.26).powi(2) / 0.03).exp()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).nmr_spectrum(&ppm, &inten, &NmrSpectrumConfig::default()).unwrap();
    /// ```
    pub fn nmr_spectrum(
        &mut self,
        ppm: impl AsRef<[f64]>,
        intensity: impl AsRef<[f64]>,
        cfg: &NmrSpectrumConfig,
    ) -> Result<NmrSpectrumResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_nmr_spectrum(
            self.spec_mut(),
            ppm.as_ref(),
            intensity.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an infrared spectrum with functional-group shading and band callouts.
    ///
    /// # Arguments
    /// - `wavenumber_cm1`: Wavenumber axis ($\tilde{\nu}$) in reciprocal centimeters ($\mathrm{cm}^{-1}$).
    /// - `response`: Transmittance (%) or absorbance intensity matching `wavenumber_cm1.len()`.
    /// - `cfg`: Functional-group band shading and mode [`IrSpectrumConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{IrSpectrumConfig, subplots};
    ///
    /// let wn: Vec<f64> = (0..100).map(|i| 500.0 + i as f64 * 35.0).collect();
    /// let tr: Vec<f64> = wn.iter().map(|&w| 95.0 - 65.0 * (-((w - 1715.0) / 40.0).powi(2)).exp()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).ir_spectrum(&wn, &tr, &IrSpectrumConfig::default()).unwrap();
    /// ```
    pub fn ir_spectrum(
        &mut self,
        wavenumber_cm1: impl AsRef<[f64]>,
        response: impl AsRef<[f64]>,
        cfg: &IrSpectrumConfig,
    ) -> Result<IrSpectrumResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ir_spectrum(
            self.spec_mut(),
            wavenumber_cm1.as_ref(),
            response.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot a head-to-tail mass-spectrometry mirror plot with cosine similarity.
    ///
    /// # Arguments
    /// - `query_mz`: Query spectrum mass-to-charge ratios ($m/z$).
    /// - `query_int`: Query peak intensities matching `query_mz.len()`.
    /// - `ref_mz`: Reference library mass-to-charge ratios ($m/z$).
    /// - `ref_int`: Reference peak intensities matching `ref_mz.len()`.
    /// - `cfg`: Tolerance, matching, and annotation [`MsMirrorConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{MsMirrorConfig, subplots};
    ///
    /// let q_mz = [77.0, 105.0, 122.0, 150.0];
    /// let q_i = [45.0, 100.0, 62.0, 28.0];
    /// let r_mz = [77.0, 105.0, 122.0, 150.0];
    /// let r_i = [40.0, 98.0, 65.0, 24.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).ms_mirror(&q_mz, &q_i, &r_mz, &r_i, &MsMirrorConfig::default()).unwrap();
    /// ```
    pub fn ms_mirror(
        &mut self,
        query_mz: impl AsRef<[f64]>,
        query_int: impl AsRef<[f64]>,
        ref_mz: impl AsRef<[f64]>,
        ref_int: impl AsRef<[f64]>,
        cfg: &MsMirrorConfig,
    ) -> Result<MsMirrorResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ms_mirror(
            self.spec_mut(),
            query_mz.as_ref(),
            query_int.as_ref(),
            ref_mz.as_ref(),
            ref_int.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot a cyclic voltammogram (`I` vs `E`) with Randles/IUPAC peak detection.
    ///
    /// # Arguments
    /// - `potential`: Applied electrode potential ($E$) sweep array in volts.
    /// - `current`: Measured Faradaic current ($I$) matching `potential.len()`.
    /// - `cfg`: Convention (IUPAC/US), peak-finder, and scan-direction [`CyclicVoltammetryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CyclicVoltammetryConfig, subplots};
    ///
    /// let e = [-0.4, -0.1, 0.2, 0.4, 0.2, -0.1, -0.4];
    /// let i = [-0.8, 0.6, 5.2, 1.9, -3.4, -1.8, -1.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).cyclic_voltammetry(&e, &i, &CyclicVoltammetryConfig::default()).unwrap();
    /// ```
    pub fn cyclic_voltammetry(
        &mut self,
        potential: impl AsRef<[f64]>,
        current: impl AsRef<[f64]>,
        cfg: &CyclicVoltammetryConfig,
    ) -> Result<CyclicVoltammetryResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_cyclic_voltammetry(
            self.spec_mut(),
            potential.as_ref(),
            current.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an EIS Nyquist impedance curve (`-Z''` vs `Z'`) with optional Randles semicircle fit.
    ///
    /// # Arguments
    /// - `z_real`: Real impedance component ($Z'$) in ohms.
    /// - `z_imag`: Imaginary impedance component ($Z''$) in ohms matching `z_real.len()`.
    /// - `frequencies`: Optional excitation frequencies ($f$, Hz) for decade callout markers.
    /// - `cfg`: Semicircle fit and callout [`NyquistConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{NyquistConfig, subplots};
    ///
    /// let zr = [12.0, 20.0, 35.0, 52.0, 62.0];
    /// let zi = [-4.0, -18.0, -24.0, -17.0, -3.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).nyquist(&zr, &zi, None, &NyquistConfig::default()).unwrap();
    /// ```
    pub fn nyquist(
        &mut self,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        frequencies: Option<&[f64]>,
        cfg: &NyquistConfig,
    ) -> Result<NyquistResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_nyquist(
            self.spec_mut(),
            z_real.as_ref(),
            z_imag.as_ref(),
            frequencies,
            cfg,
            &theme,
        )?)
    }

    /// Plot EIS Bode magnitude (`|Z|` vs frequency).
    ///
    /// # Arguments
    /// - `frequencies`: Excitation frequencies ($f$) in Hz.
    /// - `z_real`: Real impedance component ($Z'$) in ohms.
    /// - `z_imag`: Imaginary impedance component ($Z''$) in ohms.
    /// - `cfg`: Frequency scaling and styling [`BodeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BodeConfig, subplots};
    ///
    /// let freq = [0.1, 1.0, 10.0, 100.0, 1000.0];
    /// let zr = [62.0, 52.0, 35.0, 20.0, 12.0];
    /// let zi = [-3.0, -17.0, -24.0, -18.0, -4.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bode_magnitude(&freq, &zr, &zi, &BodeConfig::default()).unwrap();
    /// ```
    pub fn bode_magnitude(
        &mut self,
        frequencies: impl AsRef<[f64]>,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        cfg: &BodeConfig,
    ) -> Result<BodeMagnitudeResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_bode_magnitude(
            self.spec_mut(),
            frequencies.as_ref(),
            z_real.as_ref(),
            z_imag.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot EIS Bode phase angle (`phase` vs frequency).
    ///
    /// # Arguments
    /// - `frequencies`: Excitation frequencies ($f$) in Hz.
    /// - `z_real`: Real impedance component ($Z'$) in ohms.
    /// - `z_imag`: Imaginary impedance component ($Z''$) in ohms.
    /// - `cfg`: Frequency scaling and styling [`BodeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BodeConfig, subplots};
    ///
    /// let freq = [0.1, 1.0, 10.0, 100.0, 1000.0];
    /// let zr = [62.0, 52.0, 35.0, 20.0, 12.0];
    /// let zi = [-3.0, -17.0, -24.0, -18.0, -4.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bode_phase(&freq, &zr, &zi, &BodeConfig::default()).unwrap();
    /// ```
    pub fn bode_phase(
        &mut self,
        frequencies: impl AsRef<[f64]>,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        cfg: &BodeConfig,
    ) -> Result<BodePhaseResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_bode_phase(
            self.spec_mut(),
            frequencies.as_ref(),
            z_real.as_ref(),
            z_imag.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an Arrhenius or Eyring kinetics regression with activation energy extraction.
    ///
    /// # Arguments
    /// - `temperatures_k`: Absolute temperatures ($T$) in Kelvin.
    /// - `rate_constants`: Measured positive reaction rate constants ($k$) matching `temperatures_k.len()`.
    /// - `cfg`: Mode (Arrhenius/Eyring), confidence band, and top Celsius axis [`ArrheniusConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ArrheniusConfig, subplots};
    ///
    /// let temp_k = [290.0, 305.0, 320.0, 335.0, 350.0];
    /// let rate_k = [0.014, 0.048, 0.155, 0.460, 1.240];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).arrhenius(&temp_k, &rate_k, &ArrheniusConfig::default()).unwrap();
    /// ```
    pub fn arrhenius(
        &mut self,
        temperatures_k: impl AsRef<[f64]>,
        rate_constants: impl AsRef<[f64]>,
        cfg: &ArrheniusConfig,
    ) -> Result<ArrheniusResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_arrhenius(
            self.spec_mut(),
            temperatures_k.as_ref(),
            rate_constants.as_ref(),
            cfg,
            &theme,
        )?)
    }
}
