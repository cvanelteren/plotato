use super::*;

impl<'a> AxesHandle<'a> {
    /// Draw a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`).
    ///
    /// # Arguments
    /// - `log2fc`: Log2 fold-change effect sizes per gene/feature.
    /// - `pvalues`: Statistical p-values in `(0, 1]` matching `log2fc.len()`.
    /// - `labels`: Optional gene/feature names for annotating significant hits.
    /// - `cfg`: Fold-change threshold, significance cutoff, and styling [`VolcanoConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{VolcanoConfig, subplots};
    ///
    /// let fc = [-2.6, -0.4, 0.2, 1.9, 3.1];
    /// let pv = [1.2e-7, 0.42, 0.65, 3.0e-4, 4.5e-9];
    /// let names = ["BRCA1", "ACTB", "GAPDH", "MYC", "TP53"];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).volcano(&fc, &pv, Some(&names), &VolcanoConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if inputs have mismatched lengths or invalid thresholds.
    /// Use [`AxesHandle::try_volcano`] for fallible error handling.
    pub fn volcano(
        &mut self,
        log2fc: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &VolcanoConfig,
    ) -> &mut Self {
        self.try_volcano(log2fc, pvalues, labels, cfg)
            .unwrap_or_else(|e| panic!("volcano specification must be valid: {e}"))
    }

    /// Fallibly draw a differential-expression volcano plot on this subplot.
    ///
    /// # Arguments
    /// - `log2fc`: Log2 fold-change effect sizes.
    /// - `pvalues`: Statistical p-values in `(0, 1]` matching `log2fc.len()`.
    /// - `labels`: Optional feature labels for top hits.
    /// - `cfg`: Threshold and styling [`VolcanoConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{VolcanoConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = VolcanoConfig::default();
    /// fig.axes(0).try_volcano(&[-2.2, 0.1, 2.8], &[1e-5, 0.7, 2e-8], None, &cfg).unwrap();
    /// ```
    pub fn try_volcano(
        &mut self,
        log2fc: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &VolcanoConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_volcano(
            self.spec_mut(),
            log2fc.as_ref(),
            pvalues.as_ref(),
            labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a meta-analysis / effect-size forest plot for `entries`.
    ///
    /// # Arguments
    /// - `entries`: Slice of [`ForestEntry`] study effect estimates and confidence intervals.
    /// - `cfg`: Null-effect line, diamond summary, and formatting [`ForestConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ForestConfig, ForestEntry, subplots};
    ///
    /// let studies = [
    ///     ForestEntry::new("Trial A", 0.72, 0.55, 0.94),
    ///     ForestEntry::new("Trial B", 0.81, 0.64, 1.02),
    ///     ForestEntry::new("Pooled", 0.76, 0.65, 0.89).summary(),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).forest(&studies, &ForestConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `entries` is empty or contains non-finite values.
    /// Use [`AxesHandle::try_forest`] for fallible error handling.
    pub fn forest(&mut self, entries: &[ForestEntry], cfg: &ForestConfig) -> &mut Self {
        self.try_forest(entries, cfg)
            .unwrap_or_else(|e| panic!("forest specification must be valid: {e}"))
    }

    /// Fallibly draw a meta-analysis forest plot on this subplot.
    ///
    /// # Arguments
    /// - `entries`: Slice of [`ForestEntry`] study effect estimates and intervals.
    /// - `cfg`: Null-effect reference and styling [`ForestConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ForestConfig, ForestEntry, subplots};
    ///
    /// let entries = [ForestEntry::new("Cohort 1", 1.25, 0.95, 1.62)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_forest(&entries, &ForestConfig::default()).unwrap();
    /// ```
    pub fn try_forest(
        &mut self,
        entries: &[ForestEntry],
        cfg: &ForestConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_forest(self.spec_mut(), entries, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a Normal Q-Q plot with quartile/OLS reference line and optional 95% confidence band.
    ///
    /// # Arguments
    /// - `samples`: Numeric sample observations (at least 2 finite values).
    /// - `cfg`: Reference-line method, confidence band, and marker [`QqPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QqPlotConfig, subplots};
    ///
    /// let residuals = [-1.42, -0.85, -0.31, 0.04, 0.29, 0.74, 1.38];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).qqplot(&residuals, &QqPlotConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if fewer than 2 finite samples are provided or `ci_level` is out of `(0, 1)`.
    /// Use [`AxesHandle::try_qqplot`] for fallible error handling.
    pub fn qqplot(&mut self, samples: impl AsRef<[f64]>, cfg: &QqPlotConfig) -> &mut Self {
        self.try_qqplot(samples, cfg)
            .unwrap_or_else(|e| panic!("qqplot specification must be valid: {e}"))
    }

    /// Fallibly draw a Normal Q-Q plot on this subplot.
    ///
    /// # Arguments
    /// - `samples`: Numeric sample observations.
    /// - `cfg`: Reference-line and confidence-band [`QqPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QqPlotConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = QqPlotConfig::default();
    /// fig.axes(0).try_qqplot(&[-1.2, -0.4, 0.1, 0.6, 1.3], &cfg).unwrap();
    /// ```
    pub fn try_qqplot(
        &mut self,
        samples: impl AsRef<[f64]>,
        cfg: &QqPlotConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_qqplot(self.spec_mut(), samples.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a Bland-Altman method-comparison plot (`(m1 + m2) / 2` vs `m1 - m2`).
    ///
    /// # Arguments
    /// - `m1`: Measurements from the first instrument or method.
    /// - `m2`: Paired measurements from the second method matching `m1.len()`.
    /// - `cfg`: Limits-of-agreement multiplier and annotation [`BlandAltmanConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BlandAltmanConfig, subplots};
    ///
    /// let m1 = [98.2, 104.5, 112.0, 118.4, 125.1];
    /// let m2 = [97.8, 105.1, 111.4, 119.2, 124.6];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bland_altman(&m1, &m2, &BlandAltmanConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `m1` and `m2` have mismatched lengths or fewer than 2 finite pairs.
    /// Use [`AxesHandle::try_bland_altman`] for fallible error handling.
    pub fn bland_altman(
        &mut self,
        m1: impl AsRef<[f64]>,
        m2: impl AsRef<[f64]>,
        cfg: &BlandAltmanConfig,
    ) -> &mut Self {
        self.try_bland_altman(m1, m2, cfg)
            .unwrap_or_else(|e| panic!("bland_altman specification must be valid: {e}"))
    }

    /// Fallibly draw a Bland-Altman method-comparison plot on this subplot.
    ///
    /// # Arguments
    /// - `m1`: Measurements from method 1.
    /// - `m2`: Paired measurements from method 2 matching `m1.len()`.
    /// - `cfg`: Agreement-limit and styling [`BlandAltmanConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BlandAltmanConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = BlandAltmanConfig::default();
    /// fig.axes(0).try_bland_altman(&[5.1, 6.2, 7.4, 8.3], &[5.0, 6.4, 7.2, 8.5], &cfg).unwrap();
    /// ```
    pub fn try_bland_altman(
        &mut self,
        m1: impl AsRef<[f64]>,
        m2: impl AsRef<[f64]>,
        cfg: &BlandAltmanConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_bland_altman(self.spec_mut(), m1.as_ref(), m2.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a native circular chord diagram from a row-major `n * n` flow matrix.
    ///
    /// # Arguments
    /// - `matrix`: Row-major `n * n` non-negative flow weights between sectors.
    /// - `n`: Number of sectors (matrix dimension).
    /// - `labels`: Sector labels of length `n`.
    /// - `cfg`: Angular gap, ribbon opacity, and palette [`ChordConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ChordConfig, subplots};
    ///
    /// let flows = [0.0, 18.0, 9.0, 12.0, 0.0, 14.0, 7.0, 11.0, 0.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).chord(&flows, 3, &["North", "Central", "South"], &ChordConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `matrix` length does not match `n * n`, contains negative entries, or `cfg` is invalid.
    /// Use [`AxesHandle::try_chord`] for fallible error handling.
    pub fn chord(
        &mut self,
        matrix: impl AsRef<[f64]>,
        n: usize,
        labels: &[&str],
        cfg: &ChordConfig,
    ) -> &mut Self {
        self.try_chord(matrix, n, labels, cfg)
            .unwrap_or_else(|e| panic!("chord specification must be valid: {e}"))
    }

    /// Fallibly draw a native circular chord diagram on this subplot.
    ///
    /// # Arguments
    /// - `matrix`: Row-major `n * n` non-negative flow matrix.
    /// - `n`: Number of sectors.
    /// - `labels`: Sector names of length `n`.
    /// - `cfg`: Layout and styling [`ChordConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ChordConfig, subplots};
    ///
    /// let flows = [0.0, 22.0, 8.0, 15.0, 0.0, 10.0, 5.0, 12.0, 0.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_chord(&flows, 3, &["A", "B", "C"], &ChordConfig::default()).unwrap();
    /// ```
    pub fn try_chord(
        &mut self,
        matrix: impl AsRef<[f64]>,
        n: usize,
        labels: &[&str],
        cfg: &ChordConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_chord(self.spec_mut(), matrix.as_ref(), n, labels, cfg, &theme)?;
        Ok(self)
    }
}
