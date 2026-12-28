#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    /// Plot a binary isothermal tie-line with lever-rule phase fraction brackets.
    ///
    /// # Arguments
    /// - `x_alpha`: Equilibrium composition of the $\alpha$ phase.
    /// - `x_beta`: Equilibrium composition of the $\beta$ phase.
    /// - `temperature`: Isothermal tie-line temperature.
    /// - `x0`: Overall bulk composition between `x_alpha` and `x_beta`.
    /// - `cfg`: Bracket and label styling [`TieLineConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TieLineConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TieLineConfig::default();
    /// fig.axes(0)
    ///     .tie_line(0.18, 0.82, 420.0, 0.44, &cfg)
    ///     .unwrap();
    /// ```
    pub fn tie_line(
        &mut self,
        x_alpha: f64,
        x_beta: f64,
        temperature: f64,
        x0: f64,
        cfg: &TieLineConfig,
    ) -> Result<LeverRuleResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_tie_line(
            self.spec_mut(),
            x_alpha,
            x_beta,
            temperature,
            x0,
            cfg,
            &theme,
        )?)
    }

    /// Plot a ternary tie-line in barycentric coordinates with lever-rule brackets.
    ///
    /// # Arguments
    /// - `alpha`: Barycentric `(t, l, r)` composition of the $\alpha$ phase endpoint.
    /// - `beta`: Barycentric `(t, l, r)` composition of the $\beta$ phase endpoint.
    /// - `overall`: Bulk barycentric `(t, l, r)` composition along the tie-line.
    /// - `cfg`: Bracket and label styling [`TieLineConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, TieLineConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .ternary_tie_line((0.2, 0.7, 0.1), (0.2, 0.1, 0.7), (0.2, 0.45, 0.35), &TieLineConfig::default())
    ///     .unwrap();
    /// ```
    pub fn ternary_tie_line(
        &mut self,
        alpha: (f64, f64, f64),
        beta: (f64, f64, f64),
        overall: (f64, f64, f64),
        cfg: &TieLineConfig,
    ) -> Result<LeverRuleResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ternary_tie_line(
            self.spec_mut(),
            alpha,
            beta,
            overall,
            cfg,
            &theme,
        )?)
    }

    /// Render a 2D skeletal chemical structure with CPK coloring and aromatic rings.
    ///
    /// # Arguments
    /// - `mol`: [`Molecule2D`] graph specifying atoms, coordinates, and bond orders.
    /// - `cfg`: Placement, bond-width, and CPK styling [`Molecule2DConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{Molecule2D, Molecule2DConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let mol = Molecule2D::benzene();
    /// fig.axes(0)
    ///     .molecule2d(&mol, &Molecule2DConfig::default())
    ///     .unwrap();
    /// ```
    pub fn molecule2d(
        &mut self,
        mol: &Molecule2D,
        cfg: &Molecule2DConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_molecule2d(self.spec_mut(), mol, cfg, &theme)?;
        Ok(self)
    }

    // ── Biosciences, Genomics, Clinical & Structural Biology ─────────────────

    /// Add pairwise statistical significance brackets (`*`, `**`, `p = ...`) with auto-stacking.
    ///
    /// # Arguments
    /// - `brackets`: Slice of [`StatBracket`] pairs defining compared positions and p-values or labels.
    /// - `cfg`: Bracket clearance, tick-drop, and typography [`StatBracketConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StatBracket, StatBracketConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .bar(&[0.0, 1.0], &[4.2, 7.8], Some("Expression"))
    ///     .stat_brackets(&[StatBracket::with_pvalue(0.0, 1.0, 0.003)], &StatBracketConfig::default());
    /// ```
    pub fn stat_brackets(
        &mut self,
        brackets: &[StatBracket],
        cfg: &StatBracketConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stat_brackets(self.spec_mut(), brackets, cfg, &theme);
        self
    }

    /// Render a hierarchical clustering dendrogram from a precomputed [`DendrogramLayout`].
    ///
    /// # Arguments
    /// - `layout`: Precomputed hierarchical linkage [`DendrogramLayout`].
    /// - `orientation`: Tree growth direction ([`DendrogramOrientation`]).
    /// - `color`: Optional hex or named branch color (`None` inherits theme foreground).
    /// - `linewidth`: Branch stroke width in typographic points.
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{DendrogramLayout, DendrogramOrientation, subplots};
    ///
    /// fn draw(layout: &DendrogramLayout) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).dendrogram(layout, DendrogramOrientation::Top, Some("#334155"), 1.0).unwrap();
    /// }
    /// ```
    pub fn dendrogram(
        &mut self,
        layout: &DendrogramLayout,
        orientation: DendrogramOrientation,
        color: Option<&str>,
        linewidth: f64,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        let parsed_color = parse_optional_color(self.spec(), color, &theme)?;
        apply_dendrogram(
            self.spec_mut(),
            layout,
            orientation,
            parsed_color,
            linewidth,
            &theme,
        );
        Ok(self)
    }

    /// Plot Kaplan-Meier survival curves with Greenwood log-log CIs, censor ticks, and log-rank test.
    ///
    /// # Arguments
    /// - `groups`: Slice of [`KmGroupInput`] cohorts containing event times and event indicators.
    /// - `cfg`: Confidence interval, censor tick, and log-rank [`KmConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{KmConfig, KmGroupInput, subplots};
    ///
    /// let cohorts = [
    ///     KmGroupInput::new("Control", vec![2.0, 4.5, 6.0, 8.5], vec![true, false, true, true]),
    ///     KmGroupInput::new("Treated", vec![3.5, 7.0, 10.0, 14.0], vec![true, false, false, true]),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).kaplan_meier(&cohorts, &KmConfig::default()).unwrap();
    /// ```
    pub fn kaplan_meier(
        &mut self,
        groups: &[KmGroupInput],
        cfg: &KmConfig,
    ) -> Result<KmSummary, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_kaplan_meier(self.spec_mut(), groups, cfg, &theme)?)
    }

    /// Populate a number-at-risk table aligned to evaluation times beneath a survival plot.
    ///
    /// # Arguments
    /// - `group_names`: Ordered cohort names displayed along the left margin.
    /// - `eval_times`: Time points matching the parent survival x-axis ticks.
    /// - `counts`: Per-group remaining at-risk counts aligned with `eval_times`.
    /// - `colors`: Cohort swatch colors matching the survival curves.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).risk_table(
    ///     &["Control".into(), "Treated".into()],
    ///     &[0.0, 6.0, 12.0],
    ///     &[vec![48, 31, 14], vec![50, 42, 29]],
    ///     &[Color::from_rgba8(59, 130, 246, 255), Color::from_rgba8(239, 68, 68, 255)],
    /// );
    /// ```
    pub fn risk_table(
        &mut self,
        group_names: &[String],
        eval_times: &[f64],
        counts: &[Vec<usize>],
        colors: &[Color],
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_risk_table(
            self.spec_mut(),
            group_names,
            eval_times,
            counts,
            colors,
            &theme,
        );
        self
    }

    /// Fit and plot 4-parameter logistic (4PL) Hill dose-response curves.
    ///
    /// # Arguments
    /// - `curves`: Slice of [`DoseCurveInput`] assays with concentrations and measured responses.
    /// - `cfg`: Fitting bounds, IC50/EC50 drop-line, and styling [`DoseResponseConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DoseCurveInput, DoseResponseConfig, subplots};
    ///
    /// let assay = DoseCurveInput::new(
    ///     "Compound A",
    ///     vec![1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
    ///     vec![99.0, 96.0, 82.0, 48.0, 15.0, 4.0],
    /// );
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).dose_response(&[assay], &DoseResponseConfig::default()).unwrap();
    /// ```
    pub fn dose_response(
        &mut self,
        curves: &[DoseCurveInput],
        cfg: &DoseResponseConfig,
    ) -> Result<Vec<HillFit>, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_dose_response(self.spec_mut(), curves, cfg, &theme)?)
    }

    /// Plot a GWAS Manhattan plot (`-log10(p)` across chromosomes).
    ///
    /// # Arguments
    /// - `chroms`: Chromosome label per variant (e.g. `"1"`, `"2"`, `"X"`).
    /// - `positions`: Base-pair positions along each chromosome matching `chroms.len()`.
    /// - `pvalues`: Association p-values in `(0, 1]` matching `chroms.len()`.
    /// - `labels`: Optional variant/gene names for annotating genome-wide hits.
    /// - `cfg`: Significance thresholds, palette, and labeling [`ManhattanConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ManhattanConfig, subplots};
    ///
    /// let chroms = ["1", "1", "2", "2", "3"];
    /// let pos = [1.2e6, 4.8e6, 2.1e6, 7.5e6, 3.0e6];
    /// let pvals = [0.24, 1.2e-9, 0.41, 4.5e-6, 0.18];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).manhattan(&chroms, &pos, &pvals, None, &ManhattanConfig::default()).unwrap();
    /// ```
    pub fn manhattan(
        &mut self,
        chroms: &[&str],
        positions: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &ManhattanConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_manhattan(
            self.spec_mut(),
            chroms,
            positions.as_ref(),
            pvalues.as_ref(),
            labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot a mirrored two-trait GWAS Miami plot.
    ///
    /// # Arguments
    /// - `chroms_top`: Chromosome labels for the upper trait.
    /// - `pos_top`: Base-pair positions for the upper trait.
    /// - `p_top`: Association p-values for the upper trait.
    /// - `labels_top`: Optional variant labels for the upper trait.
    /// - `chroms_bottom`: Chromosome labels for the lower mirrored trait.
    /// - `pos_bottom`: Base-pair positions for the lower trait.
    /// - `p_bottom`: Association p-values for the lower trait.
    /// - `labels_bottom`: Optional variant labels for the lower trait.
    /// - `cfg`: Thresholds, trait names, and palette [`MiamiConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{MiamiConfig, subplots};
    ///
    /// let ch = ["1", "1", "2", "2"];
    /// let pos = [1.0e6, 5.0e6, 2.0e6, 6.0e6];
    /// let p_a = [0.3, 2.0e-9, 0.5, 1.0e-5];
    /// let p_b = [0.4, 1.0e-4, 0.2, 5.0e-9];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .miami(&ch, &pos, &p_a, None, &ch, &pos, &p_b, None, &MiamiConfig::default())
    ///     .unwrap();
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn miami(
        &mut self,
        chroms_top: &[&str],
        pos_top: impl AsRef<[f64]>,
        p_top: impl AsRef<[f64]>,
        labels_top: Option<&[&str]>,
        chroms_bottom: &[&str],
        pos_bottom: impl AsRef<[f64]>,
        p_bottom: impl AsRef<[f64]>,
        labels_bottom: Option<&[&str]>,
        cfg: &MiamiConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_miami(
            self.spec_mut(),
            chroms_top,
            pos_top.as_ref(),
            p_top.as_ref(),
            labels_top,
            chroms_bottom,
            pos_bottom.as_ref(),
            p_bottom.as_ref(),
            labels_bottom,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot an scRNA-seq marker dot plot encoding percent expressed and mean expression.
    ///
    /// # Arguments
    /// - `groups`: Cell-type or cluster names along the rows.
    /// - `genes`: Marker gene names along the columns.
    /// - `pct_expressed`: Row-major `groups.len() * genes.len()` fraction/percent of cells expressing each gene.
    /// - `mean_expr`: Row-major `groups.len() * genes.len()` mean expression levels.
    /// - `cfg`: Colormap, dot scaling, and layout [`ScRnaDotPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScRnaDotPlotConfig, subplots};
    ///
    /// let groups = ["T-cell", "B-cell"];
    /// let genes = ["CD3D", "MS4A1", "NKG7"];
    /// let pct = [92.0, 4.0, 18.0, 3.0, 89.0, 5.0];
    /// let expr = [2.8, 0.1, 0.6, 0.1, 3.1, 0.2];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).scrna_dotplot(&groups, &genes, &pct, &expr, &ScRnaDotPlotConfig::default()).unwrap();
    /// ```
    pub fn scrna_dotplot(
        &mut self,
        groups: &[&str],
        genes: &[&str],
        pct_expressed: impl AsRef<[f64]>,
        mean_expr: impl AsRef<[f64]>,
        cfg: &ScRnaDotPlotConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_scrna_dotplot(
            self.spec_mut(),
            groups,
            genes,
            pct_expressed.as_ref(),
            mean_expr.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }
}
