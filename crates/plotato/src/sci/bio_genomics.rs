#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    /// Plot the intersection-size bar panel of an UpSet diagram.
    ///
    /// # Arguments
    /// - `data`: Precomputed [`UpSetData`] set intersections and totals.
    /// - `cfg`: Sorting, color, and label [`UpSetConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{UpSetConfig, UpSetData, subplots};
    ///
    /// fn draw_bars(data: &UpSetData) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).upset_bars(data, &UpSetConfig::default()).unwrap();
    /// }
    /// ```
    pub fn upset_bars(
        &mut self,
        data: &UpSetData,
        cfg: &UpSetConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_upset_bars(self.spec_mut(), data, cfg, &theme)?;
        Ok(self)
    }

    /// Plot the membership dot-matrix panel of an UpSet diagram.
    ///
    /// # Arguments
    /// - `data`: Precomputed [`UpSetData`] set intersections and totals.
    /// - `cfg`: Dot size, connector line, and striping [`UpSetConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{UpSetConfig, UpSetData, subplots};
    ///
    /// fn draw_matrix(data: &UpSetData) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).upset_matrix(data, &UpSetConfig::default()).unwrap();
    /// }
    /// ```
    pub fn upset_matrix(
        &mut self,
        data: &UpSetData,
        cfg: &UpSetConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_upset_matrix(self.spec_mut(), data, cfg, &theme)?;
        Ok(self)
    }

    /// Plot the horizontal per-set totals panel of an UpSet diagram.
    ///
    /// # Arguments
    /// - `data`: Precomputed [`UpSetData`] set intersections and totals.
    /// - `cfg`: Bar styling and orientation [`UpSetConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{UpSetConfig, UpSetData, subplots};
    ///
    /// fn draw_totals(data: &UpSetData) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).upset_set_sizes(data, &UpSetConfig::default()).unwrap();
    /// }
    /// ```
    pub fn upset_set_sizes(
        &mut self,
        data: &UpSetData,
        cfg: &UpSetConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_upset_set_sizes(self.spec_mut(), data, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a gene structure / Sashimi exon-intron track with optional RNA-seq coverage.
    ///
    /// # Arguments
    /// - `gene`: [`GeneModel`] describing exons, strand, and genomic coordinates.
    /// - `coverage`: Optional [`CoverageTrack`] signal plotted above the transcript model.
    /// - `junctions`: Slice of [`SpliceJunction`] arcs linking donor and acceptor exons.
    /// - `cfg`: Exon height, chevron, and coverage styling [`GeneTrackConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{GeneModel, GeneTrackConfig, subplots};
    ///
    /// fn draw_gene(gene: &GeneModel) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).gene_track(gene, None, &[], &GeneTrackConfig::default()).unwrap();
    /// }
    /// ```
    pub fn gene_track(
        &mut self,
        gene: &GeneModel,
        coverage: Option<&CoverageTrack>,
        junctions: &[SpliceJunction],
        cfg: &GeneTrackConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_gene_track(self.spec_mut(), gene, coverage, junctions, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a Shannon information-content sequence logo from a position weight matrix.
    ///
    /// # Arguments
    /// - `pwm`: Flattened position frequency/weight matrix (`n_positions * alphabet_size`).
    /// - `n_positions`: Number of motif columns along the horizontal axis.
    /// - `cfg`: Alphabet (DNA/RNA/Protein), small-sample correction, and coloring [`SeqLogoConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SeqLogoConfig, subplots};
    ///
    /// // 3-position DNA motif (A, C, G, T frequencies per column)
    /// let pwm = [0.85, 0.05, 0.05, 0.05, 0.05, 0.05, 0.85, 0.05, 0.05, 0.05, 0.05, 0.85];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).seqlogo(&pwm, 3, &SeqLogoConfig::default()).unwrap();
    /// ```
    pub fn seqlogo(
        &mut self,
        pwm: impl AsRef<[f64]>,
        n_positions: usize,
        cfg: &SeqLogoConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_seqlogo(self.spec_mut(), pwm.as_ref(), n_positions, cfg, &theme)?;
        Ok(self)
    }

    /// Render a phylogenetic tree (`Rectangular`, `Slanted`, or `Circular`) with optional clade highlights.
    ///
    /// # Arguments
    /// - `tree`: Parsed [`PhyloTree`] (e.g. from Newick format).
    /// - `cfg`: Layout geometry, branch-length, and clade-highlight [`PhyloConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{PhyloConfig, PhyloTree, subplots};
    ///
    /// let tree = PhyloTree::from_newick("((Human:0.12,Chimp:0.14):0.25,Mouse:0.42);").unwrap();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).phylo_tree(&tree, &PhyloConfig::default()).unwrap();
    /// ```
    pub fn phylo_tree(
        &mut self,
        tree: &PhyloTree,
        cfg: &PhyloConfig,
    ) -> Result<Vec<(String, f64, f64)>, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_phylo_tree(self.spec_mut(), tree, cfg, &theme)?)
    }

    /// Plot an oncology RECIST waterfall chart of best tumor-size change.
    ///
    /// # Arguments
    /// - `entries`: Slice of [`WaterfallEntry`] patient records with percent tumor change.
    /// - `cfg`: RECIST threshold lines (`-30%`, `+20%`) and color [`WaterfallConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{WaterfallConfig, WaterfallEntry, subplots};
    ///
    /// fn draw_waterfall(entries: &[WaterfallEntry]) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).waterfall(entries, &WaterfallConfig::default()).unwrap();
    /// }
    /// ```
    pub fn waterfall(
        &mut self,
        entries: &[WaterfallEntry],
        cfg: &WaterfallConfig,
    ) -> Result<WaterfallLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_waterfall(self.spec_mut(), entries, cfg, &theme)?)
    }

    /// Plot a clinical swimmer lane timeline with patient events and ongoing arrows.
    ///
    /// # Arguments
    /// - `patients`: Slice of [`SwimmerPatient`] treatment durations and milestone markers.
    /// - `cfg`: Sorting, lane spacing, and legend [`SwimmerConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{SwimmerConfig, SwimmerPatient, subplots};
    ///
    /// fn draw_swimmer(patients: &[SwimmerPatient]) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).swimmer(patients, &SwimmerConfig::default()).unwrap();
    /// }
    /// ```
    pub fn swimmer(
        &mut self,
        patients: &[SwimmerPatient],
        cfg: &SwimmerConfig,
    ) -> Result<SwimmerLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_swimmer(self.spec_mut(), patients, cfg, &theme)?)
    }

    /// Plot a genomic OncoPrint alteration matrix across genes and patient samples.
    ///
    /// # Arguments
    /// - `gene_names`: Row gene labels.
    /// - `sample_names`: Column sample identifiers.
    /// - `alterations`: Nested `[gene][sample]` lists of [`AlterationKind`] events.
    /// - `cfg`: Waterfall sorting and alteration palette [`OncoPrintConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{AlterationKind, OncoPrintConfig, subplots};
    ///
    /// let genes = ["TP53", "KRAS"];
    /// let samples = ["S1", "S2", "S3"];
    /// let alts = vec![
    ///     vec![vec![AlterationKind::Missense], vec![AlterationKind::Truncating], vec![]],
    ///     vec![vec![AlterationKind::Amplification], vec![], vec![AlterationKind::Missense]],
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).oncoprint(&genes, &samples, &alts, &OncoPrintConfig::default()).unwrap();
    /// ```
    pub fn oncoprint(
        &mut self,
        gene_names: &[&str],
        sample_names: &[&str],
        alterations: &[Vec<Vec<AlterationKind>>],
        cfg: &OncoPrintConfig,
    ) -> Result<OncoPrintLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_oncoprint(
            self.spec_mut(),
            gene_names,
            sample_names,
            alterations,
            cfg,
            &theme,
        )?)
    }

    /// Plot a protein backbone Ramachandran $(\phi, \psi)$ torsion-angle diagram.
    ///
    /// # Arguments
    /// - `residues`: Slice of [`RamachandranResidue`] backbone dihedral angles in degrees.
    /// - `cfg`: Favored/allowed contour and outlier labeling [`RamachandranConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{RamachandranConfig, RamachandranResidue, subplots};
    ///
    /// fn draw_rama(residues: &[RamachandranResidue]) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).ramachandran(residues, &RamachandranConfig::default()).unwrap();
    /// }
    /// ```
    pub fn ramachandran(
        &mut self,
        residues: &[RamachandranResidue],
        cfg: &RamachandranConfig,
    ) -> Result<RamachandranLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ramachandran(self.spec_mut(), residues, cfg, &theme)?)
    }

    /// Plot a circular Circos chromosome ideogram with tracks and synteny ribbons.
    ///
    /// # Arguments
    /// - `chromosomes`: Ordered [`ChromosomeSpec`] sectors around the ring.
    /// - `tracks`: Concentric data [`CircosTrackSpec`] rings inside the ideogram.
    /// - `ribbons`: Inter-chromosomal [`SyntenyRibbon`] chords linking genomic intervals.
    /// - `cfg`: Angular gap, label, and radius [`CircosConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{ChromosomeSpec, CircosConfig, subplots};
    ///
    /// fn draw_circos(chroms: &[ChromosomeSpec]) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).circos_ideogram(chroms, &[], &[], &CircosConfig::default()).unwrap();
    /// }
    /// ```
    pub fn circos_ideogram(
        &mut self,
        chromosomes: &[ChromosomeSpec],
        tracks: &[CircosTrackSpec],
        ribbons: &[SyntenyRibbon],
        cfg: &CircosConfig,
    ) -> Result<CircosLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_circos_ideogram(
            self.spec_mut(),
            chromosomes,
            tracks,
            ribbons,
            cfg,
            &theme,
        )?)
    }

    /// Plot flow cytometry events with a polygon gate and gated percentage badge.
    ///
    /// # Arguments
    /// - `x`: First fluorescence or scatter channel measurements.
    /// - `y`: Second fluorescence or scatter channel measurements matching `x.len()`.
    /// - `gate_polygon`: Closed vertex sequence `[[x, y], ...]` defining the selection gate.
    /// - `cfg`: Coloring, density, and percentage badge [`CytometryGateConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CytometryGateConfig, subplots};
    ///
    /// let fsc = [120.0, 250.0, 410.0, 480.0, 520.0, 190.0];
    /// let ssc = [80.0, 140.0, 310.0, 340.0, 360.0, 95.0];
    /// let gate = [[350.0, 260.0], [560.0, 260.0], [560.0, 400.0], [350.0, 400.0]];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).cytometry_gate(&fsc, &ssc, &gate, &CytometryGateConfig::default()).unwrap();
    /// ```
    pub fn cytometry_gate(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        gate_polygon: &[[f64; 2]],
        cfg: &CytometryGateConfig,
    ) -> Result<CytometryGateResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_cytometry_gate(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            gate_polygon,
            cfg,
            &theme,
        )?)
    }

    /// Place non-overlapping point labels on this axes using Plotato's deterministic
    /// bounding-box collision-avoidance solver, emitting positioned annotations and
    /// optional leader/callout arrows.
    ///
    /// When `obstacles` is `None` or empty, obstacle points are automatically collected
    /// from the scatter/line series attached to this axes.
    ///
    /// # Arguments
    /// - `labels`: Slice of [`LabelPlacementInput`] anchor positions and strings to deconflict.
    /// - `obstacles`: Optional explicit `(x, y)` obstacle points to repel labels from.
    /// - `cfg`: Repulsion iterations, padding, and leader-arrow [`LabelPlacementConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{LabelPlacementConfig, LabelPlacementInput, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .scatter(&[0.42, 0.44, 0.46], &[0.51, 0.52, 0.53], Some("Peaks"))
    ///     .adjust_text(
    ///         &[
    ///             LabelPlacementInput::new(0.42, 0.51, "TP53"),
    ///             LabelPlacementInput::new(0.44, 0.52, "MYC"),
    ///             LabelPlacementInput::new(0.46, 0.53, "EGFR"),
    ///         ],
    ///         None,
    ///         &LabelPlacementConfig::default(),
    ///     )
    ///     .unwrap();
    /// ```
    pub fn adjust_text(
        &mut self,
        labels: &[LabelPlacementInput],
        obstacles: Option<&[(f64, f64)]>,
        cfg: &LabelPlacementConfig,
    ) -> Result<Vec<PlacedLabel>, PlotatoError> {
        if labels.is_empty() {
            return Ok(Vec::new());
        }
        let obs_slice = obstacles.unwrap_or(&[]);
        let ax_id = self.axes_id;

        if let Ok(layout) = solve_layout(self.spec)
            && let Some((plot_box, x_bounds, y_bounds)) =
                find_axes_layout_geometry(&layout.axes, ax_id)
            && plot_box.width > 1.0
            && plot_box.height > 1.0
        {
            let ax = self.spec_mut();
            return Ok(apply_adjust_text_with_bounds(
                ax,
                labels,
                obs_slice,
                x_bounds,
                y_bounds,
                plot_box.width,
                plot_box.height,
                cfg,
            ));
        }

        let (fallback_w, fallback_h) = self
            .spec
            .size_in
            .map(|(w, h)| ((w * 72.0 * 0.78).max(72.0), (h * 72.0 * 0.75).max(72.0)))
            .unwrap_or((240.0, 180.0));
        let ax = self.spec_mut();
        Ok(apply_adjust_text(
            ax, labels, obs_slice, fallback_w, fallback_h, cfg,
        ))
    }
}
