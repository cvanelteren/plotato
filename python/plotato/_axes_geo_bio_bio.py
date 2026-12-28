"""Bioinformatics, clinical cohort, structural biology, and cytometry methods for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike
from ._axes_helpers import Mappable

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioBioMixin(_MixinBase):
    """Bioinformatics, clinical cohort, structural biology, and cytometry methods for Plotato Axes."""

    def dotplot(
        self, pct_expressed: object, mean_expr: object, **kwargs: Any
    ) -> Mappable:
        r"""Plot a single-cell gene expression dot plot.

        Delegates to :func:`plotato.bio.dotplot` targeting this axes, mapping
        percentage of expressing cells to dot area and mean expression to dot color.

        Parameters
        ----------
        pct_expressed : 2D ndarray, 1D ndarray, pandas.DataFrame, or polars.DataFrame
            Percentage of expressing cells in ``[0, 100]`` with shape
            ``(n_groups, n_genes)`` (or flattened 1D array with explicit
            ``groups`` and ``genes``).
        mean_expr : 2D ndarray, 1D ndarray, pandas.DataFrame, or polars.DataFrame
            Mean expression matrix matching ``pct_expressed`` in shape, mapped to
            dot fill color.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.dotplot` (such as
            ``genes``, ``groups``, ``cmap``, ``colorbar``, ``cbar_label``,
            ``min_dot_size``, ``max_dot_size``, and axes formatting).

        Returns
        -------
        Mappable
            Color-mapped handle referencing the rendered dot matrix.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> groups = ["CD4 T", "CD8 T", "B cell", "Monocyte"]
        >>> genes = ["CD3D", "CD8A", "MS4A1", "LYZ", "HLA-DRA"]
        >>> pct = np.array([
        ...     [90, 10, 3, 5, 18],
        ...     [86, 84, 2, 4, 15],
        ...     [4, 2, 95, 6, 92],
        ...     [5, 3, 4, 94, 88],
        ... ], dtype=float)
        >>> expr = np.clip(pct / 35.0 + rng.normal(0.0, 0.12, size=pct.shape), 0.0, 3.0)
        >>> fig, ax = plt.subplots(figsize=(6.0, 3.4))
        >>> ax.dotplot(pct, expr, genes=genes, groups=groups, cmap="Magma", colorbar="r", title="PBMC Markers")
        >>> fig.save("ax_dotplot.svg")
        """
        from .bio import genomics as _genomics

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _genomics.dotplot(self, pct_expressed, mean_expr, **kwargs)

    def gene_track(self, exons: object, **kwargs: Any) -> Axes:
        """Plot a genomic exon/intron gene model with optional splice junctions and coverage.

        Delegates to :func:`plotato.bio.gene_track` targeting this axes, drawing
        CDS/UTR exon blocks, directional intron chevrons, RNA-seq read coverage,
        and Sashimi splice-junction arcs.

        Parameters
        ----------
        exons : sequence, 2D ndarray, pandas.DataFrame, or polars.DataFrame
            Exon coordinates as ``(start, end[, kind])`` tuples, dicts with
            ``start``/``end``/``kind``, a ``(N, >=2)`` array, or a DataFrame.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.gene_track` (such
            as ``strand``, ``junctions``, ``coverage``, ``gene_name``,
            ``exon_color``, ``utr_color``, and axes formatting).

        Returns
        -------
        Axes
            This axes with the transcript model and optional Sashimi layers added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> exons = [(1000, 1350, "utr"), (1350, 1950, "cds"), (2900, 3550, "cds"), (4500, 5100, "cds")]
        >>> junctions = [(1950, 2900, 72), (3550, 4500, 68), (1950, 4500, 18)]
        >>> pos = np.linspace(900, 5200, 200)
        >>> depth = np.where((pos >= 1350) & (pos <= 1950), 50.0, np.where((pos >= 2900) & (pos <= 3550), 42.0, 4.0))
        >>> fig, ax = plt.subplots(figsize=(7.0, 2.8))
        >>> ax.gene_track(
        ...     exons,
        ...     strand="+",
        ...     junctions=junctions,
        ...     coverage=(pos, depth),
        ...     gene_name="BRCA1-201",
        ...     xlabel="Genomic coordinate (bp)",
        ...     ylabel="Read depth (reads)",
        ... )
        >>> fig.save("ax_gene_track.svg")
        """
        from .bio import genomics as _genomics

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _genomics.gene_track(self, exons, **kwargs)

    def seqlogo(self, matrix: ArrayLike, **kwargs: Any) -> Axes:
        r"""Plot a DNA, RNA, or protein information-content sequence logo.

        Delegates to :func:`plotato.bio.seqlogo` targeting this axes, stacking
        vector residue glyphs scaled by Shannon information content in bits.

        Parameters
        ----------
        matrix : 2D ndarray, pandas.DataFrame, or polars.DataFrame
            Position frequency, probability, or count matrix of shape
            ``(n_positions, n_symbols)`` matching ``alphabet``.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.seqlogo` (such as
            ``alphabet``, ``start_position``, ``position_labels``,
            ``sample_size``, ``custom_colors``, and axes formatting).

        Returns
        -------
        Axes
            This axes with the sequence logo glyphs added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.array([
        ...     [0.05, 0.03, 0.02, 0.90],
        ...     [0.92, 0.03, 0.03, 0.02],
        ...     [0.04, 0.02, 0.02, 0.92],
        ...     [0.88, 0.02, 0.02, 0.08],
        ...     [0.60, 0.05, 0.05, 0.30],
        ...     [0.85, 0.05, 0.05, 0.05],
        ... ])
        >>> fig, ax = plt.subplots(figsize=(5.6, 2.5))
        >>> ax.seqlogo(
        ...     ppm,
        ...     alphabet="dna",
        ...     sample_size=100,
        ...     title="Core Promoter Motif",
        ...     xlabel="Motif position (bp)",
        ...     ylabel=r"Information content ($I$, bits)",
        ... )
        >>> fig.save("ax_seqlogo.svg")
        """
        from .bio import genomics as _genomics

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _genomics.seqlogo(self, matrix, **kwargs)

    def phylo_tree(self, newick: Any, **kwargs: Any) -> dict[str, tuple[float, float]]:
        """Render a phylogenetic tree from a Newick string or file.

        Delegates to :func:`plotato.bio.phylo_tree` targeting this axes, supporting
        rectangular phylograms, cladograms, and circular/fan layouts with clade
        highlights and bootstrap support annotations.

        Parameters
        ----------
        newick : str or os.PathLike
            Newick-formatted phylogenetic tree string or UTF-8 file path.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.phylo_tree` (such
            as ``layout``, ``ladderize``, ``use_branch_lengths``, ``highlights``,
            ``show_support``, ``align_tip_labels``, and ``show_scale_bar``).

        Returns
        -------
        dict of str to tuple of (float, float)
            Mapping from each tip label to its ``(x, y)`` coordinates on this axes.

        Examples
        --------
        >>> import plotato as plt
        >>> nwk = "(((Human:0.09,Chimp:0.10)99:0.14,Gorilla:0.22)96:0.20,(Mouse:0.32,Rat:0.28)95:0.18);"
        >>> highlights = [{"tips": ["Human", "Chimp", "Gorilla"], "color": "#0072B2", "label": "Primates"}]
        >>> fig, ax = plt.subplots(figsize=(6.0, 3.6))
        >>> coords = ax.phylo_tree(nwk, layout="rectangular", highlights=highlights, align_tip_labels=True)
        >>> fig.save("ax_phylo_tree.svg")
        """
        from .bio import phylogeny as _phylogeny

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _phylogeny.phylo_tree(self, newick, **kwargs)

    def waterfall(self, changes: object, **kwargs: Any) -> object:
        r"""Plot an oncology RECIST tumor-response waterfall chart.

        Delegates to :func:`plotato.bio.waterfall` targeting this axes, sorting
        patients by best percentage tumor change with RECIST 1.1 coloring and
        threshold guidelines.

        Parameters
        ----------
        changes : array-like of float, Mapping, DataFrame, or str
            Best percentage tumor diameter change per patient (1D array,
            ``{patient_id: pct}`` mapping, DataFrame, or column name in ``data``).
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.waterfall` (such as
            ``patient_ids``, ``categories``, ``data``, ``recist_lines``,
            ``pd_threshold``, ``pr_threshold``, ``colors``, and axes formatting).

        Returns
        -------
        WaterfallResult
            TypedDict summarizing ``sorted_indices``, RECIST counts, ``orr_pct``,
            and ``dcr_pct``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(10)
        >>> pct = np.clip(rng.normal(-16.0, 40.0, size=20), -100.0, 90.0)
        >>> pids = [f"PT-{i + 1:02d}" for i in range(20)]
        >>> fig, ax = plt.subplots(figsize=(6.6, 3.4))
        >>> res = ax.waterfall(
        ...     pct,
        ...     patient_ids=pids,
        ...     title="RECIST Best Target Lesion Response",
        ...     ylabel=r"Tumor change ($\Delta D$, %)",
        ... )
        >>> fig.save("ax_waterfall.svg")
        """
        from .bio import clinical as _clinical

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _clinical.waterfall(self, changes, **kwargs)

    def swimmer(self, durations: object, **kwargs: Any) -> object:
        """Plot a clinical patient-trajectory swimmer plot.

        Delegates to :func:`plotato.bio.swimmer` targeting this axes, drawing
        cohort-colored treatment duration bars, milestone event markers, and
        ongoing-therapy continuation arrows.

        Parameters
        ----------
        durations : array-like, sequence of SwimmerPatientDict, Mapping, DataFrame, or str
            Patient treatment durations (1D numeric array, list of patient dicts,
            ``{patient_id: duration}`` mapping, DataFrame, or column name in ``data``).
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.swimmer` (such as
            ``patient_ids``, ``events``, ``ongoing``, ``categories``, ``data``,
            ``time_unit``, ``colors``, and axes formatting).

        Returns
        -------
        SwimmerResult
            TypedDict containing ``sorted_indices``, ``cohorts``,
            ``ongoing_count``, and ``max_end_time``.

        Examples
        --------
        >>> import plotato as plt
        >>> records = [
        ...     {"patient_id": "PT-01", "duration": 20.5, "cohort": "Combo", "ongoing": True, "events": [(3.5, "PR"), (8.5, "CR")]},
        ...     {"patient_id": "PT-02", "duration": 14.0, "cohort": "Combo", "ongoing": True, "events": [(4.0, "PR")]},
        ...     {"patient_id": "PT-03", "duration": 10.5, "cohort": "Mono", "ongoing": False, "events": [(8.0, "PD")]},
        ...     {"patient_id": "PT-04", "duration": 16.5, "cohort": "Mono", "ongoing": True, "events": [(5.0, "PR")]},
        ... ]
        >>> fig, ax = plt.subplots(figsize=(6.4, 3.4))
        >>> ax.swimmer(records, time_unit="months", title="Treatment Duration Swimmer Plot", xlabel="Time ($t$, months)")
        >>> fig.save("ax_swimmer.svg")
        """
        from .bio import clinical as _clinical

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _clinical.swimmer(self, durations, **kwargs)

    def oncoprint(self, alterations: object, **kwargs: Any) -> object:
        """Plot a multi-layer genomic alteration OncoPrint matrix.

        Delegates to :func:`plotato.bio.oncoprint` targeting this axes, plotting
        layered copy-number and mutation glyphs with frequency sorting and
        mutual-exclusivity (memo) sample ordering.

        Parameters
        ----------
        alterations : 2D sequence, 2D ndarray, Mapping, or DataFrame
            Gene-by-sample alteration matrix where cells contain ``None``,
            alteration strings (``'missense'``, ``'truncating'``, ``'amp'``,
            ``'homdel'``), or lists of co-occurring alterations.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.oncoprint` (such as
            ``genes``, ``samples``, ``sort_genes_by_freq``, ``sort_samples_memo``,
            ``colors``, ``show_sample_labels``, and axes formatting).

        Returns
        -------
        OncoPrintResult
            TypedDict with ``gene_order``, ``sample_order``,
            ``gene_frequencies``, and ``altered_sample_fraction``.

        Examples
        --------
        >>> import plotato as plt
        >>> cohort = {
        ...     "TP53": ["missense", "truncating", ["missense", "homdel"], "missense", None, "truncating"],
        ...     "KRAS": ["missense", "missense", None, ["amp", "missense"], None, None],
        ...     "CDKN2A": ["homdel", None, "homdel", None, "truncating", None],
        ... }
        >>> fig, ax = plt.subplots(figsize=(6.8, 3.0))
        >>> ax.oncoprint(cohort, samples=[f"S{i + 1}" for i in range(6)], show_sample_labels=True, title="Driver Comutation")
        >>> fig.save("ax_oncoprint.svg")
        """
        from .bio import clinical as _clinical

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _clinical.oncoprint(self, alterations, **kwargs)

    def ramachandran(self, phi: ArrayLike, psi: object = None, **kwargs: Any) -> object:
        r"""Plot protein backbone torsion angles on a Ramachandran plot.

        Delegates to :func:`plotato.bio.ramachandran` targeting this axes,
        plotting ``(phi, psi)`` angles against favored and allowed structural
        basins and classifying conformational outliers.

        Parameters
        ----------
        phi : array-like of float, 2D ndarray, DataFrame, or str
            Backbone :math:`\phi` torsion angles in degrees, a ``(N, 2)``
            ``(phi, psi)`` array, a DataFrame with ``phi``/``psi`` columns, or
            a column name in ``data``.
        psi : array-like of float, str, or None, optional
            Backbone :math:`\psi` torsion angles in degrees aligned with ``phi``
            (or column name in ``data``); optional when ``phi`` supplies both.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.ramachandran` (such
            as ``labels``, ``data``, ``show_regions``, ``highlight_outliers``,
            ``point_alpha``, and axes formatting).

        Returns
        -------
        RamachandranResult
            TypedDict containing favored/allowed/outlier counts, percentages,
            and per-residue ``classifications``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(8)
        >>> phi = np.concatenate([rng.normal(-63.0, 10.0, 40), rng.normal(-122.0, 15.0, 30), np.array([115.0])])
        >>> psi = np.concatenate([rng.normal(-42.0, 10.0, 40), rng.normal(135.0, 15.0, 30), np.array([-135.0])])
        >>> fig, ax = plt.subplots(figsize=(4.8, 4.8))
        >>> ax.ramachandran(
        ...     phi,
        ...     psi,
        ...     title="Backbone Torsion Geometry",
        ...     xlabel=r"Torsion angle ($\phi$, deg)",
        ...     ylabel=r"Torsion angle ($\psi$, deg)",
        ... )
        >>> fig.save("ax_ramachandran.svg")
        """
        from .bio import clinical as _clinical

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _clinical.ramachandran(self, phi, psi=psi, **kwargs)

    def cytometry_gate(
        self, x: ArrayLike, y: ArrayLike, polygon: object, **kwargs: Any
    ) -> object:
        """Plot flow cytometry events with a polygon gate and inside/outside statistics.

        Delegates to :func:`plotato.bio.cytometry_gate` targeting this axes,
        performing exact Rust point-in-polygon gating with optional Logicle
        biexponential scaling and scatter or hexbin density rendering.

        Parameters
        ----------
        x : array-like of float or str
            Horizontal channel measurements (length ``N``) or column name in ``data``.
        y : array-like of float or str
            Vertical channel measurements (length ``N``) or column name in ``data``.
        polygon : 2D ndarray, sequence of (x, y) pairs, Mapping, or DataFrame
            Gate polygon vertices as shape ``(K, 2)``, list of ``(x, y)`` pairs,
            ``{'x': ..., 'y': ...}`` dict, or 2-column DataFrame.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.cytometry_gate`
            (such as ``data``, ``label``, ``logicle``, ``plot_mode``,
            ``show_counts``, and gate/event styling options).

        Returns
        -------
        CytometryGateResult
            TypedDict containing ``total_events``, ``gated_events``,
            ``gated_pct``, ``centroid``, and boolean ``inside_mask``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(29)
        >>> fsc = np.concatenate([rng.normal(240.0, 55.0, 300), rng.normal(520.0, 60.0, 400)])
        >>> ssc = np.concatenate([rng.normal(380.0, 70.0, 300), rng.normal(190.0, 38.0, 400)])
        >>> gate = [(380.0, 100.0), (670.0, 100.0), (670.0, 290.0), (380.0, 290.0)]
        >>> fig, ax = plt.subplots(figsize=(5.2, 4.2))
        >>> ax.cytometry_gate(
        ...     fsc,
        ...     ssc,
        ...     gate,
        ...     label="Lymphocytes",
        ...     show_counts=True,
        ...     xlabel="Forward scatter (FSC-A, a.u.)",
        ...     ylabel="Side scatter (SSC-A, a.u.)",
        ... )
        >>> fig.save("ax_cytometry_gate.svg")
        """
        from .bio import cytometry_circos as _cytometry_circos

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _cytometry_circos.cytometry_gate(self, x, y, polygon, **kwargs)
