"""Chemistry, electrochemistry, survival, and genomics GWAS methods for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioChemMixin(_MixinBase):
    """Chemistry, electrochemistry, survival, and genomics GWAS methods for Plotato Axes."""

    def energy_diagram(self, states_or_pathways: object, **kwargs: Any) -> Axes:
        """Draw a reaction coordinate energy-level diagram.

        Parameters
        ----------
        states_or_pathways : sequence of EnergyState, EnergyPathway, tuple, or Mapping
            Reaction intermediates and transition states specified as
            ``EnergyState`` / ``EnergyPathway`` objects, ``(label, energy)``
            tuples, or dictionaries describing one or more pathways.
        **kwargs : Any
            Connector, bracket, and styling keyword arguments forwarded to
            :func:`plotato.chem.energy_diagram`.

        Returns
        -------
        Axes
            This axes handle with rendered energy levels and connectors.

        Examples
        --------
        >>> import plotato as plt
        >>> states = [("Reactants", 0.0), ("TS1", 18.5), ("Intermediate", 6.2), ("Products", -9.4)]
        >>> fig, ax = plt.subplots(refwidth=4.0)
        >>> ax.energy_diagram(states, ylabel=r"Free Energy ($\\Delta G$, kcal/mol)")
        >>> ax.format(title="Reaction Coordinate Diagram")
        >>> assert "<svg" in fig.to_svg()
        """
        from .chem import energy as _energy

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _energy.energy_diagram(self, states_or_pathways, **kwargs)

    def spectrum(
        self, x: ArrayLike, y: ArrayLike, kind: str = "nmr", **kwargs: object
    ) -> object:
        """Plot a chemical spectrum dispatched by ``kind`` (NMR, IR, MS, or generic).

        Parameters
        ----------
        x : array-like of float
            Spectral abscissa array (chemical shift in ppm, wavenumber in
            cm^-1, m/z, or wavelength in nm depending on ``kind``).
        y : array-like of float
            Measured spectral intensity or transmittance array matching ``x``.
        kind : {'nmr', 'ir', 'ms', 'uvvis', 'raman', 'xrd', 'generic'}, default 'nmr'
            Spectroscopy modality selecting default axis orientation, labels,
            and specialized peak/band annotations.
        **kwargs : Any
            Modality-specific plotting keyword arguments forwarded to
            :func:`plotato.chem.spectrum`.

        Returns
        -------
        dict
            Modality-specific spectrum result dictionary containing axis metadata
            and detected/annotated features.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.linspace(0.5, 9.5, 400)
        >>> intensity = np.exp(-((ppm - 7.26) / 0.08) ** 2) + 0.7 * np.exp(-((ppm - 2.15) / 0.10) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.spectrum(ppm, intensity, kind="nmr")
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _spectroscopy.spectrum(self, x, y, kind=kind, **kwargs)

    def nmr_spectrum(self, ppm: object, intensity: ArrayLike, **kwargs: Any) -> Any:
        """Plot an NMR spectrum with chemical-shift axis, peaks, and integrals.

        Parameters
        ----------
        ppm : array-like of float
            1D chemical shift axis in parts per million (displayed inverted from
            high to low ppm by convention).
        intensity : array-like of float
            1D NMR resonance intensity values matching ``ppm``.
        **kwargs : Any
            Peak picking, multiplet, and integral options forwarded to
            :func:`plotato.chem.nmr_spectrum`.

        Returns
        -------
        NmrSpectrumResult
            Result dictionary summarizing detected peaks and rendered annotations.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.linspace(0.5, 8.5, 500)
        >>> spec = 1.0 * np.exp(-((ppm - 7.26) / 0.06) ** 2) + 0.6 * np.exp(-((ppm - 3.72) / 0.08) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.nmr_spectrum(ppm, spec, peaks=True)
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _spectroscopy.nmr_spectrum(self, ppm, intensity, **kwargs)

    def ir_spectrum(self, wavenumber: ArrayLike, signal: object, **kwargs: Any) -> Any:
        """Plot an IR spectrum with diagnostic functional-group bands.

        Parameters
        ----------
        wavenumber : array-like of float
            1D infrared wavenumber axis in cm^-1 (displayed inverted from
            4000 to 400 cm^-1 by convention).
        signal : array-like of float
            1D percent transmittance or absorbance values matching ``wavenumber``.
        **kwargs : Any
            Functional-group band shading and split-scale options forwarded to
            :func:`plotato.chem.ir_spectrum`.

        Returns
        -------
        IrSpectrumResult
            Result dictionary with peak positions and band annotations.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> wn = np.linspace(400.0, 4000.0, 500)
        >>> trans = 95.0 - 55.0 * np.exp(-((wn - 1715.0) / 35.0) ** 2) - 40.0 * np.exp(-((wn - 3350.0) / 140.0) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.ir_spectrum(wn, trans)
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _spectroscopy.ir_spectrum(self, wavenumber, signal, **kwargs)

    def ms_mirror(
        self,
        mz_top: object,
        int_top: object,
        mz_bot: object,
        int_bot: object,
        **kwargs: Any,
    ) -> Any:
        """Plot a head-to-tail mass spectrum mirror comparison with cosine similarity.

        Parameters
        ----------
        mz_top : array-like of float
            Mass-to-charge ``m/z`` values for the query (upper) spectrum.
        int_top : array-like of float
            Peak intensities for the query (upper) spectrum matching ``mz_top``.
        mz_bot : array-like of float
            Mass-to-charge ``m/z`` values for the reference (lower) spectrum.
        int_bot : array-like of float
            Peak intensities for the reference (lower) spectrum matching ``mz_bot``.
        **kwargs : Any
            Matching tolerance, neutral-loss annotation, and styling keyword
            arguments forwarded to :func:`plotato.chem.ms_mirror`.

        Returns
        -------
        MsMirrorResult
            Result dictionary containing cosine similarity and matched peak pairs.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> mz_q = np.array([77.0, 105.0, 122.0, 150.0, 195.0])
        >>> int_q = np.array([25.0, 100.0, 48.0, 32.0, 65.0])
        >>> mz_r = np.array([77.0, 105.0, 122.0, 162.0, 195.0])
        >>> int_r = np.array([28.0, 96.0, 52.0, 18.0, 61.0])
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.ms_mirror(mz_q, int_q, mz_r, int_r)
        >>> assert res["cosine_similarity"] > 0.8 and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _spectroscopy.ms_mirror(self, mz_top, int_top, mz_bot, int_bot, **kwargs)

    def cyclic_voltammetry(
        self, potential: ArrayLike, current: ArrayLike, **kwargs: Any
    ) -> object:
        """Plot a cyclic voltammogram with sweep arrows and peak annotations.

        Parameters
        ----------
        potential : array-like of float
            Applied electrode potential sequence ``E`` (in Volts) tracing the
            forward and reverse voltammetric sweep.
        current : array-like of float
            Measured Faradaic/capacitive current sequence ``I`` (in mA or uA)
            matching ``potential``.
        **kwargs : Any
            Convention (IUPAC/US), peak detection, and sweep-arrow options
            forwarded to :func:`plotato.chem.cyclic_voltammetry`.

        Returns
        -------
        CyclicVoltammetryResult
            Result dictionary with anodic/cathodic peak potentials and currents.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> s = np.linspace(0.0, 2.0 * np.pi, 180)
        >>> pot = 0.25 + 0.55 * np.sin(s)
        >>> cur = 0.8 * np.exp(-((pot - 0.32) / 0.10) ** 2) * (np.cos(s) >= 0) - 0.75 * np.exp(-((pot - 0.22) / 0.10) ** 2) * (np.cos(s) < 0)
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> res = ax.cyclic_voltammetry(pot, cur, convention="iupac")
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import electrochem as _electrochem

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _electrochem.cyclic_voltammetry(self, potential, current, **kwargs)

    def nyquist(self, z_real: object, z_imag: object = None, **kwargs: Any) -> object:
        """Plot an electrochemical impedance spectroscopy (EIS) Nyquist plot.

        Parameters
        ----------
        z_real : array-like of float or complex
            Real impedance component ``Z'`` in Ohms, or a 1D complex impedance
            array ``Z = Z' + j Z''`` when ``z_imag`` is omitted.
        z_imag : array-like of float or None, optional
            Imaginary impedance component ``Z''`` in Ohms (plotted as ``-Z''``
            on the vertical axis by EIS convention) matching ``z_real``.
        **kwargs : Any
            Randles fit, frequency callouts, and styling options forwarded to
            :func:`plotato.chem.nyquist`.

        Returns
        -------
        NyquistResult
            Result dictionary with fitted circuit parameters and frequency callouts.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freqs = np.logspace(4, -1, 60)
        >>> omega = 2.0 * np.pi * freqs
        >>> z = 12.0 + 85.0 / (1.0 + 1j * omega * 85.0 * 2.5e-5)
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> res = ax.nyquist(z.real, z.imag, freqs=freqs)
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import electrochem as _electrochem

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _electrochem.nyquist(self, z_real, z_imag=z_imag, **kwargs)

    def arrhenius(self, temp_k: object, rate_k: object, **kwargs: Any) -> object:
        """Plot an Arrhenius or Eyring kinetics fit with activation-energy badge.

        Parameters
        ----------
        temp_k : array-like of float
            Absolute reaction temperatures ``T`` in Kelvin (strictly positive).
        rate_k : array-like of float
            Measured positive rate constants ``k(T)`` matching ``temp_k``.
        **kwargs : Any
            Fit mode (``"arrhenius"`` or ``"eyring"``), units, and styling
            options forwarded to :func:`plotato.chem.arrhenius`.

        Returns
        -------
        ArrheniusResult
            Result dictionary containing activation energy ``Ea``, pre-exponential
            factor ``A``, and regression R^2.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> temps = np.array([290.0, 305.0, 320.0, 335.0, 350.0, 365.0])
        >>> rates = 1.4e9 * np.exp(-52000.0 / (8.314462618 * temps))
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> res = ax.arrhenius(temps, rates, mode="arrhenius")
        >>> assert res["r_squared"] > 0.99 and "<svg" in fig.to_svg()
        """
        from .chem import electrochem as _electrochem

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _electrochem.arrhenius(self, temp_k, rate_k, **kwargs)

    def tie_line(
        self, p1: object, p2: object, x0: object = None, **kwargs: Any
    ) -> dict[str, object]:
        """Draw a binary or ternary phase-diagram tie line with lever-rule fractions.

        Parameters
        ----------
        p1 : tuple of 2 or 3 floats
            Coexisting phase-1 endpoint coordinates ``(x1, y1)`` on a binary
            diagram or barycentric ``(t1, l1, r1)`` on a ternary simplex.
        p2 : tuple of 2 or 3 floats
            Coexisting phase-2 endpoint coordinates matching the dimensionality
            of ``p1``.
        x0 : float, tuple of floats, or None, optional
            Optional bulk composition point lying along the tie line used to
            compute and annotate lever-rule phase fractions.
        **kwargs : Any
            Line, endpoint-marker, and label styling options forwarded to
            :func:`plotato.chem.tie_line`.

        Returns
        -------
        dict
            Dictionary containing endpoints and computed lever-rule fractions.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> ax.plot([0.1, 0.25, 0.5, 0.75, 0.9], [310.0, 390.0, 440.0, 385.0, 305.0], color="#475569")
        >>> res = ax.tie_line((0.20, 365.0), (0.80, 365.0), x0=(0.44, 365.0))
        >>> ax.format(xlabel="Mole fraction ($x_B$)", ylabel="Temperature ($T$, K)")
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import phase_mol as _phase_mol

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _phase_mol.tie_line(self, p1, p2, x0=x0, **kwargs)

    def molecule2d(
        self, atoms_or_preset: object, bonds: object = None, **kwargs: Any
    ) -> object:
        """Render a 2D skeletal chemical structure on this axes or as an inset.

        Parameters
        ----------
        atoms_or_preset : str or sequence of tuple or Mapping
            Built-in preset molecule name (for example ``"benzene"``,
            ``"caffeine"``, ``"aspirin"``) or explicit atom coordinate records.
        bonds : sequence of tuple or None, optional
            Optional bond connectivity records ``(i, j, order)`` when supplying
            explicit atom coordinates instead of a preset name.
        **kwargs : Any
            Inset placement, scaling, and styling options forwarded to
            :func:`plotato.chem.molecule2d`.

        Returns
        -------
        Axes
            Axes handle hosting the rendered 2D molecular structure.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.molecule2d("caffeine")
        >>> ax.format(title="Caffeine 2D Skeletal Structure")
        >>> svg = fig.to_svg()
        >>> assert "<svg" in svg
        """
        from .chem import phase_mol as _phase_mol

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _phase_mol.molecule2d(self, atoms_or_preset, bonds=bonds, **kwargs)

    def stat_annotate(self, pairs: Any, **kwargs: Any) -> list[Any]:
        """Add publication-grade statistical significance brackets to this axes.

        Delegates to :func:`plotato.bio.stat_annotate` with this axes as the
        target, automatically stacking pairwise comparison brackets and computing
        Welch's t-test or Mann-Whitney U p-values in pure Rust.

        Parameters
        ----------
        pairs : sequence of tuple or Mapping
            Pairwise comparisons to annotate as ``(g1, g2)``,
            ``(g1, g2, pvalue_or_label[, y])``, or dicts with ``x1``/``x2``
            (or ``group1``/``group2``) keys.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.stat_annotate`
            (for example ``groups``, ``data``, ``x``, ``y``, ``hue``, ``test``,
            ``correction``, ``format``, ``hide_ns``, and styling options).

        Returns
        -------
        list of StatBracketResult
            Resolved bracket coordinates, p-values, and formatted text labels.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(27)
        >>> cohorts = {
        ...     "Vehicle": rng.normal(12.0, 2.0, size=24),
        ...     "Low Dose": rng.normal(15.2, 2.1, size=24),
        ...     "High Dose": rng.normal(19.5, 2.0, size=24),
        ... }
        >>> fig, ax = plt.subplots(figsize=(5.4, 3.8))
        >>> ax.boxplot(list(cohorts.values()), labels=list(cohorts.keys()))
        >>> ax.stat_annotate(
        ...     [("Vehicle", "Low Dose"), ("Vehicle", "High Dose")],
        ...     groups=cohorts,
        ...     correction="holm",
        ...     format="both",
        ... )
        >>> ax.format(title="Cytokine Response Comparison", ylabel=r"IL-6 ($c$, pg/mL)")
        >>> fig.save("ax_stat_annotate.svg")
        """
        from .bio import stat_brackets as _stat_brackets

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _stat_brackets.stat_annotate(self, pairs, **kwargs)

    def kaplan_meier(self, *args: Any, **kwargs: Any) -> object:
        """Plot Kaplan-Meier survival curves with Greenwood CI bands and log-rank test.

        Delegates to :func:`plotato.bio.kaplan_meier` targeting this axes,
        rendering step survival curves, right-censor ticks, confidence bands,
        median drop-lines, and an optional aligned number-at-risk panel.

        Parameters
        ----------
        *args : Any
            Positional survival inputs forwarded to :func:`plotato.bio.kaplan_meier`,
            such as ``(times, events[, group])``, a tabular DataFrame, or a
            pre-grouped cohort mapping/sequence.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.kaplan_meier`
            (such as ``groups``, ``data``, ``time``, ``event``, ``group``,
            ``risk_table``, ``ci``, ``logrank``, ``median``, and styling options).

        Returns
        -------
        KaplanMeierResult
            Result object holding ``fig``, ``ax``, ``risk_ax``, ``curves``,
            ``log_rank_chi2``, ``log_rank_pvalue``, and ``at_risk_counts``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> t_ctrl = rng.exponential(scale=13.0, size=50)
        >>> e_ctrl = rng.random(50) < 0.80
        >>> t_trt = rng.exponential(scale=25.0, size=50)
        >>> e_trt = rng.random(50) < 0.72
        >>> fig, ax = plt.subplots(figsize=(5.8, 4.0))
        >>> ax.kaplan_meier(
        ...     groups={"Control": (t_ctrl, e_ctrl), "Therapy": (t_trt, e_trt)},
        ...     risk_table=True,
        ...     title="Cohort Survival Curves",
        ...     xlabel="Follow-up time ($t$, months)",
        ...     ylabel="Survival probability ($S(t)$)",
        ... )
        >>> fig.save("ax_kaplan_meier.svg")
        """
        from .bio import survival_dose as _survival_dose

        return _survival_dose.kaplan_meier(self, *args, **kwargs)

    def dose_response(
        self,
        doses: ArrayLike | None = None,
        responses: ArrayLike | None = None,
        **kwargs: Any,
    ) -> object:
        r"""Plot 4-parameter logistic (Hill) dose-response curves on a log10 dose axis.

        Delegates to :func:`plotato.bio.dose_response` targeting this axes,
        fitting 4PL Hill curves in pure Rust and rendering smooth curves,
        replicate points, SD/SEM error bars, and IC50 drop-lines/badges.

        Parameters
        ----------
        doses : array-like of float, sequence, Mapping, str, or None, optional
            Strictly positive concentrations (1D array, per-curve list, column
            name in ``data``, or curve mapping/sequence when ``responses`` is ``None``).
        responses : array-like of float, 2D ndarray, sequence, str, or None, optional
            Measured responses aligned with ``doses`` (1D array, 2D multi-curve
            matrix, per-curve list, or column name in ``data``).
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.dose_response`
            (such as ``curves``, ``data``, ``group``, ``labels``, ``dose_unit``,
            ``show_ic50``, ``error_type``, and styling options).

        Returns
        -------
        DoseResponseResult
            Sequence-like container exposing ``fig``, ``ax``, ``fits``,
            ``ic50``, and ``ic50s``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(17)
        >>> conc = np.repeat(np.geomspace(1e-3, 1e2, 8), 3)
        >>> resp = 5.0 + 95.0 / (1.0 + (conc / 0.25) ** 1.35) + rng.normal(0.0, 2.5, conc.size)
        >>> fig, ax = plt.subplots(figsize=(5.4, 3.6))
        >>> res = ax.dose_response(
        ...     conc,
        ...     resp,
        ...     labels="Kinase Inhibitor",
        ...     dose_unit="uM",
        ...     title="4PL Potency Curve",
        ...     xlabel=r"Concentration ($c$, $\mu$M)",
        ...     ylabel="Relative viability (%)",
        ... )
        >>> fig.save("ax_dose_response.svg")
        """
        from .bio import survival_dose as _survival_dose

        return _survival_dose.dose_response(self, doses, responses, **kwargs)

    def manhattan(
        self, chroms: ArrayLike, positions: ArrayLike, pvalues: ArrayLike, **kwargs: Any
    ) -> Axes:
        r"""Plot a GWAS Manhattan plot across chromosomes.

        Delegates to :func:`plotato.bio.manhattan` targeting this axes, plotting
        ``-log10(p)`` association significance across chromosomes with alternating
        colors, threshold lines, and clumped lead-variant labels.

        Parameters
        ----------
        chroms : sequence of str or int, 1D ndarray, or str
            Chromosome identifiers per variant (length ``N``) or column name in ``data``.
        positions : array-like of float or str
            Base-pair coordinates per variant (length ``N``) or column name in ``data``.
        pvalues : array-like of float or str
            Two-sided GWAS p-values in ``(0, 1]`` (length ``N``) or column name in ``data``.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.manhattan` (such as
            ``labels``, ``data``, ``chrom_order``, ``genome_wide_p``,
            ``suggestive_p``, ``top_n_labels``, ``colors``, and axes formatting).

        Returns
        -------
        Axes
            This axes with the Manhattan plot layers added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> chroms = np.repeat([f"chr{i}" for i in range(1, 7)], 100)
        >>> pos = np.tile(np.linspace(1e5, 6e7, 100), 6)
        >>> pvals = rng.uniform(1e-4, 1.0, size=chroms.size)
        >>> pvals[145:149] = np.array([2e-9, 5e-12, 8e-10, 9e-9])
        >>> labels = [""] * chroms.size
        >>> labels[146] = "APOE"
        >>> fig, ax = plt.subplots(figsize=(7.2, 3.2))
        >>> ax.manhattan(
        ...     chroms,
        ...     pos,
        ...     pvals,
        ...     labels=labels,
        ...     title="GWAS Association Scan",
        ...     xlabel="Chromosome",
        ...     ylabel=r"Significance ($-\log_{10} p$)",
        ... )
        >>> fig.save("ax_manhattan.svg")
        """
        from .bio import genomics as _genomics

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _genomics.manhattan(self, chroms, positions, pvalues, **kwargs)

    def miami(
        self,
        chroms: ArrayLike,
        positions: ArrayLike,
        p_top: object,
        p_bottom: object,
        **kwargs: Any,
    ) -> Axes:
        r"""Plot a mirrored GWAS Miami plot comparing two traits across chromosomes.

        Delegates to :func:`plotato.bio.miami` targeting this axes, rendering
        ``+log10(1 / p_top)`` above and ``-log10(1 / p_bottom)`` below a shared
        chromosomal coordinate axis.

        Parameters
        ----------
        chroms : sequence of str or int, 1D ndarray, or str
            Chromosome identifiers for the upper trait (and lower trait unless
            ``chroms_bottom`` is provided), or a column name in ``data``.
        positions : array-like of float or str
            Base-pair coordinates for the upper trait (and lower trait unless
            ``positions_bottom`` is provided), or a column name in ``data``.
        p_top : array-like of float or str
            Association p-values in ``(0, 1]`` for the upper trait, or column name in ``data``.
        p_bottom : array-like of float or str
            Association p-values in ``(0, 1]`` for the lower trait, or column name in ``data``.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.miami` (such as
            ``labels_top``, ``labels_bottom``, ``top_label``, ``bottom_label``,
            ``data``, ``genome_wide_p``, and styling options).

        Returns
        -------
        Axes
            This axes with both mirrored Miami panels added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> chroms = np.repeat([f"chr{i}" for i in range(1, 6)], 90)
        >>> pos = np.tile(np.linspace(1e5, 5e7, 90), 5)
        >>> p_a = rng.uniform(1e-4, 1.0, size=chroms.size)
        >>> p_b = rng.uniform(1e-4, 1.0, size=chroms.size)
        >>> p_a[120:123] = np.array([1e-11, 3e-10, 4e-9])
        >>> p_b[310:313] = np.array([2e-10, 6e-12, 8e-9])
        >>> fig, ax = plt.subplots(figsize=(7.2, 4.0))
        >>> ax.miami(
        ...     chroms,
        ...     pos,
        ...     p_a,
        ...     p_b,
        ...     top_label="Trait A",
        ...     bottom_label="Trait B",
        ...     title="Two-Trait Mirrored GWAS",
        ...     ylabel=r"Signed significance ($\pm\log_{10} p$)",
        ... )
        >>> fig.save("ax_miami.svg")
        """
        from .bio import genomics as _genomics

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _genomics.miami(self, chroms, positions, p_top, p_bottom, **kwargs)
