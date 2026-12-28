"""1D NMR and IR spectroscopy plotting helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from .._typing import ArrayLike, DataContainer, DataKeyOrArray

import numpy as np

from ._common import (
    normalize_color_str as _normalize_color,
)
from ._common import (
    unwrap_axes as _resolve_axes,
)
from ._spectroscopy_common import (
    ColorSpec,
    IrBandInput,
    IrSpectrumResult,
    IrSplitScaleInput,
    NmrIntegralInput,
    NmrMultipletInput,
    NmrSpectrumResult,
    _extract_pair,
    _normalize_ir_regions,
    _normalize_nmr_integrals,
    _normalize_nmr_multiplets,
    _normalize_split_scale,
    _opt_float,
    _resolve_peaks_arg,
    _sync_invert_x,
)

if TYPE_CHECKING:
    from ..axes import Axes


def nmr_spectrum(
    ax: Axes,
    ppm: Any,
    intensity: DataKeyOrArray,
    *,
    data: ArrayLike | DataContainer | None = None,
    peaks: bool | int = True,
    integrals: Sequence[NmrIntegralInput] | Any | None = None,
    multiplets: Sequence[NmrMultipletInput] | Any | None = None,
    color: ColorSpec | None = None,
    linewidth: float = 1.1,
    invert_x: bool = True,
    peak_prominence: float | None = None,
    peak_min_distance_ppm: float | None = None,
    max_peaks: int = 12,
    peak_label_decimals: int = 2,
    peak_label_fontsize: float = 7.5,
    peak_color: ColorSpec | None = None,
    integral_reference_area: float | None = None,
    integral_color: ColorSpec | None = None,
    integral_linewidth: float = 1.2,
    integral_y_offset_frac: float = 0.08,
    integral_height_frac: float = 0.30,
    multiplet_color: ColorSpec | None = None,
    multiplet_linewidth: float = 0.9,
    show_baseline: bool = True,
    label: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zorder: int | None = None,
) -> NmrSpectrumResult:
    r"""Plot a 1D NMR spectrum with inverted chemical shift, peaks, integrals, and multiplets.

    Renders a nuclear magnetic resonance spectrum (1H, 13C, 19F, 31P, etc.) via
    Plotato's native Rust spectroscopy primitive with IUPAC downfield-to-upfield
    chemical-shift orientation (high ppm on the left, low ppm on the right),
    automatic peak picking, cumulative integral step curves, and J-coupling
    multiplet splitting trees.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to draw the NMR spectrum onto.
    ppm : array-like or str
        1D chemical shift coordinates in parts per million (ppm). Accepts a
        NumPy array, Python sequence, pandas/Polars Series, or a column name
        string resolved against ``data``.
    intensity : array-like or str
        1D spectral intensity values matching the length of ``ppm`` (arbitrary
        units). Accepts a NumPy array, Python sequence, Series, or a column
        name string resolved against ``data``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas DataFrame, Polars DataFrame,
        PyArrow Table, or column dict) used when ``ppm`` or ``intensity`` are
        passed as string column names.
    peaks : bool or int, default True
        Controls automatic peak picking and chemical-shift annotation. Pass
        ``True`` to pick up to ``max_peaks`` peaks, ``False`` to disable peak
        picking, or a non-negative ``int`` to set the exact maximum number of
        picked peaks.
    integrals : sequence, Mapping, DataFrame, or None, optional
        Integration windows for cumulative step curves. Accepts a sequence of
        ``(lo_ppm, hi_ppm)`` or ``(lo_ppm, hi_ppm, label)`` tuples, a single
        or sequence of dicts with keys ``'lo_ppm'``/``'lo'``/``'start_ppm'``,
        ``'hi_ppm'``/``'hi'``/``'end_ppm'``, and optional ``'label'``/``'name'``,
        or a pandas/Polars DataFrame with those columns.
    multiplets : sequence, Mapping, DataFrame, or None, optional
        J-coupling multiplet tree annotations drawn above peaks. Accepts a
        sequence of ``(center_ppm, couplings_hz[, spectrometer_mhz[, label]])``
        tuples, dicts with keys ``'center_ppm'``/``'ppm'``/``'delta'``,
        ``'couplings_hz'``/``'j_hz'``/``'J'`` (float or sequence of floats in
        Hz), optional ``'spectrometer_mhz'`` (default ``400.0`` MHz), and
        optional ``'label'``, or a DataFrame with those columns.
    color : str or tuple of float, optional
        Trace line color as a hex string, named CSS color, or RGB/RGBA tuple
        with channels in ``[0, 1]``. Defaults to the active palette cycle.
    linewidth : float, default 1.1
        Spectrum trace stroke width in points.
    invert_x : bool, default True
        When ``True``, orient the chemical-shift axis downfield-to-upfield
        (decreasing ppm left-to-right) per IUPAC NMR convention.
    peak_prominence : float, optional
        Minimum prominence threshold (in intensity units) for automatic peak
        detection. When ``None``, an adaptive fraction of the signal dynamic
        range is used.
    peak_min_distance_ppm : float, optional
        Minimum separation in ppm between adjacent automatically picked peaks.
    max_peaks : int, default 12
        Maximum number of peaks to annotate when ``peaks=True``.
    peak_label_decimals : int, default 2
        Number of decimal places for chemical-shift peak labels (use ``2`` for
        1H NMR and ``1`` for 13C NMR).
    peak_label_fontsize : float, default 7.5
        Font size in points for peak chemical-shift annotations.
    peak_color : str or tuple of float, optional
        Color for peak tick leaders and shift labels. Defaults to ``color``.
    integral_reference_area : float, optional
        Raw integral area corresponding to 1.0 normalized proton/nucleus. When
        ``None``, areas are normalized relative to the smallest integrated
        region.
    integral_color : str or tuple of float, optional
        Stroke and label color for cumulative integral curves.
    integral_linewidth : float, default 1.2
        Line width in points for cumulative integral curves.
    integral_y_offset_frac : float, default 0.08
        Vertical baseline offset of integral step curves as a fraction of the
        spectral intensity range.
    integral_height_frac : float, default 0.30
        Maximum vertical span of integral curves as a fraction of the spectral
        intensity range.
    multiplet_color : str or tuple of float, optional
        Color for J-coupling splitting tree brackets and labels.
    multiplet_linewidth : float, default 0.9
        Line width in points for multiplet splitting tree branches.
    show_baseline : bool, default True
        Whether to draw a subtle horizontal zero-intensity baseline guide.
    label : str, optional
        Legend label for this spectrum trace.
    xlabel : str, optional
        Custom x-axis label. Defaults to ``"Chemical shift ($\\delta$, ppm)"``.
    ylabel : str, optional
        Custom y-axis label. Defaults to ``"Intensity (arb. units)"``.
    zorder : int, optional
        Drawing order for the spectrum trace and overlays.

    Returns
    -------
    NmrSpectrumResult
        TypedDict containing ``'peak_indices'``, ``'peak_label_ppm'``, and
        ``'integrals'`` (list of ``(lo_ppm, hi_ppm, raw_area, relative_area)``
        tuples).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import nmr_spectrum
    >>> ppm = np.linspace(0.0, 5.5, 2500)
    >>> lorentz = lambda x, x0, g, a: a * (g**2) / ((x - x0) ** 2 + g**2)
    >>> # Simulated 400 MHz 1H NMR of ethanol (CH3 triplet, CH2 quartet, OH singlet)
    >>> j_ppm = 7.0 / 400.0
    >>> sig = (
    ...     lorentz(ppm, 1.22 - j_ppm, 0.012, 0.75)
    ...     + lorentz(ppm, 1.22, 0.012, 1.50)
    ...     + lorentz(ppm, 1.22 + j_ppm, 0.012, 0.75)
    ...     + lorentz(ppm, 3.68 - 1.5 * j_ppm, 0.012, 0.25)
    ...     + lorentz(ppm, 3.68 - 0.5 * j_ppm, 0.012, 0.75)
    ...     + lorentz(ppm, 3.68 + 0.5 * j_ppm, 0.012, 0.75)
    ...     + lorentz(ppm, 3.68 + 1.5 * j_ppm, 0.012, 0.25)
    ...     + lorentz(ppm, 2.60, 0.035, 0.65)
    ... )
    >>> fig, ax = plt.subplots(refwidth=4.6)
    >>> res = nmr_spectrum(
    ...     ax,
    ...     ppm,
    ...     sig,
    ...     integrals=[(1.05, 1.38, "3H"), (2.40, 2.80, "1H"), (3.50, 3.86, "2H")],
    ...     multiplets=[(1.22, [7.0, 7.0], 400.0, "t, J=7.0 Hz")],
    ...     xlabel="Chemical shift ($\\delta$, ppm)",
    ...     ylabel="Intensity ($I$, arb. units)",
    ... )
    >>> fig.save("ethanol_1h_nmr.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    ppm_arr, int_arr = _extract_pair(ppm, intensity, "ppm", "intensity", data=data)
    auto_pick, eff_max_peaks = _resolve_peaks_arg(peaks, max_peaks)

    res = handle.add_nmr_spectrum(
        axes_id,
        ppm_arr,
        int_arr,
        color=_normalize_color(color),
        linewidth=float(linewidth),
        invert_x=bool(invert_x),
        auto_pick_peaks=auto_pick,
        peak_prominence=_opt_float(peak_prominence),
        peak_min_distance_ppm=_opt_float(peak_min_distance_ppm),
        max_peaks=eff_max_peaks,
        peak_label_decimals=max(0, int(peak_label_decimals)),
        peak_label_fontsize=float(peak_label_fontsize),
        peak_color=_normalize_color(peak_color),
        integrals=_normalize_nmr_integrals(integrals),
        integral_reference_area=_opt_float(integral_reference_area),
        integral_color=_normalize_color(integral_color),
        integral_linewidth=float(integral_linewidth),
        integral_y_offset_frac=float(integral_y_offset_frac),
        integral_height_frac=float(integral_height_frac),
        multiplets=_normalize_nmr_multiplets(multiplets),
        multiplet_color=_normalize_color(multiplet_color),
        multiplet_linewidth=float(multiplet_linewidth),
        show_baseline=bool(show_baseline),
        label=label,
        xlabel=xlabel,
        ylabel=ylabel,
        zorder=zorder,
    )
    _sync_invert_x(ax, invert_x)
    return res


def ir_spectrum(
    ax: Axes,
    wavenumber: DataKeyOrArray,
    signal: Any,
    *,
    data: ArrayLike | DataContainer | None = None,
    mode: str = "transmittance",
    split_scale: IrSplitScaleInput = False,
    regions: bool | Sequence[IrBandInput] | Any = True,
    functional_groups: Sequence[IrBandInput] | Any | None = None,
    peaks: bool | int = True,
    color: ColorSpec | None = None,
    linewidth: float = 1.2,
    invert_x: bool = True,
    band_alpha: float = 0.13,
    peak_prominence: float | None = None,
    peak_min_distance_cm1: float | None = None,
    max_peaks: int = 10,
    peak_label_fontsize: float = 7.5,
    peak_color: ColorSpec | None = None,
    label: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zorder: int | None = None,
) -> IrSpectrumResult:
    r"""Plot an infrared spectrum in transmittance or absorbance mode with optional split scale.

    Renders an FT-IR spectrum against wavenumber in reciprocal centimeters
    (cm^-1), oriented high-to-low (e.g. 4000 to 400 cm^-1) by default. Supports
    diagnostic functional-group shading, automatic band-trough/peak picking,
    and piecewise split-scale compression above 2000 cm^-1 to expand the
    fingerprint region.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to draw the infrared spectrum onto.
    wavenumber : array-like or str
        1D wavenumber coordinates in reciprocal centimeters (cm^-1). Accepts a
        NumPy array, Python sequence, Series, or a column name string resolved
        against ``data``.
    signal : array-like or str
        1D spectral values matching ``wavenumber``: percent transmittance
        (``0`` to ``100`` %) when ``mode='transmittance'`` or absorbance units
        (AU) when ``mode='absorbance'``. Accepts an array-like or a column name
        string in ``data``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``wavenumber`` or ``signal`` are column names.
    mode : {'transmittance', 'absorbance'}, default 'transmittance'
        Display mode controlling whether automatic band picking detects
        downward troughs (``'transmittance'``) or upward peaks
        (``'absorbance'``), as well as the default y-axis label.
    split_scale : bool, float, tuple of (float, float), or None, default False
        Piecewise horizontal scale compression for expanding the fingerprint
        region. ``False``/``None`` keeps a uniform linear wavenumber axis;
        ``True`` compresses wavenumbers above ``2000.0`` cm^-1 by ``0.5``; a
        float sets ``(threshold_cm1, 0.5)``; a 2-tuple sets
        ``(threshold_cm1, high_region_scale)``.
    regions : bool, sequence, Mapping, or DataFrame, default True
        Functional-group shading regions. Pass ``True`` for built-in diagnostic
        IR bands (O-H, C-H, C=O, etc.), ``False`` to disable shading, or custom
        region specs as ``(lo_cm1, hi_cm1, label[, color])`` tuples, dicts with
        ``'lo_cm1'``/``'lo'``, ``'hi_cm1'``/``'hi'``, ``'label'``, and optional
        ``'color'``, or a DataFrame with those columns.
    functional_groups : sequence, Mapping, DataFrame, or None, optional
        Explicit alias that overrides ``regions`` when provided, accepting the
        same custom region formats (tuples, dicts, or DataFrames).
    peaks : bool or int, default True
        Enable or disable automatic band detection. Pass ``True`` to annotate
        up to ``max_peaks`` bands, ``False`` to disable, or a non-negative
        ``int`` to specify the maximum number of labeled bands.
    color : str or tuple of float, optional
        Trace line color as a hex string, named color, or RGB/RGBA tuple.
    linewidth : float, default 1.2
        Spectrum trace stroke width in points.
    invert_x : bool, default True
        When ``True``, orient wavenumber from high (left) to low (right) per
        standard FT-IR convention.
    band_alpha : float, default 0.13
        Fill opacity in ``[0, 1]`` for shaded functional-group regions.
    peak_prominence : float, optional
        Minimum prominence threshold (in signal units) for band picking.
    peak_min_distance_cm1 : float, optional
        Minimum spacing in cm^-1 between adjacent labeled absorption bands.
    max_peaks : int, default 10
        Maximum number of bands labeled when ``peaks=True``.
    peak_label_fontsize : float, default 7.5
        Font size in points for wavenumber peak annotations.
    peak_color : str or tuple of float, optional
        Color for peak callout ticks and labels. Defaults to ``color``.
    label : str, optional
        Legend label for this IR trace.
    xlabel : str, optional
        Custom x-axis label. Defaults to wavenumber in cm^-1.
    ylabel : str, optional
        Custom y-axis label. Defaults to ``"Transmittance (%)"`` or
        ``"Absorbance (AU)"`` depending on ``mode``.
    zorder : int, optional
        Drawing order for the spectrum trace.

    Returns
    -------
    IrSpectrumResult
        TypedDict containing ``'peak_indices'`` (indices of detected bands) and
        ``'peak_label_cm1'`` (labeled band positions in cm^-1).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import ir_spectrum
    >>> wn = np.linspace(400.0, 4000.0, 1800)
    >>> band = lambda c, w, d: d * np.exp(-0.5 * ((wn - c) / w) ** 2)
    >>> trans = (
    ...     96.0
    ...     - band(3350.0, 110.0, 58.0)
    ...     - band(2950.0, 45.0, 32.0)
    ...     - band(1715.0, 22.0, 74.0)
    ...     - band(1240.0, 35.0, 50.0)
    ...     - band(1050.0, 28.0, 42.0)
    ... )
    >>> fig, ax = plt.subplots(refwidth=4.6)
    >>> res = ir_spectrum(
    ...     ax,
    ...     wn,
    ...     trans,
    ...     mode="transmittance",
    ...     split_scale=(2000.0, 0.5),
    ...     peaks=5,
    ...     xlabel="Wavenumber ($\\tilde{\\nu}$, cm$^{-1}$)",
    ...     ylabel="Transmittance ($T$, %)",
    ... )
    >>> fig.save("carbonyl_ftir.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    wn_arr, sig_arr = _extract_pair(
        wavenumber, signal, "wavenumber", "signal", data=data
    )
    split_cfg = _normalize_split_scale(split_scale)
    show_groups, parsed_groups = _normalize_ir_regions(regions, functional_groups)
    auto_pick, eff_max_peaks = _resolve_peaks_arg(peaks, max_peaks)

    res = handle.add_ir_spectrum(
        axes_id,
        wn_arr,
        sig_arr,
        mode=str(mode),
        color=_normalize_color(color),
        linewidth=float(linewidth),
        invert_x=bool(invert_x),
        show_functional_groups=show_groups,
        functional_groups=parsed_groups,
        band_alpha=float(band_alpha),
        auto_pick_peaks=auto_pick,
        peak_prominence=_opt_float(peak_prominence),
        peak_min_distance_cm1=_opt_float(peak_min_distance_cm1),
        max_peaks=eff_max_peaks,
        peak_label_fontsize=float(peak_label_fontsize),
        peak_color=_normalize_color(peak_color),
        label=label,
        xlabel=xlabel,
        ylabel=ylabel,
        zorder=zorder,
    )
    _sync_invert_x(ax, invert_x)

    if split_cfg is not None:
        thresh_cm1, high_scale = split_cfg
        handle.format_axes(
            axes_id,
            xscale={
                "kind": "cutoff",
                "thresholds": [thresh_cm1],
                "scales": [1.0, high_scale],
            },
        )
        finite_wn = wn_arr[np.isfinite(wn_arr)]
        if finite_wn.size > 0 and float(np.min(finite_wn)) < thresh_cm1 < float(
            np.max(finite_wn)
        ):
            handle.add_vline(
                axes_id,
                thresh_cm1,
                ymin_frac=0.0,
                ymax_frac=1.0,
                color="#94a3b8",
                linewidth=0.8,
                linestyle=":",
                alpha=0.7,
                zorder=2 if zorder is None else int(zorder) - 1,
            )
    return res
