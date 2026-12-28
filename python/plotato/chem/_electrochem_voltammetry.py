"""Cyclic voltammetry and Nyquist electrochemical impedance plotting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from .._typing import ArrayLike, DataContainer

from ._common import (
    coerce_alpha as _coerce_alpha,
)
from ._common import (
    coerce_equal_1d as _coerce_equal_1d,
)
from ._common import (
    coerce_float as _coerce_float,
)
from ._common import (
    coerce_nonneg as _coerce_nonneg,
)
from ._common import (
    coerce_nonneg_int as _coerce_nonneg_int,
)
from ._common import (
    coerce_pos as _coerce_pos,
)
from ._common import (
    coerce_single_color_str as _coerce_color,
)
from ._common import (
    finish_axes_plot as _finish_axes_plot,
)
from ._common import (
    unwrap_axes as _resolve_axes,
)
from ._electrochem_common import (
    _REAL_1D_KW,
    ArrayLike1D,
    ArrayOrColumn,
    ColorLike,
    CvConvention,
    CyclicVoltammetryResult,
    NyquistResult,
    _coerce_1d,
    _coerce_impedance_arrays,
    _polish_cv_peak_labels,
    _polish_nyquist_frequency_labels,
)

if TYPE_CHECKING:
    from ..axes import Axes


def cyclic_voltammetry(
    ax: Axes,
    potential: ArrayOrColumn,
    current: ArrayOrColumn,
    *,
    convention: CvConvention | str = "iupac",
    arrows: bool | int = True,
    annotate_peaks: bool = True,
    data: ArrayLike | DataContainer | None = None,
    cathodic_positive: bool = False,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    alpha: float = 0.95,
    label: str | None = None,
    n_arrows_per_sweep: int | None = None,
    arrow_positions: ArrayLike1D | None = None,
    arrow_size: float = 7.0,
    show_e_half: bool = True,
    show_zero_line: bool = True,
    show_summary_badge: bool = True,
    potential_unit: str = "V",
    current_unit: str = "mA",
    reference_electrode: str | None = None,
    label_fontsize: float | None = None,
    fontsize: float | None = None,
    zorder: int | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> CyclicVoltammetryResult:
    r"""Plot a cyclic voltammogram ($I$ vs $E$) with scan arrows and redox peak metrics.

    Draws an ordered potential-sweep voltammogram under either IUPAC (positive
    potential right, anodic current up) or US/polarographic (negative potential
    right) conventions, overlays directional scan-rate arrows, and computes
    anodic/cathodic peak potentials (``E_pa``, ``E_pc``), half-wave potential
    ``E_1/2``, peak separation ``Delta E_p``, and peak current ratio.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the cyclic voltammogram onto.
    potential : array-like or str
        1D ordered sweep potential values in ``potential_unit`` (default V).
        Accepts a NumPy array, Python sequence, pandas/Polars Series, or a
        column name string resolved against ``data``.
    current : array-like or str
        1D measured current (or current density) matching ``potential`` in
        ``current_unit`` (default mA). Accepts an array-like or column name in
        ``data``.
    convention : {'iupac', 'us'}, default 'iupac'
        Electrochemical sign and axis convention. ``'iupac'`` places more
        positive potentials to the right with positive anodic current upward;
        ``'us'`` inverts the potential axis so cathodic potentials increase to
        the right.
    arrows : bool or int, default True
        Controls directional sweep arrows along forward and reverse branches.
        Pass ``True`` to draw 2 arrows per sweep (or ``n_arrows_per_sweep``),
        ``False`` to suppress arrows, or a non-negative ``int`` to set the
        number of arrows per sweep.
    annotate_peaks : bool, default True
        Whether to mark and label the detected anodic (``E_pa``) and cathodic
        (``E_pc``) redox peaks.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``potential`` or ``current`` are column names.
    cathodic_positive : bool, default False
        Set ``True`` if the input ``current`` array uses positive values for
        cathodic (reduction) current so peak classification flips accordingly.
    color : str or sequence of float, optional
        Voltammogram trace color (hex string, named color, or RGB/RGBA tuple).
    linewidth : float, optional
        Trace stroke width in points (defaults to ``1.8`` when omitted).
    lw : float, optional
        Short alias for ``linewidth``; takes precedence when provided.
    alpha : float, default 0.95
        Trace opacity in ``[0, 1]``.
    label : str, optional
        Legend label for this voltammogram trace (e.g. scan rate ``"50 mV/s"``).
    n_arrows_per_sweep : int, optional
        Explicit number of directional arrows placed on each sweep segment.
        Overrides the count implied by ``arrows``.
    arrow_positions : array-like of float, optional
        Explicit fractional arc-length positions in ``(0, 1)`` along the trace
        at which to place scan-direction arrows.
    arrow_size : float, default 7.0
        Arrowhead size in points for directional scan arrows.
    show_e_half : bool, default True
        Whether to draw a vertical dashed reference line at the formal midpoint
        potential ``E_1/2 = 0.5 * (E_pa + E_pc)``.
    show_zero_line : bool, default True
        Whether to draw a subtle horizontal zero-current reference line.
    show_summary_badge : bool, default True
        Whether to display an inset summary badge reporting ``E_1/2``,
        ``Delta E_p``, and ``|I_pa / I_pc|``.
    potential_unit : str, default 'V'
        Unit displayed on the potential axis and peak labels (e.g. ``'V'`` or
        ``'mV'``).
    current_unit : str, default 'mA'
        Unit displayed on the current axis (e.g. ``'mA'``, ``'uA'``, or
        ``'mA cm^-2'``).
    reference_electrode : str, optional
        Reference electrode appended to the x-axis label (e.g. ``'Ag/AgCl'``,
        ``'SHE'``, ``'SCE'``, or ``'Fc+/Fc'``), producing ``V vs. Ag/AgCl``.
    label_fontsize : float, optional
        Font size in points for peak callouts and summary badge (default ``8.0``).
    fontsize : float, optional
        Short alias for ``label_fontsize``; takes precedence when provided.
    zorder : int, optional
        Drawing order for the voltammogram trace and annotations.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : Mapping or None, optional
        Additional keyword arguments forwarded to the axes legend builder.

    Returns
    -------
    CyclicVoltammetryResult
        TypedDict containing ``'anodic_peak'``, ``'cathodic_peak'``,
        ``'delta_ep'``, ``'e_half'``, ``'peak_current_ratio'``,
        ``'arrows_emitted'``, and ``'convention'``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import cyclic_voltammetry
    >>> e_fwd = np.linspace(-0.20, 0.70, 220)
    >>> e_rev = np.linspace(0.70, -0.20, 220)
    >>> i_fwd = 0.08 + 1.45 * np.exp(-((e_fwd - 0.28) / 0.075) ** 2) - 0.15 * e_fwd
    >>> i_rev = -0.08 - 1.38 * np.exp(-((e_rev - 0.22) / 0.075) ** 2) - 0.15 * e_rev
    >>> potential = np.concatenate([e_fwd, e_rev])
    >>> current = np.concatenate([i_fwd, i_rev])
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> res = cyclic_voltammetry(
    ...     ax,
    ...     potential,
    ...     current,
    ...     convention="iupac",
    ...     potential_unit="V",
    ...     current_unit="mA",
    ...     reference_electrode="Ag/AgCl",
    ...     label="Fe(CN)6 3-/4-, 50 mV/s",
    ... )
    >>> fig.save("ferricyanide_cv.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    pot, cur = _coerce_equal_1d(
        potential, current, "potential", "current", data=data, **_REAL_1D_KW
    )

    eff_lw = _coerce_pos(
        lw if lw is not None else (1.8 if linewidth is None else linewidth), "linewidth"
    )
    eff_alpha = _coerce_alpha(alpha)
    eff_arrow_size = _coerce_nonneg(arrow_size, "arrow_size")
    eff_fs = _coerce_pos(
        fontsize
        if fontsize is not None
        else (8.0 if label_fontsize is None else label_fontsize),
        "label_fontsize",
    )

    if isinstance(arrows, bool):
        eff_n_arrows = (
            0
            if not arrows
            else (
                2
                if n_arrows_per_sweep is None
                else _coerce_nonneg_int(n_arrows_per_sweep, "n_arrows_per_sweep")
            )
        )
        allow_pos = arrows
    else:
        arrows_count = _coerce_nonneg_int(arrows, "arrows")
        eff_n_arrows = (
            arrows_count
            if n_arrows_per_sweep is None
            else _coerce_nonneg_int(n_arrows_per_sweep, "n_arrows_per_sweep")
        )
        allow_pos = arrows_count > 0

    eff_arrow_pos = (
        _coerce_1d(arrow_positions, name="arrow_positions")
        if (allow_pos and arrow_positions is not None)
        else None
    )

    res: CyclicVoltammetryResult = handle.add_cyclic_voltammetry(
        axes_id,
        pot,
        cur,
        convention=str(convention),
        cathodic_positive=bool(cathodic_positive),
        color=_coerce_color(color),
        linewidth=eff_lw,
        alpha=eff_alpha,
        label=str(label) if label is not None else None,
        n_arrows_per_sweep=eff_n_arrows,
        arrow_positions=eff_arrow_pos,
        arrow_size=eff_arrow_size,
        annotate_peaks=bool(annotate_peaks),
        show_e_half=bool(show_e_half),
        show_zero_line=bool(show_zero_line),
        show_summary_badge=bool(show_summary_badge),
        potential_unit=str(potential_unit),
        current_unit=str(current_unit),
        reference_electrode=str(reference_electrode)
        if reference_electrode is not None
        else None,
        label_fontsize=eff_fs,
        zorder=int(zorder) if zorder is not None else None,
    )

    if annotate_peaks:
        _polish_cv_peak_labels(ax, axes_id, res, pot)
    if hasattr(ax, "_invert_x"):
        ax._invert_x = res["convention"] == "us"
    if hasattr(ax, "_invert_y"):
        ax._invert_y = False

    _finish_axes_plot(ax, legend, legend_kw)
    return res


def nyquist(
    ax: Axes,
    z_real: ArrayOrColumn,
    z_imag: ArrayOrColumn | None = None,
    *,
    freqs: ArrayOrColumn | None = None,
    frequencies: ArrayOrColumn | None = None,
    label_decades: bool = True,
    annotate_frequencies: bool | None = None,
    data: ArrayLike | DataContainer | None = None,
    negate_imag: bool = True,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    markersize: float | None = None,
    ms: float | None = None,
    marker: str = "o",
    alpha: float = 0.95,
    label: str | None = None,
    max_frequency_labels: int = 7,
    frequency_decade_tolerance: float = 0.30,
    fit_randles: bool = False,
    randles_fit_max_z_real: float | None = None,
    fit_color: ColorLike | None = None,
    show_fit_badge: bool = True,
    unit: str = r"$\Omega$",
    label_fontsize: float | None = None,
    fontsize: float | None = None,
    zorder: int | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> NyquistResult:
    r"""Plot an EIS Nyquist diagram ($-Z''$ vs $Z'$) with forced 1:1 aspect ratio.

    Plots electrochemical impedance spectroscopy (EIS) data in the complex
    impedance plane with equal data aspect ratio (so capacitive arcs remain
    true semicircles), optional frequency decade annotations, and optional
    Randles equivalent-circuit semicircle fitting (``R_s``, ``R_ct``, ``C_dl``).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the Nyquist diagram onto.
    z_real : array-like or str
        Either the 1D real impedance component ``Z'`` (when ``z_imag`` is
        given), a 1D complex impedance array ``Z = Z' + j Z''``, an ``(N, 2)``
        array of ``(Z', Z'')`` pairs, or a column name string resolved against
        ``data``.
    z_imag : array-like, str, or None, optional
        1D imaginary impedance component ``Z''`` matching ``z_real`` (in
        ``unit``). Required when ``z_real`` is real-valued 1D; omit when
        passing complex impedance or an ``(N, 2)`` array in ``z_real``.
    freqs : array-like, str, or None, optional
        1D excitation frequencies in hertz (Hz) matching the impedance arrays,
        used for decade callout labels and ``C_dl`` estimation in Randles fits.
    frequencies : array-like, str, or None, optional
        Long alias for ``freqs``. Specify at most one of ``freqs`` or
        ``frequencies``.
    label_decades : bool, default True
        When ``True`` and frequencies are supplied, annotate points closest to
        integer powers of 10 Hz (e.g. ``10 kHz``, ``1 kHz``, ``100 Hz``).
    annotate_frequencies : bool or None, optional
        Explicit override for ``label_decades``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``z_real``, ``z_imag``, or ``freqs`` are column
        names.
    negate_imag : bool, default True
        When ``True``, plot ``-Z''`` on the vertical axis so capacitive loops
        appear in the first quadrant per standard EIS convention.
    color : str or sequence of float, optional
        Impedance curve and marker color (hex string, named color, or RGB/RGBA
        tuple).
    linewidth : float, optional
        Connecting line stroke width in points (default ``1.6``).
    lw : float, optional
        Short alias for ``linewidth``; takes precedence when provided.
    markersize : float, optional
        Marker radius/size in points (default ``4.5``).
    ms : float, optional
        Short alias for ``markersize``; takes precedence when provided.
    marker : str, default 'o'
        Marker glyph for impedance frequency points (e.g. ``'o'``, ``'s'``,
        ``'none'``).
    alpha : float, default 0.95
        Curve and marker opacity in ``[0, 1]``.
    label : str, optional
        Legend label for this EIS trace.
    max_frequency_labels : int, default 7
        Maximum number of frequency decade labels annotated along the curve.
    frequency_decade_tolerance : float, default 0.30
        Maximum distance in ``log10(Hz)`` from an exact power of 10 for a
        point to qualify as a decade callout.
    fit_randles : bool, default False
        When ``True``, fit a Randles semicircle to extract ``R_s``, ``R_ct``,
        and (when frequencies are provided) ``C_dl``, overlaying the fitted arc.
    randles_fit_max_z_real : float, optional
        Upper ``Z'`` cutoff (in ``unit``) restricting the Randles semicircle
        fit to the high-frequency kinetic region (excluding low-frequency
        Warburg diffusion tails).
    fit_color : str or sequence of float, optional
        Color for the fitted Randles semicircle overlay.
    show_fit_badge : bool, default True
        Whether to display a summary badge with fitted ``R_s``, ``R_ct``,
        ``C_dl``, and ``R^2`` when ``fit_randles=True``.
    unit : str, default r'$\Omega$'
        Impedance unit string appended to axis labels and fit readouts (e.g.
        ``r'$\Omega$'`` or ``r'$\Omega\,\mathrm{cm}^2$'``).
    label_fontsize : float, optional
        Font size in points for frequency callouts and fit badge (default ``8.0``).
    fontsize : float, optional
        Short alias for ``label_fontsize``; takes precedence when provided.
    zorder : int, optional
        Drawing order for the Nyquist trace.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : Mapping or None, optional
        Additional keyword arguments forwarded to the axes legend builder.

    Returns
    -------
    NyquistResult
        TypedDict containing ``'frequency_callouts'`` (list of
        :class:`FrequencyCalloutDict`) and ``'randles_fit'``
        (:class:`RandlesFitDict` or ``None``).

    Raises
    ------
    ValueError
        If both ``freqs`` and ``frequencies`` are supplied, if ``z_imag`` is
        omitted for real 1D ``z_real``, or if array lengths do not match.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import nyquist
    >>> freqs = np.logspace(5, -1, 55)
    >>> omega = 2.0 * np.pi * freqs
    >>> r_s, r_ct, c_dl, sigma_w = 18.0, 140.0, 2.2e-5, 16.0
    >>> z_w = sigma_w * (1.0 - 1j) / np.sqrt(omega)
    >>> z = r_s + 1.0 / (1.0 / (r_ct + z_w) + 1j * omega * c_dl)
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> res = nyquist(
    ...     ax,
    ...     z,
    ...     freqs=freqs,
    ...     fit_randles=True,
    ...     randles_fit_max_z_real=155.0,
    ...     label="Randles + Warburg",
    ... )
    >>> fig.save("eis_nyquist_randles.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    if freqs is not None and frequencies is not None:
        raise ValueError("Specify at most one of 'freqs' or 'frequencies'")

    zr, zi = _coerce_impedance_arrays(z_real, z_imag, data=data, allow_real_only=False)
    raw_freqs = freqs if freqs is not None else frequencies
    freq_arr = (
        _coerce_1d(raw_freqs, data=data, name="freqs")
        if raw_freqs is not None
        else None
    )
    if freq_arr is not None and freq_arr.size != zr.size:
        raise ValueError(
            f"freqs must have equal length to impedance data, got {freq_arr.size} and {zr.size}"
        )

    eff_lw = _coerce_pos(
        lw if lw is not None else (1.6 if linewidth is None else linewidth), "linewidth"
    )
    eff_ms = _coerce_nonneg(
        ms if ms is not None else (4.5 if markersize is None else markersize),
        "markersize",
    )
    eff_fs = _coerce_pos(
        fontsize
        if fontsize is not None
        else (8.0 if label_fontsize is None else label_fontsize),
        "label_fontsize",
    )
    eff_max_zr = (
        _coerce_float(randles_fit_max_z_real, "randles_fit_max_z_real")
        if randles_fit_max_z_real is not None
        else None
    )
    eff_annotate = (
        bool(annotate_frequencies)
        if annotate_frequencies is not None
        else bool(label_decades)
    )

    res: NyquistResult = handle.add_nyquist(
        axes_id,
        zr,
        zi,
        frequencies=freq_arr,
        negate_imag=bool(negate_imag),
        color=_coerce_color(color),
        linewidth=eff_lw,
        markersize=eff_ms,
        marker=str(marker),
        alpha=_coerce_alpha(alpha),
        label=str(label) if label is not None else None,
        annotate_frequencies=eff_annotate,
        max_frequency_labels=_coerce_nonneg_int(
            max_frequency_labels, "max_frequency_labels"
        ),
        frequency_decade_tolerance=_coerce_nonneg(
            frequency_decade_tolerance, "frequency_decade_tolerance"
        ),
        fit_randles=bool(fit_randles),
        randles_fit_max_z_real=eff_max_zr,
        fit_color=_coerce_color(fit_color),
        show_fit_badge=bool(show_fit_badge),
        unit=str(unit),
        label_fontsize=eff_fs,
        zorder=int(zorder) if zorder is not None else None,
    )

    if eff_annotate and res["frequency_callouts"]:
        _polish_nyquist_frequency_labels(ax, axes_id, res, zr, zi, bool(negate_imag))
    _finish_axes_plot(ax, legend, legend_kw)
    return res
