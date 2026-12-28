"""Mass spectrometry mirror/stick plots and unified :func:`spectrum` dispatcher."""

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
    GenericSpectrumResult,
    IrSpectrumResult,
    MsMirrorResult,
    MsNeutralLossInput,
    NmrSpectrumResult,
    SingleMsResult,
    _apply_default_axis_labels,
    _extract_pair,
    _normalize_ms_losses,
    _resolve_peaks_arg,
    _sync_invert_x,
)
from ._spectroscopy_nmr_ir import ir_spectrum, nmr_spectrum

if TYPE_CHECKING:
    from ..axes import Axes


def ms_mirror(
    ax: Axes,
    mz_top: Any,
    int_top: Any,
    mz_bot: Any,
    int_bot: Any,
    *,
    data_top: Any = None,
    data_bot: Any = None,
    tolerance: float = 0.02,
    show_cosine: bool = True,
    losses: Sequence[MsNeutralLossInput] | Any | None = None,
    query_matched_color: ColorSpec | None = None,
    query_unmatched_color: ColorSpec | None = None,
    ref_matched_color: ColorSpec | None = None,
    ref_unmatched_color: ColorSpec | None = None,
    matched_linewidth: float = 1.6,
    unmatched_linewidth: float = 1.0,
    unmatched_alpha: float = 0.55,
    show_peak_labels: bool = True,
    max_labels_per_side: int = 8,
    min_label_rel_intensity: float = 10.0,
    peak_label_decimals: int = 2,
    peak_label_fontsize: float = 7.5,
    neutral_loss_color: ColorSpec | None = None,
    query_label: str | None = None,
    ref_label: str | None = None,
    unmatched_label: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zorder: int | None = None,
) -> MsMirrorResult:
    r"""Plot an MS/MS mirror (butterfly) stick spectrum comparing query vs. reference.

    Draws normalized fragment-ion stick spectra for an experimental query
    (pointing upward, ``0`` to ``+100`` %) and a library reference (pointing
    downward, ``0`` to ``-100`` %), highlights fragment peaks matched within
    ``tolerance`` Da, computes the cosine similarity score, and optionally
    annotates neutral-loss transitions.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to draw the mirror spectrum onto.
    mz_top : array-like or str
        1D query mass-to-charge ratios (m/z). Accepts a NumPy array, Python
        sequence, Series, or a column name string resolved against ``data_top``.
    int_top : array-like or str
        1D query peak intensities matching ``mz_top`` (normalized to base peak
        ``100`` % internally). Accepts an array-like or a column name in
        ``data_top``.
    mz_bot : array-like or str
        1D reference library mass-to-charge ratios (m/z). Accepts a NumPy
        array, sequence, Series, or a column name resolved against ``data_bot``
        (falling back to ``data_top`` when ``data_bot`` is ``None``).
    int_bot : array-like or str
        1D reference peak intensities matching ``mz_bot`` (rendered inverted
        below zero after base-peak normalization). Accepts an array-like or a
        column name in ``data_bot``/``data_top``.
    data_top : DataFrame, Mapping, or None, optional
        Optional tabular container used to resolve string column names for
        ``mz_top`` and ``int_top`` (and ``mz_bot``/``int_bot`` if ``data_bot``
        is omitted).
    data_bot : DataFrame, Mapping, or None, optional
        Optional tabular container used to resolve string column names for
        ``mz_bot`` and ``int_bot``.
    tolerance : float, default 0.02
        Mass matching tolerance in Daltons (Da, absolute m/z difference) used
        to pair query and reference fragments for cosine scoring and coloring.
    show_cosine : bool, default True
        Whether to display a badge with the computed spectral cosine similarity.
    losses : sequence, Mapping, DataFrame, or None, optional
        Neutral-loss bracket annotations connecting two m/z values. Accepts a
        sequence of ``(from_mz, to_mz[, label])`` tuples, dicts with keys
        ``'from_mz'``/``'from'``/``'precursor_mz'``,
        ``'to_mz'``/``'to'``/``'fragment_mz'``, optional ``'label'``, and
        optional ``'on_query'`` (bool), or a DataFrame with those columns.
    query_matched_color : str or tuple of float, optional
        Stick color for matched peaks in the upper (query) spectrum.
    query_unmatched_color : str or tuple of float, optional
        Stick color for unmatched peaks in the upper (query) spectrum.
    ref_matched_color : str or tuple of float, optional
        Stick color for matched peaks in the lower (reference) spectrum.
    ref_unmatched_color : str or tuple of float, optional
        Stick color for unmatched peaks in the lower (reference) spectrum.
    matched_linewidth : float, default 1.6
        Line width in points for matched fragment sticks.
    unmatched_linewidth : float, default 1.0
        Line width in points for unmatched fragment sticks.
    unmatched_alpha : float, default 0.55
        Opacity in ``[0, 1]`` for unmatched fragment sticks.
    show_peak_labels : bool, default True
        Whether to annotate prominent m/z values above query sticks and below
        reference sticks.
    max_labels_per_side : int, default 8
        Maximum number of m/z labels placed on each half of the mirror plot.
    min_label_rel_intensity : float, default 10.0
        Minimum base-peak-normalized intensity (percent, ``0`` to ``100``)
        required for a peak to receive an m/z label.
    peak_label_decimals : int, default 2
        Decimal precision for fragment m/z labels.
    peak_label_fontsize : float, default 7.5
        Font size in points for fragment m/z labels.
    neutral_loss_color : str or tuple of float, optional
        Color for neutral-loss horizontal arrows and delta-mass labels.
    query_label : str, optional
        Legend label for matched query peaks.
    ref_label : str, optional
        Legend label for matched reference peaks.
    unmatched_label : str, optional
        Legend label for unmatched peaks.
    xlabel : str, optional
        Custom x-axis label. Defaults to ``"Mass-to-charge ratio ($m/z$)"``.
    ylabel : str, optional
        Custom y-axis label. Defaults to ``"Relative intensity (%)"``.
    zorder : int, optional
        Drawing order for the stick series.

    Returns
    -------
    MsMirrorResult
        TypedDict containing ``'cosine_similarity'`` (float in ``[0, 1]``),
        ``'matched_peaks'`` (list of :class:`MsPeakMatch`),
        ``'n_query_peaks'``, and ``'n_ref_peaks'``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import ms_mirror
    >>> mz_q = np.array([69.04, 83.06, 110.07, 138.07, 167.09, 195.09])
    >>> int_q = np.array([18.0, 26.0, 42.0, 88.0, 14.0, 100.0])
    >>> mz_r = np.array([69.05, 83.06, 110.07, 138.07, 151.06, 195.09])
    >>> int_r = np.array([15.0, 30.0, 39.0, 92.0, 22.0, 100.0])
    >>> fig, ax = plt.subplots(refwidth=4.6)
    >>> res = ms_mirror(
    ...     ax,
    ...     mz_q,
    ...     int_q,
    ...     mz_r,
    ...     int_r,
    ...     tolerance=0.02,
    ...     losses=[(195.09, 138.07, "-CH3NCO (57 Da)")],
    ...     query_label="Measured caffeine [M+H]+",
    ...     ref_label="GNPS reference",
    ...     xlabel="Mass-to-charge ratio ($m/z$)",
    ...     ylabel="Relative intensity ($I$, %)",
    ... )
    >>> fig.save("caffeine_ms_mirror.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    ref_data = data_top if data_bot is None else data_bot
    qmz, qint = _extract_pair(mz_top, int_top, "mz_top", "int_top", data=data_top)
    rmz, rint = _extract_pair(mz_bot, int_bot, "mz_bot", "int_bot", data=ref_data)

    return handle.add_ms_mirror(
        axes_id,
        qmz,
        qint,
        rmz,
        rint,
        mz_tolerance=float(tolerance),
        query_matched_color=_normalize_color(query_matched_color),
        query_unmatched_color=_normalize_color(query_unmatched_color),
        ref_matched_color=_normalize_color(ref_matched_color),
        ref_unmatched_color=_normalize_color(ref_unmatched_color),
        matched_linewidth=float(matched_linewidth),
        unmatched_linewidth=float(unmatched_linewidth),
        unmatched_alpha=float(unmatched_alpha),
        show_cosine_badge=bool(show_cosine),
        show_peak_labels=bool(show_peak_labels),
        max_labels_per_side=max(0, int(max_labels_per_side)),
        min_label_rel_intensity=float(min_label_rel_intensity),
        peak_label_decimals=max(0, int(peak_label_decimals)),
        peak_label_fontsize=float(peak_label_fontsize),
        neutral_losses=_normalize_ms_losses(losses),
        neutral_loss_color=_normalize_color(neutral_loss_color),
        query_label=query_label,
        ref_label=ref_label,
        unmatched_label=unmatched_label,
        xlabel=xlabel,
        ylabel=ylabel,
        zorder=zorder,
    )


def _single_sided_ms_spectrum(
    ax: Axes,
    mz: Any,
    intensity: DataKeyOrArray,
    *,
    data: ArrayLike | DataContainer | None = None,
    normalize: bool = True,
    peaks: bool | int = True,
    max_peaks: int = 10,
    min_label_rel_intensity: float = 10.0,
    peak_label_decimals: int = 2,
    peak_label_fontsize: float = 7.5,
    color: ColorSpec | None = None,
    linewidth: float = 1.4,
    alpha: float = 1.0,
    label: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zorder: int | None = None,
) -> SingleMsResult:
    handle, axes_id = _resolve_axes(ax)
    mz_arr, int_arr = _extract_pair(mz, intensity, "x", "y", data=data)
    _apply_default_axis_labels(
        handle,
        axes_id,
        default_xlabel="Mass-to-charge ratio ($m/z$)",
        default_ylabel="Relative intensity (%)"
        if normalize
        else "Intensity (arb. units)",
        xlabel=xlabel,
        ylabel=ylabel,
    )

    valid = np.isfinite(mz_arr) & np.isfinite(int_arr) & (int_arr > 0.0)
    if not np.any(valid):
        return {"peak_indices": [], "peak_mz": [], "n_peaks": 0}

    mz_v, int_v, orig_indices = mz_arr[valid], int_arr[valid], np.flatnonzero(valid)
    max_int = float(np.max(int_v))
    y_plot = (100.0 / max_int) * int_v if (normalize and max_int > 0.0) else int_v

    n_valid = int(mz_v.size)
    stick_x = np.full(3 * n_valid, np.nan, dtype=np.float64)
    stick_y = np.full(3 * n_valid, np.nan, dtype=np.float64)
    stick_x[0::3] = stick_x[1::3] = mz_v
    stick_y[0::3], stick_y[1::3] = 0.0, y_plot

    base_z = 4 if zorder is None else int(zorder)
    stick_col = _normalize_color(color) or "#1f77b4"
    handle.add_line(
        axes_id,
        stick_x,
        stick_y,
        label=label,
        color=stick_col,
        linewidth=float(linewidth),
        linestyle="-",
        alpha=float(alpha),
        zorder=base_z,
    )
    handle.add_hline(
        axes_id,
        0.0,
        xmin_frac=0.0,
        xmax_frac=1.0,
        color="#64748b",
        linewidth=0.8,
        linestyle="-",
        alpha=0.7,
        zorder=base_z - 1,
    )

    y_max = float(np.max(y_plot))
    handle.format_axes(axes_id, ylim=(0.0, y_max * 1.15 if y_max > 0.0 else 1.0))

    auto_pick, eff_max_peaks = _resolve_peaks_arg(peaks, max_peaks)
    picked_indices: list[int] = []
    picked_mz: list[float] = []
    if auto_pick and eff_max_peaks > 0:
        threshold = (
            float(min_label_rel_intensity)
            if normalize
            else 0.01 * float(min_label_rel_intensity) * y_max
        )
        min_dx = 0.045 * max(float(np.max(mz_v) - np.min(mz_v)), 1e-6)
        decimals, y_pad = max(0, int(peak_label_decimals)), 0.025 * y_max
        for pos in np.argsort(-y_plot, kind="mergesort"):
            if len(picked_indices) >= eff_max_peaks or float(y_plot[pos]) < threshold:
                break
            xv = float(mz_v[pos])
            if any(abs(xv - px) < min_dx for px in picked_mz):
                continue
            picked_indices.append(int(orig_indices[pos]))
            picked_mz.append(xv)
            handle.add_annotation(
                axes_id,
                f"{xv:.{decimals}f}",
                xv,
                float(y_plot[pos]) + y_pad,
                color=stick_col,
                font_size=float(peak_label_fontsize),
                align="center",
                valign="bottom",
                in_axes_fraction=False,
            )
    return {"peak_indices": picked_indices, "peak_mz": picked_mz, "n_peaks": n_valid}


_GENERIC_AXIS_DEFAULTS: dict[str, tuple[str, str]] = {
    "uv": ("Wavelength ($\\lambda$, nm)", "Absorbance ($A$)"),
    "uvvis": ("Wavelength ($\\lambda$, nm)", "Absorbance ($A$)"),
    "fluorescence": (
        "Wavelength ($\\lambda$, nm)",
        "Fluorescence intensity (arb. units)",
    ),
    "em": ("Wavelength ($\\lambda$, nm)", "Fluorescence intensity (arb. units)"),
    "pl": ("Wavelength ($\\lambda$, nm)", "Photoluminescence intensity (arb. units)"),
    "raman": (
        "Raman shift ($\\Delta\\tilde{\\nu}$, cm$^{-1}$)",
        "Intensity (arb. units)",
    ),
    "xrd": ("Diffraction angle ($2\\theta$, deg)", "Intensity (counts)"),
    "generic": ("Spectral coordinate", "Signal (arb. units)"),
    "line": ("Spectral coordinate", "Signal (arb. units)"),
}


def _generic_trace_spectrum(
    ax: Axes,
    x: DataKeyOrArray,
    y: DataKeyOrArray,
    *,
    norm_kind: str,
    data: DataContainer | None = None,
    color: ColorSpec | None = None,
    linewidth: float = 1.4,
    linestyle: str = "-",
    alpha: float = 1.0,
    invert_x: bool = False,
    label: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    zorder: int | None = None,
) -> GenericSpectrumResult:
    handle, axes_id = _resolve_axes(ax)
    x_arr, y_arr = _extract_pair(x, y, "x", "y", data=data)
    dx, dy = _GENERIC_AXIS_DEFAULTS[norm_kind]
    _apply_default_axis_labels(
        handle,
        axes_id,
        default_xlabel=dx,
        default_ylabel=dy,
        xlabel=xlabel,
        ylabel=ylabel,
    )
    if invert_x:
        handle.format_axes(axes_id, invert_x=True)
        _sync_invert_x(ax, True)
    handle.add_line(
        axes_id,
        x_arr,
        y_arr,
        label=label,
        color=_normalize_color(color),
        linewidth=float(linewidth),
        linestyle=str(linestyle),
        alpha=float(alpha),
        zorder=zorder,
    )
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(finite):
        return {"n_points": 0, "x_range": None, "y_range": None}
    xf, yf = x_arr[finite], y_arr[finite]
    return {
        "n_points": int(xf.size),
        "x_range": (float(np.min(xf)), float(np.max(xf))),
        "y_range": (float(np.min(yf)), float(np.max(yf))),
    }


def spectrum(
    ax: Axes, x: ArrayLike, y: ArrayLike, kind: str = "nmr", **kwargs: Any
) -> (
    NmrSpectrumResult
    | IrSpectrumResult
    | MsMirrorResult
    | SingleMsResult
    | GenericSpectrumResult
):
    r"""Unified spectroscopy plotting dispatcher (NMR, IR, MS, MS/MS mirror, UV-Vis, Raman, XRD).

    Routes to the appropriate specialized chemistry plotter or configures
    domain-standard axis labels and orientation based on ``kind``.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the spectrum onto.
    x : array-like or str
        1D spectral abscissa (chemical shift in ppm, wavenumber in cm^-1, m/z,
        wavelength in nm, Raman shift in cm^-1, or diffraction angle 2-theta in
        degrees). Accepts a NumPy array, sequence, Series, or a column name
        resolved against ``data`` (passed via ``**kwargs``).
    y : array-like or str
        1D spectral ordinate matching ``x`` (intensity, transmittance %,
        absorbance AU, or counts). Accepts an array-like or a column name in
        ``data``.
    kind : str, default 'nmr'
        Spectroscopy modality selector (case-insensitive; hyphens, underscores,
        and spaces are normalized). Accepted values include:

        - NMR: ``'nmr'``, ``'1h'``, ``'1h-nmr'``, ``'proton'``, ``'13c'``,
          ``'13c-nmr'``, ``'carbon'`` (dispatches to :func:`nmr_spectrum`).
        - IR: ``'ir'``, ``'ftir'``, ``'ir-t'``, ``'transmittance'``,
          ``'ir-a'``, ``'absorbance'`` (dispatches to :func:`ir_spectrum`).
        - MS: ``'ms'``, ``'mass'``, ``'ms1'``, ``'stick'`` for single-sided
          stick plots, or ``'ms_mirror'``/``'mirror'``/``'ms2'`` (or passing
          ``mz_bot`` and ``int_bot``) for :func:`ms_mirror`.
        - Generic traces with domain axis labels: ``'uv'``/``'uv-vis'``,
          ``'fluorescence'``/``'em'``/``'pl'``, ``'raman'``, ``'xrd'``, and
          ``'generic'``/``'line'``.
    **kwargs : Any
        Additional keyword arguments forwarded to the resolved plotter (e.g.
        ``integrals``, ``multiplets``, ``split_scale``, ``tolerance``,
        ``mz_bot``/``int_bot`` or ``ref_mz``/``ref_int``, ``color``/``c``,
        ``linewidth``/``lw``, ``data``, ``xlabel``, ``ylabel``).

    Returns
    -------
    NmrSpectrumResult or IrSpectrumResult or MsMirrorResult or SingleMsResult or GenericSpectrumResult
        Result dictionary produced by the dispatched spectroscopy helper.

    Raises
    ------
    TypeError
        If ``kind`` is not a string.
    ValueError
        If ``kind`` is unrecognized or if an MS/MS mirror kind is requested
        without both ``mz_bot`` (or ``ref_mz``) and ``int_bot`` (or ``ref_int``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import spectrum
    >>> wl = np.linspace(240.0, 620.0, 400)
    >>> absorbance = (
    ...     1.15 * np.exp(-0.5 * ((wl - 418.0) / 14.0) ** 2)
    ...     + 0.24 * np.exp(-0.5 * ((wl - 535.0) / 18.0) ** 2)
    ...     + 0.16 * np.exp(-0.5 * ((wl - 572.0) / 16.0) ** 2)
    ... )
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> res = spectrum(
    ...     ax,
    ...     wl,
    ...     absorbance,
    ...     kind="uv-vis",
    ...     color="#7c3aed",
    ...     label="Porphyrin Soret & Q bands",
    ... )
    >>> fig.save("uvvis_porphyrin.svg")
    """
    if not isinstance(kind, str):
        raise TypeError(f"kind must be a string, got {type(kind).__name__}")
    norm_kind = kind.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    opts = dict(kwargs)
    if "c" in opts and "color" not in opts:
        opts["color"] = opts.pop("c")
    if "lw" in opts and "linewidth" not in opts:
        opts["linewidth"] = opts.pop("lw")

    if norm_kind in ("nmr", "1h", "1hnmr", "proton"):
        return nmr_spectrum(ax, x, y, **opts)
    if norm_kind in ("13c", "13cnmr", "carbon"):
        opts.setdefault("peak_label_decimals", 1)
        return nmr_spectrum(ax, x, y, **opts)
    if norm_kind in ("ir", "ftir", "irt", "irtransmittance", "transmittance"):
        return ir_spectrum(ax, x, y, **opts)
    if norm_kind in ("ira", "irabsorbance", "absorbance"):
        opts.setdefault("mode", "absorbance")
        return ir_spectrum(ax, x, y, **opts)

    if norm_kind in ("msmirror", "mirror", "ms2", "ms", "mass", "ms1", "stick"):
        mz_bot = opts.pop("mz_bot", opts.pop("ref_mz", None))
        int_bot = opts.pop("int_bot", opts.pop("ref_int", None))
        if mz_bot is not None or int_bot is not None:
            if mz_bot is None or int_bot is None:
                raise ValueError(
                    "Both 'mz_bot' ('ref_mz') and 'int_bot' ('ref_int') must be provided for ms_mirror"
                )
            if "data" in opts and "data_top" not in opts:
                opts["data_top"] = opts.pop("data")
            return ms_mirror(ax, x, y, mz_bot, int_bot, **opts)
        if norm_kind in ("msmirror", "mirror", "ms2"):
            raise ValueError(
                f"kind={kind!r} requires 'mz_bot' and 'int_bot' (or 'ref_mz' and 'ref_int')"
            )
        return _single_sided_ms_spectrum(ax, x, y, **opts)

    if norm_kind in _GENERIC_AXIS_DEFAULTS:
        return _generic_trace_spectrum(ax, x, y, norm_kind=norm_kind, **opts)

    raise ValueError(
        f"unknown spectrum kind {kind!r}; expected 'nmr', 'ir', 'ms', 'ms_mirror', "
        "'uv-vis', 'fluorescence', 'raman', 'xrd', or 'generic'"
    )
