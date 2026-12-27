"""High-level chemical spectroscopy plotting helpers for Plotato.

Wraps Plotato's native Rust spectroscopy primitives (:func:`nmr_spectrum`,
:func:`ir_spectrum`, :func:`ms_mirror`) plus the unified :func:`spectrum`
dispatcher.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import numpy as np

from ._common import (
    coerce_equal_1d as _coerce_equal_1d,
    find_axes_spec as _find_axes_spec,
    is_seq_like as _is_seq_like,
    mapping_get as _mapping_get,
    normalize_color_str as _normalize_color,
    parse_structured as _parse_structured,
    unwrap_axes as _resolve_axes,
)

if TYPE_CHECKING:
    from ..axes import Axes

ColorSpec: TypeAlias = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)
NmrIntegralInput: TypeAlias = (
    tuple[float, float]
    | tuple[float, float, str | None]
    | Sequence[Any]
    | Mapping[str, Any]
)
NmrMultipletInput: TypeAlias = (
    tuple[float, Sequence[float]]
    | tuple[float, Sequence[float], float]
    | tuple[float, Sequence[float], float, str | None]
    | Sequence[Any]
    | Mapping[str, Any]
)
IrBandInput: TypeAlias = (
    tuple[float, float, str]
    | tuple[float, float, str, ColorSpec | None]
    | Sequence[Any]
    | Mapping[str, Any]
)
MsNeutralLossInput: TypeAlias = (
    tuple[float, float]
    | tuple[float, float, str | None]
    | Sequence[Any]
    | Mapping[str, Any]
)
IrSplitScaleInput: TypeAlias = bool | float | tuple[float, float] | None


class NmrSpectrumResult(TypedDict):
    """Summary dictionary returned by :func:`nmr_spectrum`.

    Attributes
    ----------
    peak_indices : list of int
        Indices into the input ``ppm``/``intensity`` arrays for auto-picked peaks.
    peak_label_ppm : list of float
        Chemical shifts (in ppm) of labeled peaks.
    integrals : list of tuple of (float, float, float, float)
        Integrated region summaries as ``(lo_ppm, hi_ppm, raw_area, relative_area)``.
    """

    peak_indices: list[int]
    peak_label_ppm: list[float]
    integrals: list[tuple[float, float, float, float]]


class IrSpectrumResult(TypedDict):
    """Summary dictionary returned by :func:`ir_spectrum`.

    Attributes
    ----------
    peak_indices : list of int
        Indices into the input ``wavenumber``/``signal`` arrays for detected bands.
    peak_label_cm1 : list of float
        Wavenumbers (in cm^-1) of labeled absorption or transmittance bands.
    """

    peak_indices: list[int]
    peak_label_cm1: list[float]


class MsPeakMatch(TypedDict):
    """Single matched fragment-ion pair between query and reference MS/MS spectra.

    Attributes
    ----------
    query_idx : int
        Index of the matched peak in the query spectrum arrays.
    ref_idx : int
        Index of the matched peak in the reference spectrum arrays.
    query_mz : float
        Query ion mass-to-charge ratio (m/z).
    ref_mz : float
        Reference ion mass-to-charge ratio (m/z).
    mz_error : float
        Signed mass difference ``query_mz - ref_mz`` (Da).
    """

    query_idx: int
    ref_idx: int
    query_mz: float
    ref_mz: float
    mz_error: float


class MsMirrorResult(TypedDict):
    """Summary dictionary returned by :func:`ms_mirror`.

    Attributes
    ----------
    cosine_similarity : float
        Normalized spectral cosine similarity score in ``[0.0, 1.0]``.
    matched_peaks : list of MsPeakMatch
        Fragment peaks matched within the specified ``tolerance`` (Da).
    n_query_peaks : int
        Total number of valid positive-intensity query peaks.
    n_ref_peaks : int
        Total number of valid positive-intensity reference peaks.
    """

    cosine_similarity: float
    matched_peaks: list[MsPeakMatch]
    n_query_peaks: int
    n_ref_peaks: int


class SingleMsResult(TypedDict):
    """Summary dictionary returned by :func:`spectrum` for single-sided MS stick plots.

    Attributes
    ----------
    peak_indices : list of int
        Original indices of labeled fragment-ion peaks sorted by descending intensity.
    peak_mz : list of float
        Mass-to-charge ratios (m/z) of the labeled peaks.
    n_peaks : int
        Count of finite positive-intensity ions rendered as sticks.
    """

    peak_indices: list[int]
    peak_mz: list[float]
    n_peaks: int


class GenericSpectrumResult(TypedDict):
    """Summary dictionary returned by :func:`spectrum` for generic 1D spectral traces.

    Attributes
    ----------
    n_points : int
        Number of finite ``(x, y)`` data points plotted.
    x_range : tuple of (float, float) or None
        Minimum and maximum finite x values, or ``None`` if no finite points exist.
    y_range : tuple of (float, float) or None
        Minimum and maximum finite y values, or ``None`` if no finite points exist.
    """

    n_points: int
    x_range: tuple[float, float] | None
    y_range: tuple[float, float] | None


_DEFAULT_IR_SPLIT_CM1 = 2000.0
_DEFAULT_IR_HIGH_SCALE = 0.5


def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


def _sync_invert_x(ax: Any, invert_x: bool) -> None:
    if hasattr(ax, "_invert_x"):
        ax._invert_x = bool(invert_x)


def _extract_pair(
    a: Any, b: Any, na: str, nb: str, *, data: Any = None
) -> tuple[np.ndarray, np.ndarray]:
    return _coerce_equal_1d(a, b, na, nb, data=data, allow_scalar=True, ravel_nd=True)


def _resolve_peaks_arg(peaks: bool | int, default_max: int) -> tuple[bool, int]:
    if isinstance(peaks, (bool, np.bool_)):
        return bool(peaks), max(0, int(default_max))
    if isinstance(peaks, (int, np.integer)):
        if (count := int(peaks)) < 0:
            raise ValueError(f"peaks count must be non-negative, got {count}")
        return count > 0, count
    raise TypeError(
        f"peaks must be a bool or non-negative int, got {type(peaks).__name__}"
    )


def _coerce_couplings_hz(raw: Any, idx: int) -> list[float]:
    if isinstance(raw, (int, float, np.number)) and not isinstance(raw, bool):
        return [float(raw)]
    if _is_seq_like(raw) or (
        hasattr(raw, "__iter__") and not isinstance(raw, (str, bytes, Mapping))
    ):
        return [float(v) for v in raw]
    raise TypeError(f"Invalid couplings_hz at multiplet index {idx}: {raw!r}")


def _normalize_nmr_integrals(
    integrals: Any,
) -> list[tuple[float, float, str | None]] | None:
    def _m(item: Mapping[str, Any], idx: int) -> tuple[float, float, str | None]:
        lo, hi = (
            _mapping_get(item, "lo_ppm", "lo", "start_ppm", "start"),
            _mapping_get(item, "hi_ppm", "hi", "end_ppm", "end"),
        )
        if lo is None or hi is None:
            raise ValueError(
                f"NMR integral mapping at index {idx} must include 'lo_ppm'/'lo' and 'hi_ppm'/'hi'"
            )
        lbl = _mapping_get(item, "label", "name")
        return (float(lo), float(hi), str(lbl) if lbl is not None else None)

    def _s(seq: list[Any], idx: int) -> tuple[float, float, str | None]:
        if len(seq) not in (2, 3):
            raise ValueError(
                f"NMR integral sequence at index {idx} must have 2 or 3 elements, got {len(seq)}"
            )
        return (
            float(seq[0]),
            float(seq[1]),
            str(seq[2]) if len(seq) == 3 and seq[2] is not None else None,
        )

    return _parse_structured(
        integrals, from_mapping=_m, from_seq=_s, kind="NMR integral"
    )


def _normalize_nmr_multiplets(
    multiplets: Any,
) -> list[tuple[float, list[float], float, str | None]] | None:
    def _m(
        item: Mapping[str, Any], idx: int
    ) -> tuple[float, list[float], float, str | None]:
        center = _mapping_get(item, "center_ppm", "center", "ppm", "delta")
        couplings = _mapping_get(item, "couplings_hz", "couplings", "j_hz", "J")
        if center is None or couplings is None:
            raise ValueError(
                f"NMR multiplet mapping at index {idx} must include 'center_ppm' and 'couplings_hz'"
            )
        mhz = _mapping_get(item, "spectrometer_mhz", "mhz", "freq_mhz")
        lbl = _mapping_get(item, "label", "name")
        return (
            float(center),
            _coerce_couplings_hz(couplings, idx),
            400.0 if mhz is None else float(mhz),
            str(lbl) if lbl is not None else None,
        )

    def _s(seq: list[Any], idx: int) -> tuple[float, list[float], float, str | None]:
        if len(seq) not in (2, 3, 4):
            raise ValueError(
                f"NMR multiplet sequence at index {idx} must have 2 to 4 elements, got {len(seq)}"
            )
        return (
            float(seq[0]),
            _coerce_couplings_hz(seq[1], idx),
            float(seq[2]) if len(seq) >= 3 else 400.0,
            str(seq[3]) if len(seq) == 4 and seq[3] is not None else None,
        )

    return _parse_structured(
        multiplets, from_mapping=_m, from_seq=_s, kind="NMR multiplet"
    )


def _normalize_ir_regions(
    regions: Any, functional_groups: Any
) -> tuple[bool, list[tuple[float, float, str, str | None]] | None]:
    source = functional_groups if functional_groups is not None else regions
    if source is None or (isinstance(source, (bool, np.bool_)) and not bool(source)):
        return False, None
    if isinstance(source, (bool, np.bool_)):
        return True, None

    def _m(item: Mapping[str, Any], idx: int) -> tuple[float, float, str, str | None]:
        lo, hi = (
            _mapping_get(item, "lo_cm1", "lo", "min_cm1"),
            _mapping_get(item, "hi_cm1", "hi", "max_cm1"),
        )
        if lo is None or hi is None:
            raise ValueError(
                f"IR region mapping at index {idx} must include 'lo_cm1'/'lo' and 'hi_cm1'/'hi'"
            )
        lbl = _mapping_get(item, "label", "name")
        return (
            float(lo),
            float(hi),
            "" if lbl is None else str(lbl),
            _normalize_color(_mapping_get(item, "color", "c")),
        )

    def _s(seq: list[Any], idx: int) -> tuple[float, float, str, str | None]:
        if len(seq) not in (3, 4):
            raise ValueError(
                f"IR region sequence at index {idx} must have 3 or 4 elements, got {len(seq)}"
            )
        return (
            float(seq[0]),
            float(seq[1]),
            str(seq[2]),
            _normalize_color(seq[3]) if len(seq) == 4 else None,
        )

    return True, _parse_structured(
        source, from_mapping=_m, from_seq=_s, kind="IR region"
    )


def _normalize_split_scale(
    split_scale: IrSplitScaleInput,
) -> tuple[float, float] | None:
    if split_scale is None or (
        isinstance(split_scale, (bool, np.bool_)) and not bool(split_scale)
    ):
        return None
    if isinstance(split_scale, (bool, np.bool_)):
        return (_DEFAULT_IR_SPLIT_CM1, _DEFAULT_IR_HIGH_SCALE)
    if isinstance(split_scale, (int, float, np.number)):
        thresh, high_scale = float(split_scale), _DEFAULT_IR_HIGH_SCALE
    elif _is_seq_like(split_scale):
        seq = list(split_scale)
        if len(seq) != 2:
            raise ValueError(
                f"split_scale tuple must be (threshold_cm1, high_region_scale), got length {len(seq)}"
            )
        thresh, high_scale = float(seq[0]), float(seq[1])
    else:
        raise TypeError(
            "split_scale must be bool, float threshold, or (threshold_cm1, high_region_scale)"
        )
    if not math.isfinite(thresh) or thresh <= 0.0:
        raise ValueError(
            f"split_scale threshold must be finite and > 0, got {thresh!r}"
        )
    if not math.isfinite(high_scale) or high_scale <= 0.0:
        raise ValueError(
            f"split_scale high_scale must be finite and > 0, got {high_scale!r}"
        )
    return (thresh, high_scale)


def _normalize_ms_losses(losses: Any) -> list[dict[str, Any]] | None:
    def _m(item: Mapping[str, Any], idx: int) -> dict[str, Any]:
        fmz, tmz = (
            _mapping_get(item, "from_mz", "from", "precursor_mz"),
            _mapping_get(item, "to_mz", "to", "fragment_mz"),
        )
        if fmz is None or tmz is None:
            raise ValueError(
                f"MS neutral loss mapping at index {idx} must include 'from_mz' and 'to_mz'"
            )
        entry: dict[str, Any] = {"from_mz": float(fmz), "to_mz": float(tmz)}
        if (lbl := _mapping_get(item, "label", "name")) is not None:
            entry["label"] = str(lbl)
        if item.get("on_query") is not None:
            entry["on_query"] = bool(item["on_query"])
        return entry

    def _s(seq: list[Any], idx: int) -> dict[str, Any]:
        if len(seq) not in (2, 3):
            raise ValueError(
                f"MS neutral loss sequence at index {idx} must have 2 or 3 elements, got {len(seq)}"
            )
        entry: dict[str, Any] = {"from_mz": float(seq[0]), "to_mz": float(seq[1])}
        if len(seq) == 3 and seq[2] is not None:
            entry["label"] = str(seq[2])
        return entry

    return _parse_structured(
        losses, from_mapping=_m, from_seq=_s, kind="MS neutral loss"
    )


def _apply_default_axis_labels(
    handle: Any,
    axes_id: int,
    *,
    default_xlabel: str | None,
    default_ylabel: str | None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    try:
        ax_spec = _find_axes_spec(json.loads(handle.spec_meta_json()), axes_id)
        cfg = ax_spec.get("config", {}) if isinstance(ax_spec, dict) else {}
        ex_x, ex_y = cfg.get("xlabel"), cfg.get("ylabel")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        ex_x = ex_y = None
    eff_x = xlabel if xlabel is not None else (default_xlabel if ex_x is None else None)
    eff_y = ylabel if ylabel is not None else (default_ylabel if ex_y is None else None)
    if eff_x is not None or eff_y is not None:
        handle.format_axes(axes_id, xlabel=eff_x, ylabel=eff_y)


def nmr_spectrum(
    ax: Axes,
    ppm: Any,
    intensity: Any,
    *,
    data: Any = None,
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
    wavenumber: Any,
    signal: Any,
    *,
    data: Any = None,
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
    intensity: Any,
    *,
    data: Any = None,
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
    x: Any,
    y: Any,
    *,
    norm_kind: str,
    data: Any = None,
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
    ax: Axes, x: Any, y: Any, kind: str = "nmr", **kwargs: Any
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


__all__ = [
    "ColorSpec",
    "GenericSpectrumResult",
    "IrBandInput",
    "IrSpectrumResult",
    "IrSplitScaleInput",
    "MsMirrorResult",
    "MsNeutralLossInput",
    "MsPeakMatch",
    "NmrIntegralInput",
    "NmrMultipletInput",
    "NmrSpectrumResult",
    "SingleMsResult",
    "ir_spectrum",
    "ms_mirror",
    "nmr_spectrum",
    "spectrum",
]
