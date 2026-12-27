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
    peak_indices: list[int]
    peak_label_ppm: list[float]
    integrals: list[tuple[float, float, float, float]]


class IrSpectrumResult(TypedDict):
    peak_indices: list[int]
    peak_label_cm1: list[float]


class MsPeakMatch(TypedDict):
    query_idx: int
    ref_idx: int
    query_mz: float
    ref_mz: float
    mz_error: float


class MsMirrorResult(TypedDict):
    cosine_similarity: float
    matched_peaks: list[MsPeakMatch]
    n_query_peaks: int
    n_ref_peaks: int


class SingleMsResult(TypedDict):
    peak_indices: list[int]
    peak_mz: list[float]
    n_peaks: int


class GenericSpectrumResult(TypedDict):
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
    """Plot a 1D NMR spectrum with inverted chemical shift, peaks, integrals, and multiplets."""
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
    """Plot an infrared spectrum in transmittance or absorbance mode with optional split scale."""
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
    """Plot an MS/MS mirror (butterfly) stick spectrum comparing query vs. reference."""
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
    """Unified spectroscopy plotting dispatcher (NMR, IR, MS, MS/MS mirror, UV-Vis, Raman, XRD)."""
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
