"""Result types and input normalization helpers for spectroscopy plots."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, TypeAlias, TypedDict
from .._typing import ArrayLike, DataContainer, NumericScalar

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost
    from ..axes import Axes

import numpy as np

from ._common import (
    coerce_equal_1d as _coerce_equal_1d,
)
from ._common import (
    find_axes_spec as _find_axes_spec,
)
from ._common import (
    is_seq_like as _is_seq_like,
)
from ._common import (
    mapping_get as _mapping_get,
)
from ._common import (
    normalize_color_str as _normalize_color,
)
from ._common import (
    parse_structured as _parse_structured,
)

ColorSpec: TypeAlias = (
    str | tuple[float, float, float] | tuple[float, float, float, float]
)
NmrIntegralInput: TypeAlias = (
    tuple[float, float]
    | tuple[float, float, str | None]
    | Sequence[object]
    | Mapping[str, object]
)
NmrMultipletInput: TypeAlias = (
    tuple[float, Sequence[float]]
    | tuple[float, Sequence[float], float]
    | tuple[float, Sequence[float], float, str | None]
    | Sequence[object]
    | Mapping[str, object]
)
IrBandInput: TypeAlias = (
    tuple[float, float, str]
    | tuple[float, float, str, ColorSpec | None]
    | Sequence[object]
    | Mapping[str, object]
)
MsNeutralLossInput: TypeAlias = (
    tuple[float, float]
    | tuple[float, float, str | None]
    | Sequence[object]
    | Mapping[str, object]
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


def _opt_float(v: NumericScalar | None) -> float | None:
    return None if v is None else float(v)


def _sync_invert_x(ax: Axes | _AxesMixinHost, invert_x: bool) -> None:
    if hasattr(ax, "_invert_x"):
        ax._invert_x = bool(invert_x)


def _extract_pair(
    a: ArrayLike,
    b: ArrayLike,
    na: str,
    nb: str,
    *,
    data: ArrayLike | DataContainer | None = None,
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
    if isinstance(raw, bool):
        raise TypeError(f"Invalid couplings_hz at multiplet index {idx}: {raw!r}")
    if isinstance(raw, (int, float, np.number)):
        return [float(raw)]
    if _is_seq_like(raw) or (
        hasattr(raw, "__iter__") and not isinstance(raw, (str, bytes, Mapping))
    ):
        return [float(v) for v in raw]
    raise TypeError(f"Invalid couplings_hz at multiplet index {idx}: {raw!r}")


def _normalize_nmr_integrals(
    integrals: Any,
) -> list[tuple[float, float, str | None]] | None:
    def _m(item: Mapping[str, object], idx: int) -> tuple[float, float, str | None]:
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
        item: Mapping[str, object], idx: int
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

    def _m(
        item: Mapping[str, object], idx: int
    ) -> tuple[float, float, str, str | None]:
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
    def _m(item: Mapping[str, object], idx: int) -> dict[str, Any]:
        fmz, tmz = (
            _mapping_get(item, "from_mz", "from", "precursor_mz"),
            _mapping_get(item, "to_mz", "to", "fragment_mz"),
        )
        if fmz is None or tmz is None:
            raise ValueError(
                f"MS neutral loss mapping at index {idx} must include 'from_mz' and 'to_mz'"
            )
        entry: dict[str, object] = {"from_mz": float(fmz), "to_mz": float(tmz)}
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
        entry: dict[str, object] = {"from_mz": float(seq[0]), "to_mz": float(seq[1])}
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
