"""RF and impedance spectroscopy Smith chart plotting and coordinate utilities.

Wraps Plotato's native Rust Smith chart primitives (``add_smith_grid`` and
``add_smith_impedance``) and provides vectorized complex Mobius transforms.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..data import (
    _get_column,
    _is_narwhals_object,
    _is_pandas_dataframe,
    _is_polars_dataframe,
    _to_numpy_1d,
)
from ._common import (
    coerce_1d_float64 as _common_coerce_1d_float64,
    first_not_none,
    fmt_clean_number,
    inspect_axes_theme,
    is_missing_scalar as _is_missing_scalar,
    normalize_color_str as _normalize_color,
    unwrap_axes as _require_axes,
    unwrap_container,
)

__all__ = [
    "DEFAULT_REACTANCE_ARCS",
    "DEFAULT_RESISTANCE_CIRCLES",
    "gamma_to_z",
    "smith_grid",
    "smith_impedance",
    "vswr_from_gamma",
    "y_to_gamma",
    "z_to_gamma",
]

DEFAULT_RESISTANCE_CIRCLES: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)
DEFAULT_REACTANCE_ARCS: tuple[float, ...] = (
    -5.0,
    -2.0,
    -1.0,
    -0.5,
    -0.2,
    0.2,
    0.5,
    1.0,
    2.0,
    5.0,
)

_POLE_EPS: float = 1e-30
_LINESTYLE_ALIASES: dict[str, str] = {
    "-": "-",
    "solid": "-",
    "--": "--",
    "dashed": "--",
    ":": ":",
    "dotted": ":",
    "-.": "-.",
    "dashdot": "-.",
    "dash-dot": "-.",
    "": "none",
    "none": "none",
}
_MARKER_ALIASES: dict[str, str] = {"": "none", ".": "o"}
_REAL_COL_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("z_real", "z_imag"),
    ("r", "x"),
    ("re", "im"),
    ("real", "imag"),
    ("zr", "zi"),
    ("z_r", "z_i"),
    ("r_ohm", "x_ohm"),
)
_COMPLEX_COL_CANDIDATES: tuple[str, ...] = ("z", "impedance", "z_ohm")
_FREQ_COL_NAMES: frozenset[str] = frozenset({"freq", "freqs", "frequency", "f", "f_hz"})


def _normalize_linestyle(linestyle: Any) -> str:
    if linestyle is None:
        return "none"
    if isinstance(linestyle, str):
        return _LINESTYLE_ALIASES.get(linestyle.strip().lower(), linestyle)
    raise TypeError(f"linestyle must be a str or None, got {type(linestyle).__name__}")


def _normalize_marker(marker: Any) -> str:
    if marker is None:
        return "none"
    if isinstance(marker, str):
        stripped = marker.strip()
        if stripped.lower() == "none":
            return "none"
        return _MARKER_ALIASES.get(stripped, stripped)
    raise TypeError(f"marker must be a str or None, got {type(marker).__name__}")


def _is_scalar_number(val: Any) -> bool:
    return isinstance(
        val, (int, float, complex, np.number, bool)
    ) or _is_missing_scalar(val)


def _is_1d_sequence_like(val: Any) -> bool:
    if val is None or isinstance(val, (str, bytes, Mapping)) or _is_scalar_number(val):
        return False
    if isinstance(val, np.ndarray):
        return val.ndim >= 1
    return (
        isinstance(val, Sequence)
        or hasattr(val, "to_numpy")
        or hasattr(val, "__array__")
        or hasattr(val, "values")
        or _is_narwhals_object(val)
    )


def _coerce_real_1d(val: Any) -> np.ndarray:
    try:
        return _common_coerce_1d_float64(
            val, name="values", ravel_nd=True, reject_complex=True
        )
    except TypeError as exc:
        if "real-valued" in str(exc):
            raise ValueError(str(exc)) from exc
        raise


def _coerce_optional_float_seq(val: Any | None, *, name: str) -> np.ndarray | None:
    if val is None:
        return None
    if isinstance(val, (str, bytes, Mapping, bool)):
        raise TypeError(f"{name} must be a float or 1D sequence of floats")
    return _common_coerce_1d_float64(
        val, name=name, allow_scalar=True, ravel_nd=True, reject_complex=True
    )


def _coerce_complex_or_real_1d(val: Any) -> tuple[np.ndarray, np.ndarray]:
    if _is_scalar_number(val):
        if _is_missing_scalar(val):
            nan_a = np.asarray([np.nan], dtype=np.float64)
            return nan_a, nan_a.copy()
        c = complex(val)
        return (
            np.asarray([c.real], dtype=np.float64),
            np.asarray([c.imag], dtype=np.float64),
        )

    if isinstance(val, np.ma.MaskedArray):
        fill = complex(np.nan, np.nan) if np.iscomplexobj(val) else np.nan
        val = np.asarray(np.ma.filled(val, fill)).ravel()

    arr = _to_numpy_1d(val)
    if np.issubdtype(arr.dtype, np.complexfloating):
        return (
            np.ascontiguousarray(arr.real, dtype=np.float64),
            np.ascontiguousarray(arr.imag, dtype=np.float64),
        )

    if arr.dtype == object:
        items = arr.tolist()
        has_complex = any(
            isinstance(item, (complex, np.complexfloating)) for item in items
        )
        zr = np.empty(len(items), dtype=np.float64)
        zi = np.empty(len(items), dtype=np.float64)
        for i, item in enumerate(items):
            if _is_missing_scalar(item):
                zr[i] = np.nan
                zi[i] = np.nan if has_complex else 0.0
            elif isinstance(item, (complex, np.complexfloating)):
                zr[i], zi[i] = float(item.real), float(item.imag)
            else:
                zr[i], zi[i] = float(item), 0.0
        return zr, zi

    zr = np.ascontiguousarray(
        np.asarray(arr, dtype=np.float64).ravel(), dtype=np.float64
    )
    return zr, np.zeros(zr.shape, dtype=np.float64)


def _validate_pair_lengths(
    zr: np.ndarray, zi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if zr.shape != zi.shape:
        raise ValueError(
            f"z_real and z_imag must have equal length, got {zr.size} and {zi.size}"
        )
    return zr, zi


def _extract_from_table_or_mapping(obj: Any) -> tuple[np.ndarray, np.ndarray]:
    obj = unwrap_container(obj, unwrap_pint=False)
    if isinstance(obj, Mapping):
        col_map = {str(k).strip().lower(): k for k in obj}
    elif _is_pandas_dataframe(obj) or _is_polars_dataframe(obj):
        col_map = {str(c).strip().lower(): c for c in obj.columns}
    else:
        raise TypeError(
            f"unsupported tabular impedance container: {type(obj).__name__}"
        )

    for rk, xk in _REAL_COL_CANDIDATES:
        if rk in col_map and xk in col_map:
            return _validate_pair_lengths(
                _coerce_real_1d(_get_column(obj, col_map[rk])),
                _coerce_real_1d(_get_column(obj, col_map[xk])),
            )
    for zk in _COMPLEX_COL_CANDIDATES:
        if zk in col_map:
            return _coerce_complex_or_real_1d(_get_column(obj, col_map[zk]))

    non_freq = [orig for low, orig in col_map.items() if low not in _FREQ_COL_NAMES]
    if len(non_freq) == 2:
        return _validate_pair_lengths(
            _coerce_real_1d(_get_column(obj, non_freq[0])),
            _coerce_real_1d(_get_column(obj, non_freq[1])),
        )
    if len(non_freq) == 1:
        return _coerce_complex_or_real_1d(_get_column(obj, non_freq[0]))

    raise ValueError(
        "could not infer impedance columns from table/mapping; expected columns "
        "such as ('z_real', 'z_imag'), ('r', 'x'), or 'z'"
    )


def _extract_impedance_pair(z: Any) -> tuple[np.ndarray, np.ndarray]:
    z = unwrap_container(z, unwrap_pint=False)
    if isinstance(z, Mapping) or _is_pandas_dataframe(z) or _is_polars_dataframe(z):
        return _extract_from_table_or_mapping(z)

    if isinstance(z, tuple) and len(z) == 2:
        r_part, x_part = z
        if not isinstance(r_part, (complex, np.complexfloating)) and not isinstance(
            x_part, (complex, np.complexfloating)
        ):
            r_seq, x_seq = _is_1d_sequence_like(r_part), _is_1d_sequence_like(x_part)
            if r_seq and x_seq:
                return _validate_pair_lengths(
                    _coerce_real_1d(r_part), _coerce_real_1d(x_part)
                )
            if r_seq and _is_scalar_number(x_part):
                zr = _coerce_real_1d(r_part)
                fill = np.nan if _is_missing_scalar(x_part) else float(x_part)
                return zr, np.full(zr.shape, fill, dtype=np.float64)
            if x_seq and _is_scalar_number(r_part):
                zi = _coerce_real_1d(x_part)
                fill = np.nan if _is_missing_scalar(r_part) else float(r_part)
                return np.full(zi.shape, fill, dtype=np.float64), zi
            if _is_scalar_number(r_part) and _is_scalar_number(x_part):
                rv = np.nan if _is_missing_scalar(r_part) else float(r_part)
                xv = np.nan if _is_missing_scalar(x_part) else float(x_part)
                return (
                    np.asarray([rv], dtype=np.float64),
                    np.asarray([xv], dtype=np.float64),
                )

    if isinstance(z, np.ndarray) and z.ndim == 2:
        if np.issubdtype(z.dtype, np.complexfloating):
            if 1 in z.shape:
                return _coerce_complex_or_real_1d(z.ravel())
            raise ValueError(
                f"2D complex impedance array must be 1D or shape (N, 1), got {z.shape}"
            )
        if z.shape[1] == 2:
            return (
                np.ascontiguousarray(z[:, 0], dtype=np.float64),
                np.ascontiguousarray(z[:, 1], dtype=np.float64),
            )
        raise ValueError(
            f"2D real impedance array must have shape (N, 2) for (z_real, z_imag), got {z.shape}"
        )

    return _coerce_complex_or_real_1d(z)


def _format_freq(val: Any, unit: str | None = None) -> str:
    if _is_missing_scalar(val):
        return ""
    if isinstance(val, (str, bytes)):
        return val.decode() if isinstance(val, bytes) else val.strip()
    f = float(val)
    if not math.isfinite(f):
        return ""
    if unit is not None:
        clean = unit.strip()
        num = f"{f:.4g}"
        return f"{num} {clean}" if clean else num
    mag = abs(f)
    for threshold, scale, suffix in (
        (1e12, 1e-12, "THz"),
        (1e9, 1e-9, "GHz"),
        (1e6, 1e-6, "MHz"),
        (1e3, 1e-3, "kHz"),
    ):
        if mag >= threshold:
            return f"{f * scale:.4g} {suffix}"
    return f"{f:.4g} Hz"


def _is_sparse_freq_markers(obj: Any) -> bool:
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes)) or not obj:
        return False
    first = obj[0]
    return (
        isinstance(first, (tuple, list))
        and len(first) == 2
        and isinstance(first[0], (int, np.integer))
        and not isinstance(first[0], bool)
        and isinstance(first[1], str)
    )


def _resolve_frequency_annotations(
    *,
    zr: np.ndarray,
    zi: np.ndarray,
    z0: float,
    z_source: Any,
    freqs: Any | None,
    freq_markers: Sequence[tuple[int, str]] | Sequence[int] | Mapping[int, str] | None,
    freq_unit: str | None,
    max_freq_markers: int,
    show_start_marker: bool,
    show_end_marker: bool,
    start_label: str | None,
    end_label: str | None,
) -> tuple[list[tuple[int, str]] | None, str | None, str | None]:
    n = int(zr.size)
    eff_start, eff_end = start_label, end_label

    if freq_markers is None and (
        isinstance(freqs, Mapping) or _is_sparse_freq_markers(freqs)
    ):
        freq_markers, freqs = freqs, None

    freq_list: list[Any] | None = None
    if freqs is not None:
        raw_f = _get_column(z_source, freqs) if isinstance(freqs, str) else freqs
        arr_f = (
            np.asarray(np.ma.filled(raw_f, np.nan)).ravel()
            if isinstance(raw_f, np.ma.MaskedArray)
            else _to_numpy_1d(raw_f)
        )
        freq_list = arr_f.tolist()
        if len(freq_list) != n:
            raise ValueError(
                f"freqs length ({len(freq_list)}) does not match z length ({n})"
            )

    if freq_markers is not None:
        if isinstance(freq_markers, Mapping):
            return (
                [(int(i), str(lbl)) for i, lbl in freq_markers.items()],
                eff_start,
                eff_end,
            )
        items = list(freq_markers)
        if not items:
            return [], eff_start, eff_end
        if isinstance(items[0], (tuple, list)) and len(items[0]) == 2:
            return (
                [(int(i), str(lbl)) for i, lbl in items],
                eff_start,
                eff_end,
            )
        resolved = [
            (
                int(i),
                _format_freq(freq_list[int(i)], freq_unit)
                if (freq_list is not None and 0 <= int(i) < n)
                else f"#{int(i)}",
            )
            for i in items
        ]
        return resolved, eff_start, eff_end

    if freq_list is None or n == 0:
        return None, eff_start, eff_end

    valid_mask = np.isfinite(zr) & np.isfinite(zi)
    if math.isfinite(z0) and z0 > 0.0:
        rp1 = zr / z0 + 1.0
        xn = zi / z0
        denom = rp1 * rp1 + xn * xn
        valid_mask &= np.isfinite(denom) & (denom > _POLE_EPS)

    valid_indices = [int(i) for i in np.flatnonzero(valid_mask)]
    if not valid_indices:
        return None, eff_start, eff_end

    first_idx, last_idx = valid_indices[0], valid_indices[-1]
    if show_start_marker and eff_start is None:
        eff_start = _format_freq(freq_list[first_idx], freq_unit) or None
    if show_end_marker and eff_end is None and last_idx != first_idx:
        eff_end = _format_freq(freq_list[last_idx], freq_unit) or None

    k_max = max(0, int(max_freq_markers))
    interior = [
        idx
        for idx in valid_indices
        if not (show_start_marker and idx == first_idx)
        and not (show_end_marker and idx == last_idx)
    ]
    if k_max == 0 or not interior:
        return None, eff_start, eff_end

    if len(interior) <= k_max:
        chosen = interior
    else:
        pad_lo, pad_hi = int(show_start_marker), int(show_end_marker)
        lo, hi = (
            (-1 if show_start_marker else 0),
            (len(interior) if show_end_marker else len(interior) - 1),
        )
        positions = np.round(np.linspace(lo, hi, k_max + pad_lo + pad_hi)).astype(int)
        sel = positions[pad_lo : (-1 if show_end_marker else None)]
        chosen = list(
            dict.fromkeys(interior[int(min(max(p, 0), len(interior) - 1))] for p in sel)
        )

    auto_markers = [
        (idx, lbl) for idx in chosen if (lbl := _format_freq(freq_list[idx], freq_unit))
    ]
    return (auto_markers or None), eff_start, eff_end


def _validate_z0(z0: float) -> float:
    z0_f = float(z0)
    if not math.isfinite(z0_f) or z0_f <= 0.0:
        raise ValueError(
            f"characteristic impedance z0 must be finite and > 0, got {z0}"
        )
    return z0_f


def z_to_gamma(z: Any, z0: float = 1.0) -> np.ndarray:
    """Convert impedance ``z`` normalized by ``z0`` to reflection coefficient ``Gamma``."""
    z0_f = _validate_z0(z0)
    zr, zi = _extract_impedance_pair(z)
    rn, xn = zr / z0_f, zi / z0_f
    out = np.full(rn.shape, complex(np.nan, np.nan), dtype=np.complex128)

    for i in range(rn.size):
        r_val, x_val = float(rn[i]), float(xn[i])
        if math.isnan(r_val) or math.isnan(x_val):
            continue
        if math.isinf(r_val) or math.isinf(x_val):
            out[i] = 1.0 + 0.0j
            continue
        scale = max(abs(r_val), abs(x_val))
        inv = 1.0 / scale if scale > 1e100 else 1.0
        rs, xs = r_val * inv, x_val * inv
        rp = rs + inv
        denom = rp * rp + xs * xs
        if denom > _POLE_EPS and math.isfinite(denom):
            out[i] = complex(
                ((rs - inv) * rp + xs * xs) / denom, (2.0 * xs * inv) / denom
            )
    return out


def gamma_to_z(gamma: Any, z0: float = 1.0) -> np.ndarray:
    """Convert reflection coefficient ``Gamma`` back to impedance ``z``."""
    z0_f = _validate_z0(z0)
    gr, gi = _extract_impedance_pair(gamma)
    out = np.full(gr.shape, complex(np.nan, np.nan), dtype=np.complex128)
    for i in range(gr.size):
        g_re, g_im = float(gr[i]), float(gi[i])
        if not (math.isfinite(g_re) and math.isfinite(g_im)):
            continue
        om = 1.0 - g_re
        denom = om * om + g_im * g_im
        if denom > _POLE_EPS and math.isfinite(denom):
            r_norm = (om * (1.0 + g_re) - g_im * g_im) / denom
            x_norm = (2.0 * g_im) / denom
            if math.isfinite(r_norm) and math.isfinite(x_norm):
                out[i] = complex(z0_f * r_norm, z0_f * x_norm)
    return out


def y_to_gamma(y: Any, y0: float = 1.0) -> np.ndarray:
    """Convert admittance ``y`` normalized by ``y0`` to reflection coefficient ``Gamma``."""
    return -z_to_gamma(y, z0=y0)


def vswr_from_gamma(gamma: Any) -> np.ndarray:
    """Compute voltage standing wave ratio ``(1 + |Gamma|) / (1 - |Gamma|)``."""
    gr, gi = _extract_impedance_pair(gamma)
    out = np.full(gr.shape, np.nan, dtype=np.float64)
    for i in range(gr.size):
        g_re, g_im = float(gr[i]), float(gi[i])
        if math.isfinite(g_re) and math.isfinite(g_im):
            mag = math.hypot(g_re, g_im)
            if math.isfinite(mag):
                denom = 1.0 - mag
                out[i] = math.inf if denom <= 1e-15 else (1.0 + mag) / denom
    return out


def _outward_alignment(ux: float, uy: float) -> tuple[str, str]:
    ha = "left" if ux > 0.15 else ("right" if ux < -0.15 else "center")
    va = "bottom" if uy > 0.15 else ("top" if uy < -0.15 else "center")
    return ha, va


def _emit_smith_labels(
    ax: Any,
    handle: Any,
    axes_id: int,
    *,
    r_vals: Sequence[float] | np.ndarray,
    x_vals: Sequence[float] | np.ndarray,
    vswr_vals: Sequence[float] | np.ndarray | None,
    show_vswr_labels: bool,
    label_color: str | None,
    vswr_color: str | None,
    label_fontsize: float,
) -> None:
    """Place Smith chart labels with crisp white/theme halos behind R and VSWR text."""
    is_dark, bg_hex, theme_lbl, _ = inspect_axes_theme(handle, axes_id)
    eff_lbl_col = label_color or theme_lbl
    eff_vswr_col = vswr_color or ("#f59e0b" if is_dark else "#d95f2b")
    eff_fs = (
        label_fontsize
        if (math.isfinite(label_fontsize) and label_fontsize > 0)
        else 7.8
    )
    halo_bbox = {
        "facecolor": bg_hex if is_dark else "white",
        "edgecolor": "none",
        "alpha": 0.82,
        "pad": 1.0,
    }

    if show_vswr_labels and vswr_vals is not None:
        vswr_fs = max(6.0, eff_fs * 0.9)
        for s_raw in vswr_vals:
            s = float(s_raw)
            if not math.isfinite(s) or s <= 1.0:
                continue
            rho = (s - 1.0) / (s + 1.0)
            if 1e-9 < rho < 1.0:
                ax.text(
                    0.0,
                    -rho - 0.018,
                    f"VSWR {fmt_clean_number(s)}",
                    color=eff_vswr_col,
                    fontsize=vswr_fs,
                    ha="center",
                    va="top",
                    bbox=halo_bbox,
                )

    ax.text(
        -1.06, 0.0, "0", color=eff_lbl_col, fontsize=eff_fs, ha="right", va="center"
    )
    ax.text(1.06, 0.0, "∞", color=eff_lbl_col, fontsize=eff_fs, ha="left", va="center")

    for r_raw in r_vals:
        r = float(r_raw)
        if not math.isfinite(r) or r <= 0.0:
            continue
        gr = (r - 1.0) / (r + 1.0)
        if math.isfinite(gr):
            ax.text(
                gr - 0.018,
                0.022,
                fmt_clean_number(r),
                color=eff_lbl_col,
                fontsize=eff_fs,
                ha="right",
                va="bottom",
                bbox=halo_bbox,
            )

    rim_r = 1.065
    for x_raw in x_vals:
        x = float(x_raw)
        if not math.isfinite(x) or abs(x) <= 1e-12:
            continue
        denom = 1.0 + x * x
        u, v = (x * x - 1.0) / denom, (2.0 * x) / denom
        if math.isfinite(u) and math.isfinite(v):
            ha, va = _outward_alignment(u, v)
            prefix = "+j" if x > 0.0 else "-j"
            ax.text(
                u * rim_r,
                v * rim_r,
                f"{prefix}{fmt_clean_number(abs(x))}",
                color=eff_lbl_col,
                fontsize=eff_fs,
                ha=ha,
                va=va,
            )


def smith_grid(
    ax: Any,
    admittance: bool = False,
    vswr: float | Sequence[float] | np.ndarray | Any | None = None,
    *,
    resistance_circles: Sequence[float] | np.ndarray | Any | None = None,
    reactance_arcs: Sequence[float] | np.ndarray | Any | None = None,
    show_labels: bool = True,
    show_vswr_labels: bool = True,
    border_color: Any = None,
    border_linewidth: float = 1.25,
    grid_color: Any = None,
    grid_linewidth: float = 0.65,
    grid_alpha: float = 0.65,
    admittance_color: Any = None,
    admittance_linewidth: float = 0.55,
    admittance_linestyle: str = "--",
    admittance_alpha: float = 0.38,
    vswr_color: Any = None,
    vswr_linewidth: float = 0.85,
    vswr_linestyle: str = "--",
    vswr_alpha: float = 0.78,
    label_color: Any = None,
    label_fontsize: float = 7.8,
    curve_samples: int = 160,
    admittance_grid: bool | None = None,
    vswr_circles: float | Sequence[float] | np.ndarray | Any | None = None,
) -> Any:
    """Configure ``ax`` as a Smith chart and render its impedance/admittance grid."""
    handle, axes_id = _require_axes(ax)
    eff_admittance = bool(admittance if admittance_grid is None else admittance_grid)
    r_arr = _coerce_optional_float_seq(resistance_circles, name="resistance_circles")
    x_arr = _coerce_optional_float_seq(reactance_arcs, name="reactance_arcs")
    vswr_arr = _coerce_optional_float_seq(
        first_not_none(vswr_circles, vswr), name="vswr"
    )
    eff_vswr_color = _normalize_color(vswr_color)
    eff_label_color = _normalize_color(label_color)
    want_labels = bool(show_labels)

    handle.add_smith_grid(
        axes_id,
        resistance_circles=r_arr,
        reactance_arcs=x_arr,
        admittance_grid=eff_admittance,
        vswr_circles=vswr_arr,
        show_labels=False,
        show_vswr_labels=False,
        border_color=_normalize_color(border_color),
        border_linewidth=float(border_linewidth),
        grid_color=_normalize_color(grid_color),
        grid_linewidth=float(grid_linewidth),
        grid_alpha=float(grid_alpha),
        admittance_color=_normalize_color(admittance_color),
        admittance_linewidth=float(admittance_linewidth),
        admittance_linestyle=_normalize_linestyle(admittance_linestyle),
        admittance_alpha=float(admittance_alpha),
        vswr_color=eff_vswr_color,
        vswr_linewidth=float(vswr_linewidth),
        vswr_linestyle=_normalize_linestyle(vswr_linestyle),
        vswr_alpha=float(vswr_alpha),
        label_color=eff_label_color,
        label_fontsize=float(label_fontsize),
        curve_samples=max(24, int(curve_samples)),
    )

    if want_labels:
        handle.format_axes(axes_id, xlim=(-1.24, 1.24), ylim=(-1.24, 1.24))
        _emit_smith_labels(
            ax,
            handle,
            axes_id,
            r_vals=DEFAULT_RESISTANCE_CIRCLES if r_arr is None else r_arr,
            x_vals=DEFAULT_REACTANCE_ARCS if x_arr is None else x_arr,
            vswr_vals=vswr_arr,
            show_vswr_labels=bool(show_vswr_labels),
            label_color=eff_label_color,
            vswr_color=eff_vswr_color,
            label_fontsize=float(label_fontsize),
        )
    return ax


def smith_impedance(
    ax: Any,
    z: Any,
    z0: float = 50.0,
    freqs: Any | None = None,
    *,
    color: Any = None,
    linewidth: float = 1.8,
    linestyle: str = "-",
    alpha: float = 0.95,
    label: str | None = None,
    marker: str | None = "none",
    markersize: float = 4.0,
    freq_markers: Sequence[tuple[int, str]]
    | Sequence[int]
    | Mapping[int, str]
    | None = None,
    freq_unit: str | None = None,
    max_freq_markers: int = 4,
    freq_marker_size: float = 36.0,
    freq_marker_shape: str = "o",
    freq_label_fontsize: float = 7.8,
    show_start_marker: bool = True,
    show_end_marker: bool = True,
    endpoint_marker_size: float = 48.0,
    start_label: str | None = None,
    end_label: str | None = None,
    zorder: int | None = None,
    lw: float | None = None,
    ls: str | None = None,
) -> np.ndarray:
    """Plot a complex impedance sweep ``z`` normalized by ``z0`` onto a Smith chart."""
    handle, axes_id = _require_axes(ax)
    z0_f = float(z0)
    zr, zi = _extract_impedance_pair(z)
    resolved_markers, eff_start_lbl, eff_end_lbl = _resolve_frequency_annotations(
        zr=zr,
        zi=zi,
        z0=z0_f,
        z_source=z,
        freqs=freqs,
        freq_markers=freq_markers,
        freq_unit=freq_unit,
        max_freq_markers=max_freq_markers,
        show_start_marker=bool(show_start_marker),
        show_end_marker=bool(show_end_marker),
        start_label=start_label,
        end_label=end_label,
    )

    gammas = handle.add_smith_impedance(
        axes_id,
        zr,
        zi,
        z0=z0_f,
        color=_normalize_color(color),
        linewidth=float(first_not_none(lw, linewidth)),
        linestyle=_normalize_linestyle(first_not_none(ls, linestyle)),
        alpha=float(alpha),
        label=label,
        marker=_normalize_marker(marker),
        markersize=float(markersize),
        freq_markers=resolved_markers,
        freq_marker_size=float(freq_marker_size),
        freq_marker_shape=_normalize_marker(freq_marker_shape),
        freq_label_fontsize=float(freq_label_fontsize),
        show_start_marker=bool(show_start_marker),
        show_end_marker=bool(show_end_marker),
        endpoint_marker_size=float(endpoint_marker_size),
        start_label=eff_start_lbl,
        end_label=eff_end_lbl,
        zorder=int(zorder) if zorder is not None else None,
    )
    if not gammas:
        return np.empty(0, dtype=np.complex128)
    g_arr = np.asarray(gammas, dtype=np.float64)
    return np.ascontiguousarray(g_arr[:, 0] + 1j * g_arr[:, 1], dtype=np.complex128)
