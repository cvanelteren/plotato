"""Coordinate transforms and input normalization helpers for Smith charts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast
from .._typing import ArrayLike, LineStyleLike, MarkerLike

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
)
from ._common import (
    is_missing_scalar as _is_missing_scalar,
)
from ._common import (
    unwrap_container,
)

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


def _normalize_linestyle(linestyle: LineStyleLike) -> str:
    if linestyle is None:
        return "none"
    if isinstance(linestyle, str):
        return _LINESTYLE_ALIASES.get(linestyle.strip().lower(), linestyle)
    raise TypeError(f"linestyle must be a str or None, got {type(linestyle).__name__}")


def _normalize_marker(marker: MarkerLike | None) -> str:
    if marker is None:
        return "none"
    if isinstance(marker, str):
        stripped = marker.strip()
        if stripped.lower() == "none":
            return "none"
        return _MARKER_ALIASES.get(stripped, stripped)
    raise TypeError(f"marker must be a str or None, got {type(marker).__name__}")


def _is_scalar_number(val: object) -> bool:
    return isinstance(
        val, (int, float, complex, np.number, bool)
    ) or _is_missing_scalar(val)


def _is_1d_sequence_like(val: object) -> bool:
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


def _coerce_real_1d(val: object) -> np.ndarray:
    try:
        return _common_coerce_1d_float64(
            val, name="values", ravel_nd=True, reject_complex=True
        )
    except TypeError as exc:
        if "real-valued" in str(exc):
            raise ValueError(str(exc)) from exc
        raise


def _coerce_optional_float_seq(val: object, *, name: str) -> np.ndarray | None:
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
            np.ascontiguousarray(np.real(arr), dtype=np.float64),
            np.ascontiguousarray(np.imag(arr), dtype=np.float64),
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


def _extract_impedance_pair(z: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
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


def _is_sparse_freq_markers(obj: object) -> bool:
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
        raw_list = arr_f.tolist()
        freq_list = raw_list if isinstance(raw_list, list) else [raw_list]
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
        items: list[Any] = list(freq_markers)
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


def z_to_gamma(z: ArrayLike, z0: float = 1.0) -> np.ndarray:
    """Convert impedance ``z`` normalized by ``z0`` to reflection coefficient ``Gamma``.

    Evaluates the Mobius transform ``Gamma = (z / z0 - 1) / (z / z0 + 1)``
    with overflow-safe scaling for large impedances and exact handling of
    open-circuit infinity (mapping ``inf`` to ``1 + 0j``).

    Parameters
    ----------
    z : complex, float, array-like, tuple, Mapping, or DataFrame
        Complex impedance(s) in ohms (or already normalized when ``z0=1.0``).
        Accepts a scalar, 1D complex array/sequence, ``(z_real, z_imag)``
        tuple, ``(N, 2)`` real array, dict, or pandas/Polars DataFrame with
        columns such as ``('z_real', 'z_imag')``, ``('r', 'x')``, or ``'z'``.
    z0 : float, default 1.0
        Positive finite characteristic system impedance in ohms (e.g. ``50.0``
        or ``75.0`` Ohm for RF systems; ``1.0`` for already-normalized
        impedances).

    Returns
    -------
    numpy.ndarray
        1D ``complex128`` array of complex reflection coefficients ``Gamma``
        inside the closed unit disk ``|Gamma| <= 1`` for passive loads.

    Raises
    ------
    ValueError
        If ``z0`` is non-positive or non-finite, or if ``z`` cannot be parsed
        into real/imaginary impedance pairs.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import smith_grid, z_to_gamma
    >>> freqs = np.linspace(1.0e9, 4.0e9, 80)
    >>> z_load = 35.0 + 1j * (2.0 * np.pi * freqs * 4.5e-9 - 1.0 / (2.0 * np.pi * freqs * 1.2e-12))
    >>> gamma = z_to_gamma(z_load, z0=50.0)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> smith_grid(ax, vswr=[1.5, 2.0])
    >>> ax.plot(gamma.real, gamma.imag, color="#1d4ed8", linewidth=1.8)
    >>> fig.save("smith_z_to_gamma.svg")
    """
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
    r"""Convert reflection coefficient ``Gamma`` back to impedance ``z``.

    Evaluates the inverse Mobius transform
    ``z = z0 * (1 + Gamma) / (1 - Gamma)`` for each complex reflection
    coefficient sample.

    Parameters
    ----------
    gamma : complex, float, array-like, tuple, Mapping, or DataFrame
        Complex reflection coefficient(s) ``Gamma`` (e.g. measured VNA
        ``S11``). Accepts a scalar, 1D complex array/sequence, ``(re, im)``
        tuple, ``(N, 2)`` real array, dict, or pandas/Polars DataFrame.
    z0 : float, default 1.0
        Positive finite characteristic impedance in ohms (e.g. ``50.0`` Ohm).

    Returns
    -------
    numpy.ndarray
        1D ``complex128`` array of impedances ``z = R + j X`` in ohms (with
        ``nan + nanj`` at the ``Gamma = 1`` open-circuit pole).

    Raises
    ------
    ValueError
        If ``z0`` is non-positive or non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import gamma_to_z
    >>> phi = np.linspace(-np.pi, np.pi, 100)
    >>> s11 = 0.35 * np.exp(1j * phi)
    >>> z_in = gamma_to_z(s11, z0=50.0)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> ax.plot(z_in.real, z_in.imag, color="#0f766e")
    >>> ax.format(xlabel=r"Resistance ($R$, $\Omega$)", ylabel=r"Reactance ($X$, $\Omega$)")
    >>> fig.save("smith_gamma_to_z.svg")
    """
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


def y_to_gamma(y: object, y0: float = 1.0) -> np.ndarray:
    """Convert admittance ``y`` normalized by ``y0`` to reflection coefficient ``Gamma``.

    Evaluates ``Gamma = -(y / y0 - 1) / (y / y0 + 1) = (y0 - y) / (y0 + y)``
    corresponding to a 180-degree rotation of the impedance Smith chart.

    Parameters
    ----------
    y : complex, float, array-like, tuple, Mapping, or DataFrame
        Complex admittance(s) ``Y = G + j B`` in siemens (S), or normalized
        admittance when ``y0=1.0``. Accepts a scalar, 1D complex array,
        ``(G, B)`` tuple, ``(N, 2)`` array, dict, or DataFrame.
    y0 : float, default 1.0
        Positive finite characteristic admittance in siemens (e.g. ``0.02`` S
        for a 50 Ohm line; ``1.0`` for normalized admittances).

    Returns
    -------
    numpy.ndarray
        1D ``complex128`` array of reflection coefficients ``Gamma``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import smith_grid, y_to_gamma
    >>> b_sus = np.linspace(-0.04, 0.04, 80)
    >>> y_stub = 0.02 + 1j * b_sus
    >>> gamma = y_to_gamma(y_stub, y0=0.02)
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> smith_grid(ax, admittance=True)
    >>> ax.plot(gamma.real, gamma.imag, color="#dc2626", linewidth=1.8)
    >>> fig.save("smith_y_to_gamma.svg")
    """
    return -z_to_gamma(cast("ArrayLike", y), z0=y0)


def vswr_from_gamma(gamma: Any) -> np.ndarray:
    r"""Compute voltage standing wave ratio ``(1 + |Gamma|) / (1 - |Gamma|)``.

    Parameters
    ----------
    gamma : complex, float, array-like, tuple, Mapping, or DataFrame
        Complex reflection coefficient(s) ``Gamma`` (such as VNA ``S11``).
        Accepts a scalar, 1D complex array/sequence, ``(re, im)`` tuple,
        ``(N, 2)`` array, dict, or pandas/Polars DataFrame.

    Returns
    -------
    numpy.ndarray
        1D ``float64`` array of dimensionless VSWR values in ``[1.0, inf]``
        (``inf`` when ``|Gamma| >= 1``, ``nan`` for non-finite inputs).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import vswr_from_gamma, z_to_gamma
    >>> freqs_ghz = np.linspace(1.8, 3.2, 120)
    >>> z_ant = 50.0 + 1j * 32.0 * (freqs_ghz - 2.45) / 0.35
    >>> vswr = vswr_from_gamma(z_to_gamma(z_ant, z0=50.0))
    >>> fig, ax = plt.subplots(refwidth=3.8)
    >>> ax.plot(freqs_ghz, vswr, color="#7c3aed")
    >>> ax.format(xlabel="Frequency ($f$, GHz)", ylabel=r"Standing wave ratio ($\mathrm{VSWR}$)")
    >>> fig.save("smith_vswr_curve.svg")
    """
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
