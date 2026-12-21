"""Skew-T log-P atmospheric thermodynamic diagram helpers for Plotato.

Wraps Plotato's native Rust Skew-T log-P primitives (``add_skewt_grid`` and
``add_skewt_sounding``) for NumPy, Pandas, Polars, PyArrow, and Python sequences.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

from ._common import (
    coerce_1d_float64 as _coerce_1d_float64,
    coerce_single_color_str as _coerce_color,
    fmt_clean_number,
    inspect_axes_theme,
    mark_user_bounds,
    maybe_add_guides,
    unwrap_axes,
)

if TYPE_CHECKING:
    from ..axes import Axes

ArrayLike1D: TypeAlias = Sequence[float | int | None] | npt.NDArray[Any] | Any
ArrayOrColumn: TypeAlias = ArrayLike1D | str
ColorLike: TypeAlias = str | Sequence[float] | npt.NDArray[Any]

_SKEW_LN_SCALE_C: float = 38.0
_MAX_SKEW_DEG: float = 80.0
_KELVIN_OFFSET: float = 273.15
_KAPPA: float = 0.2854


class SkewTSoundingSummary(TypedDict):
    """Thermodynamic diagnostic summary returned by :func:`skewt_sounding`."""

    cape_j_kg: float
    cin_j_kg: float
    lcl_pressure_hpa: float | None
    lcl_temp_c: float | None
    lfc_pressure_hpa: float | None
    el_pressure_hpa: float | None
    n_valid_levels: int


def _skew_transform(
    val: Any,
    pressure: Any,
    *,
    p_ref: float,
    skew_deg: float,
    sign: float,
) -> npt.NDArray[np.float64]:
    v_arr, p_arr = np.broadcast_arrays(
        np.asarray(val, dtype=np.float64),
        np.asarray(pressure, dtype=np.float64),
    )
    p_ref_f = float(p_ref)
    deg = float(skew_deg)
    if not (math.isfinite(p_ref_f) and p_ref_f > 0.0 and math.isfinite(deg)):
        return np.full(v_arr.shape, np.nan, dtype=np.float64)
    clamped = max(-_MAX_SKEW_DEG, min(_MAX_SKEW_DEG, deg))
    slope = _SKEW_LN_SCALE_C * math.tan(math.radians(clamped))
    valid = np.isfinite(v_arr) & np.isfinite(p_arr) & (p_arr > 0.0)
    out = np.full(v_arr.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        out[valid] = v_arr[valid] + sign * slope * np.log(p_ref_f / p_arr[valid])
    return out


def skew_x(
    temperature: Any,
    pressure: Any,
    *,
    p_ref: float = 1000.0,
    skew_deg: float = 45.0,
) -> npt.NDArray[np.float64]:
    """Transform ``(temperature, pressure)`` into Skew-T horizontal plot coordinates."""
    return _skew_transform(
        temperature, pressure, p_ref=p_ref, skew_deg=skew_deg, sign=1.0
    )


def inv_skew_x(
    x: Any,
    pressure: Any,
    *,
    p_ref: float = 1000.0,
    skew_deg: float = 45.0,
) -> npt.NDArray[np.float64]:
    """Invert :func:`skew_x` to recover temperature in degrees Celsius from ``(x, pressure)``."""
    return _skew_transform(x, pressure, p_ref=p_ref, skew_deg=skew_deg, sign=-1.0)


def _bolton_lcl(
    p0_hpa: float, temp_c: float, dewpoint_c: float
) -> tuple[float, float] | None:
    """Compute Bolton (1980) Lifting Condensation Level ``(p_lcl_hpa, t_lcl_c)``."""
    if not (
        math.isfinite(p0_hpa)
        and p0_hpa > 0.0
        and math.isfinite(temp_c)
        and math.isfinite(dewpoint_c)
    ):
        return None
    td_c = min(dewpoint_c, temp_c)
    t_k = temp_c + _KELVIN_OFFSET
    td_k = td_c + _KELVIN_OFFSET
    if t_k <= 56.0 or td_k <= 56.0:
        return None
    inv_term = 1.0 / (td_k - 56.0) + math.log(t_k / td_k) / 800.0
    if not math.isfinite(inv_term) or inv_term <= 0.0:
        return None
    t_lcl_k = 1.0 / inv_term + 56.0
    p_lcl = p0_hpa * (t_lcl_k / t_k) ** (1.0 / _KAPPA)
    if not (math.isfinite(p_lcl) and p_lcl > 0.0):
        return None
    return (p_lcl, t_lcl_k - _KELVIN_OFFSET)


def _surface_lcl(
    p_arr: npt.NDArray[np.float64],
    t_arr: npt.NDArray[np.float64],
    td_arr: npt.NDArray[np.float64] | None,
) -> tuple[float, float] | None:
    if td_arr is None or p_arr.size == 0 or td_arr.size != p_arr.size:
        return None
    valid = (
        np.isfinite(p_arr)
        & (p_arr > 0.0)
        & np.isfinite(t_arr)
        & (t_arr > -_KELVIN_OFFSET)
        & np.isfinite(td_arr)
        & (td_arr > -_KELVIN_OFFSET)
    )
    if not np.any(valid):
        return None
    idxs = np.flatnonzero(valid)
    surf_i = int(idxs[int(np.argmax(p_arr[idxs]))])
    return _bolton_lcl(
        float(p_arr[surf_i]), float(t_arr[surf_i]), float(td_arr[surf_i])
    )


def _emit_clamped_lcl_marker(
    ax: Any,
    handle: Any,
    axes_id: int,
    p_lcl: float,
    t_lcl: float,
    *,
    p_ref: float,
    skew_deg: float,
    tlim: tuple[float, float] | None,
    parcel_color: str | None,
    zorder: int,
) -> None:
    """Draw the LCL diamond marker and margin-safe label (flipping left near right spine)."""
    lx = float(skew_x(t_lcl, p_lcl, p_ref=p_ref, skew_deg=skew_deg))
    if not (math.isfinite(lx) and math.isfinite(p_lcl) and p_lcl > 0.0):
        return

    is_dark, bg_hex, _, spec_xlim = inspect_axes_theme(handle, axes_id)
    eff_parcel_col = parcel_color or ("#e5e7eb" if is_dark else "#1f2937")
    x_min, x_max = tlim or spec_xlim or (-40.0, 50.0)
    if x_max < x_min:
        x_min, x_max = x_max, x_min
    x_span = max(1e-6, x_max - x_min)

    handle.add_scatter(
        axes_id,
        np.array([lx], dtype=np.float64),
        np.array([p_lcl], dtype=np.float64),
        sizes=[34.0],
        color=eff_parcel_col,
        marker="D",
        edgecolor=bg_hex,
        edgewidth=1.0,
        alpha=1.0,
        label=None,
        zorder=int(zorder) + 4,
    )

    offset = min(2.2, 0.03 * x_span)
    edge_pad = 0.03 * x_span
    if lx > x_max - 0.30 * x_span:
        x_lbl = max(x_min + edge_pad, min(lx - offset, x_max - edge_pad))
        ha = "right"
    else:
        x_lbl = min(x_max - edge_pad, max(lx + offset, x_min + edge_pad))
        ha = "left"

    label_text = f"LCL ({fmt_clean_number(p_lcl, decimals=2, int_tol=1e-6)} hPa)"
    ax.text(
        x_lbl,
        p_lcl,
        label_text,
        color=eff_parcel_col,
        fontsize=7.5,
        ha=ha,
        va="center",
        weight="bold",
        border=True,
        bordercolor=bg_hex,
        borderwidth=1.4,
    )


def skewt_grid(
    ax: Axes,
    p_min: float = 100.0,
    p_max: float = 1050.0,
    *,
    p_ref: float = 1000.0,
    skew_deg: float = 45.0,
    tlim: tuple[float, float] | Sequence[float] = (-40.0, 50.0),
    pressure_levels: ArrayLike1D | None = None,
    isotherms: ArrayLike1D | None = None,
    dry_adiabats: ArrayLike1D | None = None,
    moist_adiabats: ArrayLike1D | None = None,
    mixing_ratios: ArrayLike1D | None = None,
    mixing_ratio_p_top: float = 400.0,
    show_isobars: bool = True,
    show_isotherms: bool = True,
    highlight_zero_isotherm: bool = True,
    show_dry_adiabats: bool = True,
    show_moist_adiabats: bool = True,
    show_mixing_ratios: bool = True,
    show_labels: bool = True,
    curve_steps: int = 80,
    isobar_color: ColorLike | None = None,
    isotherm_color: ColorLike | None = None,
    zero_isotherm_color: ColorLike | None = None,
    dry_adiabat_color: ColorLike | None = None,
    moist_adiabat_color: ColorLike | None = None,
    mixing_ratio_color: ColorLike | None = None,
    label_fontsize: float = 7.0,
) -> Axes:
    """Configure ``ax`` as a Skew-T log-P diagram with thermodynamic reference lines."""
    handle, axes_id = unwrap_axes(ax)
    tlim_pair = tuple(float(v) for v in tlim)
    if len(tlim_pair) != 2:
        raise ValueError(f"tlim must contain exactly 2 values, got {len(tlim_pair)}")

    p_top, p_bottom = float(p_min), float(p_max)
    p_ref_f, skew_deg_f = float(p_ref), float(skew_deg)

    def _opt_1d(arr: Any, name: str) -> npt.NDArray[np.float64] | None:
        return _coerce_1d_float64(arr, name=name) if arr is not None else None

    handle.add_skewt_grid(
        axes_id,
        p_bottom=p_bottom,
        p_top=p_top,
        p_ref=p_ref_f,
        skew_deg=skew_deg_f,
        tlim=(tlim_pair[0], tlim_pair[1]),
        pressure_levels=_opt_1d(pressure_levels, "pressure_levels"),
        isotherms=_opt_1d(isotherms, "isotherms"),
        dry_adiabats=_opt_1d(dry_adiabats, "dry_adiabats"),
        moist_adiabats=_opt_1d(moist_adiabats, "moist_adiabats"),
        mixing_ratios=_opt_1d(mixing_ratios, "mixing_ratios"),
        mixing_ratio_p_top=float(mixing_ratio_p_top),
        show_isobars=bool(show_isobars),
        show_isotherms=bool(show_isotherms),
        highlight_zero_isotherm=bool(highlight_zero_isotherm),
        show_dry_adiabats=bool(show_dry_adiabats),
        show_moist_adiabats=bool(show_moist_adiabats),
        show_mixing_ratios=bool(show_mixing_ratios),
        show_labels=bool(show_labels),
        curve_steps=max(1, int(curve_steps)),
        isobar_color=_coerce_color(isobar_color),
        isotherm_color=_coerce_color(isotherm_color),
        zero_isotherm_color=_coerce_color(zero_isotherm_color),
        dry_adiabat_color=_coerce_color(dry_adiabat_color),
        moist_adiabat_color=_coerce_color(moist_adiabat_color),
        mixing_ratio_color=_coerce_color(mixing_ratio_color),
        label_fontsize=float(label_fontsize),
    )

    ax._skewt_cfg = {
        "p_min": p_top,
        "p_max": p_bottom,
        "p_ref": p_ref_f,
        "skew_deg": skew_deg_f,
        "tlim": (tlim_pair[0], tlim_pair[1]),
    }
    mark_user_bounds(ax, invert_y=True)
    return ax


def skewt_sounding(
    ax: Axes,
    pressure: ArrayOrColumn,
    temperature: ArrayOrColumn,
    dewpoint: ArrayOrColumn | None = None,
    parcel: bool = False,
    shade_cape: bool = False,
    *,
    shade_cin: bool = False,
    lcl_marker: bool = False,
    data: Any = None,
    p_ref: float | None = None,
    skew_deg: float | None = None,
    temp_color: ColorLike | None = None,
    dewpoint_color: ColorLike | None = None,
    parcel_color: ColorLike | None = None,
    cape_color: ColorLike | None = None,
    cin_color: ColorLike | None = None,
    cape_alpha: float = 0.22,
    cin_alpha: float = 0.18,
    linewidth: float = 2.0,
    parcel_linewidth: float = 1.4,
    show_legend: bool = True,
    temp_label: str | None = None,
    dewpoint_label: str | None = None,
    parcel_label: str | None = None,
    zorder: int = 10,
    legend: Any = None,
    legend_kw: dict[str, Any] | None = None,
) -> SkewTSoundingSummary:
    """Plot an atmospheric sounding profile on a Skew-T log-P ``Axes``."""
    handle, axes_id = unwrap_axes(ax)
    grid_cfg = getattr(ax, "_skewt_cfg", None)
    cfg_map = grid_cfg if isinstance(grid_cfg, Mapping) else {}
    eff_p_ref = float(p_ref if p_ref is not None else cfg_map.get("p_ref", 1000.0))
    eff_skew_deg = float(
        skew_deg if skew_deg is not None else cfg_map.get("skew_deg", 45.0)
    )
    eff_parcel_color = _coerce_color(parcel_color)

    p_arr = _coerce_1d_float64(pressure, data=data, name="pressure")
    t_arr = _coerce_1d_float64(temperature, data=data, name="temperature")
    td_arr = (
        _coerce_1d_float64(dewpoint, data=data, name="dewpoint")
        if dewpoint is not None
        else None
    )

    summary: SkewTSoundingSummary = handle.add_skewt_sounding(
        axes_id,
        p_arr,
        t_arr,
        dewpoint_c=td_arr,
        p_ref=eff_p_ref,
        skew_deg=eff_skew_deg,
        temp_color=_coerce_color(temp_color),
        dewpoint_color=_coerce_color(dewpoint_color),
        parcel_color=eff_parcel_color,
        cape_color=_coerce_color(cape_color),
        cin_color=_coerce_color(cin_color),
        cape_alpha=float(cape_alpha),
        cin_alpha=float(cin_alpha),
        linewidth=float(linewidth),
        parcel_linewidth=float(parcel_linewidth),
        show_parcel=bool(parcel),
        shade_cape=bool(shade_cape),
        shade_cin=bool(shade_cin),
        show_lcl_marker=False,
        show_legend=bool(show_legend),
        temp_label=str(temp_label) if temp_label is not None else None,
        dewpoint_label=str(dewpoint_label) if dewpoint_label is not None else None,
        parcel_label=str(parcel_label) if parcel_label is not None else None,
        zorder=int(zorder),
    )

    if lcl_marker:
        p_lcl = summary.get("lcl_pressure_hpa")
        t_lcl = summary.get("lcl_temp_c")
        if p_lcl is None or t_lcl is None:
            lcl_pair = _surface_lcl(p_arr, t_arr, td_arr)
            if lcl_pair is not None:
                p_lcl, t_lcl = lcl_pair
                summary["lcl_pressure_hpa"] = p_lcl
                summary["lcl_temp_c"] = t_lcl
        if p_lcl is not None and t_lcl is not None:
            tlim_cfg = cfg_map.get("tlim")
            tlim_pair = (
                (float(tlim_cfg[0]), float(tlim_cfg[1]))
                if isinstance(tlim_cfg, (tuple, list)) and len(tlim_cfg) == 2
                else None
            )
            _emit_clamped_lcl_marker(
                ax,
                handle,
                axes_id,
                float(p_lcl),
                float(t_lcl),
                p_ref=eff_p_ref,
                skew_deg=eff_skew_deg,
                tlim=tlim_pair,
                parcel_color=eff_parcel_color,
                zorder=int(zorder),
            )

    if legend is not None and legend is not False:
        maybe_add_guides(ax, None, legend=legend, legend_kw=legend_kw)

    return summary


__all__ = [
    "SkewTSoundingSummary",
    "inv_skew_x",
    "skew_x",
    "skewt_grid",
    "skewt_sounding",
]
