"""Skew-T log-P atmospheric thermodynamic diagram helpers for Plotato.

Wraps Plotato's native Rust Skew-T log-P primitives (``add_skewt_grid`` and
``add_skewt_sounding``) for NumPy, Pandas, Polars, PyArrow, and Python sequences.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict
from .._typing import ArrayLike, DataContainer, GuidePlacement

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost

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

ArrayLike1D: TypeAlias = Sequence[float | int | None] | np.ndarray | Any
ArrayOrColumn: TypeAlias = ArrayLike1D | str
ColorLike: TypeAlias = str | Sequence[float] | np.ndarray

_SKEW_LN_SCALE_C: float = 38.0
_MAX_SKEW_DEG: float = 80.0
_KELVIN_OFFSET: float = 273.15
_KAPPA: float = 0.2854


class SkewTSoundingSummary(TypedDict):
    """Thermodynamic diagnostic summary returned by :func:`skewt_sounding`.

    Attributes
    ----------
    cape_j_kg : float
        Surface-based Convective Available Potential Energy (CAPE) in J/kg.
    cin_j_kg : float
        Surface-based Convective Inhibition (CIN) in J/kg (non-positive or
        magnitude per parcel integration).
    lcl_pressure_hpa : float or None
        Lifting Condensation Level (LCL) pressure in hPa, or ``None`` if
        dewpoint is omitted or LCL cannot be solved.
    lcl_temp_c : float or None
        Lifting Condensation Level temperature in degrees Celsius (degC).
    lfc_pressure_hpa : float or None
        Level of Free Convection (LFC) pressure in hPa, or ``None`` when no
        positive buoyancy layer exists.
    el_pressure_hpa : float or None
        Equilibrium Level (EL) pressure in hPa, or ``None`` when absent.
    n_valid_levels : int
        Number of finite atmospheric sounding levels plotted.
    """

    cape_j_kg: float
    cin_j_kg: float
    lcl_pressure_hpa: float | None
    lcl_temp_c: float | None
    lfc_pressure_hpa: float | None
    el_pressure_hpa: float | None
    n_valid_levels: int


def _skew_transform(
    val: object,
    pressure: object,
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
    temperature: object,
    pressure: object,
    *,
    p_ref: float = 1000.0,
    skew_deg: float = 45.0,
) -> npt.NDArray[np.float64]:
    """Transform ``(temperature, pressure)`` into Skew-T horizontal plot coordinates.

    Computes ``x = temperature + 38.0 * tan(radians(skew_deg)) * ln(p_ref / pressure)``
    with ``skew_deg`` clamped to ``[-80, 80]`` deg, matching Plotato's native
    Rust Skew-T log-P projection so custom overlays align identically with
    :func:`skewt_grid` and :func:`skewt_sounding`.

    Parameters
    ----------
    temperature : float or array-like
        Air or dewpoint temperature(s) in degrees Celsius (degC). Accepts a
        scalar float or any NumPy-compatible array broadcastable with
        ``pressure``.
    pressure : float or array-like
        Atmospheric pressure(s) in hectopascals (hPa / mb; must be > 0).
        Accepts a scalar float or array broadcastable with ``temperature``.
    p_ref : float, default 1000.0
        Reference surface pressure in hPa where skewed x equals unskewed
        temperature ``T``.
    skew_deg : float, default 45.0
        Clockwise isotherm tilt angle in degrees (standard Skew-T uses ``45.0``).

    Returns
    -------
    numpy.ndarray
        Skewed horizontal plot coordinate(s) in ``float64`` (``nan`` where
        ``pressure <= 0`` or inputs are non-finite).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import skew_x, skewt_grid
    >>> p_hpa = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0])
    >>> t_c = np.array([24.0, 14.0, 3.0, -16.0, -42.0, -56.0])
    >>> x_skew = skew_x(t_c, p_hpa, p_ref=1000.0, skew_deg=45.0)
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> skewt_grid(ax)
    >>> ax.scatter(x_skew, p_hpa, color="#dc2626", s=45, label="Flight obs")
    >>> fig.save("skewt_skew_x_overlay.svg")
    """
    return _skew_transform(
        temperature, pressure, p_ref=p_ref, skew_deg=skew_deg, sign=1.0
    )


def inv_skew_x(
    x: ArrayLike,
    pressure: object,
    *,
    p_ref: float = 1000.0,
    skew_deg: float = 45.0,
) -> npt.NDArray[np.float64]:
    """Invert :func:`skew_x` to recover temperature in degrees Celsius from ``(x, pressure)``.

    Computes ``T = x - 38.0 * tan(radians(skew_deg)) * ln(p_ref / pressure)``.

    Parameters
    ----------
    x : float or array-like
        Skewed horizontal plot coordinate(s) from a Skew-T axes. Accepts a
        scalar float or any NumPy-compatible array broadcastable with
        ``pressure``.
    pressure : float or array-like
        Atmospheric pressure(s) in hectopascals (hPa / mb; must be > 0).
        Accepts a scalar float or array broadcastable with ``x``.
    p_ref : float, default 1000.0
        Reference pressure in hPa matching :func:`skewt_grid`.
    skew_deg : float, default 45.0
        Isotherm skew angle in degrees matching :func:`skewt_grid`.

    Returns
    -------
    numpy.ndarray
        Recovered temperature(s) in degrees Celsius (degC) as ``float64``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import inv_skew_x, skew_x
    >>> p_hpa = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
    >>> x_const = np.full_like(p_hpa, 15.0)
    >>> t_rec = inv_skew_x(x_const, p_hpa, p_ref=1000.0, skew_deg=45.0)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(t_rec, p_hpa, marker="o", color="#0284c7")
    >>> ax.format(xlabel="Temperature ($T$, °C)", ylabel="Pressure ($p$, hPa)", yreverse=True)
    >>> fig.save("skewt_inv_skew_x.svg")
    """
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
    ax: Axes | _AxesMixinHost,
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
    """Configure ``ax`` as a Skew-T log-P diagram with thermodynamic reference lines.

    Sets an inverted logarithmic pressure y-axis (``p_max`` at bottom to
    ``p_min`` at top) and draws skewed isotherms, horizontal isobars, dry
    adiabats (constant potential temperature ``theta``), moist pseudo-adiabats
    (constant equivalent potential temperature ``theta_e``), and saturation
    mixing-ratio lines (g/kg).

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance to configure as a Skew-T log-P
        thermodynamic diagram.
    p_min : float, default 100.0
        Top pressure boundary in hectopascals (hPa / mb).
    p_max : float, default 1050.0
        Bottom (surface) pressure boundary in hectopascals (hPa / mb).
    p_ref : float, default 1000.0
        Reference pressure in hPa where skewed x equals temperature ``T``.
    skew_deg : float, default 45.0
        Isotherm skew tilt angle in degrees clockwise from vertical.
    tlim : tuple of (float, float), default (-40.0, 50.0)
        Horizontal temperature range ``(t_min, t_max)`` in degrees Celsius at
        the reference pressure ``p_ref``.
    pressure_levels : array-like of float or None, optional
        Custom isobar levels in hPa (e.g. ``[1000, 850, 700, 500, 300, 200, 100]``).
        Defaults to standard mandatory radiosonde pressure levels.
    isotherms : array-like of float or None, optional
        Custom isotherm temperatures in degrees Celsius.
    dry_adiabats : array-like of float or None, optional
        Custom dry adiabat surface potential temperatures in degrees Celsius.
    moist_adiabats : array-like of float or None, optional
        Custom moist pseudo-adiabat starting temperatures at 1000 hPa in degC.
    mixing_ratios : array-like of float or None, optional
        Custom saturation mixing-ratio iso-lines in g/kg (e.g.
        ``[1, 2, 4, 7, 10, 16, 24]``).
    mixing_ratio_p_top : float, default 400.0
        Upper pressure cutoff in hPa at which mixing-ratio lines terminate.
    show_isobars : bool, default True
        Whether to draw horizontal constant-pressure isobar lines.
    show_isotherms : bool, default True
        Whether to draw tilted constant-temperature isotherm lines.
    highlight_zero_isotherm : bool, default True
        Whether to emphasize the 0 degC freezing isotherm in a distinct color.
    show_dry_adiabats : bool, default True
        Whether to draw dry adiabatic lapse curves.
    show_moist_adiabats : bool, default True
        Whether to draw saturated moist pseudo-adiabatic curves.
    show_mixing_ratios : bool, default True
        Whether to draw constant saturation mixing-ratio curves.
    show_labels : bool, default True
        Whether to annotate adiabatic and mixing-ratio values on the diagram.
    curve_steps : int, default 80
        Number of vertical integration samples along each adiabat/mixing curve.
    isobar_color : str, sequence of float, or None, optional
        Stroke color for horizontal isobars.
    isotherm_color : str, sequence of float, or None, optional
        Stroke color for skewed isotherms.
    zero_isotherm_color : str, sequence of float, or None, optional
        Accent stroke color for the highlighted 0 degC freezing isotherm.
    dry_adiabat_color : str, sequence of float, or None, optional
        Stroke color for dry adiabats.
    moist_adiabat_color : str, sequence of float, or None, optional
        Stroke color for moist pseudo-adiabats.
    mixing_ratio_color : str, sequence of float, or None, optional
        Stroke color for saturation mixing-ratio lines.
    label_fontsize : float, default 7.0
        Font size in points for thermodynamic reference labels.

    Returns
    -------
    Axes
        The configured Skew-T log-P :class:`Axes` instance.

    Raises
    ------
    ValueError
        If ``tlim`` does not contain exactly 2 numeric values.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import skewt_grid, skewt_sounding
    >>> p = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 400.0, 300.0, 200.0])
    >>> t = np.array([28.0, 22.0, 16.5, 5.5, -13.0, -25.0, -40.0, -54.0])
    >>> td = np.array([21.5, 18.0, 13.0, -2.0, -24.0, -37.0, -52.0, -65.0])
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> skewt_grid(ax, p_min=150.0, p_max=1050.0, tlim=(-40.0, 45.0))
    >>> skewt_sounding(ax, p, t, td, parcel=True, shade_cape=True, lcl_marker=True)
    >>> fig.save("skewt_grid_example.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    tlim_pair = tuple(float(v) for v in tlim)
    if len(tlim_pair) != 2:
        raise ValueError(f"tlim must contain exactly 2 values, got {len(tlim_pair)}")

    p_top, p_bottom = float(p_min), float(p_max)
    p_ref_f, skew_deg_f = float(p_ref), float(skew_deg)

    def _opt_1d(arr: ArrayLike | None, name: str) -> npt.NDArray[np.float64] | None:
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
    data: ArrayLike | DataContainer | None = None,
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
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, object] | None = None,
) -> SkewTSoundingSummary:
    """Plot an atmospheric sounding profile on a Skew-T log-P ``Axes``.

    Draws environmental dry-bulb temperature ``T(p)`` and optional dewpoint
    ``T_d(p)`` profiles, lifts a surface-based air parcel dry-adiabatically to
    its Bolton (1980) LCL and moist-adiabatically above the LCL, optionally
    shades CAPE and CIN buoyancy regions, and returns thermodynamic diagnostics.

    Parameters
    ----------
    ax : Axes
        Target Skew-T log-P :class:`Axes` instance (typically configured with
        :func:`skewt_grid`).
    pressure : array-like or str
        1D atmospheric pressure profile in hectopascals (hPa / mb; > 0).
        Accepts a NumPy array, sequence, Series, or a column name in ``data``.
    temperature : array-like or str
        1D environmental temperature profile in degrees Celsius (degC) matching
        ``pressure`` (or a column name in ``data``).
    dewpoint : array-like, str, or None, optional
        1D dewpoint temperature profile in degrees Celsius (degC) matching
        ``pressure`` (or a column name in ``data``). Required for LCL, lifted
        parcel, CAPE, and CIN calculations.
    parcel : bool, default False
        When ``True`` (and ``dewpoint`` is given), draw the lifted
        surface-based parcel ascent trajectory.
    shade_cape : bool, default False
        When ``True``, shade the positively buoyant Convective Available
        Potential Energy (CAPE) area between parcel and environment.
    shade_cin : bool, default False
        When ``True``, shade the negatively buoyant Convective Inhibition (CIN)
        area below the Level of Free Convection.
    lcl_marker : bool, default False
        When ``True``, mark and label the Lifting Condensation Level (LCL) with
        a diamond marker and margin-clamped pressure callout.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``pressure``, ``temperature``, or ``dewpoint``
        are passed as string column names.
    p_ref : float or None, optional
        Reference pressure in hPa for skew transformation. Inherits the value
        configured by :func:`skewt_grid` (or defaults to ``1000.0`` hPa).
    skew_deg : float or None, optional
        Isotherm skew angle in degrees. Inherits the value configured by
        :func:`skewt_grid` (or defaults to ``45.0`` deg).
    temp_color : str, sequence of float, or None, optional
        Stroke color for the environmental temperature trace (default red).
    dewpoint_color : str, sequence of float, or None, optional
        Stroke color for the dewpoint temperature trace (default green/teal).
    parcel_color : str, sequence of float, or None, optional
        Stroke color for the lifted parcel trajectory and LCL marker.
    cape_color : str, sequence of float, or None, optional
        Fill color for shaded CAPE regions.
    cin_color : str, sequence of float, or None, optional
        Fill color for shaded CIN regions.
    cape_alpha : float, default 0.22
        Fill opacity in ``[0, 1]`` for shaded CAPE regions.
    cin_alpha : float, default 0.18
        Fill opacity in ``[0, 1]`` for shaded CIN regions.
    linewidth : float, default 2.0
        Stroke width in points for temperature and dewpoint traces.
    parcel_linewidth : float, default 1.4
        Stroke width in points for the lifted parcel ascent curve.
    show_legend : bool, default True
        Whether to assign default legend labels to temperature, dewpoint, and
        parcel curves.
    temp_label : str or None, optional
        Custom legend label for the temperature profile.
    dewpoint_label : str or None, optional
        Custom legend label for the dewpoint profile.
    parcel_label : str or None, optional
        Custom legend label for the lifted parcel curve.
    zorder : int, default 10
        Base drawing order for the sounding curves and buoyancy fills.
    legend : bool, str, or None, optional
        Optional Plotato legend placement (``True``, ``False``, or location
        string such as ``'upper right'``).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    SkewTSoundingSummary
        TypedDict containing ``'cape_j_kg'``, ``'cin_j_kg'``,
        ``'lcl_pressure_hpa'``, ``'lcl_temp_c'``, ``'lfc_pressure_hpa'``,
        ``'el_pressure_hpa'``, and ``'n_valid_levels'``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import skewt_grid, skewt_sounding
    >>> p_hpa = np.array([1000.0, 950.0, 850.0, 700.0, 500.0, 350.0, 250.0, 150.0])
    >>> temp_c = np.array([30.0, 25.0, 18.0, 6.0, -14.0, -32.0, -48.0, -61.0])
    >>> dewp_c = np.array([23.0, 20.0, 14.0, -1.0, -24.0, -42.0, -58.0, -70.0])
    >>> fig, ax = plt.subplots(refwidth=4.4)
    >>> skewt_grid(ax, p_min=150.0, p_max=1050.0)
    >>> summary = skewt_sounding(
    ...     ax,
    ...     p_hpa,
    ...     temp_c,
    ...     dewp_c,
    ...     parcel=True,
    ...     shade_cape=True,
    ...     shade_cin=True,
    ...     lcl_marker=True,
    ...     legend="upper right",
    ... )
    >>> fig.save("skewt_convective_sounding.svg")
    """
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
