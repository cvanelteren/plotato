"""Atmospheric and oceanographic cross-section and Hovmoller recipes."""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LevelsLike,
    NormLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import xarray_cf as _xarray_cf
from ._axes_helpers import _is_duck_xarray_dataarray

_STD_PRESSURE_TICKS: tuple[float, ...] = (
    1000.0,
    850.0,
    700.0,
    500.0,
    300.0,
    200.0,
    100.0,
    50.0,
    30.0,
    20.0,
    10.0,
    5.0,
    2.0,
    1.0,
)


def _extract_pressure_section_inputs(
    x: DataKeyOrArray,
    pressure_hpa: object,
    data: ArrayLike | DataContainer | None,
    *,
    auto_pa_to_hpa: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None, str | None, str | None]:
    auto_xlabel: str | None = None
    auto_cbar_label: str | None = None
    auto_title: str | None = None

    if pressure_hpa is None and data is None and _is_duck_xarray_dataarray(x):
        da = x
        dims = tuple(getattr(da, "dims", ()))
        coords = getattr(da, "coords", {})
        if len(dims) != 2:
            raise ValueError(
                f"pressure_section(DataArray) expects a 2D DataArray, got {len(dims)}D"
            )
        da_shape = tuple(getattr(da, "shape", ()))
        p_dim: str | None = None
        h_dim: str | None = None
        for d in tuple(dims):
            role = _xarray_cf._detect_coord_role(str(d), coords.get(d))
            if role == "vertical" and p_dim is None:
                p_dim = str(d)
            elif h_dim is None:
                h_dim = str(d)
        if p_dim is None:
            p_dim, h_dim = str(dims[0]), str(dims[1])
        assert h_dim is not None
        p_coord, h_coord = coords.get(p_dim), coords.get(h_dim)
        p_arr = np.asarray(
            getattr(p_coord, "values", np.arange(da_shape[dims.index(p_dim)])),
            dtype=np.float64,
        ).ravel()
        x_arr = np.asarray(
            getattr(h_coord, "values", np.arange(da_shape[dims.index(h_dim)])),
            dtype=np.float64,
        ).ravel()
        z_arr = np.asarray(getattr(da, "values"), dtype=np.float64)
        if dims[0] != p_dim:
            z_arr = z_arr.T
        if str(getattr(p_coord, "attrs", {}).get("units", "")).strip().lower() in (
            "pa",
            "pascal",
            "pascals",
        ):
            p_arr = p_arr / 100.0
        auto_xlabel = _xarray_cf.format_cf_label(h_coord, fallback=h_dim)
        auto_cbar_label = _xarray_cf.format_cf_label(da)
        auto_title = _xarray_cf._humanize_cf_name(
            getattr(da, "attrs", {}).get("long_name") or getattr(da, "name", None)
        )
    else:
        if pressure_hpa is None or data is None:
            raise TypeError(
                "pressure_section() expects either (da,) or (x, pressure_hpa, data)"
            )
        x_arr = np.asarray(x, dtype=np.float64)
        p_arr = np.asarray(pressure_hpa, dtype=np.float64)
        z_arr = np.asarray(data, dtype=np.float64)
        if x_arr.ndim == 2:
            x_arr = x_arr[0, :]
        if p_arr.ndim == 2:
            p_arr = p_arr[:, 0]
        x_arr, p_arr = x_arr.ravel(), p_arr.ravel()
        if z_arr.ndim != 2:
            raise ValueError(
                f"pressure_section() data must be 2D, got shape {z_arr.shape}"
            )
        if z_arr.shape == (x_arr.size, p_arr.size) and z_arr.shape != (
            p_arr.size,
            x_arr.size,
        ):
            z_arr = z_arr.T
        if z_arr.shape != (p_arr.size, x_arr.size):
            raise ValueError(
                f"data shape {z_arr.shape} must match (len(pressure)={p_arr.size}, len(x)={x_arr.size})"
            )

    if auto_pa_to_hpa and np.nanmax(p_arr) > 2000.0:
        p_arr = p_arr / 100.0
    if np.any(p_arr <= 0.0):
        raise ValueError(
            "pressure_hpa values must be strictly positive for log-pressure scale"
        )

    return x_arr, p_arr, z_arr, auto_xlabel, auto_cbar_label, auto_title


def pressure_section(
    ax: Axes,
    x: DataKeyOrArray,
    pressure_hpa: Any = None,
    data: DataContainer | None = None,
    *,
    kind: str = "contourf",
    cmap: ColormapLike | None = None,
    levels: LevelsLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    norm: NormLike | None = None,
    contours: Any = None,
    contour_levels: int | Sequence[float] = 8,
    contour_color: str = "#111111",
    contour_linewidth: float = 0.8,
    contour_labels: bool = False,
    u: DataKeyOrArray | None = None,
    w: DataKeyOrArray | None = None,
    wind_kind: str = "quiver",
    wind_stride: int | tuple[int, int] = 2,
    w_scale: float = 1.0,
    wind_color: str = "#1F2937",
    scale_height_km: float = 7.0,
    p0_hpa: float = 1013.25,
    altitude_axis: bool = True,
    altitude_label: str = "Log-pressure altitude ($z$, km)",
    p_min: float | None = None,
    p_max: float | None = None,
    auto_pa_to_hpa: bool = True,
    xlabel: str | None = None,
    ylabel: str = "Pressure ($p$, hPa)",
    title: str | None = None,
    colorbar: GuidePlacement = "b",
    colorbar_kw: Mapping[str, object] | None = None,
    **kwargs: Any,
) -> Any:
    """Plot a vertical atmospheric log-pressure cross-section with altitude axis.

    Renders a 2D cross-section with an inverted logarithmic pressure y-axis
    (surface pressure at bottom, upper atmosphere at top), an optional standard-
    atmosphere log-pressure altitude secondary right y-axis
    (``z = -H * ln(p / p0)`` in km), optional overlaid scalar contours (such as
    potential temperature isentropes), and optional 2D wind quivers or barbs.

    Parameters
    ----------
    ax : Axes
        Target Plotato `Axes`.
    x : 1D array-like or 2D xarray.DataArray
        Horizontal coordinate array (latitude, longitude, or distance) or a 2D
        CF-compliant `xarray.DataArray` containing horizontal and pressure dims.
    pressure_hpa : 1D array-like, optional
        Pressure levels in `hPa` (auto-converted from `Pa` when units are `"Pa"`
        or `max(p) > 2000` with `auto_pa_to_hpa=True`). Omit for a `DataArray`.
    data : 2D array-like, optional
        Scalar field of shape `(n_pressure, n_x)` (or transposed). Omit for a `DataArray`.
    kind : {"contourf", "pcolormesh"}, default "contourf"
        Primary filled rendering style.
    cmap : str or Colormap, optional
        Colormap for the primary filled field.
    levels : int or sequence of float, optional
        Contour levels or discrete norm boundaries.
    vmin, vmax, vcenter : float, optional
        Explicit color scale limits and optional diverging midpoint.
    norm : Norm or str, optional
        Optional Plotato normalization instance or name.
    contours : 2D array-like, optional
        Secondary 2D scalar field (e.g. potential temperature) overlaid as isolines.
    contour_levels : int or sequence of float, default 8
        Number of levels or explicit thresholds for `contours`.
    contour_color : str, default "#111111"
        Line color for overlaid `contours`.
    contour_linewidth : float, default 0.8
        Line width in points for overlaid `contours`.
    contour_labels : bool, default False
        Draw inline numeric labels along overlaid `contours`.
    u, w : 2D array-like, optional
        Horizontal and vertical wind components on the `(pressure, x)` grid.
    wind_kind : {"quiver", "barbs"}, default "quiver"
        Overlay style for `(u, w)` wind vectors.
    wind_stride : int or tuple[int, int], default 2
        Subsampling stride (`int` or `(stride_p, stride_x)`) for wind overlays.
    w_scale : float, default 1.0
        Multiplicative scaling factor applied to `w` for visual aspect balance.
    wind_color : str, default "#1F2937"
        Color for overlaid wind quivers or barbs.
    scale_height_km : float, default 7.0
        Atmospheric scale height `H` in km for `z = -H * ln(p / p0)`.
    p0_hpa : float, default 1013.25
        Reference surface pressure `p0` in `hPa` for altitude conversion.
    altitude_axis : bool, default True
        Attach a secondary right y-axis displaying log-pressure altitude in `km`.
    altitude_label : str, default "Log-pressure altitude ($z$, km)"
        Axis label for the secondary altitude axis.
    p_min, p_max : float, optional
        Explicit top (`p_min`) and bottom (`p_max`) pressure limits in `hPa`.
    auto_pa_to_hpa : bool, default True
        Automatically divide pressure values by `100` when `max(p) > 2000`.
    xlabel : str, optional
        Horizontal axis label (defaults to CF metadata or `"Latitude ($\\phi$, deg)"`).
    ylabel : str, default "Pressure ($p$, hPa)"
        Left vertical pressure axis label.
    title : str, optional
        Optional axes title.
    colorbar : bool or str, default "b"
        Colorbar placement (`"b"`, `"r"`, `"t"`, `"l"`, `True`, or `False`).
    colorbar_kw : Mapping[str, object], optional
        Extra keyword arguments forwarded to `colorbar(...)`.
    **kwargs : Any
        Additional keyword arguments forwarded to `ax.contourf` or `ax.pcolormesh`.

    Returns
    -------
    Mappable
        Color-mapped handle for the primary filled cross-section field.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lat = np.linspace(-80.0, 80.0, 41)
    >>> p_hpa = np.array([1000, 850, 700, 500, 300, 200, 100, 50, 20, 10], dtype=float)
    >>> LAT, P = np.meshgrid(lat, p_hpa)
    >>> jet = 38.0 * np.exp(-((np.abs(LAT) - 35.0) / 14.0) ** 2 - (np.log(P / 200.0) / 0.85) ** 2)
    >>> theta = 290.0 * (1000.0 / P) ** 0.286 - 25.0 * np.sin(np.deg2rad(LAT)) ** 2
    >>> fig, ax = plt.subplots()
    >>> m = ax.pressure_section(lat, p_hpa, jet, contours=theta, cmap="BuRd", title="Zonal-mean jet")
    """
    x_arr, p_arr, z_arr, auto_xlabel, auto_cbar_label, auto_title = (
        _extract_pressure_section_inputs(
            x, pressure_hpa, data, auto_pa_to_hpa=bool(auto_pa_to_hpa)
        )
    )
    eff_cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
    if auto_cbar_label and "label" not in eff_cb_kw:
        eff_cb_kw["label"] = auto_cbar_label

    kind_norm = str(kind).strip().lower()
    if kind_norm not in ("contourf", "pcolormesh"):
        raise ValueError(
            f"pressure_section kind must be 'contourf' or 'pcolormesh', got {kind!r}"
        )

    plot_kw = dict(kwargs)
    plot_kw.update(
        cmap=cmap,
        levels=levels,
        vmin=vmin,
        vmax=vmax,
        vcenter=vcenter,
        norm=norm,
        colorbar=colorbar,
        colorbar_kw=eff_cb_kw or None,
    )
    mappable = (
        ax.contourf(x_arr, p_arr, z_arr, **plot_kw)
        if kind_norm == "contourf"
        else ax.pcolormesh(x_arr, p_arr, z_arr, **plot_kw)
    )

    if contours is not None:
        c_arr = np.asarray(contours, dtype=np.float64)
        if c_arr.shape == (x_arr.size, p_arr.size) and c_arr.shape != (
            p_arr.size,
            x_arr.size,
        ):
            c_arr = c_arr.T
        ax.contour(
            x_arr,
            p_arr,
            c_arr,
            levels=contour_levels,
            color=contour_color,
            linewidths=float(contour_linewidth),
            labels=bool(contour_labels),
            discrete=False,
        )

    if u is not None and w is not None:
        u_arr = np.asarray(u, dtype=np.float64)
        w_arr = np.asarray(w, dtype=np.float64) * float(w_scale)
        if u_arr.shape == (x_arr.size, p_arr.size) and u_arr.shape != (
            p_arr.size,
            x_arr.size,
        ):
            u_arr = u_arr.T
        if w_arr.shape == (x_arr.size, p_arr.size) and w_arr.shape != (
            p_arr.size,
            x_arr.size,
        ):
            w_arr = w_arr.T
        sp, sx = (
            (max(1, int(wind_stride[0])), max(1, int(wind_stride[1])))
            if isinstance(wind_stride, (tuple, list))
            else (max(1, int(wind_stride)), max(1, int(wind_stride)))
        )
        wk = str(wind_kind).strip().lower()
        if wk == "barbs":
            ax.barbs(
                x_arr[::sx],
                p_arr[::sp],
                u_arr[::sp, ::sx],
                w_arr[::sp, ::sx],
                color=wind_color,
            )
        elif wk == "quiver":
            ax.quiver(
                x_arr[::sx],
                p_arr[::sp],
                u_arr[::sp, ::sx],
                w_arr[::sp, ::sx],
                color=wind_color,
            )
        else:
            raise ValueError(
                f"wind_kind must be 'quiver' or 'barbs', got {wind_kind!r}"
            )

    p_lo = float(p_min) if p_min is not None else float(np.nanmin(p_arr))
    p_hi = float(p_max) if p_max is not None else float(np.nanmax(p_arr))
    if p_lo >= p_hi:
        raise ValueError(f"p_min ({p_lo}) must be strictly less than p_max ({p_hi})")

    p_ticks = [t for t in _STD_PRESSURE_TICKS if p_lo * 0.999 <= t <= p_hi * 1.001]
    if len(p_ticks) < 3:
        p_ticks = sorted({round(v, 2) for v in np.geomspace(p_lo, p_hi, 6).tolist()})

    fmt_kw = {
        "yscale": "log",
        "ylim": (p_hi, p_lo),
        "yticks": p_ticks,
        "yticklabels": [
            f"{int(t)}" if abs(t - round(t)) < 1e-6 else f"{t:g}" for t in p_ticks
        ],
        "xlabel": xlabel
        if xlabel is not None
        else (auto_xlabel or r"Latitude ($\phi$, deg)"),
        "ylabel": ylabel,
    }
    eff_title = title if title is not None else auto_title
    if eff_title is not None:
        fmt_kw["title"] = eff_title
    ax.format(**fmt_kw)

    if altitude_axis:
        h_km, p0 = float(scale_height_km), float(p0_hpa)

        def _p_to_z(p_val: Any) -> Any:
            out = -h_km * np.log(
                np.maximum(np.asarray(p_val, dtype=np.float64), 1e-9) / p0
            )
            return float(out) if np.ndim(p_val) == 0 else out

        def _z_to_p(z_val: Any) -> object:
            out = p0 * np.exp(-np.asarray(z_val, dtype=np.float64) / h_km)
            return float(out) if np.ndim(z_val) == 0 else out

        z_bot, z_top = max(0.0, float(_p_to_z(p_hi))), float(_p_to_z(p_lo))
        z_span = max(z_top - z_bot, 1.0)
        z_step = 2.0 if z_span <= 12.0 else (5.0 if z_span <= 35.0 else 10.0)
        alt_ticks: list[float] = []
        cur_z = math.ceil(z_bot / z_step) * z_step
        while cur_z <= z_top + 1e-6:
            alt_ticks.append(round(cur_z, 4))
            cur_z += z_step
        if len(alt_ticks) < 2:
            alt_ticks = [round(v, 1) for v in np.linspace(z_bot, z_top, 5).tolist()]
        ax.secondary_yaxis(
            "right",
            functions=(_p_to_z, _z_to_p),
            ticks=alt_ticks,
            labels=[
                f"{int(v)}" if abs(v - round(v)) < 1e-6 else f"{v:g}" for v in alt_ticks
            ],
            label=altitude_label,
        )

    return mappable


def _convert_time_coord(
    time_vals: object,
) -> tuple[np.ndarray, list[float] | None, list[str] | None]:
    """Convert numeric, datetime64, datetime, cftime, or string time coordinates."""
    raw_list = list(np.asarray(time_vals, dtype=object).ravel())
    n = len(raw_list)
    if n == 0:
        raise ValueError("hovmoller() time coordinate cannot be empty")
    idx = np.unique(np.linspace(0, n - 1, min(6, n)).round().astype(int))

    arr = np.asarray(time_vals)
    if np.issubdtype(arr.dtype, np.datetime64):
        secs = arr.astype("datetime64[s]").astype(np.float64)
        days = (secs - secs[0]) / 86400.0
        span = float(np.nanmax(days) - np.nanmin(days))
        return (
            days.astype(np.float64),
            [float(days[i]) for i in idx],
            [str(arr[i])[:10] if span >= 2.0 else str(arr[i])[5:16] for i in idx],
        )

    first = raw_list[0]
    if _xarray_cf._is_cftime_scalar(first):
        cal = str(getattr(first, "calendar", "standard"))
        num = np.array(
            [_xarray_cf._cftime_to_fractional_year(v, cal) for v in raw_list],
            dtype=np.float64,
        )
        ticks, labels = _xarray_cf._select_cftime_ticks(num, raw_list, max_ticks=6)
        return num, ticks, labels

    if isinstance(first, (_dt.datetime, _dt.date)):
        dt_objs = [
            (v if v.tzinfo is not None else v.replace(tzinfo=_dt.timezone.utc))
            if isinstance(v, _dt.datetime)
            else _dt.datetime(v.year, v.month, v.day, tzinfo=_dt.timezone.utc)
            for v in raw_list
        ]
        days = np.array(
            [(v - dt_objs[0]).total_seconds() / 86400.0 for v in dt_objs],
            dtype=np.float64,
        )
        return (
            days,
            [float(days[i]) for i in idx],
            [dt_objs[i].strftime("%Y-%m-%d") for i in idx],
        )

    if isinstance(first, str):
        try:
            parsed = [
                _dt.datetime.fromisoformat(str(item).strip()) for item in raw_list
            ]
        except ValueError:
            num = np.arange(n, dtype=np.float64)
            return num, [float(num[i]) for i in idx], [str(raw_list[i]) for i in idx]
        days = np.array(
            [(v - parsed[0]).total_seconds() / 86400.0 for v in parsed],
            dtype=np.float64,
        )
        return (
            days,
            [float(days[i]) for i in idx],
            [parsed[i].strftime("%Y-%m-%d") for i in idx],
        )

    return np.asarray(time_vals, dtype=np.float64).ravel(), None, None


def hovmoller(
    ax: Axes,
    x: DataKeyOrArray,
    time: Any = None,
    data: DataContainer | None = None,
    *,
    orientation: str = "vertical",
    kind: str = "contourf",
    cmap: ColormapLike | None = None,
    levels: LevelsLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    diverging: bool | None = None,
    norm: NormLike | None = None,
    contours: object = None,
    contour_levels: int | Sequence[float] = 6,
    contour_color: str = "#111111",
    contour_linewidth: float = 0.75,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    colorbar: GuidePlacement = "r",
    colorbar_kw: Mapping[str, object] | None = None,
    **kwargs: Any,
) -> Any:
    """Plot a longitude-time or latitude-time Hovmoller wave-propagation diagram.

    Supports both ``orientation="vertical"`` (space on x-axis, time on y-axis)
    and ``orientation="horizontal"`` (time on x-axis, space on y-axis), automatic
    diverging colormap and zero-centered normalization when data span positive
    and negative anomalies, clean CF/datetime/`cftime` tick labeling, and
    optional scalar contour overlays.

    Parameters
    ----------
    ax : Axes
        Target Plotato `Axes`.
    x : 1D array-like or 2D xarray.DataArray
        Spatial coordinate (longitude or latitude in degrees) or a 2D CF-compliant
        `xarray.DataArray` containing both time and spatial coordinates.
    time : 1D array-like, optional
        Time coordinate (numeric, `numpy.datetime64`, `datetime.date`, `cftime`,
        or ISO date strings). Omit when passing a 2D `DataArray` as `x`.
    data : 2D array-like, optional
        Scalar field of shape `(n_time, n_x)` (or `(n_x, n_time)`). Omit for a `DataArray`.
    orientation : {"vertical", "horizontal"}, default "vertical"
        `"vertical"` places space on x and time on y; `"horizontal"` swaps them.
    kind : {"contourf", "pcolormesh"}, default "contourf"
        Primary filled rendering style.
    cmap : str or Colormap, optional
        Colormap override (defaults to `"BuRd"` for zero-spanning diverging fields).
    levels : int or sequence of float, optional
        Contour levels or discrete norm boundaries.
    vmin, vmax, vcenter : float, optional
        Explicit color scale limits and midpoint.
    diverging : bool, optional
        Force (`True`) or disable (`False`) automatic diverging normalization
        around `0.0`. Defaults to automatic detection from field sign.
    norm : Norm or str, optional
        Optional Plotato normalization instance or name.
    contours : 2D array-like, optional
        Secondary 2D scalar field overlaid as isolines (`discrete=False`).
    contour_levels : int or sequence of float, default 6
        Number of levels or explicit thresholds for overlaid `contours`.
    contour_color : str, default "#111111"
        Stroke color for overlaid `contours`.
    contour_linewidth : float, default 0.75
        Line width in points for overlaid `contours`.
    xlabel, ylabel : str, optional
        Explicit horizontal and vertical axis labels.
    title : str, optional
        Optional axes title.
    colorbar : bool or str, default "r"
        Colorbar placement (`"r"`, `"b"`, `"t"`, `"l"`, `True`, or `False`).
    colorbar_kw : Mapping[str, object], optional
        Extra keyword arguments forwarded to `colorbar(...)`.
    **kwargs : Any
        Additional keyword arguments forwarded to `ax.contourf` or `ax.pcolormesh`.

    Returns
    -------
    Mappable
        Color-mapped handle for the Hovmoller diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(0.0, 360.0, 73)
    >>> days = np.arange("2025-01-01", "2025-03-02", dtype="datetime64[D]")
    >>> t_num = np.arange(days.size, dtype=float)
    >>> LON, T = np.meshgrid(lon, t_num)
    >>> olr_anom = 25.0 * np.sin(np.deg2rad(2.0 * LON) - 2.0 * np.pi * T / 30.0)
    >>> fig, ax = plt.subplots()
    >>> m = ax.hovmoller(lon, days, olr_anom, orientation="vertical", title="MJO propagation")
    """
    auto_space_label = auto_time_label = auto_cbar_label = auto_title = None
    if time is None and data is None and _is_duck_xarray_dataarray(x):
        da = x
        dims = tuple(getattr(da, "dims", ()))
        coords = getattr(da, "coords", {})
        if len(dims) != 2:
            raise ValueError(
                f"hovmoller(DataArray) expects a 2D DataArray, got {len(dims)}D"
            )
        da_shape = tuple(getattr(da, "shape", ()))
        t_dim: str | None = None
        s_dim: str | None = None
        for d in tuple(dims):
            role = _xarray_cf._detect_coord_role(str(d), coords.get(d))
            if role == "time" and t_dim is None:
                t_dim = str(d)
            elif s_dim is None:
                s_dim = str(d)
        if t_dim is None:
            t_dim, s_dim = str(dims[0]), str(dims[1])
        assert s_dim is not None
        t_coord, s_coord = coords.get(t_dim), coords.get(s_dim)
        time_raw = getattr(t_coord, "values", np.arange(da_shape[dims.index(t_dim)]))
        x_arr = np.asarray(
            getattr(s_coord, "values", np.arange(da_shape[dims.index(s_dim)])),
            dtype=np.float64,
        ).ravel()
        z_arr = np.asarray(getattr(da, "values"), dtype=np.float64)
        if dims[0] != t_dim:
            z_arr = z_arr.T
        auto_space_label = _xarray_cf.format_cf_label(s_coord, fallback=s_dim)
        auto_time_label = _xarray_cf.format_cf_label(t_coord, fallback=t_dim)
        auto_cbar_label = _xarray_cf.format_cf_label(da)
        auto_title = _xarray_cf._humanize_cf_name(
            getattr(da, "attrs", {}).get("long_name") or getattr(da, "name", None)
        )
    else:
        if time is None or data is None:
            raise TypeError("hovmoller() expects either (da,) or (x, time, data)")
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        time_raw = time
        z_arr = np.asarray(data, dtype=np.float64)
        if z_arr.ndim != 2:
            raise ValueError(f"hovmoller() data must be 2D, got shape {z_arr.shape}")

    t_arr, t_ticks, t_labels = _convert_time_coord(time_raw)
    if z_arr.shape == (x_arr.size, t_arr.size) and z_arr.shape != (
        t_arr.size,
        x_arr.size,
    ):
        z_arr = z_arr.T
    if z_arr.shape != (t_arr.size, x_arr.size):
        raise ValueError(
            f"hovmoller() data shape {z_arr.shape} must match (len(time)={t_arr.size}, len(x)={x_arr.size})"
        )

    orient = str(orientation).strip().lower()
    if orient not in ("vertical", "horizontal"):
        raise ValueError(
            f"hovmoller orientation must be 'vertical' or 'horizontal', got {orientation!r}"
        )

    finite = z_arr[np.isfinite(z_arr)]
    is_div = bool(diverging is True)
    if diverging is None and finite.size > 0:
        lo_f, hi_f = float(np.min(finite)), float(np.max(finite))
        peak = max(abs(lo_f), abs(hi_f))
        if (
            lo_f < 0.0 < hi_f
            and peak > 0.0
            and min(abs(lo_f), abs(hi_f)) / peak >= 0.05
        ):
            is_div = True

    eff_cmap = cmap if cmap is not None else ("BuRd" if is_div else None)
    eff_vcenter = vcenter
    eff_symmetric = bool(kwargs.pop("symmetric", False))
    if is_div and norm is None:
        if eff_vcenter is None and vmin is None and vmax is None:
            eff_symmetric, eff_vcenter = True, 0.0
        elif eff_vcenter is None:
            eff_vcenter = 0.0

    px, py, pz = (
        (x_arr, t_arr, z_arr) if orient == "vertical" else (t_arr, x_arr, z_arr.T)
    )
    eff_cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
    if auto_cbar_label and "label" not in eff_cb_kw:
        eff_cb_kw["label"] = auto_cbar_label

    kind_norm = str(kind).strip().lower()
    if kind_norm not in ("contourf", "pcolormesh"):
        raise ValueError(
            f"hovmoller kind must be 'contourf' or 'pcolormesh', got {kind!r}"
        )

    plot_kw = dict(kwargs)
    plot_kw.update(
        cmap=eff_cmap,
        levels=levels,
        vmin=vmin,
        vmax=vmax,
        vcenter=eff_vcenter,
        symmetric=eff_symmetric,
        norm=norm,
        colorbar=colorbar,
        colorbar_kw=eff_cb_kw or None,
    )
    mappable = (
        ax.contourf(px, py, pz, **plot_kw)
        if kind_norm == "contourf"
        else ax.pcolormesh(px, py, pz, **plot_kw)
    )

    if contours is not None:
        c_arr = np.asarray(contours, dtype=np.float64)
        if c_arr.shape == (x_arr.size, t_arr.size) and c_arr.shape != (
            t_arr.size,
            x_arr.size,
        ):
            c_arr = c_arr.T
        ax.contour(
            px,
            py,
            c_arr if orient == "vertical" else c_arr.T,
            levels=contour_levels,
            color=contour_color,
            linewidths=float(contour_linewidth),
            discrete=False,
        )

    space_lbl = auto_space_label or r"Longitude ($\lambda$, deg)"
    time_lbl = auto_time_label or r"Time ($t$)"
    fmt_kw = {}
    if orient == "vertical":
        fmt_kw["xlabel"] = xlabel if xlabel is not None else space_lbl
        fmt_kw["ylabel"] = ylabel if ylabel is not None else time_lbl
        if t_ticks is not None and t_labels is not None:
            fmt_kw["yticks"], fmt_kw["yticklabels"] = t_ticks, t_labels
    else:
        fmt_kw["xlabel"] = xlabel if xlabel is not None else time_lbl
        fmt_kw["ylabel"] = ylabel if ylabel is not None else space_lbl
        if t_ticks is not None and t_labels is not None:
            fmt_kw["xticks"], fmt_kw["xticklabels"] = t_ticks, t_labels
    eff_title = title if title is not None else auto_title
    if eff_title is not None:
        fmt_kw["title"] = eff_title
    ax.format(**fmt_kw)
    return mappable


__all__ = ["hovmoller", "pressure_section"]
