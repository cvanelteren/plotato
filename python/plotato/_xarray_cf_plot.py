"""CF-aware plotting entrypoint and geographic/time field helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColormapLike,
    DataContainer,
    GuidePlacement,
    LevelsLike,
    NormLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import geo_io as _geo_io
from ._xarray_cf_metadata import CFMetadata, extract_cf_metadata


def _prepare_geo_field(
    da: ArrayLike,
    meta: CFMetadata,
    *,
    cyclic_wrap: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(lon, lat, Z)` ordered as `(nlat, nlon)` with optional cyclic wrapping."""
    if not meta.is_geo or meta.lon is None or meta.lat is None:
        raise ValueError(
            "DataArray does not contain recognizable CF longitude/latitude coordinates"
        )

    vals = np.asarray(getattr(da, "values"), dtype=np.float64)
    dims = list(getattr(da, "dims", ()))

    # Squeeze singleton non-spatial dimensions (e.g. time=1) cleanly.
    while vals.ndim > 2:
        squeezed = False
        for idx in range(vals.ndim):
            if vals.shape[idx] == 1 and dims[idx] not in (meta.lon_name, meta.lat_name):
                vals = np.squeeze(vals, axis=idx)
                dims.pop(idx)
                squeezed = True
                break
        if not squeezed:
            raise ValueError(
                f"Expected a 2D geographic DataArray (lon, lat), got shape {vals.shape} with dims {tuple(dims)}"
            )

    if vals.ndim != 2:
        raise ValueError(
            f"Expected a 2D geographic DataArray, got {vals.ndim}D shape {vals.shape}"
        )

    lon = meta.lon
    lat = meta.lat
    if not meta.is_curvilinear:
        if (
            len(dims) == 2 and dims[0] == meta.lon_name and dims[1] == meta.lat_name
        ) or (vals.shape == (lon.size, lat.size) and lon.size != lat.size):
            vals = vals.T

        do_wrap = meta.needs_cyclic_wrap if cyclic_wrap is None else bool(cyclic_wrap)
        if do_wrap and lon.ndim == 1:
            vals, lon = _geo_io.add_cyclic(vals, lon)
    else:
        # Ensure curvilinear 2D lon/lat match Z shape
        if lon.shape == vals.T.shape and lon.shape != vals.shape:
            vals = vals.T

    return lon, lat, vals


def _select_cftime_ticks(
    numeric: np.ndarray, labels: Sequence[str], max_ticks: int = 6
) -> tuple[list[float], list[str]]:
    n = numeric.size
    if n <= max_ticks:
        return [float(v) for v in numeric], [str(lbl) for lbl in labels]
    idxs = np.linspace(0, n - 1, max_ticks, dtype=int)
    seen: set[int] = set()
    pos: list[float] = []
    txt: list[str] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen:
            seen.add(ii)
            pos.append(float(numeric[ii]))
            txt.append(str(labels[ii]))
    return pos, txt


def cf_plot(
    da: ArrayLike,
    *,
    kind: str | None = None,
    proj: str | None = None,
    proj_kw: Mapping[str, object] | None = None,
    ax: Axes | None = None,
    dataset: ArrayLike | DataContainer | None = None,
    coast: bool | None = None,
    borders: bool = False,
    grid: bool | None = None,
    labels: bool | None = None,
    cyclic_wrap: bool | None = None,
    cmap: ColormapLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    vcenter: float | None = None,
    norm: NormLike | None = None,
    levels: LevelsLike | None = None,
    colorbar: GuidePlacement = True,
    colorbar_kw: Mapping[str, object] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    refwidth: float | None = None,
    autoformat: bool = True,
    **kwargs: Any,
) -> tuple[object, object]:
    """1-line CF-Conventions auto-mapping plot helper for `xarray.DataArray`.

    Automatically inspects CF metadata via `extract_cf_metadata(da)` to configure:
    - Longitude/latitude coordinates & `[0, 360]` cyclic wrapping
    - Map projection & Natural Earth coastlines for geographic fields
    - Publication colorbar and axis labels with units (`'Surface temperature (K)'`)
    - Diverging colormap (`wada_terra`) and symmetric centered normalization for
      anomalies, differences, biases, trends, or symmetric signed fields
    - `cftime` (`noleap`, `360_day`, `all_leap`) coordinate formatting for
      time-series and Hovmoeller diagrams

    Every inferred default can be overridden via explicit keyword arguments.

    Parameters
    ----------
    da : xarray.DataArray or duck-typed DataArray
        Input CF-compliant labeled array (1D time-series or 2D geo / Hovmoeller field).
    kind : {"contourf", "pcolormesh", "contour", "line"}, optional
        Plot type. Defaults to ``"contourf"`` for 2D fields and ``"line"`` for 1D arrays.
    proj : str, optional
        Geographic projection override (defaults to ``"robin"`` for global grids,
        CF ``grid_mapping`` projection when specified, or ``"plate_carree"`` for regional grids).
    proj_kw : Mapping, optional
        Additional projection parameters merged over CF ``grid_mapping`` parameters.
    ax : Axes, optional
        Existing target axes. Creates a new figure/axes when omitted.
    dataset : xarray.Dataset or Mapping, optional
        Optional parent Dataset for resolving external CF ``grid_mapping`` variables.
    coast : bool, optional
        Draw Natural Earth coastlines on geographic fields (default ``True``).
    borders : bool, default False
        Draw country borders on geographic fields.
    grid : bool, optional
        Show map graticules or panel gridlines.
    labels : bool, optional
        Show geographic graticule labels.
    cyclic_wrap : bool, optional
        Force or suppress ``[0, 360]`` cyclic longitude seam wrapping.
    cmap : str, Colormap, or sequence of color, optional
        Colormap override replacing the CF-inferred sequential or diverging colormap.
    vmin : float, optional
        Explicit lower color normalization bound overriding the CF-inferred minimum.
    vmax : float, optional
        Explicit upper color normalization bound overriding the CF-inferred maximum.
    vcenter : float, optional
        Explicit diverging midpoint value for centered normalization.
    norm : Norm or dict, optional
        Explicit Plotato normalization object or spec dictionary overriding CF defaults.
    levels : int or sequence of float, optional
        Number of discrete contour levels or explicit level edges for contour plots.
    colorbar : bool or str, default True
        Attach a colorbar (e.g. ``True``, ``"b"``, ``"r"``, or ``False`` to disable).
    colorbar_kw : Mapping, optional
        Extra keyword arguments passed to ``colorbar(...)``.
    title : str, optional
        Explicit axes title (defaults to CF ``long_name`` / ``standard_name``).
    figsize : tuple of (float, float), optional
        Explicit figure size in inches when creating a new figure.
    refwidth : float, optional
        Reference panel width in inches when creating a new figure.
    autoformat : bool, default True
        Apply automatic CF labels, title, coastlines, and diverging defaults.
    **kwargs : Any
        Additional plotting options forwarded to the underlying ``Axes`` plot method.

    Returns
    -------
    tuple of (Figure, Axes)
        The figure and axes containing the rendered CF plot.

    Examples
    --------
    >>> import types
    >>> import numpy as np
    >>> import plotato as plt
    >>> lon = np.linspace(-180.0, 170.0, 36)
    >>> lat = np.linspace(-80.0, 80.0, 17)
    >>> anom = 2.5 * np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]
    >>> da = types.SimpleNamespace(
    ...     values=anom, dims=("lat", "lon"), name="sst_anom",
    ...     coords={"lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
    ...             "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"})},
    ...     attrs={"long_name": "SST anomaly", "units": "K"},
    ... )
    >>> fig, ax = plt.cf_plot(da, kind="pcolormesh", proj="robinson")
    >>> assert len(fig.to_svg()) > 0
    """
    from .figure import subplots

    meta = extract_cf_metadata(da, dataset=dataset)
    vals_raw = np.asarray(getattr(da, "values"))
    dims = tuple(str(d) for d in getattr(da, "dims", ()))
    coords = getattr(da, "coords", {}) or {}

    eff_kind = kind.strip().lower() if isinstance(kind, str) else None
    if eff_kind is None:
        eff_kind = "line" if vals_raw.ndim == 1 else "contourf"

    # 1. Geographic 2D field path
    if meta.is_geo and eff_kind in ("contourf", "pcolormesh", "contour"):
        eff_proj = (
            proj
            or meta.projection_hint
            or ("robin" if meta.is_cyclic_lon else "plate_carree")
        )
        eff_proj_kw = dict(meta.projection_kw)
        if proj_kw is not None:
            eff_proj_kw.update(dict(proj_kw))

        if ax is None:
            sub_kw: dict[str, Any] = {"proj": eff_proj}
            if eff_proj_kw:
                sub_kw["proj_kw"] = eff_proj_kw
            if figsize is not None:
                sub_kw["figsize"] = figsize
            elif refwidth is not None:
                sub_kw["refwidth"] = refwidth
            else:
                sub_kw["refwidth"] = 4.6
            fig, ax = subplots(**sub_kw)
        else:
            fig = ax._figure

        cb_val = "b" if colorbar is True else colorbar
        cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}

        plot_kw: dict[str, Any] = dict(kwargs)
        if cmap is not None:
            plot_kw["cmap"] = cmap
        if vmin is not None:
            plot_kw["vmin"] = vmin
        if vmax is not None:
            plot_kw["vmax"] = vmax
        if vcenter is not None:
            plot_kw["vcenter"] = vcenter
        if norm is not None:
            plot_kw["norm"] = norm
        if levels is not None and eff_kind in ("contourf", "contour"):
            plot_kw["levels"] = levels

        eff_coast = True if coast is None else bool(coast)
        method = getattr(ax, f"geo_{eff_kind}")
        method(
            da,
            dataset=dataset,
            cyclic_wrap=cyclic_wrap,
            coast=eff_coast,
            colorbar=cb_val,
            colorbar_kw=cb_kw if cb_kw else None,
            autoformat=autoformat,
            **plot_kw,
        )

        fmt_kw: dict[str, Any] = {}
        if borders:
            fmt_kw["borders"] = True
        if grid is not None:
            fmt_kw["grid"] = bool(grid)
        if labels is not None:
            fmt_kw["labels"] = bool(labels)
        eff_title = title if title is not None else (meta.title if autoformat else None)
        if eff_title:
            fmt_kw["title"] = eff_title
        assert ax is not None
        if fmt_kw:
            ax.format(**fmt_kw)
        return fig, ax

    # Create Cartesian axes for 1D time-series or 2D Hovmoeller / vertical cross-section
    if ax is None:
        sub_kw = {}
        if figsize is not None:
            sub_kw["figsize"] = figsize
        elif refwidth is not None:
            sub_kw["refwidth"] = refwidth
        fig, ax = subplots(**sub_kw)
    else:
        fig = ax._figure

    # 2. 1D time-series / profile path (with cftime support)
    if vals_raw.ndim == 1 or eff_kind in ("line", "plot"):
        y_vals = np.asarray(vals_raw, dtype=np.float64).ravel()
        d0 = dims[0] if dims else None
        if meta.is_cftime and meta.time_name == d0 and meta.time_numeric is not None:
            x_vals = meta.time_numeric
        elif d0 is not None and d0 in coords:
            raw_x = np.asarray(getattr(coords[d0], "values", coords[d0])).ravel()
            x_vals = (
                raw_x.astype(np.float64, copy=False)
                if raw_x.dtype.kind in "iuf"
                else np.arange(y_vals.size, dtype=np.float64)
            )
        else:
            x_vals = np.arange(y_vals.size, dtype=np.float64)

        assert ax is not None
        ax.plot(x_vals, y_vals, **kwargs)
        fmt_kw = {}
        if autoformat:
            if meta.xlabel:
                fmt_kw["xlabel"] = meta.xlabel
            if meta.ylabel:
                fmt_kw["ylabel"] = meta.ylabel
        eff_title = title if title is not None else (meta.title if autoformat else None)
        if eff_title:
            fmt_kw["title"] = eff_title
        if (
            meta.is_cftime
            and meta.time_name == d0
            and meta.time_numeric is not None
            and meta.time_labels is not None
        ):
            pos, lbls = _select_cftime_ticks(meta.time_numeric, meta.time_labels)
            fmt_kw["xticks"] = pos
            fmt_kw["xticklabels"] = lbls
        assert ax is not None
        if fmt_kw:
            ax.format(**fmt_kw)
        return fig, ax

    # 3. 2D non-geo path (Hovmoeller time x lon/lat, or pressure x lat cross-section)
    z_vals = np.asarray(vals_raw, dtype=np.float64)
    if z_vals.ndim != 2:
        raise ValueError(
            f"cf_plot() expects a 1D or 2D DataArray, got shape {z_vals.shape}"
        )
    dy, dx = dims[0], dims[1]
    if meta.is_cftime and meta.time_name == dx and meta.time_numeric is not None:
        x_arr = meta.time_numeric
    elif dx in coords:
        rx = np.asarray(getattr(coords[dx], "values", coords[dx])).ravel()
        x_arr = (
            rx.astype(np.float64, copy=False)
            if rx.dtype.kind in "iuf"
            else np.arange(z_vals.shape[1], dtype=np.float64)
        )
    else:
        x_arr = np.arange(z_vals.shape[1], dtype=np.float64)

    if meta.is_cftime and meta.time_name == dy and meta.time_numeric is not None:
        y_arr = meta.time_numeric
    elif dy in coords:
        ry = np.asarray(getattr(coords[dy], "values", coords[dy])).ravel()
        y_arr = (
            ry.astype(np.float64, copy=False)
            if ry.dtype.kind in "iuf"
            else np.arange(z_vals.shape[0], dtype=np.float64)
        )
    else:
        y_arr = np.arange(z_vals.shape[0], dtype=np.float64)

    eff_cmap = cmap
    eff_vmin = vmin
    eff_vmax = vmax
    eff_vcenter = vcenter
    if autoformat and meta.is_diverging:
        if eff_cmap is None:
            eff_cmap = meta.recommended_cmap
        if norm is None and eff_vmin is None and eff_vmax is None:
            eff_vmin = meta.recommended_vmin
            eff_vmax = meta.recommended_vmax
            if eff_vcenter is None:
                eff_vcenter = meta.recommended_vcenter

    cb_val = "r" if colorbar is True else colorbar
    cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
    if autoformat and meta.colorbar_label and "label" not in cb_kw:
        cb_kw["label"] = meta.colorbar_label

    plot_kw = dict(kwargs)
    if eff_cmap is not None:
        plot_kw["cmap"] = eff_cmap
    if eff_vmin is not None:
        plot_kw["vmin"] = eff_vmin
    if eff_vmax is not None:
        plot_kw["vmax"] = eff_vmax
    if eff_vcenter is not None:
        plot_kw["vcenter"] = eff_vcenter
    if norm is not None:
        plot_kw["norm"] = norm
    if levels is not None and eff_kind in ("contourf", "contour"):
        plot_kw["levels"] = levels

    assert ax is not None
    if eff_kind == "pcolormesh":
        m = ax.pcolormesh(
            x_arr, y_arr, z_vals, colorbar=cb_val, colorbar_kw=cb_kw or None, **plot_kw
        )
    elif eff_kind == "contour":
        m = ax.contour(
            x_arr, y_arr, z_vals, colorbar=cb_val, colorbar_kw=cb_kw or None, **plot_kw
        )
    else:
        m = ax.contourf(
            x_arr, y_arr, z_vals, colorbar=cb_val, colorbar_kw=cb_kw or None, **plot_kw
        )

    if autoformat and meta.colorbar_label and getattr(m, "cbar_label", None) is None:
        m.cbar_label = meta.colorbar_label

    fmt_kw = {}
    if autoformat:
        if meta.xlabel:
            fmt_kw["xlabel"] = meta.xlabel
        if meta.ylabel:
            fmt_kw["ylabel"] = meta.ylabel
        if meta.invert_y:
            fmt_kw["yreverse"] = True
    eff_title = title if title is not None else (meta.title if autoformat else None)
    if eff_title:
        fmt_kw["title"] = eff_title
    if (
        meta.is_cftime
        and meta.time_numeric is not None
        and meta.time_labels is not None
    ):
        pos, lbls = _select_cftime_ticks(meta.time_numeric, meta.time_labels)
        if meta.time_name == dx:
            fmt_kw["xticks"] = pos
            fmt_kw["xticklabels"] = lbls
        elif meta.time_name == dy:
            fmt_kw["yticks"] = pos
            fmt_kw["yticklabels"] = lbls
    if fmt_kw:
        ax.format(**fmt_kw)
    return fig, ax
