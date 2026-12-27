"""Optional xarray plotting accessor and FacetGrid helper powered by Plotato.

Zero hard runtime dependency on `xarray`: works both via explicit
``plotato.xarray_plot(da, ...)`` and via ``da.plotato(...)`` / ``ds.plotato(...)``
after calling ``plotato.register_xarray_accessor()``.

Examples
--------
>>> import numpy as np
>>> import xarray as xr
>>> import plotato as plt
>>> t = np.linspace(0.0, 24.0, 49)
>>> da = xr.DataArray(290.0 + 4.0 * np.sin(2.0 * np.pi * t / 24.0), coords={"time": t}, dims=("time",), attrs={"long_name": "Air temperature", "units": "K"})
>>> fig, ax = plt.subplots()
>>> plt.xarray_plot(da, ax=ax)
>>> assert len(fig.to_svg()) > 0
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .axes import _format_xarray_label, _is_duck_xarray_dataarray
from .figure import subplots

_REGISTERED_NAMES: set[str] = set()


def _is_duck_dataset(obj: Any) -> bool:
    return (
        hasattr(obj, "data_vars")
        and hasattr(obj, "coords")
        and not _is_duck_xarray_dataarray(obj)
    )


def _coord_values(obj: Any, dim: str) -> list[Any]:
    coords = getattr(obj, "coords", {})
    if dim in coords:
        raw = getattr(coords[dim], "values", coords[dim])
        return list(np.asarray(raw).ravel())
    sizes = getattr(obj, "sizes", None)
    if sizes is not None and dim in sizes:
        return list(range(int(sizes[dim])))
    dims = tuple(getattr(obj, "dims", ()))
    if dim in dims and hasattr(obj, "shape"):
        return list(range(int(obj.shape[dims.index(dim)])))
    raise KeyError(f"Dimension {dim!r} not found")


def _select_dim(obj: Any, sel: dict[str, int]) -> Any:
    if hasattr(obj, "isel") and callable(obj.isel):
        return obj.isel(**sel)
    # Minimal duck-typed fallback for lightweight mock DataArrays in tests
    dims = list(getattr(obj, "dims", ()))
    coords = dict(getattr(obj, "coords", {}))
    arr = np.asarray(obj.values)
    index: list[Any] = [slice(None)] * arr.ndim
    kept_dims: list[str] = []
    for i, d in enumerate(dims):
        if d in sel:
            index[i] = int(sel[d])
        else:
            kept_dims.append(d)
    sub_vals = arr[tuple(index)]
    sub_coords = {d: coords[d] for d in kept_dims if d in coords}
    return _SimpleDataArray(
        sub_vals,
        dims=tuple(kept_dims),
        coords=sub_coords,
        attrs=dict(getattr(obj, "attrs", {}) or {}),
        name=getattr(obj, "name", None),
    )


class _SimpleDataArray:
    """Internal lightweight DataArray container for duck-typed slicing."""

    def __init__(
        self,
        values: Any,
        *,
        dims: tuple[str, ...],
        coords: dict[str, Any],
        attrs: dict[str, Any],
        name: str | None = None,
    ) -> None:
        self.values = np.asarray(values)
        self.dims = tuple(dims)
        self.coords = coords
        self.attrs = attrs
        self.name = name

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


def _fmt_facet_val(val: Any) -> str:
    if isinstance(val, (float, np.floating)):
        return f"{float(val):g}"
    if isinstance(val, np.datetime64):
        return str(val)[:10]
    return str(val)


def _plot_dataarray_single(
    da: Any,
    ax: Any,
    *,
    kind: str | None = None,
    hue: str | None = None,
    colorbar: Any = None,
    colorbar_kw: dict[str, Any] | None = None,
    autoformat: bool = True,
    **kwargs: Any,
) -> Any:
    ndim = int(getattr(da, "ndim", np.asarray(da.values).ndim))
    eff_kind = kind.strip().lower() if isinstance(kind, str) else None
    if eff_kind is None:
        if ndim == 1:
            eff_kind = "line"
        elif ndim == 2 and hue is not None:
            eff_kind = "line"
        elif ndim == 2:
            eff_kind = "pcolormesh"
        else:
            eff_kind = "hist"

    if eff_kind in ("line", "plot"):
        if hue is not None:
            return ax.plot(
                data=da,
                hue=hue,
                autoformat=autoformat,
                **kwargs,
            )
        return ax.plot(da, autoformat=autoformat, **kwargs)

    if eff_kind == "scatter":
        dims = tuple(getattr(da, "dims", ()))
        coords = getattr(da, "coords", {})
        if dims and dims[0] in coords:
            xv = getattr(coords[dims[0]], "values", coords[dims[0]])
        else:
            xv = np.arange(np.asarray(da.values).size, dtype=np.float64)
        res = ax.scatter(xv, np.asarray(da.values).ravel(), **kwargs)
        if autoformat:
            xl = (
                _format_xarray_label(coords[dims[0]], fallback=str(dims[0]))
                if dims and dims[0] in coords
                else None
            )
            yl = _format_xarray_label(da)
            ax._apply_autoformat_labels(xl, yl)
        return res

    if eff_kind == "hist":
        res = ax.hist(np.asarray(da.values, dtype=np.float64).ravel(), **kwargs)
        if autoformat:
            xl = _format_xarray_label(da)
            if xl:
                ax._apply_autoformat_labels(xl, "Count")
        return res

    eff_cb = "r" if colorbar is None else colorbar
    if eff_kind == "imshow":
        return ax.imshow(
            da,
            colorbar=eff_cb,
            colorbar_kw=colorbar_kw,
            autoformat=autoformat,
            **kwargs,
        )
    if eff_kind == "contour":
        return ax.contour(
            da,
            colorbar=eff_cb,
            colorbar_kw=colorbar_kw,
            autoformat=autoformat,
            **kwargs,
        )
    if eff_kind == "contourf":
        return ax.contourf(
            da,
            colorbar=eff_cb,
            colorbar_kw=colorbar_kw,
            autoformat=autoformat,
            **kwargs,
        )
    if eff_kind in ("pcolormesh", "quadmesh", "surface"):
        return ax.pcolormesh(
            da,
            colorbar=eff_cb,
            colorbar_kw=colorbar_kw,
            autoformat=autoformat,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported xarray plot kind {kind!r}. Expected one of "
        "'line', 'scatter', 'hist', 'imshow', 'pcolormesh', 'contour', 'contourf'."
    )


def _facet_dataarray(
    da: Any,
    *,
    kind: str | None = None,
    col: str | None = None,
    row: str | None = None,
    col_wrap: int | None = None,
    hue: str | None = None,
    share: bool | int = True,
    colorbar: Any = None,
    colorbar_kw: dict[str, Any] | None = None,
    autoformat: bool = True,
    figsize: tuple[float, float] | None = None,
    proj: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    col_vals = _coord_values(da, col) if col is not None else [None]
    row_vals = _coord_values(da, row) if row is not None else [None]

    if row is None and col is not None and col_wrap is not None and col_wrap > 0:
        n_panels = len(col_vals)
        ncols = min(int(col_wrap), n_panels)
        nrows = math.ceil(n_panels / ncols)
        panel_specs: list[tuple[int, int, dict[str, int], str]] = []
        for idx, cv in enumerate(col_vals):
            r = idx // ncols
            c = idx % ncols
            panel_specs.append((r, c, {col: idx}, f"{col} = {_fmt_facet_val(cv)}"))
    else:
        nrows = len(row_vals)
        ncols = len(col_vals)
        panel_specs = []
        for r, rv in enumerate(row_vals):
            for c, cv in enumerate(col_vals):
                sel: dict[str, int] = {}
                parts: list[str] = []
                if row is not None:
                    sel[row] = r
                    parts.append(f"{row} = {_fmt_facet_val(rv)}")
                if col is not None:
                    sel[col] = c
                    parts.append(f"{col} = {_fmt_facet_val(cv)}")
                panel_specs.append((r, c, sel, ", ".join(parts)))

    sub_kw: dict[str, Any] = {"nrows": nrows, "ncols": ncols, "share": share}
    if figsize is not None:
        sub_kw["figsize"] = figsize
    if proj is not None:
        sub_kw["proj"] = proj
    fig, axs = subplots(**sub_kw)

    # Compute unified vmin/vmax across all facets for 2D color-mapped plots
    sample_sub = _select_dim(da, panel_specs[0][2])
    sample_ndim = int(getattr(sample_sub, "ndim", np.asarray(sample_sub.values).ndim))
    eff_kind = kind.strip().lower() if isinstance(kind, str) else None
    is_2d_facet = eff_kind in ("imshow", "pcolormesh", "contour", "contourf") or (
        eff_kind is None and sample_ndim == 2 and hue is None
    )

    plot_kw = dict(kwargs)
    if is_2d_facet and "vmin" not in plot_kw and "vmax" not in plot_kw:
        vals_all = np.asarray(da.values, dtype=np.float64)
        finite = vals_all[np.isfinite(vals_all)]
        if finite.size > 0:
            plot_kw["vmin"] = float(np.min(finite))
            plot_kw["vmax"] = float(np.max(finite))

    last_mappable = None
    used_cells: set[tuple[int, int]] = set()
    for r, c, sel, title in panel_specs:
        used_cells.add((r, c))
        ax_i = (
            axs[r, c]
            if (nrows > 1 and ncols > 1)
            else (
                axs[c]
                if nrows == 1 and ncols > 1
                else (axs[r] if ncols == 1 and nrows > 1 else axs)
            )
        )
        sub_da = _select_dim(da, sel)
        m = _plot_dataarray_single(
            sub_da,
            ax_i,
            kind=eff_kind,
            hue=hue,
            colorbar=False,
            autoformat=autoformat,
            **plot_kw,
        )
        if m is not None and hasattr(m, "colormap"):
            last_mappable = m
        ax_i.format(title=title)

    # Hide unused trailing cells when col_wrap leaves blanks
    if nrows * ncols > len(panel_specs):
        for r in range(nrows):
            for c in range(ncols):
                if (r, c) not in used_cells:
                    ax_blank = axs[r, c] if (nrows > 1 and ncols > 1) else axs[c]
                    ax_blank.format(spines=False, grid=False, xticks=[], yticks=[])

    if is_2d_facet and last_mappable is not None and colorbar is not False:
        cb_loc = "r" if (colorbar is None or colorbar is True) else colorbar
        cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
        if autoformat and "label" not in cb_kw:
            auto_lbl = _format_xarray_label(da)
            if auto_lbl:
                cb_kw["label"] = auto_lbl
        fig.colorbar(last_mappable, loc=cb_loc, **cb_kw)

    return fig, axs


def xarray_plot(
    obj: Any,
    *,
    kind: str | None = None,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    col: str | None = None,
    row: str | None = None,
    col_wrap: int | None = None,
    ax: Any = None,
    figsize: tuple[float, float] | None = None,
    proj: Any = None,
    share: bool | int = True,
    colorbar: Any = None,
    colorbar_kw: dict[str, Any] | None = None,
    autoformat: bool = True,
    **kwargs: Any,
) -> Any:
    """Plot an xarray ``DataArray`` or ``Dataset`` with Plotato (including FacetGrids).

    Single-panel plots return the rendered artist or :class:`Mappable` (creating a new
    figure and axes when ``ax`` is omitted), while faceted plots (``col`` and/or ``row``)
    return ``(fig, axs)``.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Input labeled array or dataset (also accepts duck-typed objects with
        ``.values``, ``.dims``, ``.coords``, and ``.attrs``).
    kind : {'line', 'plot', 'scatter', 'hist', 'imshow', 'pcolormesh', 'contour', 'contourf'}, optional
        Plot geometry kind; automatically inferred from dimensionality when ``None``.
    x : str, optional
        Coordinate or variable name mapped to the horizontal x-axis (for ``Dataset`` inputs).
    y : str, optional
        Variable name mapped to the vertical y-axis (for ``Dataset`` inputs).
    hue : str, optional
        Dimension or variable name mapped to distinct series colors.
    col : str, optional
        Dimension name along which to facet panels into grid columns.
    row : str, optional
        Dimension name along which to facet panels into grid rows.
    col_wrap : int, optional
        Wrap column facets into multiple rows with at most ``col_wrap`` columns per row.
    ax : Axes, optional
        Existing target :class:`Axes` for single-panel plots (a new figure is created if ``None``).
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches when creating a new figure.
    proj : str, Proj, or dict, optional
        Optional subplot projection forwarded to :func:`plotato.subplots`.
    share : bool or int, default True
        Axis sharing setting for faceted grids.
    colorbar : bool or str, optional
        Enable or position a colorbar (e.g. ``True``, ``"r"``, ``"b"``, or ``False``).
    colorbar_kw : dict of str to Any, optional
        Additional keyword arguments forwarded to :meth:`Axes.colorbar` / :meth:`Figure.colorbar`.
    autoformat : bool, default True
        Automatically populate axis and colorbar labels from coordinate names and CF ``attrs``.
    **kwargs : Any
        Additional plotting options forwarded to the underlying ``Axes`` plot method.

    Returns
    -------
    Any
        Artist or :class:`Mappable` for single-panel plots, or ``(fig, axs)`` for faceted plots.

    Examples
    --------
    >>> import types
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 60)
    >>> da = types.SimpleNamespace(
    ...     values=np.sin(t), dims=("time",), name="signal",
    ...     coords={"time": types.SimpleNamespace(values=t, attrs={"units": "s"})},
    ...     attrs={"long_name": "Signal", "units": "mV"},
    ... )
    >>> fig, ax = plt.subplots()
    >>> plt.xarray_plot(da, kind="line", ax=ax, color="#2563eb")
    >>> assert len(fig.to_svg()) > 0
    """
    if _is_duck_dataset(obj):
        if y is None:
            data_vars = list(obj.data_vars)
            if not data_vars:
                raise ValueError("Dataset has no data variables to plot")
            target = obj[data_vars[0]]
            return xarray_plot(
                target,
                kind=kind,
                hue=hue,
                col=col,
                row=row,
                col_wrap=col_wrap,
                ax=ax,
                figsize=figsize,
                proj=proj,
                share=share,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                autoformat=autoformat,
                **kwargs,
            )
        if x is None and y in obj.data_vars:
            return xarray_plot(
                obj[y],
                kind=kind,
                hue=hue,
                col=col,
                row=row,
                col_wrap=col_wrap,
                ax=ax,
                figsize=figsize,
                proj=proj,
                share=share,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                autoformat=autoformat,
                **kwargs,
            )
        if ax is None:
            sub_kw: dict[str, Any] = {}
            if figsize is not None:
                sub_kw["figsize"] = figsize
            if proj is not None:
                sub_kw["proj"] = proj
            _, ax = subplots(**sub_kw)
        eff_kind = (kind or "scatter").strip().lower()
        if eff_kind in ("line", "plot"):
            return ax.plot(data=obj, x=x, y=y, hue=hue, autoformat=autoformat, **kwargs)
        if eff_kind == "scatter":
            return ax.scatter(data=obj, x=x, y=y, hue=hue, **kwargs)
        raise ValueError(
            f"Unsupported Dataset plot kind {kind!r} with explicit x/y; use 'line' or 'scatter'."
        )

    if not _is_duck_xarray_dataarray(obj):
        raise TypeError(
            f"xarray_plot() expects an xarray DataArray or Dataset, got {type(obj).__name__}"
        )

    if col is not None or row is not None:
        return _facet_dataarray(
            obj,
            kind=kind,
            col=col,
            row=row,
            col_wrap=col_wrap,
            hue=hue,
            share=share,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            autoformat=autoformat,
            figsize=figsize,
            proj=proj,
            **kwargs,
        )

    if ax is None:
        sub_kw = {}
        if figsize is not None:
            sub_kw["figsize"] = figsize
        if proj is not None:
            sub_kw["proj"] = proj
        _, ax = subplots(**sub_kw)

    return _plot_dataarray_single(
        obj,
        ax,
        kind=kind,
        hue=hue,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
        autoformat=autoformat,
        **kwargs,
    )


class DataArrayPlotatoAccessor:
    """``da.plotato`` accessor registered on ``xarray.DataArray``."""

    def __init__(self, xarray_obj: Any) -> None:
        self._obj = xarray_obj

    def __call__(self, **kwargs: Any) -> Any:
        return xarray_plot(self._obj, **kwargs)

    def plot(self, **kwargs: Any) -> Any:
        """Plot this ``DataArray`` using automatic dimensionality-based dispatch.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot`.

        Returns
        -------
        Any
            Rendered artist, :class:`Mappable`, or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, **kwargs)

    def line(self, **kwargs: Any) -> Any:
        """Draw a 1D line plot from this ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="line"``.

        Returns
        -------
        Any
            Rendered line artist or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="line", **kwargs)

    def scatter(self, **kwargs: Any) -> Any:
        """Draw a scatter plot from this ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="scatter"``.

        Returns
        -------
        Any
            Rendered scatter artist or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="scatter", **kwargs)

    def hist(self, **kwargs: Any) -> Any:
        """Draw a histogram of values in this ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="hist"``.

        Returns
        -------
        Any
            Rendered histogram artist or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="hist", **kwargs)

    def imshow(self, **kwargs: Any) -> Any:
        """Draw a raster image plot from this 2D ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="imshow"``.

        Returns
        -------
        Any
            Rendered :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="imshow", **kwargs)

    def pcolormesh(self, **kwargs: Any) -> Any:
        """Draw a pseudocolor mesh from this 2D ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="pcolormesh"``.

        Returns
        -------
        Any
            Rendered :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="pcolormesh", **kwargs)

    def contour(self, **kwargs: Any) -> Any:
        """Draw contour lines from this 2D ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="contour"``.

        Returns
        -------
        Any
            Rendered contour :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="contour", **kwargs)

    def contourf(self, **kwargs: Any) -> Any:
        """Draw filled contours from this 2D ``DataArray``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="contourf"``.

        Returns
        -------
        Any
            Rendered filled-contour :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="contourf", **kwargs)

    def add_cyclic(self, dim: str | None = None, period: float = 360.0) -> Any:
        """Return a copy of this ``DataArray`` with a cyclic wrap column along longitude.

        Parameters
        ----------
        dim : str, optional
            Longitude dimension name (auto-detected from CF metadata when omitted).
        period : float, default 360.0
            Cyclic coordinate period in coordinate units.

        Returns
        -------
        xarray.DataArray
            Wrapped copy with one extra cyclic slice appended along ``dim``.
        """
        from .geo_io import add_cyclic as _add_cyclic

        return _add_cyclic(self._obj, dim=dim, period=period)


class DatasetPlotatoAccessor:
    """``ds.plotato`` accessor registered on ``xarray.Dataset``."""

    def __init__(self, xarray_obj: Any) -> None:
        self._obj = xarray_obj

    def __call__(self, **kwargs: Any) -> Any:
        return xarray_plot(self._obj, **kwargs)

    def plot(self, **kwargs: Any) -> Any:
        """Plot this ``Dataset`` using automatic variable/kind dispatch.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot`.

        Returns
        -------
        Any
            Rendered artist, :class:`Mappable`, or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, **kwargs)

    def line(self, **kwargs: Any) -> Any:
        """Draw a line plot from variables in this ``Dataset``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments (such as ``x``, ``y``, ``hue``) forwarded to :func:`xarray_plot`.

        Returns
        -------
        Any
            Rendered line artist or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="line", **kwargs)

    def scatter(self, **kwargs: Any) -> Any:
        """Draw a scatter plot from variables in this ``Dataset``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments (such as ``x``, ``y``, ``hue``) forwarded to :func:`xarray_plot`.

        Returns
        -------
        Any
            Rendered scatter artist or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="scatter", **kwargs)

    def pcolormesh(self, **kwargs: Any) -> Any:
        """Draw a pseudocolor mesh from a 2D variable in this ``Dataset``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="pcolormesh"``.

        Returns
        -------
        Any
            Rendered :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="pcolormesh", **kwargs)

    def contour(self, **kwargs: Any) -> Any:
        """Draw contour lines from a 2D variable in this ``Dataset``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="contour"``.

        Returns
        -------
        Any
            Rendered contour :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="contour", **kwargs)

    def contourf(self, **kwargs: Any) -> Any:
        """Draw filled contours from a 2D variable in this ``Dataset``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="contourf"``.

        Returns
        -------
        Any
            Rendered filled-contour :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="contourf", **kwargs)

    def imshow(self, **kwargs: Any) -> Any:
        """Draw a raster image plot from a 2D variable in this ``Dataset``.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded to :func:`xarray_plot` with ``kind="imshow"``.

        Returns
        -------
        Any
            Rendered :class:`Mappable` or ``(fig, axs)`` for faceted grids.
        """
        return xarray_plot(self._obj, kind="imshow", **kwargs)

    def add_cyclic(self, dim: str | None = None, period: float = 360.0) -> Any:
        """Return a copy of this ``Dataset`` with a cyclic wrap column along longitude.

        Parameters
        ----------
        dim : str, optional
            Longitude dimension name (auto-detected from CF metadata when omitted).
        period : float, default 360.0
            Cyclic coordinate period in coordinate units.

        Returns
        -------
        xarray.Dataset
            Wrapped copy with one extra cyclic slice appended along ``dim``.
        """
        from .geo_io import add_cyclic as _add_cyclic

        return _add_cyclic(self._obj, dim=dim, period=period)


def register_xarray_accessor(name: str = "plotato") -> bool:
    """Register ``da.<name>`` and ``ds.<name>`` accessors on ``xarray`` if installed.

    Parameters
    ----------
    name : str, default 'plotato'
        Attribute name attached to ``xarray.DataArray`` and ``xarray.Dataset``.

    Returns
    -------
    bool
        ``True`` when registered (or already registered), ``False`` if ``xarray``
        is not installed in the active environment.

    Examples
    --------
    >>> import numpy as np
    >>> import xarray as xr
    >>> import plotato as plt
    >>> ok = plt.register_xarray_accessor("plotato")
    >>> da = xr.DataArray(np.sin(np.linspace(0.0, 6.0, 40)), dims=("x",), attrs={"long_name": "Signal"})
    >>> fig, ax = plt.subplots()
    >>> da.plotato.line(ax=ax)
    >>> assert ok is True and len(fig.to_svg()) > 0
    """
    if name in _REGISTERED_NAMES:
        return True
    try:
        import xarray as xr
    except ImportError:
        return False
    xr.register_dataarray_accessor(name)(DataArrayPlotatoAccessor)
    xr.register_dataset_accessor(name)(DatasetPlotatoAccessor)
    _REGISTERED_NAMES.add(name)
    return True


__all__: Sequence[str] = (
    "DataArrayPlotatoAccessor",
    "DatasetPlotatoAccessor",
    "register_xarray_accessor",
    "xarray_plot",
)
