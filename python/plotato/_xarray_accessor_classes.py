"""Xarray DataArray/Dataset Plotato accessor classes and registration helpers."""

from __future__ import annotations

from typing import Any

from ._xarray_accessor_plot import xarray_plot

_REGISTERED_NAMES: set[str] = set()


class DataArrayPlotatoAccessor:
    """``da.plotato`` accessor registered on ``xarray.DataArray``."""

    def __init__(self, xarray_obj: object) -> None:
        self._obj = xarray_obj

    def __call__(self, **kwargs: Any) -> object:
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

    def line(self, **kwargs: Any) -> object:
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

    def contour(self, **kwargs: Any) -> object:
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

    def __init__(self, xarray_obj: object) -> None:
        self._obj = xarray_obj

    def __call__(self, **kwargs: Any) -> object:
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

    def line(self, **kwargs: Any) -> object:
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

    def contour(self, **kwargs: Any) -> object:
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
