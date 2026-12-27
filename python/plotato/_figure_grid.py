"""SubplotGrid (AxesGrid), projections, and top-level subplots/figure constructors."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._figure_helpers import (
    JOURNAL_SIZES,
    _coerce_color_arg,
    _coerce_label_list,
    _coerce_spacing_pt,
    _coerce_unit_in,
    _format_axes_list,
    _norm_index,
    _normalize_figure_facecolor,
    _opt_bool,
    _parse_share_arg,
    _slice_indices,
)
from ._plotato import FigureHandle, available_geo_projections, available_journals
from ._plotato import journal_preset_info as _journal_preset_info
from ._typing import BackendName, FigureFormatKwargs, Unpack
from .axes import Axes
from .colors import Cycle, resolve_cycle_spec
from .rc import rc

if TYPE_CHECKING:
    from .figure import Figure
    from .gridspec import GridSpec

_MultiPanelCount = Literal[
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
]

_GEO_2_TO_1_PROJECTIONS = frozenset(
    {
        "platecarree",
        "robinson",
        "mollweide",
        "equal_earth",
        "hammer",
        "aitoff",
        "sinu",
        "eck1",
        "eck2",
        "eck3",
        "eck4",
        "eck5",
        "eck6",
        "kav7",
        "wintri",
        "mill",
        "cea",
        "behrmann",
        "gall",
        "peters",
        "igh",
    }
)


def _default_proj_aspect(proj_item: Any) -> float:
    """Return natural width/height aspect ratio for a reference subplot projection."""
    if proj_item is None:
        return 1.0
    if isinstance(proj_item, Proj):
        return _default_proj_aspect(proj_item.name)
    crs_params = _extract_cartopy_crs_params(proj_item)
    if crs_params is not None:
        return 2.0 if crs_params[0] in _GEO_2_TO_1_PROJECTIONS else 1.0
    if isinstance(proj_item, str):
        p = proj_item.strip().lower()
        if p in ("ternary", "simplex"):
            return 1.16
        canon = _GEO_PROJECTION_ALIASES.get(p)
        if canon in _GEO_2_TO_1_PROJECTIONS:
            return 2.0
    return 1.0


class Proj:
    """Projection specification helper accepted by :func:`subplots` and :meth:`Figure.subplot`.

    Parameters
    ----------
    name : str or Proj
        Projection name (such as ``"robinson"``, ``"mercator"``, ``"ortho"``,
        ``"polar"``, ``"3d"``, ``"ternary"``) or an existing ``Proj`` instance to clone.
    **kwargs : Any
        Projection-specific parameters such as ``central_longitude``, ``lon_0``,
        ``central_latitude``, ``lat_0``, or ``standard_parallels``.

    Examples
    --------
    >>> import plotato as plt
    >>> proj = plt.Proj("robinson", central_longitude=15.0)
    >>> fig, ax = plt.subplots(proj=proj)
    >>> ax.format(coast=True, title="Robinson Projection")
    >>> assert proj.to_dict()["name"] == "robinson"
    """

    def __init__(self, name: str | Proj, **kwargs: Any) -> None:
        if isinstance(name, Proj):
            self.name = name.name
            merged = dict(name.kwargs)
            merged.update(kwargs)
            self.kwargs = merged
        else:
            if not isinstance(name, str):
                raise TypeError(f"Proj name must be a str, got {type(name).__name__}")
            self.name = name
            self.kwargs = dict(kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this projection specification to a plain dictionary.

        Returns
        -------
        dict of str to Any
            Dictionary containing ``"name"`` plus all configured projection parameters.
        """
        return {"name": self.name, **self.kwargs}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Proj):
            return NotImplemented
        return self.name == other.name and self.kwargs == other.kwargs

    def __repr__(self) -> str:
        kw_str = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        if kw_str:
            return f"Proj({self.name!r}, {kw_str})"
        return f"Proj({self.name!r})"


class AxesGrid:
    """1D, 2D, and mosaic indexable container of `Axes` with broadcast `.format(...)` support."""

    def __init__(
        self,
        axes: Sequence[Axes],
        nrows: int,
        ncols: int,
        cells: Sequence[tuple[int, int, int, int]] | None = None,
        figure: Figure | None = None,
    ) -> None:
        self._axes = list(axes)
        self._nrows = int(nrows)
        self._ncols = int(ncols)
        self._cells = [tuple(c) for c in cells] if cells is not None else None
        self._figure = (
            figure
            if figure is not None
            else (getattr(self._axes[0], "_figure", None) if self._axes else None)
        )
        self._is_mosaic = self._cells is not None
        if self._cells is not None:
            if len(self._axes) != len(self._cells):
                raise ValueError(
                    f"expected {len(self._cells)} mosaic axes, got {len(self._axes)}"
                )
            cell_map: list[list[Axes | None]] = [
                [None for _ in range(self._ncols)] for _ in range(self._nrows)
            ]
            for ax, (r, c, rs, cs) in zip(self._axes, self._cells):
                for rr in range(r, r + rs):
                    for cc in range(c, c + cs):
                        cell_map[rr][cc] = ax
            self._cell_map: list[list[Axes | None]] = cell_map
            self._grid: list[list[Axes]] = []
        else:
            if len(self._axes) != self._nrows * self._ncols:
                raise ValueError(
                    f"expected {self._nrows * self._ncols} axes, got {len(self._axes)}"
                )
            self._cell_map = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]
            self._grid = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]

    @property
    def shape(self) -> tuple[int, int]:
        """Grid dimensions ``(nrows, ncols)``."""
        return (self._nrows, self._ncols)

    @property
    def flat(self) -> list[Axes]:
        """Shallow list copy of all :class:`Axes` in row-major order."""
        return list(self._axes)

    @property
    def figure(self) -> Figure | None:
        """Parent :class:`Figure` owning this axes grid, or ``None`` if detached."""
        return self._figure

    @property
    def gridspec(self) -> Any:
        """Parent figure's :class:`GridSpec` (or a default ``GridSpec(nrows, ncols)``)."""
        if self._figure is not None:
            return self._figure.gridspec
        from .gridspec import GridSpec

        return GridSpec(self._nrows, self._ncols)

    def insert(self, idx: int, ax: Axes) -> None:
        """Insert an :class:`Axes` into this grid at flat index ``idx``.

        Parameters
        ----------
        idx : int
            Zero-based insertion index in the flat axes sequence.
        ax : Axes
            Axes instance to insert into the grid container.
        """
        self._axes.insert(int(idx), ax)
        if self._figure is None and getattr(ax, "_figure", None) is not None:
            self._figure = ax._figure
        if self._is_mosaic:
            return
        if len(self._axes) == self._nrows * self._ncols:
            self._cell_map = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]
            self._grid = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]
        elif self._nrows == 1:
            self._ncols = len(self._axes)
            self._cell_map = [list(self._axes)]
            self._grid = [list(self._axes)]
        elif self._ncols == 1:
            self._nrows = len(self._axes)
            self._cell_map = [[a] for a in self._axes]
            self._grid = [[a] for a in self._axes]
        else:
            self._grid = []
            self._is_mosaic = True

    def __len__(self) -> int:
        return len(self._axes)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, AxesGrid):
            return self._axes == other._axes
        if isinstance(other, list):
            return self._axes == other
        return NotImplemented

    def __iter__(self) -> Iterator[Axes]:
        return iter(self._axes)

    def __repr__(self) -> str:
        if self._is_mosaic:
            return f"AxesGrid(mosaic=({self._nrows}, {self._ncols}), axes={len(self._axes)})"
        return f"AxesGrid(shape=({self._nrows}, {self._ncols}))"

    @overload
    def __getitem__(
        self,
        key: int
        | np.integer[Any]
        | tuple[int | np.integer[Any], int | np.integer[Any]],
    ) -> Axes: ...

    @overload
    def __getitem__(
        self,
        key: slice
        | Sequence[int | np.integer[Any]]
        | np.ndarray[Any, Any]
        | tuple[
            int
            | np.integer[Any]
            | slice
            | Sequence[int | np.integer[Any]]
            | np.ndarray[Any, Any],
            slice | Sequence[int | np.integer[Any]] | np.ndarray[Any, Any],
        ]
        | tuple[
            slice | Sequence[int | np.integer[Any]] | np.ndarray[Any, Any],
            int
            | np.integer[Any]
            | slice
            | Sequence[int | np.integer[Any]]
            | np.ndarray[Any, Any],
        ],
    ) -> AxesGrid: ...

    def __getitem__(self, key: Any) -> Axes | AxesGrid:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("AxesGrid expects at most 2 indices (row, col)")
            r_key, c_key = key
            if isinstance(r_key, (int, np.integer)) and isinstance(
                c_key, (int, np.integer)
            ):
                r = _norm_index(int(r_key), self._nrows)
                c = _norm_index(int(c_key), self._ncols)
                ax = self._cell_map[r][c]
                if ax is None:
                    raise IndexError(f"mosaic cell ({r}, {c}) is empty")
                return ax
            if self._is_mosaic:
                rows = _slice_indices(r_key, self._nrows)
                cols = _slice_indices(c_key, self._ncols)
                seen: set[int] = set()
                sub: list[Axes] = []
                for r in rows:
                    for c in cols:
                        ax = self._cell_map[r][c]
                        if ax is not None and ax._id not in seen:
                            seen.add(ax._id)
                            sub.append(ax)
                return AxesGrid(sub, 1, len(sub), figure=self._figure)
            rows = _slice_indices(r_key, self._nrows)
            cols = _slice_indices(c_key, self._ncols)
            sub = [self._grid[r][c] for r in rows for c in cols]
            return AxesGrid(sub, len(rows), len(cols), figure=self._figure)

        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            idx = _norm_index(int(key), len(self._axes))
            return self._axes[idx]

        if isinstance(key, slice):
            sub = self._axes[key]
            if not self._is_mosaic and self._ncols == 1 and self._nrows > 1:
                return AxesGrid(sub, len(sub), 1, figure=self._figure)
            return AxesGrid(sub, 1, len(sub), figure=self._figure)

        if isinstance(key, (Sequence, np.ndarray)) and not isinstance(
            key, (str, bytes, tuple)
        ):
            idxs = _slice_indices(key, len(self._axes))
            sub = [self._axes[i] for i in idxs]
            if not self._is_mosaic and self._ncols == 1 and self._nrows > 1:
                return AxesGrid(sub, len(sub), 1, figure=self._figure)
            return AxesGrid(sub, 1, len(sub), figure=self._figure)

        raise TypeError(
            f"AxesGrid indices must be integers, slices, sequences, or 2-tuples, not {type(key).__name__}"
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        if not self._axes:
            raise AttributeError(
                f"{type(self).__name__!r} has no axes for attribute {name!r}"
            )
        sample = getattr(self._axes[0], name)
        if not callable(sample):
            return [getattr(ax, name) for ax in self._axes]

        def _broadcast(*args: Any, **kwargs: Any) -> Any:
            results = [getattr(ax, name)(*args, **kwargs) for ax in self._axes]
            if all(r is ax for r, ax in zip(results, self._axes)):
                return self
            if all(isinstance(r, Axes) for r in results):
                return AxesGrid(
                    results,
                    self._nrows,
                    self._ncols,
                    cells=self._cells,
                    figure=self._figure,
                )
            return results

        _broadcast.__name__ = name
        _broadcast.__qualname__ = f"{type(self).__name__}.{name}"
        return _broadcast

    def format(self, **kwargs: Unpack[FigureFormatKwargs]) -> AxesGrid:
        """Broadcast ``ax.format(**kwargs)`` across every axes in this grid.

        Parameters
        ----------
        **kwargs : FigureFormatKwargs
            Any ``Axes.format`` option (``title``, ``xlabel``, ``xlim``, ``grid``, ``coast``, …)
            or figure-level option (``suptitle``, ``abc``, ``abcloc``, ``leftlabels``,
            ``toplabels``, ``wspace``, ``hspace``, ``theme``). Dict values apply per-axes
            overrides by 1-based subplot index (or 0-based when ``0`` is present).

        Returns
        -------
        AxesGrid
            This grid for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.0))
        >>> axs[0].plot(x, np.sin(x), color="#2563eb")
        >>> axs[1].plot(x, np.cos(x), color="#0f766e")
        >>> axs.format(xlabel="Phase ($\\theta$, rad)", ylim=(-1.2, 1.2), abc="a.")
        >>> assert len(axs) == 2
        """
        kw = dict(kwargs)
        fig_keys = (
            "suptitle",
            "figtitle",
            "suptitlesize",
            "suptitleweight",
            "suptitlepad",
            "suptitlecolor",
            "abc",
            "abcloc",
            "abc_loc",
            "abcborder",
            "abcbbox",
            "abcsize",
            "abcweight",
            "abccolor",
            "abcpad",
            "leftlabels",
            "rightlabels",
            "toplabels",
            "bottomlabels",
            "collabels",
            "rowlabels",
            "toplabelweight",
            "leftlabelweight",
            "rightlabelweight",
            "bottomlabelweight",
            "toplabelsize",
            "leftlabelsize",
            "rightlabelsize",
            "bottomlabelsize",
            "wspace",
            "hspace",
            "space",
            "left",
            "right",
            "top",
            "bottom",
            "outerpad",
            "innerpad",
            "panelpad",
            "tight",
            "includepanels",
            "align_row_titles",
            "theme",
            "dpi",
            "size_in",
            "figsize",
            "text_mode",
            "typst_preamble",
        )
        fig_kw: dict[str, Any] = {}
        for fk in fig_keys:
            if fk in kw:
                fig_kw[fk] = kw.pop(fk)

        if fig_kw:
            if self._figure is not None:
                self._figure.format(**fig_kw)
            elif self._axes:
                handle = self._axes[0]._handle
                if fig_kw.get("suptitle") is not None:
                    handle.set_suptitle(str(fig_kw["suptitle"]))
                if fig_kw.get("text_mode") is not None:
                    handle.set_text_mode(str(fig_kw["text_mode"]))
                if fig_kw.get("typst_preamble") is not None:
                    handle.set_typst_preamble(str(fig_kw["typst_preamble"]))
                abc = fig_kw.get("abc")
                abcloc = fig_kw.get("abcloc", fig_kw.get("abc_loc"))
                if abc is not None:
                    loc = str(abcloc) if abcloc is not None else str(rc["abcloc"])
                    if abc is False:
                        handle.set_abc(None, loc)
                    elif abc is True:
                        handle.set_abc("a", loc)
                    else:
                        handle.set_abc(str(abc), loc)
                if any(
                    fig_kw.get(k) is not None
                    for k in ("leftlabels", "rightlabels", "toplabels", "bottomlabels")
                ):
                    handle.set_grid_super_labels(
                        left=_coerce_label_list(fig_kw.get("leftlabels")),
                        right=_coerce_label_list(fig_kw.get("rightlabels")),
                        top=_coerce_label_list(fig_kw.get("toplabels")),
                        bottom=_coerce_label_list(fig_kw.get("bottomlabels")),
                    )

        if kw:
            _format_axes_list(self._axes, kw)
        return self

    def twinx(self) -> AxesGrid:
        """Broadcast ``ax.twinx()`` across all axes in this grid.

        Returns
        -------
        AxesGrid
            Grid of newly created right-hand twin y-axes aligned with each subplot.
        """
        return AxesGrid(
            [ax.twinx() for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    def twiny(self) -> AxesGrid:
        """Broadcast ``ax.twiny()`` across all axes in this grid.

        Returns
        -------
        AxesGrid
            Grid of newly created top-side twin x-axes aligned with each subplot.
        """
        return AxesGrid(
            [ax.twiny() for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    alty = twinx
    altx = twiny

    def dualx(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast ``ax.dualx(*args, **kwargs)`` across all axes in this grid.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to :meth:`Axes.dualx` (typically the
            forward/inverse transform functions or scale specification).
        **kwargs : Any
            Keyword arguments forwarded to :meth:`Axes.dualx` (such as ``label`` or
            formatting keywords).

        Returns
        -------
        AxesGrid
            Grid of secondary top x-axes created on each subplot.
        """
        return AxesGrid(
            [ax.dualx(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    def dualy(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast ``ax.dualy(*args, **kwargs)`` across all axes in this grid.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to :meth:`Axes.dualy` (typically the
            forward/inverse transform functions or scale specification).
        **kwargs : Any
            Keyword arguments forwarded to :meth:`Axes.dualy` (such as ``label`` or
            formatting keywords).

        Returns
        -------
        AxesGrid
            Grid of secondary right y-axes created on each subplot.
        """
        return AxesGrid(
            [ax.dualy(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    def panel(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast ``ax.panel(*args, **kwargs)`` across all axes in this grid.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to :meth:`Axes.panel` (typically ``side``).
        **kwargs : Any
            Keyword arguments forwarded to :meth:`Axes.panel` (such as ``width``,
            ``space``, ``share``).

        Returns
        -------
        AxesGrid
            Grid of attached side-panel axes created on each subplot.
        """
        return AxesGrid(
            [ax.panel(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    panel_axes = panel

    def inset(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast ``ax.inset(*args, **kwargs)`` across all axes in this grid.

        Parameters
        ----------
        *args : Any
            Positional arguments forwarded to :meth:`Axes.inset` (typically ``bounds``).
        **kwargs : Any
            Keyword arguments forwarded to :meth:`Axes.inset` (such as ``transform``,
            ``zoom``, ``zoom_kw``).

        Returns
        -------
        AxesGrid
            Grid of inset axes created inside each subplot.
        """
        return AxesGrid(
            [ax.inset(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    inset_axes = inset

    def share_labels(self, *args: Any, axis: str = "both", **kwargs: Any) -> AxesGrid:
        """No-op compatibility helper (Plotato's layout engine shares labels automatically).

        Parameters
        ----------
        *args : Any
            Ignored positional compatibility arguments.
        axis : {'x', 'y', 'both'}, default 'both'
            Axis channel validated for compatibility (``'x'``, ``'y'``, or ``'both'``).
        **kwargs : Any
            Ignored keyword compatibility arguments.

        Returns
        -------
        AxesGrid
            ``self`` for method chaining.
        """
        if str(axis).strip().lower() not in ("x", "y", "both"):
            raise ValueError(f"axis must be 'x', 'y', or 'both', got {axis!r}")
        return self


_GEO_PROJECTION_ALIASES: dict[str, str] = {
    "geo": "platecarree",
    "eqc": "platecarree",
    "longlat": "platecarree",
    "pcarree": "platecarree",
    "cyl": "platecarree",
    "platecarree": "platecarree",
    "plate_carree": "platecarree",
    "plate-carree": "platecarree",
    "equirectangular": "platecarree",
    "merc": "mercator",
    "mercator": "mercator",
    "robin": "robinson",
    "robinson": "robinson",
    "moll": "mollweide",
    "mollweide": "mollweide",
    "ortho": "orthographic",
    "orthographic": "orthographic",
    "eqearth": "equal_earth",
    "equal_earth": "equal_earth",
    "equalearth": "equal_earth",
    "equal-earth": "equal_earth",
    "hammer": "hammer",
    "aitoff": "aitoff",
    "sinu": "sinu",
    "sinusoidal": "sinu",
    "eck4": "eck4",
    "eckert4": "eck4",
    "eckert_iv": "eck4",
    "eckert-iv": "eck4",
    "npstere": "npstere",
    "north_polar_stereographic": "npstere",
    "north-polar-stereographic": "npstere",
    "northpolarstereo": "npstere",
    "north_polar_stereo": "npstere",
    "spstere": "spstere",
    "south_polar_stereographic": "spstere",
    "south-polar-stereographic": "spstere",
    "southpolarstereo": "spstere",
    "south_polar_stereo": "spstere",
    "kav7": "kav7",
    "kavrayskiy7": "kav7",
    "kavrayskiyvii": "kav7",
    "kavrayskiy_vii": "kav7",
    "kavrayskiy-vii": "kav7",
    "wintri": "wintri",
    "winkeltripel": "wintri",
    "winkel_tripel": "wintri",
    "winkel-tripel": "wintri",
    "npaeqd": "npaeqd",
    "north_polar_azimuthal_equidistant": "npaeqd",
    "northpolarazimuthalequidistant": "npaeqd",
    "north-polar-azimuthal-equidistant": "npaeqd",
    "spaeqd": "spaeqd",
    "south_polar_azimuthal_equidistant": "spaeqd",
    "southpolarazimuthalequidistant": "spaeqd",
    "south-polar-azimuthal-equidistant": "spaeqd",
    "nplaea": "nplaea",
    "north_polar_lambert_azimuthal_equal_area": "nplaea",
    "northpolarlambertazimuthalequalarea": "nplaea",
    "north-polar-lambert-azimuthal-equal-area": "nplaea",
    "splaea": "splaea",
    "south_polar_lambert_azimuthal_equal_area": "splaea",
    "southpolarlambertazimuthalequalarea": "splaea",
    "south-polar-lambert-azimuthal-equal-area": "splaea",
    "npgnom": "npgnom",
    "north_polar_gnomonic": "npgnom",
    "northpolargnomonic": "npgnom",
    "north-polar-gnomonic": "npgnom",
    "spgnom": "spgnom",
    "south_polar_gnomonic": "spgnom",
    "southpolargnomonic": "spgnom",
    "south-polar-gnomonic": "spgnom",
    "lcc": "lcc",
    "lambertconformal": "lcc",
    "lambert_conformal": "lcc",
    "lambert-conformal": "lcc",
    "lambert_conformal_conic": "lcc",
    "lambertconformalconic": "lcc",
    "aea": "aea",
    "albers": "aea",
    "albersequalarea": "aea",
    "albers_equal_area": "aea",
    "albers-equal-area": "aea",
    "laea": "laea",
    "lambertazimuthalequalarea": "laea",
    "lambert_azimuthal_equal_area": "laea",
    "lambert-azimuthal-equal-area": "laea",
    "aeqd": "aeqd",
    "azimuthalequidistant": "aeqd",
    "azimuthal_equidistant": "aeqd",
    "azimuthal-equidistant": "aeqd",
    "stere": "stere",
    "stereographic": "stere",
    "gnom": "gnom",
    "gnomonic": "gnom",
    "tmerc": "tmerc",
    "transversemercator": "tmerc",
    "transverse_mercator": "tmerc",
    "transverse-mercator": "tmerc",
    "mill": "mill",
    "miller": "mill",
    "eqdc": "eqdc",
    "equidistantconic": "eqdc",
    "equidistant_conic": "eqdc",
    "equidistant-conic": "eqdc",
    "geos": "geos",
    "geostationary": "geos",
    "rotpole": "rotpole",
    "rotatedpole": "rotpole",
    "rotated_pole": "rotpole",
    "rotated-pole": "rotpole",
    "igh": "igh",
    "goode": "igh",
    "goodehomolosine": "igh",
    "goode_homolosine": "igh",
    "goode-homolosine": "igh",
    "interruptedgoodehomolosine": "igh",
    "interrupted_goode_homolosine": "igh",
    "interrupted-goode-homolosine": "igh",
    "utm": "utm",
    "nsper": "nsper",
    "nearsideperspective": "nsper",
    "nearside_perspective": "nsper",
    "nearside-perspective": "nsper",
    "eck1": "eck1",
    "eckert1": "eck1",
    "eckert_i": "eck1",
    "eckert-i": "eck1",
    "eck2": "eck2",
    "eckert2": "eck2",
    "eckert_ii": "eck2",
    "eckert-ii": "eck2",
    "eck3": "eck3",
    "eckert3": "eck3",
    "eckert_iii": "eck3",
    "eckert-iii": "eck3",
    "eck5": "eck5",
    "eckert5": "eck5",
    "eckert_v": "eck5",
    "eckert-v": "eck5",
    "eck6": "eck6",
    "eckert6": "eck6",
    "eckert_vi": "eck6",
    "eckert-vi": "eck6",
    "cass": "cass",
    "cassini": "cass",
    "cassini_soldner": "cass",
    "cassini-soldner": "cass",
    "poly": "poly",
    "polyconic": "poly",
    "cea": "cea",
    "cylindricalequalarea": "cea",
    "cylindrical_equal_area": "cea",
    "cylindrical-equal-area": "cea",
    "lambertcylindrical": "cea",
    "lambert_cylindrical": "cea",
    "lambert-cylindrical": "cea",
    "lambert_cylindrical_equal_area": "cea",
    "behrmann": "behrmann",
    "gall": "gall",
    "peters": "peters",
    "gall_peters": "peters",
    "gall-peters": "peters",
    "gallpeters": "peters",
    "hobo_dyer": "hobo_dyer",
    "hobo-dyer": "hobo_dyer",
    "hobodyer": "hobo_dyer",
    "europp": "europp",
    "euro_pp": "europp",
    "euro-pp": "europp",
    "osgb": "osgb",
    "osgb36": "osgb",
    "osgb_1936": "osgb",
    "osgb-1936": "osgb",
    "british_national_grid": "osgb",
    "bng": "osgb",
    "healpix": "healpix",
    "hpx": "healpix",
    "spilhaus": "spilhaus",
    "oblique_mercator": "oblique_mercator",
    "obliquemercator": "oblique_mercator",
    "oblique-mercator": "oblique_mercator",
    "omerc": "oblique_mercator",
    "hotine": "oblique_mercator",
    "hotine_oblique_mercator": "oblique_mercator",
    "hotine-oblique-mercator": "oblique_mercator",
    "natural_earth": "natural_earth",
    "naturalearth": "natural_earth",
    "natural-earth": "natural_earth",
    "natearth": "natural_earth",
    "ne1": "natural_earth",
    "natural_earth1": "natural_earth",
    "natural-earth1": "natural_earth",
    "natural_earth_i": "natural_earth",
    "natural-earth-i": "natural_earth",
    "natural_earth2": "natural_earth2",
    "naturalearth2": "natural_earth2",
    "natural-earth2": "natural_earth2",
    "natural_earth_2": "natural_earth2",
    "natural-earth-2": "natural_earth2",
    "natural_earth_ii": "natural_earth2",
    "natural-earth-ii": "natural_earth2",
    "natearth2": "natural_earth2",
    "ne2": "natural_earth2",
    "wagner4": "wagner4",
    "wag4": "wagner4",
    "wagner_iv": "wagner4",
    "wagner-iv": "wagner4",
    "wagneriv": "wagner4",
    "wagner_4": "wagner4",
    "wagner-4": "wagner4",
    "putp2p": "wagner4",
    "wagner7": "wagner7",
    "wag7": "wagner7",
    "wagner_vii": "wagner7",
    "wagner-vii": "wagner7",
    "wagnervii": "wagner7",
    "wagner_7": "wagner7",
    "wagner-7": "wagner7",
    "bonne": "bonne",
    "werner": "werner",
    "two_point_equidistant": "two_point_equidistant",
    "twopointequidistant": "two_point_equidistant",
    "two-point-equidistant": "two_point_equidistant",
    "tpeqd": "two_point_equidistant",
}


_WCS_PROJECTION_CODES = (
    "tan",
    "sin",
    "arc",
    "stg",
    "zea",
    "ncp",
    "ait",
    "mol",
    "car",
    "mer",
    "cea",
    "sfl",
    "par",
    "cyp",
)


def _extract_sip_matrix(sip: Any, attr: str) -> list[list[float]] | None:
    mat = getattr(sip, attr, None)
    if mat is None:
        return None
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        return None
    return arr.tolist()


def _extract_astropy_wcs_params(obj: Any) -> dict[str, Any] | None:
    """Detect an `astropy.wcs.WCS` (or duck-typed WCS) and extract native FITS WCS + SIP parameters."""
    wcs_inner = getattr(obj, "wcs", None)
    if wcs_inner is None or not hasattr(wcs_inner, "ctype"):
        return None
    ctypes = list(wcs_inner.ctype)
    if len(ctypes) < 2:
        return None
    c0 = str(ctypes[0]).strip().upper()
    c1 = str(ctypes[1]).strip().upper()
    c0_base = c0[:-4] if c0.endswith("-SIP") else c0
    code = c0_base.rsplit("-", 1)[-1] if "-" in c0_base else c0_base
    if code.lower() not in _WCS_PROJECTION_CODES:
        return None
    crpix = (float(wcs_inner.crpix[0]), float(wcs_inner.crpix[1]))
    crval = (float(wcs_inner.crval[0]), float(wcs_inner.crval[1]))
    if hasattr(obj, "pixel_scale_matrix"):
        psm = obj.pixel_scale_matrix
        cd = (
            (float(psm[0, 0]), float(psm[0, 1])),
            (float(psm[1, 0]), float(psm[1, 1])),
        )
    elif hasattr(wcs_inner, "has_cd") and wcs_inner.has_cd():
        m = wcs_inner.cd
        cd = (
            (float(m[0, 0]), float(m[0, 1])),
            (float(m[1, 0]), float(m[1, 1])),
        )
    else:
        pc = wcs_inner.get_pc()
        cdelt = wcs_inner.cdelt
        cd = (
            (float(pc[0, 0] * cdelt[0]), float(pc[0, 1] * cdelt[0])),
            (float(pc[1, 0] * cdelt[1]), float(pc[1, 1] * cdelt[1])),
        )
    if c0.startswith("GLON") or c1.startswith("GLAT"):
        frame = "GALACTIC"
    elif c0.startswith("ELON") or c1.startswith("ELAT"):
        frame = "ECLIPTIC"
    else:
        frame = str(getattr(wcs_inner, "radesys", "ICRS") or "ICRS")

    sip = getattr(obj, "sip", None)
    return {
        "projection": code,
        "crpix": crpix,
        "crval": crval,
        "cd": cd,
        "frame": frame,
        "sip_a": _extract_sip_matrix(sip, "a") if sip is not None else None,
        "sip_b": _extract_sip_matrix(sip, "b") if sip is not None else None,
        "sip_ap": _extract_sip_matrix(sip, "ap") if sip is not None else None,
        "sip_bp": _extract_sip_matrix(sip, "bp") if sip is not None else None,
    }


def _extract_cartopy_crs_params(obj: Any) -> tuple[str, dict[str, Any]] | None:
    """Detect a `cartopy.crs.Projection` / `CRS` instance and extract `(proj_name, proj_kw)`."""
    if obj is None or isinstance(obj, (str, Proj, dict)):
        return None
    mod = getattr(type(obj), "__module__", "") or ""
    p4 = getattr(obj, "proj4_params", None)
    if not (mod.startswith("cartopy.crs") or isinstance(p4, dict)):
        return None
    cls_key = type(obj).__name__.strip().lower()
    proj_name = _GEO_PROJECTION_ALIASES.get(cls_key)
    if proj_name is None and isinstance(p4, dict):
        p4_proj = str(p4.get("proj", "")).strip().lower()
        proj_name = _GEO_PROJECTION_ALIASES.get(p4_proj)
    if proj_name is None:
        proj_name = "platecarree"
    kw: dict[str, Any] = {}
    if isinstance(p4, dict):
        if p4.get("lon_0") is not None:
            kw["center_lon"] = float(p4["lon_0"])
        if p4.get("lat_0") is not None:
            kw["center_lat"] = float(p4["lat_0"])
        if p4.get("lat_1") is not None and p4.get("lat_2") is not None:
            kw["std_parallels"] = (float(p4["lat_1"]), float(p4["lat_2"]))
        if p4.get("lat_ts") is not None:
            kw["std_parallel"] = float(p4["lat_ts"])
        if p4.get("h") is not None:
            kw["satellite_height"] = float(p4["h"])
        if p4.get("zone") is not None:
            kw["zone"] = int(p4["zone"])
        if "south" in p4:
            kw["southern"] = True
        if p4.get("o_lon_p") is not None:
            kw["pole_lon"] = float(p4["o_lon_p"])
        if p4.get("o_lat_p") is not None:
            kw["pole_lat"] = float(p4["o_lat_p"])
    return proj_name, kw


def _parse_mosaic_array(
    arr: Any,
) -> tuple[int, int, list[tuple[int, int, int, int]], list[int]]:
    """Convert a 1D/2D integer or string mosaic array into `(nrows, ncols, cells, sorted_ids)`.

    Zero (or `""` / `"."` / `None` in string mosaics) denotes an empty cell;
    positive integers (or non-empty string labels) denote spanning subplots.
    """
    np_arr = np.asarray(arr)
    if np_arr.ndim == 1:
        if np_arr.shape[0] == 0:
            raise ValueError("mosaic array must be a non-empty 1D or 2D grid")
        np_arr = np_arr.reshape(1, -1)
    if np_arr.ndim != 2 or np_arr.shape[0] == 0 or np_arr.shape[1] == 0:
        raise ValueError("mosaic array must be a non-empty 2D integer grid")

    if np_arr.dtype.kind in ("U", "S", "O"):
        label_to_id: dict[Any, int] = {}
        next_id = 1
        int_grid = np.zeros(np_arr.shape, dtype=np.int64)
        for r in range(np_arr.shape[0]):
            for c in range(np_arr.shape[1]):
                val = np_arr[r, c]
                if isinstance(val, bytes):
                    val = val.decode("utf-8")
                if val is None:
                    int_grid[r, c] = 0
                elif isinstance(val, str):
                    s = val.strip()
                    if s in ("", "."):
                        int_grid[r, c] = 0
                    else:
                        if s not in label_to_id:
                            label_to_id[s] = next_id
                            next_id += 1
                        int_grid[r, c] = label_to_id[s]
                elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                    iv = int(val)
                    if iv < 0:
                        raise ValueError(
                            "mosaic array entries must be >= 0 (0 = empty cell)"
                        )
                    int_grid[r, c] = iv
                else:
                    raise TypeError(
                        f"mosaic array must contain integers or strings, got {type(val).__name__}"
                    )
        np_arr = int_grid
    elif not np.issubdtype(np_arr.dtype, np.integer):
        raise TypeError(f"mosaic array must contain integers, got dtype {np_arr.dtype}")

    nrows, ncols = int(np_arr.shape[0]), int(np_arr.shape[1])
    if int(np.min(np_arr)) < 0:
        raise ValueError("mosaic array entries must be >= 0 (0 = empty cell)")

    ids = sorted({int(v) for v in np_arr.ravel() if int(v) > 0})
    if not ids:
        raise ValueError("mosaic array must contain at least one positive subplot ID")

    cells: list[tuple[int, int, int, int]] = []
    for sid in ids:
        rs, cs = np.where(np_arr == sid)
        r0, r1 = int(rs.min()), int(rs.max())
        c0, c1 = int(cs.min()), int(cs.max())
        block = np_arr[r0 : r1 + 1, c0 : c1 + 1]
        if not np.all(block == sid):
            raise ValueError(
                f"mosaic subplot ID {sid} must form a contiguous rectangle"
            )
        cells.append((r0, c0, r1 - r0 + 1, c1 - c0 + 1))
    return nrows, ncols, cells, ids


_TAYLOR_QUADRANT_ALIASES: dict[str, int] = {
    "1": 1,
    "q1": 1,
    "1q": 1,
    "quarter": 1,
    "pos": 1,
    "positive": 1,
    "ne": 1,
    "ur": 1,
    "upper right": 1,
    "upper-right": 1,
    "upper_right": 1,
    "2": 2,
    "q2": 2,
    "2q": 2,
    "half": 2,
    "semi": 2,
    "semicircle": 2,
    "both": 2,
    "nw": 2,
    "ul": 2,
    "upper left": 2,
    "upper-left": 2,
    "upper_left": 2,
    "3": 3,
    "q3": 3,
    "3q": 3,
    "three_quarter": 3,
    "three-quarter": 3,
    "sw": 3,
    "ll": 3,
    "lower left": 3,
    "lower-left": 3,
    "lower_left": 3,
    "4": 4,
    "q4": 4,
    "4q": 4,
    "full": 4,
    "circle": 4,
    "all": 4,
    "se": 4,
    "lr": 4,
    "lower right": 4,
    "lower-right": 4,
    "lower_right": 4,
}


_POLAR_THETA0_ALIASES: dict[str, float] = {
    "e": 0.0,
    "ne": 45.0,
    "n": 90.0,
    "nw": 135.0,
    "w": 180.0,
    "sw": 225.0,
    "s": 270.0,
    "se": 315.0,
}


def _parse_taylor_quadrant(val: Any) -> int:
    if isinstance(val, bool):
        raise TypeError("Taylor quadrant must be int (1..4) or str, not bool")
    if isinstance(val, (int, np.integer)):
        q = int(val)
        if 1 <= q <= 4:
            return q
        raise ValueError(f"Taylor diagram quadrant must be in 1..=4, got {q}")
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _TAYLOR_QUADRANT_ALIASES:
            return _TAYLOR_QUADRANT_ALIASES[key]
        raise ValueError(f"Unknown Taylor diagram quadrant alias: {val!r}")
    raise TypeError(f"Taylor quadrant must be int or str, got {type(val).__name__}")


def _parse_polar_theta0(val: Any) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _POLAR_THETA0_ALIASES:
            return _POLAR_THETA0_ALIASES[key]
    return float(val)


def _parse_polar_thetadir(val: Any) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in ("cw", "clockwise", "-1"):
            return -1.0
        if key in ("ccw", "counterclockwise", "counter-clockwise", "+1", "1"):
            return 1.0
        raise ValueError(f"Unknown polar thetadir: {val!r}")
    return float(val)


def _parse_polar_rscale(val: Any) -> bool:
    if isinstance(val, str):
        key = val.strip().lower()
        if key == "log":
            return True
        if key in ("linear", "lin"):
            return False
        raise ValueError(f"Unknown polar rscale: {val!r}")
    return bool(val)


def _coerce_f64_pair(val: Any, name: str) -> tuple[float, float]:
    if (
        isinstance(val, (Sequence, np.ndarray))
        and not isinstance(val, (str, bytes))
        and len(val) == 2
    ):
        return (float(val[0]), float(val[1]))
    raise ValueError(f"{name} must be a 2-element sequence, got {val!r}")


def _apply_axes_projection(
    ax: Axes,
    handle: FigureHandle,
    proj: Any,
    proj_kw: dict[str, Any] | None,
    elev: float | None,
    azim: float | None,
    distance: float | None,
    fov: float | None,
    orthographic: bool | None,
) -> None:
    if proj is None:
        return
    if isinstance(proj, Proj):
        merged_kw = {**proj.kwargs, **(proj_kw or {})}
        _apply_axes_projection(
            ax,
            handle,
            proj.name,
            merged_kw,
            elev,
            azim,
            distance,
            fov,
            orthographic,
        )
        return
    kw = dict(proj_kw) if proj_kw is not None else {}

    # Cartopy CRS instance -> native Plotato geo projection!
    crs_params = _extract_cartopy_crs_params(proj)
    if crs_params is not None:
        crs_name, crs_kw = crs_params
        merged_kw = {**crs_kw, **kw}
        _apply_axes_projection(
            ax,
            handle,
            crs_name,
            merged_kw,
            elev,
            azim,
            distance,
            fov,
            orthographic,
        )
        return

    # Duck-typed Astropy WCS object -> native pure-Rust FITS WCS projection (including SIP)!
    wcs_params = _extract_astropy_wcs_params(proj)
    if wcs_params is not None:
        frame = str(kw.get("frame", wcs_params["frame"]))
        handle.set_wcs_projection(
            ax._id,
            projection=str(kw.get("projection", wcs_params["projection"])),
            crpix=tuple(kw.get("crpix", wcs_params["crpix"])),
            crval=tuple(kw.get("crval", wcs_params["crval"])),
            cd=tuple(tuple(row) for row in kw.get("cd", wcs_params["cd"])),
            frame=frame,
            show_grid=bool(kw.get("show_grid", kw.get("grid", True))),
            grid_color=kw.get("grid_color"),
            grid_alpha=float(kw.get("grid_alpha", 0.45)),
            sip_a=kw.get("sip_a", wcs_params["sip_a"]),
            sip_b=kw.get("sip_b", wcs_params["sip_b"]),
            sip_ap=kw.get("sip_ap", wcs_params["sip_ap"]),
            sip_bp=kw.get("sip_bp", wcs_params["sip_bp"]),
            grid_linestyle=kw.get("grid_linestyle", kw.get("ls")),
            grid_linewidth=kw.get("grid_linewidth", kw.get("lw")),
            spacing_lon_deg=kw.get("spacing_lon_deg"),
            spacing_lat_deg=kw.get("spacing_lat_deg"),
            formatter_lon=kw.get("formatter_lon"),
            formatter_lat=kw.get("formatter_lat"),
        )
        ax._wcs_frame = frame
        frame_u = frame.upper()
        if frame_u.startswith("GAL"):
            ax.format(xlabel="Galactic l", ylabel="Galactic b")
        elif frame_u.startswith("ECL"):
            ax.format(xlabel="Ecliptic Lon", ylabel="Ecliptic Lat")
        else:
            ax.format(xlabel="RA", ylabel="Dec")
        return

    if not isinstance(proj, str):
        raise TypeError(
            f"projection must be a str, Astropy WCS, dict, or sequence thereof, got {type(proj).__name__}"
        )
    p = proj.strip().lower()
    _wcs_only_keys = (
        "wcs",
        "crpix",
        "crval",
        "cd",
        "cdelt",
        "frame",
        "sip_a",
        "sip_b",
        "sip_ap",
        "sip_bp",
    )
    _is_wcs_code = p in ("wcs", "astro") or (
        p in _WCS_PROJECTION_CODES
        and (p not in _GEO_PROJECTION_ALIASES or any(k in kw for k in _wcs_only_keys))
    )
    if _is_wcs_code:
        if "wcs" in kw and _extract_astropy_wcs_params(kw["wcs"]) is not None:
            wcs_obj = kw.pop("wcs")
            _apply_axes_projection(
                ax, handle, wcs_obj, kw, elev, azim, distance, fov, orthographic
            )
            return
        code = str(kw.get("projection", "TAN" if p in ("wcs", "astro") else p.upper()))
        crpix = tuple(kw.get("crpix", (128.0, 128.0)))
        crval = tuple(kw.get("crval", (180.0, 30.0)))
        if "cd" in kw:
            cd_raw = kw["cd"]
            cd = (
                (float(cd_raw[0][0]), float(cd_raw[0][1])),
                (float(cd_raw[1][0]), float(cd_raw[1][1])),
            )
        elif "cdelt" in kw:
            cdelt = kw["cdelt"]
            cd = ((float(cdelt[0]), 0.0), (0.0, float(cdelt[1])))
        else:
            cd = ((-0.01, 0.0), (0.0, 0.01))
        frame = str(kw.get("frame", "ICRS"))
        handle.set_wcs_projection(
            ax._id,
            projection=code,
            crpix=(float(crpix[0]), float(crpix[1])),
            crval=(float(crval[0]), float(crval[1])),
            cd=cd,
            frame=frame,
            show_grid=bool(kw.get("show_grid", kw.get("grid", True))),
            grid_color=kw.get("grid_color"),
            grid_alpha=float(kw.get("grid_alpha", 0.45)),
            sip_a=kw.get("sip_a"),
            sip_b=kw.get("sip_b"),
            sip_ap=kw.get("sip_ap"),
            sip_bp=kw.get("sip_bp"),
            grid_linestyle=kw.get("grid_linestyle", kw.get("ls")),
            grid_linewidth=kw.get("grid_linewidth", kw.get("lw")),
            spacing_lon_deg=kw.get("spacing_lon_deg"),
            spacing_lat_deg=kw.get("spacing_lat_deg"),
            formatter_lon=kw.get("formatter_lon"),
            formatter_lat=kw.get("formatter_lat"),
        )
        ax._wcs_frame = frame
        if frame.upper().startswith("GAL"):
            ax.format(xlabel="Galactic l", ylabel="Galactic b")
        elif frame.upper().startswith("ECL"):
            ax.format(xlabel="Ecliptic Lon", ylabel="Ecliptic Lat")
        else:
            ax.format(xlabel="RA", ylabel="Dec")
        return
    if p in ("ternary", "simplex"):
        from .ternary import init_ternary_axes

        init_ternary_axes(
            ax,
            scale=float(kw.get("scale", 1.0)),
            nticks=int(kw.get("nticks", 5)),
            grid=bool(kw.get("grid", True)),
            show_ticks=bool(kw.get("show_ticks", kw.get("ticks", True))),
            gridcolor=kw.get("gridcolor", kw.get("grid_color")),
            gridalpha=float(kw.get("gridalpha", kw.get("grid_alpha", 0.32))),
            edgecolor=kw.get("edgecolor", kw.get("edge_color")),
            tlabel=kw.get("tlabel", kw.get("alabel")),
            llabel=kw.get("llabel", kw.get("blabel")),
            rlabel=kw.get("rlabel", kw.get("clabel")),
            facecolor=kw.get("facecolor"),
        )
        return
    if p == "taylor":
        quadrant = _parse_taylor_quadrant(kw.get("quadrant", 1))
        std_max_val = kw.get("std_max")
        if std_max_val is None and kw.get("rlim") is not None:
            rlim_v = kw["rlim"]
            if isinstance(rlim_v, (Sequence, np.ndarray)) and len(rlim_v) == 2:
                std_max_val = rlim_v[1]
        taylor_extra: dict[str, Any] = {}
        ct = kw.get("corr_ticks", kw.get("corrticks"))
        if ct is not None:
            taylor_extra["corr_ticks"] = [float(v) for v in ct]
        if kw.get("theta_unit") is not None:
            taylor_extra["theta_unit"] = str(kw["theta_unit"])
        cl = kw.get("corr_label", kw.get("corrlabel"))
        if cl is not None:
            taylor_extra["corr_label"] = str(cl)
        handle.set_axes_projection_taylor(
            ax._id,
            quadrant=quadrant,
            std_max=float(std_max_val) if std_max_val is not None else None,
            ref_std=float(kw["ref_std"]) if kw.get("ref_std") is not None else None,
            show_rmsd=bool(kw.get("show_rmsd", True)),
            **taylor_extra,
        )
        return
    if p in ("2d", "cart", "cartesian", "cartesian2d", "rectilinear"):
        return
    if p == "geo" and kw.get("map_projection") is not None:
        mp_proj = kw.pop("map_projection")
        _apply_axes_projection(
            ax, handle, mp_proj, kw, elev, azim, distance, fov, orthographic
        )
        return
    if p in ("3d", "threed", "three"):
        ax._is_3d = True
        handle.set_axes_projection_3d(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            fov=kw.get("fov", fov),
            orthographic=_opt_bool(kw.get("orthographic", orthographic)),
        )
        return
    if p == "polar":
        handle.set_axes_projection_polar(ax._id)
        polar_kw: dict[str, Any] = {}
        t0 = kw.get("theta0_deg", kw.get("theta0", kw.get("theta_zero_location")))
        if t0 is not None:
            polar_kw["theta0_deg"] = _parse_polar_theta0(t0)
        td = kw.get("theta_dir", kw.get("thetadir", kw.get("theta_direction")))
        if td is not None:
            polar_kw["theta_dir"] = _parse_polar_thetadir(td)
        if kw.get("thetalim") is not None:
            polar_kw["thetalim"] = _coerce_f64_pair(kw["thetalim"], "thetalim")
        if kw.get("r0") is not None:
            polar_kw["r0"] = float(kw["r0"])
        rlp = kw.get("r_label_pos_deg", kw.get("rlabelpos", kw.get("r_label_position")))
        if rlp is not None:
            polar_kw["r_label_pos_deg"] = float(rlp)
        rb = kw.get("show_r_border", kw.get("rborder"))
        if rb is not None:
            polar_kw["show_r_border"] = bool(rb)
        rs = kw.get("r_scale_log", kw.get("rscale"))
        if rs is not None:
            polar_kw["r_scale_log"] = _parse_polar_rscale(rs)
        ts = kw.get("theta_step_deg", kw.get("thetastep", kw.get("theta_step")))
        if ts is not None:
            polar_kw["theta_step_deg"] = float(ts)
        tlab = kw.get("theta_label", kw.get("thetalabel"))
        if tlab is not None:
            polar_kw["theta_label"] = str(tlab)
        rlab = kw.get("r_label", kw.get("rlabel"))
        if rlab is not None:
            polar_kw["r_label"] = str(rlab)
        if polar_kw:
            handle.configure_polar(ax._id, **polar_kw)
        return
    if p in ("globe", "globe3d"):
        ax._is_3d = True
        handle.set_axes_projection_globe(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            show_coastlines=_opt_bool(kw.get("show_coastlines", kw.get("coastlines"))),
            show_graticules=_opt_bool(kw.get("show_graticules", kw.get("graticules"))),
            ocean_color=_coerce_color_arg(kw.get("ocean_color", kw.get("ocean"))),
            land_color=_coerce_color_arg(kw.get("land_color", kw.get("land"))),
            show_borders=_opt_bool(kw.get("show_borders", kw.get("borders"))),
            show_rivers=_opt_bool(kw.get("show_rivers", kw.get("rivers"))),
        )
        return
    if p in _GEO_PROJECTION_ALIASES:
        geo_extra: dict[str, Any] = {}
        if kw.get("std_parallels") is not None:
            geo_extra["std_parallels"] = _coerce_f64_pair(
                kw["std_parallels"], "std_parallels"
            )
        elif kw.get("standard_parallels") is not None:
            geo_extra["std_parallels"] = _coerce_f64_pair(
                kw["standard_parallels"], "standard_parallels"
            )
        elif kw.get("lat_1") is not None and kw.get("lat_2") is not None:
            geo_extra["std_parallels"] = (float(kw["lat_1"]), float(kw["lat_2"]))
        if kw.get("satellite_height") is not None:
            geo_extra["satellite_height"] = float(kw["satellite_height"])
        if kw.get("lonlim") is not None:
            geo_extra["lonlim"] = _coerce_f64_pair(kw["lonlim"], "lonlim")
        if kw.get("latlim") is not None:
            geo_extra["latlim"] = _coerce_f64_pair(kw["latlim"], "latlim")
        if kw.get("boundinglat") is not None:
            geo_extra["boundinglat"] = float(kw["boundinglat"])
        from ._axes_helpers import _coerce_geo_lines, _parse_geo_label_sides

        lon_step_arg, lon_lines_arg = _coerce_geo_lines(kw.get("lonlines"))
        lat_step_arg, lat_lines_arg = _coerce_geo_lines(kw.get("latlines"))
        if kw.get("lon_step") is not None:
            geo_extra["lon_step"] = float(kw["lon_step"])
        elif lon_step_arg is not None:
            geo_extra["lon_step"] = lon_step_arg
        if kw.get("lat_step") is not None:
            geo_extra["lat_step"] = float(kw["lat_step"])
        elif lat_step_arg is not None:
            geo_extra["lat_step"] = lat_step_arg
        if kw.get("lon_lines") is not None:
            geo_extra["lon_lines"] = [float(v) for v in kw["lon_lines"]]
        elif lon_lines_arg is not None:
            geo_extra["lon_lines"] = lon_lines_arg
        if kw.get("lat_lines") is not None:
            geo_extra["lat_lines"] = [float(v) for v in kw["lat_lines"]]
        elif lat_lines_arg is not None:
            geo_extra["lat_lines"] = lat_lines_arg
        sl = kw.get("show_labels", kw.get("labels"))
        sllon = kw.get("show_lon_labels", kw.get("lonlabels"))
        sllat = kw.get("show_lat_labels", kw.get("latlabels"))
        p_sl, p_lon, p_lat, p_lon_s, p_lat_s = _parse_geo_label_sides(sl, sllon, sllat)
        if p_sl is not None:
            geo_extra["show_labels"] = p_sl
        if p_lon is not None:
            geo_extra["show_lon_labels"] = p_lon
        if p_lat is not None:
            geo_extra["show_lat_labels"] = p_lat
        if kw.get("lon_label_sides") is not None:
            geo_extra["lon_label_sides"] = str(kw["lon_label_sides"])
        elif p_lon_s is not None:
            geo_extra["lon_label_sides"] = p_lon_s
        if kw.get("lat_label_sides") is not None:
            geo_extra["lat_label_sides"] = str(kw["lat_label_sides"])
        elif p_lat_s is not None:
            geo_extra["lat_label_sides"] = p_lat_s
        rot_lbl = kw.get("rotate_labels", kw.get("rotatelabels"))
        if rot_lbl is not None:
            geo_extra["rotate_labels"] = bool(rot_lbl)
        if kw.get("dms") is not None:
            geo_extra["dms"] = bool(kw["dms"])
        slakes = kw.get("show_lakes", kw.get("lakes"))
        if slakes is not None:
            geo_extra["show_lakes"] = bool(slakes)
        rb = kw.get("round_boundary", kw.get("round"))
        if rb is not None:
            geo_extra["round_boundary"] = bool(rb)
        if kw.get("show_minor_graticules") is not None:
            geo_extra["show_minor_graticules"] = bool(kw["show_minor_graticules"])
        if kw.get("coast_color") is not None:
            geo_extra["coast_color"] = _coerce_color_arg(kw["coast_color"])
        if kw.get("border_color") is not None:
            geo_extra["border_color"] = _coerce_color_arg(kw["border_color"])
        if kw.get("river_color") is not None:
            geo_extra["river_color"] = _coerce_color_arg(kw["river_color"])
        if kw.get("lake_color") is not None:
            geo_extra["lake_color"] = _coerce_color_arg(kw["lake_color"])
        sib = kw.get("show_innerborders", kw.get("innerborders"))
        if isinstance(sib, str):
            if sib.strip().lower() in ("none", "false", ""):
                geo_extra["show_innerborders"] = False
            else:
                geo_extra["show_innerborders"] = True
                if kw.get("innerborders_color", kw.get("innerborderscolor")) is None:
                    geo_extra["innerborders_color"] = _coerce_color_arg(sib)
        elif sib is not None:
            geo_extra["show_innerborders"] = bool(sib)
        ibc = kw.get("innerborders_color", kw.get("innerborderscolor"))
        if ibc is not None:
            geo_extra["innerborders_color"] = _coerce_color_arg(ibc)
        if kw.get("pole_lon") is not None:
            geo_extra["pole_lon"] = float(kw["pole_lon"])
        if kw.get("pole_lat") is not None:
            geo_extra["pole_lat"] = float(kw["pole_lat"])
        if kw.get("central_rotated_lon") is not None:
            geo_extra["central_rotated_lon"] = float(kw["central_rotated_lon"])
        if kw.get("zone") is not None:
            geo_extra["zone"] = int(kw["zone"])
        if kw.get("southern") is not None:
            geo_extra["southern"] = bool(kw["southern"])
        if kw.get("std_parallel") is not None:
            geo_extra["std_parallel"] = float(kw["std_parallel"])
        if kw.get("azimuth_deg") is not None:
            geo_extra["azimuth_deg"] = float(kw["azimuth_deg"])
        if kw.get("lon1") is not None:
            geo_extra["lon1"] = float(kw["lon1"])
        if kw.get("lat1") is not None:
            geo_extra["lat1"] = float(kw["lat1"])
        if kw.get("lon2") is not None:
            geo_extra["lon2"] = float(kw["lon2"])
        if kw.get("lat2") is not None:
            geo_extra["lat2"] = float(kw["lat2"])

        center_lon_val = kw.get(
            "center_lon",
            kw.get("lon_0", kw.get("lon0", kw.get("central_longitude"))),
        )
        center_lat_val = kw.get(
            "center_lat",
            kw.get("lat_0", kw.get("lat0", kw.get("central_latitude"))),
        )
        handle.set_axes_projection_geo(
            ax._id,
            projection=_GEO_PROJECTION_ALIASES[p],
            center_lon=float(center_lon_val) if center_lon_val is not None else None,
            center_lat=float(center_lat_val) if center_lat_val is not None else None,
            show_coastlines=_opt_bool(kw.get("show_coastlines", kw.get("coastlines"))),
            show_graticules=_opt_bool(kw.get("show_graticules", kw.get("graticules"))),
            ocean_color=_coerce_color_arg(kw.get("ocean_color", kw.get("ocean"))),
            land_color=_coerce_color_arg(kw.get("land_color", kw.get("land"))),
            show_borders=_opt_bool(kw.get("show_borders", kw.get("borders"))),
            show_rivers=_opt_bool(kw.get("show_rivers", kw.get("rivers"))),
            **geo_extra,
        )
        return
    from .rosti import rosti_error as _rosti_error

    raise ValueError(
        _rosti_error(
            "projection",
            f"Unknown projection {proj!r}; expected '2d', '3d', 'polar', 'taylor', 'ternary', 'wcs'/'astro', or one of {available_geo_projections()}",
            value=proj,
            candidates=[
                "2d",
                "3d",
                "polar",
                "taylor",
                "ternary",
                "wcs",
                "astro",
                *available_geo_projections(),
            ],
        )
    )


@overload
def subplots(
    nrows: Literal[1] = 1,
    ncols: Literal[1] = 1,
    *,
    array: None = None,
    squeeze: Literal[True] = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: Literal[False],
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Sequence[Any] | np.ndarray[Any, Any],
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Sequence[Any] | np.ndarray[Any, Any] | GridSpec,
    ncols: int = 1,
    *,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: _MultiPanelCount,
    ncols: int = 1,
    *,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: int,
    ncols: _MultiPanelCount,
    *,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    *,
    nrows: int = 1,
    ncols: _MultiPanelCount,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes | SubplotGrid]: ...


def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes | SubplotGrid]:
    """Create a figure and a grid (or mosaic array) of subplots with UltraPlot defaults.

    Parameters
    ----------
    nrows : int, 2D sequence, or GridSpec, default 1
        Number of grid rows, a 2D integer/string mosaic array (e.g. ``[[1, 1], [2, 3]]``),
        or a :class:`GridSpec` instance.
    ncols : int, default 1
        Number of grid columns (ignored when ``nrows`` or ``array`` is a mosaic or ``GridSpec``).
    array : 2D sequence of (int or str), optional
        Explicit mosaic specification where repeated positive integers or labels span
        multiple grid cells and ``0`` / ``"."`` leaves an empty slot.
    squeeze : bool, default True
        When ``True``, a single subplot returns ``(fig, ax)``; when ``False``,
        always returns ``(fig, SubplotGrid)``.
    width_ratios : sequence of float, optional
        Relative column widths of length ``ncols``.
    wratios : sequence of float, optional
        UltraPlot alias for ``width_ratios``.
    height_ratios : sequence of float, optional
        Relative row heights of length ``nrows``.
    hratios : sequence of float, optional
        UltraPlot alias for ``height_ratios``.
    refwidth : float or str, optional
        Target width of the reference subplot in inches or unit string (e.g. ``"8cm"``).
    ref_width_in : float or str, optional
        Snake-case alias for ``refwidth`` in inches.
    axwidth : float or str, optional
        UltraPlot alias for ``refwidth``.
    refheight : float or str, optional
        Target height of the reference subplot in inches or unit string.
    axheight : float or str, optional
        UltraPlot alias for ``refheight``.
    refaspect : float, optional
        Target width-to-height aspect ratio of the reference subplot.
    ref_aspect : float, optional
        Snake-case alias for ``refaspect``.
    aspect : float, optional
        Shorthand alias for ``refaspect`` (or figure aspect when ``journal`` is set).
    refnum : int, optional
        One-based index of the reference subplot used with ``refwidth`` / ``refheight``.
    ref : int, optional
        Shorthand alias for ``refnum``.
    journal : str, optional
        Publication journal width/typography preset (e.g. ``"nature"``, ``"nat1"``,
        ``"nat2"``, ``"science"``, ``"pnas"``, ``"ieee"``, ``"aps"``, ``"cell"``).
    columns : float, default 1.0
        Column span multiplier (typically ``1``, ``1.5``, or ``2``) applied with ``journal``.
    figwidth : float or str, optional
        Explicit overall figure width in inches or unit string.
    figheight : float or str, optional
        Explicit overall figure height in inches or unit string.
    wspace : float, str, or sequence, optional
        Horizontal spacing between subplot columns (inches, unit string, or per-gap list).
    hspace : float, str, or sequence, optional
        Vertical spacing between subplot rows (inches, unit string, or per-gap list).
    space : float or str, optional
        Uniform spacing fallback applied to both ``wspace`` and ``hspace`` when unset.
    left : float or str, optional
        Left outer figure margin in inches or unit string.
    right : float or str, optional
        Right outer figure margin in inches or unit string.
    top : float or str, optional
        Top outer figure margin in inches or unit string.
    bottom : float or str, optional
        Bottom outer figure margin in inches or unit string.
    leftlabels : sequence of str, optional
        Row super-labels placed along the left side of the grid.
    rightlabels : sequence of str, optional
        Row super-labels placed along the right side of the grid.
    toplabels : sequence of str, optional
        Column super-labels placed across the top of the grid.
    bottomlabels : sequence of str, optional
        Column super-labels placed across the bottom of the grid.
    collabels : sequence of str, optional
        UltraPlot alias for ``toplabels`` placing column super-labels across the top edge.
    rowlabels : sequence of str, optional
        UltraPlot alias for ``leftlabels`` placing row super-labels along the left edge.
    share : bool, int, or str, optional
        Axis sharing level across rows and columns (``False``/``0`` through ``4``/``"all"``,
        ``"labels"``, ``"limits"``, ``"auto"``, ``"row"``, ``"col"``).
    sharex : bool, int, or str, optional
        Horizontal axis sharing level overriding ``share``.
    sharey : bool, int, or str, optional
        Vertical axis sharing level overriding ``share``.
    share_x : bool, int, or str, optional
        Snake-case alias for ``sharex``.
    share_y : bool, int, or str, optional
        Snake-case alias for ``sharey``.
    sharexlimits : bool, optional
        Fine-grained toggle controlling whether x-axis limits are shared across columns.
    sharexlabels : bool, optional
        Fine-grained toggle controlling whether x-axis labels are shared across columns.
    sharexticklabels : bool, optional
        Fine-grained toggle controlling whether interior x-axis tick labels are hidden.
    shareylimits : bool, optional
        Fine-grained toggle controlling whether y-axis limits are shared across rows.
    shareylabels : bool, optional
        Fine-grained toggle controlling whether y-axis labels are shared across rows.
    shareyticklabels : bool, optional
        Fine-grained toggle controlling whether interior y-axis tick labels are hidden.
    span : bool or int, optional
        Combine identical x/y axis labels into centered spanning labels across the grid
        (defaults to ``rc["subplots.span"]``, which is ``False``).
    spanx : bool or int, optional
        Override label spanning for x-axis labels only.
    spany : bool or int, optional
        Override label spanning for y-axis labels only.
    span_x : bool or int, optional
        Snake-case alias for ``spanx``.
    span_y : bool or int, optional
        Snake-case alias for ``spany``.
    figsize : tuple of (float or str, float or str), optional
        Explicit overall ``(width, height)`` in inches or unit strings.
    size_in : tuple of (float or str, float or str), optional
        Alias for ``figsize`` specifying ``(width, height)`` in inches.
    dpi : float, optional
        Default figure raster resolution in dots per inch.
    theme : str, optional
        Named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"publication"``, ``"nature"``).
    facecolor : str, tuple, or None, optional
        Figure background color as CSS/hex string, RGBA tuple, or ``"none"``/``"transparent"``.
    backend : BackendName or str, optional
        Default rendering backend for this figure (``"auto"``, ``"wgpu"``, ``"cpu"``,
        ``"svg"``, ``"pdf"``, ``"html"``, ``"typst"``).
    proj : str, Proj, dict, or sequence, optional
        Subplot projection(s) such as ``"cartesian"``, ``"polar"``, ``"3d"``, ``"globe"``,
        ``"ternary"``, ``"robinson"``, ``"mercator"``, ``"ortho"``, ``"lcc"``, or a
        per-subplot sequence/mapping indexed by 1-based subplot number.
    projection : str, Proj, dict, or sequence, optional
        Matplotlib-compatible alias for ``proj``.
    proj_kw : dict or sequence of dict, optional
        Projection keyword arguments (such as ``central_longitude`` or ``lat_0``), either
        applied to all subplots or mapped per subplot.
    subplot_kw : dict, optional
        Matplotlib-compatible dictionary of subplot creation keywords (e.g. ``projection``).
    gridspec_kw : dict, optional
        Matplotlib-compatible dictionary of grid geometry overrides (``width_ratios``,
        ``height_ratios``, ``wspace``, ``hspace``, ``left``, ``right``, ``top``, ``bottom``).
    subplotpars : Any, optional
        Optional Matplotlib ``SubplotParams``-like object supplying ``left``, ``right``,
        ``top``, ``bottom``, ``wspace``, and ``hspace`` attributes.
    basemap : str or dict, optional
        Optional slippy-tile basemap preset name (such as ``"osm"`` or ``"carto_positron"``)
        or configuration mapping applied to geographic subplots.
    elev : float, optional
        Initial 3D camera elevation angle in degrees for ``"3d"`` / ``"globe"`` subplots.
    azim : float, optional
        Initial 3D camera azimuth angle in degrees for ``"3d"`` / ``"globe"`` subplots.
    distance : float, optional
        Initial 3D camera distance multiplier for ``"3d"`` / ``"globe"`` subplots.
    fov : float, optional
        Perspective camera vertical field of view in degrees for 3D subplots.
    orthographic : bool, optional
        When ``True``, use orthographic rather than perspective projection on 3D subplots.
    suptitle : str, optional
        Centered super-title displayed above the entire subplot grid.
    figtitle : str, optional
        UltraPlot alias for ``suptitle``.
    suptitlesize : float or str, optional
        Font size in points or named size for the figure suptitle.
    abc : bool, int, or str, optional
        Automatic subplot panel labeling format (e.g. ``True``, ``"a."``, ``"(a)"``, ``"A"``).
    abcloc : str, optional
        Anchor corner or edge for automatic panel labels (e.g. ``"ul"``, ``"ur"``, ``"l"``).
    abc_loc : str, optional
        Snake-case alias for ``abcloc``.
    align_row_titles : bool, default False
        When ``True``, align panel titles horizontally across each grid row.
    outerpad : float or str, optional
        Outer padding around the entire grid in points or unit string.
    innerpad : float or str, optional
        Minimum padding between adjacent subplot bounding boxes in points or unit string.
    panelpad : float or str, optional
        Spacing between a host subplot and attached side panels/colorbars.
    pad : float or str, optional
        Shorthand alias for ``innerpad`` specifying minimum padding between adjacent subplots.
    wequal : bool, optional
        When ``True``, enforce equal column spacing across all vertical gaps.
    hequal : bool, optional
        When ``True``, enforce equal row spacing across all horizontal gaps.
    tight : bool, optional
        Enable or disable Plotato's automatic tight-layout spacing pass.
    align : bool or int, optional
        Align x and y axis labels across rows and columns.
    alignx : bool or int, optional
        Align x-axis labels along grid rows.
    aligny : bool or int, optional
        Align y-axis labels along grid columns.
    includepanels : bool, optional
        Include attached side panels when computing equal subplot grid sizing.
    order : {'C', 'F'}, optional
        Subplot numbering order: row-major ``"C"`` (default) or column-major ``"F"``.
    text_mode : {'mathtext', 'typst', 'plain'}, optional
        Text interpretation mode for titles, labels, and annotations on this figure.
    typst_preamble : str, optional
        Optional Typst preamble injected when exporting with ``text_mode="typst"``.
    **kwargs : Any
        Additional figure or axes formatting options forwarded to :meth:`Figure.format`.

    Returns
    -------
    tuple[Figure, Axes] or tuple[Figure, SubplotGrid]
        ``(fig, ax)`` for a single subplot when ``squeeze=True``, otherwise ``(fig, axs)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(42)
    >>> t = np.linspace(0.0, 10.0, 160)
    >>> fig, axs = plt.subplots(nrows=1, ncols=2, share=True, abc="a.", figsize=(7.0, 3.0))
    >>> axs[0].plot(t, np.sin(t) + 0.1 * rng.normal(size=t.size), color="#2563eb")
    >>> axs[1].plot(t, np.cos(t) + 0.1 * rng.normal(size=t.size), color="#dc2626")
    >>> axs.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)")
    >>> assert len(axs) == 2
    """
    from .gridspec import GridSpec

    norm_facecolor = (
        _normalize_figure_facecolor(facecolor) if facecolor is not None else None
    )

    if array is not None:
        nrows = array

    if width_ratios is None and wratios is not None:
        width_ratios = wratios
    if height_ratios is None and hratios is not None:
        height_ratios = hratios
    if refwidth is None and axwidth is not None:
        refwidth = axwidth
    if refheight is None and axheight is not None:
        refheight = axheight
    if refnum is None and ref is not None:
        refnum = ref
    if suptitle is None and figtitle is not None:
        suptitle = figtitle
    if toplabels is None and collabels is not None:
        toplabels = collabels
    if leftlabels is None and rowlabels is not None:
        leftlabels = rowlabels
    if innerpad is None and pad is not None:
        innerpad = pad
    if align is None and (alignx is not None or aligny is not None):
        align = bool(alignx) if alignx is not None else bool(aligny)

    if isinstance(gridspec_kw, dict):
        if width_ratios is None and "width_ratios" in gridspec_kw:
            width_ratios = gridspec_kw["width_ratios"]
        if height_ratios is None and "height_ratios" in gridspec_kw:
            height_ratios = gridspec_kw["height_ratios"]
        if wspace is None and "wspace" in gridspec_kw:
            wspace = gridspec_kw["wspace"]
        if hspace is None and "hspace" in gridspec_kw:
            hspace = gridspec_kw["hspace"]
        if left is None and "left" in gridspec_kw:
            left = gridspec_kw["left"]
        if right is None and "right" in gridspec_kw:
            right = gridspec_kw["right"]
        if top is None and "top" in gridspec_kw:
            top = gridspec_kw["top"]
        if bottom is None and "bottom" in gridspec_kw:
            bottom = gridspec_kw["bottom"]

    if isinstance(nrows, GridSpec):
        gs_kw = nrows.to_subplots_kwargs()
        nrows = gs_kw["nrows"]
        ncols = gs_kw["ncols"]
        if width_ratios is None:
            width_ratios = gs_kw.get("width_ratios")
        if height_ratios is None:
            height_ratios = gs_kw.get("height_ratios")
        if wspace is None and space is None:
            wspace = gs_kw.get("wspace")
        if hspace is None and space is None:
            hspace = gs_kw.get("hspace")
        if left is None:
            left = gs_kw.get("left")
        if right is None:
            right = gs_kw.get("right")
        if top is None:
            top = gs_kw.get("top")
        if bottom is None:
            bottom = gs_kw.get("bottom")

    eff_dpi = float(dpi) if dpi is not None else float(rc["dpi"])
    eff_theme = theme if theme is not None else str(rc["theme"])

    raw_sx = (
        share_x if share_x is not None else (sharex if sharex is not None else share)
    )
    raw_sy = (
        share_y if share_y is not None else (sharey if sharey is not None else share)
    )
    if raw_sx is None and rc.is_explicit("subplots.share"):
        raw_sx = rc["subplots.share"]
    if raw_sy is None and rc.is_explicit("subplots.share"):
        raw_sy = rc["subplots.share"]
    sx_mode, sx_lvl = _parse_share_arg(raw_sx)
    sy_mode, sy_lvl = _parse_share_arg(raw_sy)

    default_span = bool(rc["subplots.span"] if span is None else span)
    x_override = span_x if span_x is not None else spanx
    y_override = span_y if span_y is not None else spany
    spx = default_span if x_override is None else bool(x_override)
    spy = default_span if y_override is None else bool(y_override)
    eff_abc = abc if abc is not None else rc["abc"]
    eff_abcloc = (
        abcloc
        if abcloc is not None
        else (abc_loc if abc_loc is not None else str(rc["abcloc"]))
    )

    is_mosaic = not isinstance(nrows, (int, np.integer))
    mosaic_ids: list[int] | None = None
    mosaic_cells: list[tuple[int, int, int, int]] | None = None

    if is_mosaic:
        grid_rows, grid_cols, mosaic_cells, mosaic_ids = _parse_mosaic_array(nrows)
    else:
        grid_rows = int(nrows)
        grid_cols = int(ncols)

    wr_list = (
        [float(v) for v in width_ratios]
        if width_ratios is not None
        else [1.0] * grid_cols
    )
    hr_list = (
        [float(v) for v in height_ratios]
        if height_ratios is not None
        else [1.0] * grid_rows
    )

    ref_num_val = 1 if refnum is None else int(refnum)
    if is_mosaic:
        assert mosaic_cells is not None and mosaic_ids is not None
        if ref_num_val in mosaic_ids:
            ref_idx = mosaic_ids.index(ref_num_val)
        elif 1 <= ref_num_val <= len(mosaic_cells):
            ref_idx = ref_num_val - 1
        else:
            raise ValueError(
                f"refnum={ref_num_val} out of range for mosaic subplots {mosaic_ids}"
            )
        rr, cc, rspan, cspan = mosaic_cells[ref_idx]
        wr_span = sum(wr_list[cc : cc + cspan])
        hr_span = sum(hr_list[rr : rr + rspan])
    else:
        if not (1 <= ref_num_val <= grid_rows * grid_cols):
            raise ValueError(
                f"refnum={ref_num_val} out of range for ({grid_rows}, {grid_cols}) grid"
            )
        ref_r = (ref_num_val - 1) // grid_cols
        ref_c = (ref_num_val - 1) % grid_cols
        wr_span = wr_list[ref_c] if ref_c < len(wr_list) else 1.0
        hr_span = hr_list[ref_r] if ref_r < len(hr_list) else 1.0

    eff_proj_preview = proj if proj is not None else projection
    if eff_proj_preview is None and subplot_kw is not None:
        eff_proj_preview = subplot_kw.get("proj", subplot_kw.get("projection"))
    ref_proj_item: Any = None
    if eff_proj_preview is not None:
        if (
            isinstance(eff_proj_preview, (str, Proj))
            or _extract_astropy_wcs_params(eff_proj_preview) is not None
            or _extract_cartopy_crs_params(eff_proj_preview) is not None
        ):
            ref_proj_item = eff_proj_preview
        elif isinstance(eff_proj_preview, dict):
            ref_proj_item = eff_proj_preview.get(ref_num_val)
        elif isinstance(eff_proj_preview, Sequence) and not isinstance(
            eff_proj_preview, (str, bytes)
        ):
            r_seq_idx = ref_idx if is_mosaic else (ref_num_val - 1)
            if 0 <= r_seq_idx < len(eff_proj_preview):
                ref_proj_item = eff_proj_preview[r_seq_idx]

    rw_explicit = ref_width_in if ref_width_in is not None else refwidth
    rw_in = _coerce_unit_in(rw_explicit)
    rh_in = _coerce_unit_in(refheight)
    ra_explicit = (
        refaspect
        if refaspect is not None
        else (ref_aspect if ref_aspect is not None else aspect)
    )
    ra_val = float(ra_explicit) if ra_explicit is not None else None
    default_ref_aspect = _default_proj_aspect(ref_proj_item)
    target_ref_aspect = ra_val if ra_val is not None else default_ref_aspect

    # Rust computes `col_w[c] = ref_w * wr[c]` and `row_h[r] = (ref_w / ref_aspect) * hr[r]`.
    # For a reference subplot spanning `(wr_span, hr_span)`, its width/height ratio is
    # `ref_aspect * (wr_span / hr_span)`, so to achieve `target_ref_aspect` on the reference
    # subplot we pass `eff_ra = target_ref_aspect * (hr_span / wr_span)`.
    span_ratio_hw = hr_span / max(wr_span, 1e-12)

    if rw_in is not None and rh_in is not None:
        base_ref_w = rw_in / wr_span
        base_ref_h = rh_in / hr_span
        eff_ra: float | None = base_ref_w / base_ref_h
        target_ref_aspect = rw_in / max(rh_in, 1e-12)
    elif rh_in is not None:
        base_ref_h = rh_in / hr_span
        eff_ra = target_ref_aspect * span_ratio_hw
        base_ref_w = base_ref_h * eff_ra
    elif rw_in is not None:
        base_ref_w = rw_in / wr_span
        eff_ra = target_ref_aspect * span_ratio_hw
    else:
        base_ref_w = float(rc["refwidth"]) / wr_span
        eff_ra = target_ref_aspect * span_ratio_hw

    sz_raw = size_in if size_in is not None else figsize
    sz_w = _coerce_unit_in(sz_raw[0]) if sz_raw is not None else None
    sz_h = _coerce_unit_in(sz_raw[1]) if sz_raw is not None else None
    if (
        sz_raw is None
        and figwidth is None
        and figheight is None
        and rw_in is None
        and rh_in is None
        and journal is None
    ):
        quarto_mod = sys.modules.get("plotato.quarto")
        q_w, q_h = (
            quarto_mod._quarto_figure_size() if quarto_mod is not None else (None, None)
        )
        if q_w is not None or q_h is not None:
            if q_w is not None:
                sz_w = _coerce_unit_in(q_w)
            if q_h is not None:
                sz_h = _coerce_unit_in(q_h)
        elif rc.is_explicit("figure.figsize"):
            rc_fs = rc.get("figure.figsize")
            if isinstance(rc_fs, (list, tuple)) and len(rc_fs) == 2:
                sz_w = _coerce_unit_in(rc_fs[0])
                sz_h = _coerce_unit_in(rc_fs[1])
    rust_journal_preset: tuple[str, float, float | None] | None = None
    if journal is not None:
        jkey = str(journal).strip().lower()
        try:
            jp_info = _journal_preset_info(
                str(journal),
                columns=float(columns),
                aspect=ra_val,
            )
            rust_journal_preset = (str(journal), float(columns), ra_val)
            if figwidth is None and sz_w is None:
                sz_w = float(jp_info["width_in"])
            if dpi is None:
                eff_dpi = float(jp_info["dpi"])
        except ValueError as jp_err:
            if "unknown journal preset" in str(jp_err).lower():
                if jkey in JOURNAL_SIZES:
                    if figwidth is None and sz_w is None:
                        sz_w = JOURNAL_SIZES[jkey]
                else:
                    raise ValueError(
                        f"Unknown journal {journal!r}; expected one of {available_journals()} "
                        f"(or UltraPlot width presets {sorted(JOURNAL_SIZES)})"
                    ) from jp_err
            else:
                raise
    if figwidth is not None:
        sz_w = _coerce_unit_in(figwidth)
    if figheight is not None:
        sz_h = _coerce_unit_in(figheight)

    if sz_w is not None and sz_h is None:
        sum_wr = sum(wr_list)
        sum_hr = sum(hr_list)
        if rh_in is not None:
            sz_h = sum_hr * (rh_in / hr_span) + 0.6
        else:
            a = eff_ra if eff_ra is not None else 1.0
            sz_h = sz_w * (sum_hr / sum_wr) / a
    elif sz_h is not None and sz_w is None:
        sum_wr = sum(wr_list)
        sum_hr = sum(hr_list)
        if rw_in is not None:
            sz_w = sum_wr * (rw_in / wr_span) + 0.6
        else:
            a = eff_ra if eff_ra is not None else 1.0
            sz_w = sz_h * (sum_wr / sum_hr) * a

    final_size_in = (
        (float(sz_w), float(sz_h)) if (sz_w is not None and sz_h is not None) else None
    )

    eff_align_row_titles = bool(align_row_titles) or bool(align)

    from .figure import Figure

    if is_mosaic:
        assert mosaic_cells is not None
        handle = FigureHandle.from_mosaic(
            nrows=grid_rows,
            ncols=grid_cols,
            cells=mosaic_cells,
            width_ratios=[float(v) for v in width_ratios]
            if width_ratios is not None
            else None,
            height_ratios=[float(v) for v in height_ratios]
            if height_ratios is not None
            else None,
            ref_width_in=float(base_ref_w),
            ref_aspect=float(eff_ra) if eff_ra is not None else None,
            share_x=sx_mode,
            share_y=sy_mode,
            span_x=spx,
            span_y=spy,
            size_in=final_size_in,
            dpi=eff_dpi,
            theme_name=eff_theme,
            align_row_titles=eff_align_row_titles,
        )
        fig = Figure(
            handle,
            nrows=grid_rows,
            ncols=grid_cols,
            backend=backend,
            cells=mosaic_cells,
        )
    else:
        handle = FigureHandle.subplots(
            nrows=grid_rows,
            ncols=grid_cols,
            width_ratios=[float(v) for v in width_ratios]
            if width_ratios is not None
            else None,
            height_ratios=[float(v) for v in height_ratios]
            if height_ratios is not None
            else None,
            ref_width_in=float(base_ref_w),
            ref_aspect=float(eff_ra) if eff_ra is not None else None,
            share_x=sx_mode,
            share_y=sy_mode,
            span_x=spx,
            span_y=spy,
            size_in=final_size_in,
            dpi=eff_dpi,
            theme_name=eff_theme,
            align_row_titles=eff_align_row_titles,
        )
        fig = Figure(handle, nrows=grid_rows, ncols=grid_cols, backend=backend)

    if rust_journal_preset is not None:
        j_name, j_cols, j_aspect = rust_journal_preset
        handle.apply_journal_preset(j_name, columns=j_cols, aspect=j_aspect)
        if final_size_in is not None and (
            size_in is not None
            or figsize is not None
            or figwidth is not None
            or figheight is not None
        ):
            handle.set_size_in(final_size_in[0], final_size_in[1])
        if dpi is not None:
            handle.set_dpi(eff_dpi)
        if theme is not None:
            handle.set_theme(eff_theme)

    # Resolve text_mode precedence: explicit kwarg > rc["text.usetypst"] > rc["text.mode"]
    if text_mode is not None:
        fig.set_text_mode(text_mode)
    elif bool(rc.get("text.usetypst", False)):
        handle.set_text_mode("typst")
    else:
        rc_tm = str(rc.get("text.mode", "mathtext")).strip().lower()
        if rc_tm != "mathtext":
            handle.set_text_mode(rc_tm)

    if typst_preamble is not None:
        fig.set_typst_preamble(typst_preamble)
    else:
        rc_pre = rc.get("text.typst.preamble", "")
        if isinstance(rc_pre, str) and rc_pre.strip():
            handle.set_typst_preamble(rc_pre)

    fig._refnum = ref_num_val
    fig._dpi = float(eff_dpi)
    fig._refaspect_target = float(target_ref_aspect)
    fig._refaspect_explicit = ra_val is not None
    if rh_in is not None and rh_in > 0.0:
        fig._refheight_target = float(rh_in)
    if (
        rw_explicit is not None
        and size_in is None
        and figsize is None
        and figwidth is None
    ):
        rw_in_val = _coerce_unit_in(rw_explicit)
        if rw_in_val is not None and rw_in_val > 0.0:
            fig._refwidth_target = float(rw_in_val)
    fig._layout_options = {
        "outerpad": outerpad,
        "innerpad": innerpad,
        "panelpad": panelpad,
        "pad": pad,
        "wequal": wequal,
        "hequal": hequal,
        "tight": tight,
        "align": bool(align) if align is not None else None,
        "includepanels": bool(includepanels) if includepanels is not None else None,
        "order": order,
    }

    # Wire explicit `rc` overrides, 5-level share levels, grid spacing, and super-labels.
    ov = rc.to_theme_override()
    custom_cycle_colors: list[str] | None = None
    if ov and "cycle" in ov and not isinstance(ov["cycle"], str):
        raw_cyc = ov.pop("cycle")
        try:
            custom_cycle_colors = Cycle(raw_cyc).to_plotato_cycle()
        except Exception:
            if isinstance(raw_cyc, (list, tuple)):
                custom_cycle_colors = [str(c) for c in raw_cyc]
    if ov:
        if "figure_facecolor" in ov and ov["figure_facecolor"] is not None:
            ov["figure_facecolor"] = _normalize_figure_facecolor(ov["figure_facecolor"])
        handle.set_theme_override(ov)
    if norm_facecolor is not None:
        fig.set_facecolor(norm_facecolor)
    if custom_cycle_colors:
        for _ax in fig._axes:
            _ax.set_prop_cycle(custom_cycle_colors)
    eff_sx_lvl = None if (sx_lvl == 0 and spx) else sx_lvl
    eff_sy_lvl = None if (sy_lvl == 0 and spy) else sy_lvl
    if eff_sx_lvl is not None or eff_sy_lvl is not None:
        handle.set_share_levels(eff_sx_lvl, eff_sy_lvl)

    eff_tight = bool(rc["subplots.tight"]) if tight is None else bool(tight)
    fig._tight_effective = eff_tight
    eff_innerpad = (
        innerpad
        if innerpad is not None
        else (rc["subplots.innerpad"] if rc.is_explicit("subplots.innerpad") else None)
    )
    eff_outerpad = (
        outerpad
        if outerpad is not None
        else (rc["subplots.outerpad"] if rc.is_explicit("subplots.outerpad") else None)
    )
    explicit_wspace = (
        wspace
        if wspace is not None
        else (
            space
            if space is not None
            else (rc["subplots.wspace"] if rc.is_explicit("subplots.wspace") else None)
        )
    )
    explicit_hspace = (
        hspace
        if hspace is not None
        else (
            space
            if space is not None
            else (rc["subplots.hspace"] if rc.is_explicit("subplots.hspace") else None)
        )
    )
    op_pt = _coerce_spacing_pt(eff_outerpad)
    ip_pt = _coerce_spacing_pt(eff_innerpad)
    fig._innerpad_pt = ip_pt

    if explicit_wspace is not None:
        ws_pt = _coerce_spacing_pt(explicit_wspace)
        fig._wspace_explicit = True
        fig._wspace_derived = False
    elif ip_pt is not None and not eff_tight:
        ws_pt = ip_pt
        fig._wspace_explicit = False
        fig._wspace_derived = True
    else:
        ws_pt = None
        fig._wspace_explicit = False
        fig._wspace_derived = False

    if explicit_hspace is not None:
        hs_pt = _coerce_spacing_pt(explicit_hspace)
        fig._hspace_explicit = True
        fig._hspace_derived = False
    elif ip_pt is not None and not eff_tight:
        hs_pt = ip_pt
        fig._hspace_explicit = False
        fig._hspace_derived = True
    else:
        hs_pt = None
        fig._hspace_explicit = False
        fig._hspace_derived = False
    pp_pt = _coerce_spacing_pt(panelpad)
    l_pt = _coerce_spacing_pt(left) if left is not None else op_pt
    r_pt = _coerce_spacing_pt(right) if right is not None else op_pt
    t_pt = _coerce_spacing_pt(top) if top is not None else op_pt
    b_pt = _coerce_spacing_pt(bottom) if bottom is not None else op_pt
    eff_align_labels = bool(align) if align is not None else None
    if any(
        v is not None
        for v in (
            ws_pt,
            hs_pt,
            l_pt,
            r_pt,
            t_pt,
            b_pt,
            op_pt,
            ip_pt,
            pp_pt,
            eff_align_labels,
        )
    ):
        handle.set_grid_spacing(
            wspace_pt=ws_pt,
            hspace_pt=hs_pt,
            left_pad_pt=l_pt,
            right_pad_pt=r_pt,
            top_pad_pt=t_pt,
            bottom_pad_pt=b_pt,
            align_labels=eff_align_labels,
            outer_pad_pt=op_pt,
            inner_pad_pt=ip_pt,
            panel_pad_pt=pp_pt,
        )

    if any(v is not None for v in (leftlabels, rightlabels, toplabels, bottomlabels)):
        handle.set_grid_super_labels(
            left=_coerce_label_list(leftlabels),
            right=_coerce_label_list(rightlabels),
            top=_coerce_label_list(toplabels),
            bottom=_coerce_label_list(bottomlabels),
        )

    # Apply explicit rc defaults (`grid`, `cycle`, `facecolor`) before projection overrides.
    rc_fmt: dict[str, Any] = {}
    if rc.is_explicit("grid"):
        rc_fmt["grid"] = bool(rc["grid"])
    if rc.is_explicit("cycle"):
        rc_fmt["cycle"] = resolve_cycle_spec(rc["cycle"])
    if rc.is_explicit("facecolor"):
        rc_fmt["facecolor"] = str(rc["facecolor"])
    if rc_fmt:
        for ax in fig._axes:
            ax.format(**rc_fmt)

    eff_proj = proj if proj is not None else projection
    if eff_proj is None and subplot_kw is not None:
        eff_proj = subplot_kw.get("proj", subplot_kw.get("projection"))
    eff_proj_kw = proj_kw
    if eff_proj_kw is None and subplot_kw is not None:
        extra_kw = {
            k: v for k, v in subplot_kw.items() if k not in ("projection", "proj")
        }
        if extra_kw:
            eff_proj_kw = extra_kw

    if eff_proj is not None:
        subplot_nums = (
            mosaic_ids if mosaic_ids is not None else list(range(1, len(fig._axes) + 1))
        )

        def _kw_for(idx: int, num: int) -> dict[str, Any] | None:
            if eff_proj_kw is None:
                return None
            if isinstance(eff_proj_kw, dict):
                if eff_proj_kw and all(
                    isinstance(k, (int, np.integer)) for k in eff_proj_kw.keys()
                ):
                    return eff_proj_kw.get(num)
                return eff_proj_kw
            if isinstance(eff_proj_kw, Sequence) and not isinstance(
                eff_proj_kw, (str, bytes)
            ):
                return eff_proj_kw[idx]
            return None

        if (
            isinstance(eff_proj, (str, Proj))
            or _extract_astropy_wcs_params(eff_proj) is not None
            or _extract_cartopy_crs_params(eff_proj) is not None
        ):
            for idx, (ax, num) in enumerate(zip(fig._axes, subplot_nums)):
                _apply_axes_projection(
                    ax,
                    handle,
                    eff_proj,
                    _kw_for(idx, num),
                    elev,
                    azim,
                    distance,
                    fov,
                    orthographic,
                )
        elif isinstance(eff_proj, dict):
            valid_nums = set(subplot_nums)
            for k in eff_proj.keys():
                if not isinstance(k, (int, np.integer)) or int(k) not in valid_nums:
                    raise ValueError(
                        f"proj dict key {k!r} is invalid; expected 1-based subplot ID in {sorted(valid_nums)}"
                    )
            for idx, (ax, num) in enumerate(zip(fig._axes, subplot_nums)):
                p_item = eff_proj.get(num)
                if p_item is not None:
                    _apply_axes_projection(
                        ax,
                        handle,
                        p_item,
                        _kw_for(idx, num),
                        elev,
                        azim,
                        distance,
                        fov,
                        orthographic,
                    )
        else:
            proj_list = list(eff_proj)
            if len(proj_list) != len(fig._axes):
                raise ValueError(
                    f"projection sequence length ({len(proj_list)}) != axes count ({len(fig._axes)})"
                )
            if isinstance(eff_proj_kw, Sequence) and not isinstance(
                eff_proj_kw, (str, bytes)
            ):
                if len(eff_proj_kw) != len(fig._axes):
                    raise ValueError(
                        f"proj_kw sequence length ({len(eff_proj_kw)}) != axes count ({len(fig._axes)})"
                    )
            for idx, (ax, num, p_item) in enumerate(
                zip(fig._axes, subplot_nums, proj_list)
            ):
                _apply_axes_projection(
                    ax,
                    handle,
                    p_item,
                    _kw_for(idx, num),
                    elev,
                    azim,
                    distance,
                    fov,
                    orthographic,
                )

    if suptitle is not None:
        handle.set_suptitle(str(suptitle))
    if (
        eff_abc is not None
        and eff_abc is not False
        and not (isinstance(eff_abc, (int, np.integer)) and int(eff_abc) == 0)
    ):
        if eff_abc is True or (
            isinstance(eff_abc, (int, np.integer)) and int(eff_abc) == 1
        ):
            handle.set_abc("a", eff_abcloc)
        else:
            handle.set_abc(str(eff_abc), eff_abcloc)

    if kwargs:
        fig.format(**kwargs)

    if squeeze and len(fig._axes) == 1:
        return fig, fig._axes[0]
    return fig, fig.subplotgrid


def figure(
    *,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    facecolor: Any = None,
    backend: BackendName | str | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    ref: int | None = None,
    refnum: int | None = None,
    wratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    tight: bool | None = None,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> Figure:
    """Create a standalone :class:`Figure` storing UltraPlot layout defaults for later subplots.

    Parameters
    ----------
    figsize : tuple of (float or str, float or str), optional
        Explicit overall figure ``(width, height)`` in inches or unit strings.
    size_in : tuple of (float or str, float or str), optional
        Alias for ``figsize`` specifying ``(width, height)`` in inches.
    dpi : float, optional
        Default output raster resolution in dots per inch.
    theme : str, optional
        Named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"nature"``).
    facecolor : str, tuple, or None, optional
        Figure background color as CSS/hex string, RGBA tuple, or ``"none"``/``"transparent"``.
    backend : BackendName or str, optional
        Default rendering backend for this figure.
    suptitle : str, optional
        Centered figure super-title.
    figtitle : str, optional
        UltraPlot alias for ``suptitle``.
    suptitlesize : float or str, optional
        Font size in points or named size for the figure suptitle.
    journal : str, optional
        Publication journal sizing/typography preset (e.g. ``"nature"``, ``"nat1"``, ``"science"``).
    columns : float, default 1.0
        Column span multiplier used with ``journal``.
    figwidth : float or str, optional
        Explicit overall figure width in inches or unit string.
    figheight : float or str, optional
        Explicit overall figure height in inches or unit string.
    refwidth : float or str, optional
        Target reference subplot width in inches or unit string.
    ref_width_in : float or str, optional
        Snake-case alias for ``refwidth``.
    axwidth : float or str, optional
        UltraPlot alias for ``refwidth``.
    refheight : float or str, optional
        Target reference subplot height in inches or unit string.
    axheight : float or str, optional
        UltraPlot alias for ``refheight``.
    refaspect : float, optional
        Target width-to-height aspect ratio of the reference subplot.
    ref_aspect : float, optional
        Snake-case alias for ``refaspect``.
    aspect : float, optional
        Shorthand alias for ``refaspect``.
    ref : int, optional
        One-based reference subplot index (alias for ``refnum``).
    refnum : int, optional
        One-based reference subplot index applied to later :meth:`Figure.subplots` calls.
    wratios : sequence of float, optional
        Default relative column widths (UltraPlot alias for ``width_ratios``).
    hratios : sequence of float, optional
        Default relative row heights (UltraPlot alias for ``height_ratios``).
    width_ratios : sequence of float, optional
        Default relative column widths forwarded to :meth:`Figure.subplots`.
    height_ratios : sequence of float, optional
        Default relative row heights forwarded to :meth:`Figure.subplots`.
    wspace : float, str, or sequence, optional
        Default horizontal inter-subplot spacing.
    hspace : float, str, or sequence, optional
        Default vertical inter-subplot spacing in inches, unit string, or per-gap list.
    space : float or str, optional
        Uniform fallback spacing applied to both ``wspace`` and ``hspace``.
    left : float or str, optional
        Left outer margin override in inches or unit string.
    right : float or str, optional
        Right outer margin override in inches or unit string.
    top : float or str, optional
        Top outer margin override in inches or unit string.
    bottom : float or str, optional
        Bottom outer margin override in inches or unit string.
    leftlabels : sequence of str, optional
        Default row super-labels placed along the left side of the subplot grid.
    rightlabels : sequence of str, optional
        Default row super-labels placed along the right side of the subplot grid.
    toplabels : sequence of str, optional
        Default column super-labels placed across the top of the subplot grid.
    bottomlabels : sequence of str, optional
        Default column super-labels placed across the bottom of the subplot grid.
    collabels : sequence of str, optional
        UltraPlot alias for ``toplabels`` placing column super-labels across the top edge.
    rowlabels : sequence of str, optional
        UltraPlot alias for ``leftlabels`` placing row super-labels along the left edge.
    share : bool, int, or str, optional
        Default axis sharing level for subplots created on this figure.
    sharex : bool, int, or str, optional
        Default horizontal axis sharing level.
    sharey : bool, int, or str, optional
        Default vertical axis sharing level.
    share_x : bool, int, or str, optional
        Snake-case alias for ``sharex``.
    share_y : bool, int, or str, optional
        Snake-case alias for ``sharey``.
    span : bool or int, optional
        Default spanning-label setting for identical x/y labels across the grid.
    spanx : bool or int, optional
        Default spanning-label override for x-axis labels.
    spany : bool or int, optional
        Default spanning-label override for y-axis labels.
    span_x : bool or int, optional
        Snake-case alias for ``spanx``.
    span_y : bool or int, optional
        Snake-case alias for ``spany``.
    align : bool or int, optional
        Align axis labels along grid rows and columns.
    alignx : bool or int, optional
        Align x-axis labels along grid rows.
    aligny : bool or int, optional
        Align y-axis labels along grid columns.
    includepanels : bool, optional
        Include attached side panels when computing equal subplot sizing.
    tight : bool, optional
        Enable or disable automatic tight layout spacing.
    outerpad : float or str, optional
        Outer padding around the figure grid in points or unit string.
    innerpad : float or str, optional
        Minimum spacing between subplot bounding boxes in points or unit string.
    panelpad : float or str, optional
        Spacing between host subplots and attached side panels.
    pad : float or str, optional
        Shorthand alias for ``innerpad`` specifying minimum padding between adjacent subplots.
    wequal : bool, optional
        Enforce equal horizontal gaps across all columns.
    hequal : bool, optional
        Enforce equal vertical gaps across all rows.
    abc : bool, int, or str, optional
        Automatic subplot panel label format (e.g. ``True``, ``"a."``, ``"(a)"``).
    abcloc : str, optional
        Anchor corner or edge for automatic panel labels.
    abc_loc : str, optional
        Snake-case alias for ``abcloc``.
    align_row_titles : bool, default False
        Align subplot titles horizontally across each grid row.
    text_mode : {'mathtext', 'typst', 'plain'}, optional
        Text interpretation mode for all text rendered on this figure.
    typst_preamble : str, optional
        Optional Typst preamble emitted during Typst exports.
    **kwargs : Any
        Additional default keyword arguments saved for subsequent ``fig.subplots()`` calls.

    Returns
    -------
    Figure
        Configured figure ready for ``fig.subplots(...)`` or ``fig.add_subplot(...)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 100)
    >>> fig = plt.figure(refwidth=2.8, share=True, abc="a.")
    >>> axs = fig.subplots(1, 2)
    >>> axs[0].plot(x, np.exp(-0.5 * x), color="#2563eb")
    >>> axs[1].plot(x, 1.0 - np.exp(-0.5 * x), color="#0f766e")
    >>> axs.format(xlabel="Time ($t$, s)", ylabel="Fraction ($f$)")
    >>> assert len(axs) == 2
    """
    eff_refnum = refnum if refnum is not None else ref
    eff_refwidth = refwidth if refwidth is not None else axwidth
    eff_refheight = refheight if refheight is not None else axheight
    eff_suptitle = suptitle if suptitle is not None else figtitle
    eff_toplabels = toplabels if toplabels is not None else collabels
    eff_leftlabels = leftlabels if leftlabels is not None else rowlabels
    norm_facecolor = (
        _normalize_figure_facecolor(facecolor) if facecolor is not None else None
    )

    stored_defaults: dict[str, Any] = {}
    candidate_defaults: dict[str, Any] = {
        "figsize": figsize,
        "size_in": size_in,
        "dpi": dpi,
        "theme": theme,
        "facecolor": norm_facecolor,
        "backend": backend,
        "suptitle": eff_suptitle,
        "suptitlesize": suptitlesize,
        "journal": journal,
        "columns": columns if journal is not None else None,
        "figwidth": figwidth,
        "figheight": figheight,
        "refwidth": eff_refwidth,
        "ref_width_in": ref_width_in,
        "refheight": eff_refheight,
        "refaspect": refaspect,
        "ref_aspect": ref_aspect,
        "aspect": aspect,
        "refnum": eff_refnum,
        "width_ratios": width_ratios if width_ratios is not None else wratios,
        "height_ratios": height_ratios if height_ratios is not None else hratios,
        "wspace": wspace,
        "hspace": hspace,
        "space": space,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "leftlabels": eff_leftlabels,
        "rightlabels": rightlabels,
        "toplabels": eff_toplabels,
        "bottomlabels": bottomlabels,
        "share": share,
        "sharex": sharex,
        "sharey": sharey,
        "share_x": share_x,
        "share_y": share_y,
        "span": span,
        "spanx": spanx,
        "spany": spany,
        "span_x": span_x,
        "span_y": span_y,
        "align": align,
        "alignx": alignx,
        "aligny": aligny,
        "includepanels": includepanels,
        "tight": tight,
        "outerpad": outerpad,
        "innerpad": innerpad,
        "panelpad": panelpad,
        "pad": pad,
        "wequal": wequal,
        "hequal": hequal,
        "abc": abc,
        "abcloc": abcloc,
        "abc_loc": abc_loc,
        "align_row_titles": align_row_titles if align_row_titles else None,
        "text_mode": text_mode,
        "typst_preamble": typst_preamble,
    }
    for k, v in candidate_defaults.items():
        if v is not None:
            stored_defaults[k] = v

    # Create the initial 1x1 canvas using only 1x1-safe kwargs (deferring multi-cell
    # refnum / width_ratios / height_ratios to fig.subplots() / fig.add_subplot()).
    fig, _ = subplots(
        nrows=1,
        ncols=1,
        figsize=figsize,
        size_in=size_in,
        dpi=dpi,
        theme=theme,
        facecolor=norm_facecolor,
        backend=backend,
        suptitle=eff_suptitle,
        suptitlesize=suptitlesize,
        journal=journal,
        columns=columns,
        figwidth=figwidth,
        figheight=figheight,
        refwidth=eff_refwidth,
        ref_width_in=ref_width_in,
        refheight=eff_refheight,
        refaspect=refaspect,
        ref_aspect=ref_aspect,
        aspect=aspect,
        wspace=wspace,
        hspace=hspace,
        space=space,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        leftlabels=eff_leftlabels,
        rightlabels=rightlabels,
        toplabels=eff_toplabels,
        bottomlabels=bottomlabels,
        share=share,
        sharex=sharex,
        sharey=sharey,
        share_x=share_x,
        share_y=share_y,
        span=span,
        spanx=spanx,
        spany=spany,
        span_x=span_x,
        span_y=span_y,
        align=align,
        alignx=alignx,
        aligny=aligny,
        includepanels=includepanels,
        tight=tight,
        outerpad=outerpad,
        innerpad=innerpad,
        panelpad=panelpad,
        pad=pad,
        wequal=wequal,
        hequal=hequal,
        abc=abc,
        abcloc=abcloc,
        abc_loc=abc_loc,
        align_row_titles=align_row_titles,
        text_mode=text_mode,
        typst_preamble=typst_preamble,
    )
    fig._figure_defaults = stored_defaults
    fig._is_fresh_figure = True
    if eff_refnum is not None:
        fig._refnum = int(eff_refnum)
    if kwargs:
        fig._figure_defaults.update(kwargs)
    return fig


def subplot(*args: Any, **kwargs: Any) -> Axes | tuple[Figure, Axes]:
    """Create a figure/grid and return ``(fig, ax)`` or a specific 1-based subplot :class:`Axes`.

    Parameters
    ----------
    *args : int
        Either omitted (returns ``(fig, ax)`` for a 1x1 figure), a single 3-digit
        Matplotlib shorthand integer such as ``221``, or three integers
        ``(nrows, ncols, index)`` with 1-based ``index``.
    **kwargs : Any
        Additional figure and grid options forwarded directly to :func:`subplots`.

    Returns
    -------
    Axes or tuple[Figure, Axes]
        ``(fig, ax)`` when called with no positional arguments, otherwise the requested
        1-based :class:`Axes` instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
    >>> fig, ax = plt.subplot()
    >>> ax.plot(x, np.sin(x), color="#2563eb")
    >>> ax.format(xlabel="Angle ($\\theta$, rad)", ylabel="Response ($y$)")
    >>> assert len(fig.axes) == 1
    """
    if not args:
        fig, ax = subplots(nrows=1, ncols=1, **kwargs)
        assert isinstance(ax, Axes)
        return fig, ax
    if len(args) == 1:
        pos = int(args[0])
        if 100 <= pos <= 999:
            nrows = pos // 100
            ncols = (pos // 10) % 10
            index = pos % 10
        else:
            nrows, ncols, index = 1, max(1, pos), pos
    elif len(args) == 3:
        nrows, ncols, index = int(args[0]), int(args[1]), int(args[2])
    else:
        raise TypeError(
            f"subplot() expected 0, 1, or 3 positional arguments, got {len(args)}"
        )

    if nrows < 1 or ncols < 1 or not (1 <= index <= nrows * ncols):
        raise ValueError(f"Invalid subplot specification ({nrows}, {ncols}, {index})")

    _, out = subplots(nrows=nrows, ncols=ncols, **kwargs)
    if isinstance(out, Axes):
        return out
    return out.flat[index - 1]


def _make_proj_constructor(canonical_name: str, display_name: str):
    def _ctor(*args: Any, **kwargs: Any) -> Proj:
        if args:
            if (
                len(args) == 1
                and "central_longitude" not in kwargs
                and "lon_0" not in kwargs
            ):
                kwargs["central_longitude"] = args[0]
            else:
                raise TypeError(
                    f"{display_name}() accepts at most 1 positional argument (central_longitude), got {len(args)}"
                )
        return Proj(canonical_name, **kwargs)

    _ctor.__name__ = display_name
    _ctor.__qualname__ = display_name
    _ctor.__doc__ = (
        f"Return a `Proj({canonical_name!r}, **kwargs)` specification ({display_name})."
    )
    return _ctor


PlateCarree = _make_proj_constructor("platecarree", "PlateCarree")


Mercator = _make_proj_constructor("mercator", "Mercator")


Robinson = _make_proj_constructor("robinson", "Robinson")


Mollweide = _make_proj_constructor("mollweide", "Mollweide")


Orthographic = _make_proj_constructor("orthographic", "Orthographic")


EqualEarth = _make_proj_constructor("equal_earth", "EqualEarth")


NorthPolarStereo = _make_proj_constructor("npstere", "NorthPolarStereo")


SouthPolarStereo = _make_proj_constructor("spstere", "SouthPolarStereo")


LambertConformal = _make_proj_constructor("lcc", "LambertConformal")


AlbersEqualArea = _make_proj_constructor("aea", "AlbersEqualArea")


Stereographic = _make_proj_constructor("stere", "Stereographic")


KavrayskiyVII = _make_proj_constructor("kav7", "KavrayskiyVII")


WinkelTripel = _make_proj_constructor("wintri", "WinkelTripel")


AzimuthalEquidistant = _make_proj_constructor("aeqd", "AzimuthalEquidistant")


LambertAzimuthalEqualArea = _make_proj_constructor("laea", "LambertAzimuthalEqualArea")


TransverseMercator = _make_proj_constructor("tmerc", "TransverseMercator")


Miller = _make_proj_constructor("mill", "Miller")


Geostationary = _make_proj_constructor("geos", "Geostationary")


RotatedPole = _make_proj_constructor("rotpole", "RotatedPole")


EckertIV = _make_proj_constructor("eck4", "EckertIV")


def _style_search_dirs() -> list[Path]:
    """Return ordered user style directories for ``use_style()`` discovery."""
    dirs: list[Path] = []
    env_dirs = os.environ.get("PLOTATO_STYLE_DIR", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            entry = raw.strip()
            if entry:
                dirs.append(Path(entry).expanduser())
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        dirs.append(Path(xdg_config).expanduser() / "plotato" / "styles")
    else:
        dirs.append(Path.home() / ".config" / "plotato" / "styles")
    return dirs


def _resolve_style_file(style: str | os.PathLike[str]) -> Path | None:
    """Resolve ``style`` to an existing ``.json`` style file, or return ``None`` for built-in themes."""
    if isinstance(style, os.PathLike):
        p = Path(style).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Style file not found: {p}")

    raw = str(style).strip()
    if not raw:
        return None

    has_sep = "/" in raw or "\\" in raw or os.sep in raw
    if raw.lower().endswith(".json"):
        p = Path(raw).expanduser()
        if p.is_file():
            return p
        if has_sep:
            raise FileNotFoundError(f"Style file not found: {p}")
        stem = raw[:-5]
    else:
        if has_sep:
            return None
        stem = raw

    if not stem or "/" in stem or "\\" in stem or ".." in stem:
        return None

    for style_dir in _style_search_dirs():
        cand = style_dir / f"{stem}.json"
        if cand.is_file():
            return cand
    return None


def _load_style_json(path: Path) -> Mapping[str, Any]:
    """Read a JSON style file, returning its ``rc`` sub-dict if present or the top-level dict."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Style file {path} must contain a JSON object, got {type(payload).__name__}"
        )
    sub_rc = payload.get("rc")
    if isinstance(sub_rc, Mapping):
        return sub_rc
    return payload


def _apply_style_entry(
    style: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any],
) -> str:
    if isinstance(style, Mapping):
        rc.update(style)
        return str(rc["theme"])
    if isinstance(style, (list, tuple)):
        last = str(rc["theme"])
        for entry in style:
            last = _apply_style_entry(entry)
        return last
    from ._figure_grid import _load_style_json, _resolve_style_file

    style_path = _resolve_style_file(style)
    if style_path is not None:
        rc.update(_load_style_json(style_path))
        return str(rc["theme"])
    rc["theme"] = str(style)
    return str(rc["theme"])


def use_style(
    style: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any],
) -> str:
    """Apply a Plotato theme, rc mapping, JSON style file, or style sequence.

    Applies ``style`` immediately on call and returns a ``str``-compatible context
    manager equal to the active theme name. Use directly for session-wide styling
    or inside a ``with plt.use_style(...):`` block to restore prior ``rc`` values
    automatically on exit.

    When ``style`` is a ``Path`` or string, resolution checks in order:
    1. Existing ``.json`` file path (applying its ``rc`` sub-dict if present, else the top-level dict).
    2. ``<dir>/<name>.json`` inside ``$PLOTATO_STYLE_DIR`` (if set) or
       ``$XDG_CONFIG_HOME/plotato/styles/`` (falling back to ``~/.config/plotato/styles/``).
    3. Built-in Plotato theme names via ``rc['theme'] = str(style)``.

    Parameters
    ----------
    style : str, os.PathLike, Mapping[str, Any], or Sequence[Any]
        Theme name (e.g. ``"dark"``, ``"publication"``), path to a JSON style file,
        mapping of ``rc`` key-value overrides, or ordered sequence of styles.

    Returns
    -------
    str
        Active theme name as a ``str`` subclass implementing ``__enter__`` and
        ``__exit__`` so ``with plt.use_style(...):`` restores prior ``rc`` settings.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> x = np.linspace(0.0, 2.0 * np.pi, 120)
    >>> y = np.sin(x) + 0.08 * rng.normal(size=x.size)
    >>> with plt.use_style(["dark", {"grid.alpha": 0.25}]):
    ...     fig, ax = plt.subplots()
    ...     ax.plot(x, y, label="Signal ($y$)")
    ...     ax.format(xlabel="Phase ($\\theta$, rad)", ylabel="Amplitude ($A$)")
    """
    from .rc import _StyleContext

    saved_values = dict.copy(rc)
    saved_explicit = set(rc._explicit)
    try:
        theme_name = _apply_style_entry(style)
    except BaseException:
        dict.clear(rc)
        dict.update(rc, saved_values)
        rc._explicit = saved_explicit
        object.__setattr__(rc, "_theme_override_cache", None)
        raise
    return _StyleContext(theme_name, rc, saved_values, saved_explicit)


def journal_preset(
    name: str,
    *,
    columns: float = 1.0,
    aspect: float | None = None,
) -> dict[str, Any]:
    """Return exact physical layout and typography metadata for a publication journal preset.

    Parameters
    ----------
    name : str
        Canonical journal name (``"nature"``, ``"science"``, ``"pnas"``, ``"ieee"``,
        ``"aps"``, ``"cell"``, ``"lancet"``, ``"nejm"``) or alias (e.g. ``"prl"``).
    columns : float, default 1.0
        Column span (typically ``1``, ``1.5``, or ``2``).
    aspect : float, optional
        Optional figure width-to-height ratio (``width / height``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``name``, ``display_name``, ``columns``, ``width_mm``,
        ``width_in``, ``height_in``, ``aspect``, ``dpi``, ``font_family``,
        ``font_families``, ``font_size``, ``label_size``, ``title_size``,
        ``suptitle_size``, ``tick_label_size``, ``legend_fontsize``, ``abc_size``,
        ``abc_bold``, ``linewidth``, ``axes_linewidth``, ``tick_major_size``,
        ``tick_minor_size``, and ``marker_size``.

    Examples
    --------
    >>> import plotato as plt
    >>> spec = plt.journal_preset("nature", columns=2)
    >>> assert spec["width_mm"] == 183.0 and spec["dpi"] == 300.0
    """
    return dict(
        _journal_preset_info(
            str(name),
            columns=float(columns),
            aspect=float(aspect) if aspect is not None else None,
        )
    )


def adjust_text(
    ax: Axes,
    x: Any,
    y: Any,
    labels: Sequence[str],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Top-level convenience wrapper for ``ax.adjust_text(x, y, labels, **kwargs)``.

    Parameters
    ----------
    ax : Axes
        Target subplot axes receiving the non-overlapping annotations.
    x : array-like of float
        1D sequence or NumPy array of horizontal anchor coordinates in data space
        aligned with ``labels``.
    y : array-like of float
        1D sequence or NumPy array of vertical anchor coordinates in data space
        aligned with ``labels``.
    labels : sequence of str
        Label strings corresponding element-wise to each ``(x, y)`` data point.
    **kwargs : Any
        Additional collision-avoidance, font, and leader-line options forwarded to
        :meth:`Axes.adjust_text`.

    Returns
    -------
    list[dict[str, Any]]
        Placed label metadata dictionaries returned by :meth:`Axes.adjust_text`.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(19)
    >>> x = rng.normal(0.0, 1.0, 12)
    >>> y = 0.6 * x + rng.normal(0.0, 0.3, 12)
    >>> names = [f"Gene-{i + 1}" for i in range(x.size)]
    >>> fig, ax = plt.subplots()
    >>> ax.scatter(x, y, s=24, color="#2563eb")
    >>> placed = plt.adjust_text(ax, x, y, names)
    >>> assert len(placed) == len(names)
    """
    if not isinstance(ax, Axes):
        raise TypeError(
            f"adjust_text() expects an Axes instance, got {type(ax).__name__}"
        )
    return ax.adjust_text(x, y, labels, **kwargs)


SubplotGrid = AxesGrid
