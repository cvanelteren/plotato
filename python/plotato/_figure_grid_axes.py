"""``Proj`` descriptor and ``AxesGrid`` (``SubplotGrid``) container for Plotato."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from ._figure_helpers import (
    _coerce_label_list,
    _format_axes_list,
    _norm_index,
    _slice_indices,
)
from ._typing import FigureFormatKwargs, Unpack
from .axes import Axes
from .rc import rc

if TYPE_CHECKING:
    from .figure import Figure

_MultiPanelCount = Literal[
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
]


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

    def __init__(self, name: str | Proj, **kwargs: object) -> None:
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

    def to_dict(self) -> dict[str, object]:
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
        self._cells: list[tuple[int, int, int, int]] | None = (
            [(int(c[0]), int(c[1]), int(c[2]), int(c[3])) for c in cells]
            if cells is not None
            else None
        )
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
            self._cell_map = cast(
                list[list[Axes | None]],
                [
                    self._axes[r * self._ncols : (r + 1) * self._ncols]
                    for r in range(self._nrows)
                ],
            )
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
    def gridspec(self) -> object:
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
            self._cell_map = cast(
                list[list[Axes | None]],
                [
                    self._axes[r * self._ncols : (r + 1) * self._ncols]
                    for r in range(self._nrows)
                ],
            )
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
        key: int | np.integer | tuple[int | np.integer, int | np.integer],
    ) -> Axes: ...

    @overload
    def __getitem__(
        self,
        key: slice
        | Sequence[int | np.integer]
        | np.ndarray
        | tuple[
            int | np.integer | slice | Sequence[int | np.integer] | np.ndarray,
            slice | Sequence[int | np.integer] | np.ndarray,
        ]
        | tuple[
            slice | Sequence[int | np.integer] | np.ndarray,
            int | np.integer | slice | Sequence[int | np.integer] | np.ndarray,
        ],
    ) -> AxesGrid: ...

    def __getitem__(self, key: object) -> Axes | AxesGrid:
        ktype = type(key)
        if ktype is int:
            idx_i: int = key  # type: ignore[assignment]
            axes_list = self._axes
            n_axes = len(axes_list)
            if -n_axes <= idx_i < n_axes:
                return axes_list[idx_i]
            raise IndexError(f"index {idx_i} out of range for size {n_axes}")
        if ktype is tuple:
            if len(key) != 2:  # type: ignore[arg-type]
                raise IndexError("AxesGrid expects at most 2 indices (row, col)")
            r_key, c_key = key  # type: ignore[misc]
            if type(r_key) is int and type(c_key) is int:
                nr = self._nrows
                nc = self._ncols
                r = r_key if r_key >= 0 else r_key + nr
                c = c_key if c_key >= 0 else c_key + nc
                if 0 <= r < nr and 0 <= c < nc:
                    ax = self._cell_map[r][c]
                    if ax is None:
                        raise IndexError(f"mosaic cell ({r}, {c}) is empty")
                    return ax
                raise IndexError(
                    f"index ({r_key}, {c_key}) out of range for shape ({nr}, {nc})"
                )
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

    def __getattr__(self, name: str) -> object:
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

        def _broadcast(*args: object, **kwargs: object) -> object:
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
        fig_kw = {}
        for fk in fig_keys:
            if fk in kw:
                fig_kw[fk] = kw.pop(fk)

        if fig_kw:
            abc_val = fig_kw.get("abc")
            if isinstance(abc_val, (Sequence, np.ndarray)) and not isinstance(
                abc_val, (str, bytes)
            ):
                abc_seq = list(fig_kw.pop("abc"))
                abcloc_val = fig_kw.pop("abcloc", fig_kw.pop("abc_loc", None))
                loc_str = (
                    str(abcloc_val)
                    if abcloc_val is not None
                    else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None)
                )
                if self._axes:
                    self._axes[0]._handle.set_abc(None, None)
                    for idx_ax, ax_item in enumerate(self._axes):
                        if idx_ax < len(abc_seq):
                            lbl = abc_seq[idx_ax]
                            lbl_str = "" if (lbl is None or lbl is False) else str(lbl)
                            ax_item._handle.format_axes(
                                ax_item._id,
                                abc=lbl_str,
                                abcloc=loc_str,
                                abc_literal=bool(lbl_str),
                            )
                        else:
                            ax_item._handle.format_axes(
                                ax_item._id,
                                abc="",
                                abc_literal=False,
                            )
            if not fig_kw:
                pass
            elif self._figure is not None:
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
                    for ax_item in self._axes:
                        ax_item._handle.format_axes(
                            ax_item._id,
                            abc="",
                            abc_literal=False,
                        )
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

    def dualx(self, *args: object, **kwargs: object) -> AxesGrid:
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

    def dualy(self, *args: object, **kwargs: object) -> AxesGrid:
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

    def inset(self, *args: object, **kwargs: object) -> AxesGrid:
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

    def share_labels(
        self, *args: object, axis: str = "both", **kwargs: object
    ) -> AxesGrid:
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


SubplotGrid = AxesGrid
