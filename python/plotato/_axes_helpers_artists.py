"""Artist handle, list, sticky-edge, and spine proxy helpers for Plotato Axes."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._typing import (
    ColorLike,
    ColorSequence,
    LineStyleLike,
    SizeLike,
)
import numpy as np
from .colors import Cycle, parse_color_rgba
from .rc import rc

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes
from ._axes_helpers_bbox import _Bbox
from ._axes_helpers_coercion import _coerce_single_color, _normalize_spine_loc_for_rust

_LOGGER = logging.getLogger("plotato")


class _StickyEdges:
    """Matplotlib-compatible `artist.sticky_edges` container."""

    def __init__(self) -> None:
        self.x: list[float] = []
        self.y: list[float] = []


class _ArtistBase:
    """Base class providing a no-op `draw()` so Seaborn's `super(...).draw(renderer)` succeeds."""

    def draw(self, renderer: object = None) -> None:
        return None


_EMPTY_OFFSETS: np.ndarray = np.empty((0, 2), dtype=np.float64)
_DEFAULT_PATH_VERTS: np.ndarray = np.zeros((2, 2), dtype=np.float64)


class _ArtistHandle(_ArtistBase):
    """Lightweight Matplotlib-compatible artist handle for lines, bars, violins, boxes, and patches."""

    if TYPE_CHECKING:
        _ax: Axes | _AxesMixinHost
        axes: Axes | _AxesMixinHost
        figure: object
        _series_idx: int | None
        _in_draw_hook: bool
        kind: str
        label: str | None
        color: ColorLike | ColorSequence | None
        edgecolor: ColorLike | ColorSequence | None
        linewidth: float | None
        linestyle: str | None
        marker: str | None
        markersize: float | None
        markerfacecolor: ColorLike | ColorSequence | None
        markeredgecolor: ColorLike | ColorSequence | None
        markeredgewidth: float | None
        drawstyle: str | None
        alpha: float | None
        hatch: str | None
        _sizes: SizeLike | None
        _edgecolors: ColorLike | ColorSequence | None
        _offsets: np.ndarray
        _series_indices: list[int] | None
        _split_masks: list[list[int]] | None
        _split_masks_finite: list[list[int]] | None
        _n_original_rows: int | None
        _finite_orig_rows: list[int] | None
        _path_effects: list[object]
        _paths: list[object]
        patches: list[object]
        _sticky_edges: _StickyEdges | None

    def __init__(
        self,
        ax: Axes | _AxesMixinHost,
        *,
        kind: str = "line",
        label: str | None = None,
        color: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        markerfacecolor: ColorLike | None = None,
        markeredgecolor: ColorLike | None = None,
        markeredgewidth: float | None = None,
        drawstyle: str | None = None,
        alpha: float | None = None,
        hatch: str | None = None,
        sizes: SizeLike | None = None,
        edgecolors: ColorLike | ColorSequence | None = None,
        patches: list[object] | None = None,
        series_idx: int | None = None,
        offsets: object = None,
    ) -> None:
        d = self.__dict__
        d["_ax"] = ax
        d["axes"] = ax
        d["figure"] = getattr(ax, "_figure", None) if ax is not None else None
        d["_series_idx"] = series_idx
        d["_in_draw_hook"] = False
        d["kind"] = kind
        d["label"] = label
        d["color"] = color
        d["edgecolor"] = edgecolor
        d["linewidth"] = linewidth
        d["linestyle"] = linestyle
        d["marker"] = marker
        d["markersize"] = markersize
        d["markerfacecolor"] = markerfacecolor
        d["markeredgecolor"] = markeredgecolor
        d["markeredgewidth"] = markeredgewidth
        d["drawstyle"] = drawstyle
        d["alpha"] = alpha
        d["hatch"] = hatch
        d["_sizes"] = sizes
        d["_edgecolors"] = edgecolors
        d["_offsets"] = (
            np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
            if offsets is not None
            else _EMPTY_OFFSETS
        )
        d["_path_effects"] = []
        d["_paths"] = [_DEFAULT_PATH_VERTS]
        d["patches"] = list(patches) if patches is not None else []
        d["_sticky_edges"] = None
        if (
            ax is not None
            and isinstance(label, str)
            and label
            and not label.startswith("_")
            and hasattr(ax, "_labeled_handles")
        ):
            ax._labeled_handles.append(self)

    @property
    def sticky_edges(self) -> _StickyEdges:
        se = self.__dict__.get("_sticky_edges")
        if se is None:
            se = _StickyEdges()
            self.__dict__["_sticky_edges"] = se
        return se

    @sticky_edges.setter
    def sticky_edges(self, value: _StickyEdges) -> None:
        self.__dict__["_sticky_edges"] = value

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)
        # Seaborn's swarmplot attaches a custom `points.draw` bound method (Beeswarm)
        # expecting `fig.canvas.draw()` to run it. Invoke it immediately once attached.
        if (
            name == "draw"
            and callable(value)
            and not getattr(self, "_in_draw_hook", False)
            and getattr(self, "_ax", None) is not None
        ):
            object.__setattr__(self, "_in_draw_hook", True)
            try:
                fig = getattr(self._ax, "_figure", None)
                renderer = (
                    fig.canvas.get_renderer()
                    if (fig is not None and hasattr(fig, "canvas"))
                    else None
                )
                value(renderer)
            except Exception:  # plotato-broad-except: user draw hook callback
                _LOGGER.debug("Artist draw hook callback raised", exc_info=True)
            finally:
                object.__setattr__(self, "_in_draw_hook", False)

    def get_label(self) -> str:
        return "" if self.label is None else str(self.label)

    def set_label(self, s: object) -> None:
        self.label = None if s is None else str(s)

    def get_color(self) -> object:
        if self.color is not None:
            return self.color
        return Cycle(rc["cycle"]).color_at(0)

    def get_facecolor(self) -> Any:
        if self.color is not None:
            return self.color
        return Cycle(rc["cycle"]).color_at(0)

    def get_facecolors(self) -> np.ndarray:
        c = self.color
        if c is None:
            return np.empty((0, 4), dtype=np.float64)
        try:
            arr = np.asarray(c, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] in (3, 4):
                return arr
        except (TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_axes_helpers_artists.get_facecolors: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
        return np.empty((0, 4), dtype=np.float64)

    def get_datalim(self, transData: object = None) -> _Bbox:
        offs = self._offsets
        if offs.size == 0:
            return _Bbox.null()
        finite = np.isfinite(offs[:, 0]) & np.isfinite(offs[:, 1])
        if not np.any(finite):
            return _Bbox.null()
        pts = offs[finite]
        return _Bbox.from_extents(
            float(np.min(pts[:, 0])),
            float(np.min(pts[:, 1])),
            float(np.max(pts[:, 0])),
            float(np.max(pts[:, 1])),
        )

    def remove(self) -> None:
        return None

    def set_color(self, c: ColorLike | ColorSequence) -> None:
        self.color = c
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_color(self, c)

    def set_facecolor(self, c: ColorLike | ColorSequence) -> None:
        self.color = c
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_color(self, c)

    def set_facecolors(self, c: ColorLike | ColorSequence) -> None:
        self.color = c
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_facecolors(self, c)

    def set_edgecolor(self, c: ColorLike | ColorSequence) -> None:
        self.edgecolor = c

    def set_edgecolors(self, c: ColorLike | ColorSequence) -> None:
        self._edgecolors = c

    def set_alpha(self, a: float | None) -> None:
        self.alpha = None if a is None else float(a)

    def set_linewidth(self, lw: Any) -> None:
        self.linewidth = None if lw is None else float(lw)

    def set_linewidths(self, lw: float | Sequence[float] | None) -> None:
        if isinstance(lw, (int, float, np.number)):
            self.linewidth = float(lw)
        elif lw is not None:
            arr = np.asarray(lw, dtype=np.float64).ravel()
            self.linewidth = float(arr[0]) if arr.size > 0 else None
        else:
            self.linewidth = None

    @property
    def _color(self) -> str | None:
        return self.color if isinstance(self.color, str) else None

    def set_linestyle(self, ls: LineStyleLike) -> None:
        self.linestyle = None if ls is None else str(ls)

    def get_markerfacecolor(self) -> Any:
        return self.markerfacecolor

    def set_markerfacecolor(self, c: ColorLike | ColorSequence) -> None:
        self.markerfacecolor = c

    get_mfc = get_markerfacecolor
    set_mfc = set_markerfacecolor

    def get_markeredgecolor(self) -> Any:
        return self.markeredgecolor

    def set_markeredgecolor(self, c: ColorLike | ColorSequence) -> None:
        self.markeredgecolor = c

    get_mec = get_markeredgecolor
    set_mec = set_markeredgecolor

    def get_markeredgewidth(self) -> float | None:
        return self.markeredgewidth

    def set_markeredgewidth(self, ew: float | None) -> None:
        self.markeredgewidth = None if ew is None else float(ew)

    get_mew = get_markeredgewidth
    set_mew = set_markeredgewidth

    def get_drawstyle(self) -> str | None:
        return self.drawstyle

    def set_drawstyle(self, drawstyle: str | None) -> None:
        self.drawstyle = drawstyle
        if self._ax is not None and self._series_idx is not None:
            self._ax._handle.set_series_step(
                self._ax._id,
                int(self._series_idx),
                None if drawstyle is None else str(drawstyle),
            )

    get_ds = get_drawstyle
    set_ds = set_drawstyle

    def set_sizes(self, s: SizeLike) -> None:
        self._sizes = s
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_sizes(self, s)

    def set_zorder(self, z: object) -> None:
        pass

    def set_visible(self, b: bool) -> None:
        pass

    def get_visible(self) -> bool:
        return True

    def get_offsets(self) -> np.ndarray:
        return self._offsets.copy()

    def set_offsets(self, offsets: object) -> None:
        arr = np.asarray(offsets, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(
                f"offsets must be a 2D array with at least 2 columns, got shape {arr.shape}"
            )
        xy = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
        if self._ax is not None and self._series_idx is not None:
            self._ax._sync_artist_offsets(self, xy)
        else:
            self._offsets = xy.copy()

    def get_zorder(self) -> float:
        return 1.0

    def get_solid_capstyle(self) -> str:
        return "projecting"

    def get_solid_joinstyle(self) -> str:
        return "round"

    def get_dash_capstyle(self) -> str:
        return "butt"

    def get_dash_joinstyle(self) -> str:
        return "round"

    def get_xdata(self, orig: bool = True) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def get_ydata(self, orig: bool = True) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def get_data(self, orig: bool = True) -> tuple[np.ndarray, np.ndarray]:
        return (self.get_xdata(orig), self.get_ydata(orig))

    def is_dashed(self) -> bool:
        return self.linestyle in ("--", ":", "-.", "dashed", "dotted", "dashdot")

    def get_children(self) -> list[object]:
        return list(self.patches)

    def get_edgecolor(self) -> object:
        return self.edgecolor

    def get_edgecolors(self) -> np.ndarray:
        if self._edgecolors is not None:
            return np.asarray(self._edgecolors)
        if self.edgecolor is None or str(self.edgecolor).strip().lower() == "none":
            return np.empty((0, 4), dtype=np.float64)
        try:
            rgba = parse_color_rgba(str(self.edgecolor))
            return np.asarray([rgba], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return np.empty((0, 4), dtype=np.float64)

    def get_sizes(self) -> np.ndarray:
        if self._sizes is None:
            return np.asarray([36.0], dtype=np.float64)
        arr = np.asarray(self._sizes, dtype=np.float64).ravel()
        return arr if arr.size > 0 else np.asarray([36.0], dtype=np.float64)

    def get_linewidth(self) -> Any:
        val = float(self.linewidth) if self.linewidth is not None else 0.8
        if self.kind == "marker":
            return np.array([val], dtype=np.float64)
        return val

    def get_linewidths(self) -> np.ndarray:
        val = float(self.linewidth) if self.linewidth is not None else 0.8
        return np.array([val], dtype=np.float64)

    def get_linestyle(self) -> str | None:
        return self.linestyle

    def get_marker(self) -> str | None:
        return self.marker

    def get_markersize(self) -> float | None:
        return self.markersize

    def get_alpha(self) -> float | None:
        return self.alpha

    def get_hatch(self) -> str | None:
        return self.hatch

    def get_paths(self) -> list[object]:
        return list(self._paths)

    def set_path_effects(self, path_effects: Any) -> _ArtistHandle:
        self._path_effects = list(path_effects) if path_effects is not None else []
        return self

    def get_path_effects(self) -> list[object]:
        return list(self._path_effects)

    def format(self, **kwargs: Any) -> Axes:
        return self._ax.format(**kwargs)


class _ArtistList(list):
    """List of `_ArtistHandle` objects that supports unpacking, indexing, len(), and `.format(...)` chaining."""

    def __init__(
        self, ax: Axes | _AxesMixinHost, items: Sequence[_ArtistHandle] = ()
    ) -> None:
        super().__init__(items)
        self._ax = ax

    def format(self, **kwargs: Any) -> Axes:
        return self._ax.format(**kwargs)

    def set_path_effects(self, path_effects: object) -> _ArtistList:
        for item in self:
            if hasattr(item, "set_path_effects"):
                item.set_path_effects(path_effects)
        return self


class _SpineProxy:
    """Matplotlib-compatible spine proxy (`ax.spines['top']`, `'bottom'`, `'left'`, `'right'`)."""

    def __init__(
        self, ax: Axes | _AxesMixinHost, side: str, *, visible: bool = True
    ) -> None:
        self._ax = ax
        self._side = side
        self._visible = bool(visible)
        self._color: str | None = None
        self._linewidth: float | None = None
        self._position: object = None
        self._bounds: tuple[float, float] | None = None
        self._alpha: float | None = None
        self._linestyle: str | None = None
        self._zorder: float | None = None

    def set_visible(self, b: bool) -> None:
        self._visible = bool(b)
        self._ax._sync_spines_from_proxies()

    def get_visible(self) -> bool:
        return self._visible

    def set_color(self, c: ColorLike | ColorSequence) -> None:
        self._color = None if c is None else (_coerce_single_color(c) or str(c))
        if self._color is not None:
            if self._side == "bottom":
                self._ax._format_meta["spine_color_bottom"] = self._color
                self._ax._handle.format_axes(
                    self._ax._id, spine_color_bottom=self._color
                )
            elif self._side == "top":
                self._ax._format_meta["spine_color_top"] = self._color
                self._ax._handle.format_axes(self._ax._id, spine_color_top=self._color)
            elif self._side == "left":
                self._ax._format_meta["spine_color_left"] = self._color
                self._ax._handle.format_axes(self._ax._id, spine_color_left=self._color)
            elif self._side == "right":
                self._ax._format_meta["spine_color_right"] = self._color
                self._ax._handle.format_axes(
                    self._ax._id, spine_color_right=self._color
                )

    set_edgecolor = set_color

    def get_color(self) -> str | None:
        return self._color

    get_edgecolor = get_color

    def set_linewidth(self, w: float | int | None) -> None:
        self._linewidth = None if w is None else float(w)
        if self._linewidth is not None:
            if self._side == "bottom":
                self._ax._format_meta["spine_lw_bottom"] = self._linewidth
                self._ax._handle.format_axes(
                    self._ax._id, spine_lw_bottom=self._linewidth
                )
            elif self._side == "top":
                self._ax._format_meta["spine_lw_top"] = self._linewidth
                self._ax._handle.format_axes(self._ax._id, spine_lw_top=self._linewidth)
            elif self._side == "left":
                self._ax._format_meta["spine_lw_left"] = self._linewidth
                self._ax._handle.format_axes(
                    self._ax._id, spine_lw_left=self._linewidth
                )
            elif self._side == "right":
                self._ax._format_meta["spine_lw_right"] = self._linewidth
                self._ax._handle.format_axes(
                    self._ax._id, spine_lw_right=self._linewidth
                )
            else:
                self._ax._format_meta["spine_linewidth"] = self._linewidth
                self._ax._handle.format_axes(
                    self._ax._id, spine_linewidth=self._linewidth
                )

    set_lw = set_linewidth

    def get_linewidth(self) -> float | None:
        return self._linewidth

    def set_position(self, position: object) -> None:
        self._position = position
        self._ax._spine_offsets[self._side] = position
        if isinstance(position, (tuple, list)) and len(position) == 2:
            kind = str(position[0]).strip().lower()
            try:
                val = float(position[1])
            except (TypeError, ValueError):
                val = None
            if val is not None:
                if kind == "axes":
                    self._ax._handle.set_spine_offset(
                        self._ax._id,
                        self._side,
                        axes_frac=val,
                        outward_pt=None,
                    )
                    return
                if kind == "outward":
                    self._ax._handle.set_spine_offset(
                        self._ax._id,
                        self._side,
                        axes_frac=None,
                        outward_pt=val,
                    )
                    return
        if self._side in ("bottom", "top"):
            loc_str = _normalize_spine_loc_for_rust(position)
            if loc_str is not None:
                self._ax._handle.format_axes(self._ax._id, x_spine_loc=loc_str)
        else:
            loc_str = _normalize_spine_loc_for_rust(position)
            if loc_str is not None:
                self._ax._handle.format_axes(self._ax._id, y_spine_loc=loc_str)

    def set_bounds(self, low: Any = None, high: Any = None) -> None:
        if low is None:
            self._bounds = None
            return
        if (
            high is None
            and isinstance(low, (tuple, list, np.ndarray))
            and len(low) == 2
        ):
            lo, hi = float(low[0]), float(low[1])
        else:
            if high is None or isinstance(low, (tuple, list, np.ndarray)):
                raise TypeError(
                    "set_bounds expects (low, high) scalars or a 2-element sequence"
                )
            lo, hi = float(low), float(high)
        self._bounds = (lo, hi)
        if self._side in ("bottom", "top"):
            self._ax._handle.format_axes(self._ax._id, x_bounds=(lo, hi))
        else:
            self._ax._handle.format_axes(self._ax._id, y_bounds=(lo, hi))

    def get_bounds(self) -> tuple[float, float] | None:
        return self._bounds

    def set_alpha(self, alpha: float | int | None) -> None:
        self._alpha = None if alpha is None else float(alpha)

    def set_linestyle(self, ls: LineStyleLike) -> None:
        self._linestyle = None if ls is None else str(ls)

    def set_zorder(self, z: Any) -> None:
        self._zorder = None if z is None else float(z)
