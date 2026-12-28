"""Backend-agnostic 2D ``DisplayList`` paint IR and ``PlotRecipe`` protocol for Plotato.

Examples
--------
>>> import plotato as plt
>>> dl = plt.DisplayList().rect(0.5, 0.5, 3.0, 2.0, facecolor="#2563eb")
>>> fig, ax = plt.subplots()
>>> _ = ax.add_display_list(dl, label="Band")
>>> assert "<svg" in fig.to_svg()
"""

from __future__ import annotations

import inspect
import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Protocol,
    TypeGuard,
    runtime_checkable,
)

from ._bridge import axes_bridge
from ._display_list import DisplayList
from ._typing import ColorLike

if TYPE_CHECKING:
    from ._axes_helpers_artists import _ArtistHandle
    from .axes import Axes


_CAP_MAP = {
    "butt": "Butt",
    "round": "Round",
    "square": "Square",
    "projecting": "Square",
}
_JOIN_MAP = {"miter": "Miter", "round": "Round", "bevel": "Bevel"}
_HA_MAP = {
    "left": "Left",
    "l": "Left",
    "center": "Center",
    "centre": "Center",
    "c": "Center",
    "right": "Right",
    "r": "Right",
}
_VA_MAP = {
    "center": "Center",
    "centre": "Center",
    "c": "Center",
    "middle": "Center",
    "top": "Top",
    "t": "Top",
    "bottom": "Bottom",
    "b": "Bottom",
    "baseline": "Baseline",
}
_HATCH_MAP = {
    alias: canon
    for canon, aliases in (
        ("None", ("", "none")),
        ("Slash", ("/", "//", "slash")),
        ("BackSlash", ("\\", "\\\\", "backslash")),
        ("Cross", ("x", "xx", "cross")),
        ("Plus", ("+", "++", "plus")),
        ("Horizontal", ("-", "--", "horizontal")),
        ("Vertical", ("|", "||", "vertical")),
        ("Dots", (".", "o", "dots")),
    )
    for alias in aliases
}


def _color_dict(color: ColorLike) -> dict[str, float]:
    from .colors import to_rgba

    r, g, b, a = to_rgba(color)
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}


@dataclass(frozen=True)
class CoordSpace:
    """Coordinate frame matching Rust ``plotato_core::CoordSpace``.

    Parameters
    ----------
    kind : {'data', 'axes_fraction', 'points_offset'}
        Coordinate space variant.
    x, y : float, default 0.0
        Data-space anchor when ``kind == 'points_offset'``.

    Examples
    --------
    >>> import plotato as plt
    >>> anchor = plt.CoordSpace.points_offset(4.5, 2.2)
    >>> payload = anchor.to_dict()
    >>> assert payload["PointsOffsetFromData"]["x"] == 4.5
    """

    kind: Literal["data", "axes_fraction", "points_offset"]
    x: float = 0.0
    y: float = 0.0
    DATA: ClassVar[CoordSpace]
    AXES_FRACTION: ClassVar[CoordSpace]

    @classmethod
    def points_offset(cls, x: float, y: float) -> CoordSpace:
        """Create a point-offset frame anchored at data coordinate ``(x, y)``.

        Parameters
        ----------
        x, y : float
            Finite data-space anchor coordinates.

        Returns
        -------
        CoordSpace
            Point-offset coordinate frame.
        """
        xf, yf = float(x), float(y)
        if not (math.isfinite(xf) and math.isfinite(yf)):
            raise ValueError("CoordSpace.points_offset anchor (x, y) must be finite")
        return cls("points_offset", xf, yf)

    def to_dict(self) -> str | dict[str, dict[str, float]]:
        """Serialize to Plotato's Rust serde JSON form.

        Returns
        -------
        str or dict
            ``"Data"``, ``"AxesFraction"``, or ``{"PointsOffsetFromData": {"x": ..., "y": ...}}``.
        """
        if self.kind == "data":
            return "Data"
        if self.kind == "axes_fraction":
            return "AxesFraction"
        return {"PointsOffsetFromData": {"x": self.x, "y": self.y}}


CoordSpace.DATA = CoordSpace("data")
CoordSpace.AXES_FRACTION = CoordSpace("axes_fraction")


@dataclass(frozen=True)
class StrokeStyle:
    """Vector stroke style for :class:`DisplayList` primitives.

    Parameters
    ----------
    color : ColorLike, default '#22252A'
        Stroke color.
    width_pt, alpha : float, default 1.0
        Stroke width in points and opacity in ``[0, 1]``.
    dashes : sequence of float, default ()
        Dash-gap lengths in points.
    cap, join : str, default 'butt' / 'miter'
        Stroke endpoint cap and corner join style.

    Examples
    --------
    >>> import plotato as plt
    >>> style = plt.StrokeStyle("#1d4ed8", width_pt=1.5, dashes=(4.0, 2.0))
    >>> payload = style.to_dict()
    >>> assert payload["width_pt"] == 1.5
    """

    color: ColorLike = "#22252A"
    width_pt: float = 1.0
    dashes: Sequence[float] = ()
    alpha: float = 1.0
    cap: Literal["butt", "round", "square"] = "butt"
    join: Literal["miter", "round", "bevel"] = "miter"

    def to_dict(self) -> dict[str, object]:
        """Serialize to Plotato's Rust ``StrokeStyle`` JSON dict.

        Returns
        -------
        dict of str to object
            JSON-serializable stroke payload.
        """
        ck, jk = str(self.cap).strip().lower(), str(self.join).strip().lower()
        if ck not in _CAP_MAP or jk not in _JOIN_MAP:
            raise ValueError(f"Unknown stroke cap/join ({self.cap!r}, {self.join!r})")
        return {
            "color": _color_dict(self.color),
            "width_pt": float(self.width_pt),
            "dashes_pt": [float(d) for d in self.dashes],
            "alpha": float(self.alpha),
            "cap": _CAP_MAP[ck],
            "join": _JOIN_MAP[jk],
        }


@dataclass(frozen=True)
class FillStyle:
    """Interior fill style for closed :class:`DisplayList` primitives.

    Parameters
    ----------
    color : ColorLike, default '#2b5b84'
        Fill color.
    alpha : float, default 1.0
        Opacity in ``[0, 1]``.
    hatch : str or None, optional
        Optional hatch symbol (``"/"``, ``"\\\\"``, ``"x"``, ``"+"``, ``"-"``, ``"|"``, ``"."``).

    Examples
    --------
    >>> import plotato as plt
    >>> fill = plt.FillStyle("#0ea5e9", alpha=0.6, hatch="/")
    >>> payload = fill.to_dict()
    >>> assert payload["hatch"] == "Slash"
    """

    color: ColorLike = "#2b5b84"
    alpha: float = 1.0
    hatch: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize to Plotato's Rust ``FillStyle`` JSON dict.

        Returns
        -------
        dict of str to object
            JSON-serializable fill payload.
        """
        h_val: str | None = None
        if self.hatch is not None:
            key = str(self.hatch).strip().lower()
            if key not in _HATCH_MAP:
                raise ValueError(f"Unknown hatch pattern {self.hatch!r}")
            h_val = None if _HATCH_MAP[key] == "None" else _HATCH_MAP[key]
        return {
            "color": _color_dict(self.color),
            "alpha": float(self.alpha),
            "hatch": h_val,
        }


@dataclass(frozen=True)
class TextStyle:
    """Typography and alignment style for :meth:`DisplayList.text`.

    Parameters
    ----------
    font_size_pt, rotation_deg, alpha : float
        Font size in points, CCW rotation degrees, and opacity in ``[0, 1]``.
    color : ColorLike, default '#22252A'
        Text color.
    bold, italic : bool, default False
        Weight and slant flags.
    ha, va : str, default 'center'
        Horizontal and vertical alignments.

    Examples
    --------
    >>> import plotato as plt
    >>> ts = plt.TextStyle(9.5, color="#111827", bold=True, ha="left")
    >>> payload = ts.to_dict()
    >>> assert payload["ha"] == "Left"
    """

    font_size_pt: float = 8.0
    color: ColorLike = "#22252A"
    bold: bool = False
    italic: bool = False
    ha: Literal["left", "center", "right"] = "center"
    va: Literal["center", "top", "bottom", "baseline"] = "center"
    rotation_deg: float = 0.0
    alpha: float = 1.0

    def to_dict(self) -> dict[str, object]:
        """Serialize to Plotato's Rust ``TextStyle`` JSON dict.

        Returns
        -------
        dict of str to object
            JSON-serializable text style payload.
        """
        hk, vk = str(self.ha).strip().lower(), str(self.va).strip().lower()
        if hk not in _HA_MAP or vk not in _VA_MAP:
            raise ValueError(f"Unknown text alignment ({self.ha!r}, {self.va!r})")
        return {
            "font_size_pt": float(self.font_size_pt),
            "color": _color_dict(self.color),
            "bold": bool(self.bold),
            "italic": bool(self.italic),
            "ha": _HA_MAP[hk],
            "va": _VA_MAP[vk],
            "rotation_deg": float(self.rotation_deg),
            "alpha": float(self.alpha),
        }


@dataclass(frozen=True)
class DisplayRect:
    """Axis-aligned rectangle in a :class:`CoordSpace`.

    Parameters
    ----------
    x, y, width, height : float
        Origin ``(x, y)`` and dimensions ``(width, height)``.

    Examples
    --------
    >>> import plotato as plt
    >>> rect = plt.DisplayRect.unit()
    >>> payload = rect.to_dict()
    >>> assert rect.is_finite() and payload["width"] == 1.0
    """

    x: float
    y: float
    width: float
    height: float

    @classmethod
    def unit(cls) -> DisplayRect:
        """Return the unit ``[0, 1] x [0, 1]`` rectangle.

        Returns
        -------
        DisplayRect
            Unit rectangle.
        """
        return cls(0.0, 0.0, 1.0, 1.0)

    def is_finite(self) -> bool:
        """Return ``True`` when all four coordinates are finite numbers.

        Returns
        -------
        bool
            Finiteness check result.
        """
        return all(math.isfinite(v) for v in (self.x, self.y, self.width, self.height))

    def to_dict(self) -> dict[str, float]:
        """Serialize to a dictionary with keys ``x``, ``y``, ``width``, ``height``.

        Returns
        -------
        dict of str to float
            Rectangle dictionary.
        """
        return {
            "x": float(self.x),
            "y": float(self.y),
            "width": float(self.width),
            "height": float(self.height),
        }


@dataclass(frozen=True)
class RecipeContext:
    """Read-only context passed to :meth:`PlotRecipe.emit`.

    Parameters
    ----------
    axes_id, series_index, theme, xlim, ylim, _cycle_colors : Any
        Target axes identifier, series slot index, theme name, optional limits, and cycle colors.

    Examples
    --------
    >>> import plotato as plt
    >>> ctx = plt.RecipeContext(0, 0, "default", _cycle_colors=("#2563eb", "#dc2626"))
    >>> accent = ctx.cycle_color(1)
    >>> assert accent == "#dc2626"
    """

    axes_id: int
    series_index: int
    theme: str
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    _cycle_colors: tuple[str, ...] = ()

    def cycle_color(self, offset: int = 0) -> str:
        """Return a hex color from the active theme cycle offset from ``series_index``.

        Parameters
        ----------
        offset : int, default 0
            Cycle step added to ``self.series_index``.

        Returns
        -------
        str
            Hex color string.
        """
        if not self._cycle_colors:
            return "#2b5b84"
        idx = (self.series_index + int(offset)) % len(self._cycle_colors)
        return self._cycle_colors[idx]


@runtime_checkable
class PlotRecipe(Protocol):
    """Structural protocol for backend-agnostic custom Plotato plot recipes.

    Examples
    --------
    >>> import plotato as plt
    >>> class TargetBox:
    ...     label = "Target"
    ...     def emit(self, ctx: plt.RecipeContext) -> plt.DisplayList:
    ...         return plt.DisplayList().rect(1.0, 1.0, 3.0, 2.0, facecolor=ctx.cycle_color())
    >>> fig, ax = plt.subplots()
    >>> _ = ax.add_recipe(TargetBox())
    >>> assert "<svg" in fig.to_svg()
    """

    def emit(self, ctx: RecipeContext) -> DisplayList:
        """Emit a :class:`DisplayList` for ``ctx``.

        Parameters
        ----------
        ctx : RecipeContext
            Read-only axes and theme context.

        Returns
        -------
        DisplayList
            Backend-agnostic 2D paint display list.
        """
        ...


class BasePlotRecipe:
    """Convenience base class for custom :class:`PlotRecipe` implementations.

    Examples
    --------
    >>> import plotato as plt
    >>> class ThresholdBand(plt.BasePlotRecipe):
    ...     label = "Safe Band"
    ...     def emit(self, ctx: plt.RecipeContext) -> plt.DisplayList:
    ...         return plt.DisplayList().rect(0.0, 1.5, 10.0, 2.0, facecolor=ctx.cycle_color(), alpha=0.35)
    >>> fig, ax = plt.subplots()
    >>> _ = ax.add_recipe(ThresholdBand())
    >>> assert "<svg" in fig.to_svg()
    """

    label: str | None = None
    zorder: int | None = None

    def legend_color(self, ctx: RecipeContext) -> ColorLike | None:
        """Return an optional legend swatch color for this recipe.

        Parameters
        ----------
        ctx : RecipeContext
            Read-only axes and color cycle context.

        Returns
        -------
        ColorLike or None
            Legend color or ``None``.
        """
        return None

    def emit(self, ctx: RecipeContext) -> DisplayList:
        """Emit a :class:`DisplayList` for this recipe (override in subclasses).

        Parameters
        ----------
        ctx : RecipeContext
            Read-only axes and theme context.

        Returns
        -------
        DisplayList
            2D paint display list.
        """
        raise NotImplementedError(
            "Subclasses of BasePlotRecipe must implement emit(ctx)"
        )


def _build_recipe_context(ax: Axes) -> RecipeContext:
    bridge = axes_bridge(ax)
    meta = getattr(ax, "_format_meta", {})
    xr, yr = meta.get("xlim"), meta.get("ylim")
    xlim = (float(xr[0]), float(xr[1])) if xr is not None else None
    ylim = (float(yr[0]), float(yr[1])) if yr is not None else None
    theme = str(getattr(getattr(ax, "_figure", None), "_theme", "default") or "default")
    try:
        from .colors import Cycle
        from .rc import rc

        cycle = tuple(Cycle(rc.get("axes.prop_cycle", "colorblind")).to_list())
    except (ImportError, KeyError, ValueError, TypeError):
        cycle = (str(bridge.call_axes("next_cycle_color")),)
    return RecipeContext(
        ax._id, int(bridge.call_axes("axes_series_count")), theme, xlim, ylim, cycle
    )


def _is_recipe_instance(obj: object) -> TypeGuard[PlotRecipe]:
    return not isinstance(obj, type) and isinstance(obj, PlotRecipe)


def _coerce_zorder(zorder: object) -> int | None:
    if zorder is None:
        return None
    if isinstance(zorder, bool):
        raise TypeError("zorder must be a finite real number, not bool")
    if isinstance(zorder, numbers.Integral):
        return int(zorder)
    if isinstance(zorder, numbers.Real):
        zf = float(zorder)
        if not math.isfinite(zf):
            raise ValueError(f"zorder must be finite, got {zorder!r}")
        return int(zf)
    raise TypeError(f"zorder must be a finite real number, got {type(zorder).__name__}")


def _axes_add_display_list(
    ax: Axes,
    display_list: DisplayList,
    *,
    label: str | None = None,
    legend_color: ColorLike | None = None,
    zorder: int | float | None = None,
) -> _ArtistHandle:
    from ._axes_helpers_artists import _ArtistHandle
    from .colors import rgba_to_hex, to_rgba

    if not isinstance(display_list, DisplayList):
        raise TypeError(
            f"add_display_list expects DisplayList, got {type(display_list).__name__}"
        )
    col = (
        rgba_to_hex(to_rgba(legend_color), include_alpha=True)
        if legend_color is not None
        else None
    )
    zord_i = _coerce_zorder(zorder)
    bridge = axes_bridge(ax)
    if display_list._fast_raster is not None:
        dr, arr, sp, alpha, interp = display_list._fast_raster
        display_list.validate()
        idx = bridge.call_axes(
            "add_display_list_raster",
            dr.x,
            dr.y,
            dr.width,
            dr.height,
            arr,
            space=sp.kind,
            anchor_x=sp.x,
            anchor_y=sp.y,
            alpha=alpha,
            interpolation=interp,
            label=label,
            legend_color=col,
            zorder=zord_i,
        )
    else:
        idx = bridge.call_axes(
            "add_display_list_json",
            display_list.to_json(),
            label=label,
            legend_color=col,
            zorder=zord_i,
        )
    return _ArtistHandle(
        ax,  # type: ignore[arg-type]
        kind="patch",
        label=label,
        color=col,
        series_idx=int(idx),
    )


def _axes_add_recipe(
    ax: Axes,
    recipe: PlotRecipe | type[PlotRecipe] | Callable[[RecipeContext], DisplayList],
    *,
    label: str | None = None,
    legend_color: ColorLike | None = None,
    zorder: int | float | None = None,
) -> _ArtistHandle:
    ctx = _build_recipe_context(ax)
    target: PlotRecipe | Callable[[RecipeContext], DisplayList] = (
        recipe() if isinstance(recipe, type) else recipe
    )
    if _is_recipe_instance(target):
        dl = target.emit(ctx)
        lbl = label if label is not None else getattr(target, "label", None)
        lc: Any = getattr(target, "legend_color", None)
        raw_col: Any = lc(ctx) if callable(lc) else lc
        col: ColorLike | None = legend_color if legend_color is not None else raw_col
        zord = zorder if zorder is not None else getattr(target, "zorder", None)
    elif callable(target):
        dl, lbl, col, zord = target(ctx), label, legend_color, zorder
    else:
        raise TypeError(
            f"add_recipe expects PlotRecipe or callable, got {type(recipe).__name__}"
        )
    return _axes_add_display_list(
        ax,
        dl,
        label=str(lbl) if lbl is not None else None,
        legend_color=col,
        zorder=_coerce_zorder(zord),
    )


def _axes_plot_recipe(
    ax: Axes,
    name: str,
    *args: object,
    **kwargs: object,
) -> _ArtistHandle:
    from .plugins import _format_plugin_load_errors, _resolve_recipe, list_plugins

    entry = _resolve_recipe(name)
    if entry is None:
        hint = _format_plugin_load_errors()
        raise ValueError(
            f"Unknown plot recipe {name!r}. Registered recipes: {list_plugins()['recipes']}{hint}"
        )
    lbl_s = str(lbl) if (lbl := kwargs.pop("label", None)) is not None else None
    col: Any = kwargs.pop("legend_color", None)
    zord_i = _coerce_zorder(kwargs.pop("zorder", None))
    if isinstance(entry, type):
        produced: object = entry(*args, **kwargs)
    elif _is_recipe_instance(entry) and not args and not kwargs:
        produced = entry
    elif callable(entry):
        if not args and not kwargs:
            req = [
                p
                for p in inspect.signature(entry).parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(req) == 1:
                return _axes_add_recipe(
                    ax,
                    entry,  # type: ignore[arg-type]
                    label=lbl_s,
                    legend_color=col,
                    zorder=zord_i,
                )
        produced = entry(*args, **kwargs)
    else:
        raise TypeError(
            f"Registered recipe {name!r} is neither a PlotRecipe nor callable"
        )
    if isinstance(produced, DisplayList):
        return _axes_add_display_list(
            ax, produced, label=lbl_s, legend_color=col, zorder=zord_i
        )
    if _is_recipe_instance(produced) or callable(produced):
        return _axes_add_recipe(
            ax,
            produced,  # type: ignore[arg-type]
            label=lbl_s,
            legend_color=col,
            zorder=zord_i,
        )
    raise TypeError(
        f"Recipe factory {name!r} returned unsupported type {type(produced).__name__}"
    )


__all__ = [
    "BasePlotRecipe",
    "CoordSpace",
    "DisplayList",
    "DisplayRect",
    "FillStyle",
    "PlotRecipe",
    "RecipeContext",
    "StrokeStyle",
    "TextStyle",
]
