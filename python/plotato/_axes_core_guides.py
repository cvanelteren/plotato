"""Guide bookkeeping, temporal ticks, recipe/display-list hooks, and Matplotlib embedding for ``Axes``."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING, cast


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
from ._typing import ColormapLike, GuidePlacement, LevelsLike, NormLike

import numpy as np

from . import data as _mp_data
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _finite_minmax,
    _unwrap_plotato_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._typing import ColorLike
    from .axes import Axes
    from .recipes import DisplayList, PlotRecipe, RecipeContext

_LOGGER = logging.getLogger("plotato")


def _axes_update_data_insets(self: Axes | _AxesMixinHost) -> None:
    """Recompute bounds_frac for any transform='data' insets when host xlim/ylim changes."""
    if not self._data_insets:
        return
    try:
        xlo, xhi = self.get_xlim()
        ylo, yhi = self.get_ylim()
        xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
        yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
        for ins_ax, (dbx, dby, dbw, dbh) in self._data_insets:
            bx = (dbx - xlo) / xspan
            by = (dby - ylo) / yspan
            bw = dbw / abs(xspan)
            bh = dbh / abs(yspan)
            bx = max(0.0, min(0.98, bx))
            by = max(0.0, min(0.98, by))
            bw = max(0.005, min(1.0 - bx, bw))
            bh = max(0.005, min(1.0 - by, bh))
            self._handle.set_inset_bounds(
                self._id,
                ins_ax._id,
                [float(bx), float(by), float(bw), float(bh)],
            )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to sync data inset bounds: %s", exc)


def _axes_maybe_add_guides(
    self: Axes | _AxesMixinHost,
    mappable: Mappable | None = None,
    *,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: dict[str, Any] | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, Any] | None = None,
) -> None:
    if colorbar is not None and colorbar is not False:
        cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
        if isinstance(colorbar, str):
            cb_kw.setdefault("loc", colorbar)
        if mappable is not None and getattr(mappable, "extend", None) is not None:
            cb_kw.setdefault("extend", mappable.extend)
        if mappable is not None and getattr(mappable, "cbar_label", None) is not None:
            cb_kw.setdefault("label", mappable.cbar_label)
        self.colorbar(mappable, **cb_kw)
    if legend is not None and legend is not False:
        leg_kw = dict(legend_kw) if legend_kw is not None else {}
        if isinstance(legend, str):
            leg_kw.setdefault("loc", legend)
        self.legend(**leg_kw)


def _axes_record_mappable(
    self: Axes | _AxesMixinHost,
    values: LevelsLike,
    cmap: ColormapLike,
    vmin: float | None,
    vmax: float | None,
    *,
    cmap_kw: dict[str, object] | None = None,
    levels: list[float] | None = None,
    norm: NormLike | None = None,
) -> Mappable:
    resolved_cmap = self._register_cmap(cmap, cmap_kw=cmap_kw)
    dmin, dmax = _finite_minmax(values)
    rmin = float(vmin) if vmin is not None else dmin
    rmax = float(vmax) if vmax is not None else dmax
    mappable = Mappable(resolved_cmap, rmin, rmax, self._id, levels=levels, norm=norm)
    self._last_mappable = mappable
    return mappable


def _axes_record_color_norm_kind(
    self: Axes | _AxesMixinHost, norm_spec: object
) -> None:
    if isinstance(norm_spec, Mapping):
        raw_kind = norm_spec.get("kind")
        if isinstance(raw_kind, str) and raw_kind:
            self._color_norm_kind = raw_kind.strip().lower()
            return
    raw_attr = getattr(norm_spec, "kind", None)
    if isinstance(raw_attr, str) and raw_attr:
        self._color_norm_kind = raw_attr.strip().lower()
    elif isinstance(norm_spec, str) and norm_spec.strip():
        self._color_norm_kind = norm_spec.strip().lower()


def _axes_apply_norm_and_bounds(
    self: Axes | _AxesMixinHost,
    norm: NormLike,
    vmin: float | None,
    vmax: float | None,
) -> tuple[float | None, float | None]:
    if norm is not None:
        resolved_norm = _unwrap_plotato_spec(norm)
        self._handle.format_axes(self._id, color_norm=resolved_norm)
        self._record_color_norm_kind(resolved_norm)
        if vmin is None:
            norm_vmin = getattr(norm, "vmin", None)
            if norm_vmin is not None:
                vmin = float(norm_vmin)
        if vmax is None:
            norm_vmax = getattr(norm, "vmax", None)
            if norm_vmax is not None:
                vmax = float(norm_vmax)
    return vmin, vmax


def _axes_apply_auto_axis_types(
    self: Axes | _AxesMixinHost,
    x_labels: list[str] | None,
    y_labels: list[str] | None,
    x_dt: bool,
    y_dt: bool,
) -> None:
    kwargs = {}
    if x_labels:
        kwargs["xticks"] = list(range(len(x_labels)))
        kwargs["xticklabels"] = x_labels
    if y_labels:
        kwargs["yticks"] = list(range(len(y_labels)))
        kwargs["yticklabels"] = y_labels
    if x_dt:
        self._is_datetime_x = True
        kwargs["xscale"] = "datetime"
    if y_dt:
        self._is_datetime_y = True
        kwargs["yscale"] = "datetime"
    if kwargs:
        self._handle.format_axes(self._id, **kwargs)


def _axes_apply_temporal_x_ticks(
    self: Axes | _AxesMixinHost, raw_x: Any, x_num: np.ndarray, is_std_dt: bool
) -> None:
    """Compute clean calendar tick labels & auto-rotation for `cftime` and `datetime` X arrays."""
    if raw_x is None or isinstance(raw_x, str):
        return
    if not is_std_dt and type(raw_x) is np.ndarray and raw_x.dtype.kind in "fiu":
        return
    is_cf = bool(getattr(_mp_data, "is_cftime_array", lambda _: False)(raw_x))
    is_dt = bool(is_std_dt) or bool(
        getattr(_mp_data, "is_datetime_array", lambda _: False)(raw_x)
    )
    if not (is_cf or is_dt):
        return
    from . import tickers as _mp_tickers

    no_margin = (
        not self._user_xlim
        and "xmargin" not in self._format_meta
        and "margin_x" not in self._format_meta
    )
    if is_dt:
        self._is_datetime_x = True
        if not is_cf:
            if no_margin:
                self._handle.format_axes(self._id, xscale="datetime", margin_x=0.0)
            else:
                self._handle.format_axes(self._id, xscale="datetime")
            return

    explicit_fmt: str | None = None
    if self._xaxis_proxy is not None:
        cand = getattr(
            getattr(self._xaxis_proxy, "_major_formatter", None), "fmt", None
        )
        if isinstance(cand, str) and cand:
            explicit_fmt = cand

    tick_pos: list[float] = []
    tick_lbls: list[str] = []
    rec_rot = 0.0
    compute_fn: Any = getattr(_mp_tickers, "compute_datetime_axis_ticks", None)
    if callable(compute_fn):
        try:
            computed: Any = compute_fn(raw_x, x_num, fmt=explicit_fmt)
            tick_pos, tick_lbls, rec_rot = computed
        except (
            AttributeError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug("Failed to compute temporal ticks: %s", exc)
            tick_pos, tick_lbls, rec_rot = [], [], 0.0

    if not tick_pos or not tick_lbls:
        x_arr, raw_arr = (
            np.asarray(x_num, dtype=np.float64).ravel(),
            np.asarray(raw_x).ravel(),
        )
        if x_arr.size > 0 and raw_arr.size == x_arr.size:
            for i in np.unique(
                np.linspace(0, x_arr.size - 1, min(6, x_arr.size), dtype=int)
            ):
                val_i = float(x_arr[i])
                if not math.isfinite(val_i):
                    continue
                obj: Any = raw_arr[i]
                tick_pos.append(val_i)
                tick_lbls.append(
                    obj.strftime(explicit_fmt or "%Y-%m-%d")
                    if hasattr(obj, "strftime")
                    else str(obj)[:10]
                )
            if len(tick_lbls) * max((len(s) for s in tick_lbls), default=0) >= 28:
                rec_rot = 45.0

    if not tick_pos or not tick_lbls:
        return

    dt_fmt_kw: dict[str, Any] = {"xticks": tick_pos, "xticklabels": tick_lbls}
    if is_dt:
        dt_fmt_kw["xscale"] = "datetime"
    if (
        "xrotation" not in self._format_meta
        and "tick_rotation_x" not in self._format_meta
    ):
        max_len = max((len(s) for s in tick_lbls), default=0)
        if rec_rot > 0.0:
            dt_fmt_kw["tick_rotation_x"] = float(rec_rot)
        elif len(tick_lbls) >= 2 and len(tick_lbls) * max_len >= 28:
            dt_fmt_kw["tick_rotation_x"] = 45.0
    if no_margin:
        dt_fmt_kw["margin_x"] = 0.0

    self._format_meta["xticklabels"] = list(tick_lbls)
    self._handle.format_axes(self._id, **dt_fmt_kw)


def _axes_matplotlib_axes(
    self: Axes | _AxesMixinHost,
    *,
    projection: object = None,
    dpi: float | None = None,
    apply_theme: bool = True,
    rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    box: str = "plot",
    transparent: bool = True,
    keep_frame: bool = False,
    alpha: float = 1.0,
    **mpl_axes_kwargs: object,
) -> object:
    """Context manager yielding a Matplotlib, Cartopy, or WCS ``Axes`` embedded into this slot.

    Parameters
    ----------
    projection, dpi, apply_theme, rect, box, transparent, keep_frame, alpha, **mpl_axes_kwargs : Any
        Matplotlib ``add_axes`` projection, rasterization DPI, theme sync, normalized
        canvas rect, target slot box (``"plot"``/``"outer"``), transparency, frame
        preservation, compositing opacity, and extra ``add_axes`` kwargs.

    Returns
    -------
    ContextManager[matplotlib.axes.Axes]
        Context manager yielding a live Matplotlib ``Axes`` composited on exit.
    """
    from .external import matplotlib_axes_context

    return matplotlib_axes_context(
        cast("Axes", self),
        projection=projection,
        dpi=dpi,
        apply_theme=apply_theme,
        rect=rect,
        box=box,
        transparent=transparent,
        keep_frame=keep_frame,
        alpha=alpha,
        **mpl_axes_kwargs,
    )


def _axes_add_display_list(
    self: Axes | _AxesMixinHost,
    display_list: DisplayList,
    *,
    label: str | None = None,
    legend_color: ColorLike | None = None,
    zorder: int | None = None,
) -> _ArtistHandle:
    """Attach a backend-agnostic :class:`DisplayList` to this axes.

    Parameters
    ----------
    display_list : DisplayList
        Validated 2D paint display list.
    label, legend_color, zorder : Any, optional
        Optional legend label, swatch color, and drawing z-order.

    Returns
    -------
    _ArtistHandle
        Artist handle referencing the attached display list series.

    Examples
    --------
    >>> import plotato as plt
    >>> dl = plt.DisplayList().circle(2.5, 2.5, 1.2, facecolor="#2563eb", edgecolor="#111827")
    >>> fig, ax = plt.subplots()
    >>> assert ax.add_display_list(dl, label="Disc", legend_color="#2563eb").label == "Disc"
    """
    from .recipes import _axes_add_display_list

    return _axes_add_display_list(
        cast("Axes", self),
        display_list,
        label=label,
        legend_color=legend_color,
        zorder=zorder,
    )


def _axes_add_recipe(
    self: Axes | _AxesMixinHost,
    recipe: PlotRecipe | Callable[[RecipeContext], DisplayList],
    *,
    label: str | None = None,
    legend_color: ColorLike | None = None,
    zorder: int | None = None,
) -> _ArtistHandle:
    """Emit a :class:`PlotRecipe` (or callable ``ctx -> DisplayList``) onto this axes.

    Parameters
    ----------
    recipe : PlotRecipe or callable
        Object implementing ``emit(ctx) -> DisplayList`` or callable ``ctx -> DisplayList``.
    label, legend_color, zorder : Any, optional
        Optional overrides for legend label, swatch color, and z-order.

    Returns
    -------
    _ArtistHandle
        Artist handle referencing the emitted display list series.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> _ = ax.add_recipe(lambda ctx: plt.DisplayList().rect(0.5, 0.5, 4.0, 2.5, facecolor=ctx.cycle_color()), label="Box")
    >>> assert "<svg" in fig.to_svg()
    """
    from .recipes import _axes_add_recipe

    return _axes_add_recipe(
        cast("Axes", self),
        recipe,
        label=label,
        legend_color=legend_color,
        zorder=zorder,
    )


def _axes_plot_recipe(
    self: Axes | _AxesMixinHost, name: str, *args: object, **kwargs: object
) -> _ArtistHandle:
    """Invoke a registered named plot recipe by name (with lazy plugin discovery).

    Parameters
    ----------
    name : str
        Registered recipe name from :func:`plotato.register_recipe` or ``plotato.plugins``.
    *args, **kwargs : object
        Arguments forwarded to the registered recipe class or factory.

    Returns
    -------
    _ArtistHandle
        Artist handle referencing the rendered display list series.

    Examples
    --------
    >>> import plotato as plt
    >>> plt.register_recipe("demo_marker_box", lambda w=2.0: plt.DisplayList().rect(1.0, 1.0, w, 1.5, facecolor="#2563eb"), overwrite=True)
    >>> fig, ax = plt.subplots()
    >>> _ = ax.plot_recipe("demo_marker_box", w=3.0)
    >>> _ = plt.unregister_recipe("demo_marker_box")
    """
    from .recipes import _axes_plot_recipe

    return _axes_plot_recipe(cast("Axes", self), name, *args, **kwargs)


def _axes_embed_matplotlib(
    self: Axes | _AxesMixinHost,
    source: Any,
    *,
    dpi: float | None = None,
    box: str = "plot",
    transparent: bool = True,
    keep_frame: bool = False,
    alpha: float = 1.0,
) -> Axes:
    """Embed an existing Matplotlib ``Figure``, ``Axes``, or lazy builder ``fn(mpl_fig)`` into this slot.

    Parameters
    ----------
    source : matplotlib.figure.Figure, matplotlib.axes.Axes, or callable
        Pre-built Matplotlib figure/axes or callable ``fn(mpl_fig)``.
    dpi, box, transparent, keep_frame, alpha : Any
        Rasterization DPI, target slot box (``"plot"``/``"outer"``), transparent
        background flag, native frame preservation flag, and compositing opacity.

    Returns
    -------
    Axes
        ``self`` for method chaining.
    """
    from .external import embed_matplotlib

    return embed_matplotlib(
        cast("Axes", self),
        source,
        dpi=dpi,
        box=box,
        transparent=transparent,
        keep_frame=keep_frame,
        alpha=alpha,
    )
