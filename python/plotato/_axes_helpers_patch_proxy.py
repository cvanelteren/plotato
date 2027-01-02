"""Tick line and axes background patch proxy classes for Matplotlib compatibility."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .axes import Axes


class _TickLineProxy:
    """Lightweight Matplotlib-compatible tick line proxy returned by ``get_xticklines`` / ``get_yticklines``."""

    def __init__(
        self,
        ax: Axes,
        axis: str,
        *,
        visible: bool = True,
        index: int = 0,
    ) -> None:
        self._ax = ax
        self._axis = axis
        self._index = int(index)
        self._visible = bool(visible)
        self._color: object = None
        self._linewidth: float | None = None
        self._markersize: float | None = None
        self._marker: object = None
        self._alpha: float | None = None

    def get_visible(self) -> bool:
        attr = "_xtickline_visible" if self._axis == "x" else "_ytickline_visible"
        vis_list = getattr(self._ax, attr, None)
        if isinstance(vis_list, list) and 0 <= self._index < len(vis_list):
            return bool(vis_list[self._index])
        return self._visible

    def set_visible(self, b: bool) -> None:
        vis = bool(b)
        self._visible = vis
        is_x = self._axis == "x"
        attr = "_xtickline_visible" if is_x else "_ytickline_visible"
        len_attr = "_xticklen_pt" if is_x else "_yticklen_pt"
        saved_attr = "_xticklen_saved_pt" if is_x else "_yticklen_saved_pt"
        vis_list = getattr(self._ax, attr, None)
        if isinstance(vis_list, list) and 0 <= self._index < len(vis_list):
            vis_list[self._index] = vis
            any_visible = any(vis_list)
            self._ax._handle.set_tickline_visibility(
                self._ax._id, self._axis, [bool(v) for v in vis_list]
            )
        else:
            any_visible = vis
            self._ax._handle.set_tickline_visibility(self._ax._id, self._axis, None)
        cur_len = float(getattr(self._ax, len_attr, 4.0))
        if cur_len > 0.0:
            setattr(self._ax, saved_attr, cur_len)
        base_len = float(getattr(self._ax, saved_attr, 4.0))
        new_len = base_len if any_visible else 0.0
        setattr(self._ax, len_attr, new_len)
        if is_x:
            self._ax._handle.format_axes(self._ax._id, xtick_len_pt=new_len)
        else:
            self._ax._handle.format_axes(self._ax._id, ytick_len_pt=new_len)

    def set_color(self, color: object) -> None:
        self._color = color
        if color is not None:
            col_str = str(color)
            if self._axis == "x":
                self._ax._handle.format_axes(self._ax._id, tick_color_x=col_str)
            else:
                self._ax._handle.format_axes(self._ax._id, tick_color_y=col_str)

    def get_color(self) -> object:
        return self._color

    def set_linewidth(self, lw: float) -> None:
        self._linewidth = float(lw)
        if self._axis == "x":
            self._ax._handle.format_axes(self._ax._id, xtick_width_pt=float(lw))
        else:
            self._ax._handle.format_axes(self._ax._id, ytick_width_pt=float(lw))

    set_lw = set_linewidth

    def get_linewidth(self) -> float | None:
        return self._linewidth

    def set_markersize(self, ms: float) -> None:
        self._markersize = float(ms)
        if self._axis == "x":
            self._ax._handle.format_axes(self._ax._id, xtick_len_pt=float(ms))
        else:
            self._ax._handle.format_axes(self._ax._id, ytick_len_pt=float(ms))

    set_ms = set_markersize

    def get_markersize(self) -> float | None:
        return self._markersize

    def set_marker(self, marker: object) -> None:
        self._marker = marker

    def get_marker(self) -> object:
        return self._marker

    def set_alpha(self, alpha: float | None) -> None:
        self._alpha = None if alpha is None else float(alpha)

    def get_alpha(self) -> float | None:
        return self._alpha

    def update(self, props: Mapping[str, object]) -> None:
        for k, v in props.items():
            setter = getattr(self, f"set_{k}", None)
            if callable(setter):
                setter(v)

    def set(self, **kwargs: object) -> None:
        self.update(kwargs)


class _AxesPatchProxy:
    """Matplotlib-compatible ``Axes.patch`` background rectangle proxy."""

    def __init__(self, ax: Axes) -> None:
        self._ax = ax
        self._facecolor: str | None = getattr(ax, "_facecolor", None)
        self._edgecolor: str | None = None
        self._alpha: float | None = None
        self._visible: bool = True
        self._linewidth: float | None = None
        self._linestyle: str | None = None
        self._zorder: float | None = None

    def _sync_facecolor(self) -> None:
        from .colors import rgba_to_hex, to_rgba

        base = self._facecolor if self._facecolor is not None else self._ax._facecolor
        if not self._visible:
            self._ax.set_facecolor("none")
            return
        if isinstance(base, str) and base.strip().lower() in ("none", "transparent"):
            self._ax.set_facecolor("none")
            return
        if self._alpha is not None:
            a_val = max(0.0, min(1.0, float(self._alpha)))
            if a_val <= 0.0:
                self._ax.set_facecolor("none")
                return
            base_col = base if base is not None else "#ffffff"
            r, g, b, _ = to_rgba(base_col)
            self._ax.set_facecolor(rgba_to_hex((r, g, b, a_val), include_alpha=True))
            return
        if base is not None:
            self._ax.set_facecolor(str(base))

    def set_facecolor(self, color: Any) -> None:
        """Set the interior background fill color for this axes patch.

        Parameters
        ----------
        color : str, tuple, or None
            CSS color string, hex code, RGB(A) tuple, ``"none"`` for
            transparent, or ``None`` to reset to the theme default.
        """
        from ._axes_helpers_coercion import _coerce_single_color

        if color is None:
            self._facecolor = None
            self._ax.set_facecolor(None)  # type: ignore[arg-type]
            return
        coerced = _coerce_single_color(color)
        self._facecolor = str(coerced) if coerced is not None else str(color)
        self._sync_facecolor()

    set_fc = set_facecolor

    def get_facecolor(self) -> tuple[float, float, float, float]:
        """Return the current axes background fill color as an RGBA tuple.

        Returns
        -------
        tuple of (float, float, float, float)
            Red, green, blue, and alpha channels in ``[0.0, 1.0]``.
        """
        from .colors import to_rgba

        col = self._facecolor if self._facecolor is not None else self._ax._facecolor
        if not self._visible or (self._alpha is not None and self._alpha <= 0.0):
            return (1.0, 1.0, 1.0, 0.0)
        if col is None:
            return (1.0, 1.0, 1.0, 1.0 if self._alpha is None else float(self._alpha))
        if str(col).strip().lower() == "none":
            return (0.0, 0.0, 0.0, 0.0)
        r, g, b, a = to_rgba(col)
        eff_a = a if self._alpha is None else float(self._alpha)
        return (float(r), float(g), float(b), float(eff_a))

    get_fc = get_facecolor

    def set_alpha(self, alpha: float | None) -> None:
        """Set the opacity of the axes background patch in ``[0.0, 1.0]``.

        Parameters
        ----------
        alpha : float or None
            Opacity scalar where ``0`` makes the background transparent and
            ``1`` makes it fully opaque, or ``None`` to clear the override.
        """
        self._alpha = None if alpha is None else float(alpha)
        self._sync_facecolor()

    def get_alpha(self) -> float | None:
        """Return the configured background patch opacity.

        Returns
        -------
        float or None
            Configured alpha multiplier in ``[0.0, 1.0]``, or ``None`` if unset.
        """
        return self._alpha

    def set_visible(self, b: bool) -> None:
        """Toggle visibility of the axes background fill patch.

        Parameters
        ----------
        b : bool
            When ``False``, hides the axes background fill (equivalent to transparent).
        """
        self._visible = bool(b)
        self._sync_facecolor()

    def get_visible(self) -> bool:
        """Return whether the axes background fill patch is visible.

        Returns
        -------
        bool
            ``True`` when the background fill is drawn, ``False`` when hidden.
        """
        return self._visible

    def set_edgecolor(self, color: Any) -> None:
        """Set the stored edge color on this axes background patch proxy.

        Parameters
        ----------
        color : str, tuple, or None
            Color specification string, RGB(A) tuple, or ``None``.
        """
        from ._axes_helpers_coercion import _coerce_single_color

        self._edgecolor = (
            None if color is None else str(_coerce_single_color(color) or color)
        )

    set_ec = set_edgecolor

    def get_edgecolor(self) -> object:
        """Return the stored edge color of this axes background patch proxy.

        Returns
        -------
        str or None
            Configured edge color string, or ``None`` if unset.
        """
        return self._edgecolor

    get_ec = get_edgecolor

    def set_linewidth(self, lw: float | None) -> None:
        """Set the stored edge stroke width in points on this axes patch proxy.

        Parameters
        ----------
        lw : float or None
            Line width in points, or ``None`` to unset.
        """
        self._linewidth = None if lw is None else float(lw)

    set_lw = set_linewidth

    def get_linewidth(self) -> float | None:
        """Return the stored edge stroke width in points.

        Returns
        -------
        float or None
            Configured line width in points, or ``None`` if unset.
        """
        return self._linewidth

    get_lw = get_linewidth

    def set_linestyle(self, ls: str | None) -> None:
        """Set the stored edge dash style on this axes patch proxy.

        Parameters
        ----------
        ls : str or None
            Matplotlib line style string (e.g. ``"-"``, ``"--"``), or ``None``.
        """
        self._linestyle = None if ls is None else str(ls)

    set_ls = set_linestyle

    def get_linestyle(self) -> str | None:
        """Return the stored edge dash style on this axes patch proxy.

        Returns
        -------
        str or None
            Configured line style string, or ``None`` if unset.
        """
        return self._linestyle

    get_ls = get_linestyle

    def set_zorder(self, z: float | None) -> None:
        """Set the stored drawing z-order on this axes patch proxy.

        Parameters
        ----------
        z : float or None
            Drawing z-order hint, or ``None`` to unset.
        """
        self._zorder = None if z is None else float(z)

    def get_zorder(self) -> float | None:
        """Return the stored drawing z-order hint.

        Returns
        -------
        float or None
            Configured z-order value, or ``None`` if unset.
        """
        return self._zorder

    def update(self, props: Mapping[str, object]) -> None:
        """Apply a mapping of Matplotlib patch property names and values.

        Parameters
        ----------
        props : Mapping[str, object]
            Dictionary mapping patch setter names (e.g. ``"alpha"``,
            ``"facecolor"``) to their target values.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> ax.patch.update({"facecolor": "#f8fafc", "alpha": 0.5})
        >>> assert ax.patch.get_alpha() == 0.5
        """
        for k, v in props.items():
            setter = getattr(self, f"set_{k}", None)
            if callable(setter):
                setter(v)

    def set(self, **kwargs: object) -> None:
        """Apply Matplotlib-style keyword properties to this axes background patch.

        Parameters
        ----------
        **kwargs : object
            Keyword arguments dispatched to matching ``set_<name>()`` methods
            such as ``facecolor``, ``alpha``, or ``visible``.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> ax.patch.set(facecolor="none", alpha=0.0)
        >>> assert ax.patch.get_facecolor()[3] == 0.0
        """
        self.update(kwargs)
