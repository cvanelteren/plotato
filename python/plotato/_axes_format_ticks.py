"""Tick/ticklabel setters, facecolor, margins, and `tick_params` methods."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ._axes_helpers import _coerce_fontsize_pt, _TextProxy
from ._typing import ArrayLike

if TYPE_CHECKING:
    from .axes import Axes


def _coerce_single_color(val: object) -> str | None:
    """Resolve ``_coerce_single_color`` via the ``_axes_format`` facade so monkeypatching works."""
    return sys.modules[f"{__package__}._axes_format"]._coerce_single_color(val)


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesFormatTicksMixin(_MixinBase):
    """Tick/ticklabel setters, facecolor, margins, and `tick_params` methods."""

    def set_xticks(
        self, ticks: ArrayLike | None, labels: Sequence[str] | None = None
    ) -> Axes:
        """Set explicit major tick locations (and optional labels) on the x-axis.

        Parameters
        ----------
        ticks : sequence of float or None
            Monotonic sequence of numeric x-axis tick locations, or ``None`` to restore
            automatic tick placement.
        labels : sequence of str, optional
            Explicit tick label strings aligned element-wise with ``ticks``.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        tick_list = (
            [float(t) for t in np.asarray(ticks, dtype=np.float64).ravel()]
            if ticks is not None
            else None
        )
        lbl_list = [str(s) for s in labels] if labels is not None else None
        self._reset_tick_visibility("x")
        self._handle.set_tickline_visibility(self._id, "x", None)
        self._handle.set_ticklabel_visibility(self._id, "x", None)
        if tick_list is not None:
            self._format_meta["xticks"] = tick_list
            if lbl_list is not None:
                self._format_meta["xticklabels"] = lbl_list
            self._handle.format_axes(
                self._id,
                xticks=tick_list,
                xticklabels=lbl_list,
            )
        else:
            self._format_meta.pop("xticks", None)
            self._format_meta.pop("xticklabels", None)
            self._format_meta.pop("xlocator", None)
            self._handle.reset_axes_ticks(self._id, reset_x=True)
            if lbl_list is not None:
                self._format_meta["xticklabels"] = lbl_list
                self._handle.format_axes(self._id, xticklabels=lbl_list)
        grp_x = getattr(self, "_sharex_group", None)
        if grp_x and not getattr(self, "_syncing_shared_x", False):
            self._syncing_shared_x = True
            try:
                for peer in grp_x:
                    if peer is not self and not getattr(
                        peer, "_syncing_shared_x", False
                    ):
                        peer._syncing_shared_x = True
                        try:
                            peer.set_xticks(tick_list, labels=lbl_list)
                        finally:
                            peer._syncing_shared_x = False
            finally:
                self._syncing_shared_x = False
        return cast("Axes", self)

    def set_yticks(
        self, ticks: ArrayLike | None, labels: Sequence[str] | None = None
    ) -> Axes:
        """Set explicit major tick locations (and optional labels) on the y-axis.

        Parameters
        ----------
        ticks : sequence of float or None
            Monotonic sequence of numeric y-axis tick locations, or ``None`` to restore
            automatic tick placement.
        labels : sequence of str, optional
            Explicit tick label strings aligned element-wise with ``ticks``.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        tick_list = (
            [float(t) for t in np.asarray(ticks, dtype=np.float64).ravel()]
            if ticks is not None
            else None
        )
        lbl_list = [str(s) for s in labels] if labels is not None else None
        self._reset_tick_visibility("y")
        self._handle.set_tickline_visibility(self._id, "y", None)
        self._handle.set_ticklabel_visibility(self._id, "y", None)
        if tick_list is not None:
            self._format_meta["yticks"] = tick_list
            if lbl_list is not None:
                self._format_meta["yticklabels"] = lbl_list
            self._handle.format_axes(
                self._id,
                yticks=tick_list,
                yticklabels=lbl_list,
            )
        else:
            self._format_meta.pop("yticks", None)
            self._format_meta.pop("yticklabels", None)
            self._format_meta.pop("ylocator", None)
            self._handle.reset_axes_ticks(self._id, reset_y=True)
            if lbl_list is not None:
                self._format_meta["yticklabels"] = lbl_list
                self._handle.format_axes(self._id, yticklabels=lbl_list)
        grp_y = getattr(self, "_sharey_group", None)
        if grp_y and not getattr(self, "_syncing_shared_y", False):
            self._syncing_shared_y = True
            try:
                for peer in grp_y:
                    if peer is not self and not getattr(
                        peer, "_syncing_shared_y", False
                    ):
                        peer._syncing_shared_y = True
                        try:
                            peer.set_yticks(tick_list, labels=lbl_list)
                        finally:
                            peer._syncing_shared_y = False
            finally:
                self._syncing_shared_y = False
        return cast("Axes", self)

    def set_xticklabels(
        self, labels: Sequence[object], *, rotation: Any = None, **kwargs: Any
    ) -> list[_TextProxy]:
        """Set explicit tick label strings and optional typography overrides on the x-axis.

        Parameters
        ----------
        labels : sequence of Any
            Ordered sequence of values converted to strings for x-axis tick labels.
        rotation : float or {'horizontal', 'vertical'}, optional
            Tick label rotation angle in degrees or orientation keyword string.
        **kwargs : Any
            Optional typography overrides: ``fontsize``/``size``, ``color``, and
            ``fontweight``/``weight``.

        Returns
        -------
        list of _TextProxy
            Text proxy objects representing the updated x-axis tick labels.
        """
        str_labels = [str(s) for s in labels]
        self._format_meta["xticklabels"] = str_labels
        setattr(self, "_xticklabel_visible", None)
        self._handle.set_ticklabel_visibility(self._id, "x", None)
        rot_val = (
            (
                90.0
                if str(rotation).lower() == "vertical"
                else (0.0 if str(rotation).lower() == "horizontal" else float(rotation))
            )
            if rotation is not None
            else None
        )
        fs_raw = kwargs.get("fontsize", kwargs.get("size"))
        fs_pt = _coerce_fontsize_pt(fs_raw) if fs_raw is not None else None
        col = kwargs.get("color")
        fw = kwargs.get("fontweight", kwargs.get("weight"))
        fmt_kw = {
            "xticklabels": str_labels,
            "tick_rotation_x": rot_val,
        }
        if fw is not None:
            self._format_meta["xticklabelweight"] = str(fw)
            fmt_kw["tick_label_weight_x"] = str(fw)
        if fs_pt is not None:
            fmt_kw["tick_label_size_x"] = fs_pt
            self._format_meta["xticklabelsize"] = fs_pt
        if col is not None:
            col_str = _coerce_single_color(col) or str(col)
            fmt_kw["tick_label_color_x"] = col_str
            self._format_meta["xticklabelcolor"] = col_str
        self._handle.format_axes(self._id, **fmt_kw)
        proxies = [_TextProxy(s) for s in str_labels]
        for p in proxies:
            if rot_val is not None:
                p.set_rotation(rot_val)
            if fs_pt is not None:
                p.set_fontsize(fs_pt)
            if col is not None:
                p.set_color(col)
            if fw is not None:
                p.set_fontweight(fw)
        return proxies

    def set_yticklabels(
        self, labels: Sequence[object], *, rotation: Any = None, **kwargs: Any
    ) -> list[_TextProxy]:
        """Set explicit tick label strings and optional typography overrides on the y-axis.

        Parameters
        ----------
        labels : sequence of Any
            Ordered sequence of values converted to strings for y-axis tick labels.
        rotation : float or {'horizontal', 'vertical'}, optional
            Tick label rotation angle in degrees or orientation keyword string.
        **kwargs : Any
            Optional typography overrides: ``fontsize``/``size``, ``color``, and
            ``fontweight``/``weight``.

        Returns
        -------
        list of _TextProxy
            Text proxy objects representing the updated y-axis tick labels.
        """
        str_labels = [str(s) for s in labels]
        self._format_meta["yticklabels"] = str_labels
        setattr(self, "_yticklabel_visible", None)
        self._handle.set_ticklabel_visibility(self._id, "y", None)
        rot_val = (
            (
                90.0
                if str(rotation).lower() == "vertical"
                else (0.0 if str(rotation).lower() == "horizontal" else float(rotation))
            )
            if rotation is not None
            else None
        )
        fs_raw = kwargs.get("fontsize", kwargs.get("size"))
        fs_pt = _coerce_fontsize_pt(fs_raw) if fs_raw is not None else None
        col = kwargs.get("color")
        fw = kwargs.get("fontweight", kwargs.get("weight"))
        fmt_kw = {
            "yticklabels": str_labels,
            "tick_rotation_y": rot_val,
        }
        if fw is not None:
            self._format_meta["yticklabelweight"] = str(fw)
            fmt_kw["tick_label_weight_y"] = str(fw)
        if fs_pt is not None:
            fmt_kw["tick_label_size_y"] = fs_pt
            self._format_meta["yticklabelsize"] = fs_pt
        if col is not None:
            col_str = _coerce_single_color(col) or str(col)
            fmt_kw["tick_label_color_y"] = col_str
            self._format_meta["yticklabelcolor"] = col_str
        self._handle.format_axes(self._id, **fmt_kw)
        proxies = [_TextProxy(s) for s in str_labels]
        for p in proxies:
            if rot_val is not None:
                p.set_rotation(rot_val)
            if fs_pt is not None:
                p.set_fontsize(fs_pt)
            if col is not None:
                p.set_color(col)
            if fw is not None:
                p.set_fontweight(fw)
        return proxies

    def set_facecolor(self, color: str) -> Axes:
        """Set the interior background fill color of this axes.

        Parameters
        ----------
        color : str or None
            Background color as a CSS/hex string, named color, ``"none"`` for
            transparent, or ``None`` to reset to the theme default.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._facecolor = None if color is None else str(color)
        self._handle.format_axes(self._id, facecolor=color)
        return cast("Axes", self)

    def margins(
        self,
        *margins: float,
        x: float | None = None,
        y: float | None = None,
        tight: bool | None = True,
    ) -> Axes | tuple[float, float]:
        """Get or set fractional autoscaling data padding along the x and/or y axes.

        Parameters
        ----------
        *margins : float
            Optional positional shorthand: one float sets both x and y margins; two
            floats set ``(x, y)`` margins independently. Omit all arguments to query
            current ``(xmargin, ymargin)``.
        x : float, optional
            Horizontal padding fraction added beyond the data range.
        y : float, optional
            Vertical padding fraction added beyond the data range.
        tight : bool or None, default True
            Accepted for Matplotlib signature compatibility.

        Returns
        -------
        Axes or tuple of (float, float)
            Current ``(xmargin, ymargin)`` when called with no arguments, otherwise ``self``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.4 * t), color="#2563eb")
        >>> ax.margins(x=0.0, y=0.1)
        >>> assert ax.margins() == (0.0, 0.1)
        """
        if not margins and x is None and y is None:
            return (
                float(self._format_meta.get("xmargin", 0.05)),
                float(self._format_meta.get("ymargin", 0.05)),
            )
        if len(margins) == 1:
            x = y = float(margins[0])
        elif len(margins) >= 2:
            x, y = float(margins[0]), float(margins[1])
        if x is not None:
            self._format_meta["xmargin"] = float(x)
        if y is not None:
            self._format_meta["ymargin"] = float(y)
        self._handle.format_axes(
            self._id,
            margin_x=float(x) if x is not None else None,
            margin_y=float(y) if y is not None else None,
        )
        return cast("Axes", self)

    def tick_params(
        self,
        axis: str = "both",
        which: str = "major",
        **kwargs: Any,
    ) -> Axes:
        """Configure tick marks and tick labels (Matplotlib ``tick_params`` compatibility).

        Parameters
        ----------
        axis : {'both', 'x', 'y'}, default 'both'
            Axis channel(s) to configure.
        which : {'major', 'minor', 'both'}, default 'major'
            Tick tier(s) to configure.
        **kwargs : Any
            Matplotlib-style tick parameters including ``length``, ``width``,
            ``direction``, ``color``/``colors``, ``labelsize``, ``labelcolor``,
            ``labelrotation``/``rotation``, ``top``, ``bottom``, ``left``, ``right``,
            ``labeltop``, ``labelbottom``, ``labelleft``, and ``labelright``.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.cos(x), color="#0f766e")
        >>> ax.tick_params(axis="both", which="major", direction="in", length=5.0, labelsize=9.0)
        >>> assert len(fig.to_svg()) > 0
        """
        ax_norm = str(axis).strip().lower()
        if ax_norm not in ("both", "x", "y"):
            raise ValueError(
                f"tick_params axis must be 'both', 'x', or 'y', got {axis!r}"
            )
        which_norm = str(which).strip().lower()
        if which_norm not in ("major", "minor", "both"):
            raise ValueError(
                f"tick_params which must be 'major', 'minor', or 'both', got {which!r}"
            )

        self._tick_params_meta[(ax_norm, which_norm)] = dict(kwargs)
        fmt_kw = {}

        tlen = kwargs.get("length")
        tlen_f = float(tlen) if tlen is not None else None

        if which_norm == "minor":
            if tlen_f is not None and tlen_f == 0.0:
                if ax_norm in ("both", "x"):
                    fmt_kw["xtickminor"] = False
                    fmt_kw["xtickminorlen"] = 0.0
                if ax_norm in ("both", "y"):
                    fmt_kw["ytickminor"] = False
                    fmt_kw["ytickminorlen"] = 0.0
            else:
                if ax_norm in ("both", "x"):
                    fmt_kw["xtickminor"] = True
                    if tlen_f is not None:
                        fmt_kw["xtickminorlen"] = tlen_f
                if ax_norm in ("both", "y"):
                    fmt_kw["ytickminor"] = True
                    if tlen_f is not None:
                        fmt_kw["ytickminorlen"] = tlen_f
        elif which_norm == "major":
            if tlen_f is not None:
                if ax_norm == "both":
                    fmt_kw["ticklen"] = tlen_f
                elif ax_norm == "x":
                    fmt_kw["xticklen"] = tlen_f
                else:
                    fmt_kw["yticklen"] = tlen_f
        else:  # which_norm == "both"
            enable_minor = tlen_f is None or tlen_f > 0.0
            if ax_norm in ("both", "x"):
                fmt_kw["xtickminor"] = enable_minor
                if tlen_f is not None:
                    fmt_kw["xticklen"] = tlen_f
                    fmt_kw["xtickminorlen"] = tlen_f
            if ax_norm in ("both", "y"):
                fmt_kw["ytickminor"] = enable_minor
                if tlen_f is not None:
                    fmt_kw["yticklen"] = tlen_f
                    fmt_kw["ytickminorlen"] = tlen_f

        direction = kwargs.get("direction")
        if direction is not None:
            if ax_norm == "both":
                fmt_kw["tickdir"] = str(direction)
            elif ax_norm == "x":
                fmt_kw["xtickdir"] = str(direction)
            else:
                fmt_kw["ytickdir"] = str(direction)

        rust_color_kw = {}
        color = kwargs.get("color", kwargs.get("colors"))
        if color is not None:
            c_str = _coerce_single_color(color) or str(color)
            if which_norm in ("major", "both"):
                if ax_norm in ("both", "x"):
                    rust_color_kw["tick_color_x"] = c_str
                    self._format_meta["xtickcolor"] = c_str
                if ax_norm in ("both", "y"):
                    rust_color_kw["tick_color_y"] = c_str
                    self._format_meta["ytickcolor"] = c_str
            if which_norm in ("minor", "both"):
                if ax_norm in ("both", "x"):
                    rust_color_kw["tick_minor_color_x"] = c_str
                    self._format_meta["xtickminorcolor"] = c_str
                if ax_norm in ("both", "y"):
                    rust_color_kw["tick_minor_color_y"] = c_str
                    self._format_meta["ytickminorcolor"] = c_str

        labelsize = kwargs.get("labelsize")
        if labelsize is not None and which_norm in ("major", "both"):
            if ax_norm == "both":
                fmt_kw["ticklabelsize"] = labelsize
            elif ax_norm == "x":
                fmt_kw["xticklabelsize"] = labelsize
            else:
                fmt_kw["yticklabelsize"] = labelsize

        labelcolor = kwargs.get("labelcolor", kwargs.get("colors"))
        if labelcolor is not None and which_norm in ("major", "both"):
            lc_str = _coerce_single_color(labelcolor) or str(labelcolor)
            if ax_norm in ("both", "x"):
                rust_color_kw["tick_label_color_x"] = lc_str
                self._format_meta["xticklabelcolor"] = lc_str
            if ax_norm in ("both", "y"):
                rust_color_kw["tick_label_color_y"] = lc_str
                self._format_meta["yticklabelcolor"] = lc_str

        rot = kwargs.get("labelrotation", kwargs.get("rotation"))
        if rot is not None:
            if ax_norm in ("both", "x"):
                fmt_kw["xrotation"] = float(rot)
            if ax_norm in ("both", "y"):
                fmt_kw["yrotation"] = float(rot)

        twidth = kwargs.get("width")
        if twidth is not None:
            if ax_norm == "both":
                fmt_kw["tickwidth"] = float(twidth)
            elif ax_norm == "x":
                fmt_kw["xtickwidth"] = float(twidth)
            else:
                fmt_kw["ytickwidth"] = float(twidth)

        def _sides_from_loc(raw: object, default_side: str) -> set[str]:
            if raw is None:
                return {default_side}
            if raw is False:
                return set()
            if raw is True:
                return {default_side}
            s = str(raw).strip().lower()
            if s in ("neither", "none", "off", "false", ""):
                return set()
            if s in ("both", "all"):
                return (
                    {"top", "bottom"}
                    if default_side in ("top", "bottom")
                    else {"left", "right"}
                )
            if s in ("t", "top"):
                return {"top"}
            if s in ("b", "bottom"):
                return {"bottom"}
            if s in ("l", "left"):
                return {"left"}
            if s in ("r", "right"):
                return {"right"}
            return {default_side}

        def _loc_from_sides(sides: set[str], primary: str, secondary: str) -> str:
            if primary in sides and secondary in sides:
                return "both"
            if primary in sides:
                return primary
            if secondary in sides:
                return secondary
            return "neither"

        if ax_norm in ("both", "x"):
            top_v = kwargs.get("top")
            bot_v = kwargs.get("bottom")
            ltop_v = kwargs.get("labeltop")
            lbot_v = kwargs.get("labelbottom")
            if which_norm == "minor":
                if (bot_v is False and top_v is not True) or (
                    top_v is False and bot_v is False
                ):
                    fmt_kw["xtickminor"] = False
            else:
                if top_v is not None or bot_v is not None:
                    x_sides = _sides_from_loc(
                        self._format_meta.get("xtickloc"), "bottom"
                    )
                    if top_v is True:
                        x_sides.add("top")
                    elif top_v is False:
                        x_sides.discard("top")
                    if bot_v is True:
                        x_sides.add("bottom")
                    elif bot_v is False:
                        x_sides.discard("bottom")
                    fmt_kw["xtickloc"] = _loc_from_sides(x_sides, "bottom", "top")

                if ltop_v is not None or lbot_v is not None:
                    xl_sides = _sides_from_loc(
                        self._format_meta.get("xticklabelloc"), "bottom"
                    )
                    if ltop_v is True:
                        xl_sides.add("top")
                    elif ltop_v is False:
                        xl_sides.discard("top")
                    if lbot_v is True:
                        xl_sides.add("bottom")
                    elif lbot_v is False:
                        xl_sides.discard("bottom")
                    fmt_kw["xticklabelloc"] = _loc_from_sides(xl_sides, "bottom", "top")

        if ax_norm in ("both", "y"):
            left_v = kwargs.get("left")
            right_v = kwargs.get("right")
            lleft_v = kwargs.get("labelleft")
            lright_v = kwargs.get("labelright")
            if which_norm == "minor":
                if (left_v is False and right_v is not True) or (
                    left_v is False and right_v is False
                ):
                    fmt_kw["ytickminor"] = False
            else:
                if left_v is not None or right_v is not None:
                    y_sides = _sides_from_loc(self._format_meta.get("ytickloc"), "left")
                    if left_v is True:
                        y_sides.add("left")
                    elif left_v is False:
                        y_sides.discard("left")
                    if right_v is True:
                        y_sides.add("right")
                    elif right_v is False:
                        y_sides.discard("right")
                    fmt_kw["ytickloc"] = _loc_from_sides(y_sides, "left", "right")

                if lleft_v is not None or lright_v is not None:
                    yl_sides = _sides_from_loc(
                        self._format_meta.get("yticklabelloc"), "left"
                    )
                    if lleft_v is True:
                        yl_sides.add("left")
                    elif lleft_v is False:
                        yl_sides.discard("left")
                    if lright_v is True:
                        yl_sides.add("right")
                    elif lright_v is False:
                        yl_sides.discard("right")
                    fmt_kw["yticklabelloc"] = _loc_from_sides(yl_sides, "left", "right")

        if fmt_kw:
            self.format(**fmt_kw)
        if rust_color_kw:
            self._handle.format_axes(self._id, **rust_color_kw)
        return cast("Axes", self)
