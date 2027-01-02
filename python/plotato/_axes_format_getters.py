"""Tick getters, scales, grid, inversion, aspect, anchor, frame, and axis methods."""

from __future__ import annotations

import sys
import json
import logging
from typing import Any, TYPE_CHECKING, cast

import numpy as np
from ._axes_helpers import (
    _find_axes_layout_entry,
    _TickLabelProxy,
    _TickLineProxy,
    _unwrap_plotato_spec,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes

_LOGGER = logging.getLogger("plotato")


def _coerce_single_color(val: object) -> str | None:
    """Resolve ``_coerce_single_color`` via the ``_axes_format`` facade so monkeypatching works."""
    return sys.modules[f"{__package__}._axes_format"]._coerce_single_color(val)


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesFormatGettersMixin(_MixinBase):
    """Tick getters, scales, grid, inversion, aspect, anchor, frame, and axis methods."""

    def get_xticks(self, *, minor: bool = False) -> np.ndarray:
        """Return the numeric x-axis tick locations.

        Parameters
        ----------
        minor : bool, default False
            When ``True``, query solved minor tick positions instead of major ticks.

        Returns
        -------
        numpy.ndarray
            1D float64 array of x-axis tick coordinates.
        """
        if not minor and "xticks" in self._format_meta:
            return np.asarray(self._format_meta["xticks"], dtype=np.float64)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("x_ticks") or {}).get(key)) or []
                return np.asarray([float(t["value"]) for t in ticks], dtype=np.float64)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read xticks from layout_json: %s", exc)
        return np.asarray([], dtype=np.float64)

    def get_yticks(self, *, minor: bool = False) -> np.ndarray:
        """Return the numeric y-axis tick locations.

        Parameters
        ----------
        minor : bool, default False
            When ``True``, query solved minor tick positions instead of major ticks.

        Returns
        -------
        numpy.ndarray
            1D float64 array of y-axis tick coordinates.
        """
        if not minor and "yticks" in self._format_meta:
            return np.asarray(self._format_meta["yticks"], dtype=np.float64)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None:
                key = "minor" if minor else "major"
                ticks = ((ax_lay.get("y_ticks") or {}).get(key)) or []
                return np.asarray([float(t["value"]) for t in ticks], dtype=np.float64)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read yticks from layout_json: %s", exc)
        return np.asarray([], dtype=np.float64)

    def _reset_tick_visibility(
        self, axis: str, *, lines: bool = True, labels: bool = True
    ) -> None:
        if lines:
            setattr(
                self,
                "_xtickline_visible" if axis == "x" else "_ytickline_visible",
                None,
            )
            len_attr = "_xticklen_pt" if axis == "x" else "_yticklen_pt"
            saved_attr = "_xticklen_saved_pt" if axis == "x" else "_yticklen_saved_pt"
            saved = getattr(self, saved_attr, None)
            if saved is not None and float(getattr(self, len_attr, 4.0)) == 0.0:
                setattr(self, len_attr, float(saved))
                if axis == "x":
                    self._handle.format_axes(self._id, xtick_len_pt=float(saved))
                else:
                    self._handle.format_axes(self._id, ytick_len_pt=float(saved))
        if labels:
            setattr(
                self,
                "_xticklabel_visible" if axis == "x" else "_yticklabel_visible",
                None,
            )

    def _get_tick_labels_for_axis(
        self, axis: str, *, minor: bool = False
    ) -> list[_TickLabelProxy]:
        loc_key = "xticklabelloc" if axis == "x" else "yticklabelloc"
        lbl_key = "xticklabels" if axis == "x" else "yticklabels"
        lay_key = "x_ticks" if axis == "x" else "y_ticks"
        vis_attr = "_xticklabel_visible" if axis == "x" else "_yticklabel_visible"
        vis = self._format_meta.get(loc_key) not in (False, "none", "neither")
        labels_raw: list[str] | None = None
        if not minor and lbl_key in self._format_meta:
            labels_raw = [str(s) for s in self._format_meta[lbl_key]]
        else:
            try:
                layout = json.loads(self._handle.layout_json())
                ax_lay = _find_axes_layout_entry(layout, self._id)
                if ax_lay is not None:
                    key = "minor" if minor else "major"
                    ticks = ((ax_lay.get(lay_key) or {}).get(key)) or []
                    labels_raw = [str(t.get("label", "")) for t in ticks]
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug("Failed to read %s from layout_json: %s", lbl_key, exc)
        if not labels_raw:
            return []
        if minor:
            return [
                _TickLabelProxy(s, visible=vis, ax=cast("Axes", self), axis=axis)
                for s in labels_raw
            ]
        vis_list = getattr(self, vis_attr, None)
        if not isinstance(vis_list, list) or len(vis_list) != len(labels_raw):
            vis_list = [vis] * len(labels_raw)
            setattr(self, vis_attr, vis_list)
        return [
            _TickLabelProxy(
                s,
                visible=bool(vis_list[idx]),
                ax=cast("Axes", self),
                axis=axis,
                index=idx,
            )
            for idx, s in enumerate(labels_raw)
        ]

    def get_xticklabels(self, *, minor: bool = False) -> list[_TickLabelProxy]:
        """Return live tick label proxies for the x-axis.

        Parameters
        ----------
        minor : bool, default False
            When ``True``, query minor tick labels instead of major tick labels.

        Returns
        -------
        list of _TickLabelProxy
            Ordered tick label proxies exposing ``get_text()`` and styling methods.
        """
        return self._get_tick_labels_for_axis("x", minor=minor)

    def get_yticklabels(self, *, minor: bool = False) -> list[_TickLabelProxy]:
        """Return live tick label proxies for the y-axis.

        Parameters
        ----------
        minor : bool, default False
            When ``True``, query minor tick labels instead of major tick labels.

        Returns
        -------
        list of _TickLabelProxy
            Ordered tick label proxies exposing ``get_text()`` and styling methods.
        """
        return self._get_tick_labels_for_axis("y", minor=minor)

    def _active_tick_sides(self, axis: str) -> tuple[bool, bool]:
        loc = self._format_meta.get("xtickloc" if axis == "x" else "ytickloc")
        if loc in (False, "none", "neither"):
            return (False, False)
        if loc == "both":
            return (True, True)
        if loc == ("top" if axis == "x" else "right"):
            return (False, True)
        return (True, False)

    def _get_tick_lines_for_axis(
        self, axis: str, *, minor: bool = False
    ) -> list[_TickLineProxy]:
        ticks = (
            self.get_xticks(minor=minor)
            if axis == "x"
            else self.get_yticks(minor=minor)
        )
        count = max(1, int(len(ticks))) * 2
        len_attr = "_xticklen_pt" if axis == "x" else "_yticklen_pt"
        vis_attr = "_xtickline_visible" if axis == "x" else "_ytickline_visible"
        default_vis = float(getattr(self, len_attr, 4.0)) > 0.0
        vis_list = getattr(self, vis_attr, None)
        if not isinstance(vis_list, list) or len(vis_list) != count:
            s0, s1 = self._active_tick_sides(axis)
            vis_list = [
                (s0 if (idx % 2 == 0) else s1) and default_vis for idx in range(count)
            ]
            setattr(self, vis_attr, vis_list)
        return [
            _TickLineProxy(
                cast("Axes", self), axis, visible=bool(vis_list[idx]), index=idx
            )
            for idx in range(count)
        ]

    def get_xticklines(self, *, minor: bool = False) -> list[_TickLineProxy]:
        """Return Matplotlib-compatible tick line proxies for the x-axis.

        Parameters
        ----------
        minor : bool, default False
            When ``True``, query minor tick lines instead of major tick lines.

        Returns
        -------
        list of _TickLineProxy
            Tick line proxies supporting ``set_visible()``, ``set_color()``,
            ``set_linewidth()``, and ``set_markersize()``.
        """
        return self._get_tick_lines_for_axis("x", minor=minor)

    def get_yticklines(self, *, minor: bool = False) -> list[_TickLineProxy]:
        """Return Matplotlib-compatible tick line proxies for the y-axis.

        Parameters
        ----------
        minor : bool, default False
            When ``True``, query minor tick lines instead of major tick lines.

        Returns
        -------
        list of _TickLineProxy
            Tick line proxies supporting ``set_visible()``, ``set_color()``,
            ``set_linewidth()``, and ``set_markersize()``.
        """
        return self._get_tick_lines_for_axis("y", minor=minor)

    def set_zlim(self, bottom: object = None, top: float | None = None) -> Axes:
        """Set the depth z-axis view limits on a 3D axes.

        Parameters
        ----------
        bottom : float or sequence of 2 float, optional
            Lower z-axis bound, or a 2-element ``(zmin, zmax)`` sequence when ``top`` is omitted.
        top : float, optional
            Upper z-axis bound when ``bottom`` is a scalar.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, zlim=(lo, hi))
        return cast("Axes", self)

    def set_xscale(self, value: object, **kwargs: object) -> Axes:
        """Set the horizontal x-axis scale transform.

        Parameters
        ----------
        value : str, Scale, or dict
            Scale name (``"linear"``, ``"log"``, ``"log2"``, ``"symlog"``, ``"logit"``,
            ``"sqrt"``, ``"logicle"``, ``"datetime"``), :class:`Scale` instance, or spec dict.
        **kwargs : Any
            Scale-specific keyword options (e.g. ``base=2``, ``linthresh=0.1``).

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        unwrapped = _unwrap_plotato_spec(value)
        spec: object = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, xscale=spec)
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return cast("Axes", self)

    def set_yscale(self, value: object, **kwargs: object) -> Axes:
        """Set the vertical y-axis scale transform.

        Parameters
        ----------
        value : str, Scale, or dict
            Scale name (``"linear"``, ``"log"``, ``"log2"``, ``"symlog"``, ``"logit"``,
            ``"sqrt"``, ``"logicle"``, ``"datetime"``), :class:`Scale` instance, or spec dict.
        **kwargs : Any
            Scale-specific keyword options (e.g. ``base=10``, ``linthresh=1.0``).

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        unwrapped = _unwrap_plotato_spec(value)
        spec: object = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, yscale=spec)
        if self._datashade_layers:
            self._refresh_datashade_layers()
        return cast("Axes", self)

    def set_zscale(self, value: object, **kwargs: object) -> Axes:
        """Set the depth z-axis scale transform on a 3D axes.

        Parameters
        ----------
        value : str, Scale, or dict
            Scale name (``"linear"``, ``"log"``, ``"symlog"``), :class:`Scale` instance,
            or native scale spec dict.
        **kwargs : Any
            Scale-specific keyword options such as ``base`` or ``linthresh``.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        unwrapped = _unwrap_plotato_spec(value)
        spec: object = (
            {"kind": unwrapped, **kwargs}
            if (kwargs and isinstance(unwrapped, str))
            else unwrapped
        )
        self._handle.format_axes(self._id, zscale=spec)
        return cast("Axes", self)

    def grid(
        self,
        visible: bool | None = None,
        which: str = "major",
        axis: str = "both",
        **kwargs: Any,
    ) -> Axes:
        """Configure major and/or minor gridline visibility and styling.

        Parameters
        ----------
        visible : bool or None, optional
            Turn gridlines on (``True`` / ``None``) or off (``False``).
        which : {'major', 'minor', 'both'}, default 'major'
            Gridline tier to update.
        axis : {'both', 'x', 'y'}, default 'both'
            Axis channel(s) to apply gridline settings to.
        **kwargs : Any
            Optional stroke overrides: ``linestyle``/``ls``, ``linewidth``/``lw``,
            ``alpha``, and ``color``/``c``.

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
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.4)
        >>> assert len(fig.to_svg()) > 0
        """
        flag = True if visible is None else bool(visible)
        ax_norm = str(axis).strip().lower()
        which_norm = str(which).strip().lower()
        gx: bool | None = None
        gy: bool | None = None
        gmx: bool | None = None
        gmy: bool | None = None
        if which_norm in ("major", "both"):
            gx = flag if ax_norm in ("both", "x") else None
            gy = flag if ax_norm in ("both", "y") else None
        if which_norm in ("minor", "both"):
            gmx = flag if ax_norm in ("both", "x") else None
            gmy = flag if ax_norm in ("both", "y") else None

        raw_ls = kwargs.get("linestyle", kwargs.get("ls"))
        raw_lw = kwargs.get("linewidth", kwargs.get("lw"))
        raw_alpha = kwargs.get("alpha")
        raw_color = kwargs.get("color", kwargs.get("c"))
        from ._axes_helpers import _normalize_linestyle_and_dashes

        ls_str, grid_dp, grid_do = _normalize_linestyle_and_dashes(
            raw_ls, dashes=kwargs.get("dashes")
        )
        lw_val = float(raw_lw) if raw_lw is not None else None
        alpha_val = float(raw_alpha) if raw_alpha is not None else None
        col_str = (
            (_coerce_single_color(raw_color) or str(raw_color))
            if raw_color is not None
            else None
        )

        fmt_kw: dict[str, Any] = {
            "grid_x": gx,
            "grid_y": gy,
            "grid_minor_x": gmx,
            "grid_minor_y": gmy,
        }
        if ax_norm in ("both", "x"):
            if ls_str is not None:
                fmt_kw["grid_linestyle_x"] = ls_str
            if grid_dp is not None:
                fmt_kw["grid_dash_pattern_x"] = grid_dp
            if grid_do is not None:
                fmt_kw["grid_dash_offset_x"] = grid_do
            if lw_val is not None:
                fmt_kw["grid_linewidth_x"] = lw_val
            if alpha_val is not None:
                fmt_kw["grid_alpha_x"] = alpha_val
            if col_str is not None:
                fmt_kw["grid_color_x"] = col_str
        if ax_norm in ("both", "y"):
            if ls_str is not None:
                fmt_kw["grid_linestyle_y"] = ls_str
            if grid_dp is not None:
                fmt_kw["grid_dash_pattern_y"] = grid_dp
            if grid_do is not None:
                fmt_kw["grid_dash_offset_y"] = grid_do
            if lw_val is not None:
                fmt_kw["grid_linewidth_y"] = lw_val
            if alpha_val is not None:
                fmt_kw["grid_alpha_y"] = alpha_val
            if col_str is not None:
                fmt_kw["grid_color_y"] = col_str

        self._handle.format_axes(self._id, **fmt_kw)
        return cast("Axes", self)

    def invert_xaxis(self) -> Axes:
        """Toggle inversion of the horizontal x-axis direction.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.linspace(0.0, 10.0, 120)
        >>> intensity = np.exp(-((ppm - 3.5) / 0.4) ** 2)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(ppm, intensity, color="#2563eb")
        >>> ax.invert_xaxis()
        >>> assert ax.xaxis_inverted() is True
        """
        cur_x, _ = self._live_axes_inversion()
        self._invert_x = not cur_x
        self._user_invert_x = True
        self._auto_inverted_x = False
        self._handle.format_axes(self._id, invert_x=self._invert_x)
        return cast("Axes", self)

    def invert_yaxis(self) -> Axes:
        """Toggle inversion of the vertical y-axis direction (useful for depth or pressure profiles).

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> depth = np.linspace(0.0, 1000.0, 80)
        >>> temp = 22.0 * np.exp(-depth / 300.0) + 4.0
        >>> fig, ax = plt.subplots()
        >>> ax.plot(temp, depth, color="#0f766e")
        >>> ax.invert_yaxis()
        >>> assert ax.yaxis_inverted() is True
        """
        _, cur_y = self._live_axes_inversion()
        self._invert_y = not cur_y
        self._user_invert_y = True
        self._auto_inverted_y = False
        self._handle.format_axes(self._id, invert_y=self._invert_y)
        return cast("Axes", self)

    def xaxis_inverted(self) -> bool:
        """Return whether the horizontal x-axis is currently inverted.

        Returns
        -------
        bool
            ``True`` when x-values increase from right to left.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(1.0, 10.0, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.log(x), color="#2563eb")
        >>> ax.invert_xaxis()
        >>> assert ax.xaxis_inverted() is True
        """
        return self._live_axes_inversion()[0]

    def yaxis_inverted(self) -> bool:
        """Return whether the vertical y-axis is currently inverted.

        Returns
        -------
        bool
            ``True`` when y-values increase from top to bottom.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> depth = np.linspace(0.0, 500.0, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(np.exp(-depth / 150.0), depth, color="#dc2626")
        >>> ax.invert_yaxis()
        >>> assert ax.yaxis_inverted() is True
        """
        return self._live_axes_inversion()[1]

    def set_aspect(
        self,
        aspect: object,
        adjustable: str | None = None,
        anchor: str | None = None,
        share: bool = False,
    ) -> Axes:
        """Set the data-unit aspect ratio (``dy / dx``) of this axes.

        Parameters
        ----------
        aspect : {'auto', 'equal'} or float
            Aspect ratio mode string (``"auto"`` or ``"equal"``) or positive numeric
            ratio of y-unit to x-unit display scale.
        adjustable : {'box', 'datalim'}, optional
            Accepted for Matplotlib signature compatibility.
        anchor : str or tuple of 2 float, optional
            Optional anchor position forwarded to :meth:`set_anchor`.
        share : bool, default False
            Accepted for Matplotlib compatibility when setting ``anchor``.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        if anchor is not None:
            self.set_anchor(anchor, share=share)
        self._handle.format_axes(self._id, aspect=aspect)
        return cast("Axes", self)

    def set_box_aspect(self, aspect: float | None = None) -> Axes:
        """Set the physical box aspect ratio (height / width) of the axes.

        Parameters
        ----------
        aspect : float or None, optional
            Physical ``height / width`` ratio of the axes box, or ``None`` for automatic sizing.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._box_aspect = None if aspect is None else float(aspect)
        self._handle.format_axes(
            self._id,
            aspect="auto" if aspect is None else float(aspect),
        )
        return cast("Axes", self)

    def set_anchor(
        self, anchor: str | tuple[float, float], share: bool = False
    ) -> Axes:
        """Set the Matplotlib-compatible anchor position for an axes box.

        Parameters
        ----------
        anchor : str or tuple of (float, float)
            Compass code (``"C"``, ``"SW"``, ``"S"``, ``"SE"``, ``"E"``, ``"NE"``,
            ``"N"``, ``"NW"``, ``"W"``) or normalized ``(x, y)`` anchor pair.
        share : bool, default False
            Accepted for Matplotlib signature compatibility.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._anchor = anchor
        return cast("Axes", self)

    def get_anchor(self) -> str | tuple[float, float]:
        """Return the configured anchor position (defaults to ``'C'``).

        Returns
        -------
        str or tuple of (float, float)
            Current anchor specification string or coordinate pair.
        """
        return getattr(self, "_anchor", "C")

    def set_axisbelow(self, b: bool | str) -> Axes:
        """Set whether axis ticks and gridlines are drawn below artists.

        Parameters
        ----------
        b : bool or {"line"}
            ``True`` draws gridlines below patches and lines (default);
            ``"line"`` draws gridlines above patches and below lines/series;
            ``False`` draws gridlines above both patches and lines/series.

        Returns
        -------
        Axes
            This axes for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 8.0, 40)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.cos(x))
        >>> ax.set_axisbelow(True)
        >>> assert ax.get_axisbelow() is True
        """
        if isinstance(b, bool):
            val: bool | str = b
            mode = "below" if b else "above"
        elif isinstance(b, str) and b.strip().lower() == "line":
            val = "line"
            mode = "line"
        else:
            raise ValueError(f"axisbelow must be True, False, or 'line', got {b!r}")
        self._axisbelow = val
        self._format_meta["axisbelow"] = val
        self._handle.set_axes_axisbelow(self._id, mode)
        return cast("Axes", self)

    def get_axisbelow(self) -> bool | str:
        """Return whether axis ticks and gridlines are drawn below artists.

        Returns
        -------
        bool or {'line'}
            Current ``axisbelow`` layering setting.
        """
        return getattr(self, "_axisbelow", rc["axes.axisbelow"])

    def _snapshot_spines_from_spec(self) -> list[str] | str | None:
        """Read currently enabled spine sides from Rust spec without mutating overrides."""
        try:
            spec = json.loads(self._handle.spec_meta_json())
            from .patches import _find_axes_spec_and_host

            ax_entry, _, _ = _find_axes_spec_and_host(spec, int(self._id))
            if ax_entry is not None:
                sp = (ax_entry.get("config") or {}).get("spines")
                if isinstance(sp, dict):
                    sides = [s for s in ("top", "right", "bottom", "left") if sp.get(s)]
                    return sides if sides else "none"
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read enabled spines from spec_meta_json: %s", exc)
        return None

    def set_frame_on(self, b: bool) -> Axes:
        """Set whether the axes frame (spines and background patch) is drawn.

        Parameters
        ----------
        b : bool
            When ``True``, display the axes frame; when ``False``, hide spines and
            interior background fill.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        flag = bool(b)
        self._frame_on = flag
        self._handle.set_axes_visibility(self._id, frame_on=flag)
        return cast("Axes", self)

    def get_frame_on(self) -> bool:
        """Return whether the axes frame (spines and background patch) is visible.

        Returns
        -------
        bool
            ``True`` when the axes frame is visible.
        """
        return bool(getattr(self, "_frame_on", True))

    def set_axis_off(self) -> Axes:
        """Turn off axis spines, ticks, tick labels, gridlines, axis labels, and background frame.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._axis_on = False
        self._handle.set_axes_visibility(self._id, axis_on=False)
        return cast("Axes", self)

    def set_axis_on(self) -> Axes:
        """Turn axis spines, ticks, tick labels, gridlines, axis labels, and background frame back on.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._axis_on = True
        self._handle.set_axes_visibility(self._id, axis_on=True)
        return cast("Axes", self)

    def axis(self, arg: object = None, **kwargs: object) -> object:
        """Matplotlib-compatible axis convenience setter and limits query.

        Parameters
        ----------
        arg : {'off', 'on', 'equal', 'scaled', 'auto', 'normal', 'tight'}, sequence of 4 float, or None, optional
            Mode string toggling axis visibility, aspect, or tight margins, or a
            4-element ``[xmin, xmax, ymin, ymax]`` limits sequence.
        **kwargs : Any
            Additional Matplotlib compatibility keyword arguments.

        Returns
        -------
        tuple of 4 float
            Current ``(xmin, xmax, ymin, ymax)`` view limits after applying ``arg``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> theta = np.linspace(0.0, 2.0 * np.pi, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(np.cos(theta), np.sin(theta), color="#2563eb")
        >>> bounds = ax.axis("equal")
        >>> assert len(bounds) == 4
        """
        if isinstance(arg, str):
            low = arg.strip().lower()
            if low == "off":
                self.set_axis_off()
                return self.get_xlim() + self.get_ylim()
            if low == "on":
                self.set_axis_on()
                return self.get_xlim() + self.get_ylim()
            if low in ("equal", "scaled"):
                self.set_aspect("equal")
                return self.get_xlim() + self.get_ylim()
            if low in ("auto", "normal"):
                self.set_aspect("auto")
                return self.get_xlim() + self.get_ylim()
            if low == "tight":
                self.margins(0.0)
                return self.get_xlim() + self.get_ylim()
        elif isinstance(arg, (list, tuple)) and len(arg) == 4:
            self.set_xlim(float(arg[0]), float(arg[1]))
            self.set_ylim(float(arg[2]), float(arg[3]))
        return self.get_xlim() + self.get_ylim()
