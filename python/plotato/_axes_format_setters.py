"""Title, axis label, ternary label, and x/y limit getter and setter methods."""

from __future__ import annotations

import sys
import json
import logging
import math
from typing import Any, TYPE_CHECKING, cast

from ._typing import ArrayLike, NumericScalar
import numpy as np
from . import data as _mp_data
from ._axes_helpers import (
    _coerce_fontsize_pt,
    _coerce_mpl_rotation_to_svg_deg,
    _coerce_unit_pt,
    _find_axes_layout_entry,
)
from ._editor_capture import (
    is_edit_mode_active as _is_edit_mode_active,
    record_tracked_artist as _record_tracked_artist,
)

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


class _AxesFormatSettersMixin(_MixinBase):
    """Title, axis label, ternary label, and x/y limit getter and setter methods."""

    def set_title(
        self,
        label: str,
        loc: str | None = None,
        align: str | None = None,
        *,
        fontweight: str | None = None,
        weight: str | None = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        pad: float | str | None = None,
        **kwargs: object,
    ) -> Axes:
        """Set the left, center, or right outer title of this axes.

        Parameters
        ----------
        label : str
            Title text string (supports Plotato mathtext and Typst markup).
        loc : {'left', 'center', 'right', 'l', 'c', 'r'}, optional
            Title placement along the top edge (defaults to ``"center"``).
        align : {'left', 'center', 'right', 'l', 'c', 'r'}, optional
            Alias for ``loc`` taking precedence when supplied.
        fontweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``).
        weight : str, optional
            Alias for ``fontweight``.
        color : str, optional
            Title text color as a CSS/hex string or named color.
        fontsize : float or str, optional
            Font size in points or named size string.
        size : float or str, optional
            Alias for ``fontsize``.
        pad : float or str, optional
            Vertical spacing above the top spine in points or unit string.
        **kwargs : Any
            Additional Matplotlib compatibility keyword arguments.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        eff_loc_raw = align if align is not None else loc
        loc_key = (
            str(eff_loc_raw).strip().lower() if eff_loc_raw is not None else "center"
        )
        eff_wt = fontweight if fontweight is not None else weight
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fs_pt = _coerce_fontsize_pt(eff_fs)
            if fs_pt is not None:
                self._handle.set_theme_override({"title_size": fs_pt})
        style_kw = {}
        if eff_wt is not None:
            style_kw["title_weight"] = str(eff_wt)
        if color is not None:
            style_kw["title_color"] = _coerce_single_color(color) or str(color)
        if pad is not None:
            style_kw["title_pad_pt"] = _coerce_unit_pt(pad)

        if loc_key in ("l", "left"):
            self._format_meta["ltitle"] = str(label)
            self._handle.set_axes_extra_titles(self._id, ltitle=str(label))
            if style_kw:
                self._handle.format_axes(self._id, **style_kw)
        elif loc_key in ("r", "right"):
            self._format_meta["rtitle"] = str(label)
            self._handle.set_axes_extra_titles(self._id, rtitle=str(label))
            if style_kw:
                self._handle.format_axes(self._id, **style_kw)
        elif loc_key in ("c", "center"):
            self._format_meta["title"] = str(label)
            self._format_meta["title_align"] = "center"
            self._handle.format_axes(
                self._id, title=str(label), title_align="center", **style_kw
            )
        else:
            raise ValueError(
                f"title loc must be 'left', 'center', or 'right', got {eff_loc_raw!r}"
            )
        if _is_edit_mode_active(self._figure) and loc_key in ("c", "center"):
            t_fs_pt = _coerce_fontsize_pt(eff_fs) if eff_fs is not None else None
            t_props: dict[str, Any] = {
                "text": str(label),
                "color": style_kw.get("title_color", "#000000"),
            }
            if t_fs_pt is not None:
                t_props["fontsize"] = float(t_fs_pt)
            _record_tracked_artist(
                self._figure,
                kind="title",
                axes_id=int(self._id),
                call_method="set_title",
                props=t_props,
                binding={
                    "slot_kind": "axes_config",
                    "axes_id": int(self._id),
                    "kind": "title",
                },
                gid=str(kwargs["gid"]) if kwargs.get("gid") is not None else None,
            )
        return cast("Axes", self)

    def get_title(self, loc: str | None = None) -> str:
        """Return the current outer title text for this axes.

        Parameters
        ----------
        loc : {'left', 'center', 'right', 'l', 'c', 'r'}, optional
            Which title slot to query (defaults to the centered title).

        Returns
        -------
        str
            Configured title string, or ``""`` if unset.
        """
        if loc is not None:
            lk = str(loc).strip().lower()
            if lk in ("l", "left"):
                return str(self._format_meta.get("ltitle", ""))
            if lk in ("r", "right"):
                return str(self._format_meta.get("rtitle", ""))
            if lk in ("c", "center"):
                return str(self._format_meta.get("title", ""))
            raise ValueError(
                f"title loc must be 'left', 'center', or 'right', got {loc!r}"
            )
        return str(self._format_meta.get("title", ""))

    def set_xlabel(
        self,
        xlabel: str,
        *,
        visible: bool | None = None,
        x: float | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        color: str | None = None,
        rotation: float | str | None = None,
        **kwargs: object,
    ) -> Axes:
        """Set the horizontal x-axis label and optional typography overrides.

        Parameters
        ----------
        xlabel : str
            Axis label string (supports Plotato mathtext and Typst markup).
        visible : bool, optional
            Explicit visibility override for the x-axis label.
        x : float, optional
            Normalized horizontal anchor position along the x-axis in ``[0, 1]``.
        fontsize : float or str, optional
            Font size in points or named size string.
        size : float or str, optional
            Alias for ``fontsize``.
        color : str, optional
            Label text color as a CSS/hex string or named color.
        rotation : float or str, optional
            Counter-clockwise rotation angle in degrees, or ``"horizontal"`` / ``"vertical"``.
        **kwargs : Any
            Additional options such as ``labelpad`` (in points or unit string).

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._format_meta["xlabel"] = str(xlabel)
        if visible is not None:
            self._xlabel_visible = bool(visible)
        fmt_kw: dict[str, Any] = {"xlabel": xlabel}
        if x is not None:
            fmt_kw["xlabel_pos"] = float(x)
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fmt_kw["xlabel_size"] = _coerce_fontsize_pt(eff_fs)
        if color is not None:
            fmt_kw["xlabel_color"] = _coerce_single_color(color) or str(color)
        if rotation is not None:
            fmt_kw["xlabel_rotation"] = _coerce_mpl_rotation_to_svg_deg(rotation)
        if kwargs.get("labelpad") is not None:
            fmt_kw["label_pad_x"] = _coerce_unit_pt(kwargs["labelpad"])
        self._handle.format_axes(self._id, **fmt_kw)
        if _is_edit_mode_active(self._figure):
            xl_size = fmt_kw.get("xlabel_size")
            xl_props: dict[str, Any] = {
                "text": str(xlabel),
                "x": float(x) if x is not None else 0.5,
                "color": fmt_kw.get("xlabel_color", "#000000"),
            }
            if isinstance(xl_size, (int, float)):
                xl_props["fontsize"] = float(xl_size)
            _record_tracked_artist(
                self._figure,
                kind="xlabel",
                axes_id=int(self._id),
                call_method="set_xlabel",
                props=xl_props,
                binding={
                    "slot_kind": "axes_config",
                    "axes_id": int(self._id),
                    "kind": "xlabel",
                },
                gid=str(kwargs["gid"]) if kwargs.get("gid") is not None else None,
            )
        return cast("Axes", self)

    def get_xlabel(self) -> str:
        """Return the current horizontal x-axis label text.

        Returns
        -------
        str
            Configured x-axis label string, or ``""`` if unset.
        """
        return str(self._format_meta.get("xlabel", ""))

    def set_ylabel(
        self,
        ylabel: str,
        *,
        visible: bool | None = None,
        y: float | None = None,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        color: str | None = None,
        rotation: float | str | None = None,
        **kwargs: object,
    ) -> Axes:
        """Set the vertical y-axis label and optional typography overrides.

        Parameters
        ----------
        ylabel : str
            Axis label string (supports Plotato mathtext and Typst markup).
        visible : bool, optional
            Explicit visibility override for the y-axis label.
        y : float, optional
            Normalized vertical anchor position along the y-axis in ``[0, 1]``.
        fontsize : float or str, optional
            Font size in points or named size string.
        size : float or str, optional
            Alias for ``fontsize``.
        color : str, optional
            Label text color as a CSS/hex string or named color.
        rotation : float or str, optional
            Counter-clockwise rotation angle in degrees, or ``"horizontal"`` / ``"vertical"``.
        **kwargs : Any
            Additional options such as ``labelpad`` (in points or unit string).

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._format_meta["ylabel"] = str(ylabel)
        if visible is not None:
            self._ylabel_visible = bool(visible)
        fmt_kw: dict[str, Any] = {"ylabel": ylabel}
        if y is not None:
            fmt_kw["ylabel_pos"] = float(y)
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fmt_kw["ylabel_size"] = _coerce_fontsize_pt(eff_fs)
        if color is not None:
            fmt_kw["ylabel_color"] = _coerce_single_color(color) or str(color)
        if rotation is not None:
            fmt_kw["ylabel_rotation"] = _coerce_mpl_rotation_to_svg_deg(rotation)
        if kwargs.get("labelpad") is not None:
            fmt_kw["label_pad_y"] = _coerce_unit_pt(kwargs["labelpad"])
        self._handle.format_axes(self._id, **fmt_kw)
        if _is_edit_mode_active(self._figure):
            yl_size = fmt_kw.get("ylabel_size")
            yl_props: dict[str, Any] = {
                "text": str(ylabel),
                "y": float(y) if y is not None else 0.5,
                "color": fmt_kw.get("ylabel_color", "#000000"),
            }
            if isinstance(yl_size, (int, float)):
                yl_props["fontsize"] = float(yl_size)
            _record_tracked_artist(
                self._figure,
                kind="ylabel",
                axes_id=int(self._id),
                call_method="set_ylabel",
                props=yl_props,
                binding={
                    "slot_kind": "axes_config",
                    "axes_id": int(self._id),
                    "kind": "ylabel",
                },
                gid=str(kwargs["gid"]) if kwargs.get("gid") is not None else None,
            )
        return cast("Axes", self)

    def get_ylabel(self) -> str:
        """Return the current vertical y-axis label text.

        Returns
        -------
        str
            Configured y-axis label string, or ``""`` if unset.
        """
        return str(self._format_meta.get("ylabel", ""))

    def set_zlabel(self, zlabel: str) -> Axes:
        """Set the depth z-axis label on a 3D axes.

        Parameters
        ----------
        zlabel : str
            Axis label string for the vertical z-axis on 3D subplots.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        self._format_meta["zlabel"] = str(zlabel)
        self._handle.format_axes(self._id, zlabel=zlabel)
        return cast("Axes", self)

    def _project_ternary(
        self, t: object, l: object, r: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project barycentric `(t, l, r)` simplex coordinates onto 2D equilateral triangle `(x, y)`."""
        from .ternary import barycentric_to_cartesian

        scale = float(self._ternary_cfg.get("scale", 1.0))
        return barycentric_to_cartesian(t, l, r, scale=scale)

    def set_tlabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the top-vertex label on a ternary axes (``proj='ternary'``).

        Parameters
        ----------
        label : str
            Component label placed at the top simplex vertex.
        color : str, optional
            Text color override as a CSS/hex string or named color.
        fontsize : float, default 9.5
            Font size in points for the vertex label.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        from .ternary import set_ternary_label

        self._format_meta["tlabel"] = str(label)
        set_ternary_label(self, "t", label, color=color, fontsize=fontsize)
        return cast("Axes", self)

    def set_llabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the bottom-left vertex label on a ternary axes (``proj='ternary'``).

        Parameters
        ----------
        label : str
            Component label placed at the bottom-left simplex vertex.
        color : str, optional
            Text color override as a CSS/hex string or named color.
        fontsize : float, default 9.5
            Font size in points for the vertex label.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        from .ternary import set_ternary_label

        self._format_meta["llabel"] = str(label)
        set_ternary_label(self, "l", label, color=color, fontsize=fontsize)
        return cast("Axes", self)

    def set_rlabel(
        self, label: str, *, color: str | None = None, fontsize: float = 9.5
    ) -> Axes:
        """Set the bottom-right vertex label on a ternary axes (``proj='ternary'``).

        Parameters
        ----------
        label : str
            Component label placed at the bottom-right simplex vertex.
        color : str, optional
            Text color override as a CSS/hex string or named color.
        fontsize : float, default 9.5
            Font size in points for the vertex label.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        from .ternary import set_ternary_label

        self._format_meta["rlabel"] = str(label)
        set_ternary_label(self, "r", label, color=color, fontsize=fontsize)
        return cast("Axes", self)

    def _live_axes_inversion(self) -> tuple[bool, bool]:
        try:
            inv_x, inv_y = self._handle.axes_inversion(self._id)
            return (bool(inv_x), bool(inv_y))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query axes_inversion from handle: %s", exc)
            return (bool(self._invert_x), bool(self._invert_y))

    def set_xlim(
        self,
        left: object = None,
        right: object = None,
        *,
        emit: bool = True,
        auto: bool | None = None,
        xmin: NumericScalar | ArrayLike | None = None,
        xmax: NumericScalar | ArrayLike | None = None,
    ) -> Axes:
        """Set the horizontal x-axis view limits (supports numeric or datetime bounds).

        Passing ``left > right`` automatically inverts the x-axis direction.

        Parameters
        ----------
        left : float, datetime-like, tuple of 2 bounds, or None, optional
            Lower x-axis bound, or a 2-element ``(left, right)`` sequence when ``right`` is omitted.
        right : float, datetime-like, or None, optional
            Upper x-axis bound (numeric scalar or datetime-like value).
        emit : bool, default True
            Accepted for Matplotlib signature compatibility.
        auto : bool or None, optional
            Accepted for Matplotlib signature compatibility.
        xmin : float, datetime-like, or None, optional
            Keyword alias for ``left`` setting the lower x-axis data bound.
        xmax : float, datetime-like, or None, optional
            Keyword alias for ``right`` setting the upper x-axis data bound.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        if left is None and xmin is not None:
            left = xmin
        if right is None and xmax is not None:
            right = xmax
        if left is None and right is None:
            return cast("Axes", self)
        if right is None and isinstance(left, (tuple, list, np.ndarray)):
            raw_lo, raw_hi = left[0], left[1]
        else:
            raw_lo, raw_hi = left, right
        if raw_lo is None and raw_hi is None:
            return cast("Axes", self)
        has_dt = _mp_data.is_datetime_scalar(raw_lo) or _mp_data.is_datetime_scalar(
            raw_hi
        )
        if raw_lo is None or raw_hi is None:
            cur_lo, cur_hi = self.get_xlim()
            lo = _mp_data.coerce_coord_scalar(raw_lo) if raw_lo is not None else cur_lo
            hi = _mp_data.coerce_coord_scalar(raw_hi) if raw_hi is not None else cur_hi
        else:
            lo = _mp_data.coerce_coord_scalar(raw_lo)
            hi = _mp_data.coerce_coord_scalar(raw_hi)
        fmt_kw = {}
        if has_dt:
            self._is_datetime_x = True
            fmt_kw["xscale"] = "datetime"
        if math.isfinite(lo) and math.isfinite(hi) and lo > hi:
            ordered = (hi, lo)
            self._invert_x = True
            self._auto_inverted_x = True
            fmt_kw["xlim"] = ordered
            fmt_kw["invert_x"] = True
            self._format_meta["xlim"] = ordered
        else:
            ordered = (lo, hi)
            fmt_kw["xlim"] = ordered
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._invert_x = False
                self._auto_inverted_x = False
                self._user_invert_x = False
                fmt_kw["invert_x"] = False
            self._format_meta["xlim"] = ordered
        self._user_xlim = True
        self._handle.format_axes(self._id, **fmt_kw)
        if self._data_insets:
            self._update_data_insets()
        if self._datashade_layers:
            self._refresh_datashade_layers()
        if _is_edit_mode_active(self._figure):
            _record_tracked_artist(
                self._figure,
                kind="xlim",
                axes_id=int(self._id),
                call_method="set_xlim",
                props={"xlim": [float(lo), float(hi)]},
                binding={
                    "slot_kind": "axes_config",
                    "axes_id": int(self._id),
                    "kind": "xlim",
                },
            )
        return cast("Axes", self)

    def get_xlim(self) -> tuple[float, float]:
        """Return the current horizontal x-axis view limits ``(left, right)``.

        Returns
        -------
        tuple of (float, float)
            Two-tuple ``(left, right)`` in data coordinates (reversed when inverted).
        """
        inv_x, _ = self._live_axes_inversion()
        if "xlim" in self._format_meta:
            lo, hi = self._format_meta["xlim"]
            lo_f, hi_f = float(lo), float(hi)
            return (hi_f, lo_f) if (inv_x and lo_f < hi_f) else (lo_f, hi_f)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None and "x_bounds" in ax_lay:
                bx = ax_lay["x_bounds"]
                lo_f, hi_f = float(bx[0]), float(bx[1])
                return (hi_f, lo_f) if (inv_x and lo_f < hi_f) else (lo_f, hi_f)
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug("Failed to read xlim from layout_json: %s", exc)
        return (1.0, 0.0) if inv_x else (0.0, 1.0)

    def set_ylim(
        self,
        bottom: object = None,
        top: object = None,
        *,
        emit: bool = True,
        auto: bool | None = None,
        ymin: NumericScalar | ArrayLike | None = None,
        ymax: NumericScalar | ArrayLike | None = None,
    ) -> Axes:
        """Set the vertical y-axis view limits (supports numeric or datetime bounds).

        Passing ``bottom > top`` automatically inverts the y-axis direction.

        Parameters
        ----------
        bottom : float, datetime-like, tuple of 2 bounds, or None, optional
            Lower y-axis bound, or a 2-element ``(bottom, top)`` sequence when ``top`` is omitted.
        top : float, datetime-like, or None, optional
            Upper y-axis bound (numeric scalar or datetime-like value).
        emit : bool, default True
            Accepted for Matplotlib signature compatibility.
        auto : bool or None, optional
            Accepted for Matplotlib signature compatibility.
        ymin : float, datetime-like, or None, optional
            Keyword alias for ``bottom`` setting the lower y-axis data bound.
        ymax : float, datetime-like, or None, optional
            Keyword alias for ``top`` setting the upper y-axis data bound.

        Returns
        -------
        Axes
            ``self`` for method chaining.
        """
        if bottom is None and ymin is not None:
            bottom = ymin
        if top is None and ymax is not None:
            top = ymax
        if bottom is None and top is None:
            return cast("Axes", self)
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            raw_lo, raw_hi = bottom[0], bottom[1]
        else:
            raw_lo, raw_hi = bottom, top
        if raw_lo is None and raw_hi is None:
            return cast("Axes", self)
        has_dt = _mp_data.is_datetime_scalar(raw_lo) or _mp_data.is_datetime_scalar(
            raw_hi
        )
        if raw_lo is None or raw_hi is None:
            cur_lo, cur_hi = self.get_ylim()
            lo = _mp_data.coerce_coord_scalar(raw_lo) if raw_lo is not None else cur_lo
            hi = _mp_data.coerce_coord_scalar(raw_hi) if raw_hi is not None else cur_hi
        else:
            lo = _mp_data.coerce_coord_scalar(raw_lo)
            hi = _mp_data.coerce_coord_scalar(raw_hi)
        fmt_kw = {}
        if has_dt:
            self._is_datetime_y = True
            fmt_kw["yscale"] = "datetime"
        if math.isfinite(lo) and math.isfinite(hi) and lo > hi:
            ordered = (hi, lo)
            self._invert_y = True
            self._auto_inverted_y = True
            fmt_kw["ylim"] = ordered
            fmt_kw["invert_y"] = True
            self._format_meta["ylim"] = ordered
        else:
            ordered = (lo, hi)
            fmt_kw["ylim"] = ordered
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._invert_y = False
                self._auto_inverted_y = False
                self._user_invert_y = False
                fmt_kw["invert_y"] = False
            self._format_meta["ylim"] = ordered
        self._user_ylim = True
        self._handle.format_axes(self._id, **fmt_kw)
        if self._data_insets:
            self._update_data_insets()
        if self._datashade_layers:
            self._refresh_datashade_layers()
        if _is_edit_mode_active(self._figure):
            _record_tracked_artist(
                self._figure,
                kind="ylim",
                axes_id=int(self._id),
                call_method="set_ylim",
                props={"ylim": [float(lo), float(hi)]},
                binding={
                    "slot_kind": "axes_config",
                    "axes_id": int(self._id),
                    "kind": "ylim",
                },
            )
        return cast("Axes", self)

    def get_ylim(self) -> tuple[float, float]:
        """Return the current vertical y-axis view limits ``(bottom, top)``.

        Returns
        -------
        tuple of (float, float)
            Two-tuple ``(bottom, top)`` in data coordinates (reversed when inverted).
        """
        _, inv_y = self._live_axes_inversion()
        if "ylim" in self._format_meta:
            lo, hi = self._format_meta["ylim"]
            lo_f, hi_f = float(lo), float(hi)
            return (hi_f, lo_f) if (inv_y and lo_f < hi_f) else (lo_f, hi_f)
        try:
            layout = json.loads(self._handle.layout_json())
            ax_lay = _find_axes_layout_entry(layout, self._id)
            if ax_lay is not None and "y_bounds" in ax_lay:
                by = ax_lay["y_bounds"]
                lo_f, hi_f = float(by[0]), float(by[1])
                return (hi_f, lo_f) if (inv_y and lo_f < hi_f) else (lo_f, hi_f)
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug("Failed to read ylim from layout_json: %s", exc)
        return (1.0, 0.0) if inv_y else (0.0, 1.0)
