"""Legends, colorbars, annotations, patches, panels, insets, twins, and secondary axes methods for Plotato Axes."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import data as _mp_data
from ._axes_helpers import (
    _INSET_COLORBAR_LOCS,
    _VALID_EXTEND,
    Mappable,
    _ArtistHandle,
    _classify_transform,
    _coerce_colorbar_length,
    _coerce_colorbar_width_pt,
    _coerce_fontsize_pt,
    _coerce_handle_color,
    _coerce_single_color,
    _coerce_unit_in,
    _coerce_unit_pt,
    _color_obj_to_hex,
    _compute_nice_ticks,
    _extract_formatter_spec,
    _extract_locator_spec,
    _find_axes_layout_entry,
    _format_nice_tick,
    _normalize_guide_loc,
    _prefix_alt_kwargs,
    _resolve_text_style,
    _TextProxy,
    _unwrap_plotato_spec,
    _validate_transform_object,
    _validate_transform_owner,
)
from ._typing import LegendLoc, PanelSide
from .colors import Colormap, parse_color_rgba, rgba_to_hex, set_alpha
from .rc import rc
from .units import edges as _compute_edges
from .units import units as _units
from .wcs import _is_skycoord, _is_wcs_transform, transform_xy_for_wcs

if TYPE_CHECKING:
    from .axes import Axes


class _AxesGuidesMixin:
    """Legends, colorbars, annotations, patches, panels, insets, twins, and secondary axes methods for Plotato Axes."""

    def add_rect(
        self,
        x_or_xy: float | tuple[float, float],
        y_or_width: float,
        width_or_height: float,
        height: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a rectangle patch in data coordinates.

        Accepts either ``add_rect((x, y), width, height)`` or ``add_rect(x, y, width, height)``.

        Parameters
        ----------
        x_or_xy : float or tuple of (float, float)
            Lower-left x-coordinate, or a 2-element ``(x, y)`` anchor tuple.
        y_or_width : float
            Lower-left y-coordinate (when 4 positional args are given) or rectangle width
            (when ``x_or_xy`` is a 2-tuple).
        width_or_height : float
            Rectangle width (4-arg form) or rectangle height (3-arg form).
        height : float, optional
            Rectangle height when calling the 4-argument form ``(x, y, width, height)``.
        facecolor : str, optional
            Interior fill color as a CSS/hex string or named color.
        color : str, optional
            Shorthand alias for ``facecolor``.
        edgecolor : str, optional
            Border stroke color as a CSS/hex string or named color.
        edgewidth : float, optional
            Border stroke width in points.
        linewidth : float, optional
            Alias for ``edgewidth``.
        alpha : float, default 1.0
            Opacity in ``[0, 1]`` for the rectangle fill and edge.
        hatch : str, optional
            Hatch pattern string (e.g. ``"/"``, ``"\\\\"``, ``"x"``, ``"."``).
        zorder : int or float, optional
            Drawing stack order relative to other series and patches.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.sin(t), color="#2563eb")
        >>> ax.add_rect(2.0, -0.8, 3.0, 1.6, facecolor="#f59e0b", edgecolor="#b45309", alpha=0.25)
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(x_or_xy, (tuple, list, np.ndarray)):
            rx, ry = float(x_or_xy[0]), float(x_or_xy[1])
            rw, rh = float(y_or_width), float(width_or_height)
        else:
            if height is None:
                raise TypeError(
                    "add_rect(x, y, width, height) requires 4 positional arguments"
                )
            rx, ry = float(x_or_xy), float(y_or_width)
            rw, rh = float(width_or_height), float(height)
        self._handle.add_rect(
            self._id,
            rx,
            ry,
            rw,
            rh,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return self

    def add_circle(
        self,
        cx_or_xy: float | tuple[float, float],
        cy_or_radius: float,
        radius: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a circle patch in data coordinates.

        Accepts either ``add_circle((cx, cy), radius)`` or ``add_circle(cx, cy, radius)``.

        Parameters
        ----------
        cx_or_xy : float or tuple of (float, float)
            Center x-coordinate, or a 2-element ``(cx, cy)`` center tuple.
        cy_or_radius : float
            Center y-coordinate (3-arg form) or circle radius (2-arg tuple form).
        radius : float, optional
            Circle radius in data units when calling the 3-argument form ``(cx, cy, radius)``.
        facecolor : str, optional
            Interior fill color as a CSS/hex string or named color.
        color : str, optional
            Shorthand alias for ``facecolor``.
        edgecolor : str, optional
            Border stroke color as a CSS/hex string or named color.
        edgewidth : float, optional
            Border stroke width in points.
        linewidth : float, optional
            Alias for ``edgewidth``.
        alpha : float, default 1.0
            Opacity in ``[0, 1]`` for the circle patch.
        hatch : str, optional
            Optional hatch pattern string (e.g. ``"/"``, ``"x"``).
        zorder : int or float, optional
            Drawing stack order relative to other artists.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(5)
        >>> pts = rng.normal(0.0, 0.4, size=(40, 2))
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(pts[:, 0], pts[:, 1], s=18, color="#2563eb")
        >>> ax.add_circle((0.0, 0.0), 1.0, facecolor="none", edgecolor="#dc2626", linewidth=1.2)
        >>> ax.axis("equal")
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(cx_or_xy, (tuple, list, np.ndarray)):
            cx, cy = float(cx_or_xy[0]), float(cx_or_xy[1])
            rad = float(cy_or_radius)
        else:
            if radius is None:
                raise TypeError(
                    "add_circle(cx, cy, radius) requires 3 positional arguments"
                )
            cx, cy = float(cx_or_xy), float(cy_or_radius)
            rad = float(radius)
        self._handle.add_circle(
            self._id,
            cx,
            cy,
            rad,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return self

    def add_polygon(
        self,
        points: Any,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        hatch: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Add a closed polygon patch from ``(N, 2)`` vertex coordinates in data space.

        Parameters
        ----------
        points : array-like of shape (N, 2)
            Sequence or 2D NumPy array of ``(x, y)`` polygon vertices in data coordinates
            (automatically closed between the last and first vertex).
        facecolor : str, optional
            Interior fill color as a CSS/hex string or named color.
        color : str, optional
            Shorthand alias for ``facecolor``.
        edgecolor : str, optional
            Border stroke color as a CSS/hex string or named color.
        edgewidth : float, optional
            Border stroke width in points.
        linewidth : float, optional
            Alias for ``edgewidth``.
        alpha : float, default 1.0
            Opacity in ``[0, 1]`` for the polygon fill and edge.
        hatch : str, optional
            Optional hatch pattern string (e.g. ``"/"``, ``"+"``).
        zorder : int or float, optional
            Drawing stack order relative to other artists.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> angles = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
        >>> hex_pts = np.column_stack([np.cos(angles), np.sin(angles)])
        >>> fig, ax = plt.subplots()
        >>> ax.add_polygon(hex_pts, facecolor="#0f766e", edgecolor="#134e4a", alpha=0.35)
        >>> ax.format(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
        >>> assert len(fig.to_svg()) > 0
        """
        pts = np.asarray(points, dtype=np.float64)
        self._handle.add_polygon(
            self._id,
            pts,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
            hatch=hatch,
            zorder=round(float(zorder)) if zorder is not None else None,
        )
        return self

    def text(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        s: str | None = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        font_size: float | str | None = None,
        size: float | str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        va: str | None = None,
        verticalalignment: str | None = None,
        weight: str | None = None,
        fontweight: str | None = None,
        fontstyle: str | None = None,
        style: str | None = None,
        linespacing: float | None = None,
        align: str | None = None,
        transform: Any = None,
        in_axes_fraction: bool | None = None,
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add styled text at ``(x, y)`` in data, axes-fraction, figure, or WCS world coordinates.

        Parameters
        ----------
        *args : float or str
            Positional ``(x, y, s)`` (or barycentric ``(t, l, r, s)`` on ternary axes).
        x : float or datetime-like, optional
            Horizontal text anchor coordinate in ``transform`` units.
        y : float or datetime-like, optional
            Vertical text anchor coordinate in ``transform`` units.
        s : str, optional
            Text string to render (supports Plotato mathtext and Typst markup).
        color : str, optional
            Text fill color as a CSS/hex string or named color.
        fontsize : float or str, optional
            Font size in points or named size (``"small"``, ``"medium"``, ``"large"``).
        font_size : float or str, optional
            Snake-case alias for ``fontsize``.
        size : float or str, optional
            Matplotlib-compatible alias for ``fontsize``.
        ha : {'left', 'center', 'right'}, optional
            Horizontal alignment relative to ``x``.
        horizontalalignment : {'left', 'center', 'right'}, optional
            Matplotlib-compatible alias for ``ha``.
        va : {'bottom', 'center', 'top', 'baseline'}, optional
            Vertical alignment relative to ``y``.
        verticalalignment : {'bottom', 'center', 'top', 'baseline'}, optional
            Matplotlib-compatible alias for ``va``.
        weight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``).
        fontweight : str, optional
            Matplotlib-compatible alias for ``weight``.
        fontstyle : {'normal', 'italic', 'oblique'}, optional
            Font slant style.
        style : {'normal', 'italic', 'oblique'}, optional
            Alias for ``fontstyle``.
        linespacing : float, optional
            Line-height multiplier for multi-line text blocks.
        align : {'left', 'center', 'right'}, optional
            Explicit horizontal alignment override taking precedence over ``ha``.
        transform : {'data', 'axes', 'figure'} or Transform, optional
            Coordinate system interpreting ``(x, y)`` (e.g. ``ax.transData``,
            ``ax.transAxes``, ``ax.get_xaxis_transform()``, ``fig.transFigure``, or
            a WCS world transform). Defaults to ``"data"``.
        in_axes_fraction : bool, optional
            Explicit boolean shorthand placing ``(x, y)`` in normalized ``[0, 1]`` axes
            coordinates when ``True``.
        rotation : float or str, optional
            Counter-clockwise rotation angle in degrees, or ``"horizontal"`` / ``"vertical"``.
        rotation_deg : float, optional
            Explicit counter-clockwise rotation angle in degrees.
        border : bool, optional
            Draw a contrasting halo/outline around text glyphs.
        bordercolor : str, optional
            Color of the text border halo when ``border=True``.
        borderwidth : float, optional
            Stroke width in points of the text border halo.
        bbox : bool or dict, optional
            When ``True`` or a Matplotlib-style dict (``facecolor``, ``edgecolor``,
            ``alpha``, ``pad``, ``boxstyle``), draw a background box behind the text.
        bboxcolor : str, optional
            Fill color for the text background box.
        bboxalpha : float, optional
            Opacity in ``[0, 1]`` for the text background box.
        bboxpad : float, optional
            Padding in points around the text inside the background box.
        clip_on : bool, optional
            Clip text rendering strictly to the axes plot box when ``True``.
        **extra_kwargs : Any
            Additional Matplotlib compatibility options such as ``fontfamily`` or ``fontname``.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> y = np.exp(-((x - 3.0) / 0.8) ** 2)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y, color="#2563eb")
        >>> ax.text(0.5, 0.88, "Peak ($x_0 = 3.0$)", transform="axes", ha="center", weight="bold")
        >>> assert len(ax.texts) == 1
        """
        if not _is_wcs_transform(transform):
            _validate_transform_object(
                transform, target_ax=self, target_fig=self._figure
            )
        tf_kind, tf_owner = (
            (None, None)
            if _is_wcs_transform(transform)
            else _classify_transform(transform, target_ax=self, target_fig=self._figure)
        )
        if tf_kind is not None:
            _validate_transform_owner(
                tf_kind, tf_owner, target_ax=self, target_fig=self._figure
            )

        if args:
            if (
                self._is_ternary
                and len(args) >= 4
                and tf_kind not in ("axes", "figure")
                and not in_axes_fraction
            ):
                tx_arr, ty_arr = self._project_ternary(args[0], args[1], args[2])
                x, y, s = (
                    float(np.asarray(tx_arr).ravel()[0]),
                    float(np.asarray(ty_arr).ravel()[0]),
                    str(args[3]),
                )
            else:
                if len(args) >= 1 and x is None:
                    x = args[0]
                if len(args) >= 2 and y is None:
                    y = args[1]
                if len(args) >= 3 and s is None:
                    s = args[2]
        if x is None or y is None or s is None:
            raise TypeError("text() requires (x, y, s) or (t, l, r, s) on ternary axes")

        target_ax_obj = (
            tf_owner
            if (
                tf_owner is not None
                and tf_kind in ("data", "axes", "xaxis", "yaxis")
                and getattr(tf_owner, "_handle", None) is self._handle
            )
            else self
        )
        blended_record: dict[str, Any] | None = None
        is_figure_tf = (in_axes_fraction is None or not in_axes_fraction) and (
            tf_kind == "figure"
        )
        if _is_wcs_transform(transform):
            px_arr, py_arr = transform_xy_for_wcs(self, x, y, transform)
            tx, ty = float(px_arr[0]), float(py_arr[0])
            frac = False
        elif is_figure_tf:
            tx, ty = float(x), float(y)
            frac = False
        elif in_axes_fraction is not None:
            frac = bool(in_axes_fraction)
            if frac:
                tx, ty = float(x), float(y)
            else:
                tx = _mp_data.coerce_coord_scalar(x)
                ty = _mp_data.coerce_coord_scalar(y)
        elif tf_kind == "axes":
            frac = True
            tx, ty = float(x), float(y)
        elif tf_kind in ("xaxis", "yaxis"):
            from .annotate_helpers import resolve_coord as _resolve_coord

            frac = False
            coord_pair = (
                ("data", "axes fraction")
                if tf_kind == "xaxis"
                else ("axes fraction", "data")
            )
            tx, ty = _resolve_coord(target_ax_obj, (x, y), coord_pair)
            raw_x_val = (
                _mp_data.coerce_coord_scalar(x) if tf_kind == "xaxis" else float(x)
            )
            raw_y_val = (
                float(y) if tf_kind == "xaxis" else _mp_data.coerce_coord_scalar(y)
            )
            blended_record = {
                "owner_handle": self._handle,
                "kind": tf_kind,
                "raw_x": raw_x_val,
                "raw_y": raw_y_val,
                "layout_key": None,
            }
        elif tf_kind == "data":
            frac = False
            tx = _mp_data.coerce_coord_scalar(x)
            ty = _mp_data.coerce_coord_scalar(y)
        elif transform is not None and callable(getattr(transform, "transform", None)):
            frac = False
            px_pt = np.asarray(
                transform.transform((float(x), float(y))), dtype=np.float64
            ).ravel()
            inv_pt = np.asarray(
                self.transData.inverted().transform(px_pt[:2]), dtype=np.float64
            ).ravel()
            tx, ty = float(inv_pt[0]), float(inv_pt[1])
        else:
            frac = False
            tx = _mp_data.coerce_coord_scalar(x)
            ty = _mp_data.coerce_coord_scalar(y)
        eff_fs_raw = (
            font_size
            if font_size is not None
            else (fontsize if fontsize is not None else size)
        )
        eff_fs = _coerce_fontsize_pt(eff_fs_raw)
        eff_align = (
            align
            if align is not None
            else (ha if ha is not None else horizontalalignment)
        )
        eff_valign = va if va is not None else verticalalignment
        eff_weight = fontweight if fontweight is not None else weight
        style_kw = _resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            fontstyle=fontstyle,
            style=style,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
            fontsize=eff_fs,
        )
        if is_figure_tf:
            fig_style_kw = {
                k: v
                for k, v in style_kw.items()
                if k not in ("bbox_radius_pt", "bbox_linewidth")
            }
            self._handle.add_figure_annotation(
                str(s),
                float(tx),
                float(ty),
                color=color,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                **fig_style_kw,
            )
        else:
            ann_idx_before: int | None = None
            if blended_record is not None and (
                hasattr(self._handle, "spec_meta_json")
                or hasattr(self._handle, "to_json")
            ):
                try:
                    raw_json = (
                        self._handle.spec_meta_json()
                        if hasattr(self._handle, "spec_meta_json")
                        else self._handle.to_json()
                    )
                    spec_doc = json.loads(raw_json)
                    from .annotate_helpers import _find_axes_spec_entry

                    ax_sp = _find_axes_spec_entry(spec_doc, int(target_ax_obj._id))
                    if ax_sp is not None and isinstance(ax_sp.get("annotations"), list):
                        ann_idx_before = len(ax_sp["annotations"])
                except Exception:
                    ann_idx_before = None
            self._handle.add_annotation(
                target_ax_obj._id,
                str(s),
                tx,
                ty,
                color=color,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                in_axes_fraction=frac,
                clip_on=bool(clip_on) if clip_on is not None else None,
                **style_kw,
            )
            if blended_record is not None and ann_idx_before is not None:
                from .annotate_helpers import _register_blended_annotation_record

                blended_record["ann_idx"] = ann_idx_before
                _register_blended_annotation_record(target_ax_obj, blended_record)
        txt_proxy = _TextProxy(
            str(s),
            position=(tx, ty),
            fontfamily=extra_kwargs.get("fontfamily", extra_kwargs.get("family")),
            fontname=extra_kwargs.get("fontname", extra_kwargs.get("name")),
        )
        if color is not None:
            txt_proxy.set_color(color)
        if eff_fs is not None:
            txt_proxy.set_fontsize(eff_fs)
        if eff_align is not None:
            txt_proxy.set_ha(eff_align)
        if eff_valign is not None:
            txt_proxy.set_va(eff_valign)
        if eff_weight is not None:
            txt_proxy.set_fontweight(eff_weight)
        if rotation is not None or rotation_deg is not None:
            txt_proxy.set_rotation(
                rotation_deg if rotation_deg is not None else rotation
            )
        self.texts.append(txt_proxy)
        return self

    def card(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        title: str | None = None,
        body: str | None = None,
        subtitle: str | None = None,
        footer: str | None = None,
        radius: float = 0.06,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        accent: str | None = None,
        accent_side: str | None = "left",
        title_color: str | None = None,
        body_color: str | None = None,
        subtitle_color: str | None = None,
        title_size: float = 10.0,
        body_size: float = 8.6,
        subtitle_size: float = 7.6,
        pad: float = 0.09,
        divider: bool = True,
        shadow: bool = False,
        alpha: float = 0.96,
        linewidth: float = 0.95,
        coords: str = "data",
        wrap_chars: int | None = None,
        zorder: int = 20,
    ) -> Any:
        """Draw a rounded-rectangle callout card with title, optional divider, and wrapped body text.

        Parameters
        ----------
        x : float
            Lower-left x-coordinate of the card in ``coords`` units.
        y : float
            Lower-left y-coordinate of the card in ``coords`` units.
        width : float
            Card width in ``coords`` units.
        height : float
            Card height in ``coords`` units.
        title : str, optional
            Bold header line displayed at the top of the card.
        body : str, optional
            Wrapped body text rendered below the header/divider.
        subtitle : str, optional
            Secondary subtitle line displayed beneath ``title``.
        footer : str, optional
            Compact footer text pinned near the bottom edge of the card.
        radius : float, default 0.06
            Corner rounding radius as a fraction of the smaller card dimension.
        facecolor : str, optional
            Card background fill color (CSS/hex string).
        edgecolor : str, optional
            Card border stroke color (CSS/hex string).
        accent : str, optional
            Optional accent stripe color drawn along ``accent_side``.
        accent_side : {'left', 'top', 'right', 'bottom'} or None, default 'left'
            Edge receiving the colored accent bar when ``accent`` is set.
        title_color : str, optional
            Text color override for ``title``.
        body_color : str, optional
            Text color override for ``body``.
        subtitle_color : str, optional
            Text color override for ``subtitle`` and ``footer``.
        title_size : float, default 10.0
            Font size in points for ``title``.
        body_size : float, default 8.6
            Font size in points for ``body``.
        subtitle_size : float, default 7.6
            Font size in points for ``subtitle`` and ``footer``.
        pad : float, default 0.09
            Internal text padding as a fraction of card dimensions.
        divider : bool, default True
            Draw a thin horizontal rule separating header and body sections.
        shadow : bool, default False
            Render a subtle drop shadow behind the card.
        alpha : float, default 0.96
            Opacity in ``[0, 1]`` for the card background fill.
        linewidth : float, default 0.95
            Border stroke width in points.
        coords : {'data', 'axes'}, default 'data'
            Coordinate space for ``(x, y, width, height)``.
        wrap_chars : int, optional
            Maximum character count per wrapped body line (auto-estimated if omitted).
        zorder : int, default 20
            Drawing stack order placing the card above plotted data.

        Returns
        -------
        CardHandle
            Handle containing the card geometry, coordinates, and text metadata.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.3 * t), color="#2563eb")
        >>> card = ax.card(0.55, 0.55, 0.4, 0.36, title="Fit Summary", body="tau = 3.33 s", coords="axes")
        >>> assert card.title == "Fit Summary"
        """
        from .card import draw_card as _draw_card

        return _draw_card(
            self,
            x,
            y,
            width,
            height,
            title=title,
            body=body,
            subtitle=subtitle,
            footer=footer,
            radius=radius,
            facecolor=facecolor,
            edgecolor=edgecolor,
            accent=accent,
            accent_side=accent_side,
            title_color=title_color,
            body_color=body_color,
            subtitle_color=subtitle_color,
            title_size=title_size,
            body_size=body_size,
            subtitle_size=subtitle_size,
            pad=pad,
            divider=divider,
            shadow=shadow,
            alpha=alpha,
            linewidth=linewidth,
            coords=coords,
            wrap_chars=wrap_chars,
            zorder=zorder,
        )

    def annotate(
        self,
        text: str,
        xy: Any,
        xytext: Any = None,
        arrowprops: dict[str, Any] | None = None,
        *,
        xycoords: Any = "data",
        textcoords: Any = None,
        color: str | None = None,
        fontsize: float | str | None = None,
        font_size: float | str | None = None,
        size: float | str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        va: str | None = None,
        verticalalignment: str | None = None,
        weight: str | None = None,
        fontweight: str | None = None,
        fontstyle: str | None = None,
        style: str | None = None,
        linespacing: float | None = None,
        align: str | None = None,
        transform: Any = None,
        in_axes_fraction: bool = False,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 6.0,
        head_width: float = 4.0,
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Annotate a data or axes point ``xy`` with text and an optional styled arrow.

        Parameters
        ----------
        text : str
            Annotation label string (supports Plotato mathtext and Typst markup).
        xy : tuple of (float, float) or SkyCoord
            Target point coordinates in ``xycoords`` (or a SkyCoord when using a WCS transform).
        xytext : tuple of (float, float) or SkyCoord, optional
            Text anchor coordinates in ``textcoords`` (defaults to ``xy``).
        arrowprops : dict, optional
            Arrow styling dictionary (e.g. ``color``, ``lw``/``linewidth``,
            ``arrowstyle``, ``connectionstyle``, ``head_length``, ``head_width``, ``shrinkA``, ``shrinkB``).
        xycoords : str, tuple, or Transform, default 'data'
            Coordinate system for ``xy`` (e.g. ``"data"``, ``"axes fraction"``,
            ``"figure fraction"``, or a transform object).
        textcoords : str, tuple, or Transform, optional
            Coordinate system for ``xytext`` (e.g. ``"offset points"``, ``"axes fraction"``,
            or ``"data"``; defaults to ``xycoords``).
        color : str, optional
            Text fill color as a CSS/hex string or named color.
        fontsize : float or str, optional
            Font size in points or named size string.
        font_size : float or str, optional
            Snake-case alias for ``fontsize``.
        size : float or str, optional
            Matplotlib-compatible alias for ``fontsize``.
        ha : {'left', 'center', 'right'}, optional
            Horizontal text alignment relative to ``xytext``.
        horizontalalignment : {'left', 'center', 'right'}, optional
            Matplotlib-compatible alias for ``ha``.
        va : {'bottom', 'center', 'top', 'baseline'}, optional
            Vertical text alignment relative to ``xytext``.
        verticalalignment : {'bottom', 'center', 'top', 'baseline'}, optional
            Matplotlib-compatible alias for ``va``.
        weight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``).
        fontweight : str, optional
            Matplotlib-compatible alias for ``weight``.
        fontstyle : {'normal', 'italic', 'oblique'}, optional
            Font slant style.
        style : {'normal', 'italic', 'oblique'}, optional
            Alias for ``fontstyle``.
        linespacing : float, optional
            Line-height multiplier for multi-line annotations.
        align : {'left', 'center', 'right'}, optional
            Explicit horizontal alignment override taking precedence over ``ha``.
        transform : Transform, optional
            Optional coordinate transform overriding ``xycoords`` when ``xycoords="data"``.
        in_axes_fraction : bool, default False
            Interpret ``xy`` and ``xytext`` in normalized ``[0, 1]`` axes fraction when ``True``.
        linewidth : float, optional
            Arrow shaft stroke width in points (overrides ``arrowprops["lw"]``).
        lw : float, optional
            Shorthand alias for ``linewidth``.
        head_length : float, default 6.0
            Default arrowhead length in points when omitted from ``arrowprops``.
        head_width : float, default 4.0
            Default arrowhead width in points when omitted from ``arrowprops``.
        rotation : float or str, optional
            Counter-clockwise text rotation in degrees or orientation keyword.
        rotation_deg : float, optional
            Explicit counter-clockwise text rotation in degrees.
        border : bool, optional
            Draw a contrasting halo around annotation text glyphs.
        bordercolor : str, optional
            Color of the text border halo when ``border=True``.
        borderwidth : float, optional
            Stroke width in points of the text border halo.
        bbox : bool or dict, optional
            Background callout box toggle or Matplotlib-style dict.
        bboxcolor : str, optional
            Fill color for the annotation background box.
        bboxalpha : float, optional
            Opacity in ``[0, 1]`` for the annotation background box.
        bboxpad : float, optional
            Padding in points around the annotation text inside its box.
        clip_on : bool, optional
            Clip annotation rendering to the axes plot box when ``True``.
        **extra_kwargs : Any
            Additional Matplotlib compatibility options.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> y = np.sin(x) * np.exp(-0.2 * x)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y, color="#2563eb")
        >>> idx = int(np.argmax(y))
        >>> ax.annotate("Peak", xy=(x[idx], y[idx]), xytext=(x[idx] + 1.0, y[idx] + 0.15), arrowprops={"color": "#111827"})
        >>> assert len(fig.to_svg()) > 0
        """
        from .annotate_helpers import draw_styled_arrow as _draw_styled_arrow
        from .annotate_helpers import resolve_coord as _resolve_coord

        fs_raw = (
            font_size
            if font_size is not None
            else (fontsize if fontsize is not None else size)
        )
        fs = _coerce_fontsize_pt(fs_raw)
        eff_ha = (
            align
            if align is not None
            else (ha if ha is not None else horizontalalignment)
        )
        eff_va = va if va is not None else verticalalignment
        eff_weight_raw = fontweight if fontweight is not None else weight
        eff_weight = str(eff_weight_raw) if eff_weight_raw is not None else None
        eff_in_axes_frac = bool(in_axes_fraction)
        eff_xycoords: Any = xycoords
        if (
            transform is not None
            and not _is_wcs_transform(transform)
            and xycoords == "data"
            and not eff_in_axes_frac
        ):
            eff_xycoords = transform
        eff_textcoords: Any = textcoords if textcoords is not None else eff_xycoords

        direct_fig_ann = False
        direct_target_ax = self
        blended_record: dict[str, Any] | None = None

        if _is_wcs_transform(transform):
            if _is_skycoord(xy):
                px_arr, py_arr = transform_xy_for_wcs(self, xy, None, transform)
            else:
                px_arr, py_arr = transform_xy_for_wcs(self, xy[0], xy[1], transform)
            xy_resolved = (float(px_arr[0]), float(py_arr[0]))
            if xytext is not None:
                if _is_skycoord(xytext):
                    tx_arr, ty_arr = transform_xy_for_wcs(self, xytext, None, transform)
                else:
                    tx_arr, ty_arr = transform_xy_for_wcs(
                        self, xytext[0], xytext[1], transform
                    )
                xytext_resolved: tuple[float, float] | None = (
                    float(tx_arr[0]),
                    float(ty_arr[0]),
                )
            else:
                xytext_resolved = None
        else:
            if arrowprops is None:
                anchor_pt = xytext if xytext is not None else xy
                anchor_coords = eff_textcoords if xytext is not None else eff_xycoords
                _validate_transform_object(
                    anchor_coords, target_ax=self, target_fig=self._figure
                )
                akind, aowner = _classify_transform(
                    anchor_coords, target_ax=self, target_fig=self._figure
                )
                if akind is not None:
                    _validate_transform_owner(
                        akind, aowner, target_ax=self, target_fig=self._figure
                    )
                if akind == "figure" and not eff_in_axes_frac:
                    direct_fig_ann = True
                    xy_resolved = (float(anchor_pt[0]), float(anchor_pt[1]))
                    xytext_resolved = xy_resolved
                elif akind == "axes" and not isinstance(anchor_coords, (tuple, list)):
                    if (
                        aowner is not None
                        and getattr(aowner, "_handle", None) is self._handle
                    ):
                        direct_target_ax = aowner
                    eff_in_axes_frac = True
                    xy_resolved = (float(anchor_pt[0]), float(anchor_pt[1]))
                    xytext_resolved = xy_resolved
                elif akind in ("xaxis", "yaxis"):
                    if (
                        aowner is not None
                        and getattr(aowner, "_handle", None) is self._handle
                    ):
                        direct_target_ax = aowner
                    xy_resolved = _resolve_coord(
                        direct_target_ax,
                        anchor_pt,
                        ("data", "axes fraction")
                        if akind == "xaxis"
                        else ("axes fraction", "data"),
                    )
                    xytext_resolved = xy_resolved
                    eff_in_axes_frac = False
                    blended_record = {
                        "owner_handle": self._handle,
                        "kind": akind,
                        "raw_x": (
                            _mp_data.coerce_coord_scalar(anchor_pt[0])
                            if akind == "xaxis"
                            else float(anchor_pt[0])
                        ),
                        "raw_y": (
                            float(anchor_pt[1])
                            if akind == "xaxis"
                            else _mp_data.coerce_coord_scalar(anchor_pt[1])
                        ),
                        "layout_key": None,
                    }
                else:
                    if eff_xycoords == "data" and not eff_in_axes_frac:
                        xy_resolved = (
                            _mp_data.coerce_coord_scalar(xy[0]),
                            _mp_data.coerce_coord_scalar(xy[1]),
                        )
                    elif eff_xycoords == "data" and eff_in_axes_frac:
                        xy_resolved = (float(xy[0]), float(xy[1]))
                    else:
                        xy_resolved = _resolve_coord(self, xy, eff_xycoords)
                        eff_in_axes_frac = False
                    if xytext is not None:
                        if eff_textcoords == "data" and not eff_in_axes_frac:
                            xytext_resolved = (
                                _mp_data.coerce_coord_scalar(xytext[0]),
                                _mp_data.coerce_coord_scalar(xytext[1]),
                            )
                        elif eff_textcoords == "data" and eff_in_axes_frac:
                            xytext_resolved = (float(xytext[0]), float(xytext[1]))
                        else:
                            xytext_resolved = _resolve_coord(
                                self, xytext, eff_textcoords, ref_xy=xy_resolved
                            )
                            eff_in_axes_frac = False
                    else:
                        xytext_resolved = None
            else:
                if eff_xycoords == "data" and not eff_in_axes_frac:
                    xy_resolved = (
                        _mp_data.coerce_coord_scalar(xy[0]),
                        _mp_data.coerce_coord_scalar(xy[1]),
                    )
                elif eff_xycoords == "data" and eff_in_axes_frac:
                    xy_resolved = _resolve_coord(self, xy, "axes fraction")
                    eff_in_axes_frac = False
                else:
                    xy_resolved = _resolve_coord(self, xy, eff_xycoords)
                    eff_in_axes_frac = False
                if xytext is not None:
                    if eff_textcoords == "data" and not eff_in_axes_frac:
                        xytext_resolved = (
                            _mp_data.coerce_coord_scalar(xytext[0]),
                            _mp_data.coerce_coord_scalar(xytext[1]),
                        )
                    else:
                        xytext_resolved = _resolve_coord(
                            self, xytext, eff_textcoords, ref_xy=xy_resolved
                        )
                        eff_in_axes_frac = False
                else:
                    xytext_resolved = None

        style_kw = _resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            fontstyle=fontstyle,
            style=style,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
            fontsize=fs,
        )

        if arrowprops is not None:
            props = dict(arrowprops)
            tx, ty = xytext_resolved if xytext_resolved is not None else xy_resolved
            arrow_lw = (
                linewidth
                if linewidth is not None
                else (lw if lw is not None else props.get("lw", props.get("linewidth")))
            )
            props.setdefault("head_length", props.get("headlength", head_length))
            props.setdefault("head_width", props.get("headwidth", head_width))
            _draw_styled_arrow(
                self,
                xy_resolved,
                (tx, ty),
                props,
                text=str(text) if text else None,
                color=color,
                fontsize=float(fs) if fs is not None else None,
                linewidth=float(arrow_lw) if arrow_lw is not None else None,
                ha=eff_ha,
                va=eff_va,
                font_weight=eff_weight,
                linespacing=float(linespacing) if linespacing is not None else None,
                bbox_kw=style_kw if style_kw else None,
            )
            return self

        tx, ty = xytext_resolved if xytext_resolved is not None else xy_resolved
        if direct_fig_ann:
            fig_style_kw = {
                k: v
                for k, v in style_kw.items()
                if k not in ("bbox_radius_pt", "bbox_linewidth")
            }
            self._handle.add_figure_annotation(
                str(text),
                float(tx),
                float(ty),
                color=color,
                font_size=fs,
                align=eff_ha,
                valign=eff_va,
                font_weight=eff_weight,
                linespacing=float(linespacing) if linespacing is not None else None,
                **fig_style_kw,
            )
            return self

        ann_idx_before: int | None = None
        if blended_record is not None and (
            hasattr(self._handle, "spec_meta_json") or hasattr(self._handle, "to_json")
        ):
            try:
                raw_json = (
                    self._handle.spec_meta_json()
                    if hasattr(self._handle, "spec_meta_json")
                    else self._handle.to_json()
                )
                spec_doc = json.loads(raw_json)
                from .annotate_helpers import _find_axes_spec_entry

                ax_sp = _find_axes_spec_entry(spec_doc, int(direct_target_ax._id))
                if ax_sp is not None and isinstance(ax_sp.get("annotations"), list):
                    ann_idx_before = len(ax_sp["annotations"])
            except Exception:
                ann_idx_before = None

        self._handle.add_annotation(
            direct_target_ax._id,
            str(text),
            tx,
            ty,
            color=color,
            font_size=fs,
            align=eff_ha,
            valign=eff_va,
            font_weight=eff_weight,
            linespacing=float(linespacing) if linespacing is not None else None,
            in_axes_fraction=eff_in_axes_frac,
            clip_on=bool(clip_on) if clip_on is not None else None,
            **style_kw,
        )
        if blended_record is not None and ann_idx_before is not None:
            from .annotate_helpers import _register_blended_annotation_record

            blended_record["ann_idx"] = ann_idx_before
            _register_blended_annotation_record(direct_target_ax, blended_record)
        return self

    def twinx(self, **kwargs: Any) -> Axes:
        """Create a twin axes sharing the X-axis with an independent right-hand Y-axis.

        Parameters
        ----------
        **kwargs : Any
            Optional UltraPlot ``alty(...)`` formatting kwargs (``ylabel``, ``ylim``,
            ``color``, ``yscale``, ``ylocator``, ``yformatter``, ``labelcolor``).

        Returns
        -------
        Axes
            Newly created twin ``Axes`` sharing this axes' X limits.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 24.0, 100)
        >>> temp = 18.0 + 6.0 * np.sin(2.0 * np.pi * t / 24.0)
        >>> pres = 1013.0 - 4.0 * np.cos(2.0 * np.pi * t / 24.0)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, temp, color="#dc2626")
        >>> ax2 = ax.twinx(ylabel="Pressure ($P$, hPa)")
        >>> ax2.plot(t, pres, color="#2563eb")
        >>> assert len(fig.to_svg()) > 0
        """
        try:
            twin_id = self._handle.create_twin_x(self._id, allow_multiple=True)
        except TypeError:
            twin_id = self._handle.create_twin_x(self._id)
        from .axes import Axes

        twin = Axes(self._figure, self._handle, twin_id)
        twin._is_twin_x = True
        self._twins.append(twin)
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "y")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    def adjust_text(
        self,
        x: Any,
        y: Any,
        labels: Sequence[str],
        *,
        obstacles: Any = None,
        pad_pt: float = 2.5,
        point_pad_pt: float = 4.0,
        max_iter: int = 150,
        repel_force: float = 1.0,
        pull_force: float = 0.08,
        draw_arrows: bool = True,
        arrow_color: str | None = None,
        arrow_lw: float = 0.7,
        min_arrow_len_pt: float = 6.0,
        fontsize: float | str | None = None,
        color: str | None = None,
        bold: bool = False,
        clamp_to_box: bool = True,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Place non-overlapping point labels with deterministic collision avoidance.

        Uses Plotato's pure-Rust iterative AABB separation and force-directed
        solver (``adjust_text`` / ``ggrepel``-style) in plot-box point coordinates,
        respecting axis scales (linear, log, symlog, etc.), clamping labels inside
        the axes frame, and drawing optional leader/callout arrows for displaced
        labels.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of horizontal anchor coordinates in data space
            aligned with ``labels``.
        y : array-like of float
            1D sequence or NumPy array of vertical anchor coordinates in data space
            aligned with ``labels``.
        labels : sequence of str
            Label text for each ``(x, y)`` anchor point.
        obstacles : array-like of shape (N, 2) or tuple of (array-like, array-like), optional
            Optional obstacle points as ``(N, 2)`` pairs or a ``(ox, oy)`` tuple.
            When ``None``, obstacle points are automatically collected from the
            scatter and line series already drawn on this axes.
        pad_pt : float, default 2.5
            Extra whitespace margin around each label bounding box in points.
        point_pad_pt : float, default 4.0
            Exclusion radius around anchor and obstacle points in points.
        max_iter : int, default 150
            Maximum number of solver iterations.
        repel_force : float, default 1.0
            Repulsion step multiplier.
        pull_force : float, default 0.08
            Gentle spring pull toward each label's anchor point.
        draw_arrows : bool, default True
            Draw leader/callout arrows from the label box edge to the anchor when
            displaced by at least ``min_arrow_len_pt``.
        arrow_color : str, optional
            Leader arrow color (defaults to a subtle slate neutral).
        arrow_lw : float, default 0.7
            Leader arrow shaft linewidth in points.
        min_arrow_len_pt : float, default 6.0
            Minimum label displacement in points before a leader arrow is emitted.
        fontsize : float or str, optional
            Label font size in points (defaults to the active theme font size).
        color : str, optional
            Label text color.
        bold : bool, default False
            Render labels in bold weight.
        clamp_to_box : bool, default True
            Clamp every label's full bounding box strictly inside the plot frame.
        **kwargs : Any
            Optional Matplotlib-compatible aliases: ``font_size``/``size``,
            ``text_color``/``c``, ``arrow_width``/``lw``/``linewidth``, and
            ``weight``/``fontweight``.

        Returns
        -------
        list[dict[str, Any]]
            Placed label metadata dicts with keys ``anchor_x``, ``anchor_y``,
            ``label_x``, ``label_y``, ``text``, ``displaced_pt``, ``needs_arrow``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(17)
        >>> x = rng.normal(0.0, 1.0, 10)
        >>> y = 0.7 * x + rng.normal(0.0, 0.3, 10)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(x, y, s=24, color="#2563eb")
        >>> placed = ax.adjust_text(x, y, [f"G{i + 1}" for i in range(x.size)])
        >>> assert len(placed) == x.size
        """
        extra = dict(kwargs)
        if fontsize is None and "font_size" in extra:
            fontsize = extra.pop("font_size")
        if fontsize is None and "size" in extra:
            fontsize = extra.pop("size")
        if color is None and "text_color" in extra:
            color = extra.pop("text_color")
        if color is None and "c" in extra:
            color = extra.pop("c")
        if "arrow_width" in extra:
            arrow_lw = float(extra.pop("arrow_width"))
        if "lw" in extra:
            arrow_lw = float(extra.pop("lw"))
        if "linewidth" in extra:
            arrow_lw = float(extra.pop("linewidth"))
        if "weight" in extra or "fontweight" in extra:
            w_val = str(extra.pop("weight", extra.pop("fontweight", ""))).lower()
            bold = bold or (
                w_val in {"bold", "semibold", "demibold", "heavy", "700", "800", "900"}
            )
        if extra:
            bad = ", ".join(sorted(extra))
            raise TypeError(f"adjust_text() got unexpected keyword argument(s): {bad}")

        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        lbl_list = [str(s) for s in labels]
        if xs.size != ys.size or xs.size != len(lbl_list):
            raise ValueError(
                f"adjust_text: x ({xs.size}), y ({ys.size}), and labels ({len(lbl_list)}) "
                "must have identical lengths"
            )

        obs_arr: np.ndarray | None = None
        if obstacles is not None:
            if (
                isinstance(obstacles, tuple)
                and len(obstacles) == 2
                and not np.isscalar(obstacles[0])
                and not np.isscalar(obstacles[1])
            ):
                ox = np.asarray(obstacles[0], dtype=np.float64).ravel()
                oy = np.asarray(obstacles[1], dtype=np.float64).ravel()
                if ox.size != oy.size:
                    raise ValueError(
                        f"adjust_text: obstacles tuple lengths ({ox.size}, {oy.size}) mismatch"
                    )
                obs_arr = np.column_stack([ox, oy]) if ox.size > 0 else None
            else:
                arr = np.asarray(obstacles, dtype=np.float64)
                if arr.size > 0:
                    if arr.ndim != 2 or arr.shape[1] != 2:
                        raise ValueError(
                            f"adjust_text: obstacles must have shape (N, 2) or be (ox, oy), got {arr.shape}"
                        )
                    obs_arr = np.ascontiguousarray(arr)

        fs_pt = _coerce_unit_pt(fontsize) if fontsize is not None else None
        col_str = (
            color
            if isinstance(color, str)
            else (rgba_to_hex(parse_color_rgba(color)) if color is not None else None)
        )
        arr_col_str = (
            arrow_color
            if isinstance(arrow_color, str)
            else (
                rgba_to_hex(parse_color_rgba(arrow_color))
                if arrow_color is not None
                else None
            )
        )

        placed: list[dict[str, Any]] = self._handle.add_adjusted_labels(
            self._id,
            xs,
            ys,
            lbl_list,
            obstacles=obs_arr,
            pad_pt=float(pad_pt),
            point_pad_pt=float(point_pad_pt),
            max_iter=int(max_iter),
            repel_force=float(repel_force),
            pull_force=float(pull_force),
            min_arrow_len_pt=float(min_arrow_len_pt),
            draw_arrows=bool(draw_arrows),
            arrow_color=arr_col_str,
            arrow_width=float(arrow_lw),
            text_color=col_str,
            font_size=fs_pt,
            bold=bool(bold),
            clamp_to_box=bool(clamp_to_box),
        )
        if self._figure is not None:
            self._figure._notify_live_viewer()
        return placed

    def twiny(self, **kwargs: Any) -> Axes:
        """Create a twin axes sharing the Y-axis with an independent top X-axis.

        Parameters
        ----------
        **kwargs : Any
            Optional UltraPlot ``altx(...)`` formatting kwargs (``xlabel``, ``xlim``,
            ``color``, ``xscale``, ``xlocator``, ``xformatter``, ``labelcolor``).

        Returns
        -------
        Axes
            Newly created twin ``Axes`` sharing this axes' Y limits.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> wl = np.linspace(400.0, 700.0, 120)
        >>> flux = np.exp(-((wl - 550.0) / 60.0) ** 2)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(wl, flux, color="#0f766e")
        >>> ax2 = ax.twiny(xlabel="Frequency ($\\nu$, THz)")
        >>> assert ax2 is not ax
        """
        try:
            twin_id = self._handle.create_twin_y(self._id, allow_multiple=True)
        except TypeError:
            twin_id = self._handle.create_twin_y(self._id)
        from .axes import Axes

        twin = Axes(self._figure, self._handle, twin_id)
        twin._is_twin_y = True
        self._twins.append(twin)
        if kwargs:
            fmt_kw = _prefix_alt_kwargs(kwargs, "x")
            if fmt_kw:
                twin.format(**fmt_kw)
        return twin

    alty = twinx

    altx = twiny

    def panel(
        self,
        side: PanelSide | str = "r",
        width: float | str | None = 0.5,
        pad: float | str | None = None,
        *,
        loc: PanelSide | str | None = None,
        share: bool | None = None,
        space: float | str | None = None,
    ) -> Axes:
        """Attach a slim marginal panel axes along one side of this axes.

        Parameters
        ----------
        side : {"r", "l", "t", "b", "right", "left", "top", "bottom"}, default "r"
            Side of the host axes where the panel is docked.
        width : float or str, default 0.5
            Panel thickness in inches or unit string (e.g. ``"1.2cm"``, ``"6em"``).
        pad : float or str, optional
            Gap between the host axes and the panel in points or unit string.
        loc : {"r", "l", "t", "b", "right", "left", "top", "bottom"}, optional
            UltraPlot alias for ``side`` taking precedence when supplied.
        share : bool, optional
            Share the parallel data axis with the host axes.
        space : float or str, optional
            UltraPlot alias for ``pad`` controlling the gap between host and panel.

        Returns
        -------
        Axes
            Newly attached marginal panel ``Axes``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(21)
        >>> x = rng.normal(0.0, 1.0, 120)
        >>> y = 0.6 * x + rng.normal(0.0, 0.5, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(x, y, s=16, color="#2563eb")
        >>> pax = ax.panel("t", width=0.6)
        >>> pax.hist(x, bins=18, color="#0f766e")
        >>> assert len(fig.to_svg()) > 0
        """
        resolved_side = loc if loc is not None else side
        eff_pad = pad if pad is not None else space
        panel_id = self._handle.create_panel(
            self._id,
            side=resolved_side,
            width_in=_coerce_unit_in(width),
            pad_pt=_coerce_unit_pt(eff_pad),
            share=bool(share) if share is not None else None,
        )
        from .axes import Axes

        pax = Axes(self._figure, self._handle, panel_id)
        side_map = {
            "l": "left",
            "left": "left",
            "r": "right",
            "right": "right",
            "t": "top",
            "top": "top",
            "b": "bottom",
            "bottom": "bottom",
        }
        norm_side = side_map.get(str(resolved_side).strip().lower(), "right")
        pax._panel_side = norm_side
        pax._panel_parent = self
        self._panel_dict.setdefault(norm_side, []).append(pax)
        return pax

    panel_axes = panel

    def inset_axes(
        self,
        bounds: Any,
        *,
        transform: Any = None,
        indicate_zoom: bool | None = None,
        zoom: bool | None = None,
        indicator_color: str = "#22252A",
        indicator_linewidth: float | None = None,
        indicator_facecolor: str | None = None,
        indicator_dashed: bool = False,
        zoom_kw: Mapping[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Create a zoomed or floating inset axes inside this axes (alias: ``ax.inset``).

        Parameters
        ----------
        bounds : sequence of 4 float or tuple of (bounds, transform)
            Inset rectangle ``[x, y, width, height]`` in host axes-fraction coordinates
            (or in data/figure coordinates when ``transform`` is specified), or a
            packaged ``(bounds, transform)`` pair.
        transform : {'axes', 'data', 'figure'} or Transform, optional
            Coordinate space interpreting ``bounds`` (defaults to host axes fraction).
        indicate_zoom : bool, optional
            Draw a zoom-region box and connector lines linking the inset to the host axes
            (defaults to ``True`` when both ``indicate_zoom`` and ``zoom`` are ``None``).
        zoom : bool, optional
            UltraPlot shorthand alias for ``indicate_zoom``.
        indicator_color : str, default '#22252A'
            Stroke color for the zoom-indicator rectangle and connector lines.
        indicator_linewidth : float, optional
            Stroke width in points for the zoom-indicator lines.
        indicator_facecolor : str, optional
            Optional translucent fill color for the highlighted zoom region.
        indicator_dashed : bool, default False
            Render zoom-indicator connector lines as dashed strokes when ``True``.
        zoom_kw : mapping, optional
            Matplotlib/UltraPlot style dict overriding zoom-indicator appearance
            (``ec``/``edgecolor``, ``fc``/``facecolor``, ``lw``/``linewidth``,
            ``ls``/``linestyle``, ``a``/``alpha``).
        **extra_kwargs : Any
            Additional projection or internal inset options such as ``proj``.

        Returns
        -------
        Axes
            Newly created inset ``Axes``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 200)
        >>> y = np.sin(x) + 0.15 * np.sin(12.0 * x)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y, color="#2563eb")
        >>> ix = ax.inset_axes([0.55, 0.55, 0.4, 0.38])
        >>> ix.plot(x, y, color="#2563eb")
        >>> ix.format(xlim=(2.0, 3.5))
        >>> assert len(fig.to_svg()) > 0
        """
        is_figure_artist_overlay = bool(
            extra_kwargs.pop("_is_figure_artist_overlay", False)
        )
        is_positioned_axes = bool(extra_kwargs.pop("_is_positioned_axes", False))
        # Support packaged ((x, y, w, h), transform) anchor tuple
        if (
            isinstance(bounds, (tuple, list))
            and len(bounds) == 2
            and isinstance(bounds[0], (tuple, list, np.ndarray))
            and len(bounds[0]) == 4
        ):
            bounds, transform = (
                bounds[0],
                (bounds[1] if transform is None else transform),
            )

        if len(bounds) != 4:
            raise ValueError(
                f"inset_axes bounds must have 4 elements [x, y, w, h], got {len(bounds)}"
            )

        raw_bx, raw_by, raw_bw, raw_bh = (float(b) for b in bounds)
        bx, by, bw, bh = raw_bx, raw_by, raw_bw, raw_bh
        _validate_transform_object(transform, target_ax=self, target_fig=self._figure)
        tf_kind, tf_owner = (
            ("axes", self)
            if transform is None
            else _classify_transform(transform, target_ax=self, target_fig=self._figure)
        )
        if tf_kind is not None:
            _validate_transform_owner(
                tf_kind, tf_owner, target_ax=self, target_fig=self._figure
            )
        is_data_tx = tf_kind == "data" and (tf_owner is None or tf_owner is self)
        is_geo_host = self._is_geo_projection()
        is_figure_tx = tf_kind == "figure"
        if is_data_tx:
            if is_geo_host:
                _, g_lonlim, g_latlim = self._geo_projection_info()
                xlo, xhi = g_lonlim if g_lonlim is not None else (-180.0, 180.0)
                ylo, yhi = g_latlim if g_latlim is not None else (-90.0, 90.0)
                # Ensure host Rust x_bounds/y_bounds match geo lon/lat domain for zoom indicator mapping
                self._handle.format_axes(self._id, xlim=(xlo, xhi), ylim=(ylo, yhi))
            else:
                xlo, xhi = self.get_xlim()
                ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            bx = (bx - xlo) / xspan
            by = (by - ylo) / yspan
            bw = bw / abs(xspan)
            bh = bh / abs(yspan)
            bx = max(0.0, min(0.98, bx))
            by = max(0.0, min(0.98, by))
            bw = max(0.005, min(1.0 - bx, bw))
            bh = max(0.005, min(1.0 - by, bh))
        elif is_figure_tx:
            # Store exact figure-fraction bounds natively in Rust (`bounds_in_figure=True`)
            # so layout resolves directly against the final figure rect with zero host overhang.
            bx, by, bw, bh = raw_bx, raw_by, raw_bw, raw_bh
        elif tf_kind == "axes" and tf_owner is not None and tf_owner is not self:
            from .annotate_helpers import _get_layout_metrics_pt

            o_left, o_bot, o_w, o_h, _, _, _ = _get_layout_metrics_pt(tf_owner)
            s_left, s_bot, s_w, s_h, _, _, _ = _get_layout_metrics_pt(self)
            bx = ((o_left + raw_bx * o_w) - s_left) / s_w
            by = ((o_bot + raw_by * o_h) - s_bot) / s_h
            bw = (raw_bw * o_w) / s_w
            bh = (raw_bh * o_h) / s_h
        elif tf_kind in ("xaxis", "yaxis"):
            xlo, xhi = self.get_xlim()
            ylo, yhi = self.get_ylim()
            xspan = xhi - xlo if abs(xhi - xlo) > 1e-12 else 1.0
            yspan = yhi - ylo if abs(yhi - ylo) > 1e-12 else 1.0
            if tf_kind == "xaxis":
                bx = (raw_bx - xlo) / xspan
                bw = raw_bw / abs(xspan)
            else:
                by = (raw_by - ylo) / yspan
                bh = raw_bh / abs(yspan)

        eff_zoom = (
            True
            if (indicate_zoom is None and zoom is None)
            else bool(indicate_zoom if indicate_zoom is not None else zoom)
        )
        zk = dict(zoom_kw) if zoom_kw is not None else {}

        ec_raw = zk.get("ec", zk.get("edgecolor", zk.get("color")))
        eff_ind_color = str(ec_raw) if ec_raw is not None else str(indicator_color)

        lw_raw = zk.get("lw", zk.get("linewidth"))
        eff_ind_lw = (
            float(lw_raw)
            if lw_raw is not None
            else (
                float(indicator_linewidth) if indicator_linewidth is not None else None
            )
        )

        fc_raw = zk.get("fc", zk.get("facecolor"))
        eff_ind_fc = fc_raw if fc_raw is not None else indicator_facecolor
        a_raw = zk.get("a", zk.get("alpha"))
        # Matplotlib/UltraPlot `indicate_inset` defaults to alpha=0.5 when alpha is omitted in zoom_kw
        eff_ind_alpha = float(a_raw) if a_raw is not None else (0.5 if zk else None)
        if eff_ind_alpha is not None and eff_ind_alpha < 1.0 and ec_raw is not None:
            if str(ec_raw).strip().lower() != "none":
                eff_ind_color = set_alpha(eff_ind_color, eff_ind_alpha)
        if eff_ind_fc is not None:
            if str(eff_ind_fc).strip().lower() == "none":
                eff_ind_fc = None
            elif eff_ind_alpha is not None and eff_ind_alpha < 1.0:
                eff_ind_fc = set_alpha(eff_ind_fc, eff_ind_alpha)
            else:
                eff_ind_fc = str(eff_ind_fc)

        ls_raw = zk.get("ls", zk.get("linestyle"))
        if ls_raw is not None:
            eff_ind_dashed = str(ls_raw).strip().lower() in (
                "--",
                ":",
                "-.",
                "dashed",
                "dotted",
            )
        else:
            eff_ind_dashed = bool(indicator_dashed)

        inset_id = self._handle.create_inset(
            self._id,
            [bx, by, bw, bh],
            indicate_zoom=eff_zoom,
            indicator_color=eff_ind_color,
            indicator_linewidth=eff_ind_lw,
            indicator_facecolor=eff_ind_fc,
            indicator_dashed=eff_ind_dashed,
            bounds_in_figure=is_figure_tx,
            is_figure_artist_overlay=is_figure_artist_overlay,
            is_positioned_axes=is_positioned_axes,
        )
        from .axes import Axes

        inset_ax = Axes(self._figure, self._handle, inset_id)
        inset_ax._is_inset = True
        inset_ax._bounds_in_figure = is_figure_tx
        self._insets.append(inset_ax)
        if is_data_tx and not is_geo_host:
            self._data_insets.append((inset_ax, (raw_bx, raw_by, raw_bw, raw_bh)))
        if is_geo_host and extra_kwargs.get("proj") is None:
            # Inherit host's Geo projection on the inset in-place so handle identity is preserved
            try:
                self._handle.inherit_geo_projection(self._id, inset_id)
            except Exception:
                pass
        return inset_ax

    inset = inset_axes

    def _secondary_axis_impl(
        self,
        axis_kind: str,
        location: str,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None,
        ticks: Sequence[float] | None,
        labels: Sequence[str] | None,
        label: str | None,
    ) -> Axes:
        loc_norm = location.strip().lower()
        if axis_kind == "x" and loc_norm not in ("top", "t", "bottom", "b"):
            raise ValueError(
                f"secondary_xaxis location must be 'top' or 'bottom', got {location!r}"
            )
        if axis_kind == "y" and loc_norm not in ("right", "r", "left", "l"):
            raise ValueError(
                f"secondary_yaxis location must be 'right' or 'left', got {location!r}"
            )

        if functions is not None:
            if not isinstance(functions, Sequence) or len(functions) != 2:
                raise ValueError(
                    "functions must be a (forward, inverse) 2-tuple of callables"
                )
            fwd, inv = functions
            if not callable(fwd) or not callable(inv):
                raise TypeError("functions=(fwd, inv) elements must both be callable")

            layout = json.loads(self._handle.layout_json())
            ax_layout = _find_axes_layout_entry(layout, self._id)
            if ax_layout is None:
                raise ValueError(f"Axes id {self._id} not found in solved layout")
            bounds_key = "x_bounds" if axis_kind == "x" else "y_bounds"
            h_lo, h_hi = (
                float(ax_layout[bounds_key][0]),
                float(ax_layout[bounds_key][1]),
            )
            if h_lo > h_hi:
                h_lo, h_hi = h_hi, h_lo
            span = max(1e-12, abs(h_hi - h_lo))
            eps = 1e-9 * span

            if ticks is None:
                samples = np.linspace(h_lo, h_hi, 65)
                sec_vals: list[float] = []
                for s in samples:
                    try:
                        v = float(fwd(float(s)))
                        if math.isfinite(v):
                            sec_vals.append(v)
                    except Exception:
                        continue
                if not sec_vals:
                    raise ValueError(
                        "secondary axis forward function produced no finite values"
                    )
                s_lo, s_hi = min(sec_vals), max(sec_vals)
                sec_ticks, step = _compute_nice_ticks(s_lo, s_hi, target_count=6)
            else:
                sec_ticks = [float(v) for v in ticks]
                step = (
                    (max(sec_ticks) - min(sec_ticks)) / max(1, len(sec_ticks) - 1)
                    if len(sec_ticks) > 1
                    else 1.0
                )

            host_ticks: list[float] = []
            tick_labels: list[str] = []
            for idx, s_val in enumerate(sec_ticks):
                try:
                    h_val = float(inv(float(s_val)))
                except Exception:
                    continue
                if not math.isfinite(h_val):
                    continue
                if ticks is None and not (h_lo - eps <= h_val <= h_hi + eps):
                    continue
                host_ticks.append(h_val)
                if labels is not None and idx < len(labels):
                    tick_labels.append(str(labels[idx]))
                else:
                    tick_labels.append(_format_nice_tick(s_val, step))
        else:
            host_ticks = [float(v) for v in ticks] if ticks is not None else []
            if labels is not None:
                tick_labels = [str(lbl) for lbl in labels]
            else:
                tick_labels = [f"{v:g}" for v in host_ticks]

        self._handle.add_secondary_axis(
            self._id,
            side=location,
            tick_values=host_ticks,
            tick_labels=tick_labels,
            label=label,
        )
        return self

    def secondary_xaxis(
        self,
        location: str = "top",
        *,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary X axis on ``'top'`` or ``'bottom'``, optionally mapped via ``functions=(fwd, inv)``.

        Parameters
        ----------
        location : {'top', 'bottom', 't', 'b'}, default 'top'
            Edge of the axes where the secondary horizontal axis is drawn.
        functions : tuple of (callable, callable), optional
            Pair ``(forward, inverse)`` mapping host x-data values to secondary-axis
            units and back.
        ticks : sequence of float, optional
            Explicit tick positions (in secondary units when ``functions`` is set,
            otherwise in host data coordinates).
        labels : sequence of str, optional
            Explicit tick label strings aligned with ``ticks``.
        label : str, optional
            Axis label string for the secondary x-axis.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> temp_c = np.linspace(0.0, 100.0, 80)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(temp_c, np.exp(0.03 * temp_c), color="#2563eb")
        >>> ax.secondary_xaxis("top", functions=(lambda c: c + 273.15, lambda k: k - 273.15), label="Temperature ($T$, K)")
        >>> assert len(fig.to_svg()) > 0
        """
        return self._secondary_axis_impl("x", location, functions, ticks, labels, label)

    def secondary_yaxis(
        self,
        location: str = "right",
        *,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a secondary Y axis on ``'right'`` or ``'left'``, optionally mapped via ``functions=(fwd, inv)``.

        Parameters
        ----------
        location : {'right', 'left', 'r', 'l'}, default 'right'
            Edge of the axes where the secondary vertical axis is drawn.
        functions : tuple of (callable, callable), optional
            Pair ``(forward, inverse)`` mapping host y-data values to secondary-axis
            units and back.
        ticks : sequence of float, optional
            Explicit tick positions (in secondary units when ``functions`` is set,
            otherwise in host data coordinates).
        labels : sequence of str, optional
            Explicit tick label strings aligned with ``ticks``.
        label : str, optional
            Axis label string for the secondary y-axis.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 80)
        >>> meters = 100.0 * (1.0 - np.exp(-0.25 * t))
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, meters, color="#0f766e")
        >>> ax.secondary_yaxis("right", functions=(lambda m: m * 3.28084, lambda ft: ft / 3.28084), label="Height ($h$, ft)")
        >>> assert len(fig.to_svg()) > 0
        """
        return self._secondary_axis_impl("y", location, functions, ticks, labels, label)

    def dualx(
        self,
        funcscale: Any = "top",
        *,
        location: str | None = None,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Add a dual X axis (UltraPlot shorthand for :meth:`secondary_xaxis`).

        Parameters
        ----------
        funcscale : str, callable, or tuple of (callable, callable), default 'top'
            Either an edge location string (``"top"``/``"bottom"``), a ``(forward, inverse)``
            transform pair, or a self-inverse callable mapping host x to dual x.
        location : {'top', 'bottom', 't', 'b'}, optional
            Explicit edge placement overriding the default ``"top"``.
        functions : tuple of (callable, callable), optional
            Explicit ``(forward, inverse)`` transform pair overriding ``funcscale``.
        ticks : sequence of float, optional
            Explicit tick positions along the dual x-axis.
        labels : sequence of str, optional
            Explicit tick labels corresponding to ``ticks``.
        label : str, optional
            Dual x-axis label text.
        **kwargs : Any
            Additional formatting options forwarded to :meth:`Axes.format`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x_km = np.linspace(0.0, 50.0, 80)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x_km, np.sin(0.2 * x_km), color="#2563eb")
        >>> ax.dualx((lambda km: km * 0.621371, lambda mi: mi / 0.621371), label="Distance ($d$, mi)")
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(funcscale, str):
            loc = funcscale if location is None else location
            funcs = functions
        else:
            loc = "top" if location is None else location
            if functions is not None:
                funcs = functions
            elif isinstance(funcscale, (tuple, list)) and len(funcscale) == 2:
                funcs = (funcscale[0], funcscale[1])
            elif callable(funcscale):
                funcs = (funcscale, funcscale)
            else:
                funcs = None
        ax2 = self._secondary_axis_impl("x", loc, funcs, ticks, labels, label)
        if kwargs:
            ax2.format(**kwargs)
        return ax2

    def dualy(
        self,
        funcscale: Any = "right",
        *,
        location: str | None = None,
        functions: tuple[Callable[[Any], Any], Callable[[Any], Any]] | None = None,
        ticks: Sequence[float] | None = None,
        labels: Sequence[str] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Add a dual Y axis (UltraPlot shorthand for :meth:`secondary_yaxis`).

        Parameters
        ----------
        funcscale : str, callable, or tuple of (callable, callable), default 'right'
            Either an edge location string (``"right"``/``"left"``), a ``(forward, inverse)``
            transform pair, or a self-inverse callable mapping host y to dual y.
        location : {'right', 'left', 'r', 'l'}, optional
            Explicit edge placement overriding the default ``"right"``.
        functions : tuple of (callable, callable), optional
            Explicit ``(forward, inverse)`` transform pair overriding ``funcscale``.
        ticks : sequence of float, optional
            Explicit tick positions along the dual y-axis.
        labels : sequence of str, optional
            Explicit tick labels corresponding to ``ticks``.
        label : str, optional
            Dual y-axis label text.
        **kwargs : Any
            Additional formatting options forwarded to :meth:`Axes.format`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 80)
        >>> temp_c = 20.0 + 15.0 * np.sin(0.5 * t)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, temp_c, color="#dc2626")
        >>> ax.dualy((lambda c: c * 1.8 + 32.0, lambda f: (f - 32.0) / 1.8), label="Temperature ($T$, F)")
        >>> assert len(fig.to_svg()) > 0
        """
        if isinstance(funcscale, str):
            loc = funcscale if location is None else location
            funcs = functions
        else:
            loc = "right" if location is None else location
            if functions is not None:
                funcs = functions
            elif isinstance(funcscale, (tuple, list)) and len(funcscale) == 2:
                funcs = (funcscale[0], funcscale[1])
            elif callable(funcscale):
                funcs = (funcscale, funcscale)
            else:
                funcs = None
        ax2 = self._secondary_axis_impl("y", loc, funcs, ticks, labels, label)
        if kwargs:
            ax2.format(**kwargs)
        return ax2

    def hawkeye(self, extent: Any, **kwargs: Any) -> Axes:
        """Add an inset geographic overview map highlighting ``extent``.

        Parameters
        ----------
        extent : sequence of 4 float
            Geographic bounding box ``[lon_min, lon_max, lat_min, lat_max]`` in degrees
            highlighted inside the overview inset map.
        **kwargs : Any
            Placement and styling options forwarded to :func:`plotato.extra_plots.hawkeye`.

        Returns
        -------
        Axes
            Created overview inset :class:`Axes`.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="platecarree")
        >>> ax.format(coast=True, lonlim=(-10.0, 30.0), latlim=(35.0, 65.0))
        >>> overview = ax.hawkeye((-10.0, 30.0, 35.0, 65.0))
        >>> assert len(fig.to_svg()) > 0
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.hawkeye(self, extent, **kwargs)

    def curvedtext(self, x: Any, y: Any, text: str, **kwargs: Any) -> Axes:
        """Place text characters along a polyline curve ``(x, y)`` in data space.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of x-coordinates defining the guide curve.
        y : array-like of float
            1D sequence or NumPy array of y-coordinates defining the guide curve.
        text : str
            Label text whose characters are distributed tangentially along ``(x, y)``.
        **kwargs : Any
            Typography and offset options forwarded to :func:`plotato.extra_plots.curvedtext`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, np.pi, 80)
        >>> y = np.sin(x)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, y, color="#2563eb")
        >>> ax.curvedtext(x, y + 0.05, "Resonance Arc", fontsize=9.0)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.curvedtext(self, x, y, text, **kwargs)

    def auto_align_text(self, texts_or_points: Any = None, **kwargs: Any) -> Axes:
        """Iteratively repel overlapping text labels and optionally draw leader arrows.

        Parameters
        ----------
        texts_or_points : sequence of tuple or None, optional
            Sequence of ``(x, y, label)`` tuples or text items to lay out without
            overlap (or ``None`` to operate on existing annotations on this axes).
        **kwargs : Any
            Layout and styling options forwarded to :func:`plotato.extra_plots.align_text`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(9)
        >>> pts = [(float(rng.normal()), float(rng.normal()), f"S{i + 1}") for i in range(6)]
        >>> fig, ax = plt.subplots()
        >>> ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color="#2563eb")
        >>> ax.auto_align_text(pts)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.align_text(self, texts_or_points, **kwargs)

    def indicate_inset_zoom(self, inset_ax: Any = None, **kwargs: Any) -> Axes:
        """Return ``self`` (zoom indicators are rendered natively by ``inset(..., zoom=True)``).

        Parameters
        ----------
        inset_ax : Axes or None, optional
            Target inset axes instance accepted for Matplotlib signature compatibility.
        **kwargs : Any
            Additional Matplotlib compatibility keyword arguments.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 150)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> ix = ax.inset_axes([0.55, 0.55, 0.38, 0.35], zoom=True)
        >>> ix.plot(x, np.sin(x), color="#2563eb")
        >>> ax.indicate_inset_zoom(ix)
        >>> assert len(fig.to_svg()) > 0
        """
        return self

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str | None = None,
        handles: Sequence[Any] | None = None,
        labels: Sequence[Any] | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        order: str | None = None,
        center: bool | None = None,
        alphabetize: bool | None = None,
        reverse: bool | None = None,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        framealpha: float | None = None,
        frame_alpha: float | None = None,
        fancybox: bool | None = None,
        shadow: bool | None = None,
        align: str | None = None,
        queue: bool = False,
        lw: float | None = None,
        linewidth: float | None = None,
        columnspacing: float | str | None = None,
        handlelength: float | None = None,
        handleheight: float | None = None,
        handletextpad: float | None = None,
        borderpad: float | None = None,
        labelspacing: float | None = None,
        pad: float | str | None = None,
        bbox_to_anchor: tuple[float, float]
        | tuple[float, float, float, float]
        | None = None,
        handler_map: Mapping[Any, Any] | None = None,
        labelcolor: Any = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add an inset or outer axes-level legend.

        Parameters
        ----------
        *args : Any
            Optional Matplotlib-style positional shorthands: ``(loc,)``, ``(handles,)``,
            ``(labels,)``, or ``(handles, labels)``.
        loc : LegendLoc or str, optional
            Inset corner (``"best"``, ``"ur"``, ``"ul"``, ``"ll"``, ``"lr"``) or outer
            side (``"r"``, ``"l"``, ``"t"``, ``"b"``). Defaults to ``"ur"``.
        handles : sequence, optional
            Explicit artist handles or :class:`LegendEntry` objects (auto-collected if omitted).
        labels : sequence of str, optional
            Override legend entry labels matching ``handles``.
        title : str, optional
            Optional legend header text displayed above the entries.
        ncols : int, optional
            Number of columns in the legend grid.
        ncol : int, optional
            Matplotlib-compatible alias for ``ncols``.
        frame : bool, optional
            Show or hide the legend box frame.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        fontsize : float, optional
            Font size in points for legend labels.
        order : {'C', 'F'}, optional
            Fill order for multi-column legends (row-major ``"C"`` or column-major ``"F"``).
        center : bool, optional
            Center incomplete final rows horizontally in multi-column legends.
        alphabetize : bool, optional
            Sort legend entries alphabetically by label text.
        reverse : bool, optional
            Reverse the order of legend entries.
        facecolor : str, optional
            Background fill color of the legend frame (CSS/hex string).
        edgecolor : str, optional
            Border stroke color of the legend frame (CSS/hex string).
        framealpha : float, optional
            Opacity in ``[0, 1]`` for the legend background frame.
        frame_alpha : float, optional
            Snake-case alias for ``framealpha``.
        fancybox : bool, optional
            Use rounded corners on the legend frame when ``True``.
        shadow : bool, optional
            Draw a drop shadow behind the legend box.
        align : {'center', 'left', 'right', 'top', 'bottom'}, optional
            Alignment of an outer legend along its host edge.
        queue : bool, default False
            When ``True``, queue multiple legend calls targeting the same edge and
            merge their entries before layout/export.
        lw : float, optional
            Matplotlib compatibility parameter for legend handle stroke width.
        linewidth : float, optional
            Alias for ``lw``.
        columnspacing : float or str, optional
            Horizontal spacing between legend columns in ems (numeric) or unit string.
        handlelength : float, optional
            Handle swatch length in font-size units (validated if given as unit string).
        handleheight : float, optional
            Handle swatch height in font-size units.
        handletextpad : float, optional
            Gap between legend handle swatch and entry label.
        borderpad : float, optional
            Inner padding between legend contents and frame border.
        labelspacing : float, optional
            Vertical spacing between legend rows.
        pad : float or str, optional
            Gap between an outer legend and the host axes edge.
        bbox_to_anchor : tuple of 2 or 4 float, optional
            Explicit Matplotlib-style anchor point ``(x, y)`` or box ``(x, y, w, h)``.
        handler_map : mapping, optional
            Matplotlib compatibility placeholder for custom legend handlers.
        labelcolor : str, color, or sequence of color, optional
            Legend text color (Matplotlib semantics): a single color, one color per entry,
            or ``"linecolor"`` / ``"markerfacecolor"`` (``"mfc"``) /
            ``"markeredgecolor"`` (``"mec"``). Defaults to ``rc["legend.labelcolor"]``,
            then ``rc["text.color"]`` when modified.
        **extra_kwargs : Any
            Additional options such as ``fc``, ``ec``, ``handle_kw``, or ``label_color``.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb", label="Sine")
        >>> ax.plot(x, np.cos(x), color="#dc2626", label="Cosine")
        >>> ax.legend(loc="ur", frameon=False)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import axes as _axes_mod
        from . import legends as _legends_mod
        from .axes import Axes

        if len(args) == 1:
            if isinstance(args[0], str):
                if loc is None:
                    loc = args[0]
            elif isinstance(args[0], (_ArtistHandle, Mappable, Axes)):
                handles = [args[0]]
            elif (
                isinstance(args[0], (list, tuple))
                and len(args[0]) > 0
                and not all(isinstance(v, str) for v in args[0])
            ):
                handles = args[0]
            else:
                labels = args[0]
        elif len(args) == 2:
            handles, labels = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(
                f"legend() expected at most 2 positional arguments, got {len(args)}"
            )

        eff_loc = loc if loc is not None else "ur"
        cols = ncols if ncols is not None else ncol
        if cols is None and str(eff_loc).strip().lower() in ("b", "bottom", "t", "top"):
            cols = 3
        eff_frameon = frameon if frameon is not None else frame
        eff_frame_alpha = frame_alpha if frame_alpha is not None else framealpha
        eff_fc = facecolor if facecolor is not None else extra_kwargs.pop("fc", None)
        eff_ec = edgecolor if edgecolor is not None else extra_kwargs.pop("ec", None)
        handle_kw = extra_kwargs.pop("handle_kw", None)
        alias_labelcolor = extra_kwargs.pop("label_color", None)
        if labelcolor is None:
            labelcolor = alias_labelcolor
        lc_spec = _legends_mod._effective_labelcolor(labelcolor)

        # Validate spacing unit strings (e.g. "2em", "3pt"; invalid units like "15x" raise ValueError)
        for _sp_val in (
            columnspacing,
            handlelength,
            handleheight,
            handletextpad,
            borderpad,
            labelspacing,
            pad,
        ):
            if isinstance(_sp_val, str):
                _units(_sp_val, "pt")

        # When handles/labels are omitted, fall back to external Matplotlib/Seaborn proxy artists
        # added via add_artist() (not Plotato _ArtistHandles, which are already in Rust series/patches).
        if handles is None and labels is None and self._labeled_handles:
            ext_handles = [
                h for h in self._labeled_handles if not isinstance(h, _ArtistHandle)
            ]
            dedup_h: list[Any] = []
            dedup_l: list[str] = []
            seen_lbls: set[str] = set()
            for h in ext_handles:
                lbl = (
                    h.get_label()
                    if callable(getattr(h, "get_label", None))
                    else getattr(h, "label", None)
                )
                if (
                    isinstance(lbl, str)
                    and lbl
                    and not lbl.startswith("_")
                    and lbl not in seen_lbls
                ):
                    seen_lbls.add(lbl)
                    dedup_h.append(h)
                    dedup_l.append(lbl)
            if dedup_h:
                handles = dedup_h
                labels = dedup_l

        entries = _axes_mod._build_legend_entries(handles=handles, labels=labels)
        if entries is None and isinstance(handle_kw, Mapping) and handle_kw:
            # Materialize series entries from Rust spec so handle_kw overrides (e.g. marker='d') apply
            try:
                spec_doc = json.loads(self._handle.spec_meta_json())
                ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
                if ax_d is not None:
                    mat_entries: list[dict[str, Any]] = []
                    for ser in ax_d.get("series") or []:
                        if isinstance(ser, dict) and ser:
                            var_name, inner = next(iter(ser.items()))
                            if isinstance(inner, dict):
                                lbl = inner.get("label")
                                if (
                                    isinstance(lbl, str)
                                    and lbl
                                    and not lbl.startswith("_")
                                ):
                                    ent_d: dict[str, Any] = {
                                        "label": lbl,
                                        "kind": "line"
                                        if var_name == "Line"
                                        else "patch",
                                    }
                                    c_hex = _color_obj_to_hex(inner.get("color"))
                                    if c_hex is not None:
                                        ent_d["color"] = c_hex
                                    if inner.get("linewidth") is not None:
                                        ent_d["linewidth"] = float(inner["linewidth"])
                                    mat_entries.append(ent_d)
                    if mat_entries:
                        entries = mat_entries
            except Exception:
                pass
        if entries is not None and isinstance(handle_kw, Mapping) and handle_kw:
            hk_mk = handle_kw.get("marker", handle_kw.get("m"))
            hk_ms = handle_kw.get("markersize", handle_kw.get("ms"))
            hk_lw = handle_kw.get("linewidth", handle_kw.get("lw"))
            hk_ls = handle_kw.get("linestyle", handle_kw.get("ls"))
            hk_alpha = handle_kw.get("alpha")
            for ent_d in entries:
                if hk_mk is not None:
                    ent_d["marker"] = str(hk_mk)
                if hk_ms is not None:
                    ent_d["markersize"] = float(hk_ms)
                if hk_lw is not None:
                    ent_d["linewidth"] = float(hk_lw)
                if hk_ls is not None:
                    ent_d["linestyle"] = str(hk_ls)
                if hk_alpha is not None:
                    ent_d["alpha"] = float(hk_alpha)
        if entries is not None:
            for ent_d in entries:
                if "color" in ent_d:
                    c_norm = _coerce_handle_color(ent_d["color"])
                    if c_norm is not None:
                        ent_d["color"] = c_norm
                    else:
                        ent_d.pop("color", None)
                if "edgecolor" in ent_d:
                    ec_norm = _coerce_handle_color(ent_d["edgecolor"], allow_none=True)
                    if ec_norm is not None:
                        ent_d["edgecolor"] = ec_norm
                    else:
                        ent_d.pop("edgecolor", None)
                if "markerfacecolor" in ent_d:
                    mfc_norm = _coerce_handle_color(
                        ent_d["markerfacecolor"], allow_none=True
                    )
                    if mfc_norm is not None:
                        ent_d["markerfacecolor"] = mfc_norm
                    else:
                        ent_d.pop("markerfacecolor", None)
            self._last_legend_entries = entries

        eff_leg_fs = (
            float(fontsize)
            if fontsize is not None
            else float(rc.get("legend.fontsize", rc["font.size"]))
        )
        eff_colspacing = (
            float(_units(columnspacing, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if columnspacing is not None
            else None
        )
        eff_pad = (
            float(_units(pad, numeric="em", dest="pt", fontsize=float(rc["font.size"])))
            if pad is not None
            else None
        )
        eff_bbox_anchor: tuple[float, float] | None = None
        eff_bbox_anchor_size: tuple[float, float] | None = None
        if bbox_to_anchor is not None:
            if isinstance(bbox_to_anchor, (tuple, list, np.ndarray)):
                arr_ba = list(bbox_to_anchor)
                if len(arr_ba) == 2:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                elif len(arr_ba) == 4:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                    eff_bbox_anchor_size = (float(arr_ba[2]), float(arr_ba[3]))
                else:
                    raise ValueError(
                        f"bbox_to_anchor must be a 2-tuple or 4-tuple, got length {len(arr_ba)}"
                    )
            else:
                raise TypeError(
                    f"bbox_to_anchor must be a 2-tuple or 4-tuple, got {type(bbox_to_anchor).__name__}"
                )

        leg_kw: dict[str, Any] = {
            "loc": eff_loc,
            "title": title,
            "ncols": cols,
            "frameon": bool(eff_frameon) if eff_frameon is not None else None,
            "fontsize": float(fontsize) if fontsize is not None else None,
            "entries": entries,
            "order": str(order) if order is not None else None,
            "center": bool(center) if center is not None else None,
            "alphabetize": bool(alphabetize) if alphabetize is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "facecolor": _coerce_single_color(eff_fc) if eff_fc is not None else None,
            "edgecolor": _coerce_single_color(eff_ec) if eff_ec is not None else None,
            "frame_alpha": float(eff_frame_alpha)
            if eff_frame_alpha is not None
            else None,
            "fancybox": bool(fancybox) if fancybox is not None else None,
            "shadow": bool(shadow) if shadow is not None else None,
            "align": str(align) if align is not None else None,
            "columnspacing": eff_colspacing,
            "pad": eff_pad,
            "bbox_to_anchor": eff_bbox_anchor,
            "bbox_to_anchor_size": eff_bbox_anchor_size,
        }
        if lc_spec is not None and lc_spec[0] == "single":
            leg_kw["label_color"] = lc_spec[1]

        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_loc, "ur")
        # When replacing a legend at the exact same (axes_id, loc) without queue=True,
        # strip the stale Legend guide so repeated ax.plot(..., legend='ul') / ax.legend()
        # updates cleanly instead of stacking duplicate boxes.
        # The stale guides are removed only AFTER the replacement was added successfully, so a
        # rejected replacement (e.g. legend/entry id space exhausted) leaves them intact.
        replaced_ids: list[int] = []
        if not queue:
            try:
                replaced_ids = list(self._handle.axes_legend_ids_at(self._id, norm_loc))
            except Exception:
                replaced_ids = []
        queued_slot: dict[str, Any] | None = None
        try:
            before_id = self._handle.last_legend_id()
        except Exception:
            before_id = None
        if self._figure is not None and hasattr(self._figure, "_handle_legend_queue"):
            self._figure._handle_legend_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                leg_kw=leg_kw,
                auto_axes_id=self._id,
            )
            if queue:
                queued_slot = self._figure._guide_queue.get(
                    ("legend", target_key, norm_loc)
                )
        else:
            self._handle.add_legend(
                target_kind="axes",
                axes_id=self._id,
                **leg_kw,
            )
        for old_id in replaced_ids:
            try:
                self._handle.remove_legend(int(old_id))
            except Exception:
                pass
        if hasattr(self._handle, "legend_text_info"):
            if queued_slot is not None:
                ref = _legends_mod._LegendRef(
                    self,
                    slot=queued_slot,
                    target_key=(target_key, norm_loc),
                    figure=self._figure,
                )
            else:
                ref = _legends_mod._LegendRef.for_last_added(
                    self, before_id, figure=self._figure
                )
            if lc_spec is not None and (lc_spec[0] != "single" or queued_slot):
                ref.apply_labelcolor(lc_spec)
            self._last_legend_ref = ref
        return self

    add_legend = legend

    def entrylegend(self, entries: Any, **kwargs: Any) -> Axes:
        """Add an axes-level legend constructed from explicit :class:`LegendEntry` items.

        Parameters
        ----------
        entries : sequence of (LegendEntry or mapping)
            Explicit legend entry specifications defining label, color, marker, line
            style, hatch, or swatch geometry for each item.
        loc : str, optional
            Legend placement corner or outer side (e.g. ``"ur"``, ``"ul"``, ``"r"``, ``"b"``).
        ncols : int, optional
            Number of legend columns.
        ncol : int, optional
            Matplotlib-compatible alias for ``ncols``.
        title : str, optional
            Heading displayed above the legend entries.
        frameon : bool, optional
            Draw a background box and border around the legend.
        order : {'C', 'F'}, optional
            Row-major (``"C"``) or column-major (``"F"``) fill order across columns.
        center : bool, optional
            Center rows with fewer items than ``ncols``.
        alphabetize : bool, optional
            Sort legend entries alphabetically by label.
        reverse : bool, optional
            Reverse the order of legend entries.
        frame_alpha : float, optional
            Background box opacity in ``[0, 1]``.
        fancybox : bool, optional
            Use rounded corners on the legend frame box.
        shadow : bool, optional
            Draw a subtle drop shadow behind the legend frame.
        align : {'left', 'center', 'right'}, optional
            Alignment of legend text labels within columns.
        add : bool, default True
            Attach the constructed legend directly to the axes (set ``False`` to return entries only).
        **kwargs : Any
            Additional placement and styling options forwarded to :meth:`Axes.legend`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 80)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.4 * x), color="#2563eb")
        >>> entries = [plt.LegendEntry("Decay", color="#2563eb"), plt.LegendEntry("Threshold", color="#dc2626", linestyle="--")]
        >>> ax.entrylegend(entries, loc="ur")
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends

        return _legends.entrylegend(self, entries, **kwargs)  # type: ignore[return-value]

    def catlegend(self, labels: Any, colors: Any = None, **kwargs: Any) -> Axes:
        """Add an axes-level categorical swatch legend.

        Parameters
        ----------
        labels : sequence of str or mapping
            Category label strings or a ``dict[str, color]`` mapping labels directly
            to fill/stroke colors.
        colors : sequence of color, str, or Colormap, optional
            Explicit per-category colors or colormap name sampled across ``labels``.
        kind : {'patch', 'line', 'marker', 'auto'}, optional
            Legend handle glyph style rendered for each category swatch.
        frameon : bool, optional
            Draw a background frame around the legend box.
        line : bool, optional
            Render line handles instead of filled patch swatches when ``True``.
        handle_kw : dict, optional
            Extra styling keywords merged onto each constructed :class:`LegendEntry`.
        add : bool, default True
            Attach the legend directly to ``self`` (set ``False`` to return entry handles only).
        **kwargs : Any
            Additional legend options (``loc``, ``title``, ``ncols``) forwarded to
            :func:`plotato.legends.catlegend`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(4)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(rng.normal(size=30), rng.normal(size=30), color="#2563eb")
        >>> ax.catlegend(["Control", "Treated"], colors=["#2563eb", "#dc2626"], loc="ur")
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends

        return _legends.catlegend(self, labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def numlegend(self, values: Any = None, **kwargs: Any) -> Axes:
        """Add an axes-level numeric-level legend sampled from a colormap.

        Parameters
        ----------
        values : sequence of float, Mappable, or None, optional
            Numeric values to display as legend swatches, or a :class:`Mappable` whose
            scalar bounds and colormap are sampled automatically.
        n : int, optional
            Number of evenly spaced representative numeric levels sampled when ``values``
            is a :class:`Mappable` or continuous range.
        fmt : str or callable, optional
            Format specification (such as ``"{:.1f}"`` or ``"%.2g"``) or formatter callable
            applied to numeric swatch labels.
        kind : {'patch', 'line', 'marker'}, optional
            Legend handle glyph style rendered for each numeric swatch.
        frameon : bool, optional
            Draw a background frame around the legend box.
        handle_kw : dict, optional
            Extra styling keywords merged onto each constructed :class:`LegendEntry`.
        add : bool, default True
            Attach the legend directly to ``self`` (set ``False`` to return entries only).
        **kwargs : Any
            Additional options (``cmap``, ``loc``, ``title``, ``ncols``) forwarded to
            :func:`plotato.legends.numlegend`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> ax.numlegend([10.0, 25.0, 50.0, 100.0], cmap="viridis", title="Dose (nM)")
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends

        return _legends.numlegend(self, values, **kwargs)  # type: ignore[return-value]

    def sizelegend(self, sizes: Any = None, **kwargs: Any) -> Axes:
        """Add an axes-level marker-size legend.

        Parameters
        ----------
        sizes : sequence of float or None, optional
            Representative marker sizes (or data values) to display in the legend;
            inferred from scatter series on this axes when omitted.
        n : int, optional
            Number of representative size levels generated automatically when ``sizes`` is omitted.
        fmt : str or callable, optional
            Format specification or callable converting numeric sizes to legend labels.
        smin : float, optional
            Minimum marker size in points^2 for rescaled size mappings.
        smax : float, optional
            Maximum marker size in points^2 for rescaled size mappings.
        minsize : float, optional
            Minimum displayed marker diameter/area floor preventing tiny invisible swatches.
        area : bool, optional
            Interpret ``sizes`` as marker areas in points^2 (matching ``ax.scatter``) when ``True``.
        area_size : bool, optional
            Alias for ``area`` controlling whether numeric values map linearly to marker area.
        absolute_size : bool, optional
            Render swatch markers at their literal point sizes without rescaling.
        frameon : bool, optional
            Draw a background frame around the legend box.
        handle_kw : dict, optional
            Extra styling keywords merged onto each constructed :class:`LegendEntry`.
        add : bool, default True
            Attach the legend directly to ``self`` (set ``False`` to return entries only).
        **kwargs : Any
            Additional options (``color``, ``marker``, ``loc``, ``title``) forwarded to
            :func:`plotato.legends.sizelegend`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(12)
        >>> x = rng.normal(size=25)
        >>> y = rng.normal(size=25)
        >>> fig, ax = plt.subplots()
        >>> ax.scatter(x, y, s=np.linspace(15.0, 80.0, 25), color="#0f766e")
        >>> ax.sizelegend([15.0, 45.0, 80.0], title="Mass (kg)")
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends

        return _legends.sizelegend(self, sizes, **kwargs)  # type: ignore[return-value]

    def geolegend(
        self, entries_or_labels: Any, colors: Any = None, **kwargs: Any
    ) -> Axes:
        """Add a geographic or choropleth patch legend with optional hatches.

        Parameters
        ----------
        entries_or_labels : sequence of str, sequence of LegendEntry, or mapping
            Region or class names, explicit ``LegendEntry`` items, or a ``{label: color}``
            mapping for choropleth map classes.
        colors : sequence of color or str, optional
            Fill colors aligned with ``entries_or_labels`` when not embedded in entries.
        hatches : sequence of str, optional
            Optional hatch patterns aligned with each region or class entry.
        country_reso : {'110m', '50m', '10m'}, optional
            Natural Earth resolution used when rendering country silhouette swatches.
        country_territories : bool, optional
            Include overseas territories when extracting country silhouette swatches.
        country_proj : str, optional
            Map projection name applied to miniature country silhouette swatches.
        handlesize : float, optional
            Size scaling factor in points for geographic swatch patches.
        handle_kw : dict, optional
            Extra styling keywords merged onto each constructed :class:`LegendEntry`.
        frameon : bool, optional
            Draw a background frame around the legend box.
        add : bool, default True
            Attach the legend directly to ``self`` (set ``False`` to return entries only).
        **kwargs : Any
            Additional options (``loc``, ``title``, ``ncols``) forwarded to
            :func:`plotato.legends.geolegend`.

        Returns
        -------
        Axes
            ``self`` for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="robinson")
        >>> ax.format(coast=True, land=True, ocean=True)
        >>> ax.geolegend(["Arid", "Temperate", "Boreal"], colors=["#f59e0b", "#16a34a", "#0284c7"], loc="ll")
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends

        return _legends.geolegend(self, entries_or_labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        cmap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        ticks: Any = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        tickminor: bool | None = None,
        linewidth: float | str | None = None,
        lw: float | str | None = None,
        labelloc: str | None = None,
        labelsize: float | str | None = None,
        ticklabelsize: float | str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        values: Any = None,
        center_levels: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: Any = None,
        norm: Any = None,
        locator: Any = None,
        formatter: Any = None,
        format: Any = None,
        align: str | None = None,
        queue: bool = False,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add an outer or inset axes-level colorbar (auto-discrete for ``contourf``).

        Parameters
        ----------
        mappable : Mappable, str, sequence, or ScalarMappable, optional
            Color-mapped artist returned by ``imshow`` / ``pcolormesh`` / ``contourf`` /
            ``scatter``, a colormap name or :class:`Colormap`, a sequence of colors or
            artist handles, or a Matplotlib ``ScalarMappable``. Defaults to this axes'
            most recent mappable when omitted.
        loc : str, default 'r'
            Outer placement side (``"r"``, ``"l"``, ``"t"``, ``"b"``) or inset corner
            (``"ur"``, ``"ul"``, ``"lr"``, ``"ll"``, ``"uc"``, ``"lc"``).
        side : str, optional
            Explicit placement side taking precedence over ``loc``.
        cmap : str, Colormap, or sequence of color, optional
            Colormap name, :class:`Colormap`, or explicit color sequence overriding ``mappable``.
        cmap_kw : dict, optional
            Keyword arguments passed to :class:`Colormap` (e.g. ``left``, ``right``, ``reverse``).
        vmin : float, optional
            Lower scalar data limit overriding ``mappable.vmin``.
        vmax : float, optional
            Upper scalar data limit overriding ``mappable.vmax``.
        label : str, optional
            Colorbar axis label text (supports Plotato mathtext and Typst markup).
        labels : sequence of str, optional
            UltraPlot alias for ``ticklabels`` assigning explicit tick labels.
        ticks : sequence of float, optional
            Explicit numeric tick locations along the colorbar scale.
        ticklabels : sequence of str, optional
            Explicit string labels corresponding to ``ticks``.
        width : float or str, optional
            Bar thickness in points or unit string (e.g. ``"0.16in"`` or ``"12pt"``).
        pad : float or str, optional
            Gap between the colorbar and the host axes edge in points or unit string.
        extend : {'neither', 'min', 'max', 'both'}, optional
            Draw pointed or rectangular out-of-range end caps.
        length : float or str, optional
            Bar length as a normalized fraction of host axis span (outer) or explicit unit length.
        shrink : float or str, optional
            Matplotlib-compatible alias for ``length``.
        drawedges : bool, optional
            Draw dividing lines between discrete color bins.
        reverse : bool, optional
            Reverse the direction of the colorbar scale and ticks when ``True``.
        tickloc : {'left', 'right', 'top', 'bottom', 'both', 'none'}, optional
            Side of the colorbar where ticks and tick labels are placed.
        ticklen : float or str, optional
            Major tick length in points or unit string.
        tickdir : {'in', 'out', 'inout'}, optional
            Direction of colorbar tick marks relative to the bar border.
        minorticks : bool, float, sequence, or Locator, optional
            Enable minor ticks along the colorbar (accepts ``True``, step float, explicit
            locations, or a locator object).
        tickminor : bool, optional
            UltraPlot alias for ``minorticks``.
        linewidth : float or str, optional
            Stroke width of the colorbar frame and discrete bin edges in points.
        lw : float or str, optional
            Shorthand alias for ``linewidth``.
        labelloc : {'left', 'right', 'top', 'bottom'}, optional
            Side of the colorbar on which ``label`` is positioned.
        labelsize : float or str, optional
            Font size in points or named size for the colorbar axis label.
        ticklabelsize : float or str, optional
            Font size in points or named size for the colorbar tick labels.
        labelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for the colorbar label.
        labelrotation : float, optional
            Rotation angle in degrees for the colorbar label.
        extendsize : float or str, optional
            Length of out-of-range extension caps in points or unit string.
        extendfrac : float, optional
            Extension cap length as a fraction of bar length.
        extendrect : bool, optional
            Draw rectangular rather than triangular extension caps when ``True``.
        values : sequence of float, optional
            Explicit per-swatch scalar values used when building a colorbar from a
            sequence of 1D artist handles or colors.
        center_levels : bool, optional
            Center discrete tick marks at bin midpoints rather than bin edges.
        frame : bool, optional
            Draw a background box around inset colorbars.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        framealpha : float, optional
            Opacity in ``[0, 1]`` for inset colorbar background frames.
        discrete : bool, optional
            Force discrete color bins (``True``) or continuous shading (``False``).
        levels : int or sequence of float, optional
            Number of discrete bins or explicit monotonic boundary edges.
        norm : Norm or dict, optional
            Plotato normalization object (e.g. ``LogNorm``, ``DivergingNorm``) or spec dict.
        locator : Locator, str, or dict, optional
            Tick locator instance, preset name, or native locator spec dictionary.
        formatter : Formatter, str, or dict, optional
            Tick formatter instance, preset name (``"sci"``, ``"percent"``), or spec dict.
        format : Formatter, str, or dict, optional
            Matplotlib-compatible alias for ``formatter``.
        align : {'center', 'top', 'bottom', 'left', 'right'}, optional
            Alignment of a shortened outer colorbar along its host edge.
        queue : bool, default False
            Queue multiple colorbar calls targeting the same edge and flush together.
        **extra_kwargs : Any
            Additional Matplotlib compatibility options (e.g. ``orientation="horizontal"``).

        Returns
        -------
        ColorbarProxy
            Live colorbar proxy bound to ``mappable`` (also supporting ``Axes`` chaining).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.0, 2.0, 40)
        >>> y = np.linspace(-2.0, 2.0, 40)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-(X ** 2 + Y ** 2))
        >>> fig, ax = plt.subplots()
        >>> m = ax.imshow(Z, cmap="viridis", extent=(-2.0, 2.0, -2.0, 2.0))
        >>> ax.colorbar(m, loc="r", label="Intensity ($I$)")
        >>> assert len(fig.to_svg()) > 0
        """
        if ticklabels is None and labels is not None:
            ticklabels = labels
        if minorticks is None and tickminor is not None:
            minorticks = tickminor
        # Record minorlocator when numeric/locator/sequence minorticks is given
        if (
            minorticks is not None
            and minorticks is not False
            and not isinstance(minorticks, bool)
        ):
            if hasattr(minorticks, "tick_values"):
                self._minorlocator = minorticks
            elif isinstance(minorticks, (int, float, np.number)):
                try:
                    import matplotlib.ticker as _mticker

                    self._minorlocator = _mticker.MultipleLocator(float(minorticks))
                except Exception:
                    step_m = float(minorticks)

                    class _SimpleMultipleLocator:
                        def __init__(self, base: float) -> None:
                            self._base = base

                        def tick_values(self, lo: float, hi: float) -> np.ndarray:
                            k0 = math.floor(lo / self._base) - 1
                            k1 = math.ceil(hi / self._base) + 1
                            return np.arange(k0, k1 + 1, dtype=np.float64) * self._base

                    self._minorlocator = _SimpleMultipleLocator(step_m)
            elif isinstance(minorticks, (list, tuple, np.ndarray)):
                vals_m = np.asarray(minorticks, dtype=np.float64).ravel()

                class _SimpleFixedLocator:
                    def __init__(self, locs: np.ndarray) -> None:
                        self._locs = locs

                    def tick_values(self, lo: float, hi: float) -> np.ndarray:
                        return self._locs

                self._minorlocator = _SimpleFixedLocator(vals_m)

        # Distinguish a color-list mappable (e.g. ["r", "b", "g", "k", "w"]) and
        # an artist-handle list (e.g. hs = ax.line(data)) from a single Mappable.
        if isinstance(mappable, (list, tuple)):
            if len(mappable) == 0:
                mappable = None
            elif all(
                isinstance(item, str)
                or (
                    isinstance(item, (tuple, list))
                    and len(item) in (3, 4)
                    and all(isinstance(v, (int, float, np.number)) for v in item)
                )
                for item in mappable
            ):
                if cmap is None:
                    cmap = Colormap(list(mappable))
                mappable = None
            else:
                # Sequence of artist handles / mappables
                artist_colors = [
                    getattr(item, "_color", None)
                    for item in mappable
                    if getattr(item, "_color", None) is not None
                ]
                first_mappable = next(
                    (item for item in mappable if isinstance(item, Mappable)), None
                )
                if first_mappable is not None:
                    mappable = first_mappable
                elif artist_colors and cmap is None:
                    cmap = Colormap(artist_colors)
                    mappable = None
                else:
                    mappable = mappable[0]
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        if isinstance(mappable, str) or hasattr(mappable, "to_plotato_name"):
            if cmap is None:
                cmap = mappable
            m = None
        elif isinstance(mappable, _ArtistHandle):
            if cmap is None and getattr(mappable, "_color", None) is not None:
                cmap = Colormap([mappable._color, mappable._color])
            m = self._last_mappable
        else:
            m = mappable if mappable is not None else self._last_mappable
        m_cmap = getattr(m, "colormap", None) if m is not None else None
        m_vmin = getattr(m, "vmin", None) if m is not None else None
        m_vmax = getattr(m, "vmax", None) if m is not None else None
        m_norm = getattr(m, "norm", None) if m is not None else None
        m_levels = getattr(m, "levels", None) if m is not None else None
        resolved_cmap = (
            self._register_cmap(cmap, cmap_kw=cmap_kw)
            if (cmap is not None or cmap_kw)
            else (m_cmap if m_cmap is not None else self._default_cmap())
        )
        resolved_vmin = (
            float(vmin)
            if vmin is not None
            else (float(m_vmin) if m_vmin is not None else 0.0)
        )
        resolved_vmax = (
            float(vmax)
            if vmax is not None
            else (float(m_vmax) if m_vmax is not None else 1.0)
        )
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        raw_len = _coerce_colorbar_length(
            length if length is not None else shrink, is_inset=is_inset
        )
        inset_length = raw_len if is_inset else None
        outer_length_frac = (
            max(0.05, min(1.0, float(raw_len)))
            if (not is_inset and raw_len is not None)
            else None
        )
        eff_frame = frameon if frameon is not None else frame

        cb_norm: Any = _unwrap_plotato_spec(norm) if norm is not None else None
        eff_ticks = ticks
        if cb_norm is None:
            if values is not None:
                val_seq = (
                    list(values)
                    if not isinstance(values, np.ndarray)
                    else values.ravel().tolist()
                )
                if len(val_seq) > 0 and any(isinstance(v, str) for v in val_seq):
                    if ticklabels is None:
                        ticklabels = [str(v) for v in val_seq]
                    val_arr = np.arange(len(val_seq), dtype=np.float64)
                    if eff_ticks is None:
                        eff_ticks = val_arr.tolist()
                else:
                    val_arr = np.asarray(values, dtype=np.float64).ravel()
                val_edges = _compute_edges(val_arr).tolist()
                if len(val_edges) >= 2:
                    cb_norm = {
                        "kind": "boundary",
                        "boundaries": [float(v) for v in val_edges],
                    }
                    if vmin is None:
                        resolved_vmin = float(val_edges[0])
                    if vmax is None:
                        resolved_vmax = float(val_edges[-1])
            elif levels is not None:
                if isinstance(levels, (int, np.integer)):
                    edges = np.linspace(
                        resolved_vmin, resolved_vmax, max(2, int(levels)) + 1
                    ).tolist()
                else:
                    edges = [
                        float(v)
                        for v in np.asarray(levels, dtype=np.float64).ravel()
                        if np.isfinite(v)
                    ]
                if len(edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is True:
                if m_norm is not None and getattr(m_norm, "kind", None) in (
                    "boundary",
                    "discrete",
                ):
                    cb_norm = _unwrap_plotato_spec(m_norm)
                else:
                    edges = (
                        m_levels
                        if (m_levels is not None and len(m_levels) >= 2)
                        else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
                    )
                    if m_norm is not None:
                        cb_norm = {
                            "kind": "discrete",
                            "boundaries": edges,
                            "inner": _unwrap_plotato_spec(m_norm),
                        }
                    else:
                        cb_norm = {"kind": "boundary", "boundaries": edges}
            elif (
                discrete is not False
                and m_norm is not None
                and getattr(m_norm, "kind", None) in ("boundary", "discrete")
            ):
                cb_norm = _unwrap_plotato_spec(m_norm)
            elif discrete is not False and m_levels is not None and len(m_levels) >= 2:
                if m_norm is not None:
                    cb_norm = {
                        "kind": "discrete",
                        "boundaries": m_levels,
                        "inner": _unwrap_plotato_spec(m_norm),
                    }
                else:
                    cb_norm = {"kind": "boundary", "boundaries": m_levels}
            elif m_norm is not None:
                cb_norm = _unwrap_plotato_spec(m_norm)

        if isinstance(eff_ticks, (int, float, np.number)) and not isinstance(
            eff_ticks, bool
        ):
            step_t = float(eff_ticks)
            if step_t > 0.0 and resolved_vmax > resolved_vmin:
                k0 = math.ceil((resolved_vmin - 1e-9) / step_t)
                k1 = math.floor((resolved_vmax + 1e-9) / step_t)
                eff_ticks = [float(round(k * step_t, 10)) for k in range(k0, k1 + 1)]
            else:
                eff_ticks = None
        if (
            center_levels
            and eff_ticks is None
            and isinstance(cb_norm, dict)
            and "boundaries" in cb_norm
        ):
            b = cb_norm["boundaries"]
            if len(b) >= 2:
                eff_ticks = [
                    0.5 * (float(b[i]) + float(b[i + 1])) for i in range(len(b) - 1)
                ]

        cb_locator: Any = None
        if locator is not None:
            cb_locator, cb_loc_obj = _extract_locator_spec(locator)
            if cb_locator is None and cb_loc_obj is not None and eff_ticks is None:
                eff_ticks = [
                    float(v)
                    for v in cb_loc_obj.tick_values(resolved_vmin, resolved_vmax)
                ]

        raw_formatter = formatter if formatter is not None else format
        cb_formatter: Any = None
        if raw_formatter is not None:
            cb_formatter, _ = _extract_formatter_spec(raw_formatter)
        elif ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}

        eff_extend = (
            extend
            if extend is not None
            else (getattr(mappable, "extend", None) if mappable is not None else None)
        )
        eff_label = (
            label
            if label is not None
            else (
                getattr(mappable, "cbar_label", None) if mappable is not None else None
            )
        )
        cb_kw: dict[str, Any] = {
            "side": eff_side,
            "colormap": resolved_cmap,
            "vmin": resolved_vmin,
            "vmax": resolved_vmax,
            "label": eff_label,
            "ticks": eff_ticks,
            "width_pt": _coerce_colorbar_width_pt(width),
            "pad_pt": _coerce_unit_pt(pad),
            "extend": str(eff_extend).strip().lower()
            if eff_extend is not None
            else None,
            "length": inset_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": outer_length_frac,
            "draw_edges": bool(drawedges) if drawedges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": tickloc,
            "tick_len_pt": _coerce_unit_pt(ticklen),
            "tick_dir": str(tickdir) if tickdir is not None else None,
            "minor_ticks": bool(minorticks) if minorticks is not None else None,
            "label_loc": str(labelloc) if labelloc is not None else None,
            "label_size": _coerce_fontsize_pt(labelsize),
            "tick_label_size": _coerce_fontsize_pt(ticklabelsize),
            "label_weight": str(labelweight) if labelweight is not None else None,
            "label_rotation": float(labelrotation)
            if labelrotation is not None
            else None,
            "extend_size_pt": _coerce_unit_pt(extendsize)
            if extendsize is not None
            else (float(extendfrac) * 72.0 if extendfrac is not None else None),
            "extend_rect": bool(extendrect) if extendrect is not None else None,
            "locator": cb_locator,
            "formatter": cb_formatter,
            "align": str(align) if align is not None else None,
        }
        target_key = ("axes", self._id, None, None, None, None)
        norm_loc = _normalize_guide_loc(eff_side, "r")
        if self._figure is not None and hasattr(self._figure, "_handle_colorbar_queue"):
            cb_id, slot_ref = self._figure._handle_colorbar_queue(
                target_key=target_key,
                norm_loc=norm_loc,
                queue=bool(queue),
                cb_kw=cb_kw,
                explicit_cmap=(cmap is not None or bool(cmap_kw)),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
            )
            proxy = self._figure._make_colorbar_proxy(
                cb_id, slot_ref, host_ax=self, fallback=self
            )
            if isinstance(m, Mappable):
                m._bind_colorbar(
                    proxy,
                    explicit_cmap=(cmap is not None or bool(cmap_kw)),
                    explicit_vmin=(vmin is not None),
                    explicit_vmax=(vmax is not None),
                    explicit_norm=(norm is not None or levels is not None),
                )
            return proxy
        self._handle.add_colorbar(
            target_kind="axes",
            axes_id=self._id,
            **cb_kw,
        )
        return self
