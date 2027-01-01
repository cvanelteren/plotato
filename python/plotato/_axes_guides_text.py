"""Text placement and card callout methods for Plotato Axes."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import TransformLike
import numpy as np
from . import data as _mp_data
from ._axes_helpers import (
    _classify_transform,
    _coerce_font_family,
    _coerce_fontsize_pt,
    _resolve_text_style,
    _TextProxy,
    _validate_transform_object,
    _validate_transform_owner,
)
from ._axes_helpers_text_sync import (
    _commit_annotation_index,
    _peek_annotation_index,
)
from ._editor_capture import (
    is_edit_mode_active as _is_edit_mode_active,
    record_tracked_artist as _record_tracked_artist,
)
from .wcs import _is_wcs_transform, transform_xy_for_wcs

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesGuidesTextMixin(_MixinBase):
    """Text placement and card callout methods for Plotato Axes."""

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
        family: str | Sequence[str] | None = None,
        fontfamily: str | Sequence[str] | None = None,
        linespacing: float | None = None,
        align: str | None = None,
        transform: TransformLike | None = None,
        in_axes_fraction: bool | None = None,
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        alpha: float | None = None,
        zorder: float | None = None,
        visible: bool = True,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> _TextProxy:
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
        family : str or sequence of str, optional
            Explicit font family name or fallback stack (e.g. ``"Georgia"`` or
            ``["JetBrains Mono", "monospace"]``) overriding the figure theme font.
        fontfamily : str or sequence of str, optional
            Matplotlib-compatible alias for ``family``.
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
        alpha : float, optional
            Opacity multiplier in ``[0, 1]`` applied to the text color.
        zorder : float, optional
            Drawing stack order hint stored on the returned text proxy.
        visible : bool, default True
            When ``False``, hide the text initially while allowing later
            ``set_visible(True)`` to reveal it.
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
        _TextProxy
            Mutable text artist proxy stored in ``self.texts``; post-hoc setter
            calls propagate into the rendered figure scene.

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
        blended_record = None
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
        elif transform is not None and callable(
            tf_fn := getattr(transform, "transform", None)
        ):
            frac = False
            px_pt = np.asarray(tf_fn((float(x), float(y))), dtype=np.float64).ravel()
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
        eff_font_family = _coerce_font_family(fontfamily=fontfamily, family=family)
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
        eff_color = color
        if eff_color is None and "c" in extra_kwargs:
            eff_color = extra_kwargs["c"]
        emit_color = eff_color
        if alpha is not None and float(alpha) < 0.999:
            from .colors import rgba_to_hex, to_rgba

            base_col = emit_color if emit_color is not None else "#000000"
            r, g, b, base_a = to_rgba(base_col)
            emit_color = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, base_a * float(alpha)))),
                include_alpha=True,
            )

        is_visible = bool(visible)
        emit_text = str(s) if is_visible else ""
        ann_owner = self._figure if is_figure_tf else target_ax_obj
        ann_idx_before = _peek_annotation_index(
            ann_owner,
            self._handle,
            is_figure=is_figure_tf,
            axes_id=None if is_figure_tf else int(target_ax_obj._id),
        )

        if is_figure_tf:
            fig_style_kw = {
                k: v
                for k, v in style_kw.items()
                if k not in ("bbox_radius_pt", "bbox_linewidth")
            }
            self._handle.add_figure_annotation(
                emit_text,
                float(tx),
                float(ty),
                color=emit_color,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                font_family=eff_font_family,
                **fig_style_kw,
            )
            _commit_annotation_index(ann_owner, ann_idx_before, is_figure=True)
        else:
            self._handle.add_annotation(
                target_ax_obj._id,
                emit_text,
                tx,
                ty,
                color=emit_color,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                in_axes_fraction=frac,
                clip_on=bool(clip_on) if clip_on is not None else None,
                font_family=eff_font_family,
                **style_kw,
            )
            _commit_annotation_index(ann_owner, ann_idx_before, is_figure=False)
            if blended_record is not None and ann_idx_before is not None:
                from .annotate_helpers import _register_blended_annotation_record

                blended_record["ann_idx"] = ann_idx_before
                _register_blended_annotation_record(target_ax_obj, blended_record)
        init_rot: object = (
            (-float(rotation_deg))
            if rotation_deg is not None
            else (rotation if rotation is not None else 0.0)
        )
        init_fs_style = (
            str(fontstyle)
            if fontstyle is not None
            else (str(style) if style is not None else "normal")
        )
        # Preserve caller coordinates for blended transforms so get_position()/set_position() round-trip.
        proxy_pos = (
            (float(blended_record["raw_x"]), float(blended_record["raw_y"]))
            if blended_record is not None
            else (tx, ty)
        )
        txt_proxy = _TextProxy(
            str(s),
            position=proxy_pos,
            fontfamily=fontfamily if fontfamily is not None else family,
            fontname=extra_kwargs.get("fontname", extra_kwargs.get("name")),
            visible=is_visible,
            color=eff_color,
            alpha=alpha,
            fontsize=eff_fs if eff_fs is not None else 8.5,
            fontweight=eff_weight if eff_weight is not None else "normal",
            fontstyle=init_fs_style,
            linespacing=float(linespacing) if linespacing is not None else None,
            rotation=init_rot,
            ha=eff_align if eff_align is not None else "left",
            va=eff_valign if eff_valign is not None else "center",
            zorder=float(zorder) if zorder is not None else 3.0,
            clip_on=clip_on,
            bbox=bbox,
        )
        txt_proxy._bind_to_spec(
            owner_fig=self._figure,
            owner_handle=self._handle,
            kind="figure" if is_figure_tf else "axes",
            ann_idx=ann_idx_before,
            axes_id=None if is_figure_tf else int(target_ax_obj._id),
            owner_axes=None if is_figure_tf else target_ax_obj,
            bind_generation=int(getattr(ann_owner, "_clear_generation", 0)),
            in_axes_fraction=frac,
            container=self.texts,
            blended_record=blended_record,
            init_fingerprint=(emit_text, float(tx), float(ty)),
        )
        if extra_kwargs.get("gid") is not None:
            txt_proxy._gid = str(extra_kwargs["gid"])
        self.texts.append(txt_proxy)
        if _is_edit_mode_active(self._figure):
            _record_tracked_artist(
                self._figure,
                kind="text",
                axes_id=None if is_figure_tf else int(target_ax_obj._id),
                call_method="text",
                props={
                    "text": str(s),
                    "x": float(proxy_pos[0]),
                    "y": float(proxy_pos[1]),
                    "fontsize": float(eff_fs) if eff_fs is not None else 9.0,
                    "color": str(eff_color) if eff_color is not None else "#000000",
                    "ha": str(eff_align).lower() if eff_align is not None else "left",
                    "va": str(eff_valign).lower()
                    if eff_valign is not None
                    else "center",
                    "coord_space": (
                        "figure" if is_figure_tf else ("axes" if frac else "data")
                    ),
                },
                binding={
                    "slot_kind": (
                        "figure_annotation" if is_figure_tf else "axes_annotation"
                    ),
                    "axes_id": None if is_figure_tf else int(target_ax_obj._id),
                    "ann_idx": ann_idx_before,
                    "is_figure_ann": is_figure_tf,
                },
                gid=extra_kwargs.get("gid"),
            )
        return txt_proxy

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
    ) -> object:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
            accent_side=accent_side if accent_side is not None else "left",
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
