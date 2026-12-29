"""Figure-level text placement method (`Figure.text`) for Plotato Figure."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence, TransformLike
import numpy as np
from . import axes as _axes_mod
from ._axes_helpers import _coerce_font_family

_LOGGER = logging.getLogger("plotato")

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object


class _FigureExportTextMixin(_MixinBase):
    """Figure-level text placement method (`Figure.text`) for Plotato Figure."""

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        color: ColorLike | ColorSequence | None = None,
        c: ColorLike | ColorSequence | None = None,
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
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        alpha: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        transform: TransformLike | None = None,
        zorder: float | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        """Add styled text at figure-fraction coordinates ``(x, y)`` in ``[0, 1] x [0, 1]``.

        Parameters
        ----------
        x : float
            Horizontal text anchor position in figure-fraction coordinates (or in the
            coordinate space of ``transform`` when supplied).
        y : float
            Vertical text anchor position in figure-fraction coordinates (or in the
            coordinate space of ``transform`` when supplied).
        s : str
            Text string to render (supports Plotato mathtext and Typst markup).
        color : str or RGBA tuple, optional
            Text fill color as a CSS/hex string, named color, or RGBA tuple.
        c : str or RGBA tuple, optional
            Shorthand alias for ``color`` accepting a CSS/hex string, named color,
            or RGBA tuple.
        fontsize : float or str, optional
            Font size in points or named size (``"small"``, ``"medium"``, ``"large"``).
        font_size : float or str, optional
            Snake-case alias for ``fontsize``.
        size : float or str, optional
            Matplotlib-compatible alias for ``fontsize``.
        ha : {'left', 'center', 'right'}, optional
            Horizontal text alignment relative to ``x``.
        horizontalalignment : {'left', 'center', 'right'}, optional
            Matplotlib-compatible alias for ``ha``.
        va : {'bottom', 'center', 'top', 'baseline'}, optional
            Vertical text alignment relative to ``y``.
        verticalalignment : {'bottom', 'center', 'top', 'baseline'}, optional
            Matplotlib-compatible alias for ``va``.
        weight : str, optional
            Font weight such as ``"normal"`` or ``"bold"``.
        fontweight : str, optional
            Matplotlib-compatible alias for ``weight``.
        fontstyle : {'normal', 'italic', 'oblique'}, optional
            Font slant style.
        style : {'normal', 'italic', 'oblique'}, optional
            Alias for ``fontstyle``.
        family : str or sequence of str, optional
            Explicit font family name or fallback stack overriding the figure theme font.
        fontfamily : str or sequence of str, optional
            Matplotlib-compatible alias for ``family``.
        linespacing : float, optional
            Line-height multiplier for multi-line text blocks.
        align : {'left', 'center', 'right'}, optional
            Explicit horizontal alignment override taking precedence over ``ha``.
        rotation : float or str, optional
            Counter-clockwise rotation angle in degrees, or ``"horizontal"`` / ``"vertical"``.
        rotation_deg : float, optional
            Explicit counter-clockwise rotation angle in degrees.
        alpha : float, optional
            Opacity multiplier in ``[0, 1]`` applied to the text color.
        border : bool, optional
            When ``True``, draw a contrasting halo/outline around text glyphs.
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
        transform : Transform, optional
            Coordinate transform (``fig.transFigure``, ``ax.transAxes``, ``ax.transData``,
            or blended transform) interpreting ``(x, y)``; defaults to figure fraction.
        zorder : float, optional
            Drawing order hint (accepted for Matplotlib compatibility).
        **extra_kwargs : Any
            Additional Matplotlib-compatible font metadata such as ``fontfamily``,
            ``family``, ``fontname``, or ``name``.

        Returns
        -------
        _TextProxy
            Lightweight proxy holding the added text string, coordinates, and styling.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.3 * x), color="#2563eb")
        >>> txt = fig.text(0.5, 0.96, "Decay Profile ($\\tau = 3.3$ s)", ha="center", weight="bold")
        >>> assert txt.get_text().startswith("Decay")
        """
        raw_col = color if color is not None else c
        base_col = _axes_mod._coerce_single_color(raw_col)
        eff_col = base_col
        if alpha is not None and float(alpha) < 0.999:
            from .colors import rgba_to_hex, to_rgba

            r, g, b, base_a = to_rgba(eff_col if eff_col is not None else "#000000")
            eff_col = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, base_a * float(alpha)))),
                include_alpha=True,
            )
        eff_fs_raw = (
            font_size
            if font_size is not None
            else (fontsize if fontsize is not None else size)
        )
        eff_fs = _axes_mod._coerce_fontsize_pt(eff_fs_raw)
        eff_align = (
            align
            if align is not None
            else (ha if ha is not None else horizontalalignment)
        )
        eff_valign = va if va is not None else verticalalignment
        eff_weight = fontweight if fontweight is not None else weight
        eff_font_family = _coerce_font_family(fontfamily=fontfamily, family=family)
        style_kw = _axes_mod._resolve_text_style(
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
        fig_style_kw = {
            k: v
            for k, v in style_kw.items()
            if k not in ("bbox_radius_pt", "bbox_linewidth")
        }
        _axes_mod._validate_transform_object(transform, target_fig=self)
        tf_kind, tf_owner = (
            ("figure", self)
            if transform is None
            else _axes_mod._classify_transform(transform, target_fig=self)
        )
        if tf_kind is not None:
            _axes_mod._validate_transform_owner(tf_kind, tf_owner, target_fig=self)

        pos_x, pos_y = float(x), float(y)
        if tf_kind in ("data", "xaxis", "yaxis") and tf_owner is not None:
            txt_proxy = tf_owner.text(
                x,
                y,
                s,
                color=base_col,
                alpha=alpha,
                fontsize=eff_fs,
                ha=eff_align,
                va=eff_valign,
                weight=eff_weight,
                fontstyle=fontstyle,
                style=style,
                family=family,
                fontfamily=fontfamily,
                linespacing=linespacing,
                rotation=rotation,
                rotation_deg=rotation_deg,
                zorder=zorder,
                border=border,
                bordercolor=bordercolor,
                borderwidth=borderwidth,
                bbox=bbox,
                bboxcolor=bboxcolor,
                bboxalpha=bboxalpha,
                bboxpad=bboxpad,
                transform=transform,
                **extra_kwargs,
            )
            if not hasattr(self, "texts"):
                self.texts: list[object] = []
            self.texts.append(txt_proxy)
            return txt_proxy

        bind_kind = "figure"
        bind_axes_id: int | None = None
        ann_idx_before: int | None = None
        target_ax = None
        if tf_kind == "axes":
            target_ax = (
                tf_owner
                if tf_owner is not None
                else (self._axes[0] if self._axes else None)
            )
            if target_ax is not None:
                bind_kind = "axes"
                bind_axes_id = int(target_ax._id)

        if hasattr(self._handle, "spec_meta_json") or hasattr(self._handle, "to_json"):
            try:
                raw_json = (
                    self._handle.spec_meta_json()
                    if hasattr(self._handle, "spec_meta_json")
                    else self._handle.to_json()
                )
                spec_doc = json.loads(raw_json)
                if bind_kind == "axes" and bind_axes_id is not None:
                    from .annotate_helpers import _find_axes_spec_entry

                    ax_sp = _find_axes_spec_entry(spec_doc, bind_axes_id)
                    if ax_sp is not None and isinstance(ax_sp.get("annotations"), list):
                        ann_idx_before = len(ax_sp["annotations"])
                elif isinstance(spec_doc.get("annotations"), list):
                    ann_idx_before = len(spec_doc["annotations"])
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to inspect annotation count before figure text emit: %s",
                    exc,
                )
                ann_idx_before = None

        if bind_kind == "axes" and target_ax is not None:
            self._handle.add_annotation(
                target_ax._id,
                str(s),
                pos_x,
                pos_y,
                color=eff_col,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                in_axes_fraction=True,
                font_family=eff_font_family,
                **style_kw,
            )
        elif (
            tf_kind is None
            and transform is not None
            and callable(tf_fn := getattr(transform, "transform", None))
        ):
            px_pt = np.asarray(tf_fn((pos_x, pos_y)), dtype=np.float64).ravel()
            fig_pt = np.asarray(
                self.transFigure.inverted().transform(px_pt[:2]), dtype=np.float64
            ).ravel()
            pos_x, pos_y = float(fig_pt[0]), float(fig_pt[1])
            self._handle.add_figure_annotation(
                str(s),
                pos_x,
                pos_y,
                color=eff_col,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                font_family=eff_font_family,
                **fig_style_kw,
            )
        else:
            self._handle.add_figure_annotation(
                str(s),
                pos_x,
                pos_y,
                color=eff_col,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                font_family=eff_font_family,
                **fig_style_kw,
            )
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
        if not hasattr(self, "texts"):
            self.texts = []
        txt_proxy = _axes_mod._TextProxy(
            str(s),
            position=(pos_x, pos_y),
            fontfamily=fontfamily if fontfamily is not None else family,
            fontname=extra_kwargs.get("fontname", extra_kwargs.get("name")),
            color=base_col,
            alpha=alpha,
            fontsize=eff_fs if eff_fs is not None else 8.5,
            fontweight=eff_weight if eff_weight is not None else "normal",
            fontstyle=init_fs_style,
            linespacing=float(linespacing) if linespacing is not None else None,
            rotation=init_rot,
            ha=eff_align if eff_align is not None else "left",
            va=eff_valign if eff_valign is not None else "baseline",
            zorder=float(zorder) if zorder is not None else 3.0,
            bbox=bbox,
        )
        txt_proxy._bind_to_spec(
            owner_fig=self,
            owner_handle=self._handle,
            kind=bind_kind,
            ann_idx=ann_idx_before,
            axes_id=bind_axes_id,
            in_axes_fraction=(bind_kind == "axes"),
            container=self.texts,
        )
        self.texts.append(txt_proxy)
        return txt_proxy
