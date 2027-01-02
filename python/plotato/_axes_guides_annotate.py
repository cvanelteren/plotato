"""Arrow annotation and twin-x axis methods for Plotato Axes."""

from __future__ import annotations

import json
import logging
from typing import Any, TYPE_CHECKING, cast

from ._typing import TransformLike
from . import data as _mp_data
from ._axes_helpers import (
    _classify_transform,
    _coerce_fontsize_pt,
    _prefix_alt_kwargs,
    _resolve_text_style,
    _validate_transform_object,
    _validate_transform_owner,
)
from .wcs import _is_skycoord, _is_wcs_transform, transform_xy_for_wcs

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesGuidesAnnotateMixin(_MixinBase):
    """Arrow annotation and twin-x axis methods for Plotato Axes."""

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
        transform: TransformLike | None = None,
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
        annotation_clip: bool | None = None,
        **extra_kwargs: object,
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
        annotation_clip : bool, optional
            Matplotlib alias for controlling whether annotations (including
            cross-axes arrows) are clipped to the axes plot box.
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
        eff_xycoords = xycoords
        if (
            transform is not None
            and not _is_wcs_transform(transform)
            and xycoords == "data"
            and not eff_in_axes_frac
        ):
            eff_xycoords = transform
        eff_textcoords = textcoords if textcoords is not None else eff_xycoords
        eff_clip = (
            bool(annotation_clip)
            if annotation_clip is not None
            else (bool(clip_on) if clip_on is not None else None)
        )

        def _is_foreign_or_figure_coord(spec: Any) -> bool:
            if isinstance(spec, str):
                norm_s = " ".join(spec.strip().lower().replace("_", " ").split())
                return norm_s in (
                    "figure fraction",
                    "figure",
                    "figure points",
                    "figure pixels",
                )
            if isinstance(spec, (tuple, list)):
                return any(_is_foreign_or_figure_coord(s) for s in spec)
            ck, co = _classify_transform(spec, target_ax=self, target_fig=self._figure)
            if ck == "figure":
                return True
            if co is not None and co is not self:
                return True
            return False

        use_figure_overlay_arrow = (
            arrowprops is not None
            and not _is_wcs_transform(transform)
            and self._figure is not None
            and (
                eff_clip is False
                or _is_foreign_or_figure_coord(eff_xycoords)
                or _is_foreign_or_figure_coord(eff_textcoords)
            )
        )

        if (
            use_figure_overlay_arrow
            and arrowprops is not None
            and self._figure is not None
        ):
            from .annotate_helpers import (
                _data_to_axes_frac,
                _get_axes_bounds,
                _get_axes_scale_and_inversion,
                _get_layout_metrics_pt,
            )

            def _point_to_fig_frac(
                pt_val: Any,
                coord_spec: Any,
                ref_data_xy: tuple[float, float] | None = None,
            ) -> tuple[float, float]:
                dx, dy = _resolve_coord(
                    self,
                    pt_val,
                    "axes fraction"
                    if (coord_spec == "data" and eff_in_axes_frac)
                    else coord_spec,
                    ref_xy=ref_data_xy,
                )
                b_left, b_bot, b_w, b_h, f_w, f_h, _ = _get_layout_metrics_pt(self)
                (x0, x1), (y0, y1) = _get_axes_bounds(self)
                xs, ys, ix, iy = _get_axes_scale_and_inversion(self)
                u = _data_to_axes_frac(dx, x0, x1, xs, ix)
                v = _data_to_axes_frac(dy, y0, y1, ys, iy)
                return ((b_left + u * b_w) / f_w, (b_bot + v * b_h) / f_h)

            xy_ref_data = _resolve_coord(
                self,
                xy,
                "axes fraction"
                if (eff_xycoords == "data" and eff_in_axes_frac)
                else eff_xycoords,
            )
            xy_fig = _point_to_fig_frac(xy, eff_xycoords)
            xytext_fig = (
                _point_to_fig_frac(xytext, eff_textcoords, ref_data_xy=xy_ref_data)
                if xytext is not None
                else xy_fig
            )
            overlay_ax = self._figure._ensure_figure_overlay_axes()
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
            props = dict(arrowprops)
            arrow_lw = (
                linewidth
                if linewidth is not None
                else (lw if lw is not None else props.get("lw", props.get("linewidth")))
            )
            props.setdefault("head_length", props.get("headlength", head_length))
            props.setdefault("head_width", props.get("headwidth", head_width))
            _draw_styled_arrow(
                overlay_ax,
                xy_fig,
                xytext_fig,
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
                force_custom=True,
            )
            if hasattr(overlay_ax, "_custom_arrows") and overlay_ax._custom_arrows:
                overlay_ax._custom_arrows[-1]["cross_source"] = {
                    "host_ax": self,
                    "xy": tuple(xy),
                    "xycoords": "axes fraction"
                    if (eff_xycoords == "data" and eff_in_axes_frac)
                    else eff_xycoords,
                    "xytext": tuple(xytext) if xytext is not None else None,
                    "textcoords": "axes fraction"
                    if (eff_textcoords == "data" and eff_in_axes_frac)
                    else eff_textcoords,
                }
            return cast("Axes", self)

        direct_fig_ann = False
        direct_target_ax = self
        blended_record = None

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
                            from ._annotate_helpers_coords import (
                                _normalize_coord_name,
                            )

                            if (
                                isinstance(eff_textcoords, (tuple, list))
                                and len(eff_textcoords) == 2
                            ):
                                xc_raw, yc_raw = eff_textcoords[0], eff_textcoords[1]
                            else:
                                xc_raw, yc_raw = eff_textcoords, eff_textcoords
                            xc_norm = (
                                _normalize_coord_name(xc_raw)
                                if isinstance(xc_raw, str)
                                else ""
                            )
                            yc_norm = (
                                _normalize_coord_name(yc_raw)
                                if isinstance(yc_raw, str)
                                else ""
                            )
                            pt_coords = (
                                "offset points",
                                "offset pixels",
                                "axes points",
                                "axes pixels",
                            )
                            if (
                                eff_xycoords == "data"
                                and (xc_norm in pt_coords or yc_norm in pt_coords)
                                and xc_norm
                                in (*pt_coords, "data", "axes fraction", "axes")
                                and yc_norm
                                in (*pt_coords, "data", "axes fraction", "axes")
                            ):
                                blended_record = {
                                    "owner_handle": self._handle,
                                    "kind": "offset_points",
                                    "ref_x": float(xy_resolved[0]),
                                    "ref_y": float(xy_resolved[1]),
                                    "raw_x": (
                                        _mp_data.coerce_coord_scalar(xytext[0])
                                        if xc_norm == "data"
                                        else float(xytext[0])
                                    ),
                                    "raw_y": (
                                        _mp_data.coerce_coord_scalar(xytext[1])
                                        if yc_norm == "data"
                                        else float(xytext[1])
                                    ),
                                    "x_coord": xc_norm,
                                    "y_coord": yc_norm,
                                    "layout_key": None,
                                }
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
                cast("Axes", self),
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
            return cast("Axes", self)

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
            if self._figure is not None:
                setattr(self._figure, "_fig_ann_count_next", None)
            return cast("Axes", self)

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
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to inspect annotation count before annotate: %s", exc
                )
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
        setattr(direct_target_ax, "_ann_count_next", None)
        if blended_record is not None and ann_idx_before is not None:
            from .annotate_helpers import _register_blended_annotation_record

            blended_record["ann_idx"] = ann_idx_before
            _register_blended_annotation_record(direct_target_ax, blended_record)
        return cast("Axes", self)

    def twinx(self, **kwargs: object) -> Axes:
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

    alty = twinx
