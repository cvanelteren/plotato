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
from ._axes_helpers_text_sync import (
    _commit_annotation_index,
    _peek_annotation_index,
)
from ._editor_capture import (
    is_edit_mode_active as _is_edit_mode_active,
    record_tracked_artist as _record_tracked_artist,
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
            edit_active = _is_edit_mode_active(self._figure)
            has_gid = extra_kwargs.get("gid") is not None
            patch_idx_before: int | None = None
            ann_idx_arrow_before: int | None = None
            if hasattr(self._handle, "spec_meta_json"):
                try:
                    pre_doc = json.loads(self._handle.spec_meta_json())
                    from .annotate_helpers import _find_axes_spec_entry

                    ax_sp_pre = _find_axes_spec_entry(pre_doc, int(self._id))
                    if ax_sp_pre is not None:
                        patch_idx_before = len(ax_sp_pre.get("patches") or ())
                        ann_idx_arrow_before = len(ax_sp_pre.get("annotations") or ())
                except (
                    AttributeError,
                    KeyError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    _LOGGER.debug(
                        "Failed to inspect axes patch count before annotate: %s", exc
                    )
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
            tc_str = (
                str(eff_textcoords).strip().lower()
                if isinstance(eff_textcoords, str)
                else "custom"
            )
            cs_name = (
                "offset_points"
                if tc_str == "offset points"
                else (
                    "axes"
                    if tc_str in ("axes fraction", "axes")
                    else (
                        "figure"
                        if tc_str in ("figure fraction", "figure")
                        else ("data" if tc_str == "data" else "custom")
                    )
                )
            )
            eff_xyt_meta = (
                [float(xytext[0]), float(xytext[1])]
                if cs_name in ("offset_points", "axes", "figure")
                and xytext is not None
                and isinstance(xytext, (tuple, list))
                and len(xytext) >= 2
                else [float(tx), float(ty)]
            )
            arr_gid = str(extra_kwargs["gid"]) if has_gid else None
            if patch_idx_before is not None:
                if arr_gid is not None:
                    gid_store = getattr(self._figure, "_editor_arrow_gids", None)
                    if not isinstance(gid_store, dict):
                        gid_store = {}
                        setattr(self._figure, "_editor_arrow_gids", gid_store)
                    gid_store.setdefault(int(self._id), []).append(
                        (patch_idx_before, arr_gid)
                    )
                ameta_store = getattr(self._figure, "_editor_arrow_meta", None)
                if not isinstance(ameta_store, dict):
                    ameta_store = {}
                    setattr(self._figure, "_editor_arrow_meta", ameta_store)
                ameta_store.setdefault(int(self._id), {})[patch_idx_before] = {
                    "xy": [float(xy_resolved[0]), float(xy_resolved[1])],
                    "xytext": eff_xyt_meta,
                    "coord_space": cs_name,
                    "textcoords": tc_str,
                    "gid": arr_gid,
                }
            if edit_active:
                bind_info: dict[str, Any] = {
                    "slot_kind": "arrow_patch",
                    "axes_id": int(self._id),
                }
                if patch_idx_before is not None:
                    bind_info["patch_idx"] = patch_idx_before
                if ann_idx_arrow_before is not None:
                    try:
                        post_doc = json.loads(self._handle.spec_meta_json())
                        from .annotate_helpers import _find_axes_spec_entry

                        ax_sp_post = _find_axes_spec_entry(post_doc, int(self._id))
                        if (
                            ax_sp_post is not None
                            and len(ax_sp_post.get("annotations") or ())
                            > ann_idx_arrow_before
                        ):
                            bind_info["ann_idx"] = ann_idx_arrow_before
                    except (
                        AttributeError,
                        KeyError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ) as exc:
                        _LOGGER.debug(
                            "Failed to inspect axes annotation count after annotate: %s",
                            exc,
                        )
                _record_tracked_artist(
                    self._figure,
                    kind="annotate",
                    axes_id=int(self._id),
                    call_method="annotate",
                    props={
                        "text": str(text),
                        "xy": [float(xy_resolved[0]), float(xy_resolved[1])],
                        "xytext": eff_xyt_meta,
                        "fontsize": float(fs) if fs is not None else 9.0,
                        "color": str(color) if color is not None else "#000000",
                        "ha": str(eff_ha).lower() if eff_ha is not None else "left",
                        "va": str(eff_va).lower() if eff_va is not None else "center",
                        "coord_space": cs_name,
                        "textcoords": tc_str,
                    },
                    binding=bind_info,
                    gid=arr_gid,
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

        ann_idx_before = _peek_annotation_index(
            direct_target_ax,
            self._handle,
            is_figure=False,
            axes_id=int(direct_target_ax._id),
        )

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
        _commit_annotation_index(direct_target_ax, ann_idx_before, is_figure=False)
        if blended_record is not None and ann_idx_before is not None:
            from .annotate_helpers import _register_blended_annotation_record

            blended_record["ann_idx"] = ann_idx_before
            _register_blended_annotation_record(direct_target_ax, blended_record)
        tc_str = (
            str(eff_textcoords).strip().lower()
            if isinstance(eff_textcoords, str)
            else ("axes fraction" if eff_in_axes_frac else "custom")
        )
        cs_name = (
            "offset_points"
            if tc_str == "offset points"
            else (
                "axes"
                if eff_in_axes_frac or tc_str in ("axes fraction", "axes")
                else ("data" if tc_str == "data" else "custom")
            )
        )
        eff_xyt_meta = (
            [float(xytext[0]), float(xytext[1])]
            if cs_name in ("offset_points", "axes")
            and xytext is not None
            and isinstance(xytext, (tuple, list))
            and len(xytext) >= 2
            else [float(tx), float(ty)]
        )
        ann_gid = (
            str(extra_kwargs["gid"]) if extra_kwargs.get("gid") is not None else None
        )
        if ann_idx_before is not None:
            meta_store = getattr(self._figure, "_editor_ann_meta", None)
            if not isinstance(meta_store, dict):
                meta_store = {}
                setattr(self._figure, "_editor_ann_meta", meta_store)
            meta_store.setdefault(int(direct_target_ax._id), {})[ann_idx_before] = {
                "xy": [float(xy_resolved[0]), float(xy_resolved[1])],
                "xytext": eff_xyt_meta,
                "coord_space": cs_name,
                "textcoords": tc_str,
                "gid": ann_gid,
            }
        if _is_edit_mode_active(self._figure):
            _record_tracked_artist(
                self._figure,
                kind="annotate",
                axes_id=int(direct_target_ax._id),
                call_method="annotate",
                props={
                    "text": str(text),
                    "xy": [float(xy_resolved[0]), float(xy_resolved[1])],
                    "xytext": eff_xyt_meta,
                    "fontsize": float(fs) if fs is not None else 9.0,
                    "color": str(color) if color is not None else "#000000",
                    "ha": str(eff_ha).lower() if eff_ha is not None else "left",
                    "va": str(eff_va).lower() if eff_va is not None else "center",
                    "coord_space": cs_name,
                    "textcoords": tc_str,
                },
                binding={
                    "slot_kind": "axes_annotation",
                    "axes_id": int(direct_target_ax._id),
                    "ann_idx": ann_idx_before,
                    "is_figure_ann": False,
                    "coord_space": cs_name,
                    "textcoords": tc_str,
                },
                gid=ann_gid,
            )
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
