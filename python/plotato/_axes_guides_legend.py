"""Axes legend and specialized entry/category/numeric/size/geo legend methods."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import ArrayLike, ColorLike, ColorSequence, LabelLike, SizeLike
import numpy as np
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _coerce_handle_color,
    _coerce_single_color,
    _color_obj_to_hex,
    _normalize_guide_loc,
)
from ._typing import LegendLoc
from ._editor_capture import (
    is_edit_mode_active as _is_edit_mode_active,
    record_tracked_artist as _record_tracked_artist,
)
from .rc import rc
from .units import units as _units

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesGuidesLegendMixin(_MixinBase):
    """Axes legend and specialized entry/category/numeric/size/geo legend methods."""

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str | None = None,
        handles: Sequence[object] | None = None,
        labels: Sequence[object] | None = None,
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
        handlelength: float | str | None = None,
        handleheight: float | str | None = None,
        handletextpad: float | str | None = None,
        borderpad: float | str | None = None,
        labelspacing: float | str | None = None,
        pad: float | str | None = None,
        bbox_to_anchor: tuple[float, float]
        | tuple[float, float, float, float]
        | None = None,
        handler_map: Mapping[object, object] | None = None,
        labelcolor: ColorLike | None = None,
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
        borderaxespad = extra_kwargs.pop("borderaxespad", None)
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
            borderaxespad,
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
            dedup_h = []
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
                    mat_entries: list[dict[str, object]] = []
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
                                    ent_d: dict[str, object] = {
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
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _LOGGER.debug(
                    "Failed to materialize legend entries from spec_meta_json: %s", exc
                )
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
        eff_borderpad = (
            float(_units(borderpad, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if borderpad is not None
            else None
        )
        eff_handlelength = (
            float(_units(handlelength, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if handlelength is not None
            else None
        )
        eff_handletextpad = (
            float(_units(handletextpad, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if handletextpad is not None
            else None
        )
        eff_labelspacing = (
            float(_units(labelspacing, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if labelspacing is not None
            else None
        )
        eff_pad = (
            float(_units(pad, numeric="em", dest="pt", fontsize=float(rc["font.size"])))
            if pad is not None
            else (
                float(
                    _units(borderaxespad, numeric="em", dest="pt", fontsize=eff_leg_fs)
                )
                if borderaxespad is not None
                else None
            )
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

        leg_kw = {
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
            "borderpad": eff_borderpad,
            "handlelength": eff_handlelength,
            "handletextpad": eff_handletextpad,
            "labelspacing": eff_labelspacing,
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
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to query existing axes legend IDs: %s", exc)
                replaced_ids = []
        queued_slot: dict[str, object] | None = None
        try:
            before_id = self._handle.last_legend_id()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query last_legend_id before axes legend: %s", exc)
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
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug(
                    "Failed to remove replaced axes legend %s: %s", old_id, exc
                )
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
        if _is_edit_mode_active(self._figure):
            leg_id_now = None
            if hasattr(self._handle, "last_legend_id"):
                leg_id_now = self._handle.last_legend_id()
            _record_tracked_artist(
                self._figure,
                kind="legend",
                axes_id=int(self._id),
                call_method="legend",
                props={
                    "loc": norm_loc,
                    "title": title or "",
                    "fontsize": float(eff_leg_fs),
                },
                binding={
                    "slot_kind": "legend",
                    "axes_id": int(self._id),
                    "legend_id": leg_id_now,
                },
                gid=extra_kwargs.get("gid"),
            )
        return cast("Axes", self)

    add_legend = legend

    def entrylegend(self, entries: object, **kwargs: object) -> Axes:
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

    def catlegend(
        self,
        labels: LabelLike,
        colors: ColorLike | ColorSequence | None = None,
        **kwargs: object,
    ) -> Axes:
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

    def numlegend(self, values: ArrayLike | None = None, **kwargs: object) -> Axes:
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

    def sizelegend(self, sizes: SizeLike | None = None, **kwargs: object) -> Axes:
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
        self,
        entries_or_labels: object,
        colors: ColorLike | ColorSequence | None = None,
        **kwargs: object,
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
