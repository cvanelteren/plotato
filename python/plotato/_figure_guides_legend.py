"""Figure-level legend, entry/category/numeric/size/geo legend, and text getters."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import ArrayLike, ColorLike, ColorSequence, LabelLike, SizeLike
import numpy as np
from ._figure_grid import AxesGrid
from ._figure_helpers import (
    _coerce_color_arg,
    _coerce_spacing_pt,
)
from ._typing import LegendLoc
from .axes import (
    Axes,
    Mappable,
    _ArtistHandle,
    _normalize_guide_loc,
)
from .legends import (
    LegendEntry,
    _build_legend_entries,
)
from .rc import rc
from .units import units

if TYPE_CHECKING:
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureGuidesLegendMixin(_MixinBase):
    """Figure-level legend, entry/category/numeric/size/geo legend, and text getters."""

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str = "b",
        handles: Sequence[object] | None = None,
        labels: Sequence[object] | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        axes_ids: Sequence[int] | None = None,
        order: str | None = None,
        center: bool | None = None,
        alphabetize: bool | None = None,
        reverse: bool | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        frame_alpha: float | None = None,
        framealpha: float | None = None,
        fancybox: bool | None = None,
        shadow: bool | None = None,
        align: str | None = None,
        columnspacing: float | str | None = None,
        handlelength: float | str | None = None,
        handletextpad: float | str | None = None,
        borderpad: float | str | None = None,
        labelspacing: float | str | None = None,
        pad: float | str | None = None,
        bbox_to_anchor: tuple[float, float]
        | tuple[float, float, float, float]
        | None = None,
        queue: bool = False,
        labelcolor: ColorLike | None = None,
        **extra_kwargs: Any,
    ) -> Figure:
        """Add a figure-level or spanning legend across one or more subplots.

        Parameters
        ----------
        *args : Any
            Optional Matplotlib-style positional shorthands: ``(loc,)``, ``(handles,)``,
            ``(labels,)``, or ``(handles, labels)``.
        loc : LegendLoc or str, default 'b'
            Outer placement side (``"b"``, ``"t"``, ``"l"``, ``"r"``) or inset corner.
        handles : sequence, optional
            Explicit artist handles, :class:`Mappable`, :class:`Axes`, or
            :class:`LegendEntry` objects (auto-collected from subplots if omitted).
        labels : sequence of str, optional
            Override legend labels aligned with ``handles``.
        span : int or tuple of (int, int), optional
            Zero-based grid row/column index or inclusive span along the legend's edge.
        row : int or tuple of (int, int), optional
            Zero-based grid row index or inclusive row span for the legend.
        col : int or tuple of (int, int), optional
            Zero-based grid column index or inclusive column span for the legend.
        rows : int or tuple of (int, int), optional
            Alias for ``row`` specifying the legend's grid row span.
        cols : int or tuple of (int, int), optional
            Alias for ``col`` specifying the legend's grid column span.
        ax : Axes, int, sequence of (Axes or int), or AxesGrid, optional
            Subplot(s) to align the outer legend with and collect auto entries from.
        title : str, optional
            Optional header title displayed above the legend entries.
        ncols : int, optional
            Number of columns in the legend grid.
        ncol : int, optional
            Matplotlib-compatible alias for ``ncols``.
        frame : bool, optional
            Draw a background box and border around the legend.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        fontsize : float, optional
            Font size in points for legend labels.
        axes_ids : sequence of int, optional
            Explicit native axes IDs to collect labeled series entries from.
        order : {'C', 'F'}, optional
            Fill order for multi-column legends (row-major ``"C"`` or column-major ``"F"``).
        center : bool, optional
            Center incomplete final rows horizontally in multi-column legends.
        alphabetize : bool, optional
            Sort legend entries alphabetically by label text.
        reverse : bool, optional
            Reverse the order of legend entries.
        facecolor : str or RGBA tuple, optional
            Background fill color of the legend frame (hex/CSS string or RGBA tuple).
        edgecolor : str or RGBA tuple, optional
            Border stroke color of the legend frame (hex/CSS string or RGBA tuple).
        frame_alpha : float, optional
            Opacity in ``[0, 1]`` for the legend background frame.
        framealpha : float, optional
            Matplotlib-compatible alias for ``frame_alpha``.
        fancybox : bool, optional
            Use rounded corners on the legend frame when ``True``.
        shadow : bool, optional
            Draw a subtle drop shadow behind the legend box.
        align : {'center', 'left', 'right', 'top', 'bottom'}, optional
            Alignment of the outer legend along its edge.
        columnspacing : float or str, optional
            Horizontal spacing between legend columns in ems (numeric) or unit string.
        handlelength : float or str, optional
            Handle swatch length in font-size ems (numeric) or unit string.
        handletextpad : float or str, optional
            Gap between legend handle swatch and entry label in ems or unit string.
        borderpad : float or str, optional
            Inner padding between legend contents and frame border in ems or unit string.
        labelspacing : float or str, optional
            Vertical spacing between legend rows in ems or unit string.
        pad : float or str, optional
            Padding between the legend and adjacent axes in points or unit string.
        bbox_to_anchor : tuple of 2 or 4 floats, optional
            Explicit Matplotlib-style anchor point ``(x, y)`` or box ``(x, y, w, h)``.
        queue : bool, default False
            When ``True``, queue multiple legend calls targeting the same edge and
            merge their entries before layout/export.
        labelcolor : str, color, or sequence of color, optional
            Legend text color (Matplotlib semantics): a single color, one color per entry,
            or ``"linecolor"`` / ``"markerfacecolor"`` (``"mfc"``) /
            ``"markeredgecolor"`` (``"mec"``). Defaults to ``rc["legend.labelcolor"]``,
            then ``rc["text.color"]`` when modified.
        **extra_kwargs : Any
            Additional compatibility options such as ``label_color``.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 120)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.0))
        >>> axs[0].plot(t, np.exp(-0.2 * t), color="#2563eb", label="Model A")
        >>> axs[1].plot(t, np.exp(-0.4 * t), color="#dc2626", label="Model B")
        >>> fig.legend(loc="b", ncols=2, frameon=False)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends_mod

        alias_labelcolor = extra_kwargs.pop("label_color", None)
        if labelcolor is None:
            labelcolor = alias_labelcolor
        lc_spec = _legends_mod._effective_labelcolor(labelcolor)
        if len(args) == 1:
            if isinstance(args[0], str):
                loc = args[0]
            elif isinstance(args[0], (_ArtistHandle, Mappable, Axes, LegendEntry)):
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

        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            ax=ax,
            one_based=False,
        )
        cols_val = ncols if ncols is not None else ncol
        eff_frame = frameon if frameon is not None else frame
        eff_alpha = frame_alpha if frame_alpha is not None else framealpha

        entries = _build_legend_entries(handles=handles, labels=labels)
        if entries is not None:
            self._last_legend_entries = entries

        eff_leg_fs = (
            float(fontsize)
            if fontsize is not None
            else float(rc.get("legend.fontsize", rc["font.size"]))
        )
        eff_colspacing: float | None = None
        if columnspacing is not None:
            eff_colspacing = float(
                units(columnspacing, numeric="em", dest="pt", fontsize=eff_leg_fs)
            )
        eff_borderpad = (
            float(units(borderpad, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if borderpad is not None
            else None
        )
        eff_handlelength = (
            float(units(handlelength, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if handlelength is not None
            else None
        )
        eff_handletextpad = (
            float(units(handletextpad, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if handletextpad is not None
            else None
        )
        eff_labelspacing = (
            float(units(labelspacing, numeric="em", dest="pt", fontsize=eff_leg_fs))
            if labelspacing is not None
            else None
        )
        borderaxespad = extra_kwargs.pop("borderaxespad", None)
        eff_pad = _coerce_spacing_pt(pad)
        if eff_pad is None and borderaxespad is not None:
            eff_pad = float(
                units(borderaxespad, numeric="em", dest="pt", fontsize=eff_leg_fs)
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
            "loc": loc,
            "title": title,
            "ncols": cols_val,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "fontsize": float(fontsize) if fontsize is not None else None,
            "auto_entries_from_axes_ids": list(axes_ids)
            if axes_ids is not None
            else None,
            "entries": entries,
            "order": str(order) if order is not None else None,
            "center": bool(center) if center is not None else None,
            "alphabetize": bool(alphabetize) if alphabetize is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "facecolor": _coerce_color_arg(facecolor),
            "edgecolor": _coerce_color_arg(edgecolor),
            "frame_alpha": float(eff_alpha) if eff_alpha is not None else None,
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
        target_key = (target_kind, axes_id, r0, r1, c0, c1)
        norm_loc = _normalize_guide_loc(loc, "b")
        try:
            before_id = self._handle.last_legend_id()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "Failed to query last_legend_id before figure legend: %s", exc
            )
            before_id = None
        self._handle_legend_queue(
            target_key=target_key,
            norm_loc=norm_loc,
            queue=bool(queue),
            leg_kw=leg_kw,
            auto_axes_id=axes_id,
        )
        if hasattr(self._handle, "legend_text_info"):
            queued_slot = (
                self._guide_queue.get(("legend", target_key, norm_loc))
                if queue
                else None
            )
            if queued_slot is not None:
                ref = _legends_mod._LegendRef(
                    self,
                    slot=queued_slot,
                    target_key=(target_key, norm_loc),
                    figure=self,
                )
            else:
                ref = _legends_mod._LegendRef.for_last_added(
                    self, before_id, figure=self
                )
            if lc_spec is not None and (lc_spec[0] != "single" or queued_slot):
                ref.apply_labelcolor(lc_spec)
            self._last_legend_ref = ref
        return cast("Figure", self)

    def get_texts(self) -> list[object]:
        """Return live text proxies of the last figure legend's labels in display order.

        For example, ``fig.legend(); fig.get_texts()[0].set_color("w")`` recolors
        that legend entry directly in the figure specification.

        Returns
        -------
        list of LegendTextProxy
            Ordered text proxies for each label in the most recently added figure legend
            (empty list if no figure legend has been added).
        """
        from . import legends as _legends_mod

        ref = _legends_mod._legend_ref_for(self)
        if ref is None:
            return []
        return ref.texts() or []

    def get_legend(self) -> object:
        """Return a live Matplotlib-style proxy of the last figure legend, or ``None``.

        Returns
        -------
        LegendProxy or None
            Proxy exposing ``get_texts()`` and legend styling hooks, or ``None`` if
            the figure has no figure-level legend yet.
        """
        from . import legends as _legends_mod

        return _legends_mod._legend_proxy_for(self)

    def entrylegend(self, entries: object, **kwargs: object) -> Figure:
        """Add a figure-level or spanning legend from explicit :class:`LegendEntry` items.

        Parameters
        ----------
        entries : sequence of (LegendEntry or mapping)
            Explicit legend entry specifications defining label, color, marker, line
            style, hatch, or swatch geometry for each item.
        **kwargs : Any
            Placement and styling options forwarded to :meth:`Figure.legend`
            (such as ``loc``, ``ncols``, ``title``, ``frameon``, ``span``).

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.entrylegend(self, entries, **kwargs)  # type: ignore[return-value]

    def catlegend(
        self,
        labels: LabelLike,
        colors: ColorLike | ColorSequence | None = None,
        **kwargs: object,
    ) -> Figure:
        """Add a figure-level or spanning categorical swatch legend.

        Parameters
        ----------
        labels : sequence of str or mapping
            Category label strings (or a ``dict[str, color]`` mapping labels directly
            to fill/stroke colors).
        colors : sequence of color, str, or Colormap, optional
            Explicit per-category colors or colormap name sampled across ``labels``.
        **kwargs : Any
            Additional legend builder options (``kind``, ``loc``, ``ncols``, ``title``,
            ``frameon``, ``handle_kw``) forwarded to :func:`plotato.legends.catlegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.catlegend(self, labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def numlegend(self, values: ArrayLike | None = None, **kwargs: object) -> Figure:
        """Add a figure-level or spanning numeric-level legend.

        Parameters
        ----------
        values : sequence of float, Mappable, or None, optional
            Numeric levels to sample colors/markers for, or a :class:`Mappable` whose
            scalar range and colormap are sampled automatically.
        **kwargs : Any
            Additional options (``n``, ``cmap``, ``fmt``, ``kind``, ``loc``, ``title``)
            forwarded to :func:`plotato.legends.numlegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.numlegend(self, values, **kwargs)  # type: ignore[return-value]

    def sizelegend(self, sizes: SizeLike | None = None, **kwargs: object) -> Figure:
        """Add a figure-level or spanning marker-size legend.

        Parameters
        ----------
        sizes : sequence of float or None, optional
            Representative data or marker sizes to display in the legend (inferred
            automatically from scatter series when omitted).
        **kwargs : Any
            Additional options (``color``, ``marker``, ``fmt``, ``loc``, ``title``)
            forwarded to :func:`plotato.legends.sizelegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.sizelegend(self, sizes, **kwargs)  # type: ignore[return-value]

    def geolegend(
        self,
        entries_or_labels: object,
        colors: ColorLike | ColorSequence | None = None,
        **kwargs: object,
    ) -> Figure:
        """Add a figure-level or spanning geographic or choropleth patch legend.

        Parameters
        ----------
        entries_or_labels : sequence of str, sequence of LegendEntry, or mapping
            Region/class names, ``LegendEntry`` items, or ``{label: color}`` mapping
            for choropleth or hatched geographic map classes.
        colors : sequence of color or str, optional
            Fill colors aligned with ``entries_or_labels`` when not embedded in entries.
        **kwargs : Any
            Additional options (``hatches``, ``loc``, ``ncols``, ``title``, ``frameon``)
            forwarded to :func:`plotato.legends.geolegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.geolegend(self, entries_or_labels, colors=colors, **kwargs)  # type: ignore[return-value]
