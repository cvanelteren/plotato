"""Figure-level colorbar placement method (`Figure.colorbar`)."""

from __future__ import annotations

import logging

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from ._typing import FormatterLike, LocatorLike
from ._typing import ColormapLike, LevelsLike, NormLike
import numpy as np
from ._figure_grid import AxesGrid
from ._figure_helpers import (
    _VALID_EXTEND,
)
from ._axes_helpers import (
    _INSET_COLORBAR_LOCS,
    _coerce_colorbar_length,
    _coerce_colorbar_width_pt,
    _coerce_fontsize_pt,
    _coerce_unit_pt,
    _normalize_guide_loc,
    _unwrap_plotato_spec,
)
from .axes import (
    Axes,
    Mappable,
    _ArtistHandle,
)
from .colors import Colormap, resolve_cmap_name, to_hex
from .legends import (
    _handle_to_entry_dict,
)
from .rc import rc

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


def _resolve_figure_colorbar_norm(
    *,
    norm: NormLike | None,
    levels: LevelsLike | None,
    discrete: bool | None,
    mappable: Mappable | None,
    resolved_vmin: float,
    resolved_vmax: float,
) -> object:
    """Resolve the Rust-compatible colorbar norm spec for `Figure.colorbar`."""
    cb_norm: object = (
        getattr(norm, "to_plotato_spec")()
        if (norm is not None and hasattr(norm, "to_plotato_spec"))
        else norm
    )
    if cb_norm is not None:
        return cb_norm
    m_norm = getattr(mappable, "norm", None) if mappable is not None else None
    m_discrete = getattr(mappable, "_discrete", None) if mappable is not None else None
    eff_discrete = discrete if discrete is not None else m_discrete
    if levels is not None:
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
        return {"kind": "boundary", "boundaries": edges} if len(edges) >= 2 else None
    if discrete is True:
        if m_norm is not None and getattr(m_norm, "kind", None) in (
            "boundary",
            "discrete",
        ):
            return _unwrap_plotato_spec(m_norm)
        edges = (
            mappable.levels
            if (
                mappable is not None
                and mappable.levels is not None
                and len(mappable.levels) >= 2
            )
            else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
        )
        if m_norm is not None:
            return {
                "kind": "discrete",
                "boundaries": edges,
                "inner": _unwrap_plotato_spec(m_norm),
            }
        return {"kind": "boundary", "boundaries": edges}
    if (
        eff_discrete is not False
        and m_norm is not None
        and getattr(m_norm, "kind", None) in ("boundary", "discrete")
    ):
        return _unwrap_plotato_spec(m_norm)
    if (
        eff_discrete is not False
        and mappable is not None
        and mappable.levels is not None
        and len(mappable.levels) >= 2
    ):
        if m_norm is not None:
            return {
                "kind": "discrete",
                "boundaries": mappable.levels,
                "inner": _unwrap_plotato_spec(m_norm),
            }
        return {"kind": "boundary", "boundaries": mappable.levels}
    if m_norm is not None:
        return _unwrap_plotato_spec(m_norm)
    return None


class _FigureGuidesColorbarMixin(_MixinBase):
    """Figure-level colorbar placement method (`Figure.colorbar`)."""

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        cax: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        cmap: ColormapLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        ticks: LocatorLike | None = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        length_frac: float | None = None,
        draw_edges: bool | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tick_loc: str | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        labelloc: str | None = None,
        labelsize: float | str | None = None,
        ticklabelsize: float | str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: LevelsLike | None = None,
        norm: NormLike | None = None,
        locator: LocatorLike | None = None,
        formatter: FormatterLike | None = None,
        format: Any = None,
        align: str | None = None,
        queue: bool = False,
        **extra_cb_kw: Any,
    ) -> Any:
        """Add a figure-level, spanning, or inset colorbar (auto-discrete for ``contourf``).

        Parameters
        ----------
        mappable : Mappable, str, sequence, or ScalarMappable, optional
            Color-mapped artist returned by ``imshow`` / ``pcolormesh`` / ``contourf`` /
            ``scatter``, a colormap name or :class:`Colormap`, a sequence of colors or
            artist handles for a discrete swatch bar, or a Matplotlib ``ScalarMappable``.
            Defaults to the most recent mappable on the figure's axes when omitted.
        cax : Axes or None, optional
            Optional target axes placeholder accepted for Matplotlib compatibility.
        ax : Axes, int, sequence of (Axes or int), or AxesGrid, optional
            Subplot or collection of subplots that the outer colorbar aligns with.
        loc : str, default 'r'
            Placement side (``"r"``, ``"l"``, ``"t"``, ``"b"``) or inset corner
            (``"ur"``, ``"ul"``, ``"lr"``, ``"ll"``, ``"uc"``, ``"lc"``).
        side : str, optional
            Explicit side override taking precedence over ``loc``.
        span : int or tuple of (int, int), optional
            One-based grid row/column index or inclusive ``(start, stop)`` span along
            the colorbar's long axis.
        row : int or tuple of (int, int), optional
            One-based grid row index or inclusive ``(start, stop)`` row span for the
            colorbar.
        col : int or tuple of (int, int), optional
            One-based grid column index or inclusive ``(start, stop)`` column span for
            the colorbar.
        rows : int or tuple of (int, int), optional
            Alias for ``row`` specifying the grid row span.
        cols : int or tuple of (int, int), optional
            Alias for ``col`` specifying the grid column span.
        cmap : str, Colormap, or sequence of color, optional
            Colormap name, :class:`Colormap` instance, or explicit color sequence
            overriding ``mappable.colormap``.
        vmin : float, optional
            Lower scalar data limit overriding ``mappable.vmin``.
        vmax : float, optional
            Upper scalar data limit overriding ``mappable.vmax``.
        label : str, optional
            Colorbar axis label text (supports Plotato mathtext and Typst markup).
        ticks : sequence of float, optional
            Explicit numeric tick locations along the colorbar axis.
        ticklabels : sequence of str, optional
            Explicit string labels corresponding to ``ticks``.
        width : float or str, optional
            Bar thickness in points or unit string (for example ``"0.18in"`` or ``"12pt"``).
        pad : float or str, optional
            Gap between the colorbar and adjacent axes in points or unit string.
        extend : {'neither', 'min', 'max', 'both'}, optional
            Draw pointed or rectangular out-of-range end caps.
        length : float or str, optional
            Bar length as a fraction of the host axis span (outer) or explicit unit length.
        shrink : float or str, optional
            Matplotlib-compatible alias for ``length``.
        length_frac : float, optional
            Explicit normalized bar length fraction in ``(0, 1]`` for outer colorbars.
        draw_edges : bool, optional
            Draw dividing borders between discrete color bins.
        drawedges : bool, optional
            Matplotlib/UltraPlot alias for ``draw_edges``.
        reverse : bool, optional
            When ``True``, reverse the orientation of the colorbar scale and ticks.
        tick_loc : {'left', 'right', 'top', 'bottom', 'both', 'none'}, optional
            Side of the colorbar where ticks and tick labels are drawn.
        tickloc : str, optional
            UltraPlot alias for ``tick_loc``.
        ticklen : float or str, optional
            Major tick length in points or unit string.
        tickdir : {'in', 'out', 'inout'}, optional
            Direction of colorbar tick marks relative to the bar border.
        minorticks : bool, optional
            Enable or suppress minor ticks along the colorbar scale.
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
            Extension cap length expressed as a fraction of bar length (converted to points).
        extendrect : bool, optional
            When ``True``, draw rectangular rather than triangular extension caps.
        frame : bool, optional
            Draw a background frame around inset colorbars.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        framealpha : float, optional
            Opacity in ``[0, 1]`` for the inset colorbar background frame.
        discrete : bool, optional
            Force discrete boundary bins (``True``) or continuous shading (``False``).
        levels : int or sequence of float, optional
            Number of discrete bins or explicit monotonic boundary edges.
        norm : Norm or dict, optional
            Plotato normalization object (such as ``LogNorm``, ``DivergingNorm``,
            ``BoundaryNorm``) or native norm spec dictionary.
        locator : Locator, str, or dict, optional
            Tick locator instance, preset name (``"auto"``, ``"null"``, ``"log"``),
            or native locator spec dict.
        formatter : Formatter, str, or dict, optional
            Tick formatter instance, preset name (``"sci"``, ``"percent"``, ``"deg"``),
            or native formatter spec dict.
        format : Formatter, str, or dict, optional
            Matplotlib-compatible alias for ``formatter``.
        align : {'center', 'top', 'bottom', 'left', 'right'}, optional
            Alignment of a shortened colorbar along its spanning edge.
        queue : bool, default False
            When ``True``, queue multiple colorbar calls targeting the same edge and
            flush them together before layout/export.
        **extra_cb_kw : Any
            Additional Matplotlib compatibility options such as ``orientation="horizontal"``.

        Returns
        -------
        ColorbarProxy
            Live colorbar proxy bound to the mappable (supporting ``set_label``,
            ``set_ticks``, ``ax``, and figure chaining).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 40)
        >>> y = np.linspace(-2.5, 2.5, 40)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.5 * (X ** 2 + Y ** 2)) * np.cos(2.0 * X)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.2))
        >>> m0 = axs[0].pcolormesh(X, Y, Z, cmap="viridis", vmin=-1.0, vmax=1.0)
        >>> axs[1].pcolormesh(X, Y, -Z, cmap="viridis", vmin=-1.0, vmax=1.0)
        >>> fig.colorbar(m0, loc="r", label=r"Potential ($\\Phi$, V)", extend="both")
        >>> assert len(fig.to_svg()) > 0
        """
        if "orientation" in extra_cb_kw and side is None and loc == "r":
            ori = str(extra_cb_kw.pop("orientation")).strip().lower()
            if ori.startswith("h"):
                loc = "b"
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        artist_discrete_colors: list[str] | None = None
        artist_discrete_labels: list[str | None] | None = None
        if isinstance(mappable, str) or hasattr(mappable, "to_plotato_name"):
            if cmap is None:
                cmap = cast("ColormapLike", mappable)
            mappable = None
        elif isinstance(mappable, (list, tuple)):
            if len(mappable) == 0:
                mappable = None
            elif all(
                isinstance(v, str)
                or (
                    isinstance(v, (tuple, list))
                    and len(v) in (3, 4)
                    and all(
                        isinstance(x, (int, float, np.number))
                        and not isinstance(x, bool)
                        for x in v
                    )
                )
                for v in mappable
            ):
                if cmap is None:
                    artist_discrete_colors = [
                        v if isinstance(v, str) else to_hex(v, keep_alpha=True)
                        for v in mappable
                    ]
                mappable = None
            else:
                first_m = next((v for v in mappable if isinstance(v, Mappable)), None)
                if first_m is not None:
                    mappable = first_m
                else:
                    cache: dict[str, Any] = {}
                    disc_cols: list[str] = []
                    lbls: list[str | None] = []
                    for item in mappable:
                        ent = _handle_to_entry_dict(item, figure_spec_cache=cache)
                        c = ent.get("color")
                        if c is not None:
                            disc_cols.append(str(c))
                            lbls.append(ent.get("label"))
                    if disc_cols and cmap is None:
                        artist_discrete_colors = disc_cols
                        artist_discrete_labels = lbls
                    mappable = None
        if mappable is not None and not isinstance(mappable, Mappable):
            if isinstance(mappable, _ArtistHandle):
                ent = _handle_to_entry_dict(mappable)
                if ent.get("color") is not None and cmap is None:
                    artist_discrete_colors = [str(ent["color"])]
                    artist_discrete_labels = [ent.get("label")]
                mappable = None
            else:
                # Matplotlib ScalarMappable (e.g., from Seaborn `sns.heatmap`)
                if cmap is None and hasattr(mappable, "get_cmap"):
                    try:
                        cmap = mappable.get_cmap()
                    except (AttributeError, TypeError, ValueError) as _exc:
                        _LOGGER.debug(
                            "_figure_guides_colorbar.colorbar: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
                if (vmin is None or vmax is None) and hasattr(mappable, "get_clim"):
                    try:
                        c0_v, c1_v = mappable.get_clim()
                        if vmin is None and c0_v is not None:
                            vmin = float(c0_v)
                        if vmax is None and c1_v is not None:
                            vmax = float(c1_v)
                    except (AttributeError, TypeError, ValueError) as _exc:
                        _LOGGER.debug(
                            "_figure_guides_colorbar.colorbar: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
                mappable = None
        if mappable is None and artist_discrete_colors is None:
            for a in self._axes:
                if a._last_mappable is not None:
                    mappable = a._last_mappable
                    break
        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            ax=ax,
            one_based=True,
        )
        cmap_obj: Colormap | None = None
        if artist_discrete_colors is not None:
            resolved_cmap = self._register_discrete_colors_cmap(artist_discrete_colors)
            n_art = len(artist_discrete_colors)
            if norm is None and levels is None:
                norm = {
                    "kind": "boundary",
                    "boundaries": [float(i) - 0.5 for i in range(n_art + 1)],
                }
                if vmin is None:
                    vmin = -0.5
                if vmax is None:
                    vmax = float(n_art) - 0.5
            if (
                ticks is None
                and ticklabels is None
                and formatter is None
                and format is None
                and artist_discrete_labels is not None
                and all(lbl is not None for lbl in artist_discrete_labels)
            ):
                ticks = [float(i) for i in range(n_art)]
                ticklabels = [str(lbl) for lbl in artist_discrete_labels]
        elif isinstance(cmap, Colormap):
            cmap_obj = cmap
        elif isinstance(cmap, (list, tuple)):
            cmap_obj = Colormap(cmap)
        elif isinstance(cmap, str):
            from .colors import _lookup_custom_cmap

            cmap_obj = _lookup_custom_cmap(cmap.strip())

        if artist_discrete_colors is not None:
            pass
        elif cmap_obj is not None:
            resolved_cmap = cmap_obj.to_plotato_name()
            if cmap_obj.is_custom_or_sliced() and resolved_cmap is not None:
                lut = [tuple(entry) for entry in cmap_obj.to_lut(256)]
                self._handle.register_colormap(resolved_cmap, lut)
        else:
            resolved_cmap = (
                resolve_cmap_name(cmap)
                if cmap is not None
                else (
                    mappable.colormap
                    if mappable is not None
                    else (resolve_cmap_name(rc["cmap"]) or "Fire")
                )
            )

        resolved_vmin = (
            float(vmin)
            if vmin is not None
            else (mappable.vmin if mappable is not None else 0.0)
        )
        resolved_vmax = (
            float(vmax)
            if vmax is not None
            else (mappable.vmax if mappable is not None else 1.0)
        )
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        eff_length = _coerce_colorbar_length(
            length if length is not None else shrink, is_inset=is_inset
        )
        eff_length_frac = (
            float(length_frac)
            if length_frac is not None
            else (eff_length if (not is_inset and eff_length is not None) else None)
        )
        eff_frame = frameon if frameon is not None else frame
        eff_draw_edges = draw_edges if draw_edges is not None else drawedges
        eff_tick_loc = tick_loc if tick_loc is not None else tickloc

        cb_norm = _resolve_figure_colorbar_norm(
            norm=norm,
            levels=levels,
            discrete=discrete,
            mappable=mappable,
            resolved_vmin=resolved_vmin,
            resolved_vmax=resolved_vmax,
        )

        eff_ticks = ticks
        cb_locator: Any = None
        loc_obj: Any = None
        if locator is not None:
            if isinstance(locator, dict):
                cb_locator = locator
            elif isinstance(locator, str) and locator.strip().lower() in (
                "auto",
                "null",
                "none",
                "log",
            ):
                cb_locator = locator.strip().lower()
                from .tickers import Locator as _Locator

                loc_obj = _Locator(cb_locator)
            else:
                from .tickers import BaseLocator as _BaseLocator
                from .tickers import Locator as _Locator

                loc_obj = (
                    locator
                    if (
                        isinstance(locator, _BaseLocator)
                        or hasattr(locator, "to_plotato_spec")
                    )
                    else _Locator(locator)
                )
                spec = (
                    loc_obj.to_plotato_spec()
                    if hasattr(loc_obj, "to_plotato_spec")
                    else None
                )
                if spec is not None:
                    cb_locator = spec
                elif eff_ticks is None and hasattr(loc_obj, "tick_values"):
                    eff_ticks = [
                        float(v)
                        for v in loc_obj.tick_values(resolved_vmin, resolved_vmax)
                    ]

        eff_formatter = formatter if formatter is not None else format
        cb_formatter: Any = None
        if eff_formatter is None and ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}
        elif eff_formatter is not None:
            if isinstance(eff_formatter, dict):
                cb_formatter = eff_formatter
            elif isinstance(eff_formatter, str) and eff_formatter.strip().lower() in (
                "auto",
                "null",
                "none",
                "simple",
                "sci",
                "scientific",
                "sigfig",
                "percent",
                "pct",
                "deg",
                "degree",
                "lon",
                "deglon",
                "lat",
                "deglat",
                "dms",
                "dmslon",
                "dmslat",
            ):
                cb_formatter = eff_formatter.strip().lower()
            else:
                from .tickers import AutoLocator as _AutoLocator
                from .tickers import BaseFormatter as _BaseFormatter
                from .tickers import Formatter as _Formatter

                fmt_obj = (
                    eff_formatter
                    if (
                        isinstance(eff_formatter, _BaseFormatter)
                        or hasattr(eff_formatter, "to_plotato_spec")
                    )
                    else _Formatter(eff_formatter)
                )
                spec = (
                    getattr(fmt_obj, "to_plotato_spec")()
                    if hasattr(fmt_obj, "to_plotato_spec")
                    else None
                )
                if spec is not None:
                    cb_formatter = spec
                else:
                    if eff_ticks is None:
                        fallback_loc = (
                            loc_obj
                            if (loc_obj is not None and hasattr(loc_obj, "tick_values"))
                            else _AutoLocator()
                        )
                        eff_ticks = [
                            float(v)
                            for v in fallback_loc.tick_values(
                                resolved_vmin, resolved_vmax
                            )
                        ]
                    if hasattr(fmt_obj, "format_ticks"):
                        labels = getattr(fmt_obj, "format_ticks")(eff_ticks)
                    elif callable(fmt_obj):
                        tick_iter = (
                            list(eff_ticks)
                            if isinstance(eff_ticks, Sequence)
                            else np.asarray(eff_ticks, dtype=np.float64)
                            .ravel()
                            .tolist()
                        )
                        labels = [str(fmt_obj(float(v))) for v in tick_iter]
                    else:
                        labels = []
                    cb_formatter = {"kind": "fixed", "labels": labels}

        cb_extra_kw: dict[str, Any] = {}
        if cb_locator is not None:
            cb_extra_kw["locator"] = cb_locator
        if cb_formatter is not None:
            cb_extra_kw["formatter"] = cb_formatter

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
            "length": eff_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": eff_length_frac,
            "draw_edges": bool(eff_draw_edges) if eff_draw_edges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": str(eff_tick_loc) if eff_tick_loc is not None else None,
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
            "align": str(align) if align is not None else None,
            **cb_extra_kw,
        }
        target_key = (target_kind, axes_id, r0, r1, c0, c1)
        cb_id, slot_ref = self._handle_colorbar_queue(
            target_key=target_key,
            norm_loc=_normalize_guide_loc(eff_side, "r"),
            queue=bool(queue),
            cb_kw=cb_kw,
            explicit_cmap=(cmap is not None),
            explicit_vmin=(vmin is not None),
            explicit_vmax=(vmax is not None),
        )
        cb_ax = (
            self._axes[axes_id]
            if (axes_id is not None and 0 <= axes_id < len(self._axes))
            else (self._axes[0] if self._axes else None)
        )
        proxy = self._make_colorbar_proxy(cb_id, slot_ref, host_ax=cb_ax, fallback=self)
        if isinstance(mappable, Mappable):
            mappable._bind_colorbar(
                proxy,
                explicit_cmap=(cmap is not None),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
                explicit_norm=(norm is not None or levels is not None),
            )
        return proxy
