"""Semantic entry, categorical, and numeric legend builders."""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._typing import ColorLike, ColorSequence, NormLike

import numpy as np

from ._axes_helpers import _normalize_guide_loc as _normalize_loc
from ._legends_entries import (
    LegendEntry,
    _color_to_hex,
    _format_numeric_value,
    _normalize_entries,
    _resolve_colors_for_count,
    _resolve_per_label_style,
    _resolve_target,
    _split_entry_and_legend_kwargs,
)
from ._legends_proxies import _LegendProxy, _LegendRef
from ._legends_registry import _TARGET_SPAN_KEYS, _effective_labelcolor
from .colors import Colormap, Cycle

if TYPE_CHECKING:
    from .axes import Axes
    from .figure import Figure

_LOGGER = logging.getLogger("plotato")


def entrylegend(
    target: Axes | Figure,
    entries: Sequence[LegendEntry | Mapping[str, object] | tuple[str, Any]]
    | Mapping[str, object],
    *,
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    ncol: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    order: str | None = None,
    center: bool | None = None,
    alphabetize: bool | None = None,
    reverse: bool | None = None,
    facecolor: ColorLike | ColorSequence | None = None,
    edgecolor: ColorLike | ColorSequence | None = None,
    frame_alpha: float | None = None,
    fancybox: bool | None = None,
    shadow: bool | None = None,
    align: str | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a legend constructed from explicit ``LegendEntry`` items to an ``Axes`` or ``Figure``.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the legend.
    entries : Sequence[LegendEntry | Mapping | tuple[str, Any]] or Mapping[str, object]
        Explicit legend entries as ``LegendEntry`` instances, style dicts,
        ``(label, color)`` tuples, or a ``{label: color_or_dict}`` mapping.
    loc : str, default: "ur"
        Legend location code (for example ``"ur"``, ``"ul"``, ``"lr"``, ``"ll"``,
        ``"top"``, ``"bottom"``, ``"right"``, ``"left"``, or ``"best"``).
    title : str, optional
        Optional legend title displayed above the entries.
    ncols : int, optional
        Number of legend columns.
    ncol : int, optional
        Matplotlib-compatible alias for ``ncols``.
    frameon : bool, optional
        Whether to draw a frame box around the legend.
    fontsize : float, optional
        Legend label font size in points.
    order : {"C", "F"}, optional
        Entry fill order across rows (``"C"``) or columns (``"F"``).
    center : bool, optional
        If ``True``, center legend rows horizontally when multi-column.
    alphabetize : bool, optional
        If ``True``, sort legend entries alphabetically by label.
    reverse : bool, optional
        If ``True``, reverse the display order of entries.
    facecolor : str or tuple[float, ...], optional
        Legend background fill color (hex string, named color, ``"none"``, or RGB/RGBA tuple).
    edgecolor : str or tuple[float, ...], optional
        Legend border stroke color (hex string, named color, ``"none"``, or RGB/RGBA tuple).
    frame_alpha : float, optional
        Opacity in ``[0.0, 1.0]`` for the legend background frame.
    fancybox : bool, optional
        If ``True``, render rounded corners on the legend frame.
    shadow : bool, optional
        If ``True``, draw a subtle drop shadow behind the legend box.
    align : {"left", "center", "right"}, optional
        Horizontal alignment of the legend title and entries inside the box.
    add : bool, default: True
        If ``True``, attach the legend to ``target`` and return a legend proxy;
        if ``False``, return ``(entry_list, labels)`` without mutating ``target``.
    **kwargs : Any
        Optional figure-span placement keys (``span``, ``row``, ``col``,
        ``rows``, ``cols``, ``ax``) and styling aliases (``frame``,
        ``framealpha``, ``labelcolor``, ``label_color``).

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    span_kwargs = {}
    extra_frame = kwargs.pop("frame", None)
    extra_frame_alpha = kwargs.pop("framealpha", None)
    labelcolor = kwargs.pop("labelcolor", None)
    alias_labelcolor = kwargs.pop("label_color", None)
    if labelcolor is None:
        labelcolor = alias_labelcolor
    for k in ("queue", "handlelength", "handleheight"):
        kwargs.pop(k, None)
    for k in list(kwargs):
        if k in _TARGET_SPAN_KEYS:
            span_kwargs[k] = kwargs.pop(k)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"entrylegend() got unexpected keyword argument(s): {unknown}")

    entry_list = _normalize_entries(entries)
    if not add:
        return entry_list, [e.label for e in entry_list]

    eff_loc = _normalize_loc(loc, "ur")
    eff_frameon = frameon if frameon is not None else extra_frame
    eff_frame_alpha = frame_alpha if frame_alpha is not None else extra_frame_alpha
    cols = ncols if ncols is not None else ncol
    eff_facecolor = _color_to_hex(facecolor) if facecolor is not None else None
    eff_edgecolor = _color_to_hex(edgecolor) if edgecolor is not None else None

    handle, target_kind, axes_id, r0, r1, c0, c1 = _resolve_target(target, span_kwargs)
    lc_spec = _effective_labelcolor(labelcolor)

    extra_legend_kw = {}
    try:
        add_leg_params = inspect.signature(handle.add_legend).parameters
    except (TypeError, ValueError):
        add_leg_params = {}
    candidate_extra = {
        "order": str(order) if order is not None else None,
        "center": bool(center) if center is not None else None,
        "alphabetize": bool(alphabetize) if alphabetize is not None else None,
        "reverse": bool(reverse) if reverse is not None else None,
        "facecolor": eff_facecolor,
        "edgecolor": eff_edgecolor,
        "frame_alpha": float(eff_frame_alpha) if eff_frame_alpha is not None else None,
        "fancybox": bool(fancybox) if fancybox is not None else None,
        "shadow": bool(shadow) if shadow is not None else None,
        "align": str(align) if align is not None else None,
    }
    if lc_spec is not None and lc_spec[0] == "single":
        candidate_extra["label_color"] = lc_spec[1]
    for ek, ev in candidate_extra.items():
        if ev is not None and (not add_leg_params or ek in add_leg_params):
            extra_legend_kw[ek] = ev

    try:
        before_id = handle.last_legend_id()
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to query last_legend_id before add_legend: %s", exc)
        before_id = None
    handle.add_legend(
        target_kind=target_kind,
        axes_id=axes_id,
        row_start=r0,
        row_end=r1,
        col_start=c0,
        col_end=c1,
        loc=eff_loc,
        title=title,
        ncols=cols,
        frameon=eff_frameon,
        fontsize=fontsize,
        entries=[e.to_dict() for e in entry_list],
        **extra_legend_kw,
    )
    ref: _LegendRef | None = None
    if hasattr(handle, "legend_text_info"):
        fig_obj = (
            target if hasattr(target, "_axes") else getattr(target, "_figure", None)
        )
        ref = _LegendRef.for_last_added(target, before_id, figure=fig_obj)
        if lc_spec is not None and lc_spec[0] != "single":
            ref.apply_labelcolor(lc_spec)
        try:
            target._last_legend_ref = ref
        except (AttributeError, TypeError) as _exc:
            _LOGGER.debug(
                "_legends_entry_builders.entrylegend: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return _LegendProxy(target, entry_list, ref=ref, title=title)


def catlegend(
    target: Axes | Figure,
    labels: Sequence[str] | Mapping[str, object],
    colors: Sequence[object]
    | Mapping[str, object]
    | str
    | Cycle
    | Colormap
    | None = None,
    *,
    kind: str = "marker",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    color: ColorLike | ColorSequence | None = None,
    line: bool | None = None,
    handle_kw: Mapping[str, object] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a categorical legend mapping ``labels`` (or a ``dict[label, color]``) to swatches.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the categorical legend.
    labels : Sequence[str] or Mapping[str, object]
        Ordered category labels, or a ``{label: color}`` dictionary supplying
        both category names and colors.
    colors : Sequence[object], Mapping[str, object], str, Cycle, Colormap, or None, optional
        Color source mapped onto ``labels`` (sequence, per-label dict, palette
        or cycle name, ``Cycle``, ``Colormap``, or single color). Defaults to
        the target's active color cycle.
    kind : {"marker", "line", "patch", "fill"}, default: "marker"
        Swatch primitive type drawn for each category.
    loc : str, default: "ur"
        Legend location code.
    title : str, optional
        Optional legend title.
    ncols : int, optional
        Number of legend columns.
    frameon : bool, optional
        Whether to draw a frame box around the legend (defaults to ``False``).
    fontsize : float, optional
        Legend label font size in points.
    color : Any, optional
        Alias for ``colors`` when ``colors`` is ``None``.
    line : bool, optional
        If ``True`` and ``kind == "marker"``, switch swatch kind to ``"line"``.
    handle_kw : Mapping[str, object], optional
        Optional per-handle style dictionary (for example ``marker``,
        ``markersize``, ``linewidth``, ``edgecolor``, ``alpha``).
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
    **kwargs : Any
        Additional entry-style, legend-frame, or figure-span keyword arguments.

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    _, _, axes_id, _, _, _, _ = _resolve_target(target, span_kwargs)
    if frameon is None:
        frameon = False
    if line is True and kind == "marker":
        kind = "line"

    eff_colors = colors if colors is not None else color
    markers_spec = entry_kwargs.pop("markers", entry_kwargs.pop("marker", None))

    if isinstance(labels, Mapping):
        label_list = [str(k) for k in labels.keys()]
        if isinstance(eff_colors, Mapping):
            resolved_colors = [
                _color_to_hex(eff_colors.get(lbl, v))
                for lbl, v in zip(label_list, labels.values())
            ]
        elif eff_colors is not None:
            resolved_colors = _resolve_colors_for_count(
                eff_colors, len(label_list), target, axes_id=axes_id
            )
        else:
            resolved_colors = [_color_to_hex(v) for v in labels.values()]
    else:
        label_list = [str(lbl) for lbl in labels]
        if isinstance(eff_colors, Mapping):
            fallback = _resolve_colors_for_count(
                None, len(label_list), target, axes_id=axes_id
            )
            resolved_colors = [
                _color_to_hex(eff_colors[lbl]) if lbl in eff_colors else fallback[i]
                for i, lbl in enumerate(label_list)
            ]
        else:
            resolved_colors = _resolve_colors_for_count(
                eff_colors, len(label_list), target, axes_id=axes_id
            )

    entries: list[LegendEntry] = []
    for i, (lbl, col) in enumerate(zip(label_list, resolved_colors)):
        per_kw = dict(entry_kwargs)
        per_kw.pop("fill", None)
        per_kw.pop("joinstyle", None)
        mec_val = per_kw.pop("markeredgecolor", per_kw.pop("mec", None))
        per_kw.pop("markeredgewidth", None)
        per_kw.pop("mew", None)
        mfc_val = per_kw.pop("markerfacecolor", per_kw.pop("mfc", None))
        if mec_val is not None and "edgecolor" not in per_kw:
            per_kw["edgecolor"] = _resolve_per_label_style(
                mec_val, lbl, i, default=None
            )
        if mfc_val is not None:
            resolved_mfc = _resolve_per_label_style(mfc_val, lbl, i, default=None)
            if resolved_mfc is not None:
                col = _color_to_hex(resolved_mfc)
        for style_k in (
            "markersize",
            "linewidth",
            "linestyle",
            "alpha",
            "edgecolor",
            "hatch",
        ):
            if style_k in per_kw:
                raw_v = per_kw[style_k]
                if isinstance(raw_v, (list, tuple, Mapping)) and not isinstance(
                    raw_v, (str, bytes)
                ):
                    per_kw[style_k] = _resolve_per_label_style(
                        raw_v, lbl, i, default=None
                    )
        mk = _resolve_per_label_style(markers_spec, lbl, i, default=None)
        if mk is not None:
            per_kw["marker"] = mk
        entries.append(LegendEntry(label=lbl, color=col, kind=kind, **per_kw))

    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def _normalize_scalar(
    val: float,
    lo: float,
    hi: float,
    norm: NormLike | None = None,
) -> float:
    if not math.isfinite(val):
        return 0.0
    if norm is not None:
        kind = getattr(norm, "kind", None)
        if kind == "log":
            if val <= 0.0 or lo <= 0.0 or hi <= 0.0:
                raise ValueError("LogNorm requires strictly positive values and bounds")
            lmin = math.log(lo)
            lmax = math.log(hi)
            if lmax <= lmin:
                return 0.5
            return min(1.0, max(0.0, (math.log(val) - lmin) / (lmax - lmin)))
        if kind == "twoslope":
            vc_raw = getattr(norm, "vcenter", None)
            vc = float(vc_raw) if vc_raw is not None else 0.0
            if val <= vc:
                return (
                    0.5
                    if vc <= lo
                    else min(0.5, max(0.0, 0.5 * (val - lo) / (vc - lo)))
                )
            return (
                0.5
                if hi <= vc
                else min(1.0, max(0.5, 0.5 + 0.5 * (val - vc) / (hi - vc)))
            )
        if kind == "boundary":
            bounds = list(getattr(norm, "boundaries"))
            if len(bounds) < 2:
                return 0.5
            nbins = len(bounds) - 1
            if val <= bounds[0]:
                idx = 0
            elif val >= bounds[-1]:
                idx = nbins - 1
            else:
                idx = 0
                for b_idx in range(nbins):
                    if bounds[b_idx] <= val < bounds[b_idx + 1]:
                        idx = b_idx
                        break
            return 0.5 if nbins <= 1 else idx / float(nbins - 1)
        if callable(norm):
            t = float(norm(val))
            return 0.0 if not math.isfinite(t) else min(1.0, max(0.0, t))

    if hi <= lo:
        return 0.5
    return min(1.0, max(0.0, (val - lo) / (hi - lo)))


def numlegend(
    target: Axes | Figure,
    values: Sequence[float] | np.ndarray | None = None,
    *,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    n: int = 5,
    fmt: str | Callable[[float], str] = "{:.2g}",
    kind: str = "patch",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    handle_kw: Mapping[str, object] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a discrete numeric-level legend sampling ``Colormap(cmap)`` across ``values`` or ``[vmin, vmax]``.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the numeric legend.
    values : Sequence[float] or numpy.ndarray, optional
        Explicit numeric levels to sample and label. When ``None``, generates
        ``n`` levels across ``[vmin, vmax]`` (or from the target's last mappable).
    cmap : str or Colormap, optional
        Colormap name or ``Colormap`` instance sampled for swatch colors.
        Defaults to the target's last mappable colormap or ``"Viridis"``.
    vmin : float, optional
        Lower normalization bound mapped to the start of ``cmap``.
    vmax : float, optional
        Upper normalization bound mapped to the end of ``cmap``.
    n : int, default: 5
        Number of sampled levels when ``values`` is omitted (clamped to ``>= 2``).
    fmt : str or Callable[[float], str], default: "{:.2g}"
        Format string or callable converting numeric values into tick labels.
    kind : {"patch", "marker", "line", "fill"}, default: "patch"
        Swatch primitive type drawn for each numeric level.
    loc : str, default: "ur"
        Legend location code.
    title : str, optional
        Optional legend title.
    ncols : int, optional
        Number of legend columns.
    frameon : bool, optional
        Whether to draw a frame box around the legend.
    fontsize : float, optional
        Legend label font size in points.
    handle_kw : Mapping[str, object], optional
        Optional swatch style dictionary forwarded to each ``LegendEntry``.
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
    **kwargs : Any
        Additional options including ``norm`` (normalization descriptor),
        ``labels`` (explicit label overrides), legend-frame styling, or figure
        span keys.

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    norm = kwargs.pop("norm", None)
    explicit_labels = kwargs.pop("labels", None)
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    for drop_k in (
        "markers",
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)

    last_mappable = getattr(target, "_last_mappable", None)
    if cmap is None:
        eff_cmap: str | Colormap = (
            last_mappable.colormap
            if last_mappable is not None and getattr(last_mappable, "colormap", None)
            else "Viridis"
        )
    else:
        eff_cmap = cmap

    if values is None:
        if norm is not None and hasattr(norm, "boundaries"):
            vals = [float(b) for b in norm.boundaries]
        else:
            lo_samp = (
                float(vmin)
                if vmin is not None
                else (
                    float(norm.vmin)
                    if norm is not None and getattr(norm, "vmin", None) is not None
                    else (
                        float(last_mappable.vmin) if last_mappable is not None else 0.0
                    )
                )
            )
            hi_samp = (
                float(vmax)
                if vmax is not None
                else (
                    float(norm.vmax)
                    if norm is not None and getattr(norm, "vmax", None) is not None
                    else (
                        float(last_mappable.vmax) if last_mappable is not None else 1.0
                    )
                )
            )
            count = max(2, int(n))
            if getattr(norm, "kind", None) == "log" and lo_samp > 0.0 and hi_samp > 0.0:
                sampled = np.geomspace(lo_samp, hi_samp, count)
            else:
                sampled = np.linspace(lo_samp, hi_samp, count)
            vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12) for v in sampled
            ]
    else:
        arr = np.asarray(values, dtype=np.float64).ravel()
        vals = [float(v) for v in arr]

    if explicit_labels is not None:
        lbl_list = [str(lbl) for lbl in explicit_labels]
        if len(lbl_list) != len(vals):
            raise ValueError(
                f"labels length ({len(lbl_list)}) does not match values length ({len(vals)})"
            )
    else:
        lbl_list = [_format_numeric_value(v, fmt) for v in vals]

    finite_vals = [v for v in vals if math.isfinite(v)]
    if vmin is not None:
        lo = float(vmin)
    elif norm is not None and getattr(norm, "vmin", None) is not None:
        lo = float(norm.vmin)
    else:
        lo = min(finite_vals) if finite_vals else 0.0

    if vmax is not None:
        hi = float(vmax)
    elif norm is not None and getattr(norm, "vmax", None) is not None:
        hi = float(norm.vmax)
    else:
        hi = max(finite_vals) if finite_vals else 1.0

    cm = eff_cmap if isinstance(eff_cmap, Colormap) else Colormap(eff_cmap)

    entries = [
        LegendEntry(
            label=lbl,
            color=cm.sample(_normalize_scalar(v, lo, hi, norm=norm)),
            kind=kind,
            **entry_kwargs,
        )
        for v, lbl in zip(vals, lbl_list)
    ]
    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )
