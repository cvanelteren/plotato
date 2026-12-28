"""Size and geographic legend builders for Plotato."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ColorLike, ColorSequence

import numpy as np

from ._legends_entries import (
    LegendEntry,
    _coerce_entry,
    _color_to_hex,
    _format_numeric_value,
    _resolve_colors_for_count,
    _resolve_target,
    _split_entry_and_legend_kwargs,
)
from ._legends_entry_builders import entrylegend
from ._legends_registry import (
    _MARKER_ALIASES,
    _active_country_resolver,
    _is_geometry_spec,
)
from .colors import Colormap, Cycle

if TYPE_CHECKING:
    from .axes import Axes
    from .figure import Figure


def sizelegend(
    target: Axes | Figure,
    sizes: Sequence[float] | np.ndarray | None = None,
    *,
    values: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    smin: float | None = None,
    smax: float | None = None,
    scale: float | None = None,
    area: bool = True,
    area_size: bool | None = None,
    absolute_size: bool | None = None,
    minsize: float | None = None,
    n: int = 4,
    color: ColorLike | ColorSequence = "#1f77b4",
    marker: str = "o",
    fmt: str | Callable[[float], str] = "{:g}",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    handle_kw: Mapping[str, object] | None = None,
    add: bool = True,
    **kwargs: object,
) -> Any:
    """Add a marker-size legend showing scaled markers for each size or data value.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the size legend.
    sizes : Sequence[float] or numpy.ndarray, optional
        Explicit marker sizes (areas in ``pt^2`` when ``area=True`` or diameters
        in points when ``area=False``).
    values : Sequence[float] or numpy.ndarray, optional
        Data values mapped into ``[smin, smax]`` to compute corresponding marker
        sizes and labels.
    labels : Sequence[str], optional
        Explicit text labels overriding formatted ``values`` or ``sizes``.
    vmin : float, optional
        Lower data bound used when scaling ``values`` into ``[smin, smax]``.
    vmax : float, optional
        Upper data bound used when scaling ``values`` into ``[smin, smax]``.
    smin : float, optional
        Minimum marker size corresponding to ``vmin``.
    smax : float, optional
        Maximum marker size corresponding to ``vmax``.
    scale : float, optional
        Multiplicative scaling factor applied to marker sizes.
    area : bool, default: True
        If ``True``, interpret sizes as marker areas (``pt^2``) matching
        ``Axes.scatter(s=...)``; if ``False``, interpret sizes as diameters.
    area_size : bool, optional
        Optional alias overriding ``area``.
    absolute_size : bool, optional
        If ``True``, treat ``sizes`` directly as absolute marker sizes without
        rescaling to ``[smin, smax]``.
    minsize : float, optional
        Minimum displayed marker size floor in points.
    n : int, default: 4
        Number of representative levels sampled automatically when ``sizes`` and
        ``values`` are both omitted.
    color : Any, default: "#1f77b4"
        Marker fill color used across size legend entries.
    marker : str, default: "o"
        Marker glyph drawn for all size entries.
    fmt : str or Callable[[float], str], default: "{:g}"
        Format string or callable formatting numeric level labels.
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
    entry_kwargs.pop("marker", None)
    entry_kwargs.pop("markers", None)
    entry_kwargs.pop("markersize", None)
    for drop_k in (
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

    src = values if values is not None else sizes
    if src is None:
        if vmin is not None or vmax is not None:
            lo_v = float(vmin) if vmin is not None else 0.0
            hi_v = float(vmax) if vmax is not None else 1.0
            size_vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12)
                for v in np.linspace(lo_v, hi_v, max(2, int(n)))
            ]
        elif smin is not None or smax is not None:
            lo_s = float(smin) if smin is not None else 16.0
            hi_s = float(smax) if smax is not None else 144.0
            size_vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12)
                for v in np.linspace(lo_s, hi_s, max(2, int(n)))
            ]
        else:
            raise ValueError("sizelegend() requires `sizes`/`values` or `vmin`/`vmax`")
    else:
        size_vals = [float(s) for s in np.asarray(src, dtype=np.float64).ravel()]

    has_size_mapping = smin is not None or smax is not None
    for s in size_vals:
        if not math.isfinite(s) or (not has_size_mapping and s < 0.0):
            raise ValueError(f"sizelegend sizes must be finite and >= 0, got {s!r}")

    if labels is not None:
        lbl_list = [str(lbl) for lbl in labels]
        if len(lbl_list) != len(size_vals):
            raise ValueError(
                f"labels length ({len(lbl_list)}) does not match sizes length ({len(size_vals)})"
            )
    else:
        lbl_list = [_format_numeric_value(s, fmt) for s in size_vals]

    if has_size_mapping and size_vals:
        v_lo = float(vmin) if vmin is not None else min(size_vals)
        v_hi = float(vmax) if vmax is not None else max(size_vals)
        s_lo = float(smin) if smin is not None else 16.0
        s_hi = float(smax) if smax is not None else 144.0
        eff_sizes = [
            max(
                0.0,
                s_lo
                + ((v - v_lo) / (v_hi - v_lo) if v_hi > v_lo else 0.5) * (s_hi - s_lo),
            )
            for v in size_vals
        ]
    else:
        eff_sizes = [max(0.0, v) for v in size_vals]

    if scale is not None:
        sc = float(scale)
        eff_sizes = [max(0.0, s * sc) for s in eff_sizes]

    markersizes = [math.sqrt(s) if area else s for s in eff_sizes]

    hex_color = _color_to_hex(color)
    resolved_marker = _MARKER_ALIASES.get(marker, marker)

    entries = [
        LegendEntry(
            label=lbl,
            color=hex_color,
            kind="marker",
            marker=resolved_marker,
            markersize=ms,
            **entry_kwargs,
        )
        for ms, lbl in zip(markersizes, lbl_list)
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


def geolegend(
    target: Axes | Figure,
    entries_or_labels: Sequence[
        LegendEntry | Mapping[str, object] | tuple[str, Any] | str
    ]
    | Mapping[str, object],
    colors: Sequence[object] | str | Cycle | Colormap | None = None,
    *,
    labels: Sequence[str] | None = None,
    hatches: Sequence[str | None] | str | None = None,
    facecolor: ColorLike | ColorSequence | None = None,
    country_reso: str = "110m",
    country_territories: bool = False,
    country_proj: Any = None,
    handlesize: float | None = None,
    handle_kw: Mapping[str, object] | None = None,
    add: bool = True,
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    **kwargs: object,
) -> Any:
    """Add a geographic or choropleth patch legend supporting facecolors, hatches, and geometry shorthands.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the geographic legend.
    entries_or_labels : Sequence[LegendEntry | Mapping | tuple[str, Any] | str] or Mapping[str, object]
        Category labels, ``LegendEntry`` items, ``(label, color)`` tuples, or a
        ``{label: color_or_style}`` mapping describing map classes.
    colors : Sequence[object], str, Cycle, Colormap, or None, optional
        Fill color source mapped onto labels when not supplied directly in
        ``entries_or_labels``.
    labels : Sequence[str], optional
        Optional explicit label overrides.
    hatches : Sequence[str | None] or str, optional
        Hatching pattern(s) (for example ``"//"``, ``"\\\\"``, ``".."``) applied
        across patch swatches.
    facecolor : Any, optional
        Default fallback patch fill color when ``colors`` is omitted.
    country_reso : str, default: "110m"
        Natural Earth resolution string (``"110m"``, ``"50m"``, ``"10m"``) used
        when resolving country-silhouette legend handles.
    country_territories : bool, default: False
        Whether to include overseas territories when resolving country handles.
    country_proj : Any, optional
        Optional geographic projection applied to country silhouette swatches.
    handlesize : float, optional
        Optional custom handle box size in points.
    handle_kw : Mapping[str, object], optional
        Optional swatch style dictionary forwarded to each ``LegendEntry``.
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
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
    _, _, axes_id, _, _, _, _ = _resolve_target(target, span_kwargs)

    # Note: legend_kwargs["facecolor"] is for the legend box only when not passed for patches;
    # in geolegend, `facecolor=` is a patch entry style (e.g. `facecolor="none"`).
    eff_patch_fc = _color_to_hex(facecolor) if facecolor is not None else None

    def _resolve_hatch(idx: int) -> str | None:
        if hatches is None:
            return entry_kwargs.get("hatch")
        if isinstance(hatches, str):
            return hatches
        hatch_seq = list(hatches)
        if not hatch_seq:
            return entry_kwargs.get("hatch")
        return hatch_seq[idx % len(hatch_seq)]

    def _resolve_geo_spec(spec_val: object) -> None:
        if isinstance(spec_val, str) and spec_val.strip().lower().startswith(
            "country:"
        ):
            code = spec_val.split(":", 1)[1].strip()
            _active_country_resolver()(code)

    if isinstance(entries_or_labels, Mapping):
        items = list(entries_or_labels.items())
        override_colors = (
            _resolve_colors_for_count(colors, len(items), target, axes_id=axes_id)
            if colors is not None
            else None
        )
        entries: list[LegendEntry] = []
        for i, (label, val) in enumerate(items):
            if isinstance(val, Mapping):
                spec = dict(entry_kwargs)
                spec.update(val)
                spec.setdefault("label", str(label))
                spec.setdefault("kind", "patch")
                if override_colors is not None:
                    spec["color"] = override_colors[i]
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(**spec))
            elif _is_geometry_spec(val):
                _resolve_geo_spec(val)
                col = (
                    override_colors[i]
                    if override_colors is not None
                    else (eff_patch_fc or "none")
                )
                spec = dict(entry_kwargs)
                spec.setdefault("hatch", _resolve_hatch(i))
                entries.append(
                    LegendEntry(label=str(label), color=col, kind="patch", **spec)
                )
            else:
                col = (
                    override_colors[i]
                    if override_colors is not None
                    else _color_to_hex(val)
                )
                spec = dict(entry_kwargs)
                spec.setdefault("hatch", _resolve_hatch(i))
                entries.append(
                    LegendEntry(label=str(label), color=col, kind="patch", **spec)
                )
    else:
        raw_items = list(entries_or_labels)
        are_structured = any(
            isinstance(x, (LegendEntry, Mapping, tuple)) for x in raw_items
        )
        if are_structured:
            override_colors = (
                _resolve_colors_for_count(
                    colors, len(raw_items), target, axes_id=axes_id
                )
                if colors is not None
                else None
            )
            entries = []
            for i, raw_item in enumerate(raw_items):
                if (
                    isinstance(raw_item, tuple)
                    and len(raw_item) in (2, 3)
                    and _is_geometry_spec(raw_item[1])
                ):
                    lbl = str(raw_item[0])
                    _resolve_geo_spec(raw_item[1])
                    col = (
                        override_colors[i]
                        if override_colors is not None
                        else (eff_patch_fc or "none")
                    )
                    spec = dict(entry_kwargs)
                    spec.setdefault("hatch", _resolve_hatch(i))
                    entries.append(
                        LegendEntry(label=lbl, color=col, kind="patch", **spec)
                    )
                    continue
                e = _coerce_entry(raw_item, default_kind="patch")
                entries.append(
                    LegendEntry(
                        label=e.label,
                        color=override_colors[i]
                        if override_colors is not None
                        else e.color,
                        kind=e.kind,
                        linestyle=e.linestyle,
                        linewidth=e.linewidth,
                        marker=e.marker,
                        markersize=e.markersize,
                        alpha=e.alpha
                        if "alpha" not in entry_kwargs
                        else entry_kwargs["alpha"],
                        edgecolor=e.edgecolor
                        if e.edgecolor is not None
                        else entry_kwargs.get("edgecolor"),
                        hatch=e.hatch if e.hatch is not None else _resolve_hatch(i),
                    )
                )
        elif raw_items and all(_is_geometry_spec(x) for x in raw_items):
            for x in raw_items:
                _resolve_geo_spec(x)
            lbls = (
                [str(l) for l in labels]
                if labels is not None
                else [str(x) for x in raw_items]
            )
            resolved_colors = (
                _resolve_colors_for_count(colors, len(lbls), target, axes_id=axes_id)
                if colors is not None
                else [eff_patch_fc or "none"] * len(lbls)
            )
            entries = []
            for i, (lbl, col) in enumerate(zip(lbls, resolved_colors)):
                spec = dict(entry_kwargs)
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(label=lbl, color=col, kind="patch", **spec))
        else:
            label_list = [str(lbl) for lbl in raw_items]
            resolved_colors = _resolve_colors_for_count(
                colors, len(label_list), target, axes_id=axes_id
            )
            entries = []
            for i, (lbl, col) in enumerate(zip(label_list, resolved_colors)):
                spec = dict(entry_kwargs)
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(label=lbl, color=col, kind="patch", **spec))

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
