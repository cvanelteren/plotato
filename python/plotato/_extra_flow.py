"""Treemap, ribbon, curved-quiver, and Sankey flow plot helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _plotato as _native
from ._extra_helpers import _pick_colors
from .axes import Mappable
from .colors import Colormap, contrasting_text_color, to_hex


class _CurvedQuiverMappable(Mappable):
    """Mappable subclass exposing `.lines` LineCollection for UltraPlot parity."""

    def __init__(self, *args: Any, lines: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cq_lines = lines

    @property
    def lines(self) -> Any:
        return self._cq_lines


def _make_curved_quiver_line_collection(
    segments: list[np.ndarray],
    cvals: np.ndarray | None,
    cm: Colormap | None,
    vmin: float,
    vmax: float,
    axes_id: int,
    levels: list[float] | None,
    norm: Any,
    colors_list: list[str],
    linewidths: list[float],
    alpha: float,
) -> Any:
    """Create a Matplotlib `LineCollection` subclass carrying Plotato Mappable attributes."""
    try:
        from matplotlib.collections import LineCollection
        from matplotlib.colors import ListedColormap

        class _CurvedQuiverLineCollection(LineCollection):
            _mp_norm_ready: bool = False
            _mp_norm: Any = None

            @property
            def norm(self) -> Any:
                if self._mp_norm_ready:
                    return self._mp_norm
                return super().norm

            @norm.setter
            def norm(self, value: Any) -> None:
                if self._mp_norm_ready:
                    self._mp_norm = value
                else:
                    LineCollection.norm.fset(self, value)

        lc_cmap = None
        if cm is not None:
            lc_cmap = ListedColormap(cm.colors(256), name=cm.name)
        lc = _CurvedQuiverLineCollection(
            segments,
            colors=colors_list if cvals is None else None,
            cmap=lc_cmap,
            linewidths=linewidths,
            alpha=float(alpha),
        )
        if cvals is not None:
            lc.set_array(np.asarray(cvals, dtype=np.float64))
            lc.set_clim(float(vmin), float(vmax))
        lc._mp_norm = norm
        lc._mp_norm_ready = True
    except Exception:

        class _FallbackLineCollection:
            def __init__(self, segs: list[np.ndarray]) -> None:
                self._segs = segs
                self._arr = (
                    np.asarray(cvals, dtype=np.float64)
                    if cvals is not None
                    else np.empty(0)
                )
                self._cmap = cm

            def get_segments(self) -> list[np.ndarray]:
                return self._segs

            def get_array(self) -> np.ndarray:
                return self._arr

            def get_cmap(self) -> Any:
                return self._cmap

        lc = _FallbackLineCollection(segments)

    lc.colormap = cm.to_plotato_name() if cm is not None else "Fire"
    lc.vmin = float(vmin)
    lc.vmax = float(vmax)
    lc.axes_id = int(axes_id)
    lc.levels = list(levels) if levels is not None else None
    lc.norm = norm
    return lc


@dataclass
class _SankeyNodePatch:
    x: float
    y: float
    width: float
    height: float
    facecolor: str

    def get_x(self) -> float:
        return self.x

    def get_y(self) -> float:
        return self.y

    def get_width(self) -> float:
        return self.width

    def get_height(self) -> float:
        return self.height


@dataclass
class _SankeyLabelProxy:
    x: float
    y: float
    text: str

    def get_position(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class _SankeyPatchProxy:
    facecolor: str
    edgecolor: str
    linewidth: float

    def get_facecolor(self) -> tuple[float, float, float, float]:
        from .colors import to_rgba

        return to_rgba(self.facecolor)

    def get_edgecolor(self) -> tuple[float, float, float, float]:
        from .colors import to_rgba

        return to_rgba(self.edgecolor)

    def get_linewidth(self) -> float:
        return float(self.linewidth)


@dataclass
class SankeyDiagram:
    """Result container returned by layered multi-stage :func:`sankey` diagrams.

    Attributes
    ----------
    nodes : dict
        Mapping from node identifier to its node rectangle patch proxy.
    flows : list
        Rendered flow ribbon patch proxies.
    labels : dict
        Mapping from node identifier to its text label proxy.
    layout : dict
        Computed node positions, heights, and layer coordinates.
    """

    nodes: dict[Any, _SankeyNodePatch]
    flows: list[Any]
    labels: dict[Any, _SankeyLabelProxy]
    layout: dict[str, Any]


@dataclass
class ClassicSankeyDiagram:
    """Result container returned by classic single-node :func:`sankey` diagrams.

    Attributes
    ----------
    patch : _SankeyPatchProxy
        Polygon proxy for the rendered trunk and branch arrow patch.
    flows : list of float
        Signed flow magnitudes (positive inputs, negative outputs).
    labels : list of _SankeyLabelProxy
        Text label proxies attached to each flow branch.
    texts : list of _SankeyLabelProxy
        Alias list of rendered text label proxies.
    extent : tuple of (float, float, float, float)
        Bounding box ``(xmin, xmax, ymin, ymax)`` of the diagram geometry.
    """

    patch: _SankeyPatchProxy
    flows: list[float]
    labels: list[_SankeyLabelProxy]
    texts: list[_SankeyLabelProxy]
    extent: tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# Upgraded Specialized Plots (RK4 curved_quiver, squarified treemap, ribbon)
# ---------------------------------------------------------------------------


def _squarify(
    items: list[tuple[int, float]],
    x: float,
    y: float,
    w: float,
    h: float,
) -> list[tuple[int, float, float, float, float]]:
    """Bruls-Huizing-van Wijk squarified treemap layout minimizing tile aspect ratios."""
    if not items or w <= 0.0 or h <= 0.0:
        return []

    raw_vals = np.ascontiguousarray([float(v) for _, v in items], dtype=np.float64)
    native_rects = _native.squarify_treemap(
        raw_vals, float(x), float(y), float(w), float(h)
    )
    return [
        (items[local_idx][0], rx, ry, rw, rh)
        for local_idx, rx, ry, rw, rh in native_rects
    ]


def _tile_fits_label(w0: float, h0: float, text: str, fontsize: float) -> bool:
    lines = text.splitlines() or [text]
    max_chars = max(len(ln) for ln in lines)
    n_lines = len(lines)
    min_w = max(0.055, 0.011 * max_chars * (fontsize / 8.0))
    min_h = max(0.050, 0.028 * n_lines * (fontsize / 8.0))
    return w0 >= min_w and h0 >= min_h


def treemap(
    ax: Any,
    values: Sequence[float] | np.ndarray | Mapping[str, Any],
    labels: Sequence[str] | None = None,
    colors: Any = None,
    pad: float = 0.015,
    alpha: float = 0.9,
    edgecolor: str = "#FFFFFF",
    edgewidth: float = 1.2,
    fontsize: float = 8.0,
    show_values: bool = False,
    fmt: str = "{:.1f}",
    *,
    group_pad: float = 0.025,
    group_labels: bool = True,
    cmap: Any = None,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    text_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Draw a flat or hierarchical nested squarified treemap with auto-fitted labels.

    Partitions the unit canvas ``[0, 1] x [0, 1]`` into aspect-ratio-minimized
    rectangles proportional to positive tile weights using the
    Bruls-Huizing-van Wijk squarified layout algorithm. Automatically suppresses
    text labels on tiles too small to fit them legibly.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the treemap.
    values : sequence of float, ndarray, or mapping of str to float or nested mapping
        Tile weights. Accepts a 1D sequence of positive numbers, a flat
        ``dict[str, float]``, or a nested ``dict[str, dict[str, float]]`` for
        multi-level hierarchical treemaps.
    labels : sequence of str or None, optional
        Explicit tile labels for flat sequence inputs. Inferred from mapping
        keys when ``values`` is a dict.
    colors : str, sequence of str, or Cycle, optional
        Fill color palette for top-level tiles or hierarchical groups; defaults
        to the active Plotato color cycle.
    pad : float, default 0.015
        Inner gap fraction separating adjacent leaf tiles.
    alpha : float, default 0.9
        Fill opacity of tile rectangles in ``[0, 1]``.
    edgecolor : str, default '#FFFFFF'
        Border stroke color around each tile.
    edgewidth : float, default 1.2
        Border stroke width in points around each tile.
    fontsize : float, default 8.0
        Base font size in points for tile labels.
    show_values : bool, default False
        If ``True``, append the formatted numeric value on a second line inside
        each tile label.
    fmt : str, default '{:.1f}'
        Format string (Python ``str.format`` syntax) used when
        ``show_values=True``.
    group_pad : float, default 0.025
        Outer padding separating parent group containers in nested treemaps.
    group_labels : bool, default True
        Whether to draw header labels above nested parent group containers.
    cmap : str or Colormap or None, optional
        Optional colormap mapping leaf tile values continuously to fill colors
        (overrides discrete group colors when set).
    norm : Normalize, str, or None, optional
        Color normalizer used together with ``cmap``.
    vmin : float or None, optional
        Lower color-mapping bound when ``cmap`` is specified.
    vmax : float or None, optional
        Upper color-mapping bound when ``cmap`` is specified.
    text_kw : mapping of str to Any, optional
        Extra text styling options such as ``fontsize``, ``ha``, or ``color``
        (when omitted, text color auto-contrasts against each tile's fill).

    Returns
    -------
    Axes
        The target axes containing the rendered treemap.

    Examples
    --------
    >>> import plotato as plt
    >>> budget = {
    ...     "Renewables": {"Solar": 42.0, "Wind": 38.0, "Hydro": 18.0},
    ...     "Storage": {"Grid Batteries": 26.0, "Pumped Hydro": 14.0},
    ...     "Grid": {"HVDC Lines": 22.0, "Substations": 15.0},
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
    >>> plt.extra_plots.treemap(ax, budget, show_values=True, fmt="{:.0f} GW")
    >>> ax.format(title="Planned Clean-Energy Capacity Allocation")
    >>> fig.save("treemap_energy_allocation.svg")
    """
    from .colors import scale_luminance
    from .plot_types import (
        _collect_nested_leaves,
        _eval_norm_array,
        _resolve_color_mapping,
        _sum_tree_node,
    )

    t_kw = dict(text_kw) if text_kw is not None else {}
    eff_fs = float(t_kw.pop("fontsize", fontsize))
    eff_ha = str(t_kw.pop("ha", "center"))
    explicit_tc = t_kw.pop("color", None)

    is_nested = isinstance(values, Mapping) and any(
        isinstance(v, Mapping) for v in values.values()
    )

    if is_nested:
        assert isinstance(values, Mapping)
        all_leaves = _collect_nested_leaves(values)
        if not all_leaves:
            raise ValueError(
                "treemap() requires at least one positive finite leaf value"
            )

        cm_obj: Colormap | None = None
        eff_vmin, eff_vmax, eff_norm = 0.0, 1.0, None
        if cmap is not None:
            cm_obj, eff_vmin, eff_vmax, eff_norm, _, _ = _resolve_color_mapping(
                all_leaves, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm
            )

        def _render_subtree(
            mapping: Mapping[str, Any],
            bx: float,
            by: float,
            bw: float,
            bh: float,
            group_color: str | None,
            depth: int,
        ) -> None:
            items_raw = [(str(k), v, _sum_tree_node(v)) for k, v in mapping.items()]
            pos_list = [
                (i, tot) for i, (_, _, tot) in enumerate(items_raw) if tot > 0.0
            ]
            if not pos_list:
                return
            pos_list.sort(key=lambda pair: pair[1], reverse=True)
            rects = _squarify(pos_list, bx, by, bw, bh)
            grp_palette = (
                _pick_colors(len(items_raw), colors=colors) if depth == 0 else None
            )

            for idx, rx, ry, rw, rh in rects:
                name, subval, tot = items_raw[idx]
                base_col = (
                    grp_palette[idx]
                    if grp_palette is not None
                    else (group_color or "#4c78a8")
                )
                if isinstance(subval, Mapping):
                    gp = min(float(group_pad), rw * 0.18, rh * 0.18)
                    gx0, gy0 = rx + 0.5 * gp, ry + 0.5 * gp
                    gw0, gh0 = max(1e-6, rw - gp), max(1e-6, rh - gp)
                    bg_tint = scale_luminance(base_col, 1.45)
                    ax.add_rect(
                        gx0,
                        gy0,
                        gw0,
                        gh0,
                        facecolor=bg_tint,
                        edgecolor=base_col,
                        edgewidth=max(1.0, float(edgewidth) * 1.15),
                        alpha=min(1.0, float(alpha) * 0.35),
                    )
                    hdr_h = 0.0
                    hdr_fs = max(6.5, eff_fs * 0.95)
                    if group_labels and gw0 >= 0.08 and gh0 >= 0.12:
                        hdr_h = min(0.055, gh0 * 0.22)
                        if _tile_fits_label(gw0, hdr_h * 1.4, name, hdr_fs):
                            ax.text(
                                gx0 + 0.5 * gw0,
                                gy0 + gh0 - 0.5 * hdr_h,
                                name,
                                color="#1E2025",
                                fontsize=hdr_fs,
                                ha=eff_ha,
                                **t_kw,
                            )
                    inner_pad = min(float(pad), gw0 * 0.15, (gh0 - hdr_h) * 0.15)
                    _render_subtree(
                        subval,
                        gx0 + inner_pad,
                        gy0 + inner_pad,
                        max(1e-6, gw0 - 2.0 * inner_pad),
                        max(1e-6, gh0 - hdr_h - 2.0 * inner_pad),
                        base_col,
                        depth + 1,
                    )
                else:
                    ip = min(float(pad) * 0.5, rw * 0.22, rh * 0.22)
                    x0, y0 = rx + ip, ry + ip
                    w0, h0 = max(1e-6, rw - 2.0 * ip), max(1e-6, rh - 2.0 * ip)
                    if cm_obj is not None:
                        t_val = float(
                            _eval_norm_array(
                                np.array([tot]), eff_vmin, eff_vmax, eff_norm
                            )[0]
                        )
                        col = cm_obj.sample(t_val)
                    else:
                        shade = 0.88 + 0.24 * ((idx % 4) / 3.0)
                        col = (
                            scale_luminance(base_col, shade)
                            if group_color is not None
                            else base_col
                        )
                    ax.add_rect(
                        x0,
                        y0,
                        w0,
                        h0,
                        facecolor=col,
                        edgecolor=edgecolor,
                        edgewidth=float(edgewidth),
                        alpha=float(alpha),
                    )
                    txt_parts = [name]
                    if show_values:
                        txt_parts.append(fmt.format(tot))
                    txt = "\n".join(txt_parts)
                    leaf_fs = max(6.0, eff_fs * 0.9)
                    if _tile_fits_label(w0, h0, txt, leaf_fs):
                        tc = (
                            explicit_tc
                            if explicit_tc is not None
                            else contrasting_text_color(col)
                        )
                        ax.text(
                            x0 + 0.5 * w0,
                            y0 + 0.5 * h0,
                            txt,
                            color=tc,
                            fontsize=leaf_fs,
                            ha=eff_ha,
                            **t_kw,
                        )

        _render_subtree(values, 0.0, 0.0, 1.0, 1.0, None, 0)
        if cm_obj is not None:
            reg_cmap = (
                ax._register_cmap(cm_obj)
                if hasattr(ax, "_register_cmap")
                else cm_obj.to_plotato_name()
            )
            ax._last_mappable = Mappable(
                reg_cmap, eff_vmin, eff_vmax, ax._id, norm=eff_norm
            )
        ax.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
        return ax

    if isinstance(values, Mapping):
        if labels is None:
            labels = [str(k) for k in values.keys()]
        vals = np.asarray(list(values.values()), dtype=np.float64)
    else:
        vals = np.asarray(values, dtype=np.float64).ravel()

    if np.any(np.isfinite(vals) & (vals < 0.0)):
        raise ValueError("treemap() values must be non-negative")
    pos_items = [
        (i, float(v)) for i, v in enumerate(vals) if np.isfinite(v) and v > 0.0
    ]
    if not pos_items:
        raise ValueError("treemap() requires at least one positive finite value")
    pos_items.sort(key=lambda pair: pair[1], reverse=True)

    if cmap is not None:
        cm_obj, eff_vmin, eff_vmax, eff_norm, _, _ = _resolve_color_mapping(
            [v for _, v in pos_items], cmap=cmap, vmin=vmin, vmax=vmax, norm=norm
        )
        t_vals = _eval_norm_array(vals, eff_vmin, eff_vmax, eff_norm)
        palette = [cm_obj.sample(float(tv)) for tv in t_vals]
        reg_cmap = (
            ax._register_cmap(cm_obj)
            if hasattr(ax, "_register_cmap")
            else cm_obj.to_plotato_name()
        )
        ax._last_mappable = Mappable(
            reg_cmap, eff_vmin, eff_vmax, ax._id, norm=eff_norm
        )
    else:
        palette = _pick_colors(len(vals), colors=colors)

    rects = _squarify(pos_items, 0.0, 0.0, 1.0, 1.0)
    p = float(pad)

    for idx, rx, ry, rw, rh in rects:
        ix = min(p * 0.5, rw * 0.25)
        iy = min(p * 0.5, rh * 0.25)
        x0, y0 = rx + ix, ry + iy
        w0, h0 = max(1e-6, rw - 2.0 * ix), max(1e-6, rh - 2.0 * iy)
        col = palette[idx]
        ax.add_rect(
            x0,
            y0,
            w0,
            h0,
            facecolor=col,
            edgecolor=edgecolor,
            edgewidth=float(edgewidth),
            alpha=float(alpha),
        )
        if labels is not None or show_values:
            txt_parts = []
            if labels is not None and idx < len(labels):
                txt_parts.append(str(labels[idx]))
            if show_values:
                txt_parts.append(fmt.format(vals[idx]))
            txt = "\n".join(txt_parts)
            if txt and _tile_fits_label(w0, h0, txt, eff_fs):
                tc = (
                    explicit_tc
                    if explicit_tc is not None
                    else contrasting_text_color(col)
                )
                ax.text(
                    x0 + 0.5 * w0,
                    y0 + 0.5 * h0,
                    txt,
                    color=tc,
                    fontsize=eff_fs,
                    ha=eff_ha,
                    **t_kw,
                )

    ax.format(
        xlim=(0.0, 1.0), ylim=(0.0, 1.0), grid=False, spines=False, xticks=[], yticks=[]
    )
    return ax


def _extract_bipartite_flows(
    obj: Any,
    source_col: str | None,
    target_col: str | None,
    value_col: str | None,
) -> list[tuple[str, str, float]] | None:
    """Detect and extract `(source, target, value)` edges from DataFrames, dicts, or sequences."""
    if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
        cols = [str(c) for c in obj.columns]
        s_c = (
            source_col
            if source_col is not None
            else (
                "source" if "source" in cols else (cols[0] if len(cols) >= 2 else None)
            )
        )
        t_c = (
            target_col
            if target_col is not None
            else (
                "target" if "target" in cols else (cols[1] if len(cols) >= 2 else None)
            )
        )
        v_c = (
            value_col
            if value_col is not None
            else ("value" if "value" in cols else (cols[2] if len(cols) >= 3 else None))
        )
        if s_c is None or t_c is None:
            return None
        s_vals = list(obj[s_c])
        t_vals = list(obj[t_c])
        v_vals = list(obj[v_c]) if v_c is not None else [1.0] * len(s_vals)
        flows: list[tuple[str, str, float]] = []
        for s_i, t_i, v_i in zip(s_vals, t_vals, v_vals):
            fv = float(v_i)
            if math.isfinite(fv) and fv > 0.0:
                flows.append((str(s_i), str(t_i), fv))
        return flows

    if isinstance(obj, Mapping):
        s_c = source_col or "source"
        t_c = target_col or "target"
        v_c = value_col or "value"
        if s_c in obj and t_c in obj:
            s_vals = list(obj[s_c])
            t_vals = list(obj[t_c])
            v_vals = list(obj[v_c]) if v_c in obj else [1.0] * len(s_vals)
            flows = []
            for s_i, t_i, v_i in zip(s_vals, t_vals, v_vals):
                fv = float(v_i)
                if math.isfinite(fv) and fv > 0.0:
                    flows.append((str(s_i), str(t_i), fv))
            return flows
        return None

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and len(obj) > 0:
        first = obj[0]
        if isinstance(first, Mapping):
            s_c = source_col or "source"
            t_c = target_col or "target"
            v_c = value_col or "value"
            flows = []
            for rec in obj:
                if s_c in rec and t_c in rec:
                    fv = float(rec.get(v_c, 1.0))
                    if math.isfinite(fv) and fv > 0.0:
                        flows.append((str(rec[s_c]), str(rec[t_c]), fv))
            return flows if flows or source_col is not None else None

        if isinstance(first, (tuple, list)) and len(first) == 3:
            is_edge_tuple = source_col is not None or not all(
                isinstance(item[0], (int, float, np.number))
                and isinstance(item[1], (int, float, np.number))
                for item in obj
                if isinstance(item, (tuple, list)) and len(item) == 3
            )
            if is_edge_tuple:
                flows = []
                for s_i, t_i, v_i in obj:
                    fv = float(v_i)
                    if math.isfinite(fv) and fv > 0.0:
                        flows.append((str(s_i), str(t_i), fv))
                return flows
    return None


def _render_bipartite_ribbon(
    ax: Any,
    flows: list[tuple[str, str, float]],
    *,
    source_order: Sequence[str] | None,
    target_order: Sequence[str] | None,
    colors: Any,
    alpha: float,
    gap: float,
    smooth_steps: int,
    show_labels: bool,
    edgecolor: str,
    edgewidth: float,
    flow_curvature: float,
    bar_width: float,
) -> Any:
    from .plot_types import _cubic_bezier

    if not flows:
        raise ValueError(
            "ribbon() requires at least one positive finite (source, target, value) flow"
        )

    sources = (
        [str(s) for s in source_order]
        if source_order is not None
        else list(dict.fromkeys(s for s, _, _ in flows))
    )
    targets = (
        [str(t) for t in target_order]
        if target_order is not None
        else list(dict.fromkeys(t for _, t, _ in flows))
    )

    src_tot: dict[str, float] = {s: 0.0 for s in sources}
    dst_tot: dict[str, float] = {t: 0.0 for t in targets}
    for s, t, v in flows:
        if s in src_tot and t in dst_tot:
            src_tot[s] += v
            dst_tot[t] += v

    total_flow = sum(src_tot.values())
    if total_flow <= 0.0:
        raise ValueError("ribbon() requires positive total flow")

    if source_order is None:
        sources.sort(key=lambda s: -src_tot[s])
    if target_order is None:
        targets.sort(key=lambda t: -dst_tot[t])

    src_usable = max(0.2, 1.0 - float(gap) * max(0, len(sources) - 1))
    dst_usable = max(0.2, 1.0 - float(gap) * max(0, len(targets) - 1))

    src_bot: dict[str, float] = {}
    src_top: dict[str, float] = {}
    cur = 1.0
    for s in sources:
        h = (src_tot[s] / total_flow) * src_usable
        src_top[s] = cur
        src_bot[s] = cur - h
        cur -= h + float(gap)

    dst_bot: dict[str, float] = {}
    dst_top: dict[str, float] = {}
    cur = 1.0
    for t in targets:
        h = (dst_tot[t] / total_flow) * dst_usable
        dst_top[t] = cur
        dst_bot[t] = cur - h
        cur -= h + float(gap)

    src_palette = _pick_colors(len(sources), colors=colors)
    src_col_map = {s: src_palette[i] for i, s in enumerate(sources)}
    dst_palette = _pick_colors(len(targets))
    dst_col_map = {t: dst_palette[i] for i, t in enumerate(targets)}

    src_rank = {s: i for i, s in enumerate(sources)}
    dst_rank = {t: i for i, t in enumerate(targets)}
    ordered_flows = sorted(
        [(s, t, v) for s, t, v in flows if s in src_rank and t in dst_rank],
        key=lambda item: (src_rank[item[0]], dst_rank[item[1]]),
    )

    out_cur = dict(src_top)
    in_cur = dict(dst_top)
    bw = float(bar_width)
    x0 = 0.5 * bw
    x1 = 1.0 - 0.5 * bw
    t_seg = np.linspace(0.0, 1.0, max(6, int(smooth_steps)))
    curv = max(0.05, min(0.85, float(flow_curvature)))
    cx = curv * (x1 - x0)
    seg_x = _cubic_bezier(x0, x0 + cx, x1 - cx, x1, t_seg)

    for s, t, v in ordered_flows:
        hs = (v / max(src_tot[s], 1e-12)) * (src_top[s] - src_bot[s])
        hd = (v / max(dst_tot[t], 1e-12)) * (dst_top[t] - dst_bot[t])

        ys_t = out_cur[s]
        ys_b = ys_t - hs
        out_cur[s] = ys_b

        yd_t = in_cur[t]
        yd_b = yd_t - hd
        in_cur[t] = yd_b

        seg_top = _cubic_bezier(ys_t, ys_t, yd_t, yd_t, t_seg)
        seg_bot = _cubic_bezier(ys_b, ys_b, yd_b, yd_b, t_seg)
        poly = np.vstack(
            [
                np.column_stack([seg_x, seg_top]),
                np.column_stack([seg_x[::-1], seg_bot[::-1]]),
            ]
        )
        ax.add_polygon(
            poly,
            facecolor=src_col_map[s],
            edgecolor=edgecolor,
            edgewidth=max(0.0, float(edgewidth) * 0.5),
            alpha=float(alpha) * 0.78,
        )

    for s in sources:
        h = src_top[s] - src_bot[s]
        if h > 0.0:
            ax.add_rect(
                -0.5 * bw,
                src_bot[s],
                bw,
                h,
                facecolor=src_col_map[s],
                edgecolor=edgecolor,
                edgewidth=float(edgewidth),
                alpha=min(1.0, float(alpha) + 0.2),
            )
            if show_labels:
                ax.text(
                    -0.5 * bw - 0.02,
                    0.5 * (src_top[s] + src_bot[s]),
                    s,
                    fontsize=7.5,
                    ha="right",
                    color="#22252A",
                )

    for t in targets:
        h = dst_top[t] - dst_bot[t]
        if h > 0.0:
            ax.add_rect(
                1.0 - 0.5 * bw,
                dst_bot[t],
                bw,
                h,
                facecolor=dst_col_map[t],
                edgecolor=edgecolor,
                edgewidth=float(edgewidth),
                alpha=min(1.0, float(alpha) + 0.2),
            )
            if show_labels:
                ax.text(
                    1.0 + 0.5 * bw + 0.02,
                    0.5 * (dst_top[t] + dst_bot[t]),
                    t,
                    fontsize=7.5,
                    ha="left",
                    color="#22252A",
                )

    pad_x = 0.22 if show_labels else 0.08
    ax.format(
        xlim=(-pad_x, 1.0 + pad_x),
        ylim=(-0.03, 1.03),
        xticks=[0.0, 1.0],
        xticklabels=["Source", "Target"],
        yticks=[],
        grid=False,
        spines=False,
    )
    return ax


def ribbon(
    ax: Any,
    matrix_or_dict: Any,
    x: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    colors: Any = None,
    alpha: float = 0.75,
    gap: float = 0.05,
    smooth_steps: int = 24,
    show_labels: bool = True,
    edgecolor: str = "#FFFFFF",
    edgewidth: float = 0.5,
    *,
    source_col: str | None = None,
    target_col: str | None = None,
    id_col: str | None = None,
    period_col: str | None = None,
    topic_col: str | None = None,
    value_col: str | None = None,
    period_order: Sequence[Any] | None = None,
    topic_order: Sequence[Any] | None = None,
    source_order: Sequence[str] | None = None,
    target_order: Sequence[str] | None = None,
    source_labels: Sequence[str] | None = None,
    target_labels: Sequence[str] | None = None,
    transition: bool = False,
    node_bars: bool = True,
    bar_width: float = 0.06,
    group_map: Mapping[Any, Any] | None = None,
    group_colors: Mapping[Any, str] | None = None,
    flow_curvature: float = 0.45,
) -> Any:
    r"""Draw smooth cubic-Bezier flow ribbons across stages or bipartite transitions.

    Supports three input modes:

    1. **Multi-stage rank/share matrix**: a 2D array of shape
       ``(n_categories, n_steps)`` or ``dict[str, Sequence[float]]`` showing
       how category shares reorder and change across time steps ``x``.
    2. **Bipartite transition flows**: a 2D transition matrix (when
       ``transition=True`` or ``source_labels``/``target_labels`` are given),
       a sequence of ``(source, target, value)`` tuples, or a DataFrame with
       ``source_col``/``target_col``/``value_col``.
    3. **Long-form topic alluvial table**: a DataFrame or sequence of records
       with ``period_col`` and ``topic_col`` (and optional ``id_col`` /
       ``value_col``).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the ribbon diagram.
    matrix_or_dict : 2D array-like, mapping, sequence of records, or DataFrame
        Flow or stage-share dataset in any of the three supported formats
        described above.
    x : sequence of float or ndarray, optional
        Stage positions along the x-axis for multi-stage matrix inputs (length
        ``n_steps``). Defaults to ``0, 1, ..., n_steps - 1``.
    labels : sequence of str or None, optional
        Category labels for rows of a 2D matrix; inferred from keys when
        ``matrix_or_dict`` is a mapping.
    colors : str, sequence of str, or Cycle, optional
        Color palette applied to categories, sources, or topics.
    alpha : float, default 0.75
        Opacity of filled ribbon polygons in ``[0, 1]``.
    gap : float, default 0.05
        Vertical gap fraction between stacked bands at each stage.
    smooth_steps : int, default 24
        Number of samples along each cubic-Bezier ribbon boundary curve.
    show_labels : bool, default True
        Whether to draw category/node labels adjacent to the ribbon edges.
    edgecolor : str, default '#FFFFFF'
        Outline color around ribbons and node bars.
    edgewidth : float, default 0.5
        Outline stroke width in points.
    source_col : str or None, optional
        Column/key name for source nodes in bipartite long-form inputs.
    target_col : str or None, optional
        Column/key name for target nodes in bipartite long-form inputs.
    id_col : str or None, optional
        Entity identifier column for tracking individuals across periods in
        long-form alluvial tables.
    period_col : str or None, optional
        Period/stage column name enabling long-form alluvial ribbon mode.
    topic_col : str or None, optional
        Category/topic column name paired with ``period_col``.
    value_col : str or None, optional
        Weight/value column name for bipartite or long-form alluvial tables.
    period_order : sequence of Any or None, optional
        Explicit left-to-right ordering of periods in long-form mode.
    topic_order : sequence of Any or None, optional
        Explicit top-to-bottom ordering of topics in long-form mode.
    source_order : sequence of str or None, optional
        Explicit top-to-bottom ordering of source nodes in bipartite mode.
    target_order : sequence of str or None, optional
        Explicit top-to-bottom ordering of target nodes in bipartite mode.
    source_labels : sequence of str or None, optional
        Row labels that switch a 2D matrix into bipartite transition mode.
    target_labels : sequence of str or None, optional
        Column labels that switch a 2D matrix into bipartite transition mode.
    transition : bool, default False
        If ``True``, interpret a 2D matrix as source-to-target transition flows
        rather than multi-stage category shares.
    node_bars : bool, default True
        Whether to render vertical bar caps at each stage column.
    bar_width : float, default 0.06
        Width of source/target node bars in bipartite mode.
    group_map : mapping of Any to Any, optional
        Optional mapping from category/topic name to a higher-level group for
        shared color assignment.
    group_colors : mapping of Any to str, optional
        Mapping from group name (from ``group_map``) to hex color string.
    flow_curvature : float, default 0.45
        Horizontal Bezier handle tension in ``[0.05, 0.85]`` controlling ribbon
        curvature.

    Returns
    -------
    Axes
        The target axes containing the rendered ribbon diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> shares = {
    ...     "Solar": [12.0, 19.0, 28.0, 39.0],
    ...     "Wind": [22.0, 26.0, 31.0, 34.0],
    ...     "Hydro": [34.0, 29.0, 24.0, 18.0],
    ...     "Gas": [32.0, 26.0, 17.0, 9.0],
    ... }
    >>> years = np.array([2015, 2020, 2025, 2030])
    >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
    >>> plt.extra_plots.ribbon(ax, shares, x=years, alpha=0.78)
    >>> ax.format(xlabel="Year ($t$)", title="Grid Generation Mix Transitions")
    >>> fig.save("ribbon_energy_mix.svg")
    """
    from .plot_types import _cubic_bezier, _resolve_topic_colors, _ribbon_long_form

    if period_col is not None and topic_col is not None:
        return _ribbon_long_form(
            ax,
            matrix_or_dict,
            id_col=id_col,
            period_col=period_col,
            topic_col=topic_col,
            value_col=value_col,
            period_order=period_order,
            topic_order=topic_order,
            group_map=group_map,
            group_colors=group_colors,
            flow_curvature=flow_curvature,
            colors=colors,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
        )

    bipartite_flows = _extract_bipartite_flows(
        matrix_or_dict, source_col, target_col, value_col
    )
    if bipartite_flows is not None:
        return _render_bipartite_ribbon(
            ax,
            bipartite_flows,
            source_order=source_order,
            target_order=target_order,
            colors=colors,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            flow_curvature=flow_curvature,
            bar_width=bar_width,
        )

    if isinstance(matrix_or_dict, Mapping):
        if labels is None:
            labels = [str(k) for k in matrix_or_dict.keys()]
        mat = np.asarray([list(v) for v in matrix_or_dict.values()], dtype=np.float64)
    else:
        mat = np.asarray(matrix_or_dict, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(
            f"ribbon() expects a 2D matrix, dict of sequences, or long-form flows; got {mat.ndim}D"
        )
    n_cats, n_steps = mat.shape
    if n_cats == 0 or n_steps == 0:
        raise ValueError("ribbon() requires non-empty matrix")

    if transition or source_labels is not None or target_labels is not None:
        s_lbls = (
            [str(s) for s in source_labels]
            if source_labels is not None
            else (
                [str(l) for l in labels]
                if labels is not None and len(labels) == n_cats
                else [f"S{i}" for i in range(n_cats)]
            )
        )
        t_lbls = (
            [str(t) for t in target_labels]
            if target_labels is not None
            else [f"T{j}" for j in range(n_steps)]
        )
        mat_flows: list[tuple[str, str, float]] = []
        for i in range(n_cats):
            for j in range(n_steps):
                v = float(mat[i, j])
                if math.isfinite(v) and v > 0.0:
                    mat_flows.append((s_lbls[i], t_lbls[j], v))
        return _render_bipartite_ribbon(
            ax,
            mat_flows,
            source_order=source_order or s_lbls,
            target_order=target_order or t_lbls,
            colors=colors,
            alpha=alpha,
            gap=gap,
            smooth_steps=smooth_steps,
            show_labels=show_labels,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            flow_curvature=flow_curvature,
            bar_width=bar_width,
        )

    if x is None:
        xs = np.arange(n_steps, dtype=np.float64)
    else:
        xs = np.asarray(x, dtype=np.float64).ravel()
        if xs.size != n_steps:
            raise ValueError(f"x length ({xs.size}) != number of columns ({n_steps})")

    y_bot = np.zeros((n_cats, n_steps), dtype=np.float64)
    y_top = np.zeros((n_cats, n_steps), dtype=np.float64)
    usable = max(0.2, 1.0 - float(gap) * max(0, n_cats - 1))

    for t_idx in range(n_steps):
        col = np.maximum(
            0.0, np.nan_to_num(mat[:, t_idx], nan=0.0, posinf=0.0, neginf=0.0)
        )
        order = sorted(range(n_cats), key=lambda c: (-col[c], c))
        total = float(np.sum(col))
        heights = (
            (col / total) * usable if total > 0.0 else np.full(n_cats, usable / n_cats)
        )
        cur = 1.0
        for c_idx in order:
            h = float(heights[c_idx])
            y_top[c_idx, t_idx] = cur
            y_bot[c_idx, t_idx] = cur - h
            cur -= h + float(gap)

    if group_map is not None and group_colors is not None and labels is not None:
        palette = _resolve_topic_colors(
            [str(l) for l in labels], colors, group_map, group_colors
        )
    else:
        palette = _pick_colors(n_cats, colors=colors)
    t_seg = np.linspace(0.0, 1.0, int(smooth_steps))
    step_dx = float(xs[1] - xs[0]) if n_steps > 1 else 1.0
    bar_pad = 0.08 * step_dx if n_steps > 1 else 0.15
    curv = max(0.05, min(0.85, float(flow_curvature)))

    for c_idx in range(n_cats):
        x_curve: list[np.ndarray] = []
        top_curve: list[np.ndarray] = []
        bot_curve: list[np.ndarray] = []
        for s in range(n_steps - 1):
            x0, x1 = float(xs[s]) + bar_pad, float(xs[s + 1]) - bar_pad
            if x1 <= x0:
                x0, x1 = float(xs[s]), float(xs[s + 1])
            cx = curv * (x1 - x0)
            seg_x = _cubic_bezier(x0, x0 + cx, x1 - cx, x1, t_seg)
            seg_top = _cubic_bezier(
                y_top[c_idx, s],
                y_top[c_idx, s],
                y_top[c_idx, s + 1],
                y_top[c_idx, s + 1],
                t_seg,
            )
            seg_bot = _cubic_bezier(
                y_bot[c_idx, s],
                y_bot[c_idx, s],
                y_bot[c_idx, s + 1],
                y_bot[c_idx, s + 1],
                t_seg,
            )
            x_curve.append(np.array([float(xs[s]), x0]))
            top_curve.append(np.array([y_top[c_idx, s], y_top[c_idx, s]]))
            bot_curve.append(np.array([y_bot[c_idx, s], y_bot[c_idx, s]]))
            x_curve.append(seg_x)
            top_curve.append(seg_top)
            bot_curve.append(seg_bot)
            x_curve.append(np.array([x1, float(xs[s + 1])]))
            top_curve.append(np.array([y_top[c_idx, s + 1], y_top[c_idx, s + 1]]))
            bot_curve.append(np.array([y_bot[c_idx, s + 1], y_bot[c_idx, s + 1]]))

        if n_steps == 1:
            fx = np.array([float(xs[0]) - bar_pad, float(xs[0]) + bar_pad])
            ft = np.array([y_top[c_idx, 0], y_top[c_idx, 0]])
            fb = np.array([y_bot[c_idx, 0], y_bot[c_idx, 0]])
        else:
            fx = np.concatenate(x_curve)
            ft = np.concatenate(top_curve)
            fb = np.concatenate(bot_curve)

        poly = np.vstack(
            [np.column_stack([fx, ft]), np.column_stack([fx[::-1], fb[::-1]])]
        )
        ax.add_polygon(
            poly,
            facecolor=palette[c_idx],
            edgecolor=edgecolor,
            edgewidth=float(edgewidth),
            alpha=float(alpha),
        )

        if node_bars:
            nb_w = 2.0 * bar_pad
            for t_idx in range(n_steps):
                h_bar = y_top[c_idx, t_idx] - y_bot[c_idx, t_idx]
                if h_bar > 0.0:
                    ax.add_rect(
                        float(xs[t_idx]) - 0.5 * nb_w,
                        y_bot[c_idx, t_idx],
                        nb_w,
                        h_bar,
                        facecolor=palette[c_idx],
                        edgecolor=edgecolor,
                        edgewidth=float(edgewidth),
                        alpha=min(1.0, float(alpha) + 0.18),
                    )

        if show_labels and labels is not None and c_idx < len(labels):
            ym_r = 0.5 * (y_top[c_idx, -1] + y_bot[c_idx, -1])
            ax.text(
                float(xs[-1]) + max(0.05, 1.25 * bar_pad),
                ym_r,
                str(labels[c_idx]),
                fontsize=7.5,
                ha="left",
                color="#22252A",
            )

    ax.format(
        yticks=[],
        grid=False,
        spines={"left": False, "right": False, "top": False, "bottom": True},
    )
    if n_steps > 1:
        span = float(xs[-1] - xs[0])
        right_pad = 0.16 * span if (show_labels and labels is not None) else 0.04 * span
        ax.format(
            xlim=(float(xs[0]) - 0.04 * span, float(xs[-1]) + right_pad),
            ylim=(-0.03, 1.03),
        )
    return ax


def curved_quiver(
    ax: Any,
    x: Any,
    y: Any,
    u: Any,
    v: Any,
    density: float = 1.2,
    color: Any = None,
    cmap: str | Colormap | None = None,
    linewidth: Any = 1.6,
    arrow_size: float = 6.5,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    C: Any = None,
    c: Any = None,
    grains: int | tuple[int, int] | None = None,
    scale: float = 1.0,
    uniform_length: bool = False,
    start_points: Any = None,
    arrow_at_end: bool = True,
    n_steps: int = 16,
    norm: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: Any = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    zorder: int | None = None,
) -> Any:
    r"""Draw curved vector arrows using 4th-order Runge-Kutta (RK4) streamline integration.

    Integrates short curved trajectories through a 2D vector field ``(u, v)``
    starting from a regular seed grid (or custom ``start_points``) and caps
    each streamline segment with a tangent-aligned arrowhead.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the curved vector field.
    x : 1D or 2D array-like
        Grid x-coordinates (1D of length ``Nx`` or 2D meshgrid ``(Ny, Nx)``),
        or 1D scattered point x-coordinates when ``u`` and ``v`` are 1D.
    y : 1D or 2D array-like
        Grid y-coordinates (1D of length ``Ny`` or 2D meshgrid ``(Ny, Nx)``),
        or 1D scattered point y-coordinates when ``u`` and ``v`` are 1D.
    u : 1D or 2D array-like
        Horizontal velocity/vector component ``u(x, y)`` on the grid or at
        scattered points.
    v : 1D or 2D array-like
        Vertical velocity/vector component ``v(x, y)`` matching the shape of
        ``u``.
    density : float, default 1.2
        Seed grid density multiplier controlling how many curved arrows are
        drawn across the domain when ``grains`` and ``start_points`` are not
        set.
    color : str, RGB/RGBA tuple, or 2D scalar array, optional
        Uniform arrow color string/tuple, or a 2D scalar field used for
        colormapping when ``C`` and ``c`` are ``None``.
    cmap : str or Colormap or None, optional
        Colormap used to map scalar magnitudes (or ``C``/``c``) to arrow
        colors.
    linewidth : float or 2D array-like, default 1.6
        Constant stroke width in points, or a 2D scalar field of shape
        ``u.shape`` scaling per-arrow linewidth.
    arrow_size : float, default 6.5
        Relative arrowhead scale factor.
    alpha : float, default 1.0
        Opacity of arrow shafts and heads in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first curved arrow.
    C : 1D or 2D array-like, optional
        Scalar field matching ``u.shape`` used to color each curved arrow
        through ``cmap`` and ``norm``.
    c : 1D or 2D array-like, optional
        Lowercase alias for ``C`` used when ``C`` is ``None``.
    grains : int or tuple of (int, int) or None, optional
        Explicit number of seed grid cells ``(nx, ny)`` (or scalar for both
        axes) overriding ``density``.
    scale : float, default 1.0
        Integration step-length multiplier scaling the arc length of each
        curved arrow.
    uniform_length : bool, default False
        If ``True``, normalize velocity magnitude during RK4 integration so all
        curved arrows share the same geometric arc length.
    start_points : 2D array-like of shape ``(K, 2)``, optional
        Explicit ``(x, y)`` seed coordinates replacing the automatic grid.
    arrow_at_end : bool, default True
        Whether to draw a triangular arrowhead at the downstream end of each
        integrated trajectory.
    n_steps : int, default 16
        Number of RK4 integration sub-steps per curved arrow.
    norm : Normalize, str, or None, optional
        Color normalizer instance or name applied to scalar arrow colors.
    vmin : float or None, optional
        Lower color-mapping bound for scalar colors.
    vmax : float or None, optional
        Upper color-mapping bound for scalar colors.
    colorbar : bool, str, or None, optional
        If truthy, automatically attach a colorbar when arrows are
        color-mapped.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.
    zorder : int or None, optional
        Drawing order relative to other axes layers.

    Returns
    -------
    Mappable or Axes
        Returns a :class:`~plotato.axes.Mappable` (exposing ``.lines``) when
        arrows are color-mapped, otherwise ``ax``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.0, 2.0, 24)
    >>> y = np.linspace(-2.0, 2.0, 24)
    >>> X, Y = np.meshgrid(x, y)
    >>> U = -Y * np.exp(-0.25 * (X ** 2 + Y ** 2))
    >>> V = X * np.exp(-0.25 * (X ** 2 + Y ** 2))
    >>> speed = np.hypot(U, V)
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> plt.extra_plots.curved_quiver(
    ...     ax, X, Y, U, V, C=speed, cmap="viridis", density=1.1, colorbar=True,
    ...     colorbar_kw={"label": "Speed ($|\\mathbf{u}|$, m/s)"},
    ... )
    >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)", aspect="equal")
    >>> fig.save("curved_quiver_vortex.svg")
    """
    from .plot_types import (
        _bilinear_sample,
        _build_colorbar_kw,
        _eval_norm_array,
        _interpolate_vectors_to_grid,
        _resolve_color_mapping,
    )

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    scalar_input = C if C is not None else c
    if scalar_input is None and color is not None and not isinstance(color, str):
        is_rgb_tuple = (
            isinstance(color, (tuple, list))
            and len(color) in (3, 4)
            and all(isinstance(el, (int, float, np.number)) for el in color)
        )
        if not is_rgb_tuple:
            c_probe = np.asarray(color)
            if c_probe.ndim >= 2 or (
                c_probe.ndim == 1 and u_arr.ndim == 1 and c_probe.size == u_arr.size
            ):
                scalar_input = c_probe

    color_field: np.ndarray | None = None
    if u_arr.ndim == 1:
        x_arr, y_arr, u_arr, v_arr = _interpolate_vectors_to_grid(
            x_arr.ravel(), y_arr.ravel(), u_arr.ravel(), v_arr.ravel()
        )
        if scalar_input is not None:
            sc_1d = np.asarray(scalar_input, dtype=np.float64).ravel()
            if sc_1d.size == x_arr.ravel().size or sc_1d.size == np.asarray(x).size:
                _, _, color_field, _ = _interpolate_vectors_to_grid(
                    np.asarray(x, dtype=np.float64).ravel(),
                    np.asarray(y, dtype=np.float64).ravel(),
                    sc_1d,
                    sc_1d,
                )
    elif x_arr.ndim == 1 and y_arr.ndim == 1:
        x_arr, y_arr = np.meshgrid(x_arr, y_arr)

    if u_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(
            "curved_quiver() requires 2D vector arrays or 1D scatter vectors"
        )

    if scalar_input is not None and color_field is None:
        sc_arr = np.asarray(scalar_input, dtype=np.float64)
        if sc_arr.shape == u_arr.shape:
            color_field = sc_arr.copy()

    xg = np.asarray(x_arr[0, :], dtype=np.float64)
    yg = np.asarray(y_arr[:, 0], dtype=np.float64)
    if xg.size < 2 or yg.size < 2:
        return ax
    if xg[0] > xg[-1]:
        xg = xg[::-1]
        u_arr = u_arr[:, ::-1]
        v_arr = v_arr[:, ::-1]
        if color_field is not None:
            color_field = color_field[:, ::-1]
    if yg[0] > yg[-1]:
        yg = yg[::-1]
        u_arr = u_arr[::-1, :]
        v_arr = v_arr[::-1, :]
        if color_field is not None:
            color_field = color_field[::-1, :]

    xmin, xmax = float(xg[0]), float(xg[-1])
    ymin, ymax = float(yg[0]), float(yg[-1])
    dx_dom = max(1e-12, xmax - xmin)
    dy_dom = max(1e-12, ymax - ymin)

    if grains is None:
        base_g = max(5, int(round(11.0 * np.sqrt(max(0.2, float(density)) / 1.2))))
        gx_n, gy_n = base_g, base_g
    elif isinstance(grains, tuple):
        gx_n, gy_n = max(2, int(grains[0])), max(2, int(grains[1]))
    else:
        gx_n = gy_n = max(2, int(grains))

    seeds_arg = (
        np.ascontiguousarray(
            np.asarray(start_points, dtype=np.float64).reshape(-1, 2), dtype=np.float64
        )
        if start_points is not None
        else None
    )

    speed_grid = np.hypot(u_arr, v_arr)
    finite_sp = speed_grid[np.isfinite(speed_grid)]
    if finite_sp.size == 0 or float(np.max(finite_sp)) <= 1e-15:
        return ax

    cell_len = min(dx_dom / max(1, gx_n), dy_dom / max(1, gy_n))

    lw_is_array = (
        linewidth is not None
        and not isinstance(linewidth, (int, float, np.number))
        and np.asarray(linewidth).ndim >= 2
    )
    lw_field = np.asarray(linewidth, dtype=np.float64) if lw_is_array else None
    scalar_lw = 1.1 if lw_is_array else float(linewidth)
    rk_steps = max(4, int(n_steps))

    trajectories: list[np.ndarray] = []
    traj_tangents: list[tuple[float, float]] = []
    traj_cvals: list[float] = []
    traj_lws: list[float] = []

    res = _native.compute_curved_quiver(
        np.ascontiguousarray(xg, dtype=np.float64),
        np.ascontiguousarray(yg, dtype=np.float64),
        np.ascontiguousarray(u_arr, dtype=np.float64),
        np.ascontiguousarray(v_arr, dtype=np.float64),
        density=float(density),
        grains=(int(gx_n), int(gy_n)),
        start_points=seeds_arg,
        scale=float(scale),
        uniform_length=bool(uniform_length),
        n_steps=int(rk_steps),
        integrator="rk4",
        arrow_size=float(arrow_size),
    )
    for tx_arr, ty_arr, (ux, uy), sp0, _head in res["trajectories"]:
        arr_pts = np.column_stack([tx_arr, ty_arr])
        trajectories.append(arr_pts)
        traj_tangents.append((float(ux), float(uy)))
        x0_s, y0_s = float(arr_pts[0, 0]), float(arr_pts[0, 1])
        if color_field is not None:
            mid = arr_pts[len(arr_pts) // 2]
            cv = _bilinear_sample(xg, yg, color_field, float(mid[0]), float(mid[1]))
            if not np.isfinite(cv):
                cv = _bilinear_sample(xg, yg, color_field, x0_s, y0_s)
            traj_cvals.append(cv if np.isfinite(cv) else float(sp0))
        else:
            traj_cvals.append(float(sp0))
        if lw_field is not None:
            lwv = _bilinear_sample(xg, yg, lw_field, x0_s, y0_s)
            traj_lws.append(max(0.35, lwv) if np.isfinite(lwv) else 1.1)
        else:
            traj_lws.append(scalar_lw)

    if not trajectories:
        return ax

    mappable = None
    use_cmap = cmap is not None or color_field is not None or norm is not None
    if use_cmap:
        c_arr = np.asarray(traj_cvals, dtype=np.float64)
        finite_c = c_arr[np.isfinite(c_arr)]
        c_is_constant = finite_c.size > 0 and float(np.ptp(finite_c)) < 1e-12
        cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = (
            _resolve_color_mapping(
                c_arr,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
            )
        )
        if c_is_constant and vmin is None and vmax is None:
            t_vals = np.full_like(c_arr, 0.5, dtype=np.float64)
        else:
            t_vals = _eval_norm_array(c_arr, eff_vmin, eff_vmax, eff_norm)
        traj_colors = [cm.sample(float(tv)) for tv in t_vals]
        lc = _make_curved_quiver_line_collection(
            trajectories,
            c_arr,
            cm,
            eff_vmin,
            eff_vmax,
            ax._id,
            resolved_levels,
            eff_norm,
            traj_colors,
            traj_lws,
            alpha,
        )
        mappable = _CurvedQuiverMappable(
            cm.to_plotato_name(),
            eff_vmin,
            eff_vmax,
            ax._id,
            levels=resolved_levels,
            norm=eff_norm,
            lines=lc,
        )
        ax._last_mappable = mappable
    else:
        if isinstance(color, str):
            fixed_col = color
        elif (
            isinstance(color, (tuple, list))
            and len(color) in (3, 4)
            and all(isinstance(el, (int, float, np.number)) for el in color)
        ):
            fixed_col = to_hex(tuple(float(el) for el in color))
        else:
            fixed_col = "#2b5b84"
        traj_colors = [fixed_col] * len(trajectories)

    head_len = 0.30 * cell_len * (float(arrow_size) / 4.5)
    head_half_w = 0.48 * head_len

    for idx, (pts_i, (ux, uy), col_i, lw_i) in enumerate(
        zip(trajectories, traj_tangents, traj_colors, traj_lws)
    ):
        ax.plot(
            pts_i[:, 0],
            pts_i[:, 1],
            color=col_i,
            linewidth=float(lw_i),
            alpha=float(alpha),
            label=label if idx == 0 else None,
            zorder=zorder,
        )
        if arrow_at_end:
            p_end = pts_i[-1]
            px_n, py_n = -uy, ux
            tip = np.array(
                [p_end[0] + 0.35 * head_len * ux, p_end[1] + 0.35 * head_len * uy]
            )
            base = np.array([tip[0] - head_len * ux, tip[1] - head_len * uy])
            p1 = np.array([base[0] + head_half_w * px_n, base[1] + head_half_w * py_n])
            p2 = np.array([base[0] - head_half_w * px_n, base[1] - head_half_w * py_n])
            ax.add_polygon(
                np.vstack([tip, p1, p2]),
                facecolor=col_i,
                edgecolor=col_i,
                edgewidth=0.0,
                alpha=float(alpha),
            )

    if not getattr(ax, "_user_xlim", False) and xmax > xmin:
        ax._handle.format_axes(ax._id, xlim=(xmin, xmax))
    if not getattr(ax, "_user_ylim", False) and ymax > ymin:
        ax._handle.format_axes(ax._id, ylim=(ymin, ymax))

    if mappable is not None and colorbar:
        cb_kw = _build_colorbar_kw(colorbar_kw, levels=mappable.levels, norm=ax_norm)
        ax.colorbar(mappable, **cb_kw)

    return mappable if mappable is not None else ax


# ---------------------------------------------------------------------------
# Dual-Mode Sankey Diagram (Classic Matplotlib-style & UltraPlot Layered)
# ---------------------------------------------------------------------------

_SANKEY_STYLES: dict[str, dict[str, Any]] = {
    "budget": {
        "flow_cycle": [
            "#1f4e79",
            "#2e7d32",
            "#d97706",
            "#b91c1c",
            "#0f766e",
            "#475569",
            "#7c3aed",
            "#0284c7",
        ],
        "node_facecolor": "#cbd5e1",
        "flow_alpha": 0.72,
    },
    "pastel": {
        "flow_cycle": [
            "#8ecae6",
            "#a8dadc",
            "#f4a261",
            "#e9c46a",
            "#cdb4db",
            "#b5e48c",
            "#ffafcc",
            "#bde0fe",
        ],
        "node_facecolor": "#e2e8f0",
        "flow_alpha": 0.78,
    },
    "mono": {
        "flow_cycle": [
            "#1e293b",
            "#334155",
            "#475569",
            "#64748b",
            "#94a3b8",
            "#cbd5e1",
        ],
        "node_facecolor": "#94a3b8",
        "flow_alpha": 0.70,
    },
}


def _sankey_is_layered(flows: Any, nodes: Any, links: Any) -> bool:
    if nodes is not None or links is not None:
        return True
    if flows is None:
        return True
    if isinstance(flows, Mapping):
        return True
    if isinstance(flows, np.ndarray):
        return flows.ndim != 1
    if isinstance(flows, Sequence) and not isinstance(flows, (str, bytes)):
        for item in flows:
            if isinstance(item, (Mapping, tuple, list)):
                return True
        return False
    return False


def _render_classic_sankey(
    ax: Any,
    flows: Any,
    *,
    labels: Sequence[str] | None = None,
    orientations: Sequence[int] | None = None,
    trunklength: float = 1.0,
    pathlengths: float | Sequence[float] = 0.25,
    facecolor: str = "#B0C4DE",
    edgecolor: str = "#22252A",
    linewidth: float = 1.0,
    alpha: float = 0.85,
    fontsize: float = 8.5,
    format: str = "{:g}",
    unit: str = "",
    connect: Any = (0, 0),
    rotation: float = 0.0,
) -> ClassicSankeyDiagram:
    """Render a classic single-node Matplotlib-style Sankey diagram natively."""
    del connect, rotation
    f_arr = np.asarray(flows, dtype=np.float64).ravel()
    n_flows = f_arr.size
    if n_flows == 0:
        raise ValueError("Classic sankey() requires non-empty numeric flows")

    orients = (
        [int(o) for o in orientations] if orientations is not None else [0] * n_flows
    )
    if len(orients) != n_flows:
        raise ValueError(
            f"orientations length ({len(orients)}) != flows length ({n_flows})"
        )

    lbls = (
        [str(l) if l is not None else "" for l in labels]
        if labels is not None
        else [""] * n_flows
    )
    if len(lbls) != n_flows:
        raise ValueError(f"labels length ({len(lbls)}) != flows length ({n_flows})")

    if isinstance(pathlengths, (int, float, np.number)):
        plens = [float(pathlengths)] * n_flows
    else:
        plens = [float(p) for p in pathlengths]

    pos_total = float(np.sum(f_arr[f_arr > 0.0]))
    neg_total = float(np.sum(-f_arr[f_arr < 0.0]))
    trunk_h = max(pos_total, neg_total, 1e-6)
    half_trunk_w = 0.5 * max(0.2, float(trunklength))

    # Draw central trunk rectangle
    trunk_poly = np.array(
        [
            [-half_trunk_w, -0.5 * trunk_h],
            [half_trunk_w, -0.5 * trunk_h],
            [half_trunk_w, 0.5 * trunk_h],
            [-half_trunk_w, 0.5 * trunk_h],
        ],
        dtype=np.float64,
    )
    ax.add_polygon(
        trunk_poly,
        facecolor=facecolor,
        edgecolor=edgecolor,
        edgewidth=float(linewidth),
        alpha=float(alpha),
    )

    label_proxies: list[_SankeyLabelProxy] = []
    in_y = 0.5 * trunk_h
    out_y = 0.5 * trunk_h
    top_x = -0.3 * half_trunk_w
    bot_x = -0.3 * half_trunk_w

    t_curve = np.linspace(0.0, 1.0, 20)
    xmin, xmax = -half_trunk_w - 0.8, half_trunk_w + 0.8
    ymin, ymax = -0.5 * trunk_h - 0.6, 0.5 * trunk_h + 0.6

    for idx in range(n_flows):
        val = float(f_arr[idx])
        ori = int(orients[idx])
        plen = plens[idx % len(plens)]
        mag = abs(val)
        if mag <= 0.0:
            continue
        is_in = val > 0.0

        if ori == 0:
            if is_in:
                y1 = in_y
                y0 = y1 - mag
                in_y = y0
                x_tip = -half_trunk_w - plen - 0.35
                x_base = -half_trunk_w
                arm = np.array([[x_tip, y0], [x_base, y0], [x_base, y1], [x_tip, y1]])
                lx, ly, ha = x_tip - 0.08, 0.5 * (y0 + y1), "right"
            else:
                y1 = out_y
                y0 = y1 - mag
                out_y = y0
                x_base = half_trunk_w
                x_tip = half_trunk_w + plen + 0.35
                arm = np.array([[x_base, y0], [x_tip, y0], [x_tip, y1], [x_base, y1]])
                lx, ly, ha = x_tip + 0.08, 0.5 * (y0 + y1), "left"
            xmin = min(xmin, float(np.min(arm[:, 0])) - 0.3)
            xmax = max(xmax, float(np.max(arm[:, 0])) + 0.3)
        elif ori > 0:
            # Top branch
            x0 = top_x
            x1 = x0 + mag * 0.45
            top_x = x1 + 0.08
            y_base = 0.5 * trunk_h
            y_tip = y_base + plen + 0.35
            xs_l = x0 + 0.15 * t_curve * t_curve
            ys_l = y_base + (y_tip - y_base) * t_curve
            xs_r = x1 + 0.15 * t_curve * t_curve
            ys_r = ys_l
            arm = np.vstack(
                [
                    np.column_stack([xs_l, ys_l]),
                    np.column_stack([xs_r[::-1], ys_r[::-1]]),
                ]
            )
            lx, ly, ha = float(xs_r[-1]) + 0.06, y_tip + 0.05, "center"
            ymax = max(ymax, y_tip + 0.35)
        else:
            # Bottom branch
            x0 = bot_x
            x1 = x0 + mag * 0.45
            bot_x = x1 + 0.08
            y_base = -0.5 * trunk_h
            y_tip = y_base - plen - 0.35
            xs_l = x0 + 0.15 * t_curve * t_curve
            ys_l = y_base + (y_tip - y_base) * t_curve
            xs_r = x1 + 0.15 * t_curve * t_curve
            ys_r = ys_l
            arm = np.vstack(
                [
                    np.column_stack([xs_l, ys_l]),
                    np.column_stack([xs_r[::-1], ys_r[::-1]]),
                ]
            )
            lx, ly, ha = float(xs_r[-1]) + 0.06, y_tip - 0.08, "center"
            ymin = min(ymin, y_tip - 0.35)

        ax.add_polygon(
            arm,
            facecolor=facecolor,
            edgecolor=edgecolor,
            edgewidth=float(linewidth),
            alpha=float(alpha),
        )
        val_str = format.format(val) if "{" in format else (format % val)
        full_txt = f"{lbls[idx]}\n{val_str}{unit}" if lbls[idx] else f"{val_str}{unit}"
        ax.text(lx, ly, full_txt, fontsize=float(fontsize), ha=ha, color="#1E2025")
        label_proxies.append(_SankeyLabelProxy(lx, ly, full_txt))

    ax.format(
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    patch_proxy = _SankeyPatchProxy(
        facecolor=facecolor, edgecolor=edgecolor, linewidth=float(linewidth)
    )
    return ClassicSankeyDiagram(
        patch=patch_proxy,
        flows=[float(v) for v in f_arr],
        labels=label_proxies,
        texts=label_proxies,
        extent=(xmin, xmax, ymin, ymax),
    )


def sankey(
    ax: Any,
    flows: Any = None,
    *,
    nodes: Any = None,
    links: Any = None,
    layers: Mapping[Any, int] | None = None,
    layer_order: Sequence[int] | None = None,
    node_order: Sequence[Any] | Mapping[int, Sequence[Any]] | None = None,
    style: str | None = None,
    colors: Any = None,
    flow_cycle: Sequence[str] | None = None,
    group_cycle: Sequence[str] | None = None,
    node_facecolor: str = "#bfbfbf",
    node_width: float = 0.035,
    node_pad: float = 0.04,
    pad: float | None = None,
    margin: float = 0.06,
    align: str = "center",
    flow_alpha: float = 0.72,
    alpha: float | None = None,
    flow_curvature: float = 0.5,
    node_labels: bool | Sequence[str] | Mapping[Any, str] = True,
    flow_labels: bool | str = False,
    value_format: Any = "{:.1f}",
    node_label_outside: bool | str = "auto",
    node_label_offset: float = 0.015,
    node_label_box: bool | Mapping[str, Any] = False,
    flow_other: float | None = None,
    other_label: str = "Other",
    show_values: bool = False,
    smooth_steps: int = 32,
    fontsize: float = 8.0,
    # Classic Matplotlib Sankey kwargs
    labels: Sequence[str] | None = None,
    orientations: Sequence[int] | None = None,
    trunklength: float = 1.0,
    pathlengths: float | Sequence[float] = 0.25,
    facecolor: str = "#B0C4DE",
    edgecolor: str = "#22252A",
    linewidth: float = 1.0,
    connect: Any = (0, 0),
    rotation: float = 0.0,
    format: str = "{:g}",
    unit: str = "",
) -> SankeyDiagram | ClassicSankeyDiagram:
    r"""Draw a classic single-node or layered multi-stage Sankey flow diagram.

    Automatically dispatches between two modes based on input structure:

    - **Classic mode**: when ``flows`` is a 1D sequence of signed numbers
      (positive inputs, negative outputs) and ``nodes``/``links`` are omitted,
      draws a Matplotlib-style single-junction arrow diagram and returns a
      :class:`ClassicSankeyDiagram`.
    - **Layered multi-stage mode**: when ``flows``/``links`` contains
      ``(source, target, value)`` tuples, dicts with ``source``/``target``/``value``,
      or a mapping ``{(source, target): value}``, computes a DAG topological
      layout natively in Rust and returns a :class:`SankeyDiagram`.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the Sankey diagram.
    flows : 1D array-like, sequence of tuples/dicts, or mapping, optional
        Signed 1D flow magnitudes (classic mode) or directed flow links
        ``(source, target, value[, label[, color]])`` / dicts /
        ``{(source, target): value}`` (layered mode).
    nodes : sequence or mapping, optional
        Optional explicit node definitions for layered mode: a sequence of node
        IDs, dicts with ``'id'`` (or ``'name'``), optional ``'label'`` and
        ``'color'``, or a mapping ``{id: meta_dict}``.
    links : sequence of tuples/dicts or mapping, optional
        Explicit directed links overriding ``flows`` in layered mode.
    layers : mapping of node_id to int, optional
        Explicit integer layer index per node (overrides automatic topological
        DAG layering).
    layer_order : sequence of int or None, optional
        Explicit left-to-right ordering of unique layer indices.
    node_order : sequence or mapping of int to sequence, optional
        Explicit top-to-bottom ordering of all nodes or per-layer node lists
        ``{layer_index: [node_ids...]}``.
    style : {'budget', 'pastel', 'mono'} or None, optional
        Built-in visual preset supplying coordinated flow colors, node face
        color, and ribbon alpha.
    colors : str, sequence of str, or Cycle, optional
        Explicit color palette for nodes and flows (overrides ``flow_cycle``).
    flow_cycle : sequence of str or None, optional
        Cycle of hex colors assigned to source nodes/flows when ``colors`` is
        not provided.
    group_cycle : sequence of str or None, optional
        Color cycle applied by flow ``'group'`` key when flow dicts specify
        groups.
    node_facecolor : str, default '#bfbfbf'
        Default fill color for vertical stage node bars.
    node_width : float, default 0.035
        Width of vertical node bars in normalized ``[0, 1]`` axes units.
    node_pad : float, default 0.04
        Vertical gap between stacked nodes within the same layer.
    pad : float or None, optional
        Alias overriding ``node_pad`` when provided.
    margin : float, default 0.06
        Horizontal and vertical canvas margin around the laid-out diagram.
    align : {'center', 'top', 'bottom', 'justify'}, default 'center'
        Vertical alignment strategy for layers shorter than the tallest layer.
    flow_alpha : float, default 0.72
        Opacity of flow ribbons in layered mode in ``[0, 1]``.
    alpha : float or None, optional
        Global opacity override for ribbons (layered mode) or trunk patch
        (classic mode).
    flow_curvature : float, default 0.5
        Bezier handle tension in ``[0.05, 0.9]`` controlling ribbon S-curves.
    node_labels : bool, sequence of str, or mapping, default True
        Controls node label text: ``True`` uses node names, ``False`` hides
        them, or pass a sequence/mapping of custom label strings.
    flow_labels : bool or str, default False
        Whether to label individual flow ribbons (``True`` or a format mode
        string such as ``'value'`` or ``'percent'``).
    value_format : str or callable, default '{:.1f}'
        Format string or callable ``(val) -> str`` used when displaying node or
        flow numeric totals.
    node_label_outside : bool or {'auto'}, default 'auto'
        Place outer-layer node labels outside the node bars (``'auto'`` places
        first-layer labels left and last-layer labels right).
    node_label_offset : float, default 0.015
        Horizontal offset between a node bar edge and its text label.
    node_label_box : bool or mapping of str to Any, default False
        Draw a rounded background box behind node labels (or pass box styling
        kwargs).
    flow_other : float or None, optional
        Aggregate flows smaller than this threshold into a single target node
        named ``other_label`` per source.
    other_label : str, default 'Other'
        Target node name used for flows aggregated by ``flow_other``.
    show_values : bool, default False
        If ``True``, append each node's total throughput formatted via
        ``value_format`` to its node label.
    smooth_steps : int, default 32
        Number of vertices sampled along each cubic-Bezier flow ribbon.
    fontsize : float, default 8.0
        Font size in points for node and flow labels.
    labels : sequence of str or None, optional
        Classic-mode flow branch labels (same length as ``flows``).
    orientations : sequence of int or None, optional
        Classic-mode branch orientations: ``1`` (up), ``0`` (horizontal), or
        ``-1`` (down) per flow.
    trunklength : float, default 1.0
        Classic-mode horizontal length of the central junction trunk.
    pathlengths : float or sequence of float, default 0.25
        Classic-mode arrow stem lengths per branch.
    facecolor : str, default '#B0C4DE'
        Classic-mode fill color of the Sankey polygon.
    edgecolor : str, default '#22252A'
        Classic-mode outline stroke color.
    linewidth : float, default 1.0
        Classic-mode outline stroke width in points.
    connect : tuple of (int, int), default (0, 0)
        Classic-mode compatibility argument reserved for multi-junction
        chaining.
    rotation : float, default 0.0
        Classic-mode diagram rotation angle in degrees.
    format : str, default '{:g}'
        Classic-mode numeric format string for flow magnitudes.
    unit : str, default ''
        Classic-mode unit suffix appended to numeric flow labels (e.g.
        ``' MW'``).

    Returns
    -------
    SankeyDiagram or ClassicSankeyDiagram
        Structured diagram handle exposing rendered nodes/patches, flow items,
        labels, and layout geometry.

    Examples
    --------
    >>> import plotato as plt
    >>> flows = [
    ...     ("Solar", "Grid", 42.0),
    ...     ("Wind", "Grid", 36.0),
    ...     ("Gas", "Grid", 22.0),
    ...     ("Grid", "Industry", 48.0),
    ...     ("Grid", "Residential", 37.0),
    ...     ("Grid", "Losses", 15.0),
    ... ]
    >>> fig, ax = plt.subplots(refwidth=5.0, refheight=3.0)
    >>> diag = plt.extra_plots.sankey(ax, flows, style="budget", show_values=True)
    >>> ax.format(title="Regional Electricity Balance (TWh)")
    >>> fig.save("sankey_electricity_balance.svg")
    """
    if not _sankey_is_layered(flows, nodes, links):
        return _render_classic_sankey(
            ax,
            flows,
            labels=labels,
            orientations=orientations,
            trunklength=trunklength,
            pathlengths=pathlengths,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=float(alpha) if alpha is not None else 0.85,
            fontsize=fontsize,
            format=format,
            unit=unit,
            connect=connect,
            rotation=rotation,
        )

    eff_flows_src = links if links is not None else flows
    if eff_flows_src is None:
        raise ValueError("Flows are required to draw a sankey diagram.")

    # Normalize flows
    norm_flows: list[dict[str, Any]] = []
    raw_iter = (
        [(k[0], k[1], v) for k, v in eff_flows_src.items()]
        if isinstance(eff_flows_src, Mapping)
        else eff_flows_src
    )
    for item in raw_iter:
        if isinstance(item, Mapping):
            src = item["source"]
            dst = item["target"]
            val = item["value"]
            lbl = item.get("label", None)
            col = item.get("color", None)
            grp = item.get("group", None)
        else:
            if len(item) < 3:
                raise ValueError(
                    "Flow tuples must have at least (source, target, value)."
                )
            src, dst, val = item[:3]
            lbl = item[3] if len(item) > 3 else None
            col = item[4] if len(item) > 4 else None
            grp = None
        if val is None or float(val) < 0.0:
            raise ValueError("Flow values must be non-negative.")
        if float(val) == 0.0:
            continue
        norm_flows.append(
            {
                "source": src,
                "target": dst,
                "value": float(val),
                "label": lbl,
                "color": col,
                "group": grp,
            }
        )
    if not norm_flows:
        raise ValueError("Flows must include at least one non-zero value.")

    if flow_other is not None and float(flow_other) > 0.0:
        thresh = float(flow_other)
        kept: list[dict[str, Any]] = []
        agg: dict[Any, float] = {}
        for fl in norm_flows:
            if fl["value"] < thresh:
                agg[fl["source"]] = agg.get(fl["source"], 0.0) + fl["value"]
            else:
                kept.append(fl)
        for src, total_v in agg.items():
            if total_v > 0.0:
                kept.append(
                    {
                        "source": src,
                        "target": other_label,
                        "value": total_v,
                        "label": None,
                        "color": None,
                        "group": None,
                    }
                )
        norm_flows = kept

    # Normalize nodes
    node_meta: dict[Any, dict[str, Any]] = {}
    node_ids: list[Any] = []
    if nodes is not None:
        n_iter = (
            [{"id": k, **v} for k, v in nodes.items()]
            if isinstance(nodes, Mapping)
            else nodes
        )
        for nd in n_iter:
            if isinstance(nd, Mapping):
                nid = nd.get("id", nd.get("name"))
                if nid is None:
                    raise ValueError("Node dicts must include an 'id' or 'name'.")
                nlbl = nd.get("label", str(nid))
                ncol = nd.get("color", None)
            else:
                nid = nd
                nlbl = str(nid)
                ncol = None
            if nid not in node_meta:
                node_ids.append(nid)
            node_meta[nid] = {"id": nid, "label": nlbl, "color": ncol}

    for fl in norm_flows:
        for ep in (fl["source"], fl["target"]):
            if ep not in node_meta:
                node_ids.append(ep)
                node_meta[ep] = {"id": ep, "label": str(ep), "color": None}

    # Topological layering
    if layers is not None:
        layer_map = dict(layers)
        missing = [nd for nd in node_ids if nd not in layer_map]
        if missing:
            raise ValueError(f"Missing layer assignments for nodes: {missing}")
    else:
        succs: dict[Any, set[Any]] = {nd: set() for nd in node_ids}
        preds: dict[Any, set[Any]] = {nd: set() for nd in node_ids}
        for fl in norm_flows:
            succs[fl["source"]].add(fl["target"])
            preds[fl["target"]].add(fl["source"])
        layer_map = {nd: 0 for nd in node_ids}
        indeg = {nd: len(preds[nd]) for nd in node_ids}
        q = [nd for nd in node_ids if indeg[nd] == 0]
        visited = 0
        while q:
            u = q.pop(0)
            visited += 1
            for v in succs[u]:
                layer_map[v] = max(layer_map[v], layer_map[u] + 1)
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if visited != len(node_ids):
            raise ValueError("Sankey nodes must form a directed acyclic graph.")

    unique_layers = sorted(set(layer_map.values()))
    if layer_order is not None:
        if set(layer_order) != set(unique_layers):
            raise ValueError("layer_order must include every layer.")
        unique_layers = list(layer_order)
    layer_rank = {l: idx for idx, l in enumerate(unique_layers)}

    layer_groups: list[list[Any]] = [[] for _ in unique_layers]
    for nd in node_ids:
        layer_groups[layer_rank[layer_map[nd]]].append(nd)

    if node_order is not None:
        if isinstance(node_order, Mapping):
            for l_idx, grp in enumerate(layer_groups):
                ord_seq = node_order.get(l_idx)
                if ord_seq is not None:
                    rk = {k: i for i, k in enumerate(ord_seq)}
                    grp.sort(
                        key=lambda nd: (
                            (0, rk[nd]) if nd in rk else (1, node_ids.index(nd))
                        )
                    )
        else:
            missing_no = [nd for nd in node_ids if nd not in node_order]
            if missing_no:
                raise ValueError(f"node_order missing nodes: {missing_no}")
            rk = {k: i for i, k in enumerate(node_order)}
            for grp in layer_groups:
                grp.sort(key=lambda nd: rk[nd])

    # Style resolution
    eff_alpha = float(alpha) if alpha is not None else float(flow_alpha)
    eff_node_fc = node_facecolor
    eff_cycle: Any = colors if colors is not None else flow_cycle
    if style is not None:
        s_key = str(style).strip().lower()
        if s_key not in _SANKEY_STYLES:
            raise ValueError(
                f"Unknown sankey style {style!r}; expected one of {sorted(_SANKEY_STYLES)}"
            )
        st = _SANKEY_STYLES[s_key]
        if eff_cycle is None:
            eff_cycle = st["flow_cycle"]
        eff_node_fc = st["node_facecolor"]
        if alpha is None:
            eff_alpha = float(st["flow_alpha"])

    in_sum = {nd: 0.0 for nd in node_ids}
    out_sum = {nd: 0.0 for nd in node_ids}
    for fl in norm_flows:
        out_sum[fl["source"]] += fl["value"]
        in_sum[fl["target"]] += fl["value"]
    node_val = {nd: max(in_sum[nd], out_sum[nd]) for nd in node_ids}

    eff_pad = float(pad) if pad is not None else float(node_pad)
    nw = float(node_width)
    curv = max(0.05, min(0.9, float(flow_curvature)))
    n_layers = len(layer_groups)

    palette = _pick_colors(len(node_ids), colors=eff_cycle)
    node_palette = {nd: palette[i] for i, nd in enumerate(node_ids)}
    grp_colors: dict[Any, str] = {}
    if group_cycle:
        g_pal = _pick_colors(len(norm_flows), colors=group_cycle)
        g_idx = 0
        for fl in norm_flows:
            g = fl.get("group")
            if g is not None and g not in grp_colors:
                grp_colors[g] = g_pal[g_idx % len(g_pal)]
                g_idx += 1

    node_patches: dict[Any, _SankeyNodePatch] = {}
    flow_patches: list[Any] = []
    label_proxies: dict[Any, _SankeyLabelProxy] = {}

    ordered_nodes = [nd for grp in layer_groups for nd in grp]
    nd_to_key = {nd: str(i) for i, nd in enumerate(ordered_nodes)}
    key_to_nd = {str(i): nd for i, nd in enumerate(ordered_nodes)}
    native_res = _native.compute_sankey_layout(
        [nd_to_key[fl["source"]] for fl in norm_flows],
        [nd_to_key[fl["target"]] for fl in norm_flows],
        np.ascontiguousarray([fl["value"] for fl in norm_flows], dtype=np.float64),
        node_width=nw,
        node_pad=eff_pad,
        margin=float(margin),
        align=str(align),
        flow_curvature=curv,
        smooth_steps=int(smooth_steps),
        explicit_nodes=[nd_to_key[nd] for nd in ordered_nodes],
        explicit_layers={
            nd_to_key[nd]: int(layer_rank[layer_map[nd]]) for nd in ordered_nodes
        },
    )
    scale = float(native_res["scale"])
    for nkey, _nl, x0, y0, n_w, n_h, _nval in native_res["nodes"]:
        nd = key_to_nd[nkey]
        raw_fc = node_meta[nd]["color"] or eff_node_fc
        try:
            fc_nd = to_hex(raw_fc)
        except Exception:
            fc_nd = str(raw_fc)
        node_patches[nd] = _SankeyNodePatch(
            float(x0), float(y0), float(n_w), float(n_h), fc_nd
        )

    for f_idx, _skey, _tkey, val, poly_pts, (xm, ym) in native_res["ribbons"]:
        fl = norm_flows[int(f_idx)]
        src, dst = fl["source"], fl["target"]
        poly = np.asarray(poly_pts, dtype=np.float64)
        fl_col = fl["color"] or (
            grp_colors[fl["group"]]
            if fl.get("group") in grp_colors
            else node_palette[src]
        )
        fp = ax.add_polygon(
            poly,
            facecolor=fl_col,
            edgecolor="none",
            edgewidth=0.0,
            alpha=eff_alpha,
        )
        flow_patches.append(fp)

        if flow_labels:
            if fl["label"] is not None:
                fl_txt = str(fl["label"])
            elif callable(value_format):
                fl_txt = str(value_format(val))
            else:
                fmt_s = (
                    flow_labels if isinstance(flow_labels, str) else str(value_format)
                )
                fl_txt = (
                    fmt_s.format(val)
                    if "{" in fmt_s
                    else (fmt_s % val if "%" in fmt_s else format(val, fmt_s))
                )
            ax.text(
                float(xm),
                float(ym),
                fl_txt,
                fontsize=max(5.5, float(fontsize) * 0.85),
                ha="center",
                color=None,
            )
            label_proxies[(src, dst)] = _SankeyLabelProxy(float(xm), float(ym), fl_txt)

    # Render nodes & labels
    box_kw = None
    if node_label_box is True:
        box_kw = {"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85}
    elif isinstance(node_label_box, Mapping):
        box_kw = dict(node_label_box)

    _fig_theme = str(getattr(getattr(ax, "_figure", None), "_theme", "") or "").lower()
    _sankey_edge = "#D0D5DD" if "dark" in _fig_theme else "#1E2025"

    for nd in node_ids:
        npatch = node_patches[nd]
        ax.add_rect(
            npatch.x,
            npatch.y,
            npatch.width,
            npatch.height,
            facecolor=npatch.facecolor,
            edgecolor=_sankey_edge,
            edgewidth=0.75,
        )
        if node_labels:
            if isinstance(node_labels, Mapping):
                txt = str(node_labels.get(nd, node_meta[nd]["label"]))
            elif (
                isinstance(node_labels, Sequence)
                and not isinstance(node_labels, str)
                and isinstance(nd, (int, np.integer))
            ):
                txt = (
                    str(node_labels[int(nd)])
                    if 0 <= int(nd) < len(node_labels)
                    else node_meta[nd]["label"]
                )
            else:
                txt = str(node_meta[nd]["label"])
            if show_values:
                txt = f"{txt} ({node_val[nd]:.1f})"
            l_idx = layer_rank[layer_map[nd]]
            if node_label_outside == "auto":
                if l_idx == 0:
                    lx, ha = npatch.x - float(node_label_offset), "right"
                elif l_idx == n_layers - 1:
                    lx, ha = npatch.x + npatch.width + float(node_label_offset), "left"
                else:
                    lx, ha = npatch.x + npatch.width + float(node_label_offset), "left"
            elif node_label_outside:
                lx, ha = npatch.x + npatch.width + float(node_label_offset), "left"
            else:
                lx, ha = npatch.x + 0.5 * npatch.width, "center"
            ly = npatch.y + 0.5 * npatch.height
            ax.text(lx, ly, txt, fontsize=float(fontsize), ha=ha, color=None)
            label_proxies[nd] = _SankeyLabelProxy(lx, ly, txt)

    pad_x = 0.14 if node_labels else 0.04
    ax.format(
        xlim=(-pad_x, 1.0 + pad_x),
        ylim=(-0.03, 1.03),
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    layout_info = {
        "nodes": {nd: (p.x, p.y, p.width, p.height) for nd, p in node_patches.items()},
        "layers": layer_map,
        "scale": scale,
    }
    return SankeyDiagram(
        nodes=node_patches, flows=flow_patches, labels=label_proxies, layout=layout_info
    )
