"""Flow diagram proxies and squarified treemap plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, NormLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import _plotato as _native
from ._extra_helpers import _pick_colors
from .axes import Mappable
from .colors import Colormap, contrasting_text_color


class _CurvedQuiverMappable(Mappable):
    """Mappable subclass exposing `.lines` LineCollection for UltraPlot parity."""

    def __init__(self, *args: Any, lines: object = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cq_lines = lines

    @property
    def lines(self) -> object:
        return self._cq_lines


def _make_curved_quiver_line_collection(
    segments: list[np.ndarray],
    cvals: np.ndarray | None,
    cm: Colormap | None,
    vmin: float,
    vmax: float,
    axes_id: int,
    levels: list[float] | None,
    norm: NormLike,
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
            _mp_norm: object = None
            colormap: str = "Fire"
            vmin: float = 0.0
            vmax: float = 1.0
            axes_id: int = 0
            levels: list[float] | None = None

            @property
            def norm(self) -> Any:
                if self._mp_norm_ready:
                    return self._mp_norm
                return super().norm

            @norm.setter
            def norm(self, value: object) -> None:
                if self._mp_norm_ready:
                    self._mp_norm = value
                elif LineCollection.norm.fset is not None:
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
    except (ImportError, AttributeError, TypeError, ValueError):

        class _FallbackLineCollection:
            colormap: str = "Fire"
            vmin: float = 0.0
            vmax: float = 1.0
            axes_id: int = 0
            levels: list[float] | None = None
            norm: object = None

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
    flows: list[object]
    labels: dict[object, _SankeyLabelProxy]
    layout: dict[str, object]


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
    ax: Axes,
    values: ArrayLike | Mapping[str, Any],
    labels: Sequence[str] | None = None,
    colors: ColorLike | ColorSequence | None = None,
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
    cmap: ColormapLike | None = None,
    norm: NormLike | None = None,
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
