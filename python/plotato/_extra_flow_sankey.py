"""Layered Sankey diagram plotting helper for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import _plotato as _native
from ._extra_flow_sankey_classic import (
    _SANKEY_STYLES,
    _render_classic_sankey,
    _sankey_is_layered,
)
from ._extra_flow_treemap import (
    ClassicSankeyDiagram,
    SankeyDiagram,
    _SankeyLabelProxy,
    _SankeyNodePatch,
)
from ._extra_helpers import _pick_colors
from .colors import to_hex


def sankey(
    ax: Axes,
    flows: Any = None,
    *,
    nodes: Any = None,
    links: Any = None,
    layers: Mapping[Any, int] | None = None,
    layer_order: Sequence[int] | None = None,
    node_order: Sequence[Any] | Mapping[int, Sequence[Any]] | None = None,
    style: str | None = None,
    colors: ColorLike | ColorSequence | None = None,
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
        except (KeyError, TypeError, ValueError):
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
