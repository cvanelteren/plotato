"""Network graph plotting helper for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _is_color_sequence, _pick_colors
from ._extra_network_circular import _GraphOffsetProxy
from ._extra_network_layout import (
    _compute_graph_layout,
    _parse_graph_input,
    _rescale_graph_coords,
)
from .colors import Cycle, to_hex
from .rc import rc


def graph(
    ax: Axes,
    edges_or_adj: Any,
    nodes: Sequence[Any] | None = None,
    pos: Mapping[Any, Sequence[float]] | np.ndarray | None = None,
    layout: Any = "spring",
    node_color: Any = None,
    node_size: float | Sequence[float] = 140.0,
    edge_color: Any = "#6b7280",
    edge_width: float = 1.1,
    edge_alpha: float = 0.65,
    directed: bool = False,
    labels: Mapping[Any, str] | Sequence[str] | bool | None = None,
    with_labels: bool | None = None,
    fontsize: float = 8.0,
    seed: int = 42,
    *,
    edges: Sequence[Any] | None = None,
    node_kw: Mapping[str, Any] | None = None,
    edge_kw: Mapping[str, Any] | None = None,
    layout_kw: Mapping[str, Any] | None = None,
    rescale: bool | None = None,
) -> tuple[_GraphOffsetProxy, _GraphOffsetProxy, dict[object, object] | bool]:
    r"""Plot a network graph from an edge list, adjacency matrix, or NetworkX-like graph.

    Computes 2D node positions via built-in layout algorithms (or uses explicit
    ``pos`` coordinates), draws undirected edges, self-loops, or directed
    arrows, overlays styled node markers, and optionally annotates node labels.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the network graph.
    edges_or_adj : sequence of edges, 2D ndarray, or NetworkX-like graph
        Graph structure in one of three forms: (1) a sequence of ``(u, v)`` or
        ``(u, v, weight)`` edge tuples, (2) a square ``(N, N)`` numeric
        adjacency matrix, or (3) a duck-typed graph exposing ``.nodes()`` and
        ``.edges()``.
    nodes : sequence of Hashable or None, optional
        Explicit ordered list of node identifiers (useful to include isolated
        nodes or fix adjacency-matrix labels).
    pos : mapping of node to (float, float) or ndarray of shape ``(N, 2)``, optional
        Precomputed 2D coordinates for every node. When ``None``, coordinates
        are computed using ``layout``.
    layout : {'spring', 'circular', 'grid', 'spectral', 'random', 'arf', 'forceatlas2'} or callable, default 'spring'
        Layout algorithm name or custom callable returning node positions.
    node_color : str, RGB/RGBA tuple, sequence of colors, or None, optional
        Single color or per-node color sequence for node markers; defaults to
        the first color of ``rc["cycle"]``.
    node_size : float or sequence of float, default 140.0
        Node marker area(s) in points squared.
    edge_color : str, RGB/RGBA tuple, or sequence of colors, default '#6b7280'
        Single color or per-edge color sequence for graph edges.
    edge_width : float, default 1.1
        Stroke width in points for edges and directed arrows.
    edge_alpha : float, default 0.65
        Opacity of edge lines in ``[0, 1]``.
    directed : bool, default False
        If ``True``, render edges with arrowheads pointing from source to
        target (also inferred automatically from directed NetworkX graphs).
    labels : mapping, sequence of str, bool, or None, optional
        Node label specification: ``True`` labels every node with ``str(node)``,
        ``False`` suppresses labels, or pass a mapping/sequence of custom text.
    with_labels : bool or None, optional
        NetworkX-compatible flag overriding ``labels`` visibility when set.
    fontsize : float, default 8.0
        Font size in points for node labels.
    seed : int, default 42
        Random seed used by stochastic layouts such as ``'spring'``,
        ``'random'``, ``'arf'``, and ``'forceatlas2'``.
    edges : sequence of tuples or None, optional
        Optional explicit edge sequence overriding edges parsed from
        ``edges_or_adj``.
    node_kw : mapping of str to Any, optional
        Extra node styling options (e.g. ``edgecolor``, ``edgewidth``,
        ``alpha``, ``node_size``, ``node_color``).
    edge_kw : mapping of str to Any, optional
        Extra edge styling options (e.g. ``linestyle``, ``alpha``,
        ``edge_width``, ``edge_color``).
    layout_kw : mapping of str to Any, optional
        Extra keyword arguments forwarded to the layout solver.
    rescale : bool or None, optional
        If ``True``, normalize computed node positions into ``[0.05, 0.95]``
        and apply clean ``[-0.05, 1.05]`` square framing. Defaults to ``True``
        when computing a layout (``pos is None``) and ``False`` when explicit
        ``pos`` coordinates are supplied.

    Returns
    -------
    tuple of (_GraphOffsetProxy, _GraphOffsetProxy, dict or bool)
        Three-tuple ``(node_offsets, edge_midpoints, label_handles)`` where
        ``label_handles`` is a dict mapping node ID to text handle when labels
        are drawn, or ``False`` otherwise.

    Examples
    --------
    >>> import plotato as plt
    >>> edges = [
    ...     ("EGFR", "RAS"), ("RAS", "RAF"), ("RAF", "MEK"),
    ...     ("MEK", "ERK"), ("EGFR", "PI3K"), ("PI3K", "AKT"),
    ...     ("AKT", "mTOR"), ("ERK", "MYC"),
    ... ]
    >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.4)
    >>> plt.extra_plots.graph(
    ...     ax, edges, layout="spring", directed=True, labels=True,
    ...     node_color="#0f766e", node_size=220.0, seed=12,
    ... )
    >>> ax.format(title="MAPK / PI3K Signaling Subnetwork")
    >>> fig.save("graph_signaling_network.svg")
    """
    node_list, edge_list, is_dir, nx_graph = _parse_graph_input(
        edges_or_adj, nodes, directed, edges_override=edges
    )
    n = len(node_list)
    if n == 0:
        return (
            _GraphOffsetProxy(np.empty((0, 2))),
            _GraphOffsetProxy(np.empty((0, 2))),
            False,
        )

    nkw = dict(node_kw) if node_kw is not None else {}
    ekw = dict(edge_kw) if edge_kw is not None else {}

    eff_node_size = nkw.pop("node_size", nkw.pop("s", node_size))
    eff_node_color = nkw.pop(
        "node_color",
        nkw.pop("color", nkw.pop("facecolor", nkw.pop("fc", nkw.pop("c", node_color)))),
    )
    eff_node_ec = nkw.pop("edgecolor", nkw.pop("ec", "#FFFFFF"))
    eff_node_ew = float(nkw.pop("edgewidth", nkw.pop("linewidth", nkw.pop("lw", 0.9))))
    eff_node_alpha = float(nkw.pop("alpha", 1.0))

    eff_edge_color = ekw.pop("edge_color", ekw.pop("color", edge_color))
    eff_edge_width = float(
        ekw.pop(
            "edge_width",
            ekw.pop("width", ekw.pop("linewidth", ekw.pop("lw", edge_width))),
        )
    )
    eff_edge_alpha = float(ekw.pop("alpha", edge_alpha))
    eff_edge_ls = ekw.pop("linestyle", ekw.pop("ls", None))

    if pos is not None:
        if isinstance(pos, Mapping):
            coords = np.array(
                [[float(pos[nd][0]), float(pos[nd][1])] for nd in node_list],
                dtype=np.float64,
            )
        else:
            coords = np.asarray(pos, dtype=np.float64)
            if coords.shape != (n, 2):
                raise ValueError(f"pos shape {coords.shape} does not match ({n}, 2)")
    else:
        coords = _compute_graph_layout(
            n,
            edge_list,
            layout=layout,
            seed=seed,
            node_list=node_list,
            nx_graph=nx_graph,
            layout_kw=layout_kw,
        )

    eff_rescale = (pos is None) if rescale is None else bool(rescale)
    if eff_rescale:
        coords = _rescale_graph_coords(coords, 0.05, 0.95)

    # Draw edges first so nodes sit crisply on top.
    span = max(
        1e-6,
        float(np.ptp(coords[:, 0])) if n > 1 else 1.0,
        float(np.ptp(coords[:, 1])) if n > 1 else 1.0,
    )
    shrink = 0.042 * span if is_dir else 0.0

    if _is_color_sequence(eff_edge_color):
        edge_cols = _pick_colors(len(edge_list), colors=eff_edge_color)
    else:
        single_ec = (
            to_hex(tuple(float(v) for v in eff_edge_color))
            if isinstance(eff_edge_color, (tuple, list, np.ndarray))
            and not isinstance(eff_edge_color, str)
            and len(eff_edge_color) in (3, 4)
            else (str(eff_edge_color) if eff_edge_color is not None else "#6b7280")
        )
        edge_cols = [single_ec] * len(edge_list)

    edge_midpoints: list[tuple[float, float]] = []
    for e_idx, (u, v, _w) in enumerate(edge_list):
        x0, y0 = float(coords[u, 0]), float(coords[u, 1])
        x1, y1 = float(coords[v, 0]), float(coords[v, 1])
        edge_midpoints.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        ecol = edge_cols[e_idx]
        if u == v:
            r_loop = 0.075 * span
            th = np.linspace(0.0, 2.0 * math.pi, 28)
            ax.plot(
                x0 + r_loop * np.cos(th),
                y0 + r_loop + r_loop * np.sin(th),
                color=ecol,
                linewidth=eff_edge_width,
                alpha=eff_edge_alpha,
                linestyle=eff_edge_ls,
            )
        elif is_dir:
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist > 2.2 * shrink:
                ux, uy = dx / dist, dy / dist
                sx, sy = x0 + ux * shrink, y0 + uy * shrink
                tx, ty = x1 - ux * shrink, y1 - uy * shrink
            else:
                sx, sy, tx, ty = x0, y0, x1, y1
            ax.annotate(
                "",
                xy=(tx, ty),
                xytext=(sx, sy),
                arrowprops={
                    "color": ecol,
                    "lw": eff_edge_width,
                    "head_length": 5.5,
                    "head_width": 3.5,
                },
            )
        else:
            ax.plot(
                [x0, x1],
                [y0, y1],
                color=ecol,
                linewidth=eff_edge_width,
                alpha=eff_edge_alpha,
                linestyle=eff_edge_ls,
            )

    # Nodes
    if _is_color_sequence(eff_node_color):
        node_cols = _pick_colors(n, colors=eff_node_color)
        sizes_arr = (
            np.asarray(eff_node_size, dtype=np.float64).ravel()
            if isinstance(eff_node_size, (Sequence, np.ndarray))
            and not isinstance(eff_node_size, str)
            else np.full(n, float(eff_node_size))
        )
        for i in range(n):
            ax.scatter(
                [float(coords[i, 0])],
                [float(coords[i, 1])],
                s=float(sizes_arr[i % sizes_arr.size]),
                color=node_cols[i],
                edgecolor=eff_node_ec,
                edgewidth=eff_node_ew,
                alpha=eff_node_alpha,
            )
    else:
        if (
            isinstance(eff_node_color, (tuple, list, np.ndarray))
            and not isinstance(eff_node_color, str)
            and len(eff_node_color) in (3, 4)
        ):
            single_col = to_hex(tuple(float(v) for v in eff_node_color))
        elif eff_node_color is not None:
            single_col = str(eff_node_color)
        else:
            single_col = Cycle(rc["cycle"]).color_at(0)
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            s=eff_node_size,
            color=single_col,
            edgecolor=eff_node_ec,
            edgewidth=eff_node_ew,
            alpha=eff_node_alpha,
        )

    # Labels
    show_lbl = bool(labels) if with_labels is None else bool(with_labels)
    if labels is False:
        show_lbl = False

    labels_out: dict[object, object] | bool = False
    if show_lbl:
        lbl_dict: dict[object, object] = {}
        lbl_offset = 0.055 * span
        for i, nd in enumerate(node_list):
            if isinstance(labels, Mapping):
                if nd not in labels:
                    continue
                txt = str(labels[nd])
            elif isinstance(labels, Sequence) and not isinstance(labels, str):
                if i >= len(labels):
                    continue
                txt = str(labels[i])
            else:
                txt = str(nd)
            t_handle = ax.text(
                float(coords[i, 0]),
                float(coords[i, 1]) + lbl_offset,
                txt,
                fontsize=float(fontsize),
                ha="center",
                color="#22252A",
            )
            lbl_dict[nd] = t_handle
        labels_out = lbl_dict

    if eff_rescale:
        ax.format(
            xlim=(-0.05, 1.05),
            ylim=(-0.05, 1.05),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    else:
        cx = 0.5 * (float(np.min(coords[:, 0])) + float(np.max(coords[:, 0])))
        cy = 0.5 * (float(np.min(coords[:, 1])) + float(np.max(coords[:, 1])))
        half = 0.65 * span if n > 1 else 1.0
        ax.format(
            xlim=(cx - half, cx + half),
            ylim=(cy - half, cy + half),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )

    edges_arr = (
        np.asarray(edge_midpoints, dtype=np.float64)
        if edge_midpoints
        else np.empty((0, 2))
    )
    return _GraphOffsetProxy(coords), _GraphOffsetProxy(edges_arr), labels_out
