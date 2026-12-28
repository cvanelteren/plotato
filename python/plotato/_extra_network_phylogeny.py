"""Phylogenetic tree parsing and plotting helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _arc_pts
from ._extra_network_circular import _TreeNode


def _parse_newick(text: str) -> _TreeNode:
    s = text.strip()
    if s.endswith(";"):
        s = s[:-1]
    pos = 0
    n = len(s)

    def _skip_ws() -> None:
        nonlocal pos
        while pos < n and s[pos].isspace():
            pos += 1

    def _read_label() -> str:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] in ("'", '"'):
            quote = s[pos]
            pos += 1
            start = pos
            while pos < n and s[pos] != quote:
                pos += 1
            lbl = s[start:pos]
            if pos < n:
                pos += 1
            return lbl
        start = pos
        while pos < n and s[pos] not in "(),:;":
            pos += 1
        return s[start:pos].strip()

    def _read_length() -> float | None:
        nonlocal pos
        _skip_ws()
        if pos < n and s[pos] == ":":
            pos += 1
            _skip_ws()
            start = pos
            while pos < n and s[pos] not in "(),;":
                pos += 1
            tok = s[start:pos].strip()
            return float(tok) if tok else None
        return None

    def _parse_node() -> _TreeNode:
        nonlocal pos
        _skip_ws()
        node = _TreeNode()
        if pos < n and s[pos] == "(":
            pos += 1
            while True:
                node.children.append(_parse_node())
                _skip_ws()
                if pos < n and s[pos] == ",":
                    pos += 1
                elif pos < n and s[pos] == ")":
                    pos += 1
                    break
                else:
                    raise ValueError(
                        f"Malformed Newick string near position {pos}: {s!r}"
                    )
        node.name = _read_label()
        node.length = _read_length()
        return node

    if not s:
        raise ValueError("Empty Newick string")
    return _parse_node()


def _parse_dict_tree(obj: Mapping[str, object]) -> _TreeNode:
    def _build(name: str, val: Any) -> _TreeNode:
        if isinstance(val, Mapping):
            children = [_build(str(k), v) for k, v in val.items()]
            return _TreeNode(name=name, length=None, children=children)
        return _TreeNode(name=name, length=float(val), children=[])

    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        return _build(str(k), v)
    return _TreeNode(
        name="root", length=None, children=[_build(str(k), v) for k, v in obj.items()]
    )


def _parse_linkage_tree(z: np.ndarray) -> _TreeNode:
    if z.ndim != 2 or z.shape[1] != 4:
        raise ValueError(f"Linkage matrix must have shape (n-1, 4), got {z.shape}")
    m = z.shape[0]
    n_leaves = m + 1
    nodes: dict[int, tuple[_TreeNode, float]] = {
        i: (_TreeNode(name=str(i)), 0.0) for i in range(n_leaves)
    }
    for k in range(m):
        c1, c2, dist = int(z[k, 0]), int(z[k, 1]), float(z[k, 2])
        n1, h1 = nodes[c1]
        n2, h2 = nodes[c2]
        n1.length = max(0.0, dist - h1)
        n2.length = max(0.0, dist - h2)
        parent = _TreeNode(name=f"C{k}", length=0.0, children=[n1, n2])
        nodes[n_leaves + k] = (parent, dist)
    return nodes[n_leaves + m - 1][0]


def phylogeny(
    ax: Axes,
    tree: object,
    orientation: str = "right",
    branch_color: str = "#22252A",
    linewidth: float = 1.2,
    show_labels: bool = True,
    fontsize: float = 8.0,
    node_size: float = 0.0,
    *,
    circular: bool = False,
    polar: bool = False,
    start: float = 0.0,
    end: float = 360.0,
    r_lim: tuple[float, float] = (0.15, 0.92),
    align_leaf_label: bool = True,
    ladderize: bool = False,
    reverse: bool = False,
) -> Any:
    r"""Plot a rectangular or circular/polar phylogram from Newick, dict, or linkage data.

    Parses hierarchical trees from Newick strings, nested Python dictionaries
    mapping clade names to branch lengths/subtrees, or SciPy-style ``(n-1, 4)``
    hierarchical clustering linkage matrices, and renders branch topology with
    optional radial projection and ladderized clade ordering.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the phylogenetic tree.
    tree : str, nested mapping, or 2D ndarray of shape ``(n - 1, 4)``
        Tree input in one of three formats: (1) a Newick string such as
        ``"((A:0.2,B:0.3):0.4,(C:0.5,D:0.1):0.3);"``, (2) a nested dict of
        ``{clade: {child: length}}``, or (3) a linkage matrix with columns
        ``[idx1, idx2, dist, count]``.
    orientation : {'right', 'left', 'up', 'down'}, default 'right'
        Leaf-growth direction for rectangular trees (ignored when
        ``circular=True`` or ``polar=True``).
    branch_color : str, default '#22252A'
        Stroke color for all tree branches and circular clade arcs.
    linewidth : float, default 1.2
        Branch stroke width in points.
    show_labels : bool, default True
        Whether to draw leaf taxon names beyond the terminal tips.
    fontsize : float, default 8.0
        Font size in points for leaf labels.
    node_size : float, default 0.0
        Optional marker area in points squared drawn at internal and leaf
        nodes (``0.0`` omits node markers).
    circular : bool, default False
        If ``True``, lay out the tree radially on a polar/circular ring.
    polar : bool, default False
        Alias for ``circular`` enabling radial layout.
    start : float, default 0.0
        Starting angle in degrees for circular/polar tree layouts.
    end : float, default 360.0
        Ending angle in degrees for circular/polar tree layouts (use e.g.
        ``340.0`` to leave a radial gap).
    r_lim : tuple of (float, float), default (0.15, 0.92)
        Inner and outer radial bounds ``(r_min, r_max)`` for circular layouts.
    align_leaf_label : bool, default True
        If ``True``, align leaf labels along a shared outer radius/column
        rather than immediately at each individual branch tip.
    ladderize : bool, default False
        If ``True``, sort sibling clades by descendant leaf count so smaller
        subtrees group consistently on one side.
    reverse : bool, default False
        If ``True``, reverse the child ordering at every internal node.

    Returns
    -------
    Axes
        The target axes containing the rendered phylogenetic tree.

    Examples
    --------
    >>> import plotato as plt
    >>> newick = (
    ...     "(((Human:0.06,Chimp:0.07):0.09,Gorilla:0.15):0.18,"
    ...     "(Orangutan:0.28,(Gibbon:0.22,Macaque:0.25):0.12):0.14);"
    ... )
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=3.0)
    >>> plt.extra_plots.phylogeny(
    ...     ax, newick, orientation="right", ladderize=True, node_size=18.0
    ... )
    >>> ax.format(title="Primate Evolutionary Phylogram")
    >>> fig.save("phylogeny_primates.svg")
    """
    if isinstance(tree, str):
        root = _parse_newick(tree)
    elif isinstance(tree, Mapping):
        root = _parse_dict_tree(tree)
    else:
        root = _parse_linkage_tree(np.asarray(tree, dtype=np.float64))

    def _apply_order(node: _TreeNode) -> int:
        if not node.children:
            return 1
        counts = [(ch, _apply_order(ch), idx) for idx, ch in enumerate(node.children)]
        if ladderize:
            counts.sort(key=lambda item: (item[1], item[2]))
        if reverse:
            counts.reverse()
        node.children = [item[0] for item in counts]
        return sum(item[1] for item in counts)

    if ladderize or reverse:
        _apply_order(root)

    # Determine whether any explicit branch lengths exist.
    has_lengths = False

    def _check_lengths(node: _TreeNode) -> None:
        nonlocal has_lengths
        if node.length is not None and node.length > 0.0:
            has_lengths = True
        for ch in node.children:
            _check_lengths(ch)

    _check_lengths(root)

    leaf_counter = 0
    depths: dict[int, float] = {}
    slots: dict[int, float] = {}
    leaves: list[_TreeNode] = []
    all_nodes: list[_TreeNode] = []

    def _layout(node: _TreeNode, cur_depth: float) -> float:
        nonlocal leaf_counter
        depths[id(node)] = cur_depth
        all_nodes.append(node)
        if not node.children:
            s = float(leaf_counter)
            leaf_counter += 1
            slots[id(node)] = s
            leaves.append(node)
            return s
        child_slots = []
        for ch in node.children:
            elen = float(ch.length) if (has_lengths and ch.length is not None) else 1.0
            child_slots.append(_layout(ch, cur_depth + max(0.0, elen)))
        s = 0.5 * (child_slots[0] + child_slots[-1])
        slots[id(node)] = s
        return s

    _layout(root, 0.0)
    max_depth = max(depths.values()) if depths else 1.0
    if max_depth <= 0.0:
        max_depth = 1.0
    n_leaves = max(1, len(leaves))
    max_slot = max(0.0, float(n_leaves - 1))

    if circular or polar:
        r_min, r_max = float(r_lim[0]), float(r_lim[1])
        r_span = max(0.05, r_max - r_min)
        start_rad = math.radians(float(start))
        end_rad = math.radians(float(end))
        ang_span = end_rad - start_rad
        full_circle = abs(float(end) - float(start)) >= 359.9
        denom = float(n_leaves) if full_circle else max(1.0, max_slot)

        def _rad(d: float) -> float:
            return r_min + (d / max_depth) * r_span

        def _theta(s: float) -> float:
            return start_rad + (s / denom) * ang_span

        def _draw_circular(node: _TreeNode) -> None:
            if not node.children:
                return
            rp = _rad(depths[id(node)])
            ch_thetas = [_theta(slots[id(ch)]) for ch in node.children]
            th_lo, th_hi = min(ch_thetas), max(ch_thetas)
            if abs(th_hi - th_lo) > 1e-8 and rp > 1e-8:
                arc = _arc_pts(rp, th_lo, th_hi, min_steps=10)
                ax.plot(
                    arc[:, 0],
                    arc[:, 1],
                    color=branch_color,
                    linewidth=float(linewidth),
                )
            for ch, th_c in zip(node.children, ch_thetas):
                rc_c = _rad(depths[id(ch)])
                ca, sa = math.cos(th_c), math.sin(th_c)
                ax.plot(
                    [rp * ca, rc_c * ca],
                    [rp * sa, rc_c * sa],
                    color=branch_color,
                    linewidth=float(linewidth),
                )
                _draw_circular(ch)

        _draw_circular(root)

        if node_size > 0.0:
            pts = np.array(
                [
                    (
                        _rad(depths[id(nd)]) * math.cos(_theta(slots[id(nd)])),
                        _rad(depths[id(nd)]) * math.sin(_theta(slots[id(nd)])),
                    )
                    for nd in all_nodes
                ],
                dtype=np.float64,
            )
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=float(node_size),
                color=branch_color,
                edgewidth=0.0,
            )

        max_chars = 0
        r_pad = max(0.035, 0.04 * r_span)
        if show_labels:
            for lf in leaves:
                if not lf.name:
                    continue
                max_chars = max(max_chars, len(lf.name))
                rl = _rad(depths[id(lf)])
                th = _theta(slots[id(lf)])
                ca, sa = math.cos(th), math.sin(th)
                if align_leaf_label:
                    if rl < r_max - 1e-4:
                        ax.plot(
                            [rl * ca, r_max * ca],
                            [rl * sa, r_max * sa],
                            color="#9CA3AF",
                            linewidth=max(0.5, float(linewidth) * 0.6),
                            linestyle=":",
                            alpha=0.8,
                        )
                    r_txt = r_max + r_pad
                else:
                    r_txt = rl + r_pad
                deg = math.degrees(th) % 360.0
                # SVG rotation_deg is clockwise in screen coords (y-down),
                # while math angles are counter-clockwise (y-up).
                if 90.0 <= deg < 270.0:
                    rot = 180.0 - deg
                    ha = "right"
                else:
                    rot = 360.0 - deg if deg >= 270.0 else -deg
                    ha = "left"
                ax.text(
                    r_txt * ca,
                    r_txt * sa,
                    lf.name,
                    fontsize=float(fontsize),
                    ha=ha,
                    color="#22252A",
                    rotation_deg=rot,
                )

        if show_labels and max_chars > 0:
            label_extent = max(
                0.24 * max(1.0, r_max),
                (0.04 + 0.032 * max_chars)
                * (max(1.0, float(fontsize)) / 8.0)
                * max(1.0, r_max),
            )
            lim = r_max + r_pad + label_extent
        else:
            lim = r_max + 0.08 * max(1.0, r_max)
        ax.format(
            xlim=(-lim, lim),
            ylim=(-lim, lim),
            aspect="equal",
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
        return ax

    orient = str(orientation).strip().lower()

    def _map(d: float, s: float) -> tuple[float, float]:
        if orient == "right":
            return (d, s)
        if orient == "left":
            return (max_depth - d, s)
        if orient in ("up", "top"):
            return (s, d)
        if orient in ("down", "bottom"):
            return (s, max_depth - d)
        raise ValueError(
            f"Unknown orientation {orientation!r}; expected 'right', 'left', 'up', or 'down'"
        )

    # Draw orthogonal elbows
    def _draw(node: _TreeNode) -> None:
        pd = depths[id(node)]
        for ch in node.children:
            cd = depths[id(ch)]
            cs = slots[id(ch)]
            ps = slots[id(node)]
            p0 = _map(pd, ps)
            elbow = _map(pd, cs)
            p1 = _map(cd, cs)
            ax.plot(
                [p0[0], elbow[0], p1[0]],
                [p0[1], elbow[1], p1[1]],
                color=branch_color,
                linewidth=float(linewidth),
            )
            _draw(ch)

    _draw(root)

    if node_size > 0.0:
        pts = np.array(
            [_map(depths[id(nd)], slots[id(nd)]) for nd in all_nodes], dtype=np.float64
        )
        ax.scatter(
            pts[:, 0], pts[:, 1], s=float(node_size), color=branch_color, edgewidth=0.0
        )

    if show_labels:
        d_pad = 0.03 * max_depth
        for lf in leaves:
            if not lf.name:
                continue
            ld = depths[id(lf)]
            ls = slots[id(lf)]
            if orient == "right":
                lx, ly = _map(ld + d_pad, ls)
                ha = "left"
            elif orient == "left":
                lx, ly = _map(ld + d_pad, ls)
                ha = "right"
            elif orient in ("up", "top"):
                lx, ly = _map(ld + d_pad, ls)
                ha = "center"
            else:
                lx, ly = _map(ld + d_pad, ls)
                ha = "center"
            ax.text(lx, ly, lf.name, fontsize=float(fontsize), ha=ha, color="#22252A")

    s_pad = max(0.5, 0.1 * max(1.0, max_slot))
    lbl_extra = 0.28 * max_depth if show_labels else 0.06 * max_depth
    if orient == "right":
        ax.format(
            xlim=(-0.05 * max_depth, max_depth + lbl_extra),
            ylim=(-s_pad, max_slot + s_pad),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    elif orient == "left":
        ax.format(
            xlim=(-lbl_extra, max_depth + 0.05 * max_depth),
            ylim=(-s_pad, max_slot + s_pad),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    elif orient in ("up", "top"):
        ax.format(
            xlim=(-s_pad, max_slot + s_pad),
            ylim=(-0.05 * max_depth, max_depth + lbl_extra),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    else:
        ax.format(
            xlim=(-s_pad, max_slot + s_pad),
            ylim=(-lbl_extra, max_depth + 0.05 * max_depth),
            grid=False,
            spines=False,
            xticks=[],
            yticks=[],
        )
    return ax
