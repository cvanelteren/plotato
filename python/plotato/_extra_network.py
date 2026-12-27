"""Chord, parallel-coordinate, radar, graph, and phylogeny plot helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._extra_helpers import (
    _arc_pts,
    _is_color_sequence,
    _normalize_positions,
    _pick_colors,
)
from .colors import Cycle, to_hex
from .rc import rc


class _GraphOffsetProxy:
    """Lightweight offset-array proxy matching Matplotlib collection `.get_offsets()`."""

    def __init__(self, offsets: np.ndarray) -> None:
        self._offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)

    def get_offsets(self) -> np.ndarray:
        return self._offsets


@dataclass
class _TreeNode:
    name: str = ""
    length: float | None = None
    children: list[_TreeNode] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Specialized Scientific, Network, Bio & Geo Plots
# ---------------------------------------------------------------------------


def chord(
    ax: Any,
    matrix: Any,
    labels: Sequence[str] | None = None,
    colors: Any = None,
    gap_deg: float = 1.2,
    alpha: float = 0.52,
    radius: float = 1.0,
    inner_radius: float = 0.94,
    fontsize: float = 8.2,
    show_labels: bool = True,
    rotate_labels: bool = False,
    start_angle_deg: float = 90.0,
) -> Any:
    r"""Draw a circular chord diagram with annular sector arcs and quadratic-Bezier ribbons.

    Visualizes pairwise directed or symmetric flow magnitudes in a square
    non-negative matrix as proportional arcs around a circle connected by
    translucent quadratic-Bezier chords. Geometry is computed natively in Rust.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the chord diagram.
    matrix : 2D array-like or DataFrame
        Square ``(N, N)`` matrix of non-negative pairwise flow weights where
        entry ``(i, j)`` represents flow from node ``i`` to node ``j``.
        Non-finite or non-positive entries are treated as zero.
    labels : sequence of str or None, optional
        Display names for each of the ``N`` sectors. Inferred from
        ``matrix.index`` when available, otherwise ``'N0'``, ``'N1'``, etc.
    colors : str, sequence of str, or Cycle, optional
        Per-sector color palette; defaults to the active Plotato color cycle.
    gap_deg : float, default 1.2
        Angular gap in degrees separating adjacent outer sector arcs.
    alpha : float, default 0.52
        Opacity of the interior chord ribbons in ``[0, 1]``.
    radius : float, default 1.0
        Outer radius of the annular sector ring in axes data units.
    inner_radius : float, default 0.94
        Inner radius of the annular sector ring (must be strictly less than
        ``radius``).
    fontsize : float, default 8.2
        Font size in points for sector labels.
    show_labels : bool, default True
        Whether to render text labels outside each sector arc.
    rotate_labels : bool, default False
        If ``True``, rotate sector labels tangentially/radially along their
        arc mid-angle.
    start_angle_deg : float, default 90.0
        Starting angle in degrees (counter-clockwise from positive x-axis) for
        the first sector.

    Returns
    -------
    Axes
        The target axes containing the rendered chord diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> migration = np.array([
    ...     [0.0, 18.0, 12.0, 7.0],
    ...     [14.0, 0.0, 22.0, 9.0],
    ...     [10.0, 16.0, 0.0, 15.0],
    ...     [6.0, 11.0, 19.0, 0.0],
    ... ])
    >>> regions = ["North", "East", "South", "West"]
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
    >>> plt.extra_plots.chord(ax, migration, labels=regions, gap_deg=3.0, alpha=0.58)
    >>> ax.format(title="Inter-Regional Commuter Flows (k)")
    >>> fig.save("chord_commuter_flows.svg")
    """
    if labels is None and hasattr(matrix, "index"):
        labels = [str(v) for v in matrix.index]
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"chord() expects a square 2D matrix, got shape {mat.shape}")
    n = mat.shape[0]
    if n == 0:
        return ax

    mat = np.where(np.isfinite(mat) & (mat > 0.0), mat, 0.0)
    r_out = float(radius)
    r_in = float(inner_radius)
    if r_in >= r_out:
        raise ValueError("inner_radius must be strictly less than radius")

    node_labels = (
        [str(l) for l in labels] if labels is not None else [f"N{i}" for i in range(n)]
    )
    resolved_colors = _pick_colors(n, colors=colors) if colors is not None else None

    ax._handle.add_chord(
        ax._id,
        np.ascontiguousarray(mat, dtype=np.float64),
        labels=node_labels,
        colors=resolved_colors,
        gap_deg=float(gap_deg),
        alpha=float(alpha),
        radius=r_out,
        inner_radius=r_in,
        fontsize=float(fontsize),
        show_labels=bool(show_labels),
        rotate_labels=bool(rotate_labels),
        start_angle_deg=float(start_angle_deg),
    )
    return ax


def parallel_coords(
    ax: Any,
    data: Any,
    columns: Sequence[str] | None = None,
    *,
    groups: Any = None,
    group_ids: Sequence[int] | None = None,
    group_labels: Sequence[str] | None = None,
    class_column: str | None = None,
    hue: Any = None,
    normalize: bool = True,
    curved: bool = False,
    curve_steps: int = 16,
    linewidth: float = 1.25,
    alpha: float = 0.65,
    show_bounds: bool = True,
    colors: Any = None,
    legend: Any = None,
) -> Any:
    r"""Draw a native parallel coordinates plot across multidimensional features.

    Maps each feature column onto a vertical axis spaced uniformly along x and
    connects each observation's values across axes with straight polylines or
    smooth cubic curves, optionally colored by class/group membership.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the parallel coordinates plot.
    data : 2D array-like, mapping of str to array-like, or DataFrame
        Multivariate dataset with shape ``(n_samples, n_features)`` (at least 2
        numeric columns), a dict mapping feature names to 1D arrays, or a
        pandas/Polars-like DataFrame.
    columns : sequence of str or None, optional
        Ordered feature column names to plot (or labels for 2D array columns).
        Defaults to all numeric/non-class columns in ``data``.
    groups : sequence of Any or str, optional
        Per-observation group/class values (length ``n_samples``), or a column
        name in ``data`` to use as the grouping variable.
    group_ids : sequence of int or None, optional
        Explicit integer group indices (length ``n_samples``) overriding
        ``groups``/``hue``.
    group_labels : sequence of str or None, optional
        Display names for each integer group in legend entries.
    class_column : str or None, optional
        Column name in a DataFrame or mapping ``data`` holding class labels.
    hue : sequence of Any or str, optional
        Seaborn-style alias for ``groups`` used when ``groups`` is ``None``.
    normalize : bool, default True
        If ``True``, min-max scale each feature column independently to
        ``[0, 1]`` so features with different units share the vertical span.
    curved : bool, default False
        If ``True``, connect adjacent vertical axes with smooth S-curves
        instead of straight line segments.
    curve_steps : int, default 16
        Number of interpolation vertices per segment when ``curved=True``.
    linewidth : float, default 1.25
        Stroke width in points for observation polylines.
    alpha : float, default 0.65
        Opacity of observation polylines in ``[0, 1]``.
    show_bounds : bool, default True
        Whether to annotate the minimum and maximum numeric bounds at the
        bottom and top of each feature axis.
    colors : str, sequence of str, or Cycle, optional
        Color palette mapped to groups; defaults to the active Plotato cycle.
    legend : bool, str, or None, optional
        If ``True`` (places legend at ``'ur'``) or a location string, attach a
        group legend to ``ax``.

    Returns
    -------
    Axes
        The target axes containing the rendered parallel coordinates plot.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(31)
    >>> n = 36
    >>> group = np.repeat(["Alloy A", "Alloy B", "Alloy C"], n // 3)
    >>> offsets = np.repeat([0.0, 1.4, -0.9], n // 3)
    >>> table = {
    ...     "Yield (MPa)": 320.0 + 45.0 * offsets + rng.normal(0.0, 18.0, n),
    ...     "Modulus (GPa)": 185.0 - 12.0 * offsets + rng.normal(0.0, 8.0, n),
    ...     "Ductility (%)": 14.0 - 2.5 * offsets + rng.normal(0.0, 1.4, n),
    ...     "Fatigue (MPa)": 210.0 + 30.0 * offsets + rng.normal(0.0, 12.0, n),
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.8, refheight=2.8)
    >>> plt.extra_plots.parallel_coords(ax, table, groups=group, curved=True, legend="ur")
    >>> ax.format(title="Structural Alloy Property Trade-Offs")
    >>> fig.save("parallel_coords_alloys.svg")
    """
    eff_groups = groups if groups is not None else hue
    eff_class_col = class_column
    if eff_class_col is None and isinstance(eff_groups, str):
        eff_class_col = eff_groups
        eff_groups = None

    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        df_cols = [str(c) for c in data.columns]
        if eff_class_col is not None and eff_class_col in df_cols:
            eff_groups = list(data[eff_class_col])
            feat_cols = (
                [str(c) for c in columns]
                if columns is not None
                else [c for c in df_cols if c != eff_class_col]
            )
        else:
            feat_cols = [str(c) for c in columns] if columns is not None else df_cols
        mat = np.asarray(data[feat_cols].to_numpy(), dtype=np.float64)
        col_names = feat_cols
    elif isinstance(data, Mapping):
        all_keys = [str(k) for k in data.keys()]
        if eff_class_col is not None and eff_class_col in data:
            eff_groups = list(data[eff_class_col])
            feat_cols = (
                [str(c) for c in columns]
                if columns is not None
                else [k for k in all_keys if k != eff_class_col]
            )
        else:
            feat_cols = [str(c) for c in columns] if columns is not None else all_keys
        cols_arr = [np.asarray(data[c], dtype=np.float64).ravel() for c in feat_cols]
        mat = (
            np.column_stack(cols_arr)
            if cols_arr
            else np.empty((0, 0), dtype=np.float64)
        )
        col_names = feat_cols
    else:
        mat = np.asarray(data, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(
                f"parallel_coords() expects a 2D array, dict, or DataFrame, got {mat.ndim}D"
            )
        col_names = (
            [str(c) for c in columns]
            if columns is not None
            else [f"F{i}" for i in range(mat.shape[1])]
        )

    if mat.ndim != 2 or len(col_names) < 2 or mat.shape[1] != len(col_names):
        raise ValueError(
            f"parallel_coords() requires at least 2 columns matching data width; "
            f"got {len(col_names)} columns for shape {mat.shape}"
        )

    n_rows, n_cols = mat.shape
    resolved_gids: list[int] | None = None
    resolved_glabels: list[str] | None = (
        [str(g) for g in group_labels] if group_labels is not None else None
    )

    if group_ids is not None:
        resolved_gids = [int(g) for g in group_ids]
        if len(resolved_gids) != n_rows:
            raise ValueError(
                f"group_ids length ({len(resolved_gids)}) != number of rows ({n_rows})"
            )
    elif eff_groups is not None:
        raw_g = list(eff_groups)
        if len(raw_g) != n_rows:
            raise ValueError(
                f"groups length ({len(raw_g)}) != number of rows ({n_rows})"
            )
        seen: dict[Any, int] = {}
        ordered_lbls: list[str] = []
        gids: list[int] = []
        for g in raw_g:
            if g not in seen:
                seen[g] = len(ordered_lbls)
                ordered_lbls.append(str(g))
            gids.append(seen[g])
        resolved_gids = gids
        if resolved_glabels is None:
            resolved_glabels = ordered_lbls

    n_groups = (
        len(resolved_glabels)
        if resolved_glabels is not None
        else (max(resolved_gids, default=0) + 1 if resolved_gids else 1)
    )
    resolved_colors = (
        _pick_colors(max(1, n_groups), colors=colors) if colors is not None else None
    )

    ax._handle.add_parallel_coords(
        ax._id,
        col_names,
        np.ascontiguousarray(mat, dtype=np.float64),
        group_ids=resolved_gids,
        group_labels=resolved_glabels,
        normalize=bool(normalize),
        curved=bool(curved),
        curve_steps=int(curve_steps),
        linewidth=float(linewidth),
        alpha=float(alpha),
        show_bounds=bool(show_bounds),
        colors=resolved_colors,
    )

    if legend:
        loc = legend if isinstance(legend, str) else "ur"
        ax.legend(loc=loc)
    return ax


def radar(
    ax: Any,
    values: Sequence[float] | np.ndarray | Mapping[str, Sequence[float]],
    labels: Sequence[str] | None = None,
    *,
    colors: Any = None,
    fill: bool = True,
    alpha: float | None = None,
    fill_alpha: float = 0.24,
    linewidth: float = 1.8,
    marker: str = "o",
    markersize: float = 3.8,
    series_labels: Sequence[str] | None = None,
    vmax: float | None = None,
    grid_rings: int | None = None,
    n_rings: int | None = None,
    show_labels: bool = True,
    r_lim: tuple[float, float] | None = None,
    circular: bool = False,
    bg_color: str | None = None,
    show_grid_label: bool | None = None,
    show_ring_labels: bool = True,
    grid_interval_ratio: float | None = None,
    start_angle_deg: float = 90.0,
    fontsize: float = 8.2,
    legend: Any = None,
) -> Any:
    r"""Draw a native multi-variable radar (spider) chart across radial spokes.

    Plots one or more multivariate profiles as closed polygonal (or circular
    grid) rings on evenly spaced angular spokes, with geometry computed
    natively in Rust.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the radar chart.
    values : 1D array-like, 2D array-like, or mapping of str to sequence of float
        Variable scores across ``M >= 3`` spokes. Accepts a 1D vector of length
        ``M``, a 2D array of shape ``(n_series, M)``, or a mapping
        ``{series_name: values}`` whose keys supply default ``series_labels``.
    labels : sequence of str or None, optional
        Spoke labels placed around the outer ring (length ``M``). Defaults to
        ``'V0'``, ``'V1'``, etc.
    colors : str, sequence of str, or Cycle, optional
        Color palette assigned to each series; defaults to the active cycle.
    fill : bool, default True
        Whether to fill the interior of each closed radar polygon.
    alpha : float or None, optional
        Fill opacity override in ``[0, 1]`` (takes precedence over
        ``fill_alpha``).
    fill_alpha : float, default 0.24
        Interior polygon fill opacity in ``[0, 1]`` when ``alpha`` is ``None``.
    linewidth : float, default 1.8
        Stroke width in points for each radar outline.
    marker : str, default 'o'
        Marker symbol placed at each spoke vertex (pass ``''`` to omit).
    markersize : float, default 3.8
        Vertex marker diameter in points.
    series_labels : sequence of str or None, optional
        Legend labels for each series (inferred from dict keys when ``values``
        is a mapping).
    vmax : float or None, optional
        Upper radial limit when ``r_lim`` is not specified (lower limit
        defaults to ``0.0``).
    grid_rings : int or None, optional
        Number of concentric radial grid rings (used when ``n_rings`` is
        ``None``).
    n_rings : int or None, optional
        Explicit number of concentric radial grid rings (defaults to ``4``).
    show_labels : bool, default True
        Whether to display spoke variable labels around the perimeter.
    r_lim : tuple of (float, float) or None, optional
        Explicit ``(r_min, r_max)`` radial value range overriding ``vmax``.
    circular : bool, default False
        If ``True``, draw circular concentric grid rings instead of polygonal
        web rings.
    bg_color : str or None, optional
        Optional background fill color inside the outer radar boundary.
    show_grid_label : bool or None, optional
        Alias overriding ``show_ring_labels`` when provided.
    show_ring_labels : bool, default True
        Whether to annotate numeric tick values along the concentric grid
        rings.
    grid_interval_ratio : float or None, optional
        Fractional ring spacing in ``(0.05, 1.0]`` used to derive the ring
        count when neither ``n_rings`` nor ``grid_rings`` is given.
    start_angle_deg : float, default 90.0
        Angle in degrees for the first spoke (``90.0`` places it at 12 o'clock).
    fontsize : float, default 8.2
        Font size in points for spoke and ring labels.
    legend : bool, str, or None, optional
        If truthy (or a location string like ``'ur'``), attach a series legend.

    Returns
    -------
    Axes
        The target axes containing the rendered radar chart.

    Examples
    --------
    >>> import plotato as plt
    >>> axes_names = ["SNR", "Resolution", "Linearity", "Stability", "Dynamic Range"]
    >>> sensors = {
    ...     "Cryo Detector": [0.94, 0.88, 0.85, 0.91, 0.89],
    ...     "CMOS Array": [0.76, 0.95, 0.90, 0.82, 0.78],
    ... }
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
    >>> plt.extra_plots.radar(
    ...     ax, sensors, labels=axes_names, vmax=1.0, circular=True, legend="ur"
    ... )
    >>> ax.format(title="Detector Performance Comparison")
    >>> fig.save("radar_detector_profile.svg")
    """
    if isinstance(values, Mapping):
        if series_labels is None:
            series_labels = [str(k) for k in values.keys()]
        mat = np.asarray([list(v) for v in values.values()], dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
        mat = arr[None, :] if arr.ndim == 1 else arr
    if mat.ndim != 2:
        raise ValueError(f"radar() expects 1D/2D values or dict, got {mat.ndim}D")
    n_series, n_vars = mat.shape
    if n_vars < 3:
        raise ValueError("radar() requires at least 3 variables")

    eff_alpha = float(alpha) if alpha is not None else float(fill_alpha)
    if n_rings is not None:
        eff_rings = max(1, int(n_rings))
    elif grid_rings is not None:
        eff_rings = max(1, int(grid_rings))
    elif grid_interval_ratio is not None:
        ratio = max(0.05, min(1.0, float(grid_interval_ratio)))
        eff_rings = max(1, int(round(1.0 / ratio)))
    else:
        eff_rings = 4

    eff_show_ring_labels = (
        bool(show_grid_label) if show_grid_label is not None else bool(show_ring_labels)
    )
    if r_lim is not None:
        eff_r_lim: tuple[float, float] | None = (float(r_lim[0]), float(r_lim[1]))
    elif vmax is not None:
        eff_r_lim = (0.0, float(vmax))
    else:
        eff_r_lim = None

    ax_labels = (
        [str(l) for l in labels]
        if labels is not None
        else [f"V{i}" for i in range(n_vars)]
    )
    s_labels = [str(s) for s in series_labels] if series_labels is not None else None
    resolved_colors = (
        _pick_colors(n_series, colors=colors) if colors is not None else None
    )

    ax._handle.add_radar(
        ax._id,
        ax_labels,
        np.ascontiguousarray(mat, dtype=np.float64),
        series_labels=s_labels,
        n_rings=eff_rings,
        circular=bool(circular),
        r_lim=eff_r_lim,
        fill=bool(fill),
        fill_alpha=eff_alpha,
        linewidth=float(linewidth),
        marker=str(marker),
        markersize=float(markersize),
        start_angle_deg=float(start_angle_deg),
        show_labels=bool(show_labels),
        show_ring_labels=eff_show_ring_labels,
        fontsize=float(fontsize),
        bg_color=bg_color,
        colors=resolved_colors,
    )

    if legend:
        loc = legend if isinstance(legend, str) else "ur"
        ax.legend(loc=loc)
    return ax


spider = radar


chord_diagram = chord


def _parse_graph_input(
    edges_or_adj: Any,
    nodes: Sequence[Any] | None,
    directed: bool,
    edges_override: Sequence[Any] | None = None,
) -> tuple[list[Any], list[tuple[int, int, float]], bool, Any]:
    if isinstance(edges_or_adj, (str, bytes)):
        raise TypeError(f"Unsupported graph input type: {type(edges_or_adj).__name__}")

    explicit_nodes = nodes is not None

    def _collect_edges(
        raw_iter: Any,
        node_list: list[Any],
        idx_map: dict[Any, int],
        restrict: bool,
    ) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        for e in raw_iter:
            if (
                isinstance(e, (str, bytes))
                or not isinstance(e, (Sequence, np.ndarray))
                or len(e) < 2
            ):
                raise TypeError(f"Edge must be a 2+ element sequence, got {e!r}")
            u, v = e[0], e[1]
            if restrict:
                if u not in idx_map or v not in idx_map:
                    continue
            else:
                if u not in idx_map:
                    idx_map[u] = len(node_list)
                    node_list.append(u)
                if v not in idx_map:
                    idx_map[v] = len(node_list)
                    node_list.append(v)
            w = 1.0
            if len(e) >= 3:
                if isinstance(e[2], Mapping):
                    w = float(e[2].get("weight", 1.0))
                else:
                    w = float(e[2])
            out.append((idx_map[u], idx_map[v], w))
        return out

    # 1. Duck-typed NetworkX graph
    if callable(getattr(edges_or_adj, "nodes", None)) and callable(
        getattr(edges_or_adj, "edges", None)
    ):
        nx_nodes = list(edges_or_adj.nodes())
        node_list = list(nodes) if explicit_nodes else nx_nodes
        idx_map = {nd: i for i, nd in enumerate(node_list)}
        is_dir = bool(directed) or (
            callable(getattr(edges_or_adj, "is_directed", None))
            and bool(edges_or_adj.is_directed())
        )
        if edges_override is not None:
            raw_edges = list(edges_override)
        else:
            try:
                raw_edges = list(edges_or_adj.edges(data=True))
            except TypeError:
                raw_edges = list(edges_or_adj.edges())
        edges = _collect_edges(
            raw_edges,
            node_list,
            idx_map,
            explicit_nodes or (edges_override is not None),
        )
        return node_list, edges, is_dir, edges_or_adj

    # 2. 2D adjacency matrix (NumPy 2D or square list-of-lists)
    is_adj = False
    if isinstance(edges_or_adj, np.ndarray) and edges_or_adj.ndim == 2:
        if edges_or_adj.shape[0] == edges_or_adj.shape[1]:
            adj = np.asarray(edges_or_adj, dtype=np.float64)
            is_adj = True
        elif edges_or_adj.shape[1] in (2, 3):
            # 2D edge list array of shape (m, 2) or (m, 3)
            node_list = list(nodes) if explicit_nodes else []
            idx_map = {nd: i for i, nd in enumerate(node_list)}
            src_edges = edges_override if edges_override is not None else edges_or_adj
            edges = _collect_edges(src_edges, node_list, idx_map, explicit_nodes)
            return node_list, edges, bool(directed), None
        else:
            raise ValueError(
                f"Adjacency matrix must be square or (M, 2/3) edge list, got shape {edges_or_adj.shape}"
            )
    elif (
        isinstance(edges_or_adj, Sequence)
        and len(edges_or_adj) > 0
        and all(
            isinstance(row, (list, np.ndarray))
            and len(row) == len(edges_or_adj)
            and all(isinstance(v, (int, float, np.number, bool)) for v in row)
            for row in edges_or_adj
        )
    ):
        adj = np.asarray(edges_or_adj, dtype=np.float64)
        is_adj = True

    if is_adj:
        if adj.shape[0] != adj.shape[1]:
            raise ValueError(f"Adjacency matrix must be square, got shape {adj.shape}")
        n = adj.shape[0]
        node_list = list(nodes) if explicit_nodes else list(range(n))
        if len(node_list) != n:
            raise ValueError(f"nodes length ({len(node_list)}) != adjacency size ({n})")
        is_dir = bool(directed)
        if edges_override is not None:
            idx_map = {nd: i for i, nd in enumerate(node_list)}
            edges = _collect_edges(edges_override, node_list, idx_map, True)
        else:
            edges = []
            for i in range(n):
                j_start = 0 if is_dir else i
                for j in range(j_start, n):
                    w = float(adj[i, j])
                    if math.isfinite(w) and w != 0.0:
                        edges.append((i, j, w))
        return node_list, edges, is_dir, None

    # 3. Edge list [(u, v), (u, v, w), ...]
    if not isinstance(edges_or_adj, Sequence) and not hasattr(edges_or_adj, "__iter__"):
        raise TypeError(f"Unsupported graph input type: {type(edges_or_adj).__name__}")

    node_list = list(nodes) if explicit_nodes else []
    idx_map = {nd: i for i, nd in enumerate(node_list)}
    src_edges = edges_override if edges_override is not None else edges_or_adj
    edges = _collect_edges(src_edges, node_list, idx_map, explicit_nodes)
    return node_list, edges, bool(directed), None


def _rescale_graph_coords(
    coords: np.ndarray, lo: float = 0.05, hi: float = 0.95
) -> np.ndarray:
    if coords.shape[0] == 0:
        return coords
    if coords.shape[0] == 1:
        return np.full((1, 2), 0.5 * (lo + hi), dtype=np.float64)
    c = coords.astype(np.float64, copy=True)
    mins = np.min(c, axis=0)
    maxs = np.max(c, axis=0)
    spans = maxs - mins
    for ax_i in range(2):
        if spans[ax_i] > 1e-12:
            c[:, ax_i] = lo + (c[:, ax_i] - mins[ax_i]) / spans[ax_i] * (hi - lo)
        else:
            c[:, ax_i] = 0.5 * (lo + hi)
    return c


def _compute_graph_layout(
    n: int,
    edges: list[tuple[int, int, float]],
    layout: Any,
    seed: int,
    *,
    node_list: Sequence[Any] | None = None,
    nx_graph: Any = None,
    layout_kw: Mapping[str, Any] | None = None,
) -> np.ndarray:
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)

    lkw = dict(layout_kw) if layout_kw is not None else {}
    nodes_seq = list(node_list) if node_list is not None else list(range(n))

    # Mapping of node -> (x, y)
    if isinstance(layout, Mapping):
        return np.array(
            [[float(layout[nd][0]), float(layout[nd][1])] for nd in nodes_seq],
            dtype=np.float64,
        )

    # Try NetworkX layout if callable or named layout when nx is available
    def _build_nx_graph() -> Any:
        if nx_graph is not None and len(nx_graph) == n:
            return nx_graph
        import networkx as nx

        g_tmp = nx.DiGraph() if False else nx.Graph()
        g_tmp.add_nodes_from(nodes_seq)
        for u_i, v_i, w_i in edges:
            g_tmp.add_edge(nodes_seq[u_i], nodes_seq[v_i], weight=w_i)
        return g_tmp

    def _call_nx_layout(fn: Any, g_obj: Any) -> np.ndarray:
        sig = inspect.signature(fn)
        accepted = {
            k: v
            for k, v in lkw.items()
            if k in sig.parameters
            or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        }
        if "seed" not in accepted and "seed" in sig.parameters and seed is not None:
            accepted["seed"] = seed
        pos_map = fn(g_obj, **accepted)
        return np.array(
            [[float(pos_map[nd][0]), float(pos_map[nd][1])] for nd in nodes_seq],
            dtype=np.float64,
        )

    if callable(layout):
        g_obj = _build_nx_graph()
        return _call_nx_layout(layout, g_obj)

    if n == 1:
        return np.zeros((1, 2), dtype=np.float64)

    raw_kind = "spring" if layout is None else str(layout).strip().lower()
    kind = raw_kind[:-7] if raw_kind.endswith("_layout") else raw_kind

    if kind in (
        "arf",
        "forceatlas2",
        "random",
        "kamada_kawai",
        "shell",
        "spiral",
        "planar",
        "spring",
        "circular",
        "spectral",
    ):
        try:
            import networkx as nx

            fn_name = f"{kind}_layout"
            if hasattr(nx, fn_name):
                g_obj = _build_nx_graph()
                return _call_nx_layout(getattr(nx, fn_name), g_obj)
        except Exception:
            pass

    eff_seed = int(lkw.get("seed", seed))

    if kind == "random":
        rng = np.random.default_rng(eff_seed)
        return rng.uniform(-0.85, 0.85, size=(n, 2))

    if kind == "circular":
        angles = np.linspace(
            0.5 * math.pi, 0.5 * math.pi - 2.0 * math.pi, n, endpoint=False
        )
        return np.column_stack([0.85 * np.cos(angles), 0.85 * np.sin(angles)])

    if kind == "grid":
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / cols))
        coords = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            r, c = divmod(i, cols)
            coords[i, 0] = float(c)
            coords[i, 1] = float(rows - 1 - r)
        return _normalize_positions(coords, 0.82)

    if kind == "spectral":
        adj = np.zeros((n, n), dtype=np.float64)
        for u, v, w in edges:
            if u != v:
                aw = abs(float(w))
                adj[u, v] += aw
                adj[v, u] += aw
        deg = np.sum(adj, axis=1)
        lap = np.diag(deg) - adj
        _, eigvecs = np.linalg.eigh(lap)
        if n == 2:
            coords = np.array([[-0.75, 0.0], [0.75, 0.0]], dtype=np.float64)
        else:
            coords = np.column_stack([eigvecs[:, 1], eigvecs[:, 2]])
        return _normalize_positions(coords, 0.85)

    if kind in ("spring", "arf", "forceatlas2"):
        rng = np.random.default_rng(eff_seed)
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        coords = np.column_stack([np.cos(angles), np.sin(angles)]) * 0.6 + rng.normal(
            0.0, 0.08, size=(n, 2)
        )
        k = math.sqrt(4.0 / float(n))
        k2 = k * k
        iters = 100 if n <= 60 else 60
        mean_w = float(np.mean([abs(w) for _, _, w in edges])) if edges else 1.0
        mean_w = max(1e-6, mean_w)

        for it in range(iters):
            temp = 0.25 * (1.0 - float(it) / float(iters))
            disp = np.zeros_like(coords)

            diff = coords[:, None, :] - coords[None, :, :]
            dist2 = np.sum(diff * diff, axis=2) + 1e-6
            np.fill_diagonal(dist2, np.inf)
            dist = np.sqrt(dist2)
            rep_mag = k2 / dist2
            disp += np.sum(diff * (rep_mag / dist)[:, :, None], axis=1)

            for u, v, w in edges:
                if u == v:
                    continue
                delta = coords[u] - coords[v]
                d = math.hypot(float(delta[0]), float(delta[1])) + 1e-6
                att = (d * d / k) * (abs(float(w)) / mean_w)
                step_vec = (delta / d) * att
                disp[u] -= step_vec
                disp[v] += step_vec

            dlen = np.hypot(disp[:, 0], disp[:, 1])
            scale = np.minimum(dlen, temp) / np.maximum(dlen, 1e-9)
            coords += disp * scale[:, None]

        return _normalize_positions(coords, 0.85)

    raise ValueError(
        f"Unknown graph layout {layout!r}; expected 'spring', 'circular', 'grid', 'spectral', 'random', 'arf', or 'forceatlas2'"
    )


def graph(
    ax: Any,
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
    rescale: bool = True,
) -> tuple[_GraphOffsetProxy, _GraphOffsetProxy, dict[Any, Any] | bool]:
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
    rescale : bool, default True
        If ``True``, normalize computed node positions into ``[0.05, 0.95]``
        and apply clean ``[-0.05, 1.05]`` square framing.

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

    if rescale:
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

    labels_out: dict[Any, Any] | bool = False
    if show_lbl:
        lbl_dict: dict[Any, Any] = {}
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

    if rescale:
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


def _parse_dict_tree(obj: Mapping[str, Any]) -> _TreeNode:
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
    ax: Any,
    tree: Any,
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
