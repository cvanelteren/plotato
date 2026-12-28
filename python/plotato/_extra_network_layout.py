"""Graph input parsing and layout computation helpers for Plotato."""

from __future__ import annotations

import logging

import inspect
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from ._extra_helpers import _normalize_positions

_LOGGER = logging.getLogger("plotato")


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
        node_list: list[object],
        idx_map: dict[object, int],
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
            nl_obj: list[object] = list(node_list)
            idx_map: dict[object, int] = {nd: i for i, nd in enumerate(nl_obj)}
            edges = _collect_edges(edges_override, nl_obj, idx_map, True)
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
    layout: object,
    seed: int,
    *,
    node_list: Sequence[object] | None = None,
    nx_graph: object = None,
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
        if (
            nx_graph is not None
            and hasattr(nx_graph, "__len__")
            and len(cast(Any, nx_graph)) == n
        ):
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
        except ImportError:
            nx = None
        if nx is not None:
            fn_name = f"{kind}_layout"
            if hasattr(nx, fn_name):
                try:
                    g_obj = _build_nx_graph()
                    return _call_nx_layout(getattr(nx, fn_name), g_obj)
                except (
                    nx.NetworkXException,
                    AttributeError,
                    ImportError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as _exc:
                    _LOGGER.debug(
                        "_extra_network_layout._compute_graph_layout: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )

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
