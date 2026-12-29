"""Wave 1 behavioral tests for network layouts, stairs/ecdf/triplot, step/fill_betweenx, and vlines/lollipop."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._extra_network_layout import (
    _compute_graph_layout,
    _parse_graph_input,
    _rescale_graph_coords,
)
from plotato._extra_primitives_stairs import _delaunay_2d, ecdf, stairs, triplot
from plotato._extra_stats_step import fill_betweenx, hlines, step, stepx
from plotato._extra_stats_vlines import lollipop, vlines


class TestNetworkLayout:
    def test_parse_graph_input_all_forms_and_errors(self) -> None:
        # 1. NetworkX directed graph with weights and explicit nodes / edges_override
        g = nx.DiGraph()
        g.add_edge("a", "b", weight=2.5)
        g.add_edge("b", "c", weight=1.0)
        nodes, edges, is_dir, raw = _parse_graph_input(g, None, False)
        assert (
            nodes == ["a", "b", "c"] and len(edges) == 2 and is_dir is True and raw is g
        )
        nodes_sub, edges_sub, _, _ = _parse_graph_input(
            g, ["a", "b"], False, edges_override=[("a", "b", 3.0), ("b", "c", 1.0)]
        )
        assert nodes_sub == ["a", "b"] and edges_sub == [(0, 1, 3.0)]

        # 2. Square NumPy adjacency matrix & square list-of-lists & (M, 2)/(M, 3) edge array
        adj = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 2.0, 0.0]])
        n_a, e_a, _, _ = _parse_graph_input(adj, ["x", "y", "z"], False)
        assert n_a == ["x", "y", "z"] and len(e_a) == 2
        n_al, e_al, _, _ = _parse_graph_input([[0, 1], [1, 0]], None, True)
        assert n_al == [0, 1] and len(e_al) == 2
        edge_arr = np.array([[0, 1, 2], [1, 2, 3], [2, 0, 1], [0, 2, 4]])
        n_ea, e_ea, _, _ = _parse_graph_input(edge_arr, None, False)
        assert len(n_ea) == 3 and len(e_ea) == 4

        # 3. Plain edge list
        n_el, e_el, _, _ = _parse_graph_input(
            [("u", "v", {"weight": 4.0}), ("v", "w")], None, False
        )
        assert n_el == ["u", "v", "w"] and e_el[0][2] == 4.0

        # Errors
        with pytest.raises(TypeError):
            _parse_graph_input("not_a_graph", None, False)
        with pytest.raises(TypeError):
            _parse_graph_input(12345, None, False)
        with pytest.raises(TypeError):
            _parse_graph_input(["ab"], None, False)
        with pytest.raises(ValueError):
            _parse_graph_input(np.ones((2, 4)), None, False)
        with pytest.raises(ValueError):
            _parse_graph_input(adj, ["only_one"], False)

    def test_rescale_and_compute_graph_layouts(self) -> None:
        assert _rescale_graph_coords(np.empty((0, 2))).shape == (0, 2)
        assert np.allclose(_rescale_graph_coords(np.array([[3.0, 4.0]])), [[0.5, 0.5]])
        res = _rescale_graph_coords(np.array([[1.0, 2.0], [1.0, 4.0]]))
        assert res[0, 0] == pytest.approx(0.5) and res[0, 1] == pytest.approx(0.05)

        edges = [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.5), (3, 0, 1.0)]
        assert _compute_graph_layout(0, [], "spring", 1).shape == (0, 2)
        assert _compute_graph_layout(1, [], "spring", 1).shape == (1, 2)

        # Explicit dict layout and callable layout
        pos_dict = {i: (float(i), float(i * 2)) for i in range(4)}
        c_dict = _compute_graph_layout(4, edges, pos_dict, 1)
        assert c_dict[2, 1] == pytest.approx(4.0)
        c_call = _compute_graph_layout(
            4, edges, lambda g, seed=0: {nd: (float(nd), 0.0) for nd in g.nodes()}, 7
        )
        assert c_call.shape == (4, 2)

        # Built-in named layouts (including grid, circular, spectral, spring, random, spiral)
        for kind in ("grid", "circular", "spectral", "spring", "random", "spiral"):
            coords = _compute_graph_layout(4, edges, kind, 42)
            assert coords.shape == (4, 2) and np.all(np.isfinite(coords))

        # Force fallback path (monkeypatching networkx unavailable) to verify pure-NumPy spring/spectral/circular/random
        import sys
        from unittest.mock import patch

        with patch.dict(sys.modules, {"networkx": None}):
            for kind in ("random", "circular", "spectral", "spring"):
                c_np = _compute_graph_layout(4, edges, kind, 42)
                assert c_np.shape == (4, 2) and np.all(np.isfinite(c_np))
            assert _compute_graph_layout(2, [(0, 1, 1.0)], "spectral", 1).shape == (
                2,
                2,
            )

        with pytest.raises(ValueError, match="Unknown graph layout"):
            _compute_graph_layout(4, edges, "nonexistent_layout_xyz", 1)


class TestStairsEcdfTriplot:
    def test_stairs_ecdf_and_triplot_variants(self) -> None:
        fig, ax = plt.subplots()
        # stairs: empty, filled with edgecolor + label, filled without edgecolor + label, horizontal, baseline=None, NaN gap
        assert stairs(ax, []) is ax
        stairs(
            ax,
            [1.0, 3.0, np.nan, 2.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
            fill=True,
            edgecolor="#111111",
            label="filled_ec",
        )
        stairs(ax, [2.0, 1.5], fill=True, label="filled_no_ec", lw=1.2)
        stairs(
            ax, [1.0, 2.0, 1.5], orientation="horizontal", baseline=None, label="horiz"
        )
        stairs(ax, [1.0, 2.0], baseline=[0.2, 0.4], color="#2563eb")
        with pytest.raises(ValueError):
            stairs(ax, [1.0, 2.0], [0.0, 1.0])

        # ecdf: empty, standard, complementary
        assert ecdf(ax, [np.nan]) is ax
        ecdf(ax, [1.0, 2.0, 2.0, 4.0, 5.0], label="cdf", lw=1.6)
        ecdf(ax, [1.0, 2.0, 4.0], complementary=True, label="ccdf")

        # _delaunay_2d & triplot: <3 pts, degenerate pts, auto Delaunay with duplicate/NaN, explicit triangles, error
        assert _delaunay_2d(np.array([0.0, 1.0]), np.array([0.0, 1.0])).shape == (0, 3)
        assert _delaunay_2d(
            np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0])
        ).shape == (0, 3)
        xs = np.array([0.0, 1.0, 1.0, 0.0, 0.5, 0.5, np.nan])
        ys = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.2])
        triplot(ax, xs, ys, color="#1d4ed8", label="auto_tri")
        triplot(
            ax, [0.0, 1.0, 0.5], [0.0, 0.0, 1.0], triangles=[[0, 1, 2]], color="#dc2626"
        )
        assert triplot(ax, [0.0, 1.0], [0.0, 1.0]) is ax
        with pytest.raises(ValueError):
            triplot(ax, [0.0, 1.0], [0.0])

        assert "<svg" in fig.to_svg()


class TestStepFillBetweenxVlinesLollipop:
    def test_step_stepx_fill_betweenx_hlines_vlines_and_lollipop(self) -> None:
        fig, ax = plt.subplots()

        # step & stepx: y=None, NaN gaps, pre/mid/post, empty, errors
        assert step(ax, []) is ax
        assert stepx(ax, []) is ax
        step(ax, [1.0, 2.0, np.nan, 3.0], where="post", label="s1")
        step(ax, [0.0, 1.0, 2.0], [1.0, 3.0, 2.0], where="mid")
        stepx(ax, [1.0, 2.0, 3.0], where="pre", label="sx1")
        stepx(ax, [0.0, 1.0, 2.0], [2.0, 1.0, 3.0], where="post")
        with pytest.raises(ValueError):
            step(ax, [0.0, 1.0], [0.0])
        with pytest.raises(ValueError):
            stepx(ax, [0.0, 1.0], [0.0])

        # fill_betweenx: step pre/post/mid/none/invalid, where mask, negpos, edgecolor + label
        y = np.array([0.0, 1.0, 2.0, 3.0])
        fill_betweenx(ax, [], 0.0, 1.0)
        fill_betweenx(
            ax,
            y,
            [1.0, -1.0, 2.0, -0.5],
            0.0,
            negpos=True,
            edgecolor="#111111",
            label="np_fb",
        )
        fill_betweenx(
            ax,
            y,
            [0.5, 1.5, 1.0, 2.0],
            0.0,
            step="pre",
            where=[True, True, True, True],
            label="pre_fb",
        )
        fill_betweenx(ax, y, [0.5, 1.5, 1.0, 2.0], 0.0, step="post")
        fill_betweenx(ax, y, [0.5, 1.5, 1.0, 2.0], 0.0, step="mid")
        fill_betweenx(
            ax,
            y,
            [0.5, 1.5, 1.0, 2.0],
            0.0,
            step="none",
            where=[True, True, False, True],
        )
        with pytest.raises(ValueError):
            fill_betweenx(ax, y, 1.0, 0.0, step="diagonal")

        # hlines & vlines: negpos, color sequences, linestyle sequences, where, zorder, clip_on, NaNs
        hlines(ax, [], 0.0, 1.0)
        hlines(
            ax,
            [0.0, 1.0, 2.0],
            [0.0, 2.0, np.nan],
            [2.0, 0.0, 1.0],
            negpos=True,
            ls=["-", "--"],
            zorder=3,
            clip_on=True,
            label="hl",
        )
        hlines(
            ax, [0.5, 1.5], 0.0, 1.0, colors=["#ff0000", "#0000ff"], where=[True, False]
        )

        vlines(ax, [], 0.0, 1.0)
        vlines(ax, [-1.0, 1.0], 0.0, 0.0, negpos=True)
        vlines(
            ax,
            [0.0, 1.0, 2.0],
            [0.0, 2.0, np.nan],
            [2.0, 0.0, 1.0],
            negpos=True,
            ls=["-", ":"],
            zorder=3,
            clip_on=False,
            label="vl",
        )
        vlines(
            ax, [0.5, 1.5], 0.0, 1.0, colors=["#16a34a", "#2563eb"], where=[True, False]
        )

        # lollipop: 1D, 2D array, pandas Series, pandas DataFrame, categorical x, horizontal, baseline!=0, errors
        lollipop(ax, [1.0, 2.0, 1.5], baseline=0.5, ec="#111111")
        lollipop(
            ax,
            ["A", "B", "C"],
            [1.0, 2.5, 1.8],
            horizontal=True,
            stemwidth=1.4,
            ls="--",
        )
        s = pd.Series([1.0, 3.0], index=pd.Index(["S1", "S2"], name="Group"))
        lollipop(ax, s, horizontal=False)
        df = pd.DataFrame(
            {"M1": [1.0, 2.0], "M2": [1.5, 2.5]},
            index=pd.Index(["R1", "R2"], name="Row"),
        )
        lollipop(ax, df, color=["#2563eb", "#dc2626"], horizontal=True)
        lollipop(ax, ["X", "Y"], df, horizontal=False)
        lollipop(ax, np.array([[1.0, 2.0], [3.0, 4.0]]))
        with pytest.raises(ValueError):
            lollipop(ax, [0.0, 1.0], [1.0])
        with pytest.raises(ValueError):
            lollipop(ax, [0.0], np.ones((2, 2)))

        assert "<svg" in fig.to_svg()
