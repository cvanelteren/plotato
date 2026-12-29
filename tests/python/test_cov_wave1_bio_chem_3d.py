"""Wave 1 behavioral tests for bio clustermap tracks, chem energy normalization, and 3D layers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import plotato as plt
from plotato._layers3d import (
    _as_c_f32,
    _as_c_u32,
    _encode_layer_color,
    _normalize_extent6,
    _normalize_wireframe,
    _serialize_color_norm,
)
from plotato.bio._clustermap_tracks import (
    _coerce_rgb_tuple_to_hex,
    _coerce_single_color_track,
    _normalize_signed_zero_text,
    _parse_color_tracks,
    _parse_ratio_pair,
    _render_color_tracks,
    _resolve_ticks,
    _try_parse_color,
)
from plotato.chem._energy_normalize import (
    EnergyBracket,
    EnergyPathway,
    EnergyState,
    _coerce_float,
    _is_columnar_mapping,
    _is_single_color_spec,
    _is_state_tuple,
    _normalize_state,
    _normalize_table,
)
from plotato.colors import Colormap


class TestBioClustermapTracks:
    def test_color_track_parsing_rendering_ratios_and_ticks(self) -> None:
        # RGB tuple coercion (0..1, 0..255, alpha, invalid)
        assert _coerce_rgb_tuple_to_hex((1.0, 0.0, 0.0)) == "#ff0000"
        assert _coerce_rgb_tuple_to_hex((255, 0, 128, 128)) == "#ff008080"
        assert _coerce_rgb_tuple_to_hex((300, 0, 0)) is None
        assert _coerce_rgb_tuple_to_hex((-1, 0, 0)) is None
        assert _coerce_rgb_tuple_to_hex("red") is None

        assert _try_parse_color(None) is not None
        assert _try_parse_color("#112233") == "#112233"
        assert _try_parse_color("not_a_real_color_xyz") is None

        # Explicit colors vs categorical auto-palette track + mismatch error
        t_col = _coerce_single_color_track(
            ["#ff0000", "#00ff00", "#0000ff"], 3, "rgb", "row_colors"
        )
        assert t_col.palette is None and len(t_col.colors) == 3
        t_cat = _coerce_single_color_track(["A", "B", None], 3, "grp", "row_colors")
        assert t_cat.palette is not None and "A" in t_cat.palette
        with pytest.raises(ValueError, match="length"):
            _coerce_single_color_track(["#ff0000"], 3, "bad", "row_colors")

        # _parse_color_tracks across DataFrame (reindexed), Series, Mapping, 1D/2D ndarray, list of lists, labels, errors
        df = pd.DataFrame(
            {"T1": ["A", "B", "A"], "T2": ["#ff0000", "#00ff00", "#0000ff"]},
            index=["r2", "r0", "r1"],
        )
        tracks_df = _parse_color_tracks(
            df, 3, ["r0", "r1", "r2"], ["L1", "L2"], "row_colors"
        )
        assert len(tracks_df) == 2 and tracks_df[0].name == "L1"
        assert tracks_df[1].colors[0] == "#00ff00"  # reindexed to r0

        tracks_ser = _parse_color_tracks(
            pd.Series(["X", "Y", "X"], name="S"), 3, None, None, "row_colors"
        )
        assert len(tracks_ser) == 1 and tracks_ser[0].name == "S"
        tracks_map = _parse_color_tracks(
            {"M": ["a", "b", "c"]}, 3, None, None, "col_colors"
        )
        assert len(tracks_map) == 1 and tracks_map[0].name == "M"
        tracks_1d = _parse_color_tracks(
            np.array(["a", "b", "c"]), 3, None, None, "row_colors"
        )
        assert len(tracks_1d) == 1
        tracks_rgb2d = _parse_color_tracks(
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            3,
            None,
            None,
            "row_colors",
        )
        assert len(tracks_rgb2d) == 1
        tracks_2d_col = _parse_color_tracks(
            np.array([["a", "x"], ["b", "y"], ["c", "z"]]), 3, None, None, "row_colors"
        )
        assert len(tracks_2d_col) == 2
        tracks_2d_row = _parse_color_tracks(
            np.array([["a", "b", "c"], ["x", "y", "z"]]), 3, None, None, "row_colors"
        )
        assert len(tracks_2d_row) == 2
        tracks_seq = _parse_color_tracks(
            [["a", "b", "c"], ["x", "y", "z"]], 3, None, None, "row_colors"
        )
        assert len(tracks_seq) == 2
        assert _parse_color_tracks([], 3, None, None, "row_colors") == []

        with pytest.raises(ValueError):
            _parse_color_tracks(np.zeros((2, 2)), 3, None, None, "row_colors")
        with pytest.raises(ValueError):
            _parse_color_tracks(np.zeros((2, 2, 2)), 3, None, None, "row_colors")
        with pytest.raises(TypeError):
            _parse_color_tracks(12345, 3, None, None, "row_colors")
        with pytest.raises(ValueError):
            _parse_color_tracks(["a", "b", "c"], 3, None, ["L1", "L2"], "row_colors")

        # Render row and col tracks onto real axes
        fig, (ax_r, ax_c) = plt.subplots(ncols=2)
        p_r = _render_color_tracks(
            ax_r, tracks_df, [2, 0, 1], 3, "#ffffff", is_row=True
        )
        p_c = _render_color_tracks(ax_c, tracks_df, [0, 1, 2], 3, "none", is_row=False)
        assert "L1" in p_r and "L1" in p_c and "<svg" in fig.to_svg()

        # Ratios, ticks, signed-zero normalization
        assert _parse_ratio_pair(0.2, "r") == (0.2, 0.2)
        assert _parse_ratio_pair((0.1, 0.3), "r") == (0.1, 0.3)
        with pytest.raises(ValueError):
            _parse_ratio_pair((0.1, 0.2, 0.3), "r")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _parse_ratio_pair(-0.1, "r")

        lbls = [f"g{i}" for i in range(50)]
        order50 = list(range(50))
        assert _resolve_ticks(False, lbls[:3], [0, 1, 2], "x") == ([], [])
        assert _resolve_ticks(["a", "b", "c"], lbls[:3], [2, 0, 1], "x") == (
            [0, 1, 2],
            ["c", "a", "b"],
        )
        assert _resolve_ticks(True, lbls[:3], [0, 1, 2], "x")[1] == ["g0", "g1", "g2"]
        assert _resolve_ticks(2, lbls[:4], [0, 1, 2, 3], "x") == ([0, 2], ["g0", "g2"])
        assert len(_resolve_ticks("auto", lbls, order50, "x")[0]) < 50
        with pytest.raises(ValueError):
            _resolve_ticks(["a"], lbls[:3], [0, 1, 2], "x")
        with pytest.raises(ValueError):
            _resolve_ticks(0, lbls[:3], [0, 1, 2], "x")
        with pytest.raises(ValueError):
            _resolve_ticks("invalid", lbls[:3], [0, 1, 2], "x")  # type: ignore[arg-type]

        assert _normalize_signed_zero_text("-0.00") == "0.00"
        assert _normalize_signed_zero_text("\u22120.0%") == "0.0%"
        assert _normalize_signed_zero_text("-1.5") == "-1.5"


class TestChemEnergyNormalizeAndLayers3D:
    def test_energy_normalize_all_inputs(self) -> None:
        assert _is_single_color_spec("#ff0000") is True
        assert _is_single_color_spec(np.array([0.1, 0.2, 0.3])) is True
        assert _is_single_color_spec((0.1, 0.2, 0.3, 0.4)) is True
        assert _is_single_color_spec(["#ff0000", "#00ff00"]) is False
        assert np.isnan(_coerce_float(None))
        with pytest.raises(TypeError):
            _coerce_float(True)

        # EnergyState, dict, 2/3/4-tuples, scalar, errors
        st1 = _normalize_state(
            EnergyState(
                "TS1",
                18.5,
                position=1.5,
                color="#dc2626",
                sublabel="barrier",
                is_transition_state=True,
            )
        )
        assert (
            st1["label"] == "TS1"
            and st1["is_transition_state"] is True
            and st1["position"] == 1.5
        )
        st2 = _normalize_state(
            {
                "name": "Int",
                "dg": 4.0,
                "energy": 4.0,
                "x": 2.0,
                "ts": False,
                "sublabel": "min",
                "color": "#2563eb",
            }
        )
        assert st2["label"] == "Int" and st2["position"] == 2.0
        assert _normalize_state(("SM", 0.0, True))["is_transition_state"] is True
        assert _normalize_state(("P", -5.0, 3.0))["position"] == 3.0
        assert _normalize_state(("TS2", 12.0, True, 2.5))["position"] == 2.5
        assert _normalize_state(2.5) == {"label": "", "energy": 2.5}
        assert _is_state_tuple(("SM", 0.0)) is True
        assert _is_state_tuple(np.array(["SM", 0.0], dtype=object)) is True
        with pytest.raises(ValueError):
            _normalize_state({"label": "MissingEnergy"})
        with pytest.raises(TypeError):
            _normalize_state(object())

        # Columnar mapping, DataFrame, PyArrow Table, DuckDB relation
        col_map = {
            "label": ["SM", "TS", "P"],
            "energy": [0.0, 15.0, -4.0],
            "pathway": ["Cat", "Cat", "Cat"],
        }
        assert _is_columnar_mapping(col_map) is True
        pws_map = _normalize_table(col_map)
        assert len(pws_map) == 1 and len(pws_map[0]["states"]) == 3

        tbl = pa.table(
            {
                "label": ["SM", "TS", "P"],
                "energy": [0.0, 12.0, -3.0],
                "ts": [False, True, False],
            }
        )
        pws_pa = _normalize_table(tbl, default_name="ArrowPath")
        assert (
            pws_pa[0]["name"] == "ArrowPath"
            and pws_pa[0]["states"][1]["is_transition_state"] is True
        )

        with pytest.raises(ValueError, match="energy column"):
            _normalize_table({"foo": [1.0, 2.0]})

        # Dataclasses instantiation sanity
        ep = EnergyPathway(states=[EnergyState("A", 0.0)], name="Main", color="#111111")
        eb = EnergyBracket(from_state="A", to_state=0, label="dG")
        assert ep.name == "Main" and eb.label == "dG"

    def test_energy_normalize_duckdb_relation(self) -> None:
        duckdb = pytest.importorskip("duckdb")
        rel = duckdb.sql(
            "SELECT 'SM' AS label, 0.0 AS energy UNION ALL SELECT 'P', -5.0"
        )
        pws_db = _normalize_table(rel)
        assert len(pws_db) == 1 and len(pws_db[0]["states"]) == 2
        assert pws_db[0]["states"][0]["label"] == "SM"
        assert pws_db[0]["states"][1]["energy"] == pytest.approx(-5.0)

    def test_layers3d_helpers_and_axes_methods(self) -> None:
        # Low-level validators
        with pytest.raises(ValueError):
            _as_c_f32([1.0, 2.0], "p", expected_ndim=2)
        with pytest.raises(ValueError):
            _as_c_f32(np.empty((0, 3)), "p", expected_ndim=2)
        with pytest.raises(ValueError):
            _as_c_u32([1, 2], "idx", expected_ndim=2)
        with pytest.raises(ValueError):
            _as_c_u32(np.empty((0, 3), dtype=np.int32), "idx", expected_ndim=2)
        with pytest.raises(ValueError):
            _as_c_u32(np.array([[0.0, 1.0, 2.0]]), "idx", expected_ndim=2)
        with pytest.raises(ValueError):
            _as_c_u32(np.array([[-1, 1, 2]]), "idx", expected_ndim=2)

        assert _serialize_color_norm(None) == "Linear"
        assert _serialize_color_norm("log") == "Log"
        assert _serialize_color_norm({"kind": "linear"}) == {"kind": "linear"}
        with pytest.raises(ValueError):
            _serialize_color_norm("unknown_norm")
        with pytest.raises(ValueError):
            _serialize_color_norm(12345)

        assert _normalize_extent6(None, (2, 3, 4)) == [0.0, 2.0, 0.0, 3.0, 0.0, 4.0]
        with pytest.raises(ValueError):
            _normalize_extent6([0.0, 1.0], (2, 2, 2))
        with pytest.raises(ValueError):
            _normalize_extent6([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], (2, 2, 2))

        assert _normalize_wireframe(None) is None
        assert _normalize_wireframe(True)["width_pt"] == 0.6  # type: ignore[index]
        assert _normalize_wireframe("#112233")["alpha"] == 0.8  # type: ignore[index]
        assert (
            _normalize_wireframe({"color": "#ff0000", "linewidth": 1.2, "alpha": 0.5})[
                "width_pt"
            ]
            == 1.2
        )  # type: ignore[index]
        with pytest.raises(ValueError):
            _normalize_wireframe(123)  # type: ignore[arg-type]

        # _encode_layer_color across uint8 RGBA, float32 RGB, scalar 1D, cmap-only, error
        bufs: dict[str, object] = {}
        meta: dict[str, object] = {}
        _encode_layer_color(
            np.full((3, 4), 128, dtype=np.uint8),
            None,
            None,
            None,
            None,
            None,
            3,
            bufs,
            meta,
        )
        assert "colors" in bufs
        bufs2: dict[str, object] = {}
        _encode_layer_color(
            np.ones((3, 3), dtype=np.float32),
            None,
            None,
            None,
            None,
            None,
            3,
            bufs2,
            {},
        )
        assert "colors_rgba32f" in bufs2
        bufs3: dict[str, object] = {}
        _encode_layer_color(
            np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
            None,
            Colormap("viridis"),
            "linear",
            0.0,
            1.0,
            5,
            bufs3,
            {},
        )
        assert "color_values" in bufs3
        with pytest.raises(ValueError):
            _encode_layer_color(
                None, [1.0, 2.0], "viridis", None, None, None, 3, {}, {}
            )
        with pytest.raises(ValueError):
            _encode_layer_color([1.0, 2.0], None, None, None, None, None, 3, {}, {})

        # Real 3D layer rendering: mesh, points3d, volume, isosurface, image_cube
        fig, ax = plt.subplots()
        pos = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.uint32)
        m_mesh = ax.mesh(
            pos,
            tris,
            normals=np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
            values=pos[:, 2],
            cmap="viridis",
            shading="flat",
            wireframe=True,
            label="tet",
        )
        assert m_mesh is not None
        ax.points3d(
            pos,
            color=(0.1, 0.5, 0.9),
            radius_pt=4.0,
            radii_pt=[2.0, 3.0, 4.0, 5.0],
            label="pts3d",
        )
        vol = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(4, 4, 4)
        ax.volume(vol, mode="mip", quality=1.5, opacity=((0.0, 0.0), (1.0, 0.8)))
        ax.isosurface(vol, levels=0.5, color="#e11d48", shading="smooth")
        ax.isosurface(vol, levels=[0.3, 0.7], cmap="viridis")
        assert "<svg" in fig.to_svg()

        fig2, ax2 = plt.subplots()
        m_cube = ax2.image_cube(
            vol, axis="z", index=1, interpolation="nearest", label="ct_stack"
        )
        assert (
            m_cube is not None
            and m_cube.vmin == pytest.approx(0.0)
            and m_cube.vmax == pytest.approx(1.0)
        )
        assert "ct_stack" in fig2.to_json()

        with pytest.raises(ValueError):
            ax.mesh(np.zeros((3, 2), dtype=np.float32), tris)
        with pytest.raises(ValueError):
            ax.mesh(pos, np.array([[0, 1]], dtype=np.uint32))
        with pytest.raises(ValueError):
            ax.mesh(pos, np.array([[0, 1, 99]], dtype=np.uint32))
        with pytest.raises(ValueError):
            ax.mesh(pos, tris, shading="phong")
        with pytest.raises(ValueError):
            ax.mesh(pos, tris, normals=np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(ValueError):
            ax.points3d(np.zeros((3, 2), dtype=np.float32))
        with pytest.raises(ValueError):
            ax.points3d(pos, radius_pt=-1.0)
        with pytest.raises(ValueError):
            ax.points3d(pos, radii_pt=[1.0, 2.0])
        with pytest.raises(ValueError):
            ax.volume(vol, mode="bad")
        with pytest.raises(ValueError):
            ax.volume(vol, quality=0.0)
        with pytest.raises(ValueError):
            ax.isosurface(vol, levels=[])
        with pytest.raises(ValueError):
            ax.isosurface(vol, levels=[0.5], shading="bad")
        with pytest.raises(ValueError):
            ax2.image_cube(vol, axis="w")
        with pytest.raises(ValueError):
            ax2.image_cube(vol, interpolation="cubic")
        with pytest.raises(ValueError):
            ax2.image_cube(vol, index=-1)
