"""Wave 1 behavioral tests for axes sync/cycle resolution and legend handles/entries."""

from __future__ import annotations

import matplotlib.colors as mcolors
import numpy as np
import pytest

import plotato as plt
from plotato._axes_core_sync import (
    _axes_color_to_spec_rgba,
    _is_strictly_decreasing_1d,
)
from plotato._legends_entries import (
    LegendEntry,
    _coerce_entry,
    _format_numeric_value,
    _is_single_color_sequence,
    _normalize_entries,
    _resolve_colors_for_count,
    _resolve_entry_color_with_alpha,
    _resolve_target_cycle,
)
from plotato._legends_handles import (
    _LegendEntriesList,
    _coerce_handle_color,
    _extract_axes_last_series_entry,
    _extract_mappable_color,
    _flatten_legend_handles,
    _is_artist_handle_obj,
    _patch_variant_to_entry,
    _resolve_artist_handle_from_spec,
    _rgba_dict_to_hex,
    _series_variant_to_entry,
    _unwrap_single_handle,
)
from plotato.colors import Colormap, Cycle


class TestAxesCoreSync:
    def test_register_cmap_color_coercion_cycle_resolution_and_monotonicity(
        self,
    ) -> None:
        fig, ax = plt.subplots()

        # _register_cmap: None, Colormap, list, single-color string, Matplotlib Colormap, cmap_kw
        assert isinstance(ax._register_cmap(None), str)
        assert ax._register_cmap("viridis") == "Viridis"
        cm_sliced = ax._register_cmap(Colormap("viridis", left=0.1, right=0.9))
        assert cm_sliced.startswith("__mp_cmap_")
        cm_list = ax._register_cmap(["#111111", "#eeeeee"])
        assert cm_list.startswith("__mp_cmap_")
        cm_kw = ax._register_cmap("viridis", cmap_kw={"left": 0.2, "right": 0.8})
        assert cm_kw.startswith("__mp_cmap_")
        cm_mpl = ax._register_cmap(
            mcolors.LinearSegmentedColormap.from_list(
                "mpl_sync", ["#000000", "#ff0000"]
            )
        )
        assert cm_mpl.startswith("__mp_cmap_")

        # _color_to_spec_rgba
        assert _axes_color_to_spec_rgba(None) is None
        assert _axes_color_to_spec_rgba({"r": 0.1, "g": 0.2, "b": 0.3}) == {
            "r": 0.1,
            "g": 0.2,
            "b": 0.3,
            "a": 1.0,
        }
        assert _axes_color_to_spec_rgba((1.0, 0.0, 0.0, 0.5)) == {
            "r": 1.0,
            "g": 0.0,
            "b": 0.0,
            "a": 0.5,
        }
        assert _axes_color_to_spec_rgba("#ff0000")["r"] == pytest.approx(1.0)  # type: ignore[index]
        assert _axes_color_to_spec_rgba("not_a_color_xyz") is None
        assert _axes_color_to_spec_rgba(12345) is None

        # _resolve_call_cycle & _resolve_call_cycle_entries (cursor advancement, left/right resampling)
        assert ax._resolve_call_cycle() is None
        assert len(ax._resolve_call_cycle("okabe_ito") or []) >= 6
        assert (
            len(
                ax._resolve_call_cycle(cycle_kw={"color": ["#ff0000", "#0000ff"]}) or []
            )
            == 2
        )

        assert ax._resolve_call_cycle_entries() is None
        e1, idx1 = ax._resolve_call_cycle_entries("viridis", n_items=3)  # type: ignore[misc]
        e2, idx2 = ax._resolve_call_cycle_entries("viridis", n_items=2)  # type: ignore[misc]
        assert idx1 == 0 and idx2 == 3 and len(e1) >= 3 and len(e2) >= 2

        # Existing Cycle with left/right/N in cycle_kw (concatenated even >=6 and short <6)
        c6 = Cycle(["#000033", "#000077", "#0000ff", "#330000", "#770000", "#ff0000"])
        e_cat, _ = ax._resolve_call_cycle_entries(
            c6, {"left": 0.2, "right": 0.9, "N": 4}, n_items=4
        )  # type: ignore[misc]
        assert len(e_cat) == 4
        c3 = Cycle(["#111111", "#888888", "#ffffff"])
        e_short, _ = ax._resolve_call_cycle_entries(
            c3, {"left": 0.1, "right": 0.9, "N": 3}, n_items=3
        )  # type: ignore[misc]
        assert len(e_short) == 3

        # Live scatter facecolor sync with per-point colors & single color after split
        sc = ax.scatter([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
        sc.set_facecolors(["#ff0000", "#00ff00", "#0000ff"])
        sc.set_facecolors("#112233")
        sc.set_sizes([20.0, 30.0, 40.0])
        sc.set_offsets(np.array([[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]]))
        assert "<svg" in fig.to_svg()

        # _is_strictly_decreasing_1d
        assert _is_strictly_decreasing_1d([1.0]) is None
        assert _is_strictly_decreasing_1d([3.0, 2.0, 1.0]) is True
        assert _is_strictly_decreasing_1d([1.0, 2.0, 3.0]) is False
        assert _is_strictly_decreasing_1d([3.0, float("nan"), 1.0]) is True
        assert _is_strictly_decreasing_1d([float("nan"), 1.0]) is None

    def test_artist_color_setters_respect_axes_subclass_color_converter(self) -> None:
        import json

        from plotato._axes_helpers import _ArtistHandle
        from plotato.axes import Axes

        class _GreenAxes(Axes):
            @staticmethod
            def _color_to_spec_rgba(
                c: object, default_alpha: float = 1.0
            ) -> dict[str, float] | None:
                return {"r": 0.0, "g": 1.0, "b": 0.0, "a": float(default_alpha)}

        fig, ax = plt.subplots()
        sub_ax = _GreenAxes(fig, ax._handle, ax._id)
        lines = sub_ax.plot([0.0, 1.0], [1.0, 2.0], color="#0000ff")
        assert isinstance(lines, list)
        line = lines[0]
        sc = sub_ax.scatter([0.0, 1.0], [2.0, 3.0], color="#0000ff")
        assert isinstance(sc, _ArtistHandle)

        line.set_color("#ff0000")
        sc.set_facecolors("#ff0000")

        spec = json.loads(fig.to_json())
        series = spec["axes"][0]["series"]
        line_col = series[0]["Line"]["color"]
        scatter_col = series[1]["Scatter"]["color"]
        assert line_col["r"] == pytest.approx(0.0)
        assert line_col["g"] == pytest.approx(1.0)
        assert scatter_col["r"] == pytest.approx(0.0)
        assert scatter_col["g"] == pytest.approx(1.0)

    def test_scatter_numpy_string_color_vector_with_rgb_c_rows(self) -> None:
        import json

        # Numeric dtype=object RGB and RGBA arrays must preserve exact color and alpha
        # on both scatter() and plot().
        rgb_obj = np.array([1.0, 0.0, 0.0], dtype=object)
        rgba_obj = np.array([1.0, 0.0, 0.0, 0.5], dtype=object)
        fig_obj, ax_obj = plt.subplots()
        ax_obj.scatter([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], color=rgb_obj)
        ax_obj.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], color=rgb_obj)
        ax_obj.scatter([0.0, 1.0, 2.0], [2.0, 3.0, 4.0], color=rgba_obj)
        ax_obj.plot([0.0, 1.0, 2.0], [2.0, 3.0, 4.0], color=rgba_obj)
        spec_obj = json.loads(fig_obj.to_json())
        series_obj = spec_obj["axes"][0]["series"]
        for idx, (kind, exp_a) in enumerate(
            [("Scatter", 1.0), ("Line", 1.0), ("Scatter", 0.5), ("Line", 0.5)]
        ):
            col = series_obj[idx][kind]["color"]
            assert col["r"] == pytest.approx(1.0)
            assert col["g"] == pytest.approx(0.0)
            assert col["b"] == pytest.approx(0.0)
            assert col["a"] == pytest.approx(exp_a, abs=1.0 / 255.0)

        # Unicode and dtype=object string color vectors of lengths 2 and 3 (both
        # standalone and with RGB c= rows taking precedence).
        fig, ax = plt.subplots()
        for dtype in (str, object):
            for n_pts in (2, 3):
                x = np.arange(n_pts, dtype=np.float64)
                y = np.arange(n_pts, dtype=np.float64) + 1.0
                str_colors = np.array(
                    ["#ff0000", "#00ff00", "#0000ff"][:n_pts], dtype=dtype
                )
                rgb_rows = np.array(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][:n_pts]
                )
                with pytest.warns(UserWarning, match=r"RGB\(A\) color array"):
                    ax.scatter(x, y, color=str_colors, c=rgb_rows)
                ax.scatter(x, y + 1.0, color=str_colors)
        assert "<svg" in fig.to_svg()


class TestLegendsHandlesAndEntries:
    def test_legend_handle_coercion_variant_conversion_and_flattening(self) -> None:
        assert _rgba_dict_to_hex(None) is None
        assert _rgba_dict_to_hex("#112233") == "#112233"
        assert (
            _rgba_dict_to_hex({"r": 1.0, "g": 0.0, "b": 0.0, "a": 0.5}) == "#ff000080"
        )
        assert _rgba_dict_to_hex(123) is None

        assert _coerce_handle_color(None) is None
        assert _coerce_handle_color("#abcdef") == "#abcdef"
        assert _coerce_handle_color({"r": 0.0, "g": 1.0, "b": 0.0}) == "#00ff00"
        assert _coerce_handle_color(np.array([[1.0, 0.0, 0.0, 1.0]])) == "#ff0000"
        assert _coerce_handle_color(np.array([0.0, 0.0, 1.0, 0.5])) == "#0000ff80"
        assert _coerce_handle_color((0.0, 1.0, 0.0)) == "#00ff00"
        assert _coerce_handle_color(["#123456"]) == "#123456"

        # _extract_mappable_color: mono prefix, custom_cmaps LUT, named cmap, fallback
        assert _extract_mappable_color("__mono_solid_ff00aa") == "#ff00aa"
        assert (
            _extract_mappable_color(
                "my_lut", {"my_lut": [[0, 0, 0, 255], [255, 0, 0, 128]]}
            )
            == "#ff000080"
        )
        assert _extract_mappable_color("viridis").startswith("#")
        assert _extract_mappable_color("unknown_cmap_xyz_99") == "#1f77b4"

        # _patch_variant_to_entry & _series_variant_to_entry
        assert _patch_variant_to_entry("bad") is None
        assert _patch_variant_to_entry({"Unknown": {}}) is None
        p_span = _patch_variant_to_entry(
            {
                "HSpan": {
                    "label": "Band",
                    "color": {"r": 1.0, "g": 0.0, "b": 0.0},
                    "hatch": "Cross",
                }
            }
        )
        assert (
            p_span is not None and p_span["kind"] == "patch" and p_span["hatch"] == "x"
        )
        p_line = _patch_variant_to_entry(
            {
                "VLine": {
                    "label": "Ref",
                    "color": "#111111",
                    "linestyle": "dashed",
                    "linewidth": 2.0,
                }
            }
        )
        assert (
            p_line is not None
            and p_line["kind"] == "line"
            and p_line["linestyle"] == "--"
        )

        s_cf = _series_variant_to_entry(
            {"Contour": {"filled": True, "colormap": "viridis", "label": "CF"}}
        )
        assert s_cf is not None and s_cf["kind"] == "patch"
        s_cl = _series_variant_to_entry(
            {
                "Contour": {
                    "filled": False,
                    "colormap": "plasma",
                    "linewidth": 1.5,
                    "label": "CL",
                }
            }
        )
        assert s_cl is not None and s_cl["kind"] == "line" and s_cl["linewidth"] == 1.5
        s_qm = _series_variant_to_entry(
            {"QuadMesh": {"colormap": "viridis", "label": "QM"}}
        )
        assert s_qm is not None and s_qm["kind"] == "patch"
        s_sc = _series_variant_to_entry(
            {
                "Scatter": {
                    "color": {"r": 0.0, "g": 0.0, "b": 1.0},
                    "marker": "triangle_up",
                    "markersize": 6.0,
                    "markeredgecolor": {"r": 0.0, "g": 0.0, "b": 0.0},
                    "markerfacecolor": {"r": 1.0, "g": 1.0, "b": 1.0},
                    "markeredgewidth": 1.0,
                    "alpha": 0.8,
                    "label": "Pts",
                }
            }
        )
        assert s_sc is not None and s_sc["marker"] == "^" and s_sc["alpha"] == 0.8

        # Spec resolution for labeled & unlabeled artist handles + last series extraction
        fig, ax = plt.subplots()
        h1 = ax.plot([0.0, 1.0], [0.0, 1.0], label="S1")[0]
        h2 = ax.plot([0.0, 1.0], [1.0, 2.0])[0]
        assert _is_artist_handle_obj(h1) is True
        cache: dict[str, object] = {}
        res1 = _resolve_artist_handle_from_spec(h1, cache)
        res1_cached = _resolve_artist_handle_from_spec(h1, cache)
        assert res1 == res1_cached and res1.get("label") == "S1"
        res2 = _resolve_artist_handle_from_spec(h2, cache)
        assert res2.get("kind") == "line"
        last = _extract_axes_last_series_entry(ax, cache)
        assert last.get("kind") == "line"

        # Flattening nested lists, hist tuples with ndarrays, composite tuples, _LegendEntriesList
        assert _unwrap_single_handle([[h1]]) is h1
        flat, multi, max_row = _flatten_legend_handles([[h1, h2], [h1, h2]])
        assert len(flat) == 4 and multi is True and max_row == 2
        flat_hist, _, _ = _flatten_legend_handles(
            (np.array([1, 2]), np.array([0, 1, 2]), [h1])
        )
        assert flat_hist == [h1]
        flat_comp, _, _ = _flatten_legend_handles([(h1, h2)])
        assert flat_comp == [(h1, h2)]
        lel = _LegendEntriesList([{"label": "A"}], auto_center=True, multi_row_ncols=2)
        assert lel._auto_center is True and lel._multi_row_ncols == 2

    def test_legend_entry_constructors_validation_and_color_resolution(self) -> None:
        e_ln = LegendEntry.line(
            "Decay",
            color=(0.1, 0.2, 0.3),
            ls="--",
            lw=2.0,
            marker="o",
            ms=5.0,
            alpha=0.8,
        )
        assert e_ln.kind == "line" and e_ln.marker == "o" and e_ln.linestyle == "--"
        d = e_ln.to_dict()
        assert d["label"] == "Decay" and d["alpha"] == 0.8

        e_mk = LegendEntry.from_marker(
            "Obs", color="#ff0000", marker="s", ms=6.0, mec=(0.0, 0.0, 0.0), alpha=0.9
        )
        assert (
            e_mk.kind == "marker" and e_mk.marker == "s" and e_mk.edgecolor == "#000000"
        )

        with pytest.raises(ValueError):
            LegendEntry("Bad", kind="hexagon")
        with pytest.raises(ValueError):
            LegendEntry("Bad", alpha=1.5)

        assert _is_single_color_sequence((0.1, 0.2, 0.3)) is True
        assert _is_single_color_sequence((True, 0.2, 0.3)) is False
        assert _resolve_entry_color_with_alpha("#ff0000", 1.0) == "#ff0000"
        assert _resolve_entry_color_with_alpha("#ff0000", 0.5) == "#ff000080"

        fig, ax = plt.subplots()
        ax.format(cycle=["#aa0000", "#00aa00", "#0000aa"])
        cyc = _resolve_target_cycle(ax, axes_id=ax._id)
        assert cyc.color_at(0) == "#aa0000"

        assert _resolve_colors_for_count(None, 0, ax) == []
        assert len(_resolve_colors_for_count(None, 2, ax, axes_id=ax._id)) == 2
        assert len(_resolve_colors_for_count(Cycle(["#111111", "#222222"]), 3, ax)) == 3
        assert len(_resolve_colors_for_count(Colormap("viridis"), 3, ax)) == 3
        assert _resolve_colors_for_count("#ff0000", 2, ax) == ["#ff0000", "#ff0000"]
        assert len(_resolve_colors_for_count("okabe_ito", 3, ax)) == 3
        assert len(_resolve_colors_for_count((0.0, 1.0, 0.0), 2, ax)) == 2
        assert _resolve_colors_for_count(["#111111", "#222222"], 3, ax) == [
            "#111111",
            "#222222",
            "#111111",
        ]
        with pytest.raises(ValueError):
            _resolve_colors_for_count([], 2, ax)
        with pytest.raises(TypeError):
            _resolve_colors_for_count(12345, 2, ax)  # type: ignore[arg-type]

        assert _format_numeric_value(-0.0, "{:.1f}") == "0.0"
        assert _format_numeric_value(3.14, "%.1f") == "3.1"
        assert _format_numeric_value(3.14, ".2f") == "3.14"
        assert _format_numeric_value(2.0, lambda v: f"v={v:.0f}") == "v=2"
        with pytest.raises(TypeError):
            _format_numeric_value(1.0, 123)  # type: ignore[arg-type]

        assert _coerce_entry(e_ln) is e_ln
        assert _coerce_entry({"label": "M", "color": "#111111"}).label == "M"
        assert _coerce_entry(("T", "#222222")).label == "T"
        with pytest.raises(TypeError):
            _coerce_entry(123)  # type: ignore[arg-type]

        norm_map = _normalize_entries(
            {"A": "#ff0000", "B": {"color": "#00ff00", "linestyle": "--"}}
        )
        assert len(norm_map) == 2 and norm_map[1].linestyle == "--"
