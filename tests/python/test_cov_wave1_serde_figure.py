"""Wave 1 behavioral tests for figure serde, helpers, and colorbar guides."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import plotato as plt
from plotato._figure_export_serde import (
    _filter_indices,
    _list_has_none,
    _restore_nan_1d,
    _restore_nan_2d,
    _roundtrip_spec_doc,
    _split_finite_runs,
    embed_html_runtime_js,
    embed_html_script_tag,
)
from plotato._figure_helpers import (
    _coerce_color_arg,
    _coerce_label_list,
    _coerce_spacing_pt,
    _coerce_unit_in,
    _format_axes_list,
    _format_abc_style,
    _format_figure_facecolor_rgba,
    _index_to_alpha,
    _is_ax_index_key,
    _is_per_axes_dict,
    _norm_1based_index,
    _norm_index,
    _normalize_figure_facecolor,
    _opt_bool,
    _parse_1based_span_range,
    _parse_geo_side_flags,
    _parse_share_arg,
    _parse_span_range,
    _slice_indices,
)
from plotato.colors import Colormap
from plotato.tickers import Formatter, MultipleLocator


class TestFigureExportSerde:
    def test_nan_helpers_and_split_finite_runs(self) -> None:
        assert _list_has_none([1.0, None, 2.0]) is True
        assert _list_has_none([1.0, 2.0]) is False
        assert _list_has_none((1.0, None)) is False

        arr1 = _restore_nan_1d([1.0, None, 3.5])
        assert arr1.shape == (3,)
        assert arr1[0] == 1.0 and np.isnan(arr1[1]) and arr1[2] == 3.5

        arr2 = _restore_nan_2d([1.0, None, 3.0, 4.0], 2, 2)
        assert arr2.shape == (2, 2)
        assert np.isnan(arr2[0, 1]) and arr2[1, 1] == 4.0

        # Non-list key passes through unchanged
        non_list = {"x": "not_a_list", "y": [1.0, 2.0]}
        assert _split_finite_runs(non_list, ("x", "y")) == [non_list]

        # All-None produces single empty segment
        all_none = {"x": [None, None], "y": [1.0, None], "label": "gap"}
        res_empty = _split_finite_runs(all_none, ("x", "y"))
        assert len(res_empty) == 1
        assert res_empty[0]["x"] == [] and res_empty[0]["y"] == []

        # Multiple runs split cleanly and clear duplicate labels after first segment
        multi = {
            "x": [0.0, 1.0, None, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "label": "curve",
        }
        segs = _split_finite_runs(multi, ("x", "y"))
        assert len(segs) == 2
        assert segs[0]["x"] == [0.0, 1.0] and segs[0]["label"] == "curve"
        assert segs[1]["x"] == [3.0, 4.0] and segs[1]["label"] is None

    def test_filter_indices_required_and_optional_aligned(self) -> None:
        raw = {"x": "bad", "y": [1.0]}
        assert _filter_indices(raw, ("x", "y")) is raw

        body = {
            "x": [1.0, None, 3.0, 4.0],
            "y": [10.0, 20.0, 30.0, 40.0],
            "sizes": [5.0, 6.0, None, 8.0],
            "c_values": [0.1, None, 0.3],  # mismatched length -> filtered independently
            "labels": ["a", "b", "c", "d"],
        }
        cleaned = _filter_indices(body, ("x", "y"), ("sizes", "c_values", "labels"))
        # Index 1 dropped due to x=None, index 2 dropped due to sizes=None
        assert cleaned["x"] == [1.0, 4.0]
        assert cleaned["y"] == [10.0, 40.0]
        assert cleaned["sizes"] == [5.0, 8.0]
        assert cleaned["c_values"] == [0.1, 0.3]
        assert cleaned["labels"] == ["a", "d"]

    def test_roundtrip_spec_doc_1d_and_2d_nan_sanitization(self) -> None:
        # Build a real figure with multiple 1D/categorical series, inject JSON nulls
        # representing NaN values into every variant, and verify clean round-trip.
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], label="ln")
        ax.fill_between([0.0, 1.0, 2.0], [0.0, 0.5, 1.0], [1.0, 1.5, 2.0], label="fb")
        ax.scatter(
            [0.0, 1.0, 2.0], [1.0, 2.0, 3.0], s=[10.0, 20.0, 30.0], c=[0.1, 0.5, 0.9]
        )
        ax.bar([0.0, 1.0, 2.0], [2.0, 3.0, 4.0], bottom=[0.0, 0.1, 0.2])
        ax.errorbar([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], yerr=[0.1, 0.2, 0.3], marker="o")
        ax.errorbar(
            [0.0, 1.0, 2.0], [2.0, 3.0, 4.0], xerr=[0.1, 0.2, 0.3], yerr=[0.1, 0.2, 0.3]
        )
        ax.stem([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
        ax.hexbin([0.0, 1.0, 2.0, 3.0], [0.5, 1.5, 2.5, 3.5], gridsize=4)
        ax.quiver([0.0, 1.0], [0.0, 1.0], [1.0, 0.5], [0.5, 1.0])
        ax.barbs([0.0, 1.0], [0.0, 1.0], [5.0, 10.0], [5.0, 10.0])
        ax.hist([0.1, 0.4, 0.7, 0.9], bins=3)
        ax.boxplot([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        ax.violinplot([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        ax.twinx().plot([0.0, 1.0, 2.0], [3.0, 2.0, 1.0])
        ax.panel("r").plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0])

        doc = json.loads(fig._handle.to_json())
        series = doc["axes"][0]["series"]
        seen_variants = set()
        eb_count = 0
        for entry in series:
            variant, body = next(iter(entry.items()))
            seen_variants.add(variant)
            if variant == "Line":
                body["y"][1] = None
            elif variant == "FillBetween":
                body["y1"][1] = None
            elif variant == "Scatter":
                body["x"][1] = None
            elif variant == "Bar":
                body["heights"][1] = None
            elif variant == "ErrorBar":
                eb_count += 1
                if eb_count == 1:
                    body["x"][1] = None  # hits filter_indices branch
                else:
                    body["yerr"][1] = None  # hits deferred_readds ErrorBar branch
            elif variant in ("Stem", "HexBin"):
                body["x"][1] = None
            elif variant in ("Quiver", "Barbs"):
                body["u"][0] = None
            elif variant == "Histogram":
                body["values"][1] = None
            elif variant in ("BoxPlot", "ViolinPlot"):
                if body.get("groups"):
                    body["groups"][0]["values"][0] = None
                if len(body.get("positions", [])) > 1:
                    body["positions"][1] = None
                elif len(body.get("positions", [])) == 1:
                    body["positions"].append(None)
                    body["groups"].append({"values": [1.0, 2.0]})

        # Also inject a None into the twin_x and panel child axes
        doc["axes"][0]["twin_x"]["series"][0]["Line"]["x"][1] = None
        doc["axes"][0]["panels"][0]["axes"]["series"][0]["Line"]["y"][1] = None

        assert {
            "Line",
            "FillBetween",
            "Scatter",
            "Bar",
            "ErrorBar",
            "Stem",
            "Histogram",
            "BoxPlot",
            "ViolinPlot",
        }.issubset(seen_variants)

        rt = _roundtrip_spec_doc(doc)
        svg = rt.to_svg()
        assert "<svg" in svg and len(svg) > 500
        rt_doc = json.loads(rt.to_json())
        # Original Line with a None in the middle split into 2 finite Line segments
        rt_lines = [s["Line"] for s in rt_doc["axes"][0]["series"] if "Line" in s]
        assert len(rt_lines) >= 2

    def test_roundtrip_spec_doc_pie_grid_tri_and_3d_variants(self) -> None:
        # Pie with None
        fig_p, ax_p = plt.subplots()
        ax_p.pie([10.0, 20.0, 30.0], labels=["a", "b", "c"], explode=[0.0, 0.1, 0.0])
        doc_p = json.loads(fig_p._handle.to_json())
        doc_p["axes"][0]["series"][0]["Pie"]["values"][1] = None
        rt_p = _roundtrip_spec_doc(doc_p)
        rt_pie = json.loads(rt_p.to_json())["axes"][0]["series"][0]["Pie"]
        assert len(rt_pie["values"]) == 2
        assert "<svg" in rt_p.to_svg()

        # Image, QuadMesh, Contour, StreamPlot deferred re-adds
        fig_2d, ax_2d = plt.subplots()
        x = np.linspace(0.0, 3.0, 4)
        y = np.linspace(0.0, 3.0, 4)
        X, Y = np.meshgrid(x, y)
        Z = X + Y
        ax_2d.imshow(Z)
        ax_2d.pcolormesh(np.linspace(0.0, 3.0, 5), np.linspace(0.0, 3.0, 5), Z)
        ax_2d.contourf(x, y, Z, levels=[1.0, 2.0, 3.0, 4.0])
        ax_2d.streamplot(x, y, np.ones_like(Z), np.ones_like(Z))
        doc_2d = json.loads(fig_2d._handle.to_json())
        for entry in doc_2d["axes"][0]["series"]:
            variant, body = next(iter(entry.items()))
            if variant == "Image":
                body["data"][0] = None
            elif variant == "QuadMesh":
                body["z"][0] = None
            elif variant == "Contour":
                body["z"][0] = None
                if isinstance(body.get("levels"), list) and body["levels"]:
                    body["levels"][0] = None
            elif variant == "StreamPlot":
                body["u"][0] = None
        rt_2d = _roundtrip_spec_doc(doc_2d)
        assert "<svg" in rt_2d.to_svg()
        rt_variants = [
            next(iter(s.keys()))
            for s in json.loads(rt_2d.to_json())["axes"][0]["series"]
        ]
        assert {"Image", "QuadMesh", "Contour", "StreamPlot"}.issubset(set(rt_variants))

        # TriColor / TriContour with None vertices and triangles re-indexing
        fig_tri, ax_tri = plt.subplots()
        tx = np.array([0.0, 1.0, 0.5, 1.5, 0.0])
        ty = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
        tz = np.array([0.1, 0.5, 0.9, 0.4, 0.7])
        tris = np.array([[0, 1, 2], [1, 3, 2], [0, 2, 4]])
        ax_tri.tripcolor(tx, ty, tz, triangles=tris)
        ax_tri.tricontour(tx, ty, tz, triangles=tris, levels=[0.2, 0.5, 0.8])
        doc_tri = json.loads(fig_tri._handle.to_json())
        for entry in doc_tri["axes"][0]["series"]:
            variant, body = next(iter(entry.items()))
            if variant in ("TriColor", "TriContour"):
                body["z"][0] = None
                if isinstance(body.get("levels"), list) and body["levels"]:
                    body["levels"][0] = None
        rt_tri = _roundtrip_spec_doc(doc_tri)
        assert "<svg" in rt_tri.to_svg()
        rt_tri_doc = json.loads(rt_tri.to_json())
        for entry in rt_tri_doc["axes"][0]["series"]:
            variant, body = next(iter(entry.items()))
            if variant in ("TriColor", "TriContour"):
                assert len(body["x"]) == 4
                # Only triangles not referencing removed vertex 0 survive
                assert len(body["triangles"]) == 1

        # 3D: Line3D, Scatter3D, Surface3D
        fig_3d, ax_3d = plt.subplots(proj="3d")
        ax_3d.plot3d([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.5, 1.0, 1.5])
        ax_3d.scatter3d(
            [0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0], s=[10.0, 20.0, 30.0]
        )
        ax_3d.plot_surface(X, Y, Z)
        doc_3d = json.loads(fig_3d._handle.to_json())
        for entry in doc_3d["axes"][0]["series"]:
            variant, body = next(iter(entry.items()))
            if variant == "Line3D":
                body["z"][1] = None
            elif variant == "Scatter3D":
                body["z"][1] = None
            elif variant == "Surface3D":
                body["z"][0] = None
        rt_3d = _roundtrip_spec_doc(doc_3d)
        assert "<svg" in rt_3d.to_svg()

    def test_embed_html_runtime_js_and_script_tag(self) -> None:
        js = embed_html_runtime_js()
        tag = embed_html_script_tag()
        assert "__plotatoInitEmbed" in js
        assert tag.startswith("<script>\n") and tag.endswith("\n</script>")
        assert js in tag


class TestFigureHelpers:
    def test_alpha_abc_unit_spacing_label_and_color_helpers(self) -> None:
        assert _index_to_alpha(0, False) == "a"
        assert _index_to_alpha(25, True) == "Z"
        assert _index_to_alpha(26, False) == "aa"
        assert _index_to_alpha(27, True) == "AB"

        assert _format_abc_style("(a)", 2) == "(c)"
        assert _format_abc_style("A.", 1) == "B."
        assert _format_abc_style("1)", 4) == "5)"
        assert _format_abc_style("Fig-", 0) == "Fig-a"

        assert _coerce_unit_in(None) is None
        assert _coerce_unit_in(3.5) == 3.5
        assert _coerce_unit_in("72pt") == pytest.approx(1.0, rel=1e-3)

        assert _coerce_spacing_pt(None) is None
        assert _coerce_spacing_pt([]) is None
        assert _coerce_spacing_pt([2.0]) > 0.0
        assert _coerce_spacing_pt(["12pt", "24pt"]) == pytest.approx(18.0, rel=1e-3)
        assert _coerce_spacing_pt(np.array([])) is None
        assert _coerce_spacing_pt(np.array([1.0])) > 0.0
        assert _coerce_spacing_pt(np.array([1.0, 3.0])) == pytest.approx(
            _coerce_spacing_pt(2.0), rel=1e-3
        )

        assert _coerce_label_list(None) is None
        assert _coerce_label_list("Row A") == ["Row A"]
        assert _coerce_label_list(["A", 2]) == ["A", "2"]
        assert _opt_bool(None) is None
        assert _opt_bool(1) is True
        assert _coerce_color_arg(None) is None
        assert _coerce_color_arg("#112233") == "#112233"
        assert _coerce_color_arg((1.0, 0.0, 0.0, 0.5)).startswith("#ff0000")

    def test_normalize_figure_facecolor_valid_and_invalid(self) -> None:
        assert _format_figure_facecolor_rgba(1.0, 0.0, 0.0, 0.0) == "none"
        assert _format_figure_facecolor_rgba(1.0, 0.0, 0.0, 0.001) == "none"
        assert _format_figure_facecolor_rgba(1.0, 0.0, 0.0, 0.5) == "#ff000080"
        assert _format_figure_facecolor_rgba(0.0, 0.5, 1.0, 1.0) == "#0080ff"

        assert _normalize_figure_facecolor(None) is None
        assert _normalize_figure_facecolor("transparent") == "none"
        assert _normalize_figure_facecolor("none") == "none"
        assert _normalize_figure_facecolor("#abcdef") == "#abcdef"
        assert _normalize_figure_facecolor((1.0, 0.0, 0.0)) == "#ff0000"
        assert _normalize_figure_facecolor((1.0, 0.0, 0.0, 0.5)) == "#ff000080"
        assert _normalize_figure_facecolor(("red", 0.5)).endswith("80")
        assert _normalize_figure_facecolor(("none", 0.5)) == "none"

        for bad in [
            "",
            "#12",
            "#zzzzzz",
            "not_a_real_color_xyz",
            np.zeros((2, 2)),
            (None, 0.5),
            (True, 0.0, 0.0),
            (1.5, 0.0, 0.0),
            (float("nan"), 0.0, 0.0),
            (0.1, 0.2, 0.3, 0.4, 0.5),
            12345,
        ]:
            with pytest.raises(ValueError):
                _normalize_figure_facecolor(bad)  # type: ignore[arg-type]

    def test_parse_share_arg_and_index_helpers(self) -> None:
        assert _parse_share_arg(None) == (None, None)
        assert _parse_share_arg(True) == (True, 3)
        assert _parse_share_arg(False) == (False, 0)
        assert _parse_share_arg(1) == ("none", 1)
        assert _parse_share_arg(4) == ("auto", 4)
        assert _parse_share_arg("labels") == ("none", 1)
        assert _parse_share_arg("limits") == ("auto", 2)
        assert _parse_share_arg("row") == ("row", None)
        assert _parse_share_arg("cols") == ("col", None)

        with pytest.raises(ValueError):
            _parse_share_arg(5)
        with pytest.raises(ValueError):
            _parse_share_arg("unknown_mode")
        with pytest.raises(TypeError):
            _parse_share_arg([1, 2])

        assert _is_ax_index_key(1) is True
        assert _is_ax_index_key((1, 2)) is True
        assert _is_ax_index_key(True) is False
        assert _is_ax_index_key("a") is False
        assert _is_per_axes_dict({1: "a", (2, 3): "b"}) is True
        assert _is_per_axes_dict({}) is False

        assert _norm_index(-1, 4) == 3
        with pytest.raises(IndexError):
            _norm_index(4, 4)

        assert _slice_indices(1, 4) == [1]
        assert _slice_indices(slice(1, 3), 4) == [1, 2]
        assert _slice_indices(np.array([True, False, True, False]), 4) == [0, 2]
        assert _slice_indices(np.array([0, -1]), 4) == [0, 3]
        assert _slice_indices([True, False, False, True], 4) == [0, 3]
        assert _slice_indices([0, 2], 4) == [0, 2]
        with pytest.raises(IndexError):
            _slice_indices(np.array([True, False]), 4)
        with pytest.raises(IndexError):
            _slice_indices([True, False], 4)
        with pytest.raises(TypeError):
            _slice_indices("bad", 4)

        assert _parse_span_range(None, 4) == (0, 3)
        assert _parse_span_range(2, 4) == (2, 2)
        assert _parse_span_range(slice(1, 4), 4) == (1, 3)
        assert _parse_span_range((3, 1), 4) == (1, 3)
        with pytest.raises(ValueError):
            _parse_span_range(slice(3, 1), 4)
        with pytest.raises(TypeError):
            _parse_span_range("bad", 4)

        assert _norm_1based_index(1, 3) == 0
        assert _norm_1based_index(-1, 3) == 2
        with pytest.raises(IndexError):
            _norm_1based_index(0, 3)
        with pytest.raises(IndexError):
            _norm_1based_index(4, 3)

        assert _parse_1based_span_range(None, 4) == (0, 3)
        assert _parse_1based_span_range(2, 4) == (1, 1)
        assert _parse_1based_span_range(slice(2, 4), 4) == (1, 3)
        assert _parse_1based_span_range([3], 4) == (2, 2)
        assert _parse_1based_span_range([4, 2], 4) == (1, 3)
        with pytest.raises(TypeError):
            _parse_1based_span_range("bad", 4)

    def test_parse_geo_side_flags_and_format_axes_list(self) -> None:
        assert _parse_geo_side_flags(labels=True) == (False, True, True, False)
        assert _parse_geo_side_flags(labels=False, init=(True, True, True, True)) == (
            False,
            False,
            False,
            False,
        )
        assert _parse_geo_side_flags(labels="both") == (True, True, True, True)
        assert _parse_geo_side_flags(labels="none", init=(True, True, True, True)) == (
            False,
            False,
            False,
            False,
        )
        assert _parse_geo_side_flags(labels="on") == (False, True, True, False)
        assert _parse_geo_side_flags(labels="tr") == (True, False, False, True)
        assert _parse_geo_side_flags(labels=(True, False, True, False)) == (
            False,
            True,
            True,
            False,
        )
        assert _parse_geo_side_flags(labels=1) == (False, True, True, False)
        assert _parse_geo_side_flags(labels=0, init=(True, True, True, True)) == (
            False,
            False,
            False,
            False,
        )
        assert _parse_geo_side_flags(lonlabels=True, latlabels=True) == (
            False,
            True,
            True,
            False,
        )
        assert _parse_geo_side_flags(
            lonlabels=False, latlabels=False, init=(True, True, True, True)
        ) == (False, False, False, False)
        assert _parse_geo_side_flags(lonlabels="top", latlabels="right") == (
            True,
            False,
            False,
            True,
        )
        assert _parse_geo_side_flags(
            lonlabels=1, latlabels=0, init=(True, False, True, True)
        ) == (
            True,
            True,
            False,
            False,
        )
        assert _parse_geo_side_flags(
            lonlabels=0, latlabels=1, init=(True, True, False, False)
        ) == (
            False,
            False,
            True,
            False,
        )

        fig, axs = plt.subplots(ncols=3)
        _format_axes_list([], {"title": "ignored"})
        _format_axes_list(
            list(axs),
            {
                "title": {(1, 2): "Shared Pair", 3: "Third"},
                "xlabel": {0: "ZeroBased", -1: "Last"},
            },
        )
        assert (
            axs[0]._format_meta.get("title") == "Shared Pair"
            or "Shared Pair" in fig.to_svg()
        )
        with pytest.raises(IndexError):
            _format_axes_list(list(axs), {"title": {9: "OutOfBounds"}})

        # Geo oceancolor / landcolor suppression when ocean/land not enabled
        fig_g, ax_g = plt.subplots(proj="platecarree")
        _format_axes_list(
            [ax_g],
            {
                "labels": "bl",
                "lonlabels": "b",
                "latlabels": "l",
                "oceancolor": "#aaccff",
                "landcolor": "#ddddaa",
            },
        )
        assert ax_g._format_meta.get("_raw_geo_labels") == "bl"
        assert ax_g._format_meta.get("_geo_ocean_enabled") is None


class TestFigureGuidesColorbar:
    def test_colorbar_variants_orientations_artists_locators_formatters(self) -> None:
        x = np.linspace(0.0, 2.0, 10)
        y = np.linspace(0.0, 2.0, 10)
        X, Y = np.meshgrid(x, y)
        Z = X * Y

        # 1. Horizontal orientation alias + invalid extend error
        fig, ax = plt.subplots()
        m = ax.pcolormesh(X, Y, Z, cmap="viridis", vmin=0.0, vmax=4.0)
        with pytest.raises(ValueError, match="extend"):
            fig.colorbar(m, extend="invalid_ext")
        fig.colorbar(
            m,
            orientation="horizontal",
            extend="both",
            levels=5,
            locator={"kind": "multiple", "base": 1.0},
            formatter="percent",
            label="Percent",
        )
        svg1 = fig.to_svg()
        assert "Percent" in svg1 and "%" in svg1

        # 2. String cmap mappable, color-list mappable, and artist-list mappable
        fig2, ax2 = plt.subplots()
        h1 = ax2.plot([0, 1], [0, 1], color="#e11d48", label="Alpha")
        h2 = ax2.plot([0, 1], [1, 2], color="#2563eb", label="Beta")
        fig2.colorbar("plasma", vmin=0.0, vmax=10.0, loc="r", discrete=True)
        fig2.colorbar(
            ["#ff0000", (0.0, 1.0, 0.0, 1.0)], loc="b", ticklabels=["Lo", "Hi"]
        )
        fig2.colorbar([h1, h2], loc="l")
        svg2 = fig2.to_svg()
        assert "Alpha" in svg2 and "Beta" in svg2 and "Lo" in svg2 and "Hi" in svg2

        # 3. Single _ArtistHandle, Mappable-in-list, duck-typed Matplotlib ScalarMappable
        fig3, ax3 = plt.subplots()
        m3 = ax3.imshow(Z, cmap="magma", vmin=0.0, vmax=4.0)
        h_single = ax3.plot([0, 1], [0, 1], color="#16a34a", label="Single")
        fig3.colorbar([m3], loc="r", levels=[0.0, 1.0, 2.0, 4.0], locator="auto")
        fig3.colorbar(h_single, loc="t")

        fake_mpl = SimpleNamespace(
            get_cmap=lambda: Colormap(["#000000", "#ffffff"], name="fake_gray"),
            get_clim=lambda: (2.0, 8.0),
        )
        fig3.colorbar(
            fake_mpl,
            loc="b",
            locator=MultipleLocator(2.0),
            formatter=lambda v: f"{v:.0f}u",
        )
        svg3 = fig3.to_svg()
        assert "2u" in svg3 and "8u" in svg3

        # 4. Formatter object and dict formatter + empty list fallback to ax._last_mappable
        fig4, ax4 = plt.subplots()
        ax4.imshow(Z, cmap="viridis", vmin=0.0, vmax=4.0)
        fig4.colorbar(
            [],
            loc="r",
            ticks=[0.0, 2.0, 4.0],
            formatter=Formatter(["Low", "Mid", "High"]),
        )
        fig4.colorbar(
            Colormap(["#111111", "#eeeeee"], name="custom_cb_wave1"),
            loc="b",
            formatter={"kind": "fixed", "labels": ["X", "Y"]},
            ticks=[0.0, 1.0],
        )
        svg4 = fig4.to_svg()
        assert "Low" in svg4 and "High" in svg4
