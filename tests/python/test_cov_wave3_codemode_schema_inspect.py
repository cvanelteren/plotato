"""Wave 3 behavioral tests for _codemode_measure, _codemode_inspect, and _codemode_schema."""

from __future__ import annotations

import json

import pytest

import plotato as plt
from plotato._codemode_inspect import _inspect_from_docs, plotato_inspect
from plotato._codemode_measure import (
    _map_axis_value_to_frac,
    _measure_text_pt,
    _positioned_text_rect,
    _projection_name,
    _series_kind,
    _validate_code_ast,
)
from plotato._codemode_schema import (
    _build_spec_schema_doc,
    _build_submodule_schema,
    _compact_signature,
    _resolve_exact_symbol,
    _resolve_target,
    _resolve_topic_entries,
    plotato_schema,
)


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_codemode_measure_ast_text_scales_and_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_codemode_measure validates AST imports, text measurement fallback, and logit/symlog scales."""
    with pytest.raises(SyntaxError, match="Syntax error"):
        _validate_code_ast("def broken(:\n")
    with pytest.raises(PermissionError):
        _validate_code_ast("from . import foo")
    with pytest.raises(PermissionError):
        _validate_code_ast("from os import system")

    # _measure_text_pt empty string and native exception fallback
    assert _measure_text_pt("", 10.0) == (0.0, 10.0)
    import plotato._plotato as native_mod

    monkeypatch.setattr(
        native_mod,
        "measure_text_size",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("err")),
        raising=False,
    )
    w_fb, h_fb = _measure_text_pt("Hello", 10.0)
    assert w_fb > 0.0 and h_fb > 0.0

    # Right-aligned text rect
    r_right = _positioned_text_rect(
        {"text": "Label", "x": 100.0, "y": 50.0, "font_size": 10.0, "align": "Right"},
        font_family="sans-serif",
        text_mode="mathtext",
    )
    assert r_right is not None and r_right["x"] < 100.0 and r_right["width"] > 0.0

    # _map_axis_value_to_frac: non-finite, equal bounds, Logit dict/str, Symlog, invert
    assert (
        _map_axis_value_to_frac(float("nan"), 0.0, 1.0, "Linear", invert=False) is None
    )
    assert _map_axis_value_to_frac(1.0, 5.0, 5.0, "Linear", invert=False) is None
    f_logit_d = _map_axis_value_to_frac(0.5, 0.1, 0.9, {"Logit": {}}, invert=False)
    assert f_logit_d == pytest.approx(0.5, abs=1e-6)
    f_logit_s = _map_axis_value_to_frac(0.5, 0.1, 0.9, "Logit", invert=True)
    assert f_logit_s == pytest.approx(0.5, abs=1e-6)
    f_symlog = _map_axis_value_to_frac(
        10.0,
        -10.0,
        10.0,
        {"Symlog": {"linthresh": 1.0, "linscale": 1.0, "base": 10.0}},
        invert=False,
    )
    assert f_symlog == pytest.approx(1.0, abs=1e-6)
    f_symlog_lin = _map_axis_value_to_frac(
        0.5,
        -10.0,
        10.0,
        {"Symlog": {"linthresh": 1.0, "linscale": 1.0, "base": 10.0}},
        invert=True,
    )
    assert f_symlog_lin is not None and 0.0 < f_symlog_lin < 0.5

    assert _projection_name(123) == "Cartesian2D"
    assert _series_kind(123) == "int"


def test_codemode_inspect_warnings_compact_and_validation() -> None:
    """_inspect_from_docs and plotato_inspect detect clipped/overlapping boxes, compact mode, and bad inputs."""
    # Empty layout_axes warning
    out_empty = _inspect_from_docs(
        {"axes": []}, {"figure_width_pt": 300.0, "figure_height_pt": 200.0, "axes": []}
    )
    assert len(out_empty["warnings"]) >= 1

    # Synthetic layout with clipped suptitle, tiny/degenerate plot_box, overlapping guides, and tick overflow
    spec_doc = {
        "suptitle": "Very Long Clipped Suptitle",
        "axes": [
            {
                "id": 0,
                "projection": "Cartesian2D",
                "config": {"xlim": [0.0, 1.0], "ylim": [0.0, 1.0], "title": "AxTitle"},
                "series": [],
            },
            {
                "id": 1,
                "projection": "Cartesian2D",
                "config": {"xlim": [0.0, 1.0], "ylim": [0.0, 1.0]},
                "series": [],
            },
        ],
    }
    layout_doc = {
        "figure_width_pt": 180.0,
        "figure_height_pt": 120.0,
        "suptitle_box": {"x": -20.0, "y": -5.0, "width": 250.0, "height": 20.0},
        "axes": [
            {
                "axes_id": 0,
                "plot_box": {"x": -5.0, "y": 10.0, "width": 16.0, "height": 16.0},
                "x_bounds": [0.0, 1.0],
                "y_bounds": [0.0, 1.0],
                "x_ticks": {
                    "major": [
                        "bad_entry",
                        {"value": "bad", "label": "x"},
                        {"value": float("nan"), "label": "nan"},
                        {"value": 0.0, "label": "VeryLongTickLabelLeft"},
                        {"value": 1.0, "label": "VeryLongTickLabelRight"},
                    ]
                },
                "y_ticks": {"major": []},
            },
            {
                "axes_id": 1,
                "plot_box": {"x": 0.0, "y": 10.0, "width": 0.0, "height": 0.0},
            },
        ],
        "legends": [
            {"box": {"x": 5.0, "y": 5.0, "width": 60.0, "height": 40.0}},
            {"box": {"x": 10.0, "y": 10.0, "width": 60.0, "height": 40.0}},
        ],
        "colorbars": [
            {"box": {"x": 150.0, "y": 10.0, "width": 50.0, "height": 40.0}},
        ],
    }
    insp = _inspect_from_docs(spec_doc, layout_doc)
    assert len(insp["warnings"]) >= 3

    # plotato_inspect on Figure (compact + full + journal/cvd check), JSON string, dict, and errors
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="A")
    res_compact = plotato_inspect(fig, compact=True)
    assert isinstance(res_compact, dict)
    res_str_compact = plotato_inspect(fig.to_json(), compact=True)
    assert isinstance(res_str_compact, dict)
    res_dict_check = plotato_inspect(
        json.loads(fig.to_json()), cvd=True, journal="nature", strict=False
    )
    assert "check" in res_dict_check

    with pytest.raises(TypeError, match="JSON object"):
        plotato_inspect("[1, 2, 3]")
    with pytest.raises(TypeError):
        plotato_inspect(12345)  # type: ignore[arg-type]


def test_codemode_schema_introspection_search_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_codemode_schema resolves targets, properties, bare symbols, search matches, and Python fallback."""
    # _resolve_target on submodule and missing submodule; _resolve_topic_entries with unavailable symbol
    obj, err = _resolve_target("colors:Colormap")
    assert obj is not None and err is None
    obj_m, err_m = _resolve_target("nonexistent_submod_xyz:foo")
    assert obj_m is None and err_m is not None
    res_ok, unavail = _resolve_topic_entries(
        (("missing", "nonexistent_submod_xyz:foo"),)
    )
    assert res_ok == [] and len(unavail) == 1

    # _compact_signature on property with return annotation
    class _Holder:
        @property
        def width(self) -> float:
            return 1.0

    assert _compact_signature(_Holder.width).startswith("property ->")

    # _resolve_exact_symbol edge cases: empty, unknown owner, bare Axes/Figure/plt symbols
    assert _resolve_exact_symbol("   ") is None
    assert _resolve_exact_symbol("unknown.attr") is None
    assert _resolve_exact_symbol("plot")[0] == "Axes.plot"
    assert _resolve_exact_symbol("to_svg")[0] == "Figure.to_svg"
    assert _resolve_exact_symbol("Colormap")[0] == "plt.Colormap"

    # Search with empty query returns overview; non-empty search returns rc/cmap/geo matches
    ov = plotato_schema(query="   ")
    assert ov["package"] == "plotato"
    srch = plotato_schema(query="viridis")
    assert "colormap_matches" in srch
    srch_geo = plotato_schema(query="merc")
    assert "geo_projection_matches" in srch_geo
    srch_rc = plotato_schema(query="font.size")
    assert "rc_matches" in srch_rc

    # Topic lookup with lang="python" attaches idioms
    t_1d = plotato_schema(topic="1d", lang="python")
    assert t_1d["topic"] == "1d"

    # Fallback _build_spec_schema_doc when Rust schema query returns None
    monkeypatch.setattr(
        "plotato._codemode_schema._query_rust_schema", lambda **_kw: None
    )
    fb_spec = _build_spec_schema_doc()
    assert fb_spec["topic"] == "spec" and "top_level_keys" in fb_spec

    # Unavailable submodule schema fallback
    monkeypatch.setattr(
        "plotato._codemode_schema._safe_getattr",
        lambda owner, attr: (
            (None, "unavailable")
            if attr == "bio"
            else (getattr(owner, attr, None), None)
        ),
    )
    sub_unavail = _build_submodule_schema("bio", "compact", 10)
    assert sub_unavail["available"] is False
