"""Tests for the unified Rust-backed Code Mode adapter, live discovery, and patch iteration."""

from __future__ import annotations

import base64
import json

import pytest
from plotato.axes import Axes
from plotato.codemode import (
    _TOPIC_SPECS,
    CodeModeServer,
    _resolve_target,
    plotato_exec,
    plotato_inspect,
    plotato_schema,
)
from plotato.figure import Figure


def test_every_topic_spec_symbol_resolves_cleanly() -> None:
    """Every curated symbol in _TOPIC_SPECS must resolve to a live Plotato object."""
    missing: list[str] = []
    for topic, (_desc, entries) in _TOPIC_SPECS.items():
        for label, ref in entries:
            obj, err = _resolve_target(ref)
            if obj is None:
                missing.append(f"{topic}: {label} ({ref}) -> {err}")
    assert not missing, "Unresolved symbols in _TOPIC_SPECS:\n" + "\n".join(missing)


def test_v080_v090_apis_are_cataloged() -> None:
    """Verify key v0.8.0/v0.9.0 APIs are represented across _TOPIC_SPECS."""
    all_labels = {
        label for (_desc, entries) in _TOPIC_SPECS.values() for (label, _ref) in entries
    }
    required = {
        "Axes.mesh",
        "Axes.points3d",
        "Axes.volume",
        "Axes.isosurface",
        "Axes.image_cube",
        "plt.ggplot",
        "plt.aes",
        "plt.geom_point",
        "plt.geom_line",
        "plt.cf_plot",
        "Figure.add_slider",
        "Figure.add_toggle",
        "Figure.add_dropdown",
        "Figure.add_custom_control",
        "Figure.link_axes",
        "Figure.link_cameras",
        "Axes.geo_stipple",
        "Axes.pressure_section",
        "Axes.hovmoller",
        "Axes.weather_front",
        "Axes.beachball",
        "Axes.stratigraphic_column",
        "Axes.add_basemap",
        "plt.DisplayList",
        "plt.PlotRecipe",
        "Axes.add_recipe",
        "plt.register_recipe",
        "plt.register_colormap",
        "plt.PlotatoError",
    }
    assert required.issubset(all_labels), f"Missing: {sorted(required - all_labels)}"


def test_schema_search_auto_discovers_live_uncataloged_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plotato_schema(search=...) must auto-scan live Axes/Figure/plt symbols not in _TOPIC_SPECS."""

    def _dynamic_axes_helper(self: Axes, scale: float = 1.0) -> None:
        """Dynamic uncataloged Axes helper for live discovery test."""
        del self, scale

    def _dynamic_fig_helper(self: Figure, tag: str = "x") -> None:
        """Dynamic uncataloged Figure helper for live discovery test."""
        del self, tag

    monkeypatch.setattr(
        Axes, "zzz_live_axes_probe", _dynamic_axes_helper, raising=False
    )
    monkeypatch.setattr(
        Figure, "zzz_live_fig_probe", _dynamic_fig_helper, raising=False
    )

    ax_res = plotato_schema(search="zzz_live_axes_probe")
    assert ax_res["returned"] >= 1
    assert any(m["symbol"] == "Axes.zzz_live_axes_probe" for m in ax_res["matches"])

    fig_res = plotato_schema(search="zzz_live_fig_probe")
    assert fig_res["returned"] >= 1
    assert any(m["symbol"] == "Figure.zzz_live_fig_probe" for m in fig_res["matches"])

    # Also discovers existing public plt.__all__ entries automatically
    plt_res = plotato_schema(search="register_backend")
    assert any(m["symbol"] == "plt.register_backend" for m in plt_res["matches"])

    with pytest.raises(ValueError):
        plotato_schema(query="violin", search="bar")


def test_schema_delegates_rust_topics_and_multi_language_idioms() -> None:
    """Rust-derived topics and non-Python lang queries delegate cleanly to plotato-mcp."""
    for lang in ("json", "python", "rust", "julia", "r", "ts"):
        doc = plotato_schema(topic="layers", lang=lang)
        assert doc["topic"] == "layers"
        assert doc["lang"] == lang
        assert doc["count"] == 5
        assert isinstance(doc["idioms"], dict)

    controls = plotato_schema(topic="controls")
    assert controls["topic"] == "controls"
    assert controls["count"] == 4
    assert {v["kind"] for v in controls["variants"]} == {
        "slider",
        "toggle",
        "dropdown",
        "custom",
    }

    dl = plotato_schema(topic="display_list")
    assert dl["topic"] == "display_list"
    assert dl["count"] == 11

    series = plotato_schema(topic="series")
    assert series["topic"] == "series"
    assert len(series["variants"]) == 27


def test_patch_and_figure_id_iteration_in_python_codemode() -> None:
    """Incremental RFC 6902 patch + figure_id works via CodeModeServer and standalone plotato_exec."""
    server = CodeModeServer(allow_file_write=False)

    base = server.call_tool(
        "plotato_exec",
        {
            "code": (
                "fig, ax = plt.subplots(figsize=(4.2, 3.0))\n"
                "ax.plot([0, 1, 2], [1, 2, 4], label='Model')\n"
                "ax.format(title='Initial Title', xlabel='Time ($t$)', ylabel='Value ($y$)')"
            ),
            "fmt": "svg",
        },
    )
    fid1 = base["figure_id"]
    assert "Initial Title" in base["text"]

    # Patch title in ~15 tokens without resending the full FigureSpec
    patched = server.call_tool(
        "plotato_exec",
        {
            "figure_id": fid1,
            "patch": [
                {
                    "op": "replace",
                    "path": "/axes/0/config/title",
                    "value": "Patched Title",
                }
            ],
            "fmt": "svg",
            "include_qa": True,
        },
    )
    fid2 = patched["figure_id"]
    assert fid2 != fid1
    assert patched["parent_figure_id"] == fid1
    assert patched["patch_ops"] == 1
    assert "Patched Title" in patched["text"]
    assert isinstance(patched["qa"], dict) and "score" in patched["qa"]

    # Original cached figure_id remains immutable
    orig_rerender = server.call_tool(
        "plotato_exec",
        {"figure_id": fid1, "fmt": "svg"},
    )
    assert orig_rerender["figure_id"] == fid1
    assert "Initial Title" in orig_rerender["text"]

    # Standalone plotato_exec(spec=..., patch=...) with single-op dict convenience
    spec_doc = json.loads(server.get_cached_spec(fid1))
    standalone = plotato_exec(
        spec=spec_doc,
        patch={"op": "replace", "path": "/axes/0/config/title", "value": "Single Op"},
        fmt="svg",
    )
    assert standalone["patch_ops"] == 1
    assert "Single Op" in standalone["text"]

    # Compact inspection delegates to Rust plotato-mcp
    compact = server.call_tool(
        "plotato_inspect",
        {"figure_id": fid2, "cvd": True, "compact": True},
    )
    assert compact["ok"] is True
    assert compact["figure_id"] == fid2
    assert compact["axes"][0]["title"] == "Patched Title"


def test_exec_grammar_display_list_compose_and_tiff_via_rust_core() -> None:
    """Python codemode delegates grammar, display_list, compose, and TIFF directly to Rust."""
    server = CodeModeServer(allow_file_write=False)

    gram = server.call_tool(
        "plotato_exec",
        {
            "grammar": {
                "aes": {"x": "x", "y": "y"},
                "layers": [{"geom": "line"}],
                "labels": {"title": "Py Grammar Bridge"},
            },
            "data": {"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 2.0]},
            "fmt": "svg",
        },
    )
    assert "Py Grammar Bridge" in gram["text"]
    fid_g = gram["figure_id"]

    dl = server.call_tool(
        "plotato_exec",
        {
            "figure_id": fid_g,
            "display_list": {
                "commands": [
                    {
                        "Text": {
                            "x": 0.5,
                            "y": 0.5,
                            "text": "DL Tag",
                            "space": "AxesFraction",
                        }
                    }
                ]
            },
            "fmt": "svg",
        },
    )
    assert "DL Tag" in dl["text"]
    fid_dl = dl["figure_id"]

    comp = server.call_tool(
        "plotato_exec",
        {
            "compose": {"figures": [fid_g, fid_dl], "abc": "(a)"},
            "fmt": "tiff",
            "dpi": 96.0,
        },
    )
    assert comp["output_format"] == "tiff"
    assert comp["mime_type"] == "image/tiff"
    raw_tiff = base64.b64decode(comp["data_base64"])
    assert raw_tiff[:4] == b"II\x2a\x00"

    compact_direct = plotato_inspect(
        json.loads(server.get_cached_spec(fid_g)),
        cvd=True,
        compact=True,
    )
    assert compact_direct["ok"] is True
    assert compact_direct["axes_count"] == 1
