"""End-to-end tests for zero-JS standalone HTML interactive controls and PlotatoWidget."""

from __future__ import annotations

import json
import re
from pathlib import Path

import plotato as plt
import pytest
from plotato.widget import HeadlessPlotatoWidget


def _extract_embedded_json(html: str) -> dict:
    match = re.search(
        r'<script[^>]*type="application/json"[^>]*>(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None, "missing embedded application/json payload"
    return json.loads(match.group(1))


def _make_base_figure() -> tuple[plt.Figure, list]:
    fig, axs = plt.subplots(1, 2)
    axs[0].plot([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 2.0, 5.0], label="Signal")
    axs[1].scatter([0.0, 1.0, 2.0, 3.0], [2.0, 4.0, 3.0, 6.0], label="Samples")
    axs[0].format(title="Panel A", xlabel="Time ($t$)", ylabel="Signal ($y$)")
    axs[1].format(title="Panel B", xlabel="Index ($i$)", ylabel="Value ($v$)")
    return fig, axs


def test_zero_controls_when_interactive_absent_and_publication_exports_identical() -> (
    None
):
    fig_plain, _ = _make_base_figure()
    plain_html = fig_plain.to_embed_html()
    assert '<div class="mp-controls"' not in plain_html
    assert ".mp-controls" not in plain_html
    plain_payload = _extract_embedded_json(plain_html)
    assert "interactive" not in plain_payload

    fig_inter, axs = _make_base_figure()
    frames = [
        {
            "at": 0.0,
            "series_deltas": [
                {"ax": axs[0], "series_index": 0, "y": [1.0, 3.0, 2.0, 5.0]}
            ],
            "axes_deltas": [{"ax": axs[0], "ylim": (0.0, 8.0)}],
        },
        {
            "at": 10.0,
            "series_deltas": [
                {"ax": axs[0], "series_index": 0, "y": [2.0, 5.0, 4.0, 7.0]}
            ],
            "axes_deltas": [{"ax": axs[0], "ylim": (0.0, 8.0)}],
        },
    ]
    fig_inter.add_keyframes(
        "sim", frames, slider="t", interpolate=True, lock_bounds=True
    )
    fig_inter.add_toggle("log_y", "Log Y", value=False, bind_scale=(axs[0], "y", "log"))
    fig_inter.add_toggle("show_samples", "Samples", value=True, bind_series=(axs[1], 0))
    fig_inter.link_axes([axs[0], axs[1]], x=True, y=False)
    fig_inter.enable_brush(mode="lasso", linked=True, unselected_alpha=0.25)
    fig_inter.set_control_dock("bottom")

    # Publication static exports must remain byte-for-byte identical.
    assert fig_inter.to_svg() == fig_plain.to_svg()
    assert fig_inter.to_pdf() == fig_plain.to_pdf()
    if hasattr(fig_inter, "to_tiff"):
        assert fig_inter.to_tiff(dpi=150) == fig_plain.to_tiff(dpi=150)


def test_save_standalone_html_and_embed_html_zero_js_controls(tmp_path: Path) -> None:
    fig, axs = _make_base_figure()
    frames = [
        {
            "at": 0.0,
            "series_deltas": [
                {"ax": axs[0], "series_index": 0, "y": [1.0, 3.0, 2.0, 5.0]}
            ],
        },
        {
            "at": 5.0,
            "series_deltas": [
                {"ax": axs[0], "series_index": 0, "y": [2.0, 4.0, 3.5, 6.5]}
            ],
        },
    ]
    fig.add_keyframes("wave", frames, slider="t", interpolate=True, lock_bounds=True)
    fig.add_toggle("log_y", "Log Y", value=False, bind_scale=(axs[0], "y", "log"))
    fig.add_toggle("vis", "Show Samples", value=True, bind_series=(axs[1], 0))
    fig.link_axes([axs[0], axs[1]], x=True, y=False)
    fig.enable_brush(mode="lasso", linked=True, unselected_alpha=0.22)

    out_path = tmp_path / "story.html"
    fig.save(out_path)
    html = out_path.read_text(encoding="utf-8")

    assert html.startswith("<!doctype html>")
    assert 'data-mp-controls="1"' in html
    assert "__plotatoInitControls" in html
    assert "__plotatoRegisterControl" in html
    assert "eval(" not in html

    payload = _extract_embedded_json(html)
    inter = payload["interactive"]
    assert inter["dock"] == "bottom"
    assert len(inter["controls"]) == 3
    assert len(inter["axis_links"]) == 1
    assert inter["brush_config"]["default_mode"] == "lasso"
    assert inter["brush_config"]["unselected_alpha"] == pytest.approx(0.22, abs=1e-4)

    kinds = {tr["kind"] for tr in inter["tracks"]}
    assert "numeric_delta" in kinds
    assert "svg_layer_snapshots" in kinds

    embed_html = fig.to_embed_html()
    assert 'data-mp-controls="1"' in embed_html
    assert "var(--plt-ui-bg)" in embed_html


def test_html_xss_escaping_in_control_labels_and_options() -> None:
    fig, _ = _make_base_figure()
    fig.add_dropdown(
        "mode",
        ["safe", "<b>evil</b></script>"],
        selected="safe",
        label="Mode </script><script>alert(1)</script>",
    )
    html = fig.to_embed_html()
    assert "<script>alert(1)</script>" not in html
    assert "\\u003c/script\\u003e" in html
    assert html.lower().count("</script>") == 2


def test_widget_control_round_trip_and_auto_wired_figure_callbacks() -> None:
    fig, axs = _make_base_figure()
    seen_t: list[object] = []
    seen_sel: list[object] = []
    seen_all: list[dict] = []

    fig.add_slider(
        "t", 0.0, 10.0, step=0.5, value=1.5, on_change=lambda v: seen_t.append(v)
    )
    fig.add_toggle("show", "Show", value=True, bind_series=(axs[1], 0))
    fig.enable_brush(mode="box", linked=True, on_select=lambda ev: seen_sel.append(ev))

    widget = HeadlessPlotatoWidget(fig)
    assert widget.control_values == {"t": 1.5, "show": True}
    assert 'data-mp-controls="1"' in widget.html

    # Wildcard listener receives full control_event dict
    widget.on_control_change("*", lambda ev: seen_all.append(ev))

    # Simulate frontend plotato:control event -> fires auto-wired fig callback & updates traitlets
    widget.dispatch_event(
        "plotato:control",
        {
            "control_id": "t",
            "value": 4.5,
            "state": {"t": 4.5, "show": True},
            "final": True,
        },
    )
    assert widget.control_values["t"] == 4.5
    assert widget.control_event["control_id"] == "t"
    assert seen_t == [4.5]
    assert len(seen_all) == 1 and seen_all[0]["value"] == 4.5

    # Simulate frontend plotato:selection event -> fires auto-wired fig on_select callback
    widget.dispatch_event(
        "plotato:selection",
        {
            "mode": "box",
            "axes_index": 0,
            "indices": [1, 2],
            "points": [
                {"axes_id": 0, "series_idx": 0, "point_idx": 1, "x": 1.0, "y": 3.0}
            ],
        },
    )
    assert len(seen_sel) == 1
    assert seen_sel[0]["indices"] == [1, 2]

    # Python -> frontend push via set_control updates control_values and _control_cmd without recreating HTML
    html_before = widget.html
    widget.set_control("show", False)
    assert widget.control_values["show"] is False
    assert widget._control_cmd["control_id"] == "show"
    assert widget._control_cmd["value"] is False
    assert widget.html == html_before

    # Verify ESM includes plotato:control listener and __plotatoSetControl bridge
    assert "plotato:control" in widget._esm
    assert "__plotatoSetControl" in widget._esm
