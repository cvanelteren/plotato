"""Wave 3 behavioral tests for _external_composite and _external_capture."""

from __future__ import annotations

import json
from types import SimpleNamespace

import matplotlib.figure as mfig
import numpy as np
from PIL import Image
import pytest

import plotato as plt
from plotato._external_capture import (
    ExternalSlotPayload,
    _close_mpl_fig,
    _extract_svg_body_and_viewbox,
    _namespace_svg_ids,
    _resolve_fig_dpi,
    _slot_box_pt,
    embed_matplotlib,
    matplotlib_axes_context,
)
from plotato._external_composite import (
    _find_figure_svg_close_idx,
    _find_matching_svg_close,
    composite_html,
    composite_rgba,
    composite_svg,
    inject_external_overlays_into_json,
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


def test_external_composite_svg_html_rgba_and_json_injection() -> None:
    """composite_svg, composite_html, composite_rgba, and inject_external_overlays_into_json handle all edge cases."""
    # Empty slots return input unchanged
    assert composite_svg("<svg></svg>", {}, "{}") == "<svg></svg>"
    assert composite_html("<html></html>", {}, "{}") == "<html></html>"
    base_rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    assert composite_rgba(base_rgba, {}, "{}", 72.0) is base_rgba
    assert inject_external_overlays_into_json("{}", {}) == "{}"

    # Unclosed / missing </svg> handling
    assert _find_matching_svg_close("<svg><g>", 0) == -1
    lay_ok = json.dumps(
        {
            "axes": [
                {
                    "axes_id": 0,
                    "plot_box": {"x": 0.0, "y": 0.0, "width": 10.0, "height": 10.0},
                }
            ]
        }
    )
    dummy_slot = ExternalSlotPayload(
        axes_id=0,
        box_mode="plot",
        dpi=72.0,
        rgba=np.zeros((4, 4, 4), dtype=np.uint8),
        svg_raw="<svg><rect/></svg>",
    )
    assert composite_svg("no-svg-here", {0: dummy_slot}, lay_ok) == "no-svg-here"
    assert composite_html("no-svg-here", {0: dummy_slot}, lay_ok) == "no-svg-here"

    # _find_figure_svg_close_idx with stage wrapper AND with fallback largest viewBox SVG
    html_stage = (
        '<div class="mp-stage"><svg viewBox="0 0 100 100"><g><svg></svg></g></svg></div>'
        '<svg class="icon" width="12" height="12"></svg>'
    )
    idx_stage = _find_figure_svg_close_idx(html_stage)
    assert html_stage[idx_stage : idx_stage + 6] == "</svg>"

    html_multi = (
        '<svg width="10" height="10"><circle/></svg>'
        '<svg viewBox="0 0 400 300"><rect width="400" height="300"/></svg>'
    )
    idx_vb = _find_figure_svg_close_idx(html_multi)
    assert html_multi[idx_vb : idx_vb + 6] == "</svg>" and idx_vb > 40

    # composite_rgba with negative slot offset (exercises negative crop clipping branch)
    patch_rgba = np.full((12, 12, 4), 255, dtype=np.uint8)
    slot = ExternalSlotPayload(
        axes_id=0,
        box_mode="plot",
        dpi=72.0,
        rgba=patch_rgba,
        svg_raw='<svg viewBox="0 0 12 12"><rect width="12" height="12"/></svg>',
        alpha=0.5,
    )
    layout_neg = {
        "axes": [
            {
                "axes_id": 0,
                "plot_box": {"x": -4.0, "y": -4.0, "width": 12.0, "height": 12.0},
            }
        ]
    }
    comp = composite_rgba(
        np.zeros((20, 20, 4), dtype=np.uint8),
        {0: slot},
        json.dumps(layout_neg),
        dpi=72.0,
    )
    assert comp.shape == (20, 20, 4) and int(comp[0, 0, 3]) > 0

    # pil_for_size cache hit + lazy_renderer + alpha scaling
    calls: list[int] = []
    lazy_slot = ExternalSlotPayload(
        axes_id=0,
        box_mode="plot",
        dpi=72.0,
        rgba=patch_rgba,
        svg_raw="",
        alpha=0.6,
        lazy_renderer=lambda w, h, d: (
            calls.append(1),
            np.full((10, 10, 4), 200, dtype=np.uint8),
        )[1],
    )
    p1 = lazy_slot.pil_for_size(10.0, 10.0, 150.0, 20, 20)
    p2 = lazy_slot.pil_for_size(10.0, 10.0, 150.0, 20, 20)
    assert isinstance(p1, Image.Image) and p1 is p2 and len(calls) == 1


def test_external_capture_helpers_callable_axes_and_context() -> None:
    """_external_capture helpers, embed_matplotlib (callable, Axes, invalid), and matplotlib_axes_context work."""
    with pytest.raises(ValueError, match="not found in solved layout"):
        _slot_box_pt({"axes": []}, 99, "plot")

    assert _namespace_svg_ids("<svg><rect/></svg>", "p_") == "<svg><rect/></svg>"
    body, vb, defs = _extract_svg_body_and_viewbox("plain text without svg")
    assert body == "plain text without svg" and vb is None and defs == ""

    # _close_mpl_fig fallback when plt.close fails
    cleared = []
    _close_mpl_fig(SimpleNamespace(clear=lambda: cleared.append(True)))

    # _resolve_fig_dpi fallback via spec_meta_json and to_json
    f_meta = SimpleNamespace(
        _handle=SimpleNamespace(spec_meta_json=lambda: '{"dpi": 144.0}')
    )
    assert _resolve_fig_dpi(f_meta, None) == 144.0
    f_json = SimpleNamespace(_handle=None, to_json=lambda: '{"dpi": 96.0}')
    assert _resolve_fig_dpi(f_json, None) == 96.0

    # embed_matplotlib with callable source, matplotlib Axes source, and invalid source TypeError
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))

    def _draw_cb(mf: mfig.Figure) -> None:
        a = mf.add_subplot(111)
        a.plot([0.0, 1.0, 2.0], [0.0, 2.0, 1.0], color="#2563eb")

    embed_matplotlib(axs[0], _draw_cb, dpi=72.0)

    mf2 = mfig.Figure(figsize=(3.0, 2.0), dpi=72.0)
    ma2 = mf2.add_subplot(111)
    ma2.scatter([0.0, 1.0], [1.0, 0.0], color="#dc2626")
    embed_matplotlib(axs[1], ma2, dpi=72.0)

    with pytest.raises(TypeError):
        embed_matplotlib(axs[0], "not-a-figure")  # type: ignore[arg-type]

    # Render SVG, HTML, and PNG with embedded external slots
    svg = fig.to_svg()
    html = fig.to_html()
    png = fig.to_png(dpi=72.0)
    assert svg.startswith("<svg") and "<g" in svg
    assert "<svg" in html
    assert png.startswith(b"\x89PNG\r\n\x1a\n")

    # matplotlib_axes_context with projection="polar"
    fig_p, ax_p = plt.subplots(figsize=(3.6, 3.2))
    with matplotlib_axes_context(ax_p, projection="polar", dpi=72.0) as mpl_ax:
        mpl_ax.plot([0.0, 1.5, 3.0], [1.0, 1.5, 1.2])
    assert fig_p.to_svg().startswith("<svg")
