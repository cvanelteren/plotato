"""Adaptive host-theme default for `to_embed_html()` / `PlotatoWidget` (Option C).

Default light figures embed with a transparent outer background and host-aware outer
chrome, while explicit facecolors, dark/tinted themes, standalone `to_html()`, and all
static exports keep their existing opaque behavior.
"""

from __future__ import annotations

import io
import json
import re

import numpy as np
import pytest

import plotato as plt
from plotato.widget import HeadlessPlotatoWidget, render_widget_html

FIG_BG_RE = re.compile(
    r'<rect x="0\.00" y="0\.00" width="[\d.]+" height="[\d.]+" fill="'
)


def _svg_part(html: str) -> str:
    start = html.index("<svg")
    return html[start : html.index("</svg>", start)]


def _payload(html: str) -> dict:
    m = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', html, re.S)
    assert m is not None
    return json.loads(m.group(1))


_ELEM_RE = re.compile(r"<([a-zA-Z]+)\b([^>]*)>([^<]*)")


def _elements(svg: str) -> list[tuple[str, str, str]]:
    """Return ``(tag, attrs, text)`` for every start tag in ``svg``."""
    return _ELEM_RE.findall(svg)


def _texts(svg: str, text: str) -> list[str]:
    """Attributes of every ``<text>``/``<tspan>`` whose content is ``text``."""
    return [
        a for t, a, body in _elements(svg) if t in ("text", "tspan") and body == text
    ]


def _with_color(svg: str, color: str) -> list[tuple[str, str]]:
    return [(t, a) for t, a, _ in _elements(svg) if f'"{color}"' in a]


def _static_ticks(svg: str, axis: str, idx: int = 0) -> str:
    m = re.search(rf'data-mp-static-ticks-{axis}="{idx}">(.*?)</g>', svg, re.S)
    assert m is not None, f"no static {axis} tick group"
    return m.group(1)


def _figure(**kwargs) -> plt.Figure:
    fig, axs = plt.subplots(1, 2, suptitle="Adaptive suptitle", **kwargs)
    x = np.linspace(0.0, 4.0, 24)
    axs[0].plot(x, np.sin(x), label="Inner legend entry")
    axs[0].legend(loc="ur")
    axs[0].text(0.5, 0.5, "inner annotation", transform="axes")
    axs[0].format(title="Left title", xlabel="Time ($t$)", ylabel="Signal ($y$)")
    axs[1].plot(x, np.cos(x), label="Outer legend entry")
    axs[1].legend(loc="r")
    axs[1].format(title="Right title", xlabel="Time ($t$)")
    return fig


def _assert_adaptive(html: str) -> None:
    assert 'data-adaptive="1"' in html
    assert 'data-plotato-theme="auto"' in html
    assert "background: transparent;" in html
    assert "color: inherit;" in html
    svg = _svg_part(html)
    assert FIG_BG_RE.search(svg) is None, "adaptive embed painted a figure background"
    assert 'class="plt-chrome-text"' in svg
    assert 'class="plt-chrome-stroke"' in svg
    payload = _payload(html)
    assert payload["adaptive_theme"] is True
    assert "chrome_inks" not in payload
    assert any(
        ax.get(f"adaptive_{k}")
        for ax in payload["axes"]
        for k in ("x_labels", "y_labels")
    )


def _assert_not_adaptive(html: str) -> None:
    assert 'data-adaptive="1"' not in html
    assert "plt-chrome-" not in _svg_part(html)
    assert "adaptive_theme" not in _payload(html)


def test_default_embed_is_transparent_and_host_adaptive() -> None:
    html = _figure().to_embed_html()
    _assert_adaptive(html)
    # Dark-mode CSS hooks for media query, common host classes, and the runtime probe.
    for hook in (
        "prefers-color-scheme: dark",
        '[data-theme="dark"]',
        '[data-bs-theme="dark"]',
        ".vscode-dark",
        '[data-jp-theme-light="false"]',
        ".jp-mod-dark",
        '[data-plotato-host-theme="dark"]',
        "--plt-ui-bg",
        "--plt-tooltip-bg",
        "--plt-hud-bg",
        "--plt-chrome-fg",
        "--plt-chrome-stroke",
    ):
        assert hook in html, hook
    # Runtime luminance probe + live theme observer.
    assert "data-plotato-host-theme" in html
    assert "MutationObserver" in html
    # PNG downloads keep a publication-white background.
    assert _payload(html)["figure_facecolor"] == "#ffffff"


def test_repr_html_and_quarto_embed_use_adaptive_default() -> None:
    fig = _figure()
    with plt.rc.context(inlineformat="html"):
        html = fig._repr_html_()
    assert html is not None
    _assert_adaptive(html)


def test_outer_chrome_tagged_inner_content_untouched() -> None:
    svg = _svg_part(_figure().to_embed_html())
    for text, tagged in (
        ("Adaptive suptitle", True),
        ("Left title", True),
        ("Right title", True),
        ("Outer legend entry", True),
        ("inner annotation", False),
        ("Inner legend entry", False),
    ):
        els = _texts(svg, text)
        assert els, text
        assert any("plt-chrome-text" in e for e in els) is tagged, (text, els)
    # Series data keeps exact colors (never tagged).
    paths = [a for t, a, _ in _elements(svg) if t == "path"]
    assert paths, "expected series paths in the SVG"
    for a in paths:
        assert "plt-chrome" not in a, a


def test_explicit_user_colors_are_never_adapted() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [1, 3, 2])
    ax.set_ylabel("T", color="#dc143c")
    ax.format(xcolor="#1f4fd1", title="Colors")
    html = fig.to_embed_html()
    _assert_adaptive(html)
    svg = _svg_part(html)
    crimson = _with_color(svg, "#dc143c")
    blue = _with_color(svg, "#1f4fd1")
    assert crimson and blue
    for e in crimson + blue:
        assert "plt-chrome" not in e[1], e


@pytest.mark.parametrize("fc", ["white", "#faf4ec"])
def test_explicit_embed_facecolor_disables_adaptive(fc: str) -> None:
    html = _figure().to_embed_html(facecolor=fc)
    _assert_not_adaptive(html)
    hexval = "#ffffff" if fc == "white" else fc
    assert f"background: {hexval};" in html
    assert FIG_BG_RE.search(_svg_part(html)) is not None


def test_explicit_figure_facecolor_is_respected() -> None:
    fig = _figure()
    fig.set_facecolor("#faf4ec")
    html = fig.to_embed_html()
    _assert_not_adaptive(html)
    assert 'fill="#faf4ec"' in _svg_part(html)

    # Even an explicit white figure facecolor opts out of transparency.
    fig_w = _figure()
    fig_w.set_facecolor("white")
    _assert_not_adaptive(fig_w.to_embed_html())

    fig_kw, ax = plt.subplots(facecolor="#eef2f6")
    ax.plot([0, 1], [0, 1])
    html_kw = fig_kw.to_embed_html()
    _assert_not_adaptive(html_kw)
    assert 'fill="#eef2f6"' in _svg_part(html_kw)


def test_rc_figure_facecolor_is_respected() -> None:
    with plt.rc.context({"figure.facecolor": "#faf4ec"}):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        html = fig.to_embed_html()
    _assert_not_adaptive(html)
    assert 'fill="#faf4ec"' in _svg_part(html)


def test_explicit_dark_theme_kept() -> None:
    html = _figure(theme="dark").to_embed_html()
    _assert_not_adaptive(html)
    assert 'data-plotato-theme="dark"' in html


def test_standalone_to_html_unchanged() -> None:
    html = _figure().to_html()
    assert html.startswith("<!doctype html>")
    _assert_not_adaptive(html)
    assert "background:#ffffff" in html
    assert FIG_BG_RE.search(_svg_part(html)) is not None


def test_static_exports_keep_white_publication_defaults() -> None:
    fig = _figure()
    svg_before = fig.to_svg()
    pdf_before = fig.to_pdf()
    png_before = fig.to_png(dpi=60)
    fig.to_embed_html()  # must not mutate the figure
    assert fig.to_svg() == svg_before
    assert fig.to_pdf() == pdf_before
    assert fig.to_png(dpi=60) == png_before
    assert "plt-chrome-" not in svg_before
    assert FIG_BG_RE.search(svg_before) is not None
    assert 'fill="#ffffff"' in svg_before

    from PIL import Image

    img = Image.open(io.BytesIO(png_before)).convert("RGBA")
    assert img.getpixel((0, 0)) == (255, 255, 255, 255)


def test_widget_uses_adaptive_default_and_facecolor_override() -> None:
    fig = _figure()
    html = render_widget_html(fig)
    _assert_adaptive(html)
    _assert_not_adaptive(render_widget_html(fig, facecolor="white"))

    w = HeadlessPlotatoWidget(fig)
    _assert_adaptive(w.html)
    w.update(fig, facecolor="#faf4ec")
    _assert_not_adaptive(w.html)
    assert "background: #faf4ec;" in w.html
    w.update(fig)  # keeps the explicit override
    assert "background: #faf4ec;" in w.html
    w.update(fig, facecolor=None)  # back to adaptive
    _assert_adaptive(w.html)

    w2 = HeadlessPlotatoWidget(fig, facecolor="white")
    _assert_not_adaptive(w2.html)

    from plotato import widget as widget_mod

    assert "background: transparent;" in widget_mod._CSS
    assert "color: inherit;" in widget_mod._CSS


def test_to_widget_forwards_facecolor(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise Figure.to_widget plumbing without requiring anywidget in the test env.
    from plotato import widget as widget_mod

    monkeypatch.setattr(widget_mod, "PlotatoWidget", HeadlessPlotatoWidget)
    fig = _figure()
    _assert_adaptive(fig.to_widget().html)
    _assert_not_adaptive(fig.to_widget(facecolor="white").html)


# --- Round-2 QA regressions -------------------------------------------------------


def _tagged(attrs: str) -> bool:
    return "plt-chrome" in attrs


def test_broken_axis_falls_back_to_opaque() -> None:
    # B1: broken-axis children carry outer labels that sit on the host background.
    fig, ax = plt.subplots()
    ax.broken_axis(xlims=[(0, 1), (3, 4)]).plot([0, 1, 3, 4], [1, 2, 3, 2])
    html = fig.to_embed_html()
    _assert_not_adaptive(html)
    assert FIG_BG_RE.search(_svg_part(html)) is not None


def test_inset_overhanging_host_face_falls_back_to_opaque() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.inset_axes([0.02, 0.02, 0.3, 0.3]).plot([0, 1], [1, 2])
    _assert_not_adaptive(fig.to_embed_html())


def test_centered_spines_and_labels_are_not_tagged() -> None:
    # B2 / Round 4: interior (centered) active spines fall back to the opaque embed, since
    # zoom/pan can regenerate their labels across the face edge; nothing is tagged.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.format(xspineloc="center", yspineloc="center")
    html = fig.to_embed_html()
    _assert_not_adaptive(html)
    svg = _svg_part(html)
    for axis in "xy":
        group = _static_ticks(svg, axis)
        assert "<text" in group and "<line" in group
        assert "plt-chrome" not in group, axis
    texts = [a for t, a, body in _elements(svg) if t == "text" and body.strip()]
    assert texts and not any(_tagged(a) for a in texts)
    meta = _payload(html)["axes"][0]
    for key in (
        "adaptive_x_ticks",
        "adaptive_x_labels",
        "adaptive_y_ticks",
        "adaptive_y_labels",
    ):
        assert not meta.get(key), key


def _assert_adaptive_shell(html: str) -> None:
    assert 'data-adaptive="1"' in html
    assert _payload(html)["adaptive_theme"] is True
    assert FIG_BG_RE.search(_svg_part(html)) is None


def test_mixed_tick_directions_gate_axes_independently() -> None:
    # B2/B3: inward x ticks stay on the face (untagged); outward y ticks adapt.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.tick_params(axis="x", direction="in")
    html = fig.to_embed_html()
    _assert_adaptive_shell(html)
    svg = _svg_part(html)
    xg, yg = _static_ticks(svg, "x"), _static_ticks(svg, "y")
    x_lines = [a for t, a, _ in _elements(xg) if t == "line"]
    y_lines = [a for t, a, _ in _elements(yg) if t == "line"]
    x_text = [a for t, a, _ in _elements(xg) if t == "text"]
    assert x_lines and y_lines and x_text
    assert not any(_tagged(a) for a in x_lines)
    assert all(_tagged(a) for a in y_lines)
    assert all(_tagged(a) for a in x_text)  # labels are still outside the face
    meta = _payload(html)["axes"][0]
    assert not meta.get("adaptive_x_ticks")
    assert meta["adaptive_x_labels"] is True
    assert meta["adaptive_y_ticks"] is True
    assert meta["adaptive_y_labels"] is True


def test_inset_metadata_is_never_adaptive() -> None:
    # B3: inset ticks regenerated on zoom must keep their original ink.
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    sub = ax.inset_axes([0.45, 0.2, 0.4, 0.4])
    sub.plot([0, 1, 2], [1, 2, 1])
    sub.format(title="Extra", ylabel="ExtraY")
    html = fig.to_embed_html()
    _assert_adaptive_shell(html)
    svg = _svg_part(html)
    for text in ("Extra", "ExtraY"):
        els = _texts(svg, text)
        assert els and not any(_tagged(a) for a in els), text
    payload = _payload(html)
    inset = payload["axes"][0]["insets"][0]
    for key in (
        "adaptive_x_ticks",
        "adaptive_x_labels",
        "adaptive_y_ticks",
        "adaptive_y_labels",
    ):
        assert not inset.get(key), key
    assert payload["axes"][0]["adaptive_x_labels"] is True


def test_tick_params_colors_survive_in_metadata() -> None:
    # B3: zoom regenerates ticks from metadata; independent tick/label colors persist.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.tick_params(axis="x", color="#0000ee", labelcolor="#dd8800")
    html = fig.to_embed_html()
    meta = _payload(html)["axes"][0]
    assert meta["x_tick_color"] == "#0000ee"
    assert meta["x_tick_label_color"] == "#dd8800"
    assert not meta.get("adaptive_x_ticks")
    assert not meta.get("adaptive_x_labels")
    assert meta["adaptive_y_ticks"] is True
    svg = _svg_part(html)
    for color in ("#0000ee", "#dd8800"):
        els = _with_color(svg, color)
        assert els and not any(_tagged(a) for _, a in els), color


def test_legend_swatches_are_never_recolored() -> None:
    # B4: only the outer legend frame and label text adapt; swatches keep exact ink.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1], label="Black", color="black", marker="o")
    ax.bar([0, 1], [1, 2], color="white", label="White")
    ax.legend(loc="r", frameon=True)
    html = fig.to_embed_html()
    _assert_adaptive_shell(html)
    svg = _svg_part(html)
    for label in ("Black", "White"):
        els = _texts(svg, label)
        assert els and all("plt-chrome-text" in a for a in els), label
    circles = [a for t, a, _ in _elements(svg) if t == "circle"]
    assert circles and not any(_tagged(a) for a in circles)
    frames = [a for t, a, _ in _elements(svg) if t == "rect" and "plt-chrome-face" in a]
    assert len(frames) == 1, frames
    white_rects = [
        a
        for t, a, _ in _elements(svg)
        if t == "rect" and 'fill="#ffffff"' in a and "plt-chrome" not in a
    ]
    assert len(white_rects) >= 3  # bars + legend bar swatch keep their exact fill


def test_rc_context_ink_is_never_adapted() -> None:
    # B5: theme_override inks set via rc.context are explicit user choices.
    with plt.rc.context({"title.color": "#123456", "axes.edgecolor": "#008822"}):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.format(title="Rctitle")
        html = fig.to_embed_html()
    svg = _svg_part(html)
    els = _texts(svg, "Rctitle")
    assert els and not any(_tagged(a) for a in els)
    green = _with_color(svg, "#008822")
    assert green and not any(_tagged(a) for _, a in green)


def test_explicit_black_is_never_adapted() -> None:
    # B5: an explicit Some(black) is still explicit.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.set_ylabel("ColorY", color="black")
    ax.set_title("ColorTitle", color="black")
    ax.format(xcolor="black")
    html = fig.to_embed_html()
    _assert_adaptive_shell(html)
    svg = _svg_part(html)
    for text in ("ColorY", "ColorTitle"):
        els = _texts(svg, text)
        assert els and not any(_tagged(a) for a in els), text
    assert "plt-chrome" not in _static_ticks(svg, "x")
    assert "plt-chrome" in _static_ticks(svg, "y")
    meta = _payload(html)["axes"][0]
    assert not meta.get("adaptive_x_ticks") and not meta.get("adaptive_x_labels")
    assert meta["adaptive_y_labels"] is True


def test_composition_preserves_first_figure_facecolor() -> None:
    f, a = plt.subplots(facecolor="white")
    a.plot([0, 1], [0, 1])
    g, b = plt.subplots()
    b.plot([0, 1], [1, 0])
    _assert_not_adaptive((f | g).to_embed_html())
    # Default figures still compose into an adaptive embed.
    f2, _ = plt.subplots()
    g2, _ = plt.subplots()
    _assert_adaptive_shell((f2 | g2).to_embed_html())


@pytest.mark.parametrize("fc", ["none", "transparent"])
def test_transparent_facecolor_png_download_is_not_black(fc: str) -> None:
    html = _figure().to_embed_html(facecolor=fc)
    assert _payload(html)["figure_facecolor"] == "#ffffff"


# --- Round-3 QA regressions -------------------------------------------------------


def _tick_flags(html: str, idx: int = 0) -> dict:
    meta = _payload(html)["axes"][idx]
    return {
        k: bool(meta.get(f"adaptive_{k}"))
        for k in ("x_ticks", "x_labels", "y_ticks", "y_labels")
    }


def _group_tagged(svg: str, axis: str, tag: str) -> list[bool]:
    return [_tagged(a) for t, a, _ in _elements(_static_ticks(svg, axis)) if t == tag]


def test_zero_spines_clamped_to_boundary_are_exterior() -> None:
    # Finding 2: `zero` clamped to the plot edge puts labels on the host background.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.format(xspineloc="zero", yspineloc="zero", xlim=(0, 2), ylim=(0, 2))
    html = fig.to_embed_html()
    svg = _svg_part(html)
    for axis in "xy":
        labels = _group_tagged(svg, axis, "text")
        assert labels and all(labels), axis
    assert _tick_flags(html) == dict.fromkeys(
        ("x_ticks", "x_labels", "y_ticks", "y_labels"), True
    )


def test_zero_spines_inside_the_face_stay_fixed() -> None:
    fig, ax = plt.subplots()
    ax.plot([-1, 0, 1], [0, 1, -1])
    ax.format(xspineloc="zero", yspineloc="zero", xlim=(-2, 2), ylim=(-2, 2))
    html = fig.to_embed_html()
    svg = _svg_part(html)
    for axis in "xy":
        assert "plt-chrome" not in _static_ticks(svg, axis), axis
    assert not any(_tick_flags(html).values())


@pytest.mark.parametrize("side", ["top", "right"])
def test_moving_an_inactive_spine_keeps_adaptation(side: str) -> None:
    # Finding 2: moving a spine without ticks/labels never disables the active sides.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.spines[side].set_position(("axes", 0.5))
    html = fig.to_embed_html()
    _assert_adaptive_shell(html)
    svg = _svg_part(html)
    flags = _tick_flags(html)
    for axis in "xy":
        labels = _group_tagged(svg, axis, "text")
        assert labels and all(labels), (side, axis)
        assert flags[f"{axis}_labels"] and flags[f"{axis}_ticks"], (side, axis)
    # The moved spine sits on the face and keeps its ink; the three edge spines adapt.
    moved = [
        a
        for t, a, _ in _elements(svg)
        if t == "line" and 'stroke-linecap="square"' in a and _tagged(a)
    ]
    assert len(moved) == 3, moved


@pytest.mark.parametrize("side", ["bottom", "left"])
def test_moving_an_active_spine_inside_falls_back(side: str) -> None:
    # Round 4: an active tick/label side moved onto the face makes the embed opaque.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.spines[side].set_position(("axes", 0.5))
    _assert_not_adaptive(fig.to_embed_html())


@pytest.mark.parametrize("fc", ["#faf4ec", "white"])
def test_explicit_outer_legend_frame_is_preserved(fc: str) -> None:
    # Finding 3: an explicit painted frame stays painted, and its text keeps original ink.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1], label="Series")
    ax.legend(loc="r", frameon=True, framealpha=1.0, facecolor=fc)
    html = fig.to_embed_html()
    _assert_adaptive_shell(html)
    svg = _svg_part(html)
    hexval = "#ffffff" if fc == "white" else fc
    frames = [
        a
        for t, a, _ in _elements(svg)
        if t == "rect" and f'fill="{hexval}"' in a and "stroke=" in a
    ]
    assert frames and not any("plt-chrome-face" in a for a in frames)
    els = _texts(svg, "Series")
    assert els and not any(_tagged(a) for a in els)


def test_default_outer_legend_frame_and_text_still_adapt() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1], label="Series")
    ax.legend(loc="r", frameon=True)
    svg = _svg_part(fig.to_embed_html())
    assert sum("plt-chrome-face" in a for t, a, _ in _elements(svg) if t == "rect") == 1
    assert all("plt-chrome-text" in a for a in _texts(svg, "Series"))


def test_colorbar_roles_are_gated_independently() -> None:
    # Finding 4: an rc edge color keeps the outline fixed while ticks and text adapt.
    with plt.rc.context({"axes.edgecolor": "#008822"}):
        fig, ax = plt.subplots()
        ax.colorbar(ax.imshow(np.arange(16).reshape(4, 4)), loc="r", label="Scale")
        html = fig.to_embed_html()
    svg = _svg_part(html)
    green = _with_color(svg, "#008822")
    assert green and not any(_tagged(a) for _, a in green)
    scale = _texts(svg, "Scale")
    assert scale and all("plt-chrome-text" in a for a in scale)
    seg = svg[svg.index("cb-grad-0)") :]
    cb_labels = [
        a
        for t, a, body in _elements(seg)
        if t == "text" and body.strip() in {"0", "5", "10", "15"}
    ]
    assert cb_labels and all("plt-chrome-text" in a for a in cb_labels)
    cb_ticks = [a for t, a, _ in _elements(seg) if t == "line"]
    assert cb_ticks and any("plt-chrome-stroke" in a for a in cb_ticks)


def test_colorbar_default_outline_adapts() -> None:
    fig, ax = plt.subplots()
    ax.colorbar(ax.imshow(np.arange(16).reshape(4, 4)), loc="r", label="Scale")
    svg = _svg_part(fig.to_embed_html())
    grad = [a for t, a, _ in _elements(svg) if t == "rect" and "cb-grad-0)" in a]
    assert grad and all("plt-chrome-stroke" in a for a in grad)


@pytest.mark.parametrize(
    "labels", [["Long tick", "Long label"], ["Long tick label", "Long other label"]]
)
def test_inset_with_long_tick_labels_falls_back(labels) -> None:
    # Finding 5: measured inset text that reaches the host background forces opaque.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    sub = ax.inset_axes([0.20, 0.25, 0.4, 0.4], indicate_zoom=False)
    sub.plot([0, 1], [1, 2])
    sub.set_yticks([1, 2], labels=labels)
    _assert_not_adaptive(fig.to_embed_html())


def test_inset_with_short_labels_stays_adaptive() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    sub = ax.inset_axes([0.20, 0.25, 0.4, 0.4], indicate_zoom=False)
    sub.plot([0, 1], [1, 2])
    _assert_adaptive_shell(fig.to_embed_html())


def test_nested_inset_overhang_falls_back() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    sub = ax.inset_axes([0.4, 0.2, 0.5, 0.5], indicate_zoom=False)
    sub.plot([0, 1], [1, 2])
    inner = sub.inset_axes([0.02, 0.02, 0.4, 0.4], indicate_zoom=False)
    inner.plot([0, 1], [1, 2])
    inner.set_yticks([1, 2], labels=["Very long nested", "Long nested label"])
    _assert_not_adaptive(fig.to_embed_html())


# --- Headless Chromium -------------------------------------------------------------

_CHROMIUM = "/usr/bin/chromium"

_OBSERVER_SHIM = """<script>
window.created=0;window.active=0;const MO=MutationObserver;
window.MutationObserver=class extends MO{constructor(fn){super(fn);
this.__plt=new Error().stack.includes('__plotatoInitEmbed');
if(this.__plt){window.created++;window.active++}}
disconnect(){if(this.__plt&&!this.__gone){this.__gone=1;window.active--}super.disconnect()}}
</script>"""


@pytest.fixture(scope="module")
def chromium():
    sync_api = pytest.importorskip("playwright.sync_api")
    import os

    if not os.path.exists(_CHROMIUM):
        pytest.skip("system chromium not available")
    with sync_api.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=_CHROMIUM, headless=True)
        yield browser
        browser.close()


def _open(browser, fragment: str, body_attrs: str = "", css: str = ""):
    page = browser.new_page(viewport={"width": 900, "height": 800})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_content(
        "<!doctype html><meta charset='utf-8'>"
        + _OBSERVER_SHIM
        + "<style>body{margin:0}.day{background:#faf4ec;color:#423224}"
        ".night{background:#121418;color:#eeeeee}"
        + css
        + f"</style><body {body_attrs}><div id='outer'><section id='host' class='day'>"
        + fragment
        + "</section></div></body>"
    )
    page.wait_for_timeout(150)
    return page, errors


def _host_theme(page) -> str:
    return page.evaluate(
        "document.querySelector('.plotato-embed').dataset.plotatoHostTheme"
    )


def _chrome_fill(page) -> str:
    return page.evaluate(
        "getComputedStyle(document.querySelector('.plotato-embed svg .plt-chrome-text')).fill"
    )


def test_chromium_nested_live_theme_toggle(chromium) -> None:
    # B6: the observer watches the whole ancestor chain, not just <html>/<body>.
    page, errors = _open(chromium, _figure().to_embed_html())
    try:
        assert _host_theme(page) == "light"
        light_fill = _chrome_fill(page)
        page.eval_on_selector("#host", "e=>e.className='night'")
        page.wait_for_timeout(150)
        assert _host_theme(page) == "dark"
        assert _chrome_fill(page) != light_fill
        # Toggle an outer (non-parent) ancestor too.
        page.eval_on_selector("#host", "e=>e.className=''")
        page.eval_on_selector("#outer", "e=>e.className='day'")
        page.wait_for_timeout(150)
        assert _host_theme(page) == "light"
        assert _chrome_fill(page) == light_fill
        assert errors == []
    finally:
        page.close()


def test_chromium_dark_os_without_painted_ancestor_is_legible(chromium) -> None:
    page = chromium.new_page(color_scheme="dark")
    try:
        page.set_content(
            "<!doctype html><body data-theme='light'>"
            + _figure().to_embed_html()
            + "</body>"
        )
        page.wait_for_timeout(150)
        assert _host_theme(page) == "dark"
    finally:
        page.close()


def test_chromium_inset_and_tick_colors_survive_zoom(chromium) -> None:
    # B3: zoomed ticks follow per-axis metadata.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.tick_params(axis="x", color="#0000ee", labelcolor="#dd8800")
    sub = ax.inset_axes([0.45, 0.2, 0.4, 0.4])
    sub.plot([0, 1, 2], [1, 2, 1])
    page, errors = _open(chromium, fig.to_embed_html(), css="#host{background:#121418}")
    try:
        page.eval_on_selector("#host", "e=>e.className='night'")
        page.wait_for_timeout(150)

        def zoom_at(inset: bool) -> list:
            box = page.evaluate(
                """(inset)=>{let r=document.querySelector('.plotato-embed'),s=r.querySelector('svg'),
                b=s.getBoundingClientRect(),m=JSON.parse(r.querySelector('script[type="application/json"]').textContent),
                a=m.axes[0],p=(inset?a.insets[0]:a).plot_box,kx=b.width/m.figure_width_pt,ky=b.height/m.figure_height_pt,
                f=inset?0.5:0.2;  // main axes: top-left quadrant, clear of the inset
                return [b.x+(p.x+p.width*f)*kx,b.y+(p.y+p.height*f)*ky]}""",
                inset,
            )
            page.mouse.move(*box)
            page.mouse.wheel(0, -400)
            page.wait_for_timeout(200)
            return page.evaluate(
                """()=>[...document.querySelectorAll('[data-mp-dyn-ax]')].map(e=>({ax:e.dataset.mpDynAx,
                tagged:e.querySelectorAll('[class*=plt-chrome]').length,
                fills:[...new Set([...e.querySelectorAll('text')].map(t=>getComputedStyle(t).fill))],
                strokes:[...new Set([...e.querySelectorAll('line')].map(t=>getComputedStyle(t).stroke))]}))"""
            )

        main = {d["ax"]: d for d in zoom_at(False)}["0"]
        assert "rgb(221, 136, 0)" in main["fills"]  # x label color kept
        assert "rgb(0, 0, 238)" in main["strokes"]  # x tick color kept
        assert main["tagged"] > 0  # y axis still adapts
        page.locator('[data-mp-action="reset"]').first.click()
        inset = {d["ax"]: d for d in zoom_at(True)}["1"]
        assert inset["fills"] and inset["tagged"] == 0
        assert set(inset["fills"]) == {"rgb(0, 0, 0)"}
        assert errors == []
    finally:
        page.close()


def test_chromium_observers_released_on_dispose_and_removal(chromium) -> None:
    # B6: dispose() and unmanaged DOM removal both disconnect the theme observer.
    page, errors = _open(chromium, _figure().to_embed_html())
    try:
        assert page.evaluate("[created, active]") == [1, 1]
        page.evaluate("document.querySelector('.plotato-embed').__plotatoDispose()")
        assert page.evaluate("active") == 0
    finally:
        page.close()

    # Removal alone (no later theme/attribute event) must release the observer and the
    # prefers-color-scheme listener: once for the embed itself, once for a containing subtree.
    for target in (".plotato-embed", "#outer"):
        page, errors = _open(chromium, _figure().to_embed_html())
        try:
            page.wait_for_timeout(200)  # let the late theme check settle first
            assert page.evaluate("active") == 1
            page.evaluate(f"document.querySelector('{target}').remove()")
            page.wait_for_timeout(50)
            assert page.evaluate("active") == 0, target
            assert errors == []
        finally:
            page.close()


def test_chromium_media_listener_released_on_removal(chromium) -> None:
    page = chromium.new_page()
    try:
        page.set_content(
            "<!doctype html><script>window.mql=0;const mm=window.matchMedia.bind(window);"
            "window.matchMedia=q=>{const m=mm(q),a=m.addEventListener.bind(m),r=m.removeEventListener.bind(m);"
            "m.addEventListener=(t,f)=>{window.mql++;a(t,f)};m.removeEventListener=(t,f)=>{window.mql--;r(t,f)};return m}"
            "</script><body><section>" + _figure().to_embed_html() + "</section></body>"
        )
        page.wait_for_timeout(200)
        assert page.evaluate("mql") == 1
        page.evaluate("document.querySelector('section').remove()")
        page.wait_for_timeout(50)
        assert page.evaluate("mql") == 0
    finally:
        page.close()


def test_chromium_reinserted_embed_is_not_disposed(chromium) -> None:
    # Moving an embed synchronously (remove + re-append) keeps it alive.
    page, errors = _open(chromium, _figure().to_embed_html())
    try:
        page.wait_for_timeout(200)
        page.evaluate(
            "(()=>{const e=document.querySelector('.plotato-embed');e.remove();document.body.append(e)})()"
        )
        page.wait_for_timeout(50)
        assert page.evaluate("active") == 1
        assert errors == []
    finally:
        page.close()


# --- Round-4 QA regressions -------------------------------------------------------

_TEXT_PLACEMENT_JS = """() => {
  const root = document.querySelector('.plotato-embed'), svg = root.querySelector('svg');
  const m = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
  const b = m.axes[0].plot_box, r = svg.getBoundingClientRect();
  const kx = r.width / m.figure_width_pt, ky = r.height / m.figure_height_pt;
  const face = {l: r.left + kx * b.x, t: r.top + ky * b.y,
                r: r.left + kx * (b.x + b.width), b: r.top + ky * (b.y + b.height)};
  const out = [];
  for (const e of svg.querySelectorAll('text')) {
    const t = e.getBoundingClientRect();
    if (!t.width || !/[0-9]/.test(e.textContent)) continue;
    const inside = t.left >= face.l - 1 && t.right <= face.r + 1 && t.top >= face.t - 1 && t.bottom <= face.b + 1;
    const outside = t.right <= face.l + 1 || t.left >= face.r - 1 || t.bottom <= face.t + 1 || t.top >= face.b - 1;
    out.push([inside ? 'inside' : outside ? 'outside' : 'straddle', getComputedStyle(e).fill]);
  }
  return out;
}"""

_DARK = "rgb(0, 0, 0)"


def _placements_before_and_after_zoom(
    chromium, fig, clicks: int = 1
) -> tuple[bool, list, list]:
    page, errors = _open(chromium, fig.to_embed_html(), css="#host{background:#121418}")
    try:
        page.eval_on_selector("#host", "e=>e.className='night'")
        page.wait_for_timeout(150)
        adaptive = page.evaluate(
            "document.querySelector('.plotato-embed').dataset.adaptive === '1'"
        )
        before = page.evaluate(_TEXT_PLACEMENT_JS)
        for _ in range(clicks):
            page.locator('[data-mp-action="zoom-in"]').first.click()
            page.wait_for_timeout(120)
        after = page.evaluate(_TEXT_PLACEMENT_JS)
        assert errors == []
        return adaptive, before, after
    finally:
        page.close()


def _assert_legible_on_dark(placements: list) -> None:
    # On an adaptive embed over a dark host: exterior labels are light, interior ones keep
    # dark ink on the white face, and nothing straddles the face edge.
    assert placements
    for where, fill in placements:
        assert where != "straddle", placements
        if where == "outside":
            assert fill != _DARK, placements


@pytest.mark.parametrize("lims", [((-0.05, 2), (-0.05, 2)), (None, None)])
def test_chromium_zero_spine_near_boundary_falls_back(chromium, lims) -> None:
    # Round 3 finding 1: `zero` a few points inside the face pushes labels onto the host.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    kw = {"xspineloc": "zero", "yspineloc": "zero"}
    if lims[0] is not None:
        kw.update(xlim=lims[0], ylim=lims[1])
    ax.format(**kw)
    _assert_not_adaptive(fig.to_embed_html())
    adaptive, before, after = _placements_before_and_after_zoom(chromium, fig)
    assert not adaptive
    # Opaque embed: every label keeps its dark ink on the painted white figure.
    assert {f for _, f in before + after} == {_DARK}


def test_chromium_zero_spine_on_boundary_stays_adaptive(chromium) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    ax.format(xspineloc="zero", yspineloc="zero", xlim=(0, 2), ylim=(0, 2))
    adaptive, before, after = _placements_before_and_after_zoom(chromium, fig)
    assert adaptive
    _assert_legible_on_dark(before)
    _assert_legible_on_dark(after)
    assert any(w == "outside" for w, _ in before)


@pytest.mark.parametrize(
    ("axis", "moved"), [("x", "top"), ("y", "right"), ("x", "bottom"), ("y", "left")]
)
def test_chromium_two_sides_one_moved_inside_falls_back(
    chromium, axis: str, moved: str
) -> None:
    # Round 3/4: with both sides active, moving either one onto the face makes zoomed interior
    # endpoint labels able to cross the face edge, so the embed stays opaque (21:1 contrast).
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    if axis == "x":
        ax.format(xtickloc="both", xticklabelloc="both")
    else:
        ax.format(ytickloc="both", yticklabelloc="both")
    ax.spines[moved].set_position(("axes", 0.5))
    _assert_not_adaptive(fig.to_embed_html())
    adaptive, before, after = _placements_before_and_after_zoom(chromium, fig, clicks=2)
    assert not adaptive
    assert before and after
    assert {f for _, f in before + after} == {_DARK}


@pytest.mark.parametrize(
    "fmt", [{"yspineloc": "zero"}, {"yspineloc": "center"}, {"xspineloc": "zero"}]
)
def test_chromium_interior_zero_spine_is_opaque_through_zoom(
    chromium, fmt: dict
) -> None:
    # Round 4: `yspineloc="zero"` on x in [-1, 1]; two zoom clicks used to push regenerated
    # endpoint labels past the face edge in dark ink. The embed now stays opaque throughout.
    fig, ax = plt.subplots()
    ax.plot([-1, 0, 1], [-1, 2, 1])
    ax.format(**fmt)
    _assert_not_adaptive(fig.to_embed_html())
    adaptive, before, after = _placements_before_and_after_zoom(chromium, fig, clicks=2)
    assert not adaptive
    assert before and after
    assert {f for _, f in before + after} == {_DARK}


def test_inset_with_panel_falls_back() -> None:
    # Round 3 caveat: spec panels on an inset are not modelled, so stay opaque.
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    sub = ax.inset_axes([0.20, 0.25, 0.4, 0.4], indicate_zoom=False)
    sub.plot([0, 1], [1, 2])
    sub.panel_axes("r", width=0.3).plot([0, 1], [1, 2])
    _assert_not_adaptive(fig.to_embed_html())


def test_chromium_inset_with_panel_falls_back(chromium) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 2, 1])
    sub = ax.inset_axes([0.20, 0.25, 0.4, 0.4], indicate_zoom=False)
    sub.plot([0, 1], [1, 2])
    sub.panel_axes("r", width=0.3).plot([0, 1], [1, 2])
    adaptive, before, _ = _placements_before_and_after_zoom(chromium, fig)
    assert not adaptive
    assert {f for _, f in before} == {_DARK}
