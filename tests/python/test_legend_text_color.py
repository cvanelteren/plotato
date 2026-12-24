"""Legend label / title text color support (`rc["text.color"]`, `labelcolor=`, and live
`leg.get_texts()[i].set_color(...)` / `get_title().set_color(...)`).

Regression for the SVG export quirk where legend `<text>` elements always serialized with
`fill="#000000"` even when `rc["text.color"]` or `leg.get_texts()[i].set_color(...)` asked
for a light color (dark-theme SVGs).
"""

from __future__ import annotations

import io
import json
import re

import numpy as np
import pytest

import plotato as plt

LIGHT = "#e6e6e6"
PINK = "#ff00aa"
TEAL = "#00aabb"
GOLD = "#ffcc00"

_ELEM_RE = re.compile(r"<([a-zA-Z]+)\b([^>]*)>([^<]*)")


@pytest.fixture(autouse=True)
def _isolated_rc():
    with plt.rc.context():
        yield


def _svg_part(html: str) -> str:
    start = html.index("<svg")
    return html[start : html.index("</svg>", start)]


def _text_attrs(svg: str, text: str) -> list[str]:
    """Attributes of every ``<text>``/``<tspan>`` whose content is exactly ``text``."""
    return [
        a
        for t, a, body in _ELEM_RE.findall(svg)
        if t in ("text", "tspan") and body == text
    ]


def _fill(svg: str, text: str) -> str:
    attrs = _text_attrs(svg, text)
    assert attrs, f"no <text> element for {text!r}"
    fills = {m for a in attrs for m in re.findall(r'fill="(#[0-9a-fA-F]+)"', a)}
    assert len(fills) == 1, (text, attrs)
    return fills.pop().lower()


def _two_line_axes(labels=("Alpha", "Beta"), **subplots_kw):
    fig, ax = plt.subplots(**subplots_kw)
    x = np.linspace(0.0, 1.0, 5)
    ax.plot(x, x, label=labels[0], color="#1f77b4")
    ax.plot(x, 1 - x, label=labels[1], color="#d62728")
    return fig, ax


# ── Exact user reproducer ────────────────────────────────────────────────────


def test_user_reproducer_rc_text_color_before_subplots() -> None:
    plt.rc["text.color"] = LIGHT
    fig, ax = _two_line_axes()
    leg = ax.legend()
    texts = leg.get_texts()
    assert [t.get_text() for t in texts] == ["Alpha", "Beta"]
    assert [t.get_color() for t in texts] == [LIGHT, LIGHT]
    texts[0].set_color(GOLD)
    svg = fig.to_svg()
    assert _fill(svg, "Alpha") == GOLD
    assert _fill(svg, "Beta") == LIGHT
    for lbl in ("Alpha", "Beta"):
        assert all('fill="#000000"' not in a for a in _text_attrs(svg, lbl))


def test_user_reproducer_rc_text_color_after_subplots() -> None:
    fig, ax = _two_line_axes()
    plt.rc["text.color"] = LIGHT
    ax.legend()
    ax.get_texts()[1].set_color(TEAL)
    svg = fig.to_svg()
    assert _fill(svg, "Alpha") == LIGHT
    assert _fill(svg, "Beta") == TEAL


def test_rc_to_theme_override_label_and_title_color_mapping() -> None:
    assert plt.rc.to_theme_override() == {}
    with plt.rc.context({"text.color": "white"}):
        ov = plt.rc.to_theme_override()
        assert ov["label_color"] == "#ffffff"
        assert ov["title_color"] == "#ffffff"
    with plt.rc.context({"text.color": "white", "label.color": "red"}):
        ov = plt.rc.to_theme_override()
        assert ov["label_color"] == "#ff0000"
        assert ov["title_color"] == "#ffffff"
    with plt.rc.context({"text.color": "white", "title.color": "blue"}):
        ov = plt.rc.to_theme_override()
        assert ov["label_color"] == "#ffffff"
        assert ov["title_color"] == "blue"
    with plt.rc.context({"axes.labelcolor": (0.0, 1.0, 0.0)}):
        assert plt.rc.to_theme_override()["label_color"] == "#00ff00"
    assert plt.rc.to_theme_override() == {}


def test_rc_text_color_recolors_axis_labels_and_legend_title() -> None:
    plt.rc["text.color"] = LIGHT
    fig, ax = _two_line_axes()
    ax.format(xlabel="Time ($t$)")
    ax.legend(title="Legend title")
    svg = fig.to_svg()
    assert _fill(svg, "Legend title") == LIGHT
    assert _fill(svg, "Alpha") == LIGHT


# ── get_texts / get_title / get_legend wiring ────────────────────────────────


def test_axes_get_legend_live_proxy_and_title() -> None:
    fig, ax = _two_line_axes()
    assert ax.get_legend() is None
    ax.legend(title="Legend title")
    leg = ax.get_legend()
    assert leg is not None
    assert [t.get_text() for t in leg.get_texts()] == ["Alpha", "Beta"]
    assert len(leg.legend_handles) == 2
    assert len(leg.get_lines()) + len(leg.get_patches()) == 2
    leg.get_texts()[1].set_color(PINK)
    title = leg.get_title()
    assert title.get_text() == "Legend title"
    title.set_color(TEAL)
    assert title.get_color() == TEAL
    svg = fig.to_svg()
    assert _fill(svg, "Beta") == PINK
    assert _fill(svg, "Legend title") == TEAL
    assert _fill(svg, "Alpha") == "#000000"
    # Axes.get_title() is still the axes title string.
    assert isinstance(ax.get_title(), str)


def test_figure_legend_get_texts_and_get_legend_title() -> None:
    fig, axs = plt.subplots(ncols=2)
    axs[0].plot([0, 1], [0, 1], label="Left")
    axs[1].plot([0, 1], [1, 0], label="Right")
    assert fig.get_legend() is None
    assert fig.get_texts() == []
    leg = fig.legend(loc="b", title="Fig title")
    assert leg is fig
    texts = leg.get_texts()
    assert [t.get_text() for t in texts] == ["Left", "Right"]
    texts[0].set_color(PINK)
    fig.get_legend().get_title().set_color(GOLD)
    fig.get_legend().get_texts()[1].set_color(TEAL)
    svg = fig.to_svg()
    assert _fill(svg, "Left") == PINK
    assert _fill(svg, "Right") == TEAL
    assert _fill(svg, "Fig title") == GOLD


@pytest.mark.parametrize("which", ["catlegend", "entrylegend"])
def test_semantic_legend_proxies_are_live(which: str) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    if which == "catlegend":
        leg = ax.catlegend(["Cat A", "Cat B"], colors=["#1f77b4", "#2ca02c"], title="T")
    else:
        leg = ax.entrylegend(
            [
                plt.LegendEntry("Cat A", color="#1f77b4"),
                plt.LegendEntry("Cat B", color="#2ca02c"),
            ],
            title="T",
        )
    leg.get_texts()[0].set_color(PINK)
    leg.get_title().set_color(GOLD)
    svg = fig.to_svg()
    assert _fill(svg, "Cat A") == PINK
    assert _fill(svg, "Cat B") == "#000000"
    assert _fill(svg, "T") == GOLD
    # ax.get_texts() / ax.get_legend() follow the semantic legend too.
    ax.get_texts()[1].set_color(TEAL)
    assert _fill(fig.to_svg(), "Cat B") == TEAL
    assert ax.get_legend() is not None


def test_figure_catlegend_proxy_is_live() -> None:
    fig, axs = plt.subplots(ncols=2)
    leg = fig.catlegend(["One", "Two"], colors=["#1f77b4", "#2ca02c"], loc="b")
    leg.get_texts()[1].set_color(PINK)
    assert _fill(fig.to_svg(), "Two") == PINK


# ── labelcolor= forms & rc precedence ────────────────────────────────────────


@pytest.mark.parametrize(
    ("labelcolor", "expected"),
    [
        (PINK, PINK),
        ("red", "#ff0000"),
        ("0.5", "#808080"),
        ((0.0, 0.0, 1.0), "#0000ff"),
        ((0.0, 0.0, 1.0, 1.0), "#0000ff"),
    ],
)
def test_labelcolor_single_color_forms(labelcolor, expected) -> None:
    fig, ax = _two_line_axes()
    ax.legend(labelcolor=labelcolor)
    svg = fig.to_svg()
    assert _fill(svg, "Alpha") == expected
    assert _fill(svg, "Beta") == expected


def test_label_color_alias_kwarg() -> None:
    fig, ax = _two_line_axes()
    ax.legend(label_color=PINK)
    assert _fill(fig.to_svg(), "Beta") == PINK


def test_labelcolor_sequence_and_cycling() -> None:
    fig, ax = _two_line_axes()
    ax.legend(labelcolor=[PINK, TEAL])
    svg = fig.to_svg()
    assert (_fill(svg, "Alpha"), _fill(svg, "Beta")) == (PINK, TEAL)

    fig, ax = plt.subplots()
    for i, lbl in enumerate(("A1", "A2", "A3")):
        ax.plot([0, 1], [i, i + 1], label=lbl)
    ax.legend(labelcolor=[PINK, TEAL])
    svg = fig.to_svg()
    assert [_fill(svg, lbl) for lbl in ("A1", "A2", "A3")] == [PINK, TEAL, PINK]

    fig, ax = _two_line_axes()
    ax.legend(labelcolor=[(1.0, 0.0, 0.0), "blue"])
    svg = fig.to_svg()
    assert (_fill(svg, "Alpha"), _fill(svg, "Beta")) == ("#ff0000", "#0000ff")


@pytest.mark.parametrize(
    "mode", ["linecolor", "markerfacecolor", "mfc", "markeredgecolor", "mec"]
)
def test_labelcolor_swatch_modes(mode: str) -> None:
    fig, ax = _two_line_axes()
    ax.legend(labelcolor=mode)
    svg = fig.to_svg()
    assert _fill(svg, "Alpha") == "#1f77b4"
    assert _fill(svg, "Beta") == "#d62728"


def test_labelcolor_markerfacecolor_prefers_marker_face() -> None:
    fig, ax = plt.subplots()
    ax.plot(
        [0, 1],
        [0, 1],
        label="M",
        color="#1f77b4",
        marker="o",
        markerfacecolor="#2ca02c",
    )
    ax.legend(labelcolor="mfc")
    info = fig._handle.legend_text_info(target_kind="axes", axes_id=ax._id)
    mfc = info["entry_markerfacecolors"][0]
    expected = (mfc or "#1f77b4").lower()
    assert _fill(fig.to_svg(), "M") == expected


def test_rc_legend_labelcolor_and_precedence() -> None:
    plt.rc["text.color"] = LIGHT
    fig, ax = _two_line_axes()
    with plt.rc.context({"legend.labelcolor": TEAL}):
        ax.legend()
    assert _fill(fig.to_svg(), "Alpha") == TEAL

    with plt.rc.context({"legend.labelcolor": TEAL}):
        fig, ax = _two_line_axes()
        ax.legend(labelcolor=PINK)
    assert _fill(fig.to_svg(), "Alpha") == PINK

    with plt.rc.context({"legend.labelcolor": "linecolor"}):
        fig, ax = _two_line_axes()
        ax.legend()
    assert _fill(fig.to_svg(), "Beta") == "#d62728"

    with plt.rc.context({"legend.labelcolor": "None"}):
        fig, ax = _two_line_axes()
        ax.legend()
    assert _fill(fig.to_svg(), "Beta") == LIGHT


def test_figure_legend_labelcolor_forms() -> None:
    fig, axs = plt.subplots(ncols=2)
    axs[0].plot([0, 1], [0, 1], label="Left", color="#1f77b4")
    axs[1].plot([0, 1], [1, 0], label="Right", color="#d62728")
    fig.legend(loc="b", labelcolor="linecolor")
    svg = fig.to_svg()
    assert (_fill(svg, "Left"), _fill(svg, "Right")) == ("#1f77b4", "#d62728")
    fig.legend(loc="r", labelcolor=PINK)
    svg = fig.to_svg()
    # Both figure legends coexist: bottom keeps line colors, right uses the single color.
    left_fills = {
        m
        for a in _text_attrs(svg, "Left")
        for m in re.findall(r'fill="(#[0-9a-f]+)"', a)
    }
    assert left_fills == {"#1f77b4", PINK}


# ── Display order (alphabetize / reverse) ────────────────────────────────────


@pytest.mark.parametrize(
    ("kw", "display"),
    [
        ({"alphabetize": True}, ["apple", "Mango", "zebra"]),
        ({"reverse": True}, ["Mango", "apple", "zebra"]),
        ({"alphabetize": True, "reverse": True}, ["zebra", "Mango", "apple"]),
    ],
)
def test_get_texts_index_follows_display_order(kw, display) -> None:
    fig, ax = plt.subplots()
    for i, lbl in enumerate(("zebra", "apple", "Mango")):
        ax.plot([0, 1], [i, i + 1], label=lbl)
    ax.legend(**kw)
    texts = ax.get_texts()
    assert [t.get_text() for t in texts] == display
    texts[0].set_color(PINK)
    svg = fig.to_svg()
    assert _fill(svg, display[0]) == PINK
    for other in display[1:]:
        assert _fill(svg, other) == "#000000"
    info = fig._handle.legend_text_info(target_kind="axes", axes_id=ax._id)
    assert info["labels"] == display
    assert info["text_colors"][0] == PINK


# ── queue=True ───────────────────────────────────────────────────────────────


def test_queued_legend_text_colors_apply_on_flush_without_mutating_queue() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Q1")
    ax.legend(loc="ur", queue=True, labelcolor=PINK)
    ax.plot([0, 1], [1, 0], label="Q2")
    ax.legend(loc="ur", queue=True)
    assert fig._guide_queue, "legend should still be queued"
    texts = ax.get_texts()
    assert [t.get_text() for t in texts] == ["Q1", "Q2"]
    texts[1].set_color(TEAL)
    ax.get_legend().get_title()  # works on queued legends too
    slot = next(iter(fig._guide_queue.values()))
    assert list(slot["text_colors"]["items"].values()) == [TEAL]
    # Snapshot (compose) export never flushes / mutates the live queue.
    plate = plt.compose([fig])
    svg_plate = plate.to_svg()
    assert _fill(svg_plate, "Q1") == PINK
    assert _fill(svg_plate, "Q2") == TEAL
    assert fig._guide_queue and next(iter(fig._guide_queue.values())) is slot
    assert list(slot["text_colors"]["items"].values()) == [TEAL]
    assert slot["on_flush"], "live on_flush callbacks must survive snapshot clones"
    # Live export flushes the queue and applies the pending colors.
    svg1 = fig.to_svg()
    assert _fill(svg1, "Q1") == PINK
    assert _fill(svg1, "Q2") == TEAL
    assert fig.to_svg() == svg1
    # The tracked reference follows the emitted guide after the live flush.
    ax.get_texts()[0].set_color(GOLD)
    assert _fill(fig.to_svg(), "Q1") == GOLD


def test_queued_legend_sequence_labelcolor_and_live_flush() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Q1", color="#1f77b4")
    ax.plot([0, 1], [1, 0], label="Q2", color="#d62728")
    ax.legend(loc="ll", queue=True, labelcolor="linecolor")
    svg = fig.to_svg()
    assert (_fill(svg, "Q1"), _fill(svg, "Q2")) == ("#1f77b4", "#d62728")
    # A non-queued legend at the same loc flushes the slot live; colors survive and the
    # tracked reference moves onto the emitted guide.
    fig._flush_guide_queue()
    assert not fig._guide_queue
    svg = fig.to_svg()
    assert (_fill(svg, "Q1"), _fill(svg, "Q2")) == ("#1f77b4", "#d62728")
    ax.get_texts()[0].set_color(PINK)
    assert _fill(fig.to_svg(), "Q1") == PINK


# ── Dark theme / exports / adaptive chrome ───────────────────────────────────


def test_dark_theme_svg_pdf_png() -> None:
    with plt.rc.context(
        {"figure.facecolor": "#111111", "facecolor": "#111111", "text.color": LIGHT}
    ):
        fig, ax = _two_line_axes()
        ax.legend(title="Dark")
    svg = fig.to_svg()
    assert _fill(svg, "Alpha") == LIGHT
    assert _fill(svg, "Dark") == LIGHT

    pdf = fig.to_pdf()
    assert bytes(pdf[:5]) == b"%PDF-"

    fig2, ax2 = _two_line_axes()
    ax2.legend()
    ax2.get_texts()[0].set_color("#ff00ff")
    png = fig2.to_png()
    from PIL import Image

    img = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB")).astype(int)
    magenta = (img[..., 0] > 200) & (img[..., 1] < 80) & (img[..., 2] > 200)
    assert magenta.sum() > 5, "legend label magenta text missing from PNG"

    fig3, ax3 = _two_line_axes()
    ax3.legend()
    png3 = np.asarray(
        Image.open(io.BytesIO(bytes(fig3.to_png()))).convert("RGB")
    ).astype(int)
    magenta3 = (png3[..., 0] > 200) & (png3[..., 1] < 80) & (png3[..., 2] > 200)
    assert magenta3.sum() == 0


def test_pdf_differs_when_legend_text_colored() -> None:
    fig, ax = _two_line_axes()
    ax.legend()
    base = bytes(fig.to_pdf())
    ax.get_texts()[0].set_color(PINK)
    assert bytes(fig.to_pdf()) != base


def test_adaptive_embed_does_not_adapt_overridden_legend_text() -> None:
    fig, ax = _two_line_axes()
    ax.legend(loc="r")
    svg = _svg_part(fig.to_embed_html())
    assert all("plt-chrome-text" in a for a in _text_attrs(svg, "Alpha"))

    ax.get_texts()[1].set_color(TEAL)
    svg = _svg_part(fig.to_embed_html())
    assert all("plt-chrome-text" in a for a in _text_attrs(svg, "Alpha"))
    assert all("plt-chrome" not in a for a in _text_attrs(svg, "Beta"))
    assert _fill(svg, "Beta") == TEAL

    fig2, ax2 = _two_line_axes()
    ax2.legend(loc="r", labelcolor=PINK)
    svg2 = _svg_part(fig2.to_embed_html())
    for lbl in ("Alpha", "Beta"):
        assert all("plt-chrome" not in a for a in _text_attrs(svg2, lbl))

    with plt.rc.context({"text.color": LIGHT}):
        fig3, ax3 = _two_line_axes()
        ax3.legend(loc="r")
        ax3.format(xlabel="Xlabel text")
    svg3 = _svg_part(fig3.to_embed_html())
    for lbl in ("Alpha", "Beta", "Xlabel text"):
        attrs = _text_attrs(svg3, lbl)
        assert attrs and all("plt-chrome" not in a for a in attrs), lbl


# ── compose / JSON round trip ────────────────────────────────────────────────


def test_compose_preserves_legend_text_colors() -> None:
    f1, ax1 = _two_line_axes()
    ax1.legend(labelcolor=PINK)
    f2, ax2 = plt.subplots()
    ax2.plot([0, 1], [0, 1], label="Gamma")
    ax2.legend()
    ax2.get_texts()[0].set_color(TEAL)
    plate = plt.compose([f1, f2])
    svg = plate.to_svg()
    assert _fill(svg, "Alpha") == PINK
    assert _fill(svg, "Gamma") == TEAL
    # Source figures are untouched.
    assert _fill(f1.to_svg(), "Alpha") == PINK

    collected = plt.compose([f1, f2], collect_legends="b")
    svg_c = collected.to_svg()
    assert _fill(svg_c, "Alpha") == PINK
    assert _fill(svg_c, "Gamma") == TEAL


def test_json_round_trip_preserves_text_colors() -> None:
    fig, ax = _two_line_axes()
    ax.legend(labelcolor=PINK, title="RT")
    ax.get_texts()[1].set_color(TEAL)
    ax.get_legend().get_title().set_color(GOLD)
    doc = json.loads(fig.to_json())
    leg = next(g["Legend"] for g in doc["guides"] if "Legend" in g)
    assert leg["label_color"] is not None
    assert leg["title_color"] is not None
    assert leg["entries"][1]["text_color"] is not None
    assert "text_color" not in leg["entries"][0]
    back = plt.Figure.from_json(fig.to_json())
    svg = back.to_svg()
    assert _fill(svg, "Alpha") == PINK
    assert _fill(svg, "Beta") == TEAL
    assert _fill(svg, "RT") == GOLD


def test_default_json_has_no_text_color_keys() -> None:
    fig, ax = _two_line_axes()
    ax.legend()
    guides = json.dumps(json.loads(fig.to_json())["guides"])
    for key in ("text_color", "label_color", "title_color"):
        assert key not in guides


# ── cla / clear / invalid colors ─────────────────────────────────────────────


def test_cla_and_clear_reset_legend_tracking() -> None:
    fig, ax = _two_line_axes()
    ax.legend()
    assert ax._last_legend_ref is not None
    ax.cla()
    assert ax._last_legend_ref is None
    assert ax._last_legend_entries is None
    assert ax.get_legend() is None

    fig, axs = plt.subplots(ncols=2)
    axs[0].plot([0, 1], [0, 1], label="L")
    fig.legend(loc="b")
    assert fig._last_legend_ref is not None
    fig.clear()
    assert fig._last_legend_ref is None
    assert fig._last_legend_entries is None


def test_invalid_colors_raise_value_error() -> None:
    fig, ax = _two_line_axes()
    ax.legend()
    with pytest.raises(ValueError):
        ax.get_texts()[0].set_color("definitely-not-a-color")
    with pytest.raises(ValueError):
        ax.get_legend().get_title().set_color("nope-color")
    with pytest.raises(ValueError):
        ax.legend(labelcolor="not-a-real-color")
    with pytest.raises(ValueError):
        fig._handle.set_legend_text_color(
            "zzz-invalid", target_kind="axes", axes_id=ax._id
        )
    # Nothing was persisted by the failed attempts.
    svg = fig.to_svg()
    assert _fill(svg, "Alpha") == "#000000"


def test_handle_api_index_mapping_and_errors() -> None:
    fig, ax = plt.subplots()
    for i, lbl in enumerate(("c", "a", "b")):
        ax.plot([0, 1], [i, i + 1], label=lbl)
    ax.legend(alphabetize=True, reverse=True)
    h = fig._handle
    info = h.legend_text_info(target_kind="axes", axes_id=ax._id)
    assert info["labels"] == ["c", "b", "a"]
    assert info["order"] == [0, 2, 1]
    assert h.set_legend_text_color(
        PINK, target_kind="axes", axes_id=ax._id, item_index=1
    )
    doc = json.loads(h.to_json())
    entries = next(g["Legend"] for g in doc["guides"] if "Legend" in g)["entries"]
    assert [("text_color" in e) for e in entries] == [False, False, True]
    with pytest.raises(IndexError):
        h.set_legend_text_color(PINK, target_kind="axes", axes_id=ax._id, item_index=9)
    assert h.legend_text_info(target_kind="axes", axes_id=ax._id + 99) is None
    assert not h.set_legend_text_color(PINK, target_kind="axes", axes_id=ax._id + 99)
    assert h.set_legend_text_color(TEAL, guide_index=info["guide_index"], is_title=True)
    assert h.legend_text_info(guide_index=info["guide_index"])["title_color"] == TEAL


def test_get_legend_remove_drops_the_legend() -> None:
    fig, ax = _two_line_axes()
    ax.legend()
    leg = ax.get_legend()
    leg.remove()
    assert ax.get_legend() is None
    assert not _text_attrs(fig.to_svg(), "Alpha")


# ── Round 2: stable legend identity ──────────────────────────────────────────


def _legend_guides(fig) -> list[dict]:
    return [g["Legend"] for g in json.loads(fig.to_json())["guides"] if "Legend" in g]


def test_legends_get_unique_monotonic_ids() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    ax.legend(loc="ul")
    ax.legend(loc="lr")
    ids = [g["id"] for g in _legend_guides(fig)]
    assert len(ids) == 2 and len(set(ids)) == 2 and ids == sorted(ids)


@pytest.mark.parametrize("roundtrip", [False, True])
def test_replacing_other_legend_never_retargets_saved_proxy(roundtrip) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    ax.legend(loc="lr", title="LR")
    lr = ax.get_legend()
    ax.legend(loc="ul", title="UL")
    if roundtrip:
        fig2 = plt.Figure.from_json(fig.to_json())
        ids_before = [g["id"] for g in _legend_guides(fig)]
        assert [g["id"] for g in _legend_guides(fig2)] == ids_before
    ax.legend(loc="ul", title="UL2")  # replace ul
    lr.get_texts()[0].set_color(PINK)
    by_title = {g["title"]: g for g in _legend_guides(fig)}
    assert by_title["LR"]["entries"][0].get("text_color") is not None
    assert by_title["UL2"]["entries"][0].get("text_color") is None
    assert lr.get_texts()[0].get_color() == PINK


def test_removed_legend_proxy_is_clean_noop() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    ax.legend(loc="ur", title="Old")
    old = ax.get_legend()
    old_texts = old.get_texts()
    ax.legend(loc="ur", title="New")  # replaces the old legend
    before = fig.to_json()
    old_texts[0].set_color(PINK)
    old.get_title().set_color(PINK)
    assert fig.to_json() == before
    old.remove()  # must not remove the replacement
    assert [g["title"] for g in _legend_guides(fig)] == ["New"]


def test_remove_clears_cached_entries_and_proxy() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    ax.legend()
    ax.get_legend().remove()
    assert not ax.get_legend()
    assert ax._last_legend_entries is None
    assert _legend_guides(fig) == []


@pytest.mark.parametrize("roundtrip", [False, True])
def test_figure_get_legend_discovers_span_legend(roundtrip) -> None:
    fig, axs = plt.subplots(ncols=2)
    axs[0].plot([0, 1], [0, 1], label="Span")
    fig.legend(loc="b", col=0, title="SpanKey")
    if roundtrip:
        fig = plt.Figure.from_json(fig.to_json())
    leg = fig.get_legend()
    assert leg
    assert [t.get_text() for t in leg.get_texts()] == ["Span"]


# ── Round 2: semantic helpers / queued legends / validation / lifecycle ─────


@pytest.mark.parametrize("key", ["labelcolor", "label_color"])
@pytest.mark.parametrize("owner", ["axes", "figure"])
def test_semantic_helpers_forward_labelcolor(key, owner) -> None:
    fig, ax = plt.subplots()
    tgt = ax if owner == "axes" else fig
    tgt.catlegend(["a", "b"], colors=["red", "blue"], **{key: [PINK, TEAL]})
    svg = fig.to_svg()
    assert (_fill(svg, "a"), _fill(svg, "b")) == (PINK, TEAL)


def test_queued_item_color_follows_entry_through_reorder() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Zeta")
    ax.legend(loc="ur", queue=True)
    ax.get_texts()[0].set_color(PINK)  # Zeta
    ax.plot([0, 1], [1, 0], label="Alpha")
    ax.legend(loc="ur", queue=True, alphabetize=True)
    assert [t.get_text() for t in ax.get_texts()] == ["Alpha", "Zeta"]
    svg = fig.to_svg()
    assert _fill(svg, "Zeta") == PINK
    assert _fill(svg, "Alpha") == "#000000"


def test_queued_mfc_mode_and_later_scalar_override() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "o-", color="red", mfc="#00aabb", label="M")
    ax.legend(loc="ur", queue=True, labelcolor="mfc")
    assert ax.get_texts()[0].get_color() == TEAL
    ax.legend(loc="ur", queue=True, labelcolor=GOLD)
    assert _fill(fig.to_svg(), "M") == GOLD


@pytest.mark.parametrize(
    "bad", [(1.2, 0, 0), (0, 0, 1, -1), (float("nan"), 1, 0), np.array(0.3)]
)
def test_invalid_labelcolor_rejected_without_mutation(bad) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="A")
    ax.legend(labelcolor=PINK)
    before = fig.to_svg()
    with pytest.raises(ValueError):
        ax.legend(labelcolor=bad)
    if not isinstance(bad, np.ndarray):
        with pytest.raises(ValueError):
            ax.get_legend().get_texts()[0].set_color(bad)
    assert fig.to_svg() == before


@pytest.mark.parametrize("queue", [False, True])
def test_fig_clear_removes_figure_legends(queue) -> None:
    fig, axs = plt.subplots(ncols=2)
    axs[0].plot([0, 1], [0, 1], label="L")
    fig.legend(loc="b", title="Gone", queue=queue)
    fig.clear()
    assert _legend_guides(fig) == []
    assert not fig.get_legend()


def test_failed_save_preserves_queue(tmp_path) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="First")
    ax.legend(loc="r", queue=True)
    slot = next(iter(fig._guide_queue.values()))
    before = fig._handle.to_json()
    with pytest.raises(FileNotFoundError):
        fig.save(tmp_path / "absent" / "out.svg")
    assert next(iter(fig._guide_queue.values())) is slot
    assert fig._handle.to_json() == before


# ── Round 3: id uniqueness, entry identity, rollback, discovery, caches ─────


def _fills_of(fig, names) -> list[tuple[str, str]]:
    import xml.etree.ElementTree as ET

    return [
        ("".join(el.itertext()), el.get("fill"))
        for el in ET.fromstring(fig.to_svg()).iter()
        if el.tag.split("}")[-1] == "text" and "".join(el.itertext()) in names
    ]


def test_patch_copy_duplicate_legend_id_rejected_atomically() -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Left"], loc="ul")
    before = fig._handle.to_json()
    with pytest.raises(ValueError):
        fig.apply_patch([{"op": "copy", "from": "/guides/0", "path": "/guides/-"}])
    assert fig._handle.to_json() == before


@pytest.mark.parametrize("how", ["patch", "restore"])
def test_retired_legend_id_cannot_be_reused(how) -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Old"], loc="ul")
    retired = _legend_guides(fig)[0]["id"]
    saved = ax.get_texts()[0]
    fig.apply_patch([{"op": "remove", "path": "/guides/0"}])
    ax.legend(labels=["New"], loc="lr", labelcolor="blue")
    before = fig._handle.to_json()
    with pytest.raises(ValueError):
        if how == "patch":
            fig.apply_patch(
                [{"op": "replace", "path": "/guides/0/Legend/id", "value": retired}]
            )
        else:
            d = json.loads(before)
            d["guides"][0]["Legend"]["id"] = retired
            fig._handle.restore_from_json(json.dumps(d))
    assert fig._handle.to_json() == before
    saved.set_color("red")
    assert _fills_of(fig, {"New"}) == [("New", "#0000ff")]


def test_duplicate_json_legend_ids_rejected_on_load() -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["A"], loc="ul")
    fig.legend(labels=["B"], loc="b")
    d = json.loads(fig.to_json())
    d["guides"][1]["Legend"]["id"] = d["guides"][0]["Legend"]["id"]
    with pytest.raises(ValueError):
        plt.Figure.from_json(json.dumps(d))


def test_u64_max_legend_id_never_saturates_into_collision() -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["A"], loc="ul")
    fig.legend(labels=["B"], loc="b")
    d = json.loads(fig.to_json())
    d["guides"][0]["Legend"]["id"] = 2**64 - 1
    fig2 = plt.Figure.from_json(json.dumps(d))
    with pytest.raises((ValueError, OverflowError)):
        fig2.legend(labels=["Next"], loc="t")
    assert len({g["id"] for g in _legend_guides(fig2)}) == 2
    d["guides"][1]["Legend"].pop("id")  # legacy legend can no longer be numbered
    with pytest.raises(ValueError):
        plt.Figure.from_json(json.dumps(d))


def test_saved_text_handle_survives_queued_insert() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Beta")
    ax.legend(loc="r", queue=True, alphabetize=True, labelcolor="blue")
    selected = ax.get_texts()[0]
    ax.plot([0, 1], [1, 0], label="Alpha")
    selected.set_color("red")
    view = dict(_fills_of(fig, {"Alpha", "Beta"}))
    assert view == {"Alpha": "#0000ff", "Beta": "#ff0000"}


@pytest.mark.parametrize("queue", [False, True])
def test_saved_text_handle_after_entry_patch(queue) -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["First", "Second"], labelcolor="blue", queue=queue)
    first, second = ax.get_texts()
    fig.apply_patch([{"op": "remove", "path": "/guides/0/Legend/entries/0"}])
    first.set_color("red")  # removed entry: safe no-op
    assert _fills_of(fig, {"Second"}) == [("Second", "#0000ff")]
    second.set_color("red")
    assert _fills_of(fig, {"Second"}) == [("Second", "#ff0000")]


def test_duplicate_labels_keep_independent_identity() -> None:
    fig, axs = plt.subplots(ncols=2)
    a, b = axs[0], axs[1]
    a.plot([0, 1], [0, 1], label="A", color="#111111")
    b.plot([0, 1], [0, 1], label="A", color="#222222")
    fig.legend(
        loc="b",
        row=0,
        queue=True,
        alphabetize=True,
        reverse=True,
        labelcolor="linecolor",
    )
    selected = fig.get_texts()[0]
    assert selected.get_color() == "#222222"
    selected.set_color("red")
    a.plot([0, 1], [1, 0], label="A", color="#333333")
    assert _fills_of(fig, {"A"}) == [
        ("A", "#ff0000"),
        ("A", "#333333"),
        ("A", "#111111"),
    ]


def test_failed_write_keeps_queued_colorbar_handles_bound() -> None:
    class Full(io.StringIO):
        def write(self, data):
            raise OSError("no space")

    fig, ax = plt.subplots()
    m = ax.pcolormesh([[0, 1], [2, 3]], cmap="viridis")
    cb = ax.colorbar(m, loc="b", queue=True, label="OldLabel")
    ax.legend(labels=["Series"], loc="r", queue=True)
    before = fig._handle.to_json()
    with pytest.raises(OSError):
        fig.save(Full(), format="svg")
    assert fig._handle.to_json() == before
    assert cb._slot_ref is not None and cb._cb_id is None
    cb.set_label("NewLabel")
    assert "NewLabel" in dict(_fills_of(fig, {"NewLabel", "OldLabel"}))


@pytest.mark.parametrize("owner_kind", ["axes", "figure"])
def test_removing_latest_legend_exposes_queued_survivor(owner_kind) -> None:
    fig, ax = plt.subplots()
    owner = ax if owner_kind == "axes" else fig
    owner.legend(labels=["First"], loc="ul", queue=True)
    owner.legend(labels=["Second"], loc="lr", queue=True)
    owner.get_legend().remove()
    leg = owner.get_legend()
    assert leg is not None
    assert [t.get_text() for t in leg.get_texts()] == ["First"]
    assert [k for k, _ in _fills_of(fig, {"First", "Second"})] == ["First"]


@pytest.mark.parametrize("how", ["patch", "native"])
def test_removed_explicit_legend_leaves_no_ghost_labels(how) -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Ghost"])
    if how == "patch":
        fig.apply_patch([{"op": "remove", "path": "/guides/0"}])
    else:
        fig._handle.remove_legend(_legend_guides(fig)[0]["id"])
    assert ax.get_legend() is None
    assert [t.get_text() for t in ax.get_texts()] == []


@pytest.mark.parametrize("collect", [False, True])
def test_compose_does_not_touch_source_axes_legend_cache(collect) -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Earlier"], loc="ul", queue=True)
    ax.legend(labels=["Later"], loc="ul", queue=True)
    before = (repr(ax._last_legend_entries), ax._last_legend_ref)
    plt.compose([fig], collect_legends=collect)
    assert (repr(ax._last_legend_entries), ax._last_legend_ref) == before


# ── Round 4: collect aliasing, clear generations, entry ids, ordering, rollback ─

_MAX = 2**64 - 1
_E = "/guides/0/Legend/entries/"


def test_collected_auto_entries_never_alias_between_children() -> None:
    left, a = plt.subplots()
    right, b = plt.subplots()
    a.plot([0, 1], [0, 1], label="Left")
    b.plot([0, 1], [1, 0], label="Right")
    out = plt.compose([left, right], collect_legends=True)
    for fig in (out, plt.Figure.from_json(out.to_json())):
        ents = _legend_guides(fig)[0]["entries"]
        assert len({e["entry_id"] for e in ents}) == 2
        assert len({e.get("source") for e in ents}) == 2
        texts = {t.get_text(): t for t in fig.get_texts()}
        texts["Right"].set_color("red")
        assert dict(_fills_of(fig, {"Left", "Right"}))["Right"] == "#ff0000"
        assert dict(_fills_of(fig, {"Left", "Right"}))["Left"] != "#ff0000"


@pytest.mark.parametrize("edit", ["before-clear", "after-clear", "after-flush"])
def test_cla_then_replot_never_inherits_queued_color(edit) -> None:
    fig, axs = plt.subplots(ncols=2)
    a, b = axs[0], axs[1]
    a.plot([0, 1], [0, 1], label="Old")
    b.plot([0, 1], [1, 0], label="Keep")
    fig.legend(queue=True, loc="b", labelcolor="blue")
    old = fig.get_texts()[0]
    assert old.get_text() == "Old"
    if edit == "before-clear":
        old.set_color("red")
    a.cla()
    a.plot([0, 1], [1, 0], label="New")
    if edit == "after-flush":
        fig.to_svg()
    if edit != "before-clear":
        old.set_color("red")
    assert _fills_of(fig, {"New", "Keep"}) == [("New", "#0000ff"), ("Keep", "#0000ff")]


def test_patch_copy_keeps_original_entry_identity() -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Original", "Other"], labelcolor="blue")
    selected = ax.get_texts()[0]
    fig.apply_patch(
        [
            {"op": "copy", "from": _E + "0", "path": _E + "0"},
            {"op": "replace", "path": _E + "0/label", "value": "Clone"},
        ]
    )
    ents = _legend_guides(fig)[0]["entries"]
    assert len({e["entry_id"] for e in ents}) == 3
    selected.set_color("red")
    view = dict(_fills_of(fig, {"Original", "Clone"}))
    assert view == {"Clone": "#0000ff", "Original": "#ff0000"}


def test_removed_original_never_redirects_queued_handle_to_copy() -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Original"], queue=True, labelcolor="blue")
    selected = ax.get_texts()[0]
    fig.apply_patch(
        [
            {"op": "copy", "from": _E + "0", "path": _E + "-"},
            {"op": "replace", "path": _E + "1/label", "value": "Clone"},
        ]
    )
    fig.apply_patch([{"op": "remove", "path": _E + "0"}])
    selected.set_color("red")
    assert _fills_of(fig, {"Clone"}) == [("Clone", "#0000ff")]


@pytest.mark.parametrize("how", ["patch", "restore"])
def test_retired_or_duplicate_entry_id_rejected(how) -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Old", "Keep"], labelcolor="blue")
    retired = _legend_guides(fig)[0]["entries"][0]["entry_id"]
    fig.apply_patch([{"op": "remove", "path": _E + "0"}])
    before = fig._handle.to_json()
    d = json.loads(before)
    d["guides"][0]["Legend"]["entries"][0]["entry_id"] = retired
    with pytest.raises(ValueError):
        if how == "patch":
            fig.apply_patch(
                [{"op": "replace", "path": _E + "0/entry_id", "value": retired}]
            )
        else:
            fig._handle.restore_from_json(json.dumps(d))
    assert fig._handle.to_json() == before
    d = json.loads(before)
    ents = d["guides"][0]["Legend"]["entries"]
    ents.append(dict(ents[0], label="Dup"))
    with pytest.raises(ValueError):
        plt.Figure.from_json(json.dumps(d))


def test_entry_id_exhaustion_raises_without_aliasing() -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["Old"], loc="ul")
    fig.apply_patch([{"op": "replace", "path": _E + "0/entry_id", "value": _MAX - 1}])
    before = fig._handle.to_json()
    with pytest.raises(OverflowError):
        ax.legend(labels=["First", "Second"], loc="lr")
    assert fig._handle.to_json() == before
    ax.legend(labels=["Only"], loc="lr")  # exactly one id (MAX) left
    assert _legend_guides(fig)[-1]["entries"][0]["entry_id"] == _MAX


@pytest.mark.parametrize("flush", [False, True])
def test_survivor_is_most_recent_legend_before_and_after_flush(flush) -> None:
    fig, ax = plt.subplots()
    ax.legend(labels=["First"], loc="ul", labelcolor="blue")
    ax.legend(labels=["Middle"], loc="lr", queue=True, labelcolor="blue")
    ax.legend(labels=["Last"], loc="ur", queue=True, labelcolor="blue")
    ax.get_legend().remove()
    if flush:
        fig.to_svg()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Middle"]
    ax.get_texts()[0].set_color("red")
    assert dict(_fills_of(fig, {"First", "Middle"})) == {
        "First": "#0000ff",
        "Middle": "#ff0000",
    }
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Middle"]


def test_late_mesh_keeps_queued_patch_entry() -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Line")
    ax.axhspan(0.1, 0.2, label="Patch")
    ax.legend(queue=True, labelcolor="blue")
    next(t for t in ax.get_texts() if t.get_text() == "Patch").set_color("red")
    ax.pcolormesh([[0, 1], [2, 3]], label="Mesh", cmap="viridis")
    assert dict(_fills_of(fig, {"Line", "Mesh", "Patch"})).get("Patch") == "#ff0000"


def test_failed_write_restores_native_id_counters() -> None:
    class Reject(io.StringIO):
        def write(self, data):
            raise OSError("forced")

    fig, ax = plt.subplots()
    ax.legend(labels=["Existing"], loc="ul")
    fig.apply_patch(
        [{"op": "replace", "path": "/guides/0/Legend/id", "value": _MAX - 1}]
    )
    ax.plot([0, 1], [0, 1], label="Series")
    ax.colorbar(loc="b", label="Data", queue=True)
    ax.legend(loc="lr", queue=True)

    def ids_snapshot():
        buf = io.StringIO()
        fig.save(buf, format="json", transparent=True)
        return [
            (k, g.get("id"), [e.get("entry_id") for e in g.get("entries", [])])
            for guide in json.loads(buf.getvalue())["guides"]
            for k, g in guide.items()
        ]

    before = ids_snapshot()
    for _ in range(2):
        with pytest.raises(OSError):
            fig.save(Reject(), format="svg")
        assert ids_snapshot() == before
    assert "Series" in dict(
        _fills_of(fig, {"Series"})
    )  # one legend id left: no overflow


def test_rejected_replacement_at_id_limit_keeps_existing_legend() -> None:
    fig, ax = plt.subplots()
    ax.legend(loc="ul", labels=["Existing"])
    fig.apply_patch([{"op": "replace", "path": "/guides/0/Legend/id", "value": _MAX}])
    before = fig._handle.to_json()
    with pytest.raises(OverflowError):
        ax.legend(loc="ul", labels=["Next"])
    assert fig._handle.to_json() == before


# --- Round 5: hatch names, patch alpha parity, step-wise copies, per-legend retirement ---

_E0 = "/guides/0/Legend/entries/"


def _text_views(svg: str, *names: str) -> list[tuple[str, str | None, float]]:
    from xml.etree import ElementTree as ET

    return [
        ("".join(el.itertext()), el.get("fill"), float(el.get("fill-opacity", "1")))
        for el in ET.fromstring(svg).iter()
        if el.tag.split("}")[-1] == "text" and "".join(el.itertext()) in names
    ]


@pytest.mark.parametrize("hatch", ["/", "\\", "x", "+", "-", "|", "."])
def test_queued_legend_collects_hatched_span_after_mesh(hatch: str) -> None:
    # A mesh added after a queued legend forces the Python auto-collector, which reads the
    # serialized `HatchPattern` variant name ("Cross") rather than the symbol ("x").
    fig, ax = plt.subplots()
    ax.axhspan(0.1, 0.3, label="Range", hatch=hatch)
    ax.legend(loc="r", queue=True)
    ax.pcolormesh([[1, 2], [3, 4]], label="Mesh", cmap="viridis")
    view = _text_views(fig.to_svg(), "Mesh", "Range")
    assert {s for s, _, _ in view} == {"Mesh", "Range"}


def test_hatch_variant_names_are_accepted_by_the_entry_parser() -> None:
    from plotato.legends import _HATCH_NAME_TO_SYMBOL, _patch_variant_to_entry

    for name, sym in _HATCH_NAME_TO_SYMBOL.items():
        ent = _patch_variant_to_entry(
            {"HSpan": {"label": "R", "color": "#123456", "hatch": name.capitalize()}}
        )
        assert ent is not None and ent["hatch"] == sym
    fig, ax = plt.subplots()
    ax.legend(
        handles=[{"label": "N", "color": "k", "kind": "patch", "hatch": "BackSlash"}],
        loc="ur",
    )
    assert "N" in fig.to_svg()


def test_queued_patch_swatch_ignores_artist_alpha_like_native() -> None:
    fig, ax = plt.subplots()
    ax.axvline(0.3, label="Reference", color="#b2115e", alpha=0.12)
    ax.legend(loc="r", queue=True, labelcolor="linecolor")

    def snapshot():
        buf = io.StringIO()
        fig.save(buf, format="svg", transparent=True)
        return _text_views(buf.getvalue(), "Reference")

    before = snapshot()
    ax.pcolormesh([[1, 2], [3, 4]], label="Mesh", cmap="viridis")
    assert snapshot() == before == [("Reference", "#b2115e", 1.0)]


@pytest.mark.parametrize("queue", [False, True])
def test_copy_then_rename_source_in_one_patch_keeps_source_identity(
    queue: bool,
) -> None:
    fig, ax = plt.subplots()
    ax.legend(loc="r", labels=["Original"], labelcolor="blue", queue=queue)
    saved = ax.get_texts()[0]
    fig.apply_patch(
        [
            {"op": "copy", "from": _E0 + "0", "path": _E0 + "-"},
            {"op": "replace", "path": _E0 + "0/label", "value": "Renamed"},
        ]
    )
    saved.set_color("red")
    view = _text_views(fig.to_svg(), "Original", "Renamed")
    assert ("Renamed", "#ff0000", 1.0) in view
    assert ("Original", "#0000ff", 1.0) in view


def test_copy_before_source_then_rename_copy() -> None:
    fig, ax = plt.subplots()
    ax.legend(loc="r", labels=["Left", "Original"], labelcolor="blue")
    original = ax.get_texts()[1]
    fig.apply_patch([{"op": "copy", "from": _E0 + "1", "path": _E0 + "0"}])
    fig.apply_patch([{"op": "replace", "path": _E0 + "0/label", "value": "Clone"}])
    original.set_color("red")
    view = _text_views(fig.to_svg(), "Clone", "Original")
    assert ("Original", "#ff0000", 1.0) in view
    assert ("Clone", "#0000ff", 1.0) in view


def test_copy_then_remove_source_never_redirects_saved_text() -> None:
    fig, ax = plt.subplots()
    ax.legend(loc="r", labels=["Original"], labelcolor="blue", queue=True)
    saved = ax.get_texts()[0]
    fig.apply_patch(
        [
            {"op": "copy", "from": _E0 + "0", "path": _E0 + "-"},
            {"op": "replace", "path": _E0 + "1/label", "value": "Clone"},
            {"op": "remove", "path": _E0 + "0"},
        ]
    )
    saved.set_color("red")
    assert _text_views(fig.to_svg(), "Clone") == [("Clone", "#0000ff", 1.0)]


def test_two_copies_get_distinct_fresh_entry_ids() -> None:
    fig, ax = plt.subplots()
    ax.legend(loc="r", labels=["A"], labelcolor="blue")
    (orig,) = [
        e["entry_id"]
        for e in json.loads(fig.to_json())["guides"][0]["Legend"]["entries"]
    ]
    fig.apply_patch(
        [
            {"op": "copy", "from": _E0 + "0", "path": _E0 + "-"},
            {"op": "copy", "from": _E0 + "0", "path": _E0 + "0"},
        ]
    )
    entries = json.loads(fig.to_json())["guides"][0]["Legend"]["entries"]
    ids = [e["entry_id"] for e in entries]
    assert len(set(ids)) == 3
    assert ids[1] == orig and ids[0] > orig and ids[2] > orig
    assert all(e.get("source") is None for e in (entries[0], entries[2]))


def test_composed_child_entry_ids_are_unique_and_retirement_is_per_legend() -> None:
    f, a = plt.subplots()
    a.legend(loc="r", labels=["Remove", "Keep"], labelcolor="blue")
    g, b = plt.subplots()
    b.legend(loc="r", labels=["Other"], labelcolor="blue")
    out = plt.compose([f, g], collect_legends=False)
    saved = out.axes[0].get_texts()[0]
    items = [
        [e["entry_id"] for e in gd["Legend"]["entries"]]
        for gd in json.loads(out.to_json())["guides"]
    ]
    flat = [i for ids in items for i in ids]
    assert len(set(flat)) == len(flat)
    out.apply_patch([{"op": "remove", "path": _E0 + "0"}])
    before = out.to_json()
    with pytest.raises(ValueError):
        out.apply_patch(
            [{"op": "replace", "path": _E0 + "0/entry_id", "value": items[0][0]}]
        )
    assert out.to_json() == before
    saved.set_color("red")
    view = _text_views(out.to_svg(), "Keep", "Other")
    assert ("Keep", "#0000ff", 1.0) in view and ("Other", "#0000ff", 1.0) in view


# --- Round 6: single-pass batch patching, array copies, intra-batch retirement ---

_R0 = "/guides/1/Legend/entries"


def _two_child_plate():
    leaves = []
    for label, keep in (("Left", "KeepLeft"), ("Right", "KeepRight")):
        f, a = plt.subplots()
        for i, tag in enumerate([label, keep]):
            a.plot([0, 1], [i, i + 1], label=tag)
        a.legend(loc="r", labelcolor="blue")
        leaves.append(f)
    return plt.compose(leaves, collect_legends=False)


def _guide_entries(fig):
    return [
        g["Legend"]["entries"]
        for g in json.loads(fig._handle.to_json())["guides"]
        if "Legend" in g
    ]


def _remove_then_move_right_into_left(fig) -> None:
    old = fig.axes[0].get_legend().get_texts()[0]
    fig.apply_patch(
        [
            {"op": "remove", "path": _E0 + "0"},
            {"op": "move", "from": _R0 + "/0", "path": _E0 + "0"},
        ]
    )
    assert _text_views(fig.to_svg(), "Right") == [("Right", "#0000ff", 1.0)]
    old.set_color("red")
    assert _text_views(fig.to_svg(), "Right") == [("Right", "#0000ff", 1.0)]


def test_whole_array_entry_copy_gets_fresh_ids_and_no_sources() -> None:
    fig = _two_child_plate()
    right = [e["entry_id"] for e in _guide_entries(fig)[1]]
    fig.apply_patch(
        [
            {"op": "copy", "from": _R0, "path": _E0[:-1]},
            {"op": "replace", "path": _E0 + "0/label", "value": "First"},
            {"op": "replace", "path": _E0 + "1/label", "value": "Second"},
        ]
    )
    left, right_after = _guide_entries(fig)
    assert [e["entry_id"] for e in right_after] == right
    assert not {e["entry_id"] for e in left} & set(right)
    assert all(e.get("source") is None for e in left)
    _remove_then_move_right_into_left(fig)


def test_remove_and_cross_guide_move_with_overlapping_ids_in_one_batch() -> None:
    fig = _two_child_plate()
    doc = json.loads(fig._handle.to_json())
    legends = [g["Legend"] for g in doc["guides"] if "Legend" in g]
    for leg in legends:  # legacy plate: child-local, overlapping entry ids
        for i, e in enumerate(leg["entries"]):
            e["entry_id"] = i + 1
    imported = plt.Figure.from_json(json.dumps(doc))
    _remove_then_move_right_into_left(imported)
    left = _guide_entries(imported)[0]
    assert left[0]["label"] == "Right" and left[0]["entry_id"] > 2
    assert left[0].get("source") is None


@pytest.mark.parametrize("bad", ["copy", "replace", "unknown"])
@pytest.mark.parametrize("prefix", [1, 3])
def test_batch_patch_errors_name_the_outer_operation_index(bad, prefix) -> None:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 2], label="Original")
    ax.legend(loc="r")
    before = fig._handle.to_json()
    ops = [
        {"op": "replace", "path": _E0 + "0/label", "value": f"New{i}"}
        for i in range(prefix)
    ]
    ops.append({"op": bad, "path": _E0 + "0"})
    with pytest.raises(ValueError, match=f"index {prefix}"):
        fig.apply_patch(ops)
    assert fig._handle.to_json() == before


def test_batch_patch_is_single_pass() -> None:
    # Large series data: a per-operation document clone would make a 64-op batch many times
    # slower than a 1-op patch; a single-pass in-place loop keeps them comparable.
    import time

    fig, ax = plt.subplots()
    x = np.arange(4000, dtype=float)
    for i in range(64):
        ax.plot(x, np.sin(x / 8 + i), label=f"Raw{i}")
    ax.legend(loc="r")

    def timed(n: int, r: int) -> float:
        ops = [
            {"op": "replace", "path": f"{_E0}{j}/label", "value": f"S{r}K{j}"}
            for j in range(n)
        ]
        t = time.perf_counter()
        fig.apply_patch(ops)
        return time.perf_counter() - t

    one = min(timed(1, r) for r in range(5))
    many = min(timed(64, r) for r in range(5))
    labels = [e["label"] for e in _guide_entries(fig)[0]]
    assert labels == [f"S4K{j}" for j in range(64)]
    assert many < 3.0 * one, (one, many)
