"""Unit tests for standalone annotation coordinate and curved-arrow helpers."""

from __future__ import annotations

import json
import math

import plotato as pl
import pytest
from plotato.annotate_helpers import draw_styled_arrow, resolve_coord


def _assert_exports_valid(fig: pl.Figure) -> tuple[str, bytes, bytes]:
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png()
    assert isinstance(svg, str) and "<svg" in svg[:256]
    assert isinstance(pdf, bytes) and pdf.startswith(b"%PDF")
    assert isinstance(png, bytes) and png.startswith(b"\x89PNG")
    return svg, pdf, png


class TestResolveCoord:
    def test_data_coords(self) -> None:
        _fig, ax = pl.subplots()
        ax.set_xlim(10.0, 20.0)
        ax.set_ylim(-5.0, 5.0)
        assert resolve_coord(ax, (12.5, -1.25), "data") == (12.5, -1.25)

    def test_axes_fraction_and_aliases(self) -> None:
        _fig, ax = pl.subplots()
        ax.set_xlim(10.0, 30.0)
        ax.set_ylim(-4.0, 6.0)

        assert resolve_coord(ax, (0.0, 0.0), "axes fraction") == pytest.approx(
            (10.0, -4.0)
        )
        assert resolve_coord(ax, (0.5, 0.25), "axes fraction") == pytest.approx(
            (20.0, -1.5)
        )
        assert resolve_coord(ax, (1.0, 1.0), "axes") == pytest.approx((30.0, 6.0))

        lay = json.loads(ax._handle.layout_json())
        pb = lay["axes"][0]["plot_box"]
        fig_w = float(lay["figure_width_pt"])
        fig_h = float(lay["figure_height_pt"])
        pb_x, pb_y = float(pb["x"]), float(pb["y"])
        pb_w, pb_h = float(pb["width"]), float(pb["height"])
        expected_fx = 10.0 + ((0.5 * fig_w - pb_x) / pb_w) * 20.0
        expected_fy = -4.0 + ((0.5 * fig_h - (fig_h - (pb_y + pb_h))) / pb_h) * 10.0
        assert resolve_coord(ax, (0.5, 0.5), "figure fraction") == pytest.approx(
            (expected_fx, expected_fy)
        )

    def test_offset_points_and_pixels(self) -> None:
        fig, ax = pl.subplots(figsize=(6.0, 4.0), dpi=144.0)
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(0.0, 200.0)

        lay = json.loads(ax._handle.layout_json())
        pb = lay["axes"][0]["plot_box"]
        width_pt = float(pb["width"])
        height_pt = float(pb["height"])
        dpi = float(lay["dpi"])

        ref = (25.0, 50.0)
        dx_pt, dy_pt = 15.0, -20.0
        ox, oy = resolve_coord(ax, (dx_pt, dy_pt), "offset points", ref_xy=ref)
        assert ox == pytest.approx(ref[0] + dx_pt * (100.0 / width_pt))
        assert oy == pytest.approx(ref[1] + dy_pt * (200.0 / height_pt))

        px_x, px_y = resolve_coord(ax, (dx_pt, dy_pt), "offset pixels", ref_xy=ref)
        scale = 72.0 / dpi
        assert (px_x - ref[0]) == pytest.approx((ox - ref[0]) * scale)
        assert (px_y - ref[1]) == pytest.approx((oy - ref[1]) * scale)
        assert fig.dpi == pytest.approx(dpi)

    def test_mixed_tuple_coords(self) -> None:
        _fig, ax = pl.subplots()
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(100.0, 200.0)

        x, y = resolve_coord(ax, (3.5, 0.75), ("data", "axes fraction"))
        assert x == pytest.approx(3.5)
        assert y == pytest.approx(175.0)

        x2, y2 = resolve_coord(
            ax, (10.0, 120.0), ("offset points", "data"), ref_xy=(2.0, 0.0)
        )
        assert x2 > 2.0
        assert y2 == pytest.approx(120.0)

    def test_fallback_bounds_and_validation(self) -> None:
        class _DummyAxes:
            pass

        dummy = _DummyAxes()
        assert resolve_coord(dummy, (0.25, 0.75), "axes fraction") == pytest.approx(
            (0.25, 0.75)
        )
        dx, dy = resolve_coord(dummy, (72.0, 72.0), "offset points", ref_xy=(0.5, 0.5))
        assert dx > 0.5 and dy > 0.5

        with pytest.raises(ValueError, match="Unsupported coordinate system"):
            resolve_coord(dummy, (0.0, 0.0), "unknown coords")


class TestDrawStyledArrow:
    def test_straight_single_headed_delegates_to_add_arrow(self) -> None:
        fig, ax = pl.subplots()
        ax.plot([0, 10], [0, 10])
        draw_styled_arrow(
            ax,
            xy=(7.5, 7.5),
            xytext=(2.5, 4.0),
            arrowprops={
                "arrowstyle": "->",
                "color": "#1f77b4",
                "lw": 1.5,
                "head_length": 7.0,
                "head_width": 4.5,
            },
            text="Peak",
            fontsize=10.0,
        )

        spec = json.loads(ax._handle.to_json())
        ax0 = spec["axes"][0]
        assert len(ax0["series"]) == 1
        assert [next(iter(p.keys())) for p in ax0["patches"]] == ["Arrow"]
        arrow = ax0["patches"][0]["Arrow"]
        assert arrow["x"] == pytest.approx(7.5)
        assert arrow["y"] == pytest.approx(7.5)
        assert arrow["xytext"] == pytest.approx([2.5, 4.0])
        assert arrow["text"] == "Peak"

        svg, _pdf, _png = _assert_exports_valid(fig)
        assert "Peak" in svg

    def test_curved_arc3_arrow_exports_all_formats(self) -> None:
        fig, ax = pl.subplots()
        ax.plot([0, 10], [0, 10])
        draw_styled_arrow(
            ax,
            xy=(8.0, 7.0),
            xytext=(2.0, 3.0),
            arrowprops={
                "connectionstyle": "arc3,rad=0.3",
                "arrowstyle": "->",
                "ec": "#d62728",
                "fc": "#d62728",
                "lw": 1.8,
                "ls": "--",
                "alpha": 0.9,
                "shrinkA": 4.0,
                "shrinkB": 4.0,
                "mutation_scale": 12.0,
            },
            text="Curved",
            fontsize="small",
            ha="right",
            bbox_kw={"facecolor": "white", "edgecolor": "#333333", "pad": 2.0},
        )

        spec = json.loads(ax._handle.to_json())
        ax0 = spec["axes"][0]
        assert len(ax0["series"]) == 2
        line = ax0["series"][1]["Line"]
        xs, ys = line["x"], line["y"]
        assert len(xs) == 32
        assert len(ys) == 32

        # Midpoint should bow off the straight chord from (2, 3) to (8, 7)
        mid_x, mid_y = xs[len(xs) // 2], ys[len(ys) // 2]
        chord_mid_x, chord_mid_y = 5.0, 5.0
        assert math.hypot(mid_x - chord_mid_x, mid_y - chord_mid_y) > 0.3

        assert [next(iter(p.keys())) for p in ax0["patches"]] == ["Polygon"]
        assert len(ax0["annotations"]) == 1
        assert ax0["annotations"][0]["text"] == "Curved"

        svg, _pdf, _png = _assert_exports_valid(fig)
        assert "Curved" in svg

    def test_bidirectional_arrow_exports_all_formats(self) -> None:
        fig, ax = pl.subplots()
        ax.plot([0, 10], [0, 10])
        draw_styled_arrow(
            ax,
            xy=(8.0, 8.0),
            xytext=(2.0, 2.0),
            arrowprops={
                "arrowstyle": "<->",
                "color": "#2ca02c",
                "linewidth": 1.6,
                "head_length": 7.0,
                "head_width": 5.0,
            },
            text="Both ways",
        )

        spec = json.loads(ax._handle.to_json())
        ax0 = spec["axes"][0]
        assert len(ax0["series"]) == 2
        assert len(ax0["series"][1]["Line"]["x"]) == 32
        assert [next(iter(p.keys())) for p in ax0["patches"]] == [
            "Polygon",
            "Polygon",
        ]
        assert len(ax0["annotations"]) == 1
        assert ax0["annotations"][0]["text"] == "Both ways"

        svg, _pdf, _png = _assert_exports_valid(fig)
        assert "Both ways" in svg

    def test_plain_connector_no_arrowheads_exports_all_formats(self) -> None:
        fig, ax = pl.subplots()
        ax.plot([0, 10], [0, 10])
        draw_styled_arrow(
            ax,
            xy=(7.0, 6.0),
            xytext=(2.0, 8.0),
            arrowprops={
                "arrowstyle": "-",
                "connectionstyle": "arc3,rad=-0.2",
                "color": "#444444",
                "ls": ":",
                "lw": 1.2,
            },
            text="Connector",
        )

        spec = json.loads(ax._handle.to_json())
        ax0 = spec["axes"][0]
        assert len(ax0["series"]) == 2
        assert len(ax0["series"][1]["Line"]["x"]) == 32
        assert ax0["patches"] == []
        assert len(ax0["annotations"]) == 1
        assert ax0["annotations"][0]["text"] == "Connector"

        svg, _pdf, _png = _assert_exports_valid(fig)
        assert "Connector" in svg

    @pytest.mark.parametrize(
        "arrowprops",
        [
            {"arrowstyle": "<-", "color": "purple"},
            {"arrowstyle": "-|>", "color": "navy", "mutation_scale": 15.0},
            {"connectionstyle": "bar,fraction=0.25", "arrowstyle": "->", "ec": "teal"},
            {"connectionstyle": "arc3", "arrowstyle": "<->", "fc": "none", "ec": "red"},
        ],
    )
    def test_additional_styles_and_bar_connection(
        self, arrowprops: dict[str, object]
    ) -> None:
        fig, ax = pl.subplots()
        ax.plot([0, 10], [0, 10])
        draw_styled_arrow(ax, xy=(8.0, 6.0), xytext=(2.0, 4.0), arrowprops=arrowprops)
        _assert_exports_valid(fig)

    def test_zero_length_arrow_with_text_is_safe(self) -> None:
        fig, ax = pl.subplots()
        ax.plot([0, 10], [0, 10])
        draw_styled_arrow(
            ax,
            xy=(5.0, 5.0),
            xytext=(5.0, 5.0),
            arrowprops={"connectionstyle": "arc3,rad=0.2", "arrowstyle": "<->"},
            text="Origin",
        )
        svg, _pdf, _png = _assert_exports_valid(fig)
        assert "Origin" in svg


def test_text_fontfamily_forwarding_and_unset_preservation() -> None:
    """Explicit ax.text/fig.text family/fontfamily renders on SVG <text>; unset emits zero drift."""
    import xml.etree.ElementTree as ET

    def _find_text_el(svg_str: str, needle: str) -> ET.Element:
        root = ET.fromstring(svg_str)
        for el in root.iter():
            if el.tag.endswith("text") and needle in "".join(el.itertext()):
                return el
        raise AssertionError(f"Could not find <text> containing {needle!r}")

    fig_base, ax_base = pl.subplots()
    ax_base.plot([0.0, 1.0], [0.0, 1.0])
    ax_base.text(0.5, 0.5, "Default Note", transform="axes", ha="center")
    svg_base = fig_base.to_svg()
    spec_base = json.loads(fig_base.to_json())
    assert "font_family" not in spec_base["axes"][0]["annotations"][0]
    assert _find_text_el(svg_base, "Default Note").attrib.get("font-family") is None

    # Empty / whitespace family normalizes to None and produces byte-identical SVG
    fig_blank, ax_blank = pl.subplots()
    ax_blank.plot([0.0, 1.0], [0.0, 1.0])
    ax_blank.text(0.5, 0.5, "Default Note", transform="axes", ha="center", family="   ")
    assert fig_blank.to_svg() == svg_base

    # Explicit family="Georgia" and fontfamily="JetBrains Mono" render on <text>
    fig_custom, ax_custom = pl.subplots()
    ax_custom.plot([0.0, 1.0], [0.0, 1.0])
    ax_custom.text(0.2, 0.7, "Serif Note", transform="axes", family="Georgia")
    ax_custom.text(0.2, 0.4, "Mono Note", transform="axes", fontfamily="JetBrains Mono")
    ax_custom.text(
        0.2,
        0.2,
        "Stack Note",
        transform="axes",
        fontfamily=["JetBrains Mono", "monospace"],
    )
    fig_custom.text(0.5, 0.96, "Fig Serif", ha="center", family="Georgia")

    svg_custom = fig_custom.to_svg()
    assert _find_text_el(svg_custom, "Serif Note").attrib["font-family"] == "Georgia"
    assert (
        _find_text_el(svg_custom, "Mono Note").attrib["font-family"] == "JetBrains Mono"
    )
    assert (
        _find_text_el(svg_custom, "Stack Note").attrib["font-family"]
        == "JetBrains Mono, monospace"
    )
    assert _find_text_el(svg_custom, "Fig Serif").attrib["font-family"] == "Georgia"
    assert ax_custom.texts[0].get_fontfamily() == ["Georgia"]
    assert ax_custom.texts[1].get_fontfamily() == ["JetBrains Mono"]
