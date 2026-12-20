"""Tests for Plotato's native Matplotlib-compatible patch and artist primitives."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import plotato
import pytest
from plotato.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Line2D,
    Patch,
    Polygon,
    Rectangle,
    RegularPolygon,
    Wedge,
    draw_artist,
    draw_patch,
    rounded_rect_vertices,
)


def _assert_all_backends_render(
    fig: plotato.Figure,
) -> tuple[str, bytes, bytes, str, str]:
    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png()
    typst = fig.to_typst()
    html = fig.to_html()

    assert "<svg" in svg and "</svg>" in svg
    assert pdf.startswith(b"%PDF") and len(pdf) > 200
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 200
    assert len(typst) > 100
    assert "<svg" in html or "<!doctype html>" in html.lower()
    return (svg, pdf, png, typst, html)


# ---------------------------------------------------------------------------
# Zero Matplotlib runtime dependency
# ---------------------------------------------------------------------------


def test_patches_zero_matplotlib_import() -> None:
    code = (
        "import sys; "
        "import plotato.patches as p; "
        "assert 'matplotlib' not in sys.modules; "
        "r = p.Rectangle((0, 0), 1, 2, fc='#4c78a8'); "
        "assert r.get_width() == 1.0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# Patch base class & Line2D getters / setters
# ---------------------------------------------------------------------------


def test_patch_base_styling_and_getters_setters() -> None:
    p = Patch(
        fc="#1f77b4",
        ec="#222222",
        lw=2.0,
        ls="--",
        alpha=0.75,
        hatch="//",
        fill=True,
        label="region",
        zorder=4,
        transform="axes",
    )
    assert p.get_facecolor() == "#1f77b4"
    assert p.get_edgecolor() == "#222222"
    assert p.get_linewidth() == pytest.approx(2.0)
    assert p.get_linestyle() == "--"
    assert p.get_alpha() == pytest.approx(0.75)
    assert p.get_hatch() == "//"
    assert p.get_fill() is True
    assert p.get_label() == "region"
    assert p.get_zorder() == pytest.approx(4.0)
    assert p.get_transform() == "axes"
    assert p.get_visible() is True

    p.set_facecolor("#ff0000")
    p.set_edgecolor("#00ff00")
    p.set_linewidth(3.5)
    p.set_linestyle(":")
    p.set_alpha(0.4)
    p.set_hatch("x")
    p.set_fill(False)
    p.set_label("updated")
    p.set_zorder(7)
    p.set_transform(None)
    p.set_visible(False)

    assert p.get_facecolor() == "#ff0000"
    assert p.get_edgecolor() == "#00ff00"
    assert p.get_linewidth() == pytest.approx(3.5)
    assert p.get_linestyle() == ":"
    assert p.get_alpha() == pytest.approx(0.4)
    assert p.get_hatch() == "x"
    assert p.get_fill() is False
    assert p.get_label() == "updated"
    assert p.get_zorder() == pytest.approx(7.0)
    assert p.get_transform() is None
    assert p.get_visible() is False

    p2 = Patch(color="#abcdef")
    assert p2.get_facecolor() == "#abcdef"
    assert p2.get_edgecolor() == "#abcdef"
    p2.set(alpha=0.5, label="via-set")
    assert p2.get_alpha() == pytest.approx(0.5)
    assert p2.get_label() == "via-set"


def test_line2d_getters_setters() -> None:
    line = Line2D(
        [0, 1, 2],
        [1, 3, 2],
        color="#d62728",
        linewidth=2.5,
        linestyle="-.",
        marker="o",
        markersize=6.0,
        alpha=0.8,
        label="signal",
        zorder=5,
    )
    assert np.allclose(line.get_xdata(), [0, 1, 2])
    assert np.allclose(line.get_ydata(), [1, 3, 2])
    assert line.get_color() == "#d62728"
    assert line.get_linewidth() == pytest.approx(2.5)
    assert line.get_linestyle() == "-."
    assert line.get_marker() == "o"
    assert line.get_markersize() == pytest.approx(6.0)
    assert line.get_alpha() == pytest.approx(0.8)
    assert line.get_label() == "signal"
    assert line.get_zorder() == pytest.approx(5.0)

    line.set_data([2, 3], [4, 5])
    line.set(color="#000000", linewidth=1.0, alpha=0.5, label="renamed")
    assert np.allclose(line.get_xdata(), [2, 3])
    assert np.allclose(line.get_ydata(), [4, 5])
    assert line.get_color() == "#000000"
    assert line.get_linewidth() == pytest.approx(1.0)
    assert line.get_alpha() == pytest.approx(0.5)
    assert line.get_label() == "renamed"


# ---------------------------------------------------------------------------
# rounded_rect_vertices helper
# ---------------------------------------------------------------------------


def test_rounded_rect_vertices_geometry_and_clamping() -> None:
    verts = rounded_rect_vertices(1.0, 2.0, 4.0, 2.0, 0.5, n_arc=8)
    arr = np.asarray(verts, dtype=np.float64)
    assert arr.shape[1] == 2
    assert arr.shape[0] >= 16
    assert arr[:, 0].min() == pytest.approx(1.0, abs=1e-9)
    assert arr[:, 0].max() == pytest.approx(5.0, abs=1e-9)
    assert arr[:, 1].min() == pytest.approx(2.0, abs=1e-9)
    assert arr[:, 1].max() == pytest.approx(4.0, abs=1e-9)

    # Excessively large radius must clamp cleanly to rx <= w/2, ry <= h/2.
    clamped = rounded_rect_vertices(0.0, 0.0, 2.0, 1.0, 99.0, n_arc=6, aspect=2.0)
    c_arr = np.asarray(clamped, dtype=np.float64)
    assert c_arr[:, 0].min() >= -1e-9 and c_arr[:, 0].max() <= 2.0 + 1e-9
    assert c_arr[:, 1].min() >= -1e-9 and c_arr[:, 1].max() <= 1.0 + 1e-9

    # Zero radius returns the 4 exact corners.
    sharp = rounded_rect_vertices(1.0, 2.0, 3.0, 4.0, 0.0)
    assert sharp == [(1.0, 2.0), (4.0, 2.0), (4.0, 6.0), (1.0, 6.0)]

    # Negative width/height normalizes cleanly.
    neg = rounded_rect_vertices(4.0, 6.0, -3.0, -4.0, 0.0)
    assert neg == [(1.0, 2.0), (4.0, 2.0), (4.0, 6.0), (1.0, 6.0)]


# ---------------------------------------------------------------------------
# Individual primitive rendering across all 5 backends
# ---------------------------------------------------------------------------


def test_rectangle_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(0, 10), ylim=(0, 10))
    draw_patch(
        ax,
        Rectangle(
            (1, 1),
            3,
            2,
            facecolor="#4c78a8",
            edgecolor="#111111",
            lw=1.5,
            alpha=0.85,
            label="Rect",
        ),
    )
    draw_patch(
        ax,
        Rectangle((5, 2), 2.5, 1.5, angle=25.0, fc="#f58518", ec="#222222", lw=1.2),
    )
    draw_patch(
        ax,
        Rectangle((1, 5), 3, 2, fill=False, ec="#e45756", lw=1.8, ls="--"),
    )
    draw_patch(
        ax,
        Rectangle(
            (5.5, 5.5), 2.5, 2.0, fc="#72b7b2", ec="#333333", hatch="/", alpha=0.7
        ),
    )
    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "<polygon" in svg
    assert "stroke-dasharray" in svg


def test_circle_and_ellipse_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(-2, 12), ylim=(-2, 10))
    draw_patch(
        ax,
        Circle(
            (2.5, 4.0),
            radius=1.8,
            fc="#54a24b",
            ec="#1b4332",
            lw=1.5,
            alpha=0.8,
            label="Circle",
        ),
    )
    draw_patch(
        ax,
        Circle((6.5, 4.0), radius=1.2, fill=False, ec="#e45756", lw=1.5, ls=":"),
    )
    draw_patch(
        ax,
        Ellipse(
            (9.0, 5.0),
            3.2,
            1.6,
            angle=35.0,
            fc="#b279a2",
            ec="#222222",
            lw=1.2,
            alpha=0.75,
            label="Ellipse",
        ),
    )
    svg, *_ = _assert_all_backends_render(fig)
    assert "#54a24b" in svg
    assert "#b279a2" in svg


def test_polygon_and_regular_polygon_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(0, 10), ylim=(0, 10))
    tri = Polygon(
        [(1.0, 1.0), (4.0, 1.5), (2.2, 4.2)],
        closed=True,
        fc="#4c78a8",
        ec="#000000",
        lw=1.4,
        label="Triangle",
    )
    open_poly = Polygon(
        [(1.0, 6.0), (2.5, 8.5), (4.5, 6.5)],
        closed=False,
        fill=False,
        ec="#e45756",
        lw=2.0,
        ls="--",
    )
    hex_poly = RegularPolygon(
        (7.2, 5.0),
        6,
        radius=2.0,
        orientation=math.pi / 6.0,
        fc="#eeca3b",
        ec="#333333",
        lw=1.5,
        label="Hexagon",
    )
    assert len(hex_poly.get_verts()) == 6
    draw_patch(ax, tri)
    draw_patch(ax, open_poly)
    draw_patch(ax, hex_poly)
    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "#eeca3b" in svg
    assert "#e45756" in svg


def test_wedge_sector_and_annular_ring_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(-1, 11), ylim=(-1, 9))
    sector = Wedge(
        (3.0, 4.0), 2.5, 20.0, 130.0, fc="#4c78a8", ec="#111111", lw=1.2, label="Sector"
    )
    ring = Wedge(
        (7.5, 4.0),
        2.5,
        300.0,
        60.0,
        width=0.9,
        fc="#f58518",
        ec="#111111",
        lw=1.2,
        alpha=0.85,
        label="Ring",
    )
    assert len(sector.get_verts()) > 10
    assert len(ring.get_verts()) > 20
    draw_patch(ax, sector)
    draw_patch(ax, ring)
    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "#f58518" in svg


def test_arc_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(-2, 10), ylim=(-2, 10))
    arc1 = Arc(
        (4.0, 4.0),
        6.0,
        3.5,
        angle=20.0,
        theta1=0.0,
        theta2=210.0,
        ec="#1f77b4",
        lw=2.2,
        label="Arc",
    )
    arc2 = Arc(
        (4.0, 4.0),
        4.0,
        4.0,
        theta1=180.0,
        theta2=350.0,
        color="#d62728",
        lw=1.8,
        ls="--",
    )
    assert arc1.get_fill() is False
    assert len(arc1.get_verts()) > 10
    draw_patch(ax, arc1)
    draw_patch(ax, arc2)
    svg, *_ = _assert_all_backends_render(fig)
    assert "#1f77b4" in svg
    assert "#d62728" in svg
    assert "stroke-dasharray" in svg


def test_fancy_bbox_patch_styles_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(-1, 12), ylim=(-1, 10))
    boxes = [
        FancyBboxPatch(
            (0.5, 6.0),
            3.0,
            1.8,
            boxstyle="round,pad=0.15,rounding_size=0.35",
            fc="#4c78a8",
            ec="#111111",
            lw=1.3,
            label="RoundBox",
        ),
        FancyBboxPatch(
            (5.5, 6.0),
            3.0,
            1.8,
            boxstyle="square,pad=0.1",
            fc="#72b7b2",
            ec="#111111",
            lw=1.3,
        ),
        FancyBboxPatch(
            (0.5, 1.5),
            3.0,
            1.6,
            boxstyle="rarrow,pad=0.1",
            fc="#f58518",
            ec="#222222",
            lw=1.2,
        ),
        FancyBboxPatch(
            (6.5, 1.5),
            3.0,
            1.6,
            boxstyle="larrow,pad=0.1",
            fc="#e45756",
            ec="#222222",
            lw=1.2,
        ),
    ]
    for box in boxes:
        assert len(box.get_verts()) >= 4
        draw_patch(ax, box)
    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "#f58518" in svg
    assert "#e45756" in svg


def test_fancy_arrow_patch_straight_curved_and_styles_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(0, 10), ylim=(0, 10))
    arrows = [
        FancyArrowPatch(
            (1.0, 8.5),
            (4.5, 8.5),
            arrowstyle="->",
            color="#1f77b4",
            lw=1.8,
            mutation_scale=12.0,
            label="Straight",
        ),
        FancyArrowPatch(
            (1.0, 7.0),
            (4.5, 7.0),
            arrowstyle="<-",
            color="#ff7f0e",
            lw=1.8,
            mutation_scale=12.0,
        ),
        FancyArrowPatch(
            (1.0, 5.5),
            (4.5, 5.5),
            arrowstyle="<->",
            color="#2ca02c",
            lw=1.8,
            mutation_scale=12.0,
        ),
        FancyArrowPatch(
            (1.0, 4.0),
            (4.5, 4.0),
            arrowstyle="-|>",
            color="#d62728",
            lw=1.8,
            mutation_scale=12.0,
            shrinkA=4.0,
            shrinkB=4.0,
        ),
        FancyArrowPatch(
            (1.0, 2.5), (4.5, 2.5), arrowstyle="-", color="#9467bd", lw=1.8, ls="--"
        ),
        FancyArrowPatch(
            (5.5, 7.5),
            (9.0, 7.5),
            arrowstyle="->",
            connectionstyle="arc3,rad=0.25",
            color="#8c564b",
            lw=1.8,
            mutation_scale=14.0,
            label="Curved",
        ),
        FancyArrowPatch(
            (5.5, 4.5),
            (9.0, 4.5),
            arrowstyle="<->",
            connectionstyle="arc3,rad=-0.25",
            color="#e377c2",
            lw=1.8,
            mutation_scale=14.0,
        ),
        FancyArrowPatch(
            (5.5, 1.5),
            (9.0, 2.5),
            arrowstyle="-|>",
            connectionstyle="arc3,rad=0.25",
            color="#17becf",
            lw=1.8,
            mutation_scale=14.0,
            alpha=0.8,
        ),
    ]
    for arr in arrows:
        draw_patch(ax, arr)
    svg, *_ = _assert_all_backends_render(fig)
    assert "#1f77b4" in svg
    assert "#8c564b" in svg
    assert "#e377c2" in svg
    assert "#17becf" in svg


def test_line2d_via_draw_artist_all_backends() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(0, 6), ylim=(0, 6))
    l1 = Line2D(
        [0.5, 2.0, 3.5, 5.0],
        [1.0, 4.5, 2.5, 5.0],
        color="#4c78a8",
        linewidth=2.2,
        linestyle="--",
        marker="o",
        markersize=5.5,
        alpha=0.9,
        label="Trajectory",
        zorder=3,
    )
    l2 = Line2D(
        [0.5, 5.0],
        [5.0, 1.0],
        color="#e45756",
        linewidth=1.5,
        linestyle=":",
        label="_internal",
    )
    assert draw_artist(ax, l1) is l1
    assert draw_artist(ax, l2) is l2
    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "#e45756" in svg
    assert "stroke-dasharray" in svg

    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["Trajectory"]
    assert handles == [l1]


def test_all_primitives_combined_scene_and_legend_handles() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(0, 12), ylim=(0, 10))

    items = [
        Rectangle((0.5, 0.5), 2.0, 1.5, fc="#4c78a8", ec="#111111", label="Rect"),
        Circle((4.0, 1.5), 0.9, fc="#f58518", ec="#111111", label="Circle"),
        Ellipse(
            (6.8, 1.5), 2.2, 1.1, angle=20, fc="#54a24b", ec="#111111", label="Ellipse"
        ),
        Polygon(
            [(9.0, 0.6), (11.2, 0.8), (10.1, 2.4)],
            fc="#e45756",
            ec="#111111",
            label="Poly",
        ),
        RegularPolygon(
            (1.8, 5.0), 5, radius=1.0, fc="#72b7b2", ec="#111111", label="Pentagon"
        ),
        Wedge(
            (4.8, 5.0),
            1.1,
            15,
            220,
            width=0.45,
            fc="#eeca3b",
            ec="#111111",
            label="Wedge",
        ),
        Arc(
            (7.8, 5.0),
            2.0,
            1.4,
            angle=15,
            theta1=0,
            theta2=240,
            ec="#b279a2",
            lw=2.0,
            label="Arc",
        ),
        FancyBboxPatch(
            (9.3, 4.2),
            1.8,
            1.4,
            boxstyle="round,pad=0.1,rounding_size=0.25",
            fc="#ff9da6",
            ec="#222222",
            label="Card",
        ),
        FancyArrowPatch(
            (1.0, 8.0),
            (5.5, 8.2),
            arrowstyle="<->",
            connectionstyle="arc3,rad=0.25",
            color="#222222",
            lw=1.6,
            label="Flow",
        ),
        Line2D(
            [6.5, 8.5, 11.0],
            [7.5, 9.0, 7.8],
            color="#1f77b4",
            lw=2.0,
            marker="s",
            markersize=5.0,
            label="Series",
        ),
        Rectangle((0.0, 0.0), 0.5, 0.5, fc="#cccccc", label="_ignored"),
    ]
    for obj in items:
        draw_artist(ax, obj)

    handles, labels = ax.get_legend_handles_labels()
    assert labels == [
        "Rect",
        "Circle",
        "Ellipse",
        "Poly",
        "Pentagon",
        "Wedge",
        "Arc",
        "Card",
        "Flow",
        "Series",
    ]
    assert len(handles) == 10
    assert "_ignored" not in labels

    leg = ax.legend()
    assert len(leg.get_texts()) == 10
    _assert_all_backends_render(fig)


def test_transform_axes_and_invisible_patch() -> None:
    fig, ax = plotato.subplots()
    ax.format(xlim=(10, 20), ylim=(100, 200))
    draw_patch(
        ax,
        Rectangle((0.1, 0.1), 0.3, 0.2, fc="#4c78a8", transform="axes"),
    )
    draw_patch(
        ax,
        Rectangle((0.5, 0.5), 0.2, 0.2, fc="#deadbe", visible=False),
    )
    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "#deadbe" not in svg


def test_duck_typed_matplotlib_patches_and_line2d() -> None:
    mp = pytest.importorskip("matplotlib.patches")
    ml = pytest.importorskip("matplotlib.lines")

    fig, ax = plotato.subplots()
    ax.format(xlim=(-1, 12), ylim=(-1, 10))

    mpl_artists = [
        mp.Rectangle(
            (0.5, 0.5),
            2.0,
            1.5,
            angle=10.0,
            facecolor="#4c78a8",
            edgecolor="#111111",
            lw=1.2,
            label="MplRect",
        ),
        mp.Circle(
            (4.0, 1.5), radius=0.8, fc="#f58518", ec="#222222", label="MplCircle"
        ),
        mp.Ellipse((6.8, 1.5), 2.0, 1.0, angle=30.0, fc="#54a24b", ec="#111111"),
        mp.Polygon(
            [(9.0, 0.5), (11.0, 0.8), (10.0, 2.2)],
            closed=True,
            fc="#e45756",
            ec="#111111",
        ),
        mp.RegularPolygon(
            (1.8, 5.0), 6, radius=0.9, orientation=0.3, fc="#72b7b2", ec="#111111"
        ),
        mp.Wedge((4.8, 5.0), 1.0, 30, 210, width=0.4, fc="#eeca3b", ec="#111111"),
        mp.Arc(
            (7.8, 5.0),
            2.0,
            1.2,
            angle=15,
            theta1=0,
            theta2=220,
            edgecolor="#b279a2",
            lw=2.0,
        ),
        mp.FancyBboxPatch(
            (9.4, 4.3),
            1.6,
            1.2,
            boxstyle="round,pad=0.1,rounding_size=0.2",
            fc="#ff9da6",
            ec="#111111",
        ),
        mp.FancyArrowPatch(
            (1.0, 8.0),
            (5.5, 8.0),
            arrowstyle="<->",
            connectionstyle="arc3,rad=0.25",
            color="#222222",
            mutation_scale=12,
        ),
        ml.Line2D(
            [6.5, 8.5, 11.0],
            [7.5, 9.0, 7.8],
            color="#1f77b4",
            lw=2.0,
            ls="--",
            marker="o",
            markersize=5.0,
            label="MplLine",
        ),
    ]
    for artist in mpl_artists:
        draw_artist(ax, artist)

    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["MplRect", "MplCircle", "MplLine"]
    assert len(handles) == 3

    svg, *_ = _assert_all_backends_render(fig)
    assert "#4c78a8" in svg
    assert "#f58518" in svg
    assert "#1f77b4" in svg
