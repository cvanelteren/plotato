"""Unit tests for native rounded-rectangle editorial callout cards."""

from __future__ import annotations

import math
import re

import numpy as np
import plotato as plt
import pytest
from plotato.card import CardHandle, _rounded_rect_points, draw_card


def test_rounded_rect_geometry_and_clamping() -> None:
    pts = _rounded_rect_points(0.0, 0.0, 100.0, 50.0, 8.0, 8.0, n_arc=12)
    assert len(pts) == 4 * (12 + 1)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert math.isclose(min(xs), 0.0, abs_tol=1e-9)
    assert math.isclose(max(xs), 100.0, abs_tol=1e-9)
    assert math.isclose(min(ys), 0.0, abs_tol=1e-9)
    assert math.isclose(max(ys), 50.0, abs_tol=1e-9)

    # Zero radius falls back to exact 4-corner rectangle
    sharp = _rounded_rect_points(1.0, 2.0, 10.0, 5.0, 0.0, 0.0)
    assert sharp == [[1.0, 2.0], [11.0, 2.0], [11.0, 7.0], [1.0, 7.0]]

    # Over-large radii clamp safely to 0.45 * dimension without self-intersection
    clamped = _rounded_rect_points(0.0, 0.0, 10.0, 4.0, 99.0, 99.0, n_arc=8)
    assert len(clamped) == 4 * (8 + 1)
    assert all(0.0 - 1e-9 <= p[0] <= 10.0 + 1e-9 for p in clamped)
    assert all(0.0 - 1e-9 <= p[1] <= 4.0 + 1e-9 for p in clamped)


def test_card_light_and_dark_theme_defaults() -> None:
    fig_l, ax_l = plt.subplots(figsize=(3.2, 2.2))
    ax_l.plot([0, 10], [0, 10])
    h_l = draw_card(
        ax_l,
        1.0,
        5.0,
        4.5,
        3.5,
        subtitle="BENCHMARK",
        title="Light summary",
        body="Crisp warm cream surface",
        footer="v1.0",
    )
    assert isinstance(h_l, CardHandle)
    assert h_l.coords == "data"
    assert h_l.title == "Light summary"
    assert h_l.data_bounds == (1.0, 5.0, 5.5, 8.5)
    svg_l = fig_l.to_svg()
    assert "#faf8f5" in svg_l.lower()
    assert "#d6cfc7" in svg_l.lower()
    assert "#191411" in svg_l.lower()
    assert "BENCHMARK" in svg_l
    assert "Light summary" in svg_l
    assert "Crisp warm" in svg_l
    assert "surface" in svg_l
    assert "v1.0" in svg_l

    fig_d, ax_d = plt.subplots(figsize=(3.2, 2.2), theme="dark")
    ax_d.plot([0, 10], [0, 10])
    h_d = draw_card(
        ax_d,
        1.0,
        5.0,
        4.5,
        3.5,
        subtitle="METRICS",
        title="Dark summary",
        body="Espresso card on dark canvas",
        footer="native",
    )
    assert isinstance(h_d, CardHandle)
    svg_d = fig_d.to_svg()
    assert "#211b17" in svg_d.lower()
    assert "#3d3129" in svg_d.lower()
    assert "#f6efe7" in svg_d.lower()
    assert "METRICS" in svg_d
    assert "Dark summary" in svg_d
    assert "Espresso card" in svg_d
    assert "canvas" in svg_d
    assert "native" in svg_d


def test_card_axes_coords_and_aspect_compensation() -> None:
    fig, ax = plt.subplots(figsize=(3.6, 2.2), theme="dark")
    x = np.linspace(0.0, 1000.0, 50)
    y = np.sin(x / 100.0) * 0.05
    ax.plot(x, y, color="#5ec2b0")
    ax.format(xlim=(0.0, 1000.0), ylim=(-0.1, 0.1))

    h = draw_card(
        ax,
        0.52,
        0.52,
        0.44,
        0.42,
        title="Axes coords",
        body="Maps cleanly into data bounds",
        coords="axes",
        accent="#ebb04d",
        accent_side="left",
        shadow=True,
    )
    assert h.coords == "axes"
    x0, y0, x1, y1 = h.data_bounds
    assert math.isclose(x0, 520.0, rel_tol=1e-6)
    assert math.isclose(x1, 960.0, rel_tol=1e-6)
    assert math.isclose(y0, 0.004, abs_tol=1e-6)
    assert math.isclose(y1, 0.088, abs_tol=1e-6)

    svg = fig.to_svg()
    assert "Axes coords" in svg
    assert "#ebb04d" in svg.lower()
    # Shadow polygon + card body polygon + accent polygon + divider polygon
    polygons = re.findall(r"<polygon\b", svg)
    assert len(polygons) >= 4
    # Shadow (#000000) appears before the card surface (#211b17)
    assert svg.lower().find('fill="#000000"') < svg.lower().find('fill="#211b17"')


def test_card_accent_sides_multiline_wrapping_and_divider_toggle() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.8), theme="dark")
    ax.format(xlim=(0, 10), ylim=(0, 10))

    draw_card(
        ax,
        0.5,
        5.3,
        4.2,
        4.0,
        title="Left accent",
        body="Line one\nA slightly longer paragraph that wraps across lines cleanly",
        accent="#e87d4b",
        accent_side="left",
        wrap_chars=22,
        divider=True,
        shadow=True,
    )
    draw_card(
        ax,
        5.3,
        5.3,
        4.2,
        4.0,
        subtitle="EYEBROW",
        title="Top accent",
        body="No divider bar below header",
        footer="Updated now",
        accent="#5ec2b0",
        accent_side="top",
        divider=False,
        shadow=False,
    )

    svg = fig.to_svg()
    assert "Left accent" in svg
    assert "Line one" in svg
    assert "Top accent" in svg
    assert "EYEBROW" in svg
    assert "Updated now" in svg
    assert "#e87d4b" in svg.lower()
    assert "#5ec2b0" in svg.lower()
    # Long paragraph wrapped into multiple <text> nodes
    assert "A slightly longer" in svg
    assert "paragraph that wraps" in svg


def test_card_exports_all_five_backends() -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.2), theme="dark")
    x = np.linspace(0, 6, 40)
    ax.plot(x, np.sin(x) + 1.5, color="#5ec2b0", lw=1.8)
    ax.format(xlim=(0, 6), ylim=(0, 3.2))

    draw_card(
        ax,
        0.44,
        0.50,
        0.52,
        0.44,
        subtitle="LATENCY",
        title="14 ms median",
        body="5 native backends\n< 100 ms per frame",
        footer="Rust + PyO3",
        accent="#ebb04d",
        accent_side="left",
        shadow=True,
        coords="axes",
    )

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png()
    typ = fig.to_typst()
    html = fig.to_html()

    assert "<svg" in svg and "<image" not in svg.lower()
    assert "14 ms median" in svg
    assert "5 native backends" in svg
    assert "&lt; 100 ms per frame" in svg or "< 100 ms per frame" in svg
    assert pdf.startswith(b"%PDF")
    assert png.startswith(b"\x89PNG")
    assert len(typ) > 100
    assert "<html" in html.lower() or "<svg" in html.lower()


def test_card_input_validation() -> None:
    _fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="coords"):
        draw_card(ax, 0.1, 0.1, 0.4, 0.3, coords="figure")
    with pytest.raises(ValueError, match="accent_side"):
        draw_card(ax, 0.1, 0.1, 0.4, 0.3, accent="#ebb04d", accent_side="right")
    with pytest.raises(ValueError, match="positive"):
        draw_card(ax, 0.1, 0.1, 0.0, 0.3)
    with pytest.raises(ValueError, match="positive"):
        draw_card(ax, 0.1, 0.1, 0.4, -0.2)
