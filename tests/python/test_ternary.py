"""Unit tests for native ternary (barycentric simplex) projections and plotting."""

from __future__ import annotations

import math
import numpy as np
import pytest

import plotato as plt
from plotato.ternary import (
    SQRT3_OVER_2,
    barycentric_to_cartesian,
    cartesian_to_barycentric,
)


def test_barycentric_vertices_and_roundtrip() -> None:
    x, y = barycentric_to_cartesian([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(x, [0.5, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(y, [SQRT3_OVER_2, 0.0, 0.0], atol=1e-12)

    t, l, r = cartesian_to_barycentric(x, y, scale=100.0)
    np.testing.assert_allclose(t, [100.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(l, [0.0, 100.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(r, [0.0, 0.0, 100.0], atol=1e-12)


def test_barycentric_auto_normalizes_percent_or_unnormalized() -> None:
    x1, y1 = barycentric_to_cartesian(50.0, 25.0, 25.0, scale=100.0)
    x2, y2 = barycentric_to_cartesian(0.5, 0.25, 0.25)
    assert math.isclose(float(x1), float(x2), abs_tol=1e-12)
    assert math.isclose(float(y1), float(y2), abs_tol=1e-12)
    assert math.isclose(float(x1), 0.5, abs_tol=1e-12)
    assert math.isclose(float(y1), 0.5 * SQRT3_OVER_2, abs_tol=1e-12)


def test_ternary_scatter_plot_fill_text_and_labels() -> None:
    fig, ax = plt.subplots(proj="ternary", proj_kw={"scale": 100, "nticks": 5})
    assert ax._is_ternary is True

    rng = np.random.default_rng(7)
    pts = rng.dirichlet([1.5, 1.5, 1.5], size=40) * 100.0
    t, l, r = pts[:, 0], pts[:, 1], pts[:, 2]
    val = t * 0.01 - 0.5 * r * 0.01

    m = ax.scatter(t, l, r, s=28, c=val, cmap="viridis")
    assert m is not None

    # Path and filled simplex region
    ax.plot(
        [80, 20, 20, 80], [10, 70, 10, 10], [10, 10, 70, 10], color="#e8a355", lw=1.4
    )
    ax.fill([60, 20, 20], [20, 60, 20], [20, 20, 60], color="#42b7c2", alpha=0.2)
    ax.text(33.3, 33.3, 33.4, "Center", ha="center", va="center")
    ax.format(
        tlabel="Clay (%)", llabel="Silt (%)", rlabel="Sand (%)", title="Soil texture"
    )

    svg = fig.to_svg()
    assert "<svg" in svg
    assert "Clay (%)" in svg
    assert "Silt (%)" in svg
    assert "Sand (%)" in svg
    assert "Center" in svg


def test_ternary_tricontourf_and_all_backends() -> None:
    fig, ax = plt.subplots(
        proj="simplex", proj_kw={"tlabel": "A", "llabel": "B", "rlabel": "C"}
    )
    t_list, l_list, r_list, z_list = [], [], [], []
    n = 12
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            ti, lj, rk = i / n, j / n, k / n
            t_list.append(ti)
            l_list.append(lj)
            r_list.append(rk)
            z_list.append(math.sin(3.0 * ti) + math.cos(3.0 * lj) - 0.5 * rk)

    m = ax.tricontourf(t_list, l_list, r_list, z_list, levels=8, cmap="magma")
    ax.tricontour(
        t_list, l_list, r_list, z_list, levels=6, color="#ffffff", lw=0.6, alpha=0.45
    )
    assert m is not None

    svg = fig.to_svg()
    pdf = fig.to_pdf()
    png = fig.to_png()
    typ = fig.to_typst()
    html = fig.to_html()

    assert "<svg" in svg and len(svg) > 500
    assert pdf.startswith(b"%PDF")
    assert png.startswith(b"\x89PNG")
    assert len(typ) > 100
    assert "<html" in html.lower() or "<svg" in html.lower()


def test_2d_scatter_and_text_signatures_unchanged() -> None:
    fig, ax = plt.subplots()
    assert ax._is_ternary is False
    ax.scatter([0, 1, 2], [1, 2, 0], 30, [0.1, 0.5, 0.9], cmap="viridis")
    ax.text(1.0, 1.5, "ok")
    svg = fig.to_svg()
    assert "<svg" in svg and "ok" in svg
