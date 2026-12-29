"""Wave 2 behavioral coverage for axes props, dual/secondary axes, 1D parse/scatter, imshow, fill_between."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

import plotato as plt


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_axes_core_props_findobj_and_secondary_dual_axes() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    x = np.linspace(0.0, 10.0, 25)
    ax.plot(x, np.sin(x), color="#2563eb", label="wave")
    ax.text(2.0, 0.5, "Note A")
    ax.text(7.0, -0.5, "Note B")

    # Axes.set(), get_texts(), findobj(), get_window_extent()
    ax.set(
        title="Props Title",
        xlabel="Length ($L$, m)",
        ylabel="Signal ($S$)",
        xlim=(0.0, 10.0),
        ylim=(-1.5, 1.5),
    )
    texts = ax.get_texts()
    assert len(texts) >= 1
    found_all = ax.findobj()
    assert len(found_all) >= 1
    found_pred = ax.findobj(match=lambda obj: hasattr(obj, "get_text"))
    assert len(found_pred) >= 1
    bbox = ax.get_window_extent()
    assert bbox.width > 0.0 and bbox.height > 0.0

    # dualx / dualy (linear scale factor, callable forward/inverse, custom label)
    ax_dx = ax.dualx(lambda v: v * 3.28084, label="Length (ft)")
    assert ax_dx is not None
    ax_dy = ax.dualy((lambda v: v * 100.0, lambda v: v / 100.0), label="Signal (%)")
    assert ax_dy is not None

    # secondary_xaxis / secondary_yaxis
    fig2, ax2 = plt.subplots(figsize=(4.5, 3.0))
    ax2.plot([0.0, 100.0], [0.0, 50.0], color="#16a34a")
    sx = ax2.secondary_xaxis(
        "top", functions=(lambda c: c * 1.8 + 32.0, lambda f: (f - 32.0) / 1.8)
    )
    sx.set_xlabel("Temp (F)")
    sy = ax2.secondary_yaxis("right", functions=(lambda m: m * 2.0, lambda d: d / 2.0))
    sy.set_ylabel("Scaled")

    svg1 = fig.to_svg()
    svg2 = fig2.to_svg()
    assert "Props Title" in svg1 and "Length (ft)" in svg1 and "Signal (%)" in svg1
    assert "Temp (F)" in svg2 and "Scaled" in svg2


def test_axes_1d_parse_grouped_scatter_and_rasterize() -> None:
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(ncols=3, figsize=(9.5, 3.2))

    # Multi-triplet plot() input parsing (x1, y1, fmt1, x2, y2, fmt2) + 2D matrix + DataFrame
    x = np.linspace(0.0, 5.0, 15)
    axs[0].plot(x, np.sin(x), "r--o", x, np.cos(x), "b-s")
    df_1d = pd.DataFrame(
        {
            "u": np.linspace(0.0, 4.0, 10),
            "v1": np.arange(10.0),
            "v2": np.arange(10.0) * 0.5,
        }
    )
    axs[0].plot("u", "v1", data=df_1d)
    axs[0].plot(x, np.column_stack([np.sin(x), np.cos(x)]))

    # Grouped scatter with hue/style/size columns from DataFrame + colorbar/legend
    df_sc = pd.DataFrame(
        {
            "x": rng.normal(0.0, 1.0, 24),
            "y": rng.normal(0.0, 1.0, 24),
            "grp": np.repeat(["Alpha", "Beta", "Gamma"], 8),
            "sz": np.linspace(15.0, 90.0, 24),
            "val": np.linspace(0.0, 1.0, 24),
        }
    )
    axs[1].scatter(
        "x",
        "y",
        data=df_sc,
        hue="grp",
        s="sz",
        legend="ur",
    )

    # Rasterized high-density scatter + explicit RGB/scalar colors + size normalization
    rx = rng.normal(0.0, 1.0, 200)
    ry = rng.normal(0.0, 1.0, 200)
    rc = np.hypot(rx, ry)
    axs[2].scatter(
        rx,
        ry,
        c=rc,
        s=np.linspace(10.0, 60.0, 200),
        cmap="viridis",
        rasterized=True,
        colorbar="r",
    )

    svg = fig.to_svg()
    assert (
        "Alpha" in svg
        and "Beta" in svg
        and "Gamma" in svg
        and ("<circle" in svg or "<image" in svg)
    )


def test_axes_2d_imshow_and_fill_between_variants() -> None:
    fig, axs = plt.subplots(ncols=3, figsize=(9.5, 3.2))

    # imshow: 2D scalar with origin='lower', extent, norm/vmin/vmax, interpolation; RGB uint8; RGBA float
    z = np.arange(20, dtype=np.float64).reshape(4, 5)
    m_sc = axs[0].imshow(
        z,
        cmap="magma",
        origin="lower",
        extent=(-2.0, 3.0, 0.0, 4.0),
        vmin=0.0,
        vmax=20.0,
        aspect="auto",
        colorbar="b",
    )
    assert m_sc is not None

    cube = np.arange(72, dtype=np.float64).reshape(2, 6, 6)
    axs[1].imshow(cube, slices=("x", "y", 1), origin="upper", cmap="plasma")

    # fill_between: step='pre'/'mid'/'post', where mask, interpolate=True, negpos
    x = np.linspace(0.0, 6.0, 25)
    y1 = np.sin(x)
    y2 = 0.25 * np.cos(x)
    axs[2].fill_between(
        x,
        y1,
        y2,
        where=(y1 >= y2),
        interpolate=True,
        color="#16a34a",
        alpha=0.45,
        label="Above",
    )
    axs[2].fill_between(
        x,
        y1,
        y2,
        where=(y1 < y2),
        interpolate=True,
        color="#dc2626",
        alpha=0.45,
        label="Below",
    )
    axs[2].fill_between(
        x[:6],
        np.ones(6) * -1.4,
        np.ones(6) * -1.1,
        step="mid",
        color="#2563eb",
        alpha=0.5,
    )
    axs[2].fill_between(
        x[6:12],
        np.ones(6) * -1.4,
        np.ones(6) * -1.1,
        step="pre",
        color="#7c3aed",
        alpha=0.5,
    )
    axs[2].fill_between(
        x[12:18],
        np.ones(6) * -1.4,
        np.ones(6) * -1.1,
        step="post",
        color="#f59e0b",
        alpha=0.5,
    )
    axs[2].legend(loc="ur")

    svg = fig.to_svg()
    assert "<image" in svg and "#16a34a" in svg and "#dc2626" in svg and "Above" in svg
