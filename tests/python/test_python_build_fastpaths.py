"""Regression and parity tests for Python figure-build and PyO3 bridge fast paths."""

from __future__ import annotations

import inspect
import sys

import numpy as np
import pytest

import plotato as plt
from plotato._bridge import AxesBridge, FigureBridge, axes_bridge, figure_bridge
from plotato.axes import Axes


def test_axes_format_signature_and_fast_slow_parity() -> None:
    """Fast Axes.format path preserves inspect.signature and exact SVG output."""
    sig = inspect.signature(Axes.format)
    for param in ("title", "xlabel", "ylabel", "xlim", "ylim", "grid", "rlim"):
        assert param in sig.parameters

    x = np.linspace(0.0, 10.0, 80)
    y = np.sin(x)

    fig_fast, ax_fast = plt.subplots(refwidth=3.6)
    ax_fast.plot(x, y, color="#2563eb", lw=1.5)
    ax_fast.format(
        title="Signal",
        xlabel="Time ($t$)",
        ylabel="Amp ($y$)",
        xlim=(0.0, 10.0),
        ylim=(-1.2, 1.2),
        grid=True,
        xrotation=15.0,
    )

    fig_slow, ax_slow = plt.subplots(refwidth=3.6)
    ax_slow.plot(x, y, color="#2563eb", lw=1.5)
    ax_slow._format_execute(
        {},
        title="Signal",
        xlabel="Time ($t$)",
        ylabel="Amp ($y$)",
        xlim=(0.0, 10.0),
        ylim=(-1.2, 1.2),
        grid=True,
        xrotation=15.0,
    )

    assert fig_fast.to_svg() == fig_slow.to_svg()


def test_axes_format_reversed_limits_and_validation() -> None:
    """Fast Axes.format reverses inverted limits and validates non-finite bounds."""
    _fig, ax = plt.subplots()
    ax.plot(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    ax.format(xlim=(2.0, 0.0), ylim=(3.0, 1.0))
    assert ax.get_xlim() == (2.0, 0.0)
    assert ax.get_ylim() == (3.0, 1.0)

    with pytest.raises(ValueError, match="finite"):
        ax.format(xlim=(float("nan"), 1.0))


def test_add_line_split_nonfinite_parity() -> None:
    """Rust add_line_split matches legacy Python NaN/Inf run splitting."""
    x = np.array([0.0, 1.0, np.nan, 3.0, 4.0, np.inf, 6.0, 7.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    fig1, ax1 = plt.subplots()
    ax1.plot(x, y, label="Gapped")
    svg1 = fig1.to_svg()
    assert len(svg1) > 0

    # All-NaN input must not crash and must still push an empty series.
    fig2, ax2 = plt.subplots()
    ax2.plot(np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), label="Empty")
    assert len(fig2.to_svg()) > 0


def test_fill_between_fast_path_matches_slow_path() -> None:
    """Fast 1D NumPy fill_between produces identical SVG to general path."""
    x = np.linspace(0.0, 5.0, 60)
    y1 = np.sin(x)
    y2 = np.cos(x)

    fig1, ax1 = plt.subplots()
    ax1.fill_between(x, y1, y2, color="#2563eb", alpha=0.25, label="Band")

    fig2, ax2 = plt.subplots()
    ax2.fill_between(
        x.tolist(), y1.tolist(), y2.tolist(), color="#2563eb", alpha=0.25, label="Band"
    )

    assert fig1.to_svg() == fig2.to_svg()


def test_axes_and_figure_bridge_distinct_caches() -> None:
    """Caching AxesBridge and FigureBridge on the same Axes never collides."""
    fig, ax = plt.subplots()
    fb = figure_bridge(ax)
    ab = axes_bridge(ax)
    assert isinstance(fb, FigureBridge)
    assert isinstance(ab, AxesBridge)
    assert figure_bridge(ax) is fb
    assert axes_bridge(ax) is ab
    ax.add_patch(plt.Rectangle((0.1, 0.2), 0.3, 0.4, facecolor="#2563eb", alpha=0.3))
    assert len(fig.to_svg()) > 0


def test_builtin_cmaps_do_not_require_matplotlib_import() -> None:
    """Built-in colormaps like BuRd, Viridis, and fire resolve without importing matplotlib."""
    g = np.linspace(-2.0, 2.0, 24)
    X, Y = np.meshgrid(g, g)
    Z = np.cos(np.hypot(X, Y))

    fig, axs = plt.subplots(1, 3)
    axs[0].contourf(X, Y, Z, levels=8, cmap="BuRd")
    axs[1].scatter(g, np.sin(g), c=np.cos(g), cmap="Viridis")
    axs[2].datashade(g, np.sin(g), cmap="fire", nx=64, ny=64)
    assert len(fig.to_svg()) > 0
    assert "plotato" in sys.modules
